"""
rules.py - Stage 1 of the hybrid IDS: the signature-based rule engine.

Every rule is a simple threshold on ONE selected flow feature, for example:
    "if syn_flag_number > 0.83  ->  Signature alert: DDoS (SYN flood)"

How the thresholds are chosen (calibrate_rules, called by train.py):
  * We look ONLY at the training data (never the test set).
  * For a rule's feature we compute high percentiles (99, 99.5, 99.9, 100)
    of the values seen in NORMAL (benign) traffic. Each percentile is a
    candidate threshold: "anything above this is unusual for normal traffic".
  * A candidate is accepted only if, on the training data,
      - it matches at most 0.1 % of benign flows (few false alarms), and
      - at least 90 % of the flows it matches really are the rule's category.
    Among accepted candidates we keep the one that catches the most attacks.
  * If the feature a rule wants is not among the selected features, or no
    threshold passes the checks, we search the other selected features for
    one that does (and rename the rule after that feature). If still nothing
    works the rule is DISABLED and the UI says why. Nothing is made up.

The numbers in the limits above come from config.py.
The final rules are saved to rules.json and loaded by RuleEngine.
"""

import json

import numpy as np
import pandas as pd

import config

# ---------------------------------------------------------------------------
# The rule ideas (written by hand). Thresholds are filled in from data later.
#   name      : short readable name
#   category  : attack category the rule reports
#   hints     : preferred feature names (CICIoT2023 names, matched ignoring
#               upper/lower case). The first usable one is taken.
#   direction : ">" = alert when the value is ABOVE the threshold
#   idea      : plain-English explanation shown in the UI
# ---------------------------------------------------------------------------
RULE_SPECS = [
    {
        "name": "SYN flood",
        "category": "DDoS",
        "hints": ["syn_flag_number", "syn_count"],
        "direction": ">",
        "idea": "A SYN flood sends a huge number of 'open connection' (SYN) "
                "packets and never finishes the handshake. A very high share "
                "of SYN flags is typical of this attack.",
    },
    {
        "name": "Packet-rate flood",
        "category": "DDoS",
        "hints": ["Rate", "Srate"],
        "direction": ">",
        "idea": "Flooding attacks send packets much faster than any normal "
                "IoT device. A packet rate far above normal traffic means flood.",
    },
    {
        "name": "Port scan (many resets)",
        "category": "Recon",
        "hints": ["rst_count", "rst_flag_number"],
        "direction": ">",
        "idea": "When an attacker scans for open ports, closed ports answer "
                "with RST (reset) packets. Many resets point to reconnaissance.",
    },
    {
        "name": "Mirai flood (large packets)",
        "category": "Mirai",
        "hints": ["Tot size", "AVG", "Max"],
        "direction": ">",
        "idea": "Mirai botnets flood targets with large GRE/UDP packets. "
                "Packet sizes far above normal IoT traffic point to Mirai.",
    },
    {
        "name": "ICMP flood",
        "category": "DDoS",
        "hints": ["ICMP"],
        "direction": ">",
        "idea": "Ping (ICMP) floods fill the network with ICMP packets. "
                "A share of ICMP far above normal traffic means a flood.",
    },
]


def _evaluate_threshold(values, categories, category, direction, threshold):
    """Return training statistics for one candidate threshold."""
    matched = values > threshold if direction == ">" else values < threshold
    n_matched = int(matched.sum())
    is_benign = categories == config.BENIGN
    is_target = categories == category
    benign_rate = float(matched[is_benign].mean()) if is_benign.any() else 0.0
    precision = float((is_target & matched).sum() / n_matched) if n_matched else 0.0
    coverage = float(matched[is_target].mean()) if is_target.any() else 0.0
    return {"matched_flows": n_matched, "benign_match_rate": benign_rate,
            "precision": precision, "coverage": coverage}


def _best_threshold(train_df, feature, category, direction):
    """Try every candidate percentile of the benign values; return the best
    accepted (threshold, percentile, stats) or None if none is good enough."""
    values = train_df[feature].to_numpy(dtype=float)
    categories = train_df["category"].to_numpy()
    benign_values = values[categories == config.BENIGN]
    if len(benign_values) == 0:
        return None
    best = None
    for pct in config.RULE_PERCENTILES:
        # For ">" rules use high percentiles, for "<" rules the mirror image.
        p = pct if direction == ">" else 100.0 - pct
        threshold = float(np.percentile(benign_values, p))
        stats = _evaluate_threshold(values, categories, category, direction, threshold)
        ok = (stats["matched_flows"] >= 20
              and stats["benign_match_rate"] <= config.MAX_RULE_BENIGN_RATE
              and stats["precision"] >= config.MIN_RULE_PRECISION)
        if ok and (best is None or stats["coverage"] > best[2]["coverage"]):
            best = (threshold, pct, stats)
    return best


def calibrate_rules(train_df: pd.DataFrame, features: list, verbose=True) -> list:
    """Turn RULE_SPECS into concrete rules using the TRAINING data only."""
    lower = {f.lower(): f for f in features}
    used = set()           # features already used by an earlier rule
    rules = []
    for spec in RULE_SPECS:
        rule = {"name": spec["name"], "category": spec["category"],
                "direction": spec["direction"], "idea": spec["idea"],
                "enabled": False}
        # 1) Try the preferred (hint) features that were selected.
        found = None
        for hint in spec["hints"]:
            feat = lower.get(hint.lower())
            if feat and feat not in used:
                best = _best_threshold(train_df, feat, spec["category"], spec["direction"])
                if best:
                    found = (feat, best, "hand-picked feature")
                    break
        # 2) Otherwise search all other selected features automatically.
        if found is None:
            options = []
            for feat in features:
                if feat in used:
                    continue
                best = _best_threshold(train_df, feat, spec["category"], spec["direction"])
                if best:
                    options.append((best[2]["coverage"], feat, best))
            if options:
                options.sort(key=lambda o: o[0], reverse=True)
                _, feat, best = options[0]
                found = (feat, best, "automatic search")
                rule["name"] = f"Unusually high {feat} ({spec['name']} idea)"

        if found is None:
            rule["reason_disabled"] = (
                "No selected feature gave a threshold that catches "
                f"{spec['category']} flows with >= {config.MIN_RULE_PRECISION:.0%} "
                f"precision and <= {config.MAX_RULE_BENIGN_RATE:.1%} benign matches "
                "on the training data.")
        else:
            feat, (threshold, pct, stats), how = found
            used.add(feat)
            rule.update({"enabled": True, "feature": feat, "threshold": threshold,
                         "benign_percentile": pct, "chosen_by": how,
                         "train_stats": stats})
        rules.append(rule)
        if verbose:
            if rule["enabled"]:
                s = rule["train_stats"]
                print(f"  Rule '{rule['name']}': {rule['feature']} {rule['direction']} "
                      f"{rule['threshold']:.4g} -> {rule['category']} | train precision "
                      f"{s['precision']:.3f}, catches {s['coverage']:.1%} of "
                      f"{rule['category']}, benign matches {s['benign_match_rate']:.3%}")
            else:
                print(f"  Rule '{rule['name']}': DISABLED - {rule['reason_disabled']}")
    return rules


def describe_rule(rule: dict) -> str:
    """One plain-English sentence for the UI."""
    if not rule.get("enabled"):
        return f"DISABLED: {rule.get('reason_disabled', '')}"
    pct = rule["benign_percentile"]
    where = ("the highest value seen in normal training traffic" if pct == 100
             else f"the {pct}th percentile of normal training traffic")
    return (f"IF {rule['feature']} {rule['direction']} {rule['threshold']:.4g} "
            f"THEN Signature alert: {rule['category']}. (Threshold = {where}.)")


class Rule:
    """One threshold rule. check(flow) returns (matched, category, rule_name)."""

    def __init__(self, info: dict):
        self.info = info
        self.name = info["name"]
        self.category = info["category"]
        self.feature = info["feature"]
        self.direction = info["direction"]
        self.threshold = info["threshold"]

    def check(self, flow):
        """flow = dict or pandas Series with feature values."""
        value = float(flow[self.feature])
        if self.direction == ">":
            matched = value > self.threshold
        else:
            matched = value < self.threshold
        return bool(matched), self.category, self.name

    def check_batch(self, df: pd.DataFrame) -> np.ndarray:
        """Same test on many flows at once (fast, used for evaluation)."""
        values = df[self.feature].to_numpy(dtype=float)
        return values > self.threshold if self.direction == ">" else values < self.threshold


class RuleEngine:
    """Runs the enabled rules in order; the FIRST rule that matches wins."""

    def __init__(self, rules_info: list):
        self.all_rules = rules_info
        self.rules = [Rule(r) for r in rules_info if r.get("enabled")]

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            return cls(json.load(f))

    def check(self, flow):
        """Return (matched, category, rule_name) for one flow."""
        for rule in self.rules:
            matched, category, name = rule.check(flow)
            if matched:
                return True, category, name
        return False, None, None

    def check_all(self, flow) -> list:
        """Check every rule (for the step-by-step 'Try one flow' page)."""
        out = []
        for rule in self.rules:
            matched, category, name = rule.check(flow)
            out.append({"rule": name, "feature": rule.feature,
                        "value": float(flow[rule.feature]),
                        "condition": f"{rule.direction} {rule.threshold:.4g}",
                        "matched": matched, "category": category})
        return out

    def check_batch(self, df: pd.DataFrame):
        """Vectorised version of check() for a whole DataFrame.
        Returns (matched array, category array, rule_name array)."""
        n = len(df)
        matched = np.zeros(n, dtype=bool)
        category = np.full(n, None, dtype=object)
        rule_name = np.full(n, None, dtype=object)
        for rule in self.rules:
            hit = rule.check_batch(df) & ~matched   # only flows not matched yet
            category[hit] = rule.category
            rule_name[hit] = rule.name
            matched |= hit
        return matched, category, rule_name
