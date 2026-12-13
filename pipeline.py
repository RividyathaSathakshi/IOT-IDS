"""
pipeline.py - The complete hybrid IDS (Stage 1 rules + Stage 2 Random Forest).

Both evaluate.py and the website (app.py) use THIS class, so the demo runs the
exact same system that was evaluated.

    flow --> RuleEngine --(rule matched)--> "Signature alert" (category, rule name)
                 |
                 +--(no rule matched)--> Random Forest
                                            |-- attack --> "ML alert" (category, confidence)
                                            +-- benign --> logged as normal (no alert)
"""

import json

import joblib
import numpy as np
import pandas as pd

import config
from rules import RuleEngine


class HybridIDS:
    def __init__(self, synthetic: bool = False):
        path = lambda name: config.artifact_path(name, synthetic)
        # The selected features (training and demo both read them from here).
        with open(path("features.json")) as f:
            self.features = json.load(f)["selected_features"]
        self.model = joblib.load(path("model.joblib"))       # Random Forest
        self.rules = RuleEngine.load(path("rules.json"))     # rule engine
        self.classes = list(self.model.classes_)

    # ------------------------------------------------------------------ one flow
    def classify_flow(self, flow) -> dict:
        """Run ONE flow (dict or pandas Series) through the hybrid pipeline."""
        matched, category, rule_name = self.rules.check(flow)
        if matched:
            return {"stage": "Rule", "outcome": "Signature alert",
                    "category": category, "rule": rule_name,
                    "confidence": None, "probabilities": None}

        # No rule matched -> ask the Random Forest.
        x = pd.DataFrame([[float(flow[f]) for f in self.features]], columns=self.features)
        probs = self.model.predict_proba(x)[0]
        best = int(np.argmax(probs))
        category = self.classes[best]
        prob_dict = {c: float(p) for c, p in zip(self.classes, probs)}
        if category == config.BENIGN:
            return {"stage": "ML", "outcome": "Normal (no alert)",
                    "category": category, "rule": None,
                    "confidence": float(probs[best]), "probabilities": prob_dict}
        return {"stage": "ML", "outcome": "ML alert", "category": category,
                "rule": None, "confidence": float(probs[best]),
                "probabilities": prob_dict}

    # ------------------------------------------------------------ many flows
    def classify_batch(self, df: pd.DataFrame):
        """Hybrid prediction for many flows at once (used by evaluate.py).
        Returns (predicted categories, boolean array 'handled by a rule')."""
        matched, rule_cat, _ = self.rules.check_batch(df)
        pred = rule_cat.copy()
        if (~matched).any():
            pred[~matched] = self.model.predict(df.loc[~matched, self.features])
        return pred, matched
