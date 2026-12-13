"""
live_capture.py - *** EXPERIMENTAL *** live capture for the Raspberry Pi.

!!! READ THIS FIRST !!!
The model was trained on CICIoT2023 features. Those features were computed by
the dataset authors' own tool over windows of packets. This script computes
APPROXIMATIONS of the same features from live packets. If our formulas do not
match theirs EXACTLY (units, window size, direction handling, averaging), the
model will see numbers it never saw in training and its predictions are NOT
trustworthy. So this file is NOT part of the evaluated system and its output
must never be presented as a result.

How to validate it (do this before trusting it):
  1. Download a few CICIoT2023 PCAP files (the dataset publishes them) for
     classes you also have CSVs for, e.g. benign and DDoS-SYN_Flood.
  2. Run:  python live_capture.py --pcap some_file.pcap --compare
     This computes our features from the PCAP and prints, for every feature,
     our median next to the median of the training CSV rows of that class
     (from artifacts/test.csv). Big differences = our formula is wrong.
  3. Also compare the predicted classes: on a benign PCAP most windows should
     be predicted Benign; on a SYN-flood PCAP most should be DDoS.
  4. Only after the distributions match closely should you try live mode.

Usage:
  sudo python live_capture.py --iface wlan0        (live, needs root)
  python live_capture.py --pcap file.pcap [--compare --true-class DDoS]

Requires:  pip install scapy   (not in requirements.txt because it is optional)
"""

import argparse
import math
import statistics

import pandas as pd

import config
from pipeline import HybridIDS

try:
    from scapy.all import ARP, DNS, ICMP, IP, TCP, UDP, rdpcap, sniff
except ImportError:  # scapy is optional
    raise SystemExit("EXPERIMENTAL live_capture.py needs scapy: pip install scapy")

WINDOW = 100   # packets per window (assumption - check against the dataset paper)

# Well-known ports used for the application-protocol share features.
PORTS = {"HTTP": {80}, "HTTPS": {443}, "DNS": {53}, "Telnet": {23}, "SMTP": {25},
         "SSH": {22}, "IRC": {194, 6667}, "DHCP": {67, 68}}
FLAGS = {"fin": 0x01, "syn": 0x02, "rst": 0x04, "psh": 0x08, "ack": 0x10,
         "urg": 0x20, "ece": 0x40, "cwr": 0x80}


def has_port(pkt, ports):
    layer = pkt[TCP] if TCP in pkt else (pkt[UDP] if UDP in pkt else None)
    return layer is not None and (layer.sport in ports or layer.dport in ports)


def window_features(pkts) -> dict:
    """APPROXIMATE CICIoT2023-style features for one window of packets."""
    n = len(pkts)
    times = [float(p.time) for p in pkts]
    sizes = [len(p) for p in pkts]
    duration = max(times[-1] - times[0], 1e-6)
    iats = [b - a for a, b in zip(times, times[1:])] or [0.0]
    tcp_flags = [int(p[TCP].flags) if TCP in p else 0 for p in pkts]
    share = lambda cond: sum(1 for p in pkts if cond(p)) / n

    f = {
        "flow_duration": duration,
        "Header_Length": sum(len(p) - len(p.payload.payload) if IP in p else 0 for p in pkts),
        "Protocol Type": statistics.mean(p[IP].proto if IP in p else 0 for p in pkts),
        "Rate": n / duration, "Srate": n / duration, "Drate": 0.0,
        "TCP": share(lambda p: TCP in p), "UDP": share(lambda p: UDP in p),
        "ICMP": share(lambda p: ICMP in p), "ARP": share(lambda p: ARP in p),
        "IPv": share(lambda p: IP in p), "LLC": 0.0,
        "Tot sum": sum(sizes), "Min": min(sizes), "Max": max(sizes),
        "AVG": statistics.mean(sizes), "Std": statistics.pstdev(sizes),
        "Tot size": statistics.mean(sizes), "IAT": statistics.mean(iats),
        "Number": n, "Variance": statistics.pvariance(sizes),
        "Magnitue": math.sqrt(2 * statistics.mean(sizes)),   # rough approximation
        "Radius": statistics.pstdev(sizes), "Covariance": 0.0, "Weight": n,
    }
    for name, bit in FLAGS.items():
        f[f"{name}_flag_number"] = sum(1 for x in tcp_flags if x & bit) / n
        f[f"{name}_count"] = sum(1 for x in tcp_flags if x & bit)
    for name, ports in PORTS.items():
        f[name] = share(lambda p, ports=ports: has_port(p, ports))
    f["DNS"] = max(f["DNS"], share(lambda p: DNS in p))
    return f


def to_row(feats: dict, needed: list) -> dict:
    """Pick the features the model needs; stop if we cannot compute one."""
    lower = {k.lower(): v for k, v in feats.items()}
    missing = [n for n in needed if n.lower() not in lower]
    if missing:
        raise SystemExit("EXPERIMENTAL: no formula for features " + ", ".join(missing)
                         + " - add them to window_features().")
    return {n: lower[n.lower()] for n in needed}


def main():
    ap = argparse.ArgumentParser(description="EXPERIMENTAL live capture")
    ap.add_argument("--iface", help="network interface for live capture")
    ap.add_argument("--pcap", help="read packets from a pcap file instead")
    ap.add_argument("--compare", action="store_true",
                    help="compare our feature medians with the test.csv medians")
    ap.add_argument("--true-class", default=None,
                    help="class of the pcap traffic, for --compare (e.g. Benign)")
    args = ap.parse_args()

    print("*** EXPERIMENTAL: features are approximations of CICIoT2023 - see the "
          "top of this file before trusting any output. ***")
    ids = HybridIDS(synthetic=False)
    rows = []

    def handle(window):
        row = to_row(window_features(window), ids.features)
        res = ids.classify_flow(row)
        rows.append(row)
        print(f"[{res['stage']}] {res['outcome']}: {res['category']}"
              + (f" ({res['rule']})" if res["rule"] else
                 f" ({res['confidence']:.0%})"))

    if args.pcap:
        pkts = rdpcap(args.pcap)
        for i in range(0, len(pkts) - WINDOW + 1, WINDOW):
            handle(pkts[i:i + WINDOW])
    elif args.iface:
        buffer = []

        def on_packet(p):
            buffer.append(p)
            if len(buffer) >= WINDOW:
                handle(list(buffer))
                buffer.clear()
        sniff(iface=args.iface, prn=on_packet, store=False)
    else:
        ap.error("give --iface or --pcap")

    if args.compare and rows:
        ours = pd.DataFrame(rows).median()
        test = pd.read_csv(config.artifact_path("test.csv", False))
        if args.true_class:
            test = test[test["category"] == args.true_class]
        ref = test[ids.features].median()
        print("\nFeature medians - ours vs CICIoT2023 test.csv "
              f"({args.true_class or 'all classes'}):")
        print(pd.DataFrame({"ours (live)": ours, "CICIoT2023": ref}).to_string())


if __name__ == "__main__":
    main()
