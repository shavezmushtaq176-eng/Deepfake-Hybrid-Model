"""Tables 11 & 16: cross-dataset accuracy from per-dataset prediction files."""
import argparse
import numpy as np
from deepfake_forensics.fusion import FusionThresholds, rule_based_fusion
from deepfake_forensics.evaluation import basic_metrics
from deepfake_forensics.results_io import load_predictions, save_table_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True, help="name=path.csv pairs")
    ap.add_argument("--thresholds", nargs=3, type=float, default=[0.95, 0.6, 0.1])
    ap.add_argument("--out", default="results/tables/table11_cross_dataset.csv")
    a = ap.parse_args()
    thr = FusionThresholds(*a.thresholds)
    rows = []
    for item in a.preds:
        name, path = item.split("=", 1)
        _, y, pv, pa = load_predictions(path)
        pred = [rule_based_fusion(v, b, thr)["label"] for v, b in zip(pv, pa)]
        m = basic_metrics(y, pred)
        rows.append([name, f"{m['accuracy']:.3f}", f"{m['f1']:.3f}"])
    save_table_csv(rows, ["Dataset", "Accuracy", "F1"], a.out)
    print("\nCross-dataset (computed):")
    for r in rows: print("  " + " | ".join(r))


if __name__ == "__main__":
    main()
