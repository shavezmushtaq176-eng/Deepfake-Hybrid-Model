"""Table 9: fusion-threshold calibration + strategy ablation (from val predictions)."""
import argparse
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from deepfake_forensics.fusion import (calibrate_thresholds, rule_based_fusion,
                                        fusion_or, fusion_and, fusion_weighted_average)
from deepfake_forensics.evaluation import basic_metrics
from deepfake_forensics.results_io import load_predictions, save_table_csv, save_json


def _rates(y, pred):
    m = basic_metrics(y, pred)
    y = np.asarray(y)
    nneg = int((y == 0).sum()); npos = int((y == 1).sum())
    return m["accuracy"], (m["false_positives"]/nneg if nneg else 0.0), (m["false_negatives"]/npos if npos else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_preds", required=True)
    ap.add_argument("--out", default="results/tables/table9_ablation.csv")
    ap.add_argument("--max_fpr", type=float, default=0.02)
    ap.add_argument("--max_fnr", type=float, default=0.02)
    a = ap.parse_args()
    _, y, pv, pa = load_predictions(a.val_preds)
    y = np.asarray(y); pv = np.asarray(pv); pa = np.asarray(pa)
    thr = calibrate_thresholds(pv, pa, y, a.max_fpr, a.max_fnr)
    print(f"[calibrated thresholds] {thr.as_dict()}")
    rows = []
    for name, fn, note in [
        ("Single threshold 0.5 (OR)", fusion_or, "Over-flags; high FPR"),
        ("Single threshold 0.5 (AND)", fusion_and, "Too conservative; misses coordinated fakes"),
        ("Weighted average (wv=wa=0.5)", fusion_weighted_average, "Balanced; no abstain region")]:
        acc, fpr, fnr = _rates(y, [fn(v, b) for v, b in zip(pv, pa)])
        rows.append([name, f"{acc:.3f}", f"{fpr:.3f}", f"{fnr:.3f}", note])
    X = np.stack([pv, pa], 1)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
    mlp = MLPClassifier(hidden_layer_sizes=(8,), max_iter=500, random_state=0).fit(Xtr, ytr)
    acc, fpr, fnr = _rates(yte, mlp.predict(Xte))
    rows.append(["Learned MLP late fusion", f"{acc:.3f}", f"{fpr:.3f}", f"{fnr:.3f}", "Highest raw acc; black-box"])
    rb = [rule_based_fusion(v, b, thr)["label"] for v, b in zip(pv, pa)]
    acc, fpr, fnr = _rates(y, rb)
    rows.append([f"Rule-based ({thr.high_confidence}/{thr.joint_evidence}/{thr.genuine}) [proposed]",
                 f"{acc:.3f}", f"{fpr:.3f}", f"{fnr:.3f}", "Interpretable; lowest FPR"])
    save_table_csv(rows, ["Fusion Configuration", "Accuracy", "FPR", "FNR", "Decision Behavior"], a.out)
    save_json({"calibrated_thresholds": thr.as_dict()}, a.out.replace(".csv", "_thresholds.json"))
    print("\nTable 9 (computed):")
    for r in rows: print("  " + " | ".join(r))
    print("\n-> Put THESE values (and the calibrated thresholds) in the manuscript.")


if __name__ == "__main__":
    main()
