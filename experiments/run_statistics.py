"""Table 17: mean+/-SD over 5 runs, 95% bootstrap CI, McNemar vs hybrid."""
import argparse, os
import numpy as np
from deepfake_forensics.evaluation import bootstrap_ci, mcnemar_test, aggregate_runs, basic_metrics
from deepfake_forensics.results_io import load_predictions, save_table_csv, save_json


def _yp(path, modality):
    _, y, pv, pa = load_predictions(path)
    y = np.asarray(y)
    if modality == "video": pred = (np.asarray(pv) >= 0.5).astype(int)
    elif modality == "audio": pred = (np.asarray(pa) >= 0.5).astype(int)
    else: pred = ((np.asarray(pv) + np.asarray(pa)) / 2 >= 0.5).astype(int)
    return y, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run dirs, each with video.csv, audio.csv, hybrid.csv")
    ap.add_argument("--out", default="results/tables/table17_statistics.csv")
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    va, aa, ha, last = [], [], [], {}
    for d in a.runs:
        yv, pv = _yp(os.path.join(d, "video.csv"), "video")
        ya, pa = _yp(os.path.join(d, "audio.csv"), "audio")
        yh, ph = _yp(os.path.join(d, "hybrid.csv"), "hybrid")
        va.append(basic_metrics(yv, pv)["accuracy"])
        aa.append(basic_metrics(ya, pa)["accuracy"])
        ha.append(basic_metrics(yh, ph)["accuracy"])
        last = dict(yv=yv, pv=pv, ya=ya, pa=pa, yh=yh, ph=ph)
    gv, ga, gh = aggregate_runs(va), aggregate_runs(aa), aggregate_runs(ha)
    _, lv, hv = bootstrap_ci(last["yv"], last["pv"], a.n_boot)
    _, la, hia = bootstrap_ci(last["ya"], last["pa"], a.n_boot)
    _, lh, hh = bootstrap_ci(last["yh"], last["ph"], a.n_boot)
    cv, pv_ = mcnemar_test(last["yh"], last["pv"], last["ph"])
    ca, pa_ = mcnemar_test(last["yh"], last["pa"], last["ph"])
    rows = [
        ["Video (ELA+DCT)", f"{gv['mean']:.3f} +/- {gv['std']:.3f}", f"[{lv:.3f}, {hv:.3f}]", f"{cv:.1f}", f"{pv_:.2e}"],
        ["Audio (MFCC)", f"{ga['mean']:.3f} +/- {ga['std']:.3f}", f"[{la:.3f}, {hia:.3f}]", f"{ca:.1f}", f"{pa_:.2e}"],
        ["Hybrid Multimodal", f"{gh['mean']:.3f} +/- {gh['std']:.3f}", f"[{lh:.3f}, {hh:.3f}]", "- (reference)", "-"],
    ]
    save_table_csv(rows, ["Model", "Mean Acc. +/- SD", "95% CI", "McNemar chi^2 vs Hybrid", "p-value"], a.out)
    save_json({"video": gv, "audio": ga, "hybrid": gh}, a.out.replace(".csv", ".json"))
    print("\nTable 17 (computed):")
    for r in rows: print("  " + " | ".join(r))


if __name__ == "__main__":
    main()
