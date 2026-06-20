"""Run the hybrid detector over a manifest and write predictions CSV.

Manifest (CSV): video_path,label   (label: 1=deepfake, 0=authentic)
Output columns: sample_id, y_true, pv, pa  (consumed by experiments/*)
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from deepfake_forensics.hybrid_model import HybridMultimodalDetector
from deepfake_forensics.fusion import FusionThresholds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--video_model", required=True)
    ap.add_argument("--audio_model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresholds", nargs=3, type=float, default=None)
    a = ap.parse_args()
    thr = FusionThresholds(*a.thresholds) if a.thresholds else FusionThresholds()
    det = HybridMultimodalDetector(a.video_model, a.audio_model, thresholds=thr)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    n = 0
    with open(a.manifest, newline="") as fin, open(a.out, "w", newline="") as fout:
        w = csv.writer(fout); w.writerow(["sample_id", "y_true", "pv", "pa"])
        for row in csv.DictReader(fin):
            path, label = row["video_path"], int(row["label"])
            if not os.path.exists(path):
                print(f"[skip] missing: {path}"); continue
            try:
                pv, _ = det.compute_video_probability(path)
                pa, _ = det.compute_audio_probability(path)
                w.writerow([os.path.basename(path), label, f"{pv:.6f}", f"{pa:.6f}"]); n += 1
            except Exception as exc:
                print(f"[error] {path}: {exc}")
    print(f"[done] wrote {n} predictions -> {a.out}")


if __name__ == "__main__":
    main()
