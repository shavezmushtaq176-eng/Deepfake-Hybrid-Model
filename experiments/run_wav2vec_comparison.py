"""Table 19: MFCC CNN-LSTM vs wav2vec 2.0 audio backbone (from prediction files).

Generate audio_mfcc.csv with your MFCC branch and audio_w2v.csv with a fine-tuned
wav2vec 2.0 branch (same protocol), then this computes the comparison. It does NOT
invent the wav2vec numbers; run the wav2vec branch to produce them.
"""
import argparse
import numpy as np
from deepfake_forensics.evaluation import basic_metrics
from deepfake_forensics.results_io import load_predictions, save_table_csv


def _acc(path, modality="audio"):
    _, y, pv, pa = load_predictions(path)
    s = np.asarray(pa) if modality == "audio" else np.asarray(pv)
    return basic_metrics(y, (s >= 0.5).astype(int))["accuracy"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mfcc_preds", required=True)
    ap.add_argument("--w2v_preds", required=True)
    ap.add_argument("--out", default="results/tables/table19_audio_backbone.csv")
    a = ap.parse_args()
    rows = [["MFCC + CNN-LSTM (proposed)", f"{_acc(a.mfcc_preds):.3f}"],
            ["wav2vec 2.0 (fine-tuned)", f"{_acc(a.w2v_preds):.3f}"]]
    save_table_csv(rows, ["Audio Backbone", "Audio-only Acc."], a.out)
    print("\nTable 19 (computed):")
    for r in rows: print("  " + " | ".join(r))


if __name__ == "__main__":
    main()
