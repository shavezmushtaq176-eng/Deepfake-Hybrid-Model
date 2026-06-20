"""Train the CNN-LSTM audio branch on an ASVspoof-style protocol.

This is the author's original training pipeline, packaged. Set the paths and the
protocol edition to whatever you ACTUALLY train on, and ensure the manuscript
names that same edition.
"""
import argparse, os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from deepfake_forensics.audio_model import AudioDeepfakeDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flac_dir", required=True)
    ap.add_argument("--protocol_file", required=True)
    ap.add_argument("--wav_dir", default="processed_audio/wav")
    ap.add_argument("--model_out", default="models/audio_model.h5")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=32)
    a = ap.parse_args()

    det = AudioDeepfakeDetector(sample_rate=16000, clip_seconds=3)
    meta = det.load_protocol(a.protocol_file)
    os.makedirs(a.wav_dir, exist_ok=True)

    X, y = [], []
    for _, r in meta.iterrows():
        src = os.path.join(a.flac_dir, f"{r['file_name']}.flac")
        if not os.path.exists(src):
            continue
        wav = det.convert_to_wav(src, os.path.join(a.wav_dir, f"{r['file_name']}.wav"))
        X.append(det.extract_features(audio_path=wav)); y.append(int(r["label"]))
    X = np.array(X, "float32"); y = np.array(y, "int32")

    # NOTE: the manuscript claims subject/speaker-level separation. A random split
    # is shown here only as a placeholder; replace with a speaker-disjoint split
    # (group by meta['speaker_id']) so the code matches the paper's claim.
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    det.build_model(input_shape=Xtr.shape[1:])
    det.model.fit(Xtr, ytr, validation_data=(Xte, yte),
                  epochs=a.epochs, batch_size=a.batch_size)
    os.makedirs(os.path.dirname(a.model_out) or ".", exist_ok=True)
    det.model.save(a.model_out)
    probs = det.model.predict(Xte, verbose=0).reshape(-1)
    print(classification_report(yte, (probs >= 0.5).astype(int),
                                target_names=["Bonafide", "Spoof"]))
    print(confusion_matrix(yte, (probs >= 0.5).astype(int)))
    print(f"[done] saved audio model -> {a.model_out}")


if __name__ == "__main__":
    main()
