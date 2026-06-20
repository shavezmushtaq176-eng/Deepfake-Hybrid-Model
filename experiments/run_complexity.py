"""Table 18: params / FLOPs / latency / memory for the loaded models."""
import argparse
import numpy as np
import tensorflow as tf
from deepfake_forensics.complexity import (count_parameters, estimate_flops,
                                           measure_latency, peak_gpu_memory_gb)
from deepfake_forensics.results_io import save_table_csv


def _profile(name, model):
    _, params_m = count_parameters(model)
    flops = estimate_flops(model)
    shape = [1] + list(model.inputs[0].shape[1:])
    x = np.random.rand(*shape).astype("float32")
    lat = measure_latency(lambda z: model.predict(z, verbose=0), x)
    mem = peak_gpu_memory_gb()
    return [name, f"{params_m:.1f}",
            (f"{flops/1e9:.1f}" if flops else "n/a"),
            f"{lat['mean_ms']:.0f}", (f"{mem:.1f}" if mem else "n/a")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_model", required=True)
    ap.add_argument("--audio_model", required=True)
    ap.add_argument("--out", default="results/tables/table18_complexity.csv")
    a = ap.parse_args()
    rows = [_profile("ViT-B/16 video branch", tf.keras.models.load_model(a.video_model)),
            _profile("CNN-LSTM audio branch", tf.keras.models.load_model(a.audio_model))]
    save_table_csv(rows, ["Model/Component", "Params (M)", "FLOPs/frame (G)",
                          "Inference (ms)", "Peak GPU Mem (GB)"], a.out)
    print("\nTable 18 (computed):")
    for r in rows: print("  " + " | ".join(r))


if __name__ == "__main__":
    main()
