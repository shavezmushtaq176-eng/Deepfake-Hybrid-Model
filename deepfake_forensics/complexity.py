"""Parameter / FLOPs / latency / memory profiling for Table 18.

Measured from the actual model and hardware. If a measurement is unavailable in
your environment (e.g. no GPU), the function returns None and says so. No value
is hardcoded.
"""

import time

import numpy as np


def count_parameters(model):
    total = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    return total, total / 1e6


def estimate_flops(model):
    try:
        import tensorflow as tf
        from tensorflow.python.framework.convert_to_constants import (
            convert_variables_to_constants_v2)
        concrete = tf.function(model).get_concrete_function(
            tf.TensorSpec([1] + list(model.inputs[0].shape[1:]), model.inputs[0].dtype))
        frozen = convert_variables_to_constants_v2(concrete)
        opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        flops = tf.compat.v1.profiler.profile(
            graph=frozen.graph, run_meta=tf.compat.v1.RunMetadata(), cmd="op", options=opts)
        return int(flops.total_float_ops) if flops else None
    except Exception as exc:  # pragma: no cover
        print(f"[complexity] FLOPs unavailable: {exc}")
        return None


def measure_latency(predict_fn, sample_input, n_warmup=5, n_runs=50):
    for _ in range(n_warmup):
        predict_fn(sample_input)
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        predict_fn(sample_input)
        times.append((time.perf_counter() - t0) * 1000.0)
    times = np.asarray(times)
    return {"mean_ms": float(times.mean()), "std_ms": float(times.std()),
            "fps": float(1000.0 / times.mean()) if times.mean() > 0 else None}


def peak_gpu_memory_gb():
    try:
        import tensorflow as tf
        if not tf.config.list_physical_devices("GPU"):
            return None
        return float(tf.config.experimental.get_memory_info("GPU:0")["peak"]) / (1024 ** 3)
    except Exception:  # pragma: no cover
        return None
