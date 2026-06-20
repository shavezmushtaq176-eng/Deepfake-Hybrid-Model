"""Logic tests (no TF/torch needed): prove the math is data-dependent."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from deepfake_forensics.fusion import calibrate_thresholds, rule_based_fusion
from deepfake_forensics.evaluation import bootstrap_ci, mcnemar_test, basic_metrics
from deepfake_forensics.synchronization import sync_score


def _syn(n=400, seed=1):
    rng = np.random.default_rng(seed)
    y = np.array([i % 2 for i in range(n)])
    pv = np.where(y == 1, rng.normal(0.8, 0.12, n), rng.normal(0.2, 0.12, n)).clip(0, 1)
    pa = np.where(y == 1, rng.normal(0.75, 0.15, n), rng.normal(0.25, 0.15, n)).clip(0, 1)
    return y, pv, pa


def test_thresholds_data_dependent():
    y1, pv1, pa1 = _syn(seed=1); y2, pv2, pa2 = _syn(seed=2)
    assert calibrate_thresholds(pv1, pa1, y1).as_dict() != calibrate_thresholds(pv2*0.5, pa2*0.5, y2).as_dict()


def test_rule_based_separates():
    y, pv, pa = _syn(seed=3)
    thr = calibrate_thresholds(pv, pa, y)
    pred = [rule_based_fusion(v, a, thr)["label"] for v, a in zip(pv, pa)]
    assert basic_metrics(y, pred)["accuracy"] > 0.8


def test_bootstrap_brackets():
    y, pv, _ = _syn(seed=4)
    m, lo, hi = bootstrap_ci(y, (pv >= 0.5).astype(int), n_boot=200)
    assert lo <= m <= hi and 0 <= lo <= hi <= 1


def test_mcnemar_valid():
    y, pv, pa = _syn(seed=5)
    chi, p = mcnemar_test(y, (pa >= 0.5).astype(int), (0.5*(pv+pa) >= 0.5).astype(int))
    assert chi >= 0 and 0 <= p <= 1


def test_sync_range():
    assert -1.0 <= sync_score([0.1,0.2,0.8,0.9], [0.15,0.25,0.7,0.95]) <= 1.0


if __name__ == "__main__":
    for fn in [test_thresholds_data_dependent, test_rule_based_separates,
               test_bootstrap_brackets, test_mcnemar_valid, test_sync_range]:
        fn()
    print("All logic tests passed.")
