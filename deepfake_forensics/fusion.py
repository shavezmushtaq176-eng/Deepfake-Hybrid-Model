"""Interpretable rule-based fusion with ROC-calibrated thresholds.

The manuscript states that the fusion thresholds are derived from validation-set
ROC analysis rather than chosen heuristically. `calibrate_thresholds` performs
that derivation. Run it on your validation predictions and report the values it
returns; the decision rules then use those calibrated values.

The original prototype used fixed 0.95 / 0.6 / 0.1. Those remain the dataclass
defaults ONLY as a fallback; the calibrated values from your data are what the
paper should report. If they differ from 0.95 / 0.6 / 0.1, update the paper.
"""

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import roc_curve


@dataclass
class FusionThresholds:
    high_confidence: float = 0.95   # Pv or Pa above this -> deepfake
    joint_evidence: float = 0.6     # both above this -> deepfake
    genuine: float = 0.1            # both below this -> authentic

    def as_dict(self):
        return asdict(self)


def _op_point_fpr(y, scores, max_fpr):
    fpr, tpr, thr = roc_curve(y, scores)
    ok = np.where(fpr <= max_fpr)[0]
    if len(ok) == 0:
        return float(thr[0])
    return float(thr[ok[np.argmax(tpr[ok])]])


def _op_point_fnr(y, scores, max_fnr):
    fpr, tpr, thr = roc_curve(y, scores)
    fnr = 1.0 - tpr
    ok = np.where(fnr <= max_fnr)[0]
    if len(ok) == 0:
        return float(thr[-1])
    return float(thr[ok[np.argmin(fpr[ok])]])


def _youden(y, scores):
    fpr, tpr, thr = roc_curve(y, scores)
    return float(thr[np.argmax(tpr - fpr)])


def calibrate_thresholds(pv_val, pa_val, y_val, max_fpr=0.02, max_fnr=0.02):
    """Derive the three thresholds from validation probabilities and labels."""
    pv_val = np.asarray(pv_val, float)
    pa_val = np.asarray(pa_val, float)
    y_val = np.asarray(y_val, int)
    high_confidence = max(_op_point_fpr(y_val, pv_val, max_fpr),
                          _op_point_fpr(y_val, pa_val, max_fpr))
    genuine = min(_op_point_fnr(y_val, pv_val, max_fnr),
                  _op_point_fnr(y_val, pa_val, max_fnr))
    joint_evidence = _youden(y_val, 0.5 * (pv_val + pa_val))
    return FusionThresholds(round(float(high_confidence), 3),
                            round(float(joint_evidence), 3),
                            round(float(genuine), 3))


def rule_based_fusion(pv, pa, thresholds: FusionThresholds):
    t = thresholds
    if pv > t.high_confidence or pa > t.high_confidence:
        return {"label": 1, "confidence": float(max(pv, pa)),
                "reason": f"Strong unimodal evidence (> {t.high_confidence})"}
    if pv < t.genuine and pa < t.genuine:
        return {"label": 0, "confidence": float(1 - max(pv, pa)),
                "reason": f"Both strongly authentic (< {t.genuine})"}
    if pv > t.joint_evidence and pa > t.joint_evidence:
        return {"label": 1, "confidence": float((pv + pa) / 2),
                "reason": f"Both moderately fake (> {t.joint_evidence})"}
    return {"label": 0, "confidence": float(1 - max(pv, pa)),
            "reason": "Ambiguous -> conservative Authentic"}


# ---- alternative fusion strategies for the ablation ----
def fusion_or(pv, pa, t=0.5):
    return int(pv > t or pa > t)


def fusion_and(pv, pa, t=0.5):
    return int(pv > t and pa > t)


def fusion_weighted_average(pv, pa, wv=0.5, wa=0.5, t=0.5):
    return int((wv * pv + wa * pa) > t)
