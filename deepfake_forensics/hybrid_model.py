"""Hybrid multimodal detector: loads the trained video and audio branches,
computes Pv and Pa, and applies the interpretable rule-based fusion.

Cleaned from the author's original hybrid script. The fusion thresholds are now
supplied via `FusionThresholds` (defaults 0.95/0.6/0.1) and SHOULD be set to the
values produced by `fusion.calibrate_thresholds` on your validation data, to
match the manuscript's ROC-calibration claim.
"""

import os
import subprocess

import cv2
import librosa
import numpy as np
import tensorflow as tf

from .fusion import FusionThresholds, rule_based_fusion
from .video_model import VideoDeepfakeDetector
from .audio_model import AudioDeepfakeDetector


class HybridMultimodalDetector:
    def __init__(self, video_model_path, audio_model_path,
                 thresholds: FusionThresholds = None,
                 img_size=(224, 224), sample_rate=16000):
        self.thresholds = thresholds or FusionThresholds()
        self.video = VideoDeepfakeDetector(img_size=img_size)
        self.audio = AudioDeepfakeDetector(sample_rate=sample_rate)
        self.video.load(video_model_path)
        self.audio.load(audio_model_path)

    def compute_video_probability(self, video_path):
        return self.video.predict_video(video_path)

    def _extract_audio(self, video_path, out_path="temp_audio.wav"):
        subprocess.call(f'ffmpeg -i "{video_path}" -q:a 0 -map a "{out_path}" -y',
                        shell=True)
        return out_path if os.path.exists(out_path) else None

    def compute_audio_probability(self, video_path):
        wav = self._extract_audio(video_path)
        if not wav:
            return 0.5, []
        pa = self.audio.predict_audio(wav)
        os.remove(wav)
        return pa, [pa]

    def detect(self, video_path):
        pv, pv_trace = self.compute_video_probability(video_path)
        pa, pa_trace = self.compute_audio_probability(video_path)
        decision = rule_based_fusion(pv, pa, self.thresholds)
        return {
            "Pv": pv, "Pa": pa,
            "final_prediction": decision["label"],
            "is_deepfake": bool(decision["label"] == 1),
            "confidence": decision["confidence"],
            "decision_reason": decision["reason"],
        }
