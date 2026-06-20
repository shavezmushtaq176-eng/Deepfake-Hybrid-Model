"""Audio deepfake detector: CNN-LSTM over MFCC + delta + delta-delta + ZCR.

Cleaned, packaged version of the author's original audio model. Implements the
manuscript's audio branch:

  * WAV @ 16 kHz, 25 ms window, 10 ms hop,
  * 13 MFCC + delta + delta-delta (39) + zero-crossing rate (1) = 40 features/frame,
  * CNN -> LSTM -> dense, sigmoid output Pa.

IMPORTANT (dataset honesty): the metadata loader below follows the ASVspoof
protocol format. Set `protocol_edition` to whatever you actually trained on and
make sure the manuscript names the SAME edition. Do not label experiments run on
one edition as another.
"""

import os

import numpy as np
import librosa
import soundfile as sf

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dropout, LSTM, Dense


class AudioDeepfakeDetector:
    def __init__(self, sample_rate=16000, clip_seconds=3):
        self.sample_rate = sample_rate
        self.clip_seconds = clip_seconds
        self.n_mfcc = 13
        self.win_length = int(0.025 * sample_rate)
        self.hop_length = int(0.010 * sample_rate)
        self.n_fft = 512
        self.model = None

    # ---- protocol loader (ASVspoof-style: speaker file system bonafide/spoof) ----
    @staticmethod
    def load_protocol(protocol_file):
        import pandas as pd
        cols = ["speaker_id", "file_name", "system_id", "spoofed"]
        df = pd.read_csv(protocol_file, sep=r"\s+", header=None, names=cols)
        df["label"] = df["spoofed"].apply(lambda x: 0 if str(x).lower() == "bonafide" else 1)
        return df

    def convert_to_wav(self, src_path, wav_path):
        if os.path.exists(wav_path):
            return wav_path
        audio, _ = librosa.load(src_path, sr=self.sample_rate, mono=True)
        sf.write(wav_path, audio, self.sample_rate)
        return wav_path

    # ---- 40-dim per-frame features ----
    def extract_features(self, audio_path=None, audio_signal=None):
        if audio_signal is None:
            if audio_path is None:
                raise ValueError("Provide audio_path or audio_signal")
            audio_signal, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        target = int(self.clip_seconds * self.sample_rate)
        audio_signal = (np.pad(audio_signal, (0, target - len(audio_signal)))
                        if len(audio_signal) < target else audio_signal[:target])
        mfcc = librosa.feature.mfcc(y=audio_signal, sr=self.sample_rate, n_mfcc=self.n_mfcc,
                                    n_fft=self.n_fft, hop_length=self.hop_length,
                                    win_length=self.win_length, center=True)
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)
        mfcc_all = np.vstack([mfcc, d1, d2])
        zcr = librosa.feature.zero_crossing_rate(y=audio_signal, hop_length=self.hop_length,
                                                  frame_length=self.win_length, center=True)
        T = min(mfcc_all.shape[1], zcr.shape[1])
        feats = np.vstack([mfcc_all[:, :T], zcr[:, :T]]).T.astype(np.float32)
        feats = (feats - feats.mean(0, keepdims=True)) / (feats.std(0, keepdims=True) + 1e-6)
        return feats

    # ---- CNN -> LSTM ----
    def build_model(self, input_shape, lr=1e-3):
        model = Sequential([
            Conv1D(64, 3, activation="relu", padding="same", input_shape=input_shape),
            MaxPooling1D(2),
            Conv1D(128, 3, activation="relu", padding="same"),
            MaxPooling1D(2),
            Dropout(0.3),
            LSTM(256, return_sequences=False),
            Dropout(0.5),
            Dense(128, activation="relu"),
            Dense(1, activation="sigmoid"),
        ])
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
                      loss="binary_crossentropy", metrics=["accuracy"])
        self.model = model
        return model

    def load(self, path):
        self.model = tf.keras.models.load_model(path)
        return self.model

    def predict_audio(self, audio_path):
        if self.model is None:
            raise ValueError("Model not trained/loaded.")
        feats = self.extract_features(audio_path=audio_path)
        return float(self.model.predict(np.expand_dims(feats, 0), verbose=0)[0][0])
