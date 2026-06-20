"""Video deepfake detector: ViT-B/16 over ELA + DCT forensic composites.

This is the cleaned, packaged version of the author's original video model.
It implements exactly what the manuscript describes:

  * 30 fps frame extraction with JPEG re-encoding,
  * Error Level Analysis (ELA) and Discrete Cosine Transform (DCT) forensic cues
    combined into a 3-channel composite,
  * a ViT-B/16 backbone applied per frame and averaged over 5-frame clips,
  * a per-video probability Pv obtained by averaging clip probabilities.

Nothing here produces a result without a trained model and real video input.
"""

import tempfile

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class VideoDeepfakeDetector:
    def __init__(self, img_size=(224, 224), ela_quality=90, target_fps=30, clip_len=5):
        self.img_size = img_size
        self.ela_quality = ela_quality
        self.target_fps = target_fps
        self.clip_len = clip_len
        self.model = None

    # ---- 30 fps frame extraction with JPEG re-encode ----
    def extract_frames_fixed_fps(self, video_path, max_seconds=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        frames = []
        step_ms = 1000.0 / float(self.target_fps)
        cur_ms = 0.0
        while True:
            cap.set(cv2.CAP_PROP_POS_MSEC, cur_ms)
            ok, frame = cap.read()
            if not ok:
                break
            if max_seconds is not None and (cur_ms / 1000.0) > max_seconds:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, self.img_size, interpolation=cv2.INTER_AREA)
            ok2, enc = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                    [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok2:
                dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
                frame = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            cur_ms += step_ms
        cap.release()
        return frames

    # ---- Error Level Analysis ----
    def ela_image(self, rgb_img, quality=None):
        quality = quality or self.ela_quality
        pil = Image.fromarray(rgb_img).convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=True) as tmp:
            pil.save(tmp.name, "JPEG", quality=quality)
            comp = Image.open(tmp.name).convert("RGB")
        diff = ImageChops.difference(pil, comp)
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema]) or 1
        diff = ImageEnhance.Brightness(diff).enhance(255.0 / max_diff)
        return np.array(diff).astype(np.float32)

    # ---- DCT frequency-domain forensic map ----
    def dct_map(self, rgb_img):
        gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        mag = np.log1p(np.abs(cv2.dct(gray)))
        mag -= mag.min()
        if mag.max() > 0:
            mag /= mag.max()
        mag = (mag * 255.0).astype(np.float32)
        return np.stack([mag, mag, mag], axis=-1)

    # ---- ELA + DCT + luminance composite for the ViT ----
    def build_forensic_rgb(self, rgb_img):
        ela = self.ela_image(rgb_img)
        dct = self.dct_map(rgb_img)
        lum = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        comp = np.stack([ela[..., 0], dct[..., 0], lum], axis=-1) / 255.0
        return np.clip(comp, 0.0, 1.0).astype(np.float32)

    def frames_to_clips(self, frames):
        clips = []
        for i in range(0, len(frames) - self.clip_len + 1):
            clip = [self.build_forensic_rgb(f) for f in frames[i:i + self.clip_len]]
            clips.append(np.stack(clip, axis=0))
        return clips

    # ---- ViT-B/16 backbone over 5-frame clips ----
    def build_model(self, lr=1e-4):
        try:
            import keras_cv
        except ImportError as exc:
            raise ImportError(
                "keras-cv is required for ViT-B/16. Install with `pip install keras-cv`."
            ) from exc
        H, W = self.img_size
        T = self.clip_len
        inp = keras.Input(shape=(T, H, W, 3), name="clip")
        vit = keras_cv.models.VisionTransformer(
            patch_size=16, hidden_size=768, num_layers=12, num_heads=12,
            mlp_dim=3072, dropout_rate=0.1, attention_dropout=0.1,
            include_rescaling=False, include_top=False)
        x = layers.TimeDistributed(vit, name="vit_per_frame")(inp)
        x = layers.GlobalAveragePooling1D(name="temporal_avg")(x)
        x = layers.Dropout(0.2)(x)
        out = layers.Dense(1, activation="sigmoid", name="p_video")(x)
        model = keras.Model(inp, out, name="Video_ViT_5frame_ELA_DCT")
        model.compile(optimizer=keras.optimizers.Adam(lr),
                      loss="binary_crossentropy", metrics=["accuracy"])
        self.model = model
        return model

    def load(self, path):
        self.model = tf.keras.models.load_model(path)
        return self.model

    def predict_video(self, video_path, max_seconds=None):
        if self.model is None:
            raise ValueError("Model not built/loaded.")
        frames = self.extract_frames_fixed_fps(video_path, max_seconds=max_seconds)
        clips = self.frames_to_clips(frames)
        if not clips:
            return 0.5, []
        clip_probs = self.model.predict(np.stack(clips, axis=0), verbose=0).reshape(-1).tolist()
        return float(np.mean(clip_probs)), clip_probs
