"""Dual-coordinate (68, 6) facial landmark extractor using MediaPipe FaceMesh.

Columns per landmark:
  0: x_img      - horizontal position in full 224x224 image [0, 1] (for grid_sample)
  1: y_img      - vertical position in full 224x224 image [0, 1] (for grid_sample)
  2: x_bbox     - tight face bounding-box normalized x [0, 1]
  3: y_bbox     - tight face bounding-box normalized y [0, 1]
  4: z_norm     - normalized relative depth [-1, 1]
  5: valid_flag - 1.0 when FaceMesh detected a face, 0.0 on fallback
"""

from pathlib import Path
from typing import Optional, Tuple
import cv2
import mediapipe as mp
import numpy as np

from data.landmark_mapping import DLIB_TO_MP, MP_INDICES_SORTED


class DualCoordLandmarkExtractor:
    """Extract 68 dlib-ordered landmarks in both image space and tight bbox space."""

    def __init__(
        self,
        min_detection_confidence: float = 0.30,
        pad_rescue_px: int = 48,
        mean_landmarks_path: Optional[str] = None,
    ) -> None:
        self.pad_rescue_px = pad_rescue_px
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=min_detection_confidence,
        )
        self._mp_indices = np.array(MP_INDICES_SORTED, dtype=np.int64)
        self._reorder = self._build_reorder_map()

        self._mean_landmarks: Optional[np.ndarray] = None
        if mean_landmarks_path and Path(mean_landmarks_path).exists():
            self._mean_landmarks = np.load(mean_landmarks_path).astype(np.float32)

    @staticmethod
    def _build_reorder_map() -> np.ndarray:
        mp_to_sorted = {mp_idx: pos for pos, mp_idx in enumerate(MP_INDICES_SORTED)}
        reorder = np.zeros(68, dtype=np.int64)
        for dlib_idx, mp_idx in DLIB_TO_MP.items():
            reorder[dlib_idx] = mp_to_sorted[mp_idx]
        return reorder

    def _run_facemesh(self, rgb: np.ndarray) -> Optional[np.ndarray]:
        """Run FaceMesh and return (68, 3) raw [x_frac, y_frac, z] or None."""
        res = self._face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return None
        lms = res.multi_face_landmarks[0].landmark
        pts = np.empty((68, 3), dtype=np.float32)
        for pos, mp_idx in enumerate(self._mp_indices):
            lm = lms[mp_idx]
            pts[pos, 0] = lm.x
            pts[pos, 1] = lm.y
            pts[pos, 2] = lm.z
        return pts[self._reorder]

    def extract(self, image_rgb: np.ndarray) -> Tuple[np.ndarray, str]:
        """Extract (68, 6) landmarks from an aligned RGB image.

        Returns:
            landmarks: float32 array of shape (68, 6)
            status: 'direct', 'pad_rescue', or 'fallback'
        """
        h, w = image_rgb.shape[:2]
        raw = self._run_facemesh(image_rgb)
        status = "direct"

        if raw is None and self.pad_rescue_px > 0:
            pad = self.pad_rescue_px
            padded = cv2.copyMakeBorder(image_rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            raw_pad = self._run_facemesh(padded)
            if raw_pad is not None:
                # Map padded fractional coords back onto original image [0, 1]
                raw = raw_pad.copy()
                raw[:, 0] = (raw_pad[:, 0] * (w + 2 * pad) - pad) / float(w)
                raw[:, 1] = (raw_pad[:, 1] * (h + 2 * pad) - pad) / float(h)
                status = "pad_rescue"

        if raw is None:
            return self._fallback_landmarks(), "fallback"

        x_img = np.clip(raw[:, 0], 0.0, 1.0)
        y_img = np.clip(raw[:, 1], 0.0, 1.0)
        z_raw = raw[:, 2]

        x_bbox = (x_img - x_img.min()) / (x_img.max() - x_img.min() + 1e-8)
        y_bbox = (y_img - y_img.min()) / (y_img.max() - y_img.min() + 1e-8)
        z_norm = ((z_raw - z_raw.min()) / (z_raw.max() - z_raw.min() + 1e-8)) * 2.0 - 1.0

        out = np.zeros((68, 6), dtype=np.float32)
        out[:, 0] = x_img
        out[:, 1] = y_img
        out[:, 2] = x_bbox
        out[:, 3] = y_bbox
        out[:, 4] = z_norm
        out[:, 5] = 1.0
        return out, status

    def _fallback_landmarks(self) -> np.ndarray:
        if self._mean_landmarks is not None and self._mean_landmarks.shape == (68, 6):
            fb = self._mean_landmarks.copy()
            fb[:, 5] = 0.0
            return fb
        return np.zeros((68, 6), dtype=np.float32)

    def close(self) -> None:
        self._face_mesh.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
