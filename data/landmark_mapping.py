"""MediaPipe 478 -> dlib 68 mapping, flip permutation, and 4 disjoint face regions."""

from typing import Dict, List, Tuple
import numpy as np

# dlib_index -> MediaPipe FaceMesh index
DLIB_TO_MP: Dict[int, int] = {
    # Jaw contour (0-16)
    0: 454, 1: 323, 2: 361, 3: 288, 4: 397, 5: 365, 6: 379,
    7: 378, 8: 152, 9: 149, 10: 148, 11: 176, 12: 140, 13: 215,
    14: 172, 15: 136, 16: 127,
    # Right eyebrow (17-21)
    17: 70, 18: 63, 19: 105, 20: 66, 21: 107,
    # Left eyebrow (22-26)
    22: 336, 23: 296, 24: 334, 25: 293, 26: 300,
    # Nose bridge (27-30)
    27: 168, 28: 197, 29: 195, 30: 4,
    # Nose base (31-35)
    31: 240, 32: 97, 33: 2, 34: 326, 35: 460,
    # Right eye (36-41)
    36: 33, 37: 160, 38: 158, 39: 133, 40: 153, 41: 144,
    # Left eye (42-47)
    42: 362, 43: 385, 44: 387, 45: 263, 46: 373, 47: 380,
    # Outer lips (48-59)
    48: 61, 49: 40, 50: 37, 51: 0, 52: 267, 53: 270,
    54: 291, 55: 321, 56: 314, 57: 17, 58: 84, 59: 91,
    # Inner lips (60-67)
    60: 78, 61: 81, 62: 13, 63: 311, 64: 308, 65: 402, 66: 14, 67: 178,
}

MP_INDICES_SORTED: List[int] = sorted(DLIB_TO_MP.values())

# Four disjoint anatomical regions covering all 68 nodes
REGION_INDICES: Dict[str, List[int]] = {
    "jaw": list(range(0, 17)),
    "brows": list(range(17, 27)),
    "eyes_nose": list(range(27, 48)),
    "mouth": list(range(48, 68)),
}
REGION_ORDER: List[str] = ["jaw", "brows", "eyes_nose", "mouth"]

FLIP_PAIRS: List[Tuple[int, int]] = [
    # Jaw contour pairs matched to actual mirror symmetry of DLIB_TO_MP
    (0, 16), (1, 10), (2, 11), (3, 13), (4, 14), (5, 15), (6, 12), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (31, 35), (32, 34),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (48, 54), (49, 53), (50, 52), (55, 59), (56, 58),
    (60, 64), (61, 63), (65, 67),
]


def build_flip_permutation(n_landmarks: int = 68) -> np.ndarray:
    """Return index permutation for left-right landmark swapping on horizontal flip."""
    perm = np.arange(n_landmarks, dtype=np.int64)
    for i, j in FLIP_PAIRS:
        perm[i] = j
        perm[j] = i
    return perm


FLIP_PERMUTATION: np.ndarray = build_flip_permutation(68)
