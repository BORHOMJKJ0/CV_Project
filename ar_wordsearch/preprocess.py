"""Frame preparation, denoising and ink segmentation."""

from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessConfig, odd_clamp
from .types import Frame, Prep


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def prepare(view: np.ndarray, max_side: int = 640) -> Prep:
    """Build full-resolution gray plus a pixel-centre-mapped preview."""
    gray = to_gray(view)
    h, w = gray.shape[:2]
    if max(h, w) <= max_side:
        small = gray.copy()
        return Prep(gray=gray, small=small, S=np.eye(3, dtype=np.float64))

    scale = max_side / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    small = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    sx = new_w / float(w)
    sy = new_h / float(h)
    S = np.array(
        [[sx, 0.0, (sx - 1.0) / 2.0], [0.0, sy, (sy - 1.0) / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return Prep(gray=gray, small=small, S=S)


def denoise(gray: np.ndarray, config: PreprocessConfig) -> np.ndarray:
    method = config.denoise_method
    if method == "none":
        return gray
    if method == "gaussian":
        k = config.gaussian_ksize | 1
        return cv2.GaussianBlur(gray, (k, k), config.gaussian_sigma)
    if method == "median":
        k = config.median_ksize | 1
        return cv2.medianBlur(gray, k)
    if method == "bilateral":
        return cv2.bilateralFilter(
            gray,
            config.bilateral_d,
            config.bilateral_sigma_color,
            config.bilateral_sigma_space,
        )
    raise ValueError(f"unknown denoise method: {method!r}")


def ink_mask(
    gray: np.ndarray,
    config: PreprocessConfig,
    *,
    pitch: float | None = None,
    method: str | None = None,
) -> np.ndarray:
    """Return a uint8 mask with ink=255 and paper=0.

    Adaptive thresholding is preferred under uneven illumination.  The block
    size scales with cell pitch when one is known.
    """
    method = method or config.threshold_method
    h, w = gray.shape[:2]
    if method == "otsu":
        _, mask = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        return mask
    if method == "adaptive":
        if pitch is not None:
            block = odd_clamp(1.25 * pitch, 15, 101)
        else:
            block = config.adaptive_block
        block = min(block, (min(h, w) - 1) | 1)
        if block < 3:
            _, mask = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            return mask
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            config.adaptive_c,
        )
    raise ValueError(f"unknown threshold method: {method!r}")


def background_normalize(gray: np.ndarray, pitch: float) -> np.ndarray:
    """Flatten smooth illumination changes while keeping local ink contrast."""
    sigma = max(1.0, 0.65 * pitch)
    gray_f = gray.astype(np.float32)
    h, w = gray.shape[:2]
    # A large-sigma Gaussian on the full board is expensive.  Estimate the
    # smooth background on a quarter-resolution copy and upsample it; the
    # result is visually equivalent for illumination correction and much
    # faster on a live frame.
    if sigma > 8.0 and min(h, w) >= 160:
        sw, sh = max(1, w // 4), max(1, h // 4)
        small = cv2.resize(gray_f, (sw, sh), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(
            small,
            (0, 0),
            sigmaX=max(1.0, sigma / 4.0),
            sigmaY=max(1.0, sigma / 4.0),
            borderType=cv2.BORDER_REFLECT,
        )
        background = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        background = cv2.GaussianBlur(
            gray_f, (0, 0), sigmaX=sigma, sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT
        )
    normalized = 220.0 * gray_f / np.maximum(background, 32.0)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def clahe(gray: np.ndarray, clip_limit: float = 2.0, tiles: int = 8) -> np.ndarray:
    operator = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    return operator.apply(gray)


def warped_gray(board_gray: np.ndarray, pitch: int) -> np.ndarray:
    """Ensure a rectified board has a stable canonical pitch."""
    h, w = board_gray.shape[:2]
    target_h = int(round(h / pitch)) * pitch
    target_w = int(round(w / pitch)) * pitch
    if (target_h, target_w) == (h, w):
        return board_gray
    return cv2.resize(board_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)


def prepare_frame(frame: Frame, config: PreprocessConfig) -> Prep:
    return prepare(frame.view, max_side=config.preview_max_side)
