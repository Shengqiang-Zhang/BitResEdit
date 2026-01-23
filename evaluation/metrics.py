from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def _to_grayscale_float(image: np.ndarray) -> np.ndarray:
    """Convert an image array to grayscale float32 in [0, 255]."""
    # Normalize input to a single-channel float32 grayscale image.
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    gray = gray.astype(np.float32)
    if gray.max() <= 1.0:
        gray = gray * 255.0
    return np.clip(gray, 0.0, 255.0)


def variance_of_laplacian(image: np.ndarray, ksize: int = 3) -> float:
    """Compute the variance of the Laplacian (focus measure)."""
    # Use Laplacian variance as a scalar sharpness score.
    gray = _to_grayscale_float(image)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=ksize)
    return float(lap.var())


def tenengrad(image: np.ndarray, ksize: int = 3) -> float:
    """Compute Tenengrad (Sobel gradient energy)."""
    # Aggregate squared Sobel gradients as a focus score.
    gray = _to_grayscale_float(image)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=ksize)
    grad_energy = gx * gx + gy * gy
    return float(grad_energy.mean())


def brenner_gradient(image: np.ndarray, shift: int = 2) -> float:
    """Compute the Brenner gradient focus measure."""
    # Compare pixels separated by a fixed shift to estimate sharpness.
    gray = _to_grayscale_float(image)
    if shift <= 0:
        raise ValueError("shift must be a positive integer")
    diff_x = gray[:, shift:] - gray[:, :-shift]
    diff_y = gray[shift:, :] - gray[:-shift, :]
    score = diff_x * diff_x
    score = score.mean() + (diff_y * diff_y).mean()
    return float(score)


def _quantized_normal(angle_rad: float) -> Tuple[int, int]:
    """Quantize gradient direction to 4-connected normal vectors."""
    # Bucket edge normals into 0, 45, 90, 135 degree directions.
    angle_deg = (np.degrees(angle_rad) + 180.0) % 180.0
    if angle_deg < 22.5 or angle_deg >= 157.5:
        return 0, 1  # horizontal normal (dx=1, dy=0)
    if angle_deg < 67.5:
        return -1, 1  # 45 degrees
    if angle_deg < 112.5:
        return 1, 0  # vertical normal (dx=0, dy=1)
    return 1, 1  # 135 degrees


def _edge_widths(
    edge_map: np.ndarray,
    grad_mag: np.ndarray,
    grad_dir: np.ndarray,
    max_edge_width: int,
    mag_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate edge widths for CPBD along gradient normals."""
    # Walk from each edge pixel until gradient magnitude drops below a ratio.
    h, w = edge_map.shape
    coords = np.column_stack(np.nonzero(edge_map))
    widths: list[float] = []
    valid_coords: list[Tuple[int, int]] = []
    for y, x in coords:
        center_mag = grad_mag[y, x]
        if center_mag <= 0:
            continue
        dy, dx = _quantized_normal(grad_dir[y, x])
        threshold = center_mag * mag_ratio

        left = None
        for step in range(1, max_edge_width + 1):
            ny = y - dy * step
            nx = x - dx * step
            if ny < 0 or ny >= h or nx < 0 or nx >= w:
                break
            if grad_mag[ny, nx] <= threshold:
                left = step
                break

        right = None
        for step in range(1, max_edge_width + 1):
            ny = y + dy * step
            nx = x + dx * step
            if ny < 0 or ny >= h or nx < 0 or nx >= w:
                break
            if grad_mag[ny, nx] <= threshold:
                right = step
                break

        if left is None or right is None:
            continue
        widths.append(float(left + right))
        valid_coords.append((y, x))

    return np.asarray(widths, dtype=np.float32), np.asarray(valid_coords, dtype=np.int32)


def _jnb_width_map(contrast: np.ndarray) -> np.ndarray:
    """Compute the just-noticeable-blur (JNB) width map."""
    # Map local contrast to JNB thresholds using standard CPBD bins.
    jnb = np.empty_like(contrast, dtype=np.float32)
    jnb[contrast <= 50] = 5.0
    jnb[(contrast > 50) & (contrast <= 100)] = 3.0
    jnb[contrast > 100] = 2.0
    return jnb


def cpbd(
    image: np.ndarray,
    max_edge_width: int = 12,
    edge_thresh1: int = 100,
    edge_thresh2: int = 200,
    contrast_kernel_size: int = 3,
    mag_ratio: float = 0.1,
    beta: float = 3.6,
) -> float:
    """Compute CPBD (Cumulative Probability of Blur Detection)."""
    # Implement the standard CPBD pipeline with Canny edges and edge widths.
    if max_edge_width <= 0:
        raise ValueError("max_edge_width must be positive")
    if contrast_kernel_size <= 0 or contrast_kernel_size % 2 == 0:
        raise ValueError("contrast_kernel_size must be a positive odd integer")

    gray = _to_grayscale_float(image)
    gray_u8 = gray.astype(np.uint8)

    edge_map = cv2.Canny(gray_u8, edge_thresh1, edge_thresh2, L2gradient=True) > 0
    if not np.any(edge_map):
        return float("nan")

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    grad_dir = np.arctan2(gy, gx)

    widths, coords = _edge_widths(
        edge_map=edge_map,
        grad_mag=grad_mag,
        grad_dir=grad_dir,
        max_edge_width=max_edge_width,
        mag_ratio=mag_ratio,
    )
    if widths.size == 0:
        return float("nan")

    kernel = np.ones((contrast_kernel_size, contrast_kernel_size), dtype=np.uint8)
    local_max = cv2.dilate(gray_u8, kernel)
    local_min = cv2.erode(gray_u8, kernel)
    contrast = (local_max - local_min).astype(np.float32)
    jnb_map = _jnb_width_map(contrast)

    jnb_vals = jnb_map[coords[:, 0], coords[:, 1]]
    valid = jnb_vals > 0
    if not np.any(valid):
        return float("nan")

    ratio = widths[valid] / jnb_vals[valid]
    prob_blur = 1.0 - np.exp(-np.power(ratio, beta))
    cpbd_score = np.mean(prob_blur < 0.63)
    return float(cpbd_score)
