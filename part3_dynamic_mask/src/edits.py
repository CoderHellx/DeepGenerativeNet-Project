"""Local stand-in edits so the parser sees a changed face.

Parts 1 and 2 own the StyleGAN direction. This part only needs one region
of a real face to change, which is what the dynamic mask is re-parsed on
at every step of the real method.

* Eyeglasses: copy the eyeglasses region from a real CelebAMask-HQ photo
  onto a second real photo that does not wear any. That region is an
  attribute the original parse does not have.
* Smile: warp only the mouth. Every other pixel stays identical.
"""

from __future__ import annotations

import cv2
import numpy as np


def _centers_of_pair(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.where(mask)
    if len(xs) < 40:
        raise RuntimeError("mask is too small to split into two eyes")
    midpoint = float(np.median(xs))
    left = xs <= midpoint
    right = ~left
    if int(left.sum()) < 20 or int(right.sum()) < 20:
        raise RuntimeError("mask does not cover both eyes")

    def center(selected: np.ndarray) -> np.ndarray:
        return np.array([xs[selected].mean(), ys[selected].mean()], dtype=np.float32)

    first, second = center(left), center(right)
    if first[0] > second[0]:
        first, second = second, first
    return first, second


def _eye_centers(parsing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _centers_of_pair(np.isin(parsing, [4, 5]))


def _similarity(src_left: np.ndarray, src_right: np.ndarray, dst_left: np.ndarray, dst_right: np.ndarray) -> np.ndarray:
    """2×3 similarity that maps the donor eye line onto the target eye line."""
    src = src_right - src_left
    dst = dst_right - dst_left
    scale = float(np.linalg.norm(dst) / (np.linalg.norm(src) + 1e-6))
    angle = float(np.arctan2(dst[1], dst[0]) - np.arctan2(src[1], src[0]))
    cos_a, sin_a = np.cos(angle) * scale, np.sin(angle) * scale
    rotation = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    affine = np.zeros((2, 3), dtype=np.float32)
    affine[:, :2] = rotation
    affine[:, 2] = dst_left - rotation @ src_left
    return affine


def paste_eyeglasses(
    target_rgb: np.ndarray,
    target_parsing: np.ndarray,
    donor_rgb: np.ndarray,
    donor_parsing: np.ndarray,
    scale_boost: float = 1.15,
    darken: float = 0.75,
) -> np.ndarray:
    """Paste a real eyeglasses region onto a face that is not wearing any.

    The copied pixels are the donor's BiSeNet eyeglasses class. A thin rim
    is invisible to the parser, so the whole lens region is copied, scaled
    slightly past the eyes, and darkened. Those are the pixels the
    CelebAMask-HQ parser calls eyeglasses.
    """
    glasses = donor_parsing == 6
    if int(glasses.sum()) < 200:
        raise RuntimeError("donor parse has no eyeglasses region")

    donor_left, donor_right = _centers_of_pair(glasses)
    target_left, target_right = _eye_centers(target_parsing)
    fitted = _similarity(donor_left, donor_right, target_left, target_right)
    # Grow the frames past the eyes. Scale about the target eye midpoint,
    # otherwise a close-set pair of eyes shrinks the glasses and the parser
    # misses them.
    center = (target_left + target_right) / 2.0
    affine = fitted.copy()
    affine[:, :2] = fitted[:, :2] * scale_boost
    affine[:, 2] = fitted[:, 2] * scale_boost + (1.0 - scale_boost) * center

    height, width = target_rgb.shape[:2]
    warped = cv2.warpAffine(
        donor_rgb, affine, (width, height), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0)
    )
    warped_mask = cv2.warpAffine(
        glasses.astype(np.uint8), affine, (width, height), flags=cv2.INTER_NEAREST, borderValue=0
    )
    edited = target_rgb.copy()
    selected = warped_mask > 0
    edited[selected] = np.clip(warped[selected].astype(np.float32) * darken, 0, 255).astype(np.uint8)
    return edited


def smile_warp(image_rgb: np.ndarray, parsing: np.ndarray, corner_lift: float = 0.32) -> np.ndarray:
    """Raise the mouth corners and leave every other pixel unchanged.

    ``corner_lift`` is a fraction of the mouth height. The displacement is
    smoothed and faded out around the lips, then applied with ``cv2.remap``.
    """
    mouth = np.isin(parsing, [11, 12, 13])
    ys, xs = np.where(mouth)
    if len(xs) < 40:
        raise RuntimeError("BiSeNet did not find a mouth large enough to warp")

    height, width = parsing.shape
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    center_x = 0.5 * (x0 + x1)
    mouth_w = max(1.0, float(x1 - x0))
    mouth_h = max(1.0, float(y1 - y0))

    pad_x = int(round(0.35 * mouth_w))
    pad_y = int(round(0.70 * mouth_h))
    region_x0 = max(0, x0 - pad_x)
    region_x1 = min(width - 1, x1 + pad_x)
    region_y0 = max(0, y0 - pad_y)
    region_y1 = min(height - 1, y1 + pad_y)

    yy, xx = np.mgrid[0:height, 0:width]
    # -1 at the left corner, +1 at the right corner.
    nx = np.clip((xx - center_x) / (mouth_w / 2.0), -1.4, 1.4)
    # Forward motion of the lips: corners go up, the smile widens a little.
    forward_y = -corner_lift * mouth_h * (nx ** 2)
    forward_x = 0.10 * corner_lift * mouth_w * nx

    def _smoothstep(value: np.ndarray) -> np.ndarray:
        value = np.clip(value, 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    fade_x = _smoothstep((xx - region_x0) / max(pad_x, 1)) * _smoothstep(
        (region_x1 - xx) / max(pad_x, 1)
    )
    fade_y = _smoothstep((yy - region_y0) / max(pad_y, 1)) * _smoothstep(
        (region_y1 - yy) / max(pad_y, 1)
    )
    window = (fade_x * fade_y).astype(np.float32)
    outside = (xx < region_x0) | (xx > region_x1) | (yy < region_y0) | (yy > region_y1)
    window[outside] = 0.0

    sigma = max(2.0, 0.12 * mouth_w)
    forward_x = cv2.GaussianBlur((forward_x * window).astype(np.float32), (0, 0), sigmaX=sigma)
    forward_y = cv2.GaussianBlur((forward_y * window).astype(np.float32), (0, 0), sigmaX=sigma)
    window = cv2.GaussianBlur(window, (0, 0), sigmaX=sigma)

    # remap wants the source coordinate of each output pixel, so the forward
    # motion is subtracted.
    map_x = (xx - forward_x).astype(np.float32)
    map_y = (yy - forward_y).astype(np.float32)
    warped = cv2.remap(
        image_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    weight = window[..., None]
    blended = warped.astype(np.float32) * weight + image_rgb.astype(np.float32) * (1.0 - weight)
    out = image_rgb.copy()
    changed = window > 0.02
    out[changed] = np.clip(blended[changed], 0, 255).astype(np.uint8)
    return out
