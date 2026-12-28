"""Image preprocessing utilities preserving upstream channel/compositing conventions."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageOps


def _to_rgba(image: Image.Image | str | Path) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGBA")
    with Image.open(image) as src:
        return src.convert("RGBA")


def has_meaningful_alpha(image: Image.Image | str | Path) -> bool:
    rgba = _to_rgba(image)
    lo, hi = rgba.getchannel("A").getextrema()
    return lo < hi


def simple_white_bg_cutout(image: Image.Image | str | Path, threshold: int = 248) -> Image.Image:
    """Zero-dependency fallback matte for white-studio upstream images when BiRefNet is unavailable."""
    rgba = _to_rgba(image)
    arr = np.asarray(rgba, dtype=np.uint8).copy()
    lo, hi = arr[..., 3].min(), arr[..., 3].max()
    if lo < hi:
        return rgba
    rgb = arr[..., :3]
    is_bg = (rgb[..., 0] >= threshold) & (rgb[..., 1] >= threshold) & (rgb[..., 2] >= threshold)
    # Flood-fill from border using simple BFS/connected components via cv2.
    import cv2

    mask = is_bg.astype(np.uint8)
    num, labels = cv2.connectedComponents(mask, connectivity=4)
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    border.discard(0)
    bg = np.isin(labels, list(border))
    arr[..., 3] = np.where(bg, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def prepare_image(image: Image.Image | str | Path, *, remove_background: Callable | None = None, size: int = 1536) -> np.ndarray:
    """Exact port of upstream direct3d/utils/image.py:prepare_image.

    Returns (1, 3, size, size) float32 in [0, 1].
    Preserves upstream gray-background compositing and BGR channel reversal quirk.
    """
    rgba_img = _to_rgba(image)
    lo, hi = rgba_img.getchannel("A").getextrema()
    if lo == hi and hi > 0:
        if remove_background is not None:
            rgba_img = _to_rgba(remove_background(rgba_img))
        else:
            rgba_img = simple_white_bg_cutout(rgba_img)
    rgba = np.asarray(rgba_img, dtype=np.uint8)
    fg = rgba[:, :, 3] > 0
    if fg.mean() >= 0.001:
        rows, cols = np.where(fg)
        rgba = rgba[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb = (127.0 * (1.0 - alpha) + rgba[:, :, :3].astype(np.float32) * alpha).astype(np.uint8)
    # Match upstream reference quirk: BGR channel order after compositing.
    bgr = Image.fromarray(rgb[:, :, ::-1], mode="RGB")
    w, h = bgr.size
    side = max(w, h)
    left, top = (side - w) // 2, (side - h) // 2
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(bgr, (left, top))
    resized = canvas.resize((size, size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None]


def prepare_texture_image(
    image: Image.Image | str | Path,
    size: int = 1024,
    *,
    remove_background: Callable | None = None,
) -> np.ndarray:
    """Exact port of upstream direct3d/utils/image.py:prepare_texture_image.

    Keeps RGB order and composites onto black with 1.06x padding.
    """
    rgba = _to_rgba(image)
    alpha = rgba.getchannel("A")
    lo, hi = alpha.getextrema()
    if lo == hi and hi > 0:
        if remove_background is not None:
            rgba = _to_rgba(remove_background(rgba))
        else:
            rgba = simple_white_bg_cutout(rgba)
        alpha = rgba.getchannel("A")
        lo, hi = alpha.getextrema()
    if hi == 0:
        raise ValueError("Texture reference is fully transparent.")
    if lo == hi:
        canvas = ImageOps.pad(rgba, (size, size), method=Image.Resampling.BICUBIC)
    else:
        bbox = alpha.point(lambda v: 255 if v >= 128 else 0).getbbox() or alpha.getbbox()
        fg = rgba.crop(bbox)
        scale = size / (1.06 * max(fg.size))
        nw, nh = (max(1, round(d * scale)) for d in fg.size)
        canvas = Image.new("RGBA", (size, size))
        canvas.paste(fg.resize((nw, nh), Image.Resampling.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    rgb = pixels[..., :3] * pixels[..., 3:4]
    return np.transpose(rgb, (2, 0, 1))[None]


def prepare_vecshape_image(
    image: Image.Image | str | Path,
    canvas_size: int = 1024,
    *,
    remove_background: Callable | None = None,
) -> np.ndarray:
    """Port of upstream vecshape/utils/image.py:prepare_image (white background)."""
    rgba = _to_rgba(image)
    lo, hi = rgba.getchannel("A").getextrema()
    if lo == hi and hi > 0:
        if remove_background is not None:
            rgba = _to_rgba(remove_background(rgba))
        else:
            rgba = simple_white_bg_cutout(rgba)
    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[..., 3]
    rows, cols = np.nonzero(alpha)
    if rows.size >= 0.001 * alpha.size:
        arr = arr[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    cov = arr[..., 3:4].astype(np.float32) / 255.0
    comp = (255.0 * (1.0 - cov) + arr[..., :3].astype(np.float32) * cov).astype(np.uint8)
    rgb = Image.fromarray(comp, mode="RGB")
    side = max(rgb.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    resized = canvas.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[None]
