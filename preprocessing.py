"""Training-matched image preprocessing and OpenCV word segmentation."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.constants import IMAGE_SIZE, INNER_BOX_SIZE


class BlankImageError(ValueError):
    """Raised when an input canvas or image contains no detectable foreground ink."""


class InvalidImageError(ValueError):
    """Raised when input bytes cannot be decoded into a valid image."""


@dataclass
class PreprocessResult:
    """Outputs of preprocessing a single character image."""

    tensor_np: np.ndarray  # shape (1, 28, 28), float32 normalized
    image_28x28: np.ndarray  # shape (28, 28), uint8 white-on-black [0..255]
    steps: Dict[str, str]  # step_name -> data URL PNG


@dataclass
class SegmentedChar:
    """A single character segmented from a word image."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h) in normalized grayscale word image
    crop_28x28: np.ndarray  # shape (28, 28), uint8 white-on-black
    tensor_np: np.ndarray  # shape (1, 28, 28), float32 normalized
    space_before: bool = False


def image_to_data_url(img: np.ndarray, scale: int = 1) -> str:
    """Encode a uint8 grayscale or RGB numpy image as a PNG base64 data URL."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr)
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_image_from_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes into a grayscale uint8 numpy array.

    Handles transparent PNGs (composited onto white background) and EXIF orientation.
    """
    if not data:
        raise InvalidImageError("Image payload is empty.")
    try:
        pil = Image.open(io.BytesIO(data))
        pil = ImageOps.exif_transpose(pil)
        if pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info):
            rgba = pil.convert("RGBA")
            # Composite onto white background so dark ink stays dark and white ink can be detected cleanly
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            composited = Image.alpha_composite(bg, rgba)
            gray = composited.convert("L")
        else:
            gray = pil.convert("L")
        return np.array(gray, dtype=np.uint8)
    except Exception as exc:
        raise InvalidImageError(f"Could not decode image: {exc}") from exc


def load_image_from_data_url(data_url: str) -> np.ndarray:
    """Decode a base64 data URL or raw base64 string into a grayscale uint8 numpy array."""
    if not data_url or not isinstance(data_url, str):
        raise InvalidImageError("Image data URL is missing.")
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception as exc:
        raise InvalidImageError(f"Invalid base64 image data: {exc}") from exc
    return load_image_from_bytes(raw)


def _auto_invert_to_white_on_black(gray: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Invert dark-on-light images so ink is bright (255) on dark background (0).

    Uses border median rather than global mean so thick strokes or small crops
    don't confuse foreground/background polarity.
    """
    h, w = gray.shape
    border_pixels = np.concatenate([
        gray[0, :],
        gray[h - 1, :],
        gray[:, 0],
        gray[:, w - 1],
    ])
    border_median = float(np.median(border_pixels))
    # If border is bright (> 127), background is light -> invert so strokes are bright
    if border_median > 127.0:
        return (255 - gray), True
    return gray.copy(), False


def _clean_foreground(binary_src: np.ndarray, is_drawn: bool = False) -> np.ndarray:
    """Suppress background noise while preserving smooth anti-aliased strokes."""
    arr = binary_src.copy()
    if is_drawn:
        # Canvas drawings have clean contrast; apply gentle floor to kill faint artifacts
        arr[arr < 18] = 0
        return arr

    # For uploaded photos/scans: normalize background lighting & apply Otsu soft mask
    blur = cv2.GaussianBlur(arr, (3, 3), 0)
    # Remove uneven lighting via mild background estimation when image is large enough
    if min(arr.shape) >= 48:
        k = max(15, (min(arr.shape) // 3) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg = cv2.morphologyEx(blur, cv2.MORPH_OPEN, kernel)
        # Only subtract if background actually has non-zero variation
        if float(bg.max()) > 30:
            diff = cv2.subtract(blur, bg)
            if int(diff.max()) > 25:
                blur = diff

    # Contrast stretch gently if low-contrast photo
    p_low, p_high = float(np.percentile(blur, 5)), float(np.percentile(blur, 99.5))
    if p_high - p_low > 20:
        stretched = np.clip((blur.astype(np.float32) - p_low) * (255.0 / (p_high - p_low)), 0, 255).astype(np.uint8)
    else:
        stretched = blur

    thresh_val, mask = cv2.threshold(stretched, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Dilate mask slightly to preserve anti-aliased stroke edges
    if thresh_val < 5:
        mask = (stretched > 20).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    # Remove tiny isolated specks relative to image area
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        min_keep = max(8, int(max_area * 0.015))
        keep_mask = np.zeros_like(mask)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_keep:
                keep_mask[labels == lbl] = 255
        mask = keep_mask

    cleaned = np.where(mask > 0, stretched, 0).astype(np.uint8)
    return cleaned


def _crop_to_ink(img: np.ndarray, pad_ratio: float = 0.05) -> np.ndarray:
    """Crop tightly around non-zero ink pixels."""
    coords = cv2.findNonZero((img > 20).astype(np.uint8))
    if coords is None:
        raise BlankImageError("No handwritten character detected. Please draw or upload a clearer mark.")
    x, y, w, h = cv2.boundingRect(coords)
    if w < 2 or h < 2:
        raise BlankImageError("Detected mark is too small to classify.")
    pad = max(1, int(round(max(w, h) * pad_ratio)))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img.shape[1], x + w + pad)
    y1 = min(img.shape[0], y + h + pad)
    return img[y0:y1, x0:x1]


def _resize_aspect_to_box(cropped: np.ndarray, box_size: int = INNER_BOX_SIZE) -> np.ndarray:
    """Resize cropped character to fit within box_size x box_size preserving aspect ratio."""
    h, w = cropped.shape
    scale = box_size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)
    # Optional slight normalization so strokes match MNIST/EMNIST dynamic range
    max_val = float(resized.max())
    if max_val > 0 and max_val < 200:
        resized = np.clip(resized.astype(np.float32) * (255.0 / max_val), 0, 255).astype(np.uint8)
    return resized


def _center_by_mass_on_canvas(resized: np.ndarray, canvas_size: int = IMAGE_SIZE) -> np.ndarray:
    """Place resized character on a 28x28 canvas centered by center of mass."""
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    h, w = resized.shape
    y_off = (canvas_size - h) // 2
    x_off = (canvas_size - w) // 2
    canvas[y_off:y_off + h, x_off:x_off + w] = resized

    # Compute center of mass (intensity-weighted centroid)
    total = float(canvas.sum())
    if total > 0:
        ys, xs = np.indices(canvas.shape, dtype=np.float32)
        cy = float((ys * canvas).sum() / total)
        cx = float((xs * canvas).sum() / total)
        target = (canvas_size - 1) / 2.0
        shift_x = float(np.clip(round(target - cx), -4, 4))
        shift_y = float(np.clip(round(target - cy), -4, 4))
        if shift_x != 0 or shift_y != 0:
            mat = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(
                canvas,
                mat,
                (canvas_size, canvas_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
    return canvas


def preprocess_character(
    gray: np.ndarray,
    mean: float,
    std: float,
    is_drawn: bool = False,
    capture_steps: bool = True,
) -> PreprocessResult:
    """Full training-matched preprocessing pipeline for a single character.

    Steps:
      1. Grayscale input
      2. Smart invert to white-on-black if background is light
      3. Foreground cleanup / denoising
      4. Crop bounding box around ink
      5. Resize to fit 20x20 preserving aspect ratio
      6. Center by mass on 28x28 canvas
      7. Normalize to float32 tensor (1, 28, 28)
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)

    # Check completely empty image fast
    if gray.size == 0:
        raise BlankImageError("Image is empty.")

    inverted, was_inverted = _auto_invert_to_white_on_black(gray)
    cleaned = _clean_foreground(inverted, is_drawn=is_drawn)

    # Check ink density after cleanup
    if int((cleaned > 20).sum()) < 4:
        raise BlankImageError("No character found on the canvas. Please draw larger or darker strokes.")

    # Subtle stroke thickening for very thin uploaded/canvas strokes on huge canvases
    max_dim = max(cleaned.shape)
    if is_drawn and max_dim >= 200:
        # Downscale carefully first? Actually cropping and INTER_AREA resizing preserves stroke weight cleanly;
        # we only dilate slightly if strokes occupy very little of their bounding box.
        cropped_probe = _crop_to_ink(cleaned)
        ink_frac = float((cropped_probe > 30).sum()) / float(max(1, cropped_probe.size))
        if ink_frac < 0.08:
            cleaned = cv2.dilate(cleaned, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)

    cropped = _crop_to_ink(cleaned)
    resized_20 = _resize_aspect_to_box(cropped, box_size=INNER_BOX_SIZE)
    centered_28 = _center_by_mass_on_canvas(resized_20, canvas_size=IMAGE_SIZE)

    tensor_np = (centered_28.astype(np.float32) / 255.0 - mean) / std
    tensor_np = tensor_np[np.newaxis, :, :].astype(np.float32)

    steps: Dict[str, str] = {}
    if capture_steps:
        def _thumb(arr: np.ndarray, target: int = 160) -> str:
            h, w = arr.shape
            scale_f = min(target / max(1, w), target / max(1, h))
            nw = max(1, int(round(w * scale_f)))
            nh = max(1, int(round(h * scale_f)))
            if arr.shape == (IMAGE_SIZE, IMAGE_SIZE):
                return image_to_data_url(arr, scale=6)
            if max(arr.shape) <= 28:
                return image_to_data_url(arr, scale=max(1, int(round(scale_f))))
            resized_disp = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA if scale_f < 1 else cv2.INTER_CUBIC)
            return image_to_data_url(resized_disp)

        steps = {
            "grayscale": _thumb(gray),
            "inverted": _thumb(cleaned) if was_inverted else _thumb(cleaned),
            "cropped": _thumb(cropped),
            "resized_20x20": image_to_data_url(resized_20, scale=6),
            "centered_28x28": image_to_data_url(centered_28, scale=6),
        }

    return PreprocessResult(
        tensor_np=tensor_np,
        image_28x28=centered_28,
        steps=steps,
    )


def prepare_word_binary(gray: np.ndarray, is_drawn: bool = False) -> np.ndarray:
    """Convert a word image to a clean white-on-black uint8 grayscale array."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    inverted, _ = _auto_invert_to_white_on_black(gray)
    cleaned = _clean_foreground(inverted, is_drawn=is_drawn)
    if int((cleaned > 20).sum()) < 8:
        raise BlankImageError("No handwritten word detected. Please draw or upload clearer text.")
    return cleaned


def _merge_overlapping_boxes(boxes: List[Tuple[int, int, int, int]], img_h: int) -> List[Tuple[int, int, int, int]]:
    """Merge vertically stacked parts of the same letter (e.g., dotted 'i'/'j' or broken strokes)."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    merged: List[Tuple[int, int, int, int]] = [boxes[0]]
    for (x, y, w, h) in boxes[1:]:
        px, py, pw, ph = merged[-1]
        # Horizontal overlap ratio relative to smaller width
        overlap = max(0, min(px + pw, x + w) - max(px, x))
        min_w = max(1, min(pw, w))
        cx_dist = abs((x + w / 2.0) - (px + pw / 2.0))
        same_col = (overlap / min_w > 0.35) or (cx_dist < 0.35 * max(pw, w) and min(h, ph) < 0.35 * max(h, ph))
        # Also merge if one box is a small dot/bar floating vertically near another
        small_piece = (h < 0.32 * img_h and w < 0.45 * max(pw, ph)) or (ph < 0.32 * img_h and pw < 0.45 * max(w, h))
        if same_col and (overlap > 0 or small_piece):
            nx = min(px, x)
            ny = min(py, y)
            nx2 = max(px + pw, x + w)
            ny2 = max(py + ph, y + h)
            merged[-1] = (nx, ny, nx2 - nx, ny2 - ny)
        else:
            merged.append((x, y, w, h))
    return merged


def _split_wide_box(word_img: np.ndarray, box: Tuple[int, int, int, int], median_w: float) -> List[Tuple[int, int, int, int]]:
    """Split touching characters using vertical projection valleys when a box is unusually wide."""
    x, y, w, h = box
    if median_w <= 0 or w <= 1.85 * max(median_w, h * 0.65):
        return [box]
    # Estimate number of merged characters
    est_chars = max(2, int(round(w / max(median_w, h * 0.65))))
    sub = word_img[y:y + h, x:x + w]
    proj = sub.sum(axis=0).astype(np.float32)
    # Smooth vertical projection
    if len(proj) >= 7:
        proj = np.convolve(proj, np.ones(5) / 5.0, mode="same")

    cuts = [0]
    for k in range(1, est_chars):
        expected = int(round(w * k / est_chars))
        search_r = max(4, int(w / (est_chars * 3.0)))
        lo = max(cuts[-1] + 4, expected - search_r)
        hi = min(w - 4, expected + search_r)
        if lo < hi:
            valley = lo + int(np.argmin(proj[lo:hi]))
            cuts.append(valley)
    cuts.append(w)

    result = []
    for i in range(len(cuts) - 1):
        cx0, cx1 = cuts[i], cuts[i + 1]
        if cx1 - cx0 >= 3:
            result.append((x + cx0, y, cx1 - cx0, h))
    return result if result else [box]


def segment_word(
    gray: np.ndarray,
    mean: float,
    std: float,
    is_drawn: bool = False,
) -> Tuple[np.ndarray, List[SegmentedChar]]:
    """Segment a single-line handwritten word into individual 28x28 character crops."""
    cleaned = prepare_word_binary(gray, is_drawn=is_drawn)
    # Crop vertically/horizontally to overall word bounds with modest padding
    coords = cv2.findNonZero((cleaned > 20).astype(np.uint8))
    if coords is None:
        raise BlankImageError("No handwritten word detected.")
    wx, wy, ww, wh = cv2.boundingRect(coords)
    pad = max(4, int(0.08 * wh))
    wx0 = max(0, wx - pad)
    wy0 = max(0, wy - pad)
    wx1 = min(cleaned.shape[1], wx + ww + pad)
    wy1 = min(cleaned.shape[0], wy + wh + pad)
    word_crop = cleaned[wy0:wy1, wx0:wx1]

    # Connected components with slight binary threshold
    mask = (word_crop > 25).astype(np.uint8) * 255
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    raw_boxes: List[Tuple[int, int, int, int]] = []
    img_h, img_w = word_crop.shape
    min_area = max(12, int(0.0008 * img_h * img_w))
    for lbl in range(1, num_labels):
        bx = int(stats[lbl, cv2.CC_STAT_LEFT])
        by = int(stats[lbl, cv2.CC_STAT_TOP])
        bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area and (bh >= 4 or bw >= 4):
            raw_boxes.append((bx, by, bw, bh))

    if not raw_boxes:
        raise BlankImageError("Could not segment any characters from the word image.")

    merged_boxes = _merge_overlapping_boxes(raw_boxes, img_h)
    widths = [b[2] for b in merged_boxes]
    median_w = float(np.median(widths)) if widths else 0.0

    final_boxes: List[Tuple[int, int, int, int]] = []
    for box in merged_boxes:
        final_boxes.extend(_split_wide_box(word_crop, box, median_w))

    # Sort left to right and detect word spaces
    final_boxes.sort(key=lambda b: b[0])
    gaps = [
        final_boxes[i][0] - (final_boxes[i - 1][0] + final_boxes[i - 1][2])
        for i in range(1, len(final_boxes))
    ]
    positive_gaps = [g for g in gaps if g > 0]
    median_gap = float(np.median(positive_gaps)) if positive_gaps else 0.0
    avg_w = float(np.median([b[2] for b in final_boxes])) if final_boxes else 10.0
    space_thresh = max(avg_w * 0.75, median_gap * 2.1, 10.0)

    chars: List[SegmentedChar] = []
    for idx, (bx, by, bw, bh) in enumerate(final_boxes):
        # Extract from grayscale cleaned word image (preserving smooth anti-aliasing)
        p = 2
        x0, y0 = max(0, bx - p), max(0, by - p)
        x1, y1 = min(word_crop.shape[1], bx + bw + p), min(word_crop.shape[0], by + bh + p)
        patch = word_crop[y0:y1, x0:x1]
        if int((patch > 20).sum()) < 4:
            continue
        cropped = _crop_to_ink(patch, pad_ratio=0.05)
        resized = _resize_aspect_to_box(cropped, box_size=INNER_BOX_SIZE)
        canvas = _center_by_mass_on_canvas(resized, canvas_size=IMAGE_SIZE)
        tensor_np = ((canvas.astype(np.float32) / 255.0 - mean) / std)[np.newaxis, :, :].astype(np.float32)
        space_before = False
        if idx > 0:
            gap = bx - (final_boxes[idx - 1][0] + final_boxes[idx - 1][2])
            if gap > space_thresh:
                space_before = True
        chars.append(
            SegmentedChar(
                bbox=(bx, by, bw, bh),
                crop_28x28=canvas,
                tensor_np=tensor_np,
                space_before=space_before,
            )
        )

    if not chars:
        raise BlankImageError("No valid character segments remained after cleanup.")

    return word_crop, chars


def resize_word_for_crnn(gray: np.ndarray, target_height: int = 32, max_width: int = 384, is_drawn: bool = False) -> np.ndarray:
    """Prepare a white-on-black word image of height 32 for the experimental CRNN model."""
    cleaned = prepare_word_binary(gray, is_drawn=is_drawn)
    coords = cv2.findNonZero((cleaned > 20).astype(np.uint8))
    if coords is None:
        raise BlankImageError("No handwritten word detected.")
    wx, wy, ww, wh = cv2.boundingRect(coords)
    pad = max(3, int(0.1 * wh))
    crop = cleaned[
        max(0, wy - pad):min(cleaned.shape[0], wy + wh + pad),
        max(0, wx - pad):min(cleaned.shape[1], wx + ww + pad),
    ]
    h, w = crop.shape
    scale = target_height / float(max(1, h))
    new_w = max(8, min(max_width, int(round(w * scale))))
    resized = cv2.resize(crop, (new_w, target_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return resized
