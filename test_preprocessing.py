"""Unit tests for preprocessing invariants, EMNIST orientation, and word segmentation."""

import io

import cv2
import numpy as np
import pytest
from PIL import Image

from src.constants import EMNIST_MEAN, EMNIST_STD, MNIST_MEAN, MNIST_STD
from src.datasets import fix_emnist_orientation
from src.preprocessing import (
    BlankImageError,
    InvalidImageError,
    load_image_from_bytes,
    preprocess_character,
    resize_word_for_crnn,
    segment_word,
)


def _draw_synthetic_digit_white_on_black(size: int = 200) -> np.ndarray:
    img = np.zeros((size, size), dtype=np.uint8)
    cv2.putText(img, "7", (45, 165), cv2.FONT_HERSHEY_SIMPLEX, 5.2, 255, 16, cv2.LINE_AA)
    return img


def _draw_synthetic_word_black_on_white(text: str = "HI2") -> np.ndarray:
    img = np.full((140, 420), 255, dtype=np.uint8)
    cv2.putText(img, text, (30, 105), cv2.FONT_HERSHEY_SIMPLEX, 3.0, 0, 10, cv2.LINE_AA)
    return img


def test_preprocess_white_on_black_shape_and_range():
    raw = _draw_synthetic_digit_white_on_black()
    res = preprocess_character(raw, mean=MNIST_MEAN[0], std=MNIST_STD[0], is_drawn=True)
    assert res.image_28x28.shape == (28, 28)
    assert res.image_28x28.dtype == np.uint8
    assert res.tensor_np.shape == (1, 28, 28)
    assert res.tensor_np.dtype == np.float32
    assert set(res.steps.keys()) == {"grayscale", "inverted", "cropped", "resized_20x20", "centered_28x28"}
    # Ensure ink is bright on dark background
    assert res.image_28x28.max() > 180
    assert np.median(res.image_28x28[0, :]) < 20


def test_preprocess_auto_inverts_dark_on_light():
    dark_on_light = 255 - _draw_synthetic_digit_white_on_black()
    res = preprocess_character(dark_on_light, mean=MNIST_MEAN[0], std=MNIST_STD[0], is_drawn=False)
    assert res.image_28x28.shape == (28, 28)
    # Border must be dark after auto-inversion
    assert float(np.median(res.image_28x28[0, :])) < 20.0
    assert int(res.image_28x28.max()) > 180


def test_preprocess_centers_by_mass():
    # Put a tiny dot/stroke in the top-left corner of a large canvas
    img = np.zeros((280, 280), dtype=np.uint8)
    cv2.circle(img, (40, 45), 18, 255, -1)
    res = preprocess_character(img, mean=MNIST_MEAN[0], std=MNIST_STD[0], is_drawn=True)
    ys, xs = np.indices((28, 28), dtype=np.float32)
    total = float(res.image_28x28.sum())
    cx = float((xs * res.image_28x28).sum() / total)
    cy = float((ys * res.image_28x28).sum() / total)
    assert abs(cx - 13.5) <= 1.5
    assert abs(cy - 13.5) <= 1.5


def test_preprocess_blank_raises():
    blank = np.full((200, 200), 255, dtype=np.uint8)
    with pytest.raises(BlankImageError):
        preprocess_character(blank, mean=MNIST_MEAN[0], std=MNIST_STD[0], is_drawn=True)


def test_load_image_transparent_png_composited_white():
    rgba = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
    arr = np.array(rgba)
    arr[25:95, 50:70] = [0, 0, 0, 255]  # black vertical stroke on transparent bg
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    gray = load_image_from_bytes(buf.getvalue())
    assert gray.shape == (120, 120)
    assert int(gray[0, 0]) == 255  # background composited white
    assert int(gray[50, 60]) == 0  # stroke stayed black


def test_load_invalid_bytes_raises():
    with pytest.raises(InvalidImageError):
        load_image_from_bytes(b"not-an-image")


def test_emnist_orientation_fix_is_involution_transpose():
    arr = np.zeros((28, 28), dtype=np.uint8)
    # Asymmetric L-shape
    arr[4:22, 6:9] = 255
    arr[19:22, 6:18] = 255
    transposed = np.transpose(arr, (1, 0))
    fixed_img = fix_emnist_orientation(Image.fromarray(transposed, mode="L"))
    assert np.array_equal(np.array(fixed_img), arr)


def test_word_segmentation_extracts_multiple_characters():
    word = _draw_synthetic_word_black_on_white("A2B")
    crop, segs = segment_word(word, mean=EMNIST_MEAN[0], std=EMNIST_STD[0], is_drawn=False)
    assert crop.ndim == 2
    assert len(segs) == 3
    xs = [s.bbox[0] for s in segs]
    assert xs == sorted(xs)
    for seg in segs:
        assert seg.crop_28x28.shape == (28, 28)
        assert seg.tensor_np.shape == (1, 28, 28)


def test_resize_word_for_crnn_height():
    word = _draw_synthetic_word_black_on_white("TEST")
    out = resize_word_for_crnn(word, target_height=32, is_drawn=False)
    assert out.shape[0] == 32
    assert out.shape[1] >= 8
