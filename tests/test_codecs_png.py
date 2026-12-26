"""Lossless png rgb storage (fmt="png"): byte-exact round trip, verbatim png
bytes, non-RGB8 png normalised, rig size check from the png IHDR."""
import cv2
import numpy as np
import pytest

from h5scene import H5Cam
from h5scene.codecs import (decode_rgb, encode_rgb, img_hw, is_png, normalize_img_array,
                            normalize_img_bytes, png_hw)


def _noise(T=3, H=24, W=40, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (T, H, W, 3), dtype=np.uint8)


def test_png_encode_is_lossless_rgb():
    img = _noise(1)[0]
    b = encode_rgb(img, fmt="png")
    assert is_png(b) and png_hw(b) == img.shape[:2] == img_hw(b)
    assert np.array_equal(decode_rgb(b), img)          # exact, RGB order kept


def test_set_rgb_png_roundtrip_exact(tmp_path):
    rgb = _noise()
    p = tmp_path / "c.h5"
    with H5Cam.create(p, 3, 1, 24, 40) as cam:
        cam.set_rgb(rgb, fmt="png")
    with H5Cam.open(p) as cam:
        for t in range(3):
            assert is_png(cam.img_bytes(t, 0))
            assert np.array_equal(cam.rgb(t, 0), rgb[t])


def test_png_bytes_kept_verbatim_and_jpg_default_unchanged():
    img = _noise(1)[0]
    pb = encode_rgb(img, fmt="png")
    _, _, out = normalize_img_bytes([pb], fmt="png")
    assert out[0] == pb
    _, _, out = normalize_img_bytes([pb])               # default: png -> jpg q95 (unchanged)
    assert not is_png(out[0])
    _, _, out = normalize_img_array(img)                # default stays jpg q95
    assert not is_png(out[0])


def test_non_rgb8_png_normalised_to_rgb_png():
    img = _noise(1)[0]
    bgra = cv2.cvtColor(img[..., ::-1], cv2.COLOR_BGR2BGRA)
    b = cv2.imencode(".png", bgra)[1].tobytes()
    _, _, out = normalize_img_bytes([b], fmt="png")
    assert is_png(out[0]) and out[0] != b
    assert np.array_equal(decode_rgb(out[0]), img)


def test_bad_fmt_rejected():
    with pytest.raises(ValueError):
        normalize_img_array(_noise(1)[0], fmt="webp")


def test_write_frame_png(tmp_path):
    rgb = _noise(2)
    p = tmp_path / "w.h5"
    with H5Cam.create(p, 2, 1, 24, 40) as cam:
        cam.allocate(sections=("img",))
        for t in range(2):
            cam.write_frame(t, 0, rgb=rgb[t], rgb_fmt="png")
    with H5Cam.open(p) as cam:
        assert np.array_equal(cam.rgb(1, 0), rgb[1])
