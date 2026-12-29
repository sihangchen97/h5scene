"""rgb section: jpg q<=95 (default) or lossless png encoding + cv2/libjpeg
quality detection (DQT fingerprint) + rgb input normalization, ONE entry per input kind
(normalize_img_array / normalize_img_bytes / normalize_img_paths). THE ONE
place cv2's colour order lives: public API in and out is RGB; cv2's BGR is
converted at the boundary (encode: RGB -> BGR; decode: BGR -> RGB), so the
stored jpgs carry RGB in every tool that reads them and a red png file
input reads back red.
"""
import os
from pathlib import Path

import cv2
import numpy as np

JPG_QUALITY = 95  # canonical rgb encoding: jpg q95 (see docs/compression.md)
PNG_COMPRESSION = 3  # lossless; cv2 zlib level (speed/size only, never quality)
RGB_FORMATS = ("jpg", "png")  # what an ARRAY can be stored as: jpg q<=95 (lossy) | png (lossless)
FILE_FORMATS = (*RGB_FORMATS, "keep")  # for image bytes / files also: the original bytes, never re-encoded
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _check_fmt(fmt, allowed=RGB_FORMATS):
    if fmt == "keep" and "keep" not in allowed:
        raise ValueError('fmt="keep" stores the original bytes of an image file: use set_rgb_paths / set_rgb_bytes. '
                         'An array has no file; use fmt="png" (lossless) or "jpg" (q95)')
    if fmt not in allowed:
        raise ValueError(f"rgb fmt must be one of {allowed}, got {fmt!r}")


def is_png(data):
    return bytes(data[:8]) == _PNG_SIG


def png_hw(data):
    """(H, W) of a PNG from its IHDR chunk alone (no decode), else None."""
    b = bytes(data[:33])
    if len(b) < 24 or b[:8] != _PNG_SIG or b[12:16] != b"IHDR":
        return None
    return int.from_bytes(b[20:24], "big"), int.from_bytes(b[16:20], "big")


def _png_is_rgb8(data):
    """IHDR bit depth 8 + colour type 2 (truecolour RGB, no alpha)."""
    b = bytes(data[:33])
    return len(b) >= 26 and b[24] == 8 and b[25] == 2


def img_hw(data):
    """(H, W) of a stored frame (jpg SOF or png IHDR, no decode), else None."""
    return png_hw(data) if is_png(data) else jpeg_hw(data)


# ---- the DQT fingerprint (cv2/libjpeg quality detection) ----
def jpeg_dqt_tables(data):
    """JPEG quantization tables (DQT segments) as a tuple of bytes, or None
    if data is not a JPEG file with standard 8-bit DQTs."""
    b = np.frombuffer(data, np.uint8)
    if len(b) < 4 or b[0] != 0xFF or b[1] != 0xD8:
        return None
    tables, i = [], 2
    while i + 4 <= len(b):
        m = int(b[i]) * 256 + int(b[i + 1])
        if m == 0xFFDA:  # SOS: entropy-coded scan follows, stop
            break
        ln = int(b[i + 2]) * 256 + int(b[i + 3])
        if m == 0xFFDB and ln >= 4:
            tables.append(bytes(b[i + 4:i + 4 + ln - 2].tolist()))
        i += 2 + ln
    return tuple(tables) or None


_QFP = None  # lazy fingerprint: cv2 DQT tables for a fixed set of qualities


def _qfp():
    global _QFP
    if _QFP is None:
        # cv2/libjpeg quant tables are encoder-specific (not the ISO base),
        # so match against what cv2 itself produces — exact for cv2 files.
        ref = np.random.default_rng(0).integers(0, 256, (16, 16, 3)).astype(np.uint8)
        _QFP = {q: jpeg_dqt_tables(cv2.imencode(".jpg", ref,
                                                [int(cv2.IMWRITE_JPEG_QUALITY), q])[1])
                for q in (1, 20, 50, 70, 90, 95, 99, 100)}
    return _QFP


def jpeg_quality(data):
    """Detected cv2/libjpeg quality of a JPEG (int), else None.

    None means: not a JPEG, or a JPEG whose DQT tables are not in the
    cv2 fingerprint (a non-cv2 encoder, or a cv2 quality we didn't
    fingerprint, e.g. q80) — stored/kept bytes are only verbatim for
    q ∈ {1, 20, 50, 70, 90, 95}; everything else is re-encoded at q95."""
    t = jpeg_dqt_tables(data)
    if not t:
        return None
    for q, sig in _qfp().items():
        if t == sig:
            return q
    return None


# ---- encode / decode (the colour-order boundary) ----
def encode_rgb(img, quality=JPG_QUALITY, fmt="jpg"):
    """One RGB (H, W, 3) uint8 -> jpg (q=quality) or lossless png bytes
    (cv2 encodes BGR internally)."""
    _check_fmt(fmt)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if fmt == "png":
        ok, buf = cv2.imencode(".png", bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), PNG_COMPRESSION])
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok or buf is None:
        raise ValueError(f"cv2.imencode failed for an image of shape {img.shape}")
    return buf.tobytes()


def decode_rgb(b):
    """jpg/image bytes -> RGB (H, W, 3) uint8 (cv2 decodes BGR internally)."""
    img = cv2.imdecode(np.frombuffer(bytes(b), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a decodable image")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def jpeg_hw(data):
    """(H, W) of a JPEG from its SOF marker alone (no decode): None if the
    data is not a JPEG (or has no SOF before SOS). For cheap size checks."""
    b = np.frombuffer(bytes(data), np.uint8)
    if len(b) < 4 or b[0] != 0xFF or b[1] != 0xD8:
        return None
    i = 2
    while i + 4 <= len(b):
        m = int(b[i]) * 256 + int(b[i + 1])
        if m == 0xFFDA:                                 # SOS: no SOF seen
            return None
        # SOF0-SOF15 EXCEPT C4 (DHT), C8 (JPG) and CC (DAC) — those are
        # other markers with a different layout, and some encoders put a DHT
        # before the SOF; treating them as SOF would read a wrong size.
        if m in (0xFFC0, 0xFFC1, 0xFFC2, 0xFFC3, 0xFFC5, 0xFFC6, 0xFFC7,
                 0xFFC9, 0xFFCA, 0xFFCB, 0xFFCD, 0xFFCE, 0xFFCF):
            # SOF segment: len(2) precision(1) H(2) W(2) ncomp(1) — at i+4..i+9
            if i + 10 > len(b):                         # SOF present but truncated
                return None
            return int(b[i + 5]) * 256 + int(b[i + 6]), int(b[i + 7]) * 256 + int(b[i + 8])
        ln = int(b[i + 2]) * 256 + int(b[i + 3])
        if ln < 4:                                      # malformed: skip the marker
            return None
        i += 2 + ln
    return None


def jpeg_rotated(data):
    """Whether a JPEG's EXIF orientation is not upright: decoding then turns the image, so its
    pixels do not lie as its SOF size says."""
    b = bytes(data)
    i = 2
    while i + 4 <= len(b) and b[i] == 0xFF and b[i + 1] != 0xDA:
        n = int.from_bytes(b[i + 2:i + 4], "big")
        if b[i + 1] == 0xE1 and b[i + 4:i + 10] == b"Exif\0\0":
            x = b[i + 10:i + 2 + n]
            e = {b"II": "little", b"MM": "big"}.get(x[:2])
            if e is None or len(x) < 8:
                return False
            o = int.from_bytes(x[4:8], e)
            for k in range(int.from_bytes(x[o:o + 2], e)):
                t = x[o + 2 + 12 * k:o + 14 + 12 * k]
                if int.from_bytes(t[:2], e) == 0x0112:
                    return int.from_bytes(t[8:10], e) in range(2, 9)
            return False
        i += 2 + max(n, 2)
    return False


# ---- input normalization: ONE entry per input kind (array / image bytes /
# file paths); each takes ONLY its kind and raises a clear error otherwise ----
def _kept_hw(b, i):
    """(H, W) of a jpg or png that is stored byte for byte; a clear error if it cannot be."""
    hw = img_hw(b)
    if hw is None:
        raise ValueError(f'rgb frame {i}: fmt="keep" stores jpg and png files only, and this is neither')
    if is_png(b):
        if b[24] > 8:
            raise ValueError(f'rgb frame {i}: fmt="keep" got a {b[24]} bit png, but frames are read as 8 bit RGB')
    elif jpeg_rotated(b):
        raise ValueError(f'rgb frame {i}: fmt="keep" got a jpg whose EXIF tag turns it, so its pixels do not lie as stored; '
                         f'decode it and store the array with set_rgb(..., fmt="png"), or use fmt="jpg"')
    return hw


def _normalize_frames(flat, fmt="jpg"):
    """(H, W, frames) from a non-empty tuple of image bytes.

    fmt="keep": every jpg or png is stored BYTE FOR BYTE, whatever its quality or
    encoder. Refused, never re-encoded: other file types, png over 8 bit, and a
    jpg whose EXIF tag turns it. (Alpha is dropped and gray repeated on reading.)

    fmt="png" only: a png input is kept lossless — an 8-bit RGB png VERBATIM
    (IHDR gives its size), any other png (alpha / gray / 16-bit) re-encoded
    to an RGB png. With the default fmt="jpg" a png is re-encoded to jpg q95
    like any other non-jpg input. In both modes a jpg whose detected cv2/libjpeg
    quality <= 95 is kept VERBATIM (the SOF header gives its size); quality
    > 95, another encoding, an unknown encoder, or a photo whose EXIF tag turns
    it (stored upright) is re-encoded to jpg q95.
    All frames must share the first frame's size."""
    H, W, out = None, None, []
    for i, b in enumerate(flat):
        b = bytes(b)
        if fmt == "keep":
            hw = _kept_hw(b, i)
            if H is not None and hw != (H, W):
                raise ValueError(f"rgb frame {i} size {hw} != frame 0 size {(H, W)}")
            H, W = hw
            out.append(b)
            continue
        if fmt == "png" and is_png(b):
            if _png_is_rgb8(b):
                hw = png_hw(b)
            else:
                img = decode_rgb(b)
                hw = img.shape[:2]
                b = encode_rgb(img, fmt="png")
            if H is not None and hw != (H, W):
                raise ValueError(f"rgb frame {i} size {hw} != frame 0 size {(H, W)}")
            H, W = hw
            out.append(b)
            continue
        q = jpeg_quality(b)
        if q is not None and q <= JPG_QUALITY and not jpeg_rotated(b):
            hw = jpeg_hw(b)                        # SOF header only, no decode
            if hw is None:                         # a jpeg without a SOF: full decode
                hw = decode_rgb(b).shape[:2]
            if H is not None and hw != (H, W):
                raise ValueError(f"rgb frame {i} size {hw} != frame 0 size {(H, W)}")
            H, W = hw
            out.append(b)                          # stored verbatim
        else:                                      # re-encode: the only full decode
            img = decode_rgb(b)                    # RGB
            if H is not None and img.shape[:2] != (H, W):
                raise ValueError(f"rgb frame {i} size {img.shape[:2]} != frame 0 size {(H, W)}")
            H, W = img.shape[:2]
            out.append(encode_rgb(img))
    return H, W, tuple(out)


def _frames_from_bytes(frames):
    """a flat (T,) sequence of image bytes -> a tuple of bytes."""
    if isinstance(frames, (list, tuple)) and len(frames) == 0:
        raise ValueError("rgb bytes is an empty frame sequence (no frames to store)")
    a = np.asarray(frames)
    if a.dtype.kind == "S":                        # list of image bytes -> |S dtype
        a = a.astype(object)
    if a.dtype != object:
        raise ValueError(f"rgb bytes must be a sequence of image bytes, got dtype {a.dtype}")
    if a.ndim != 1:
        raise ValueError(f"rgb bytes must be a flat (T,) sequence, got ndim={a.ndim}")
    return tuple(bytes(b) for b in a)


def normalize_img_array(rgb, fmt="jpg"):
    """a uint8 RGB ARRAY (T,H,W,3) / an (H,W,3) frame (T=1)
    -> (H, W, frames (T,) jpg q95 | lossless png per fmt). ARRAYS ONLY (image
    bytes / file paths: the normalize_img_bytes / normalize_img_paths entries)."""
    _check_fmt(fmt)
    a = np.asarray(rgb)
    if a.dtype != np.uint8:
        raise TypeError(f"rgb must be a uint8 RGB array, got {a.dtype.name}")
    if a.ndim == 3:
        a = a[None]
    if a.ndim != 4 or a.shape[3] != 3:
        raise ValueError(f"rgb array must be (T,H,W,3) or (H,W,3), got {a.shape}")
    return a.shape[1], a.shape[2], tuple(encode_rgb(f, fmt=fmt) for f in a)


def normalize_img_bytes(frames, fmt="jpg"):
    """a flat (T,) sequence of image BYTES -> (H, W, frames (T,), all
    jpg q<=95): the per-frame policy above (q<=95 verbatim, else re-encoded
    q95). BYTES ONLY (arrays / file paths: the other entries). An empty
    sequence is a clear error. fmt="png": png inputs kept lossless; fmt="keep":
    all inputs kept byte for byte (above)."""
    _check_fmt(fmt, FILE_FORMATS)
    return _normalize_frames(_frames_from_bytes(frames), fmt)


def normalize_img_paths(paths, fmt="jpg"):
    """FILE PATHS (a str/Path, or a flat (T,) sequence) read from disk
    -> (H, W, frames (T,), all jpg q<=95, the same per-frame policy as
    normalize_img_bytes). PATHS ONLY (arrays / bytes: the other entries). An
    empty path sequence is a clear error."""
    a = np.asarray(paths)
    if isinstance(paths, (str, os.PathLike)):
        a = a.reshape(1)
    is_paths = (a.dtype.kind == "U") or (
        a.dtype == object and a.size > 0 and isinstance(a.flat[0], (str, os.PathLike)))
    if not is_paths:
        raise ValueError(f"rgb paths must be file paths, got dtype {a.dtype}")
    if a.ndim != 1:
        raise ValueError(f"rgb paths must be a flat (T,) sequence, got ndim={a.ndim}")
    flat = tuple(Path(str(x)).read_bytes() for x in a)
    if not flat:
        raise ValueError("rgb paths is an empty frame sequence (no frames to store)")
    _check_fmt(fmt, FILE_FORMATS)
    return _normalize_frames(flat, fmt)
