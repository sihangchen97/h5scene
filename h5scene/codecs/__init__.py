"""codecs: the per-section encode/decode policies (one code path each).

- rgb.py     — jpg q<=95 (default) / lossless png encoding + cv2 colour-order boundary (public API is
               RGB; cv2's BGR is converted at encode/decode) + DQT quality
               detection + rgb input normalization, ONE entry per input kind
               (normalize_img_array / _bytes / _paths).
- depth.py   — mm-only / meters-only conversion (the unit is fixed by the
               entry point, never guessed from the dtype), the 0/65535 sentinel
               rules, the (h,w) aspect-ratio + resize rules, depth_conf,
               the derived depth_mask.
- pose.py    — K (3,3) / T (4,4) broadcast + the convention checks
               (check_K / check_pose raise the first error; K_row_errors /
               pose_row_errors list them all).
- sections.py— the declarative SECTIONS table (dtype / compression / shuffle /
               fillvalue / frame2d) + has() + is_metric; it drives
               the H5Cam writers and the tests.
"""
from .rgb import (FILE_FORMATS, JPG_QUALITY, PNG_COMPRESSION, RGB_FORMATS, decode_rgb, encode_rgb,
                  img_hw, is_png, jpeg_dqt_tables, jpeg_hw, jpeg_quality, png_hw, normalize_img_array, normalize_img_bytes,
                  normalize_img_paths)
from .depth import (MM_MAX, conf_frame, depth_hw_ok, depth_mask, meters_frame,
                    mm_frame, to_conf, to_mask, to_mm, to_meters_mm)
from .pose import (K_row_errors, broadcast_matrix, check_K, check_pose,
                   pose_row_errors)
from .sections import (CUSTOM_DTYPES, FRAME_SHAPE, GEO_ATTRS, GeoSpec,
                      SECTIONS, Spec, filter_args, geo_chunks, has, is_metric)

__all__ = [
    "JPG_QUALITY", "decode_rgb", "encode_rgb", "jpeg_dqt_tables", "jpeg_quality",
    "jpeg_hw", "PNG_COMPRESSION", "RGB_FORMATS", "FILE_FORMATS", "img_hw", "is_png", "png_hw",
    "normalize_img_array", "normalize_img_bytes", "normalize_img_paths",
    "MM_MAX", "conf_frame", "depth_hw_ok", "depth_mask", "meters_frame", "mm_frame",
    "to_conf", "to_mask", "to_mm", "to_meters_mm",
    "broadcast_matrix", "check_K", "check_pose", "K_row_errors", "pose_row_errors",
    "FRAME_SHAPE", "SECTIONS", "Spec", "filter_args", "has", "is_metric",
    "CUSTOM_DTYPES", "GEO_ATTRS", "GeoSpec", "geo_chunks",
]
