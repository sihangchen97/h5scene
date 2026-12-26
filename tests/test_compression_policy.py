"""Regression tests pinning the per-section compression decisions (2026-11-12).

Every filter choice below was measured on real data (see docs/compression.md); these tests keep the choices from
silently drifting when the writer changes. Rerun: pixi run -e test test.
"""

import numpy as np
import h5py

from h5scene import H5Cam, H5Geo  # noqa: E402

H, W = 64, 128


def _full_scene(tmp_path):
    """Scene with every section populated, 2x2 frames of HxW."""
    rng = np.random.default_rng(0)
    out = str(tmp_path / "policy.h5")
    s = H5Cam.create(out, 2, 1, H, W)
    s.set_rgb(rng.integers(0, 256, (2, H, W, 3)).astype(np.uint8))
    s.set_depth_mm(rng.integers(100, 3000, (2, H, W)).astype(np.uint16))
    m = np.ones((2, H, W), bool)
    m[:, -H // 4:, :] = False
    s.set_mask(m)
    s.set_depth_conf_01(np.where(m, 1.0, 0.0).astype(np.float32))
    s.set_K(np.array([[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]], np.float32))
    s.set_pose_c2w(np.eye(4, dtype=np.float32))
    return s, out


# ---- the decision table: section -> (compression, shuffle) ------------------

def test_depth_filters_gzip_shuffle(tmp_path):
    """uint16 mm values stay under one high byte -> shuffle gives gzip long
    runs: measured 3200->1025 KB on a 2x2 640x640 sample (vs 1283 KB plain gzip)."""
    s, out = _full_scene(tmp_path)
    s.close()
    import h5py
    with h5py.File(out) as h:
        d = h["depth"]
        assert d.compression == "gzip" and d.compression_opts == 4
        assert d.shuffle is True
        assert d.dtype == np.uint16


def test_mask_filters_gzip_no_shuffle(tmp_path):
    """bool = 1 byte/pixel: the shuffle byte-permute filter has nothing to
    split (measured identical size on/off) and runs of 0/1 are gzip's forte
    (1602 -> 8.6 KB on a mostly-valid 2x2 640x640 sample)."""
    s, out = _full_scene(tmp_path)
    s.close()
    import h5py
    with h5py.File(out) as h:
        m = h["mask"]
        assert m.compression == "gzip" and m.compression_opts == 4
        assert m.shuffle is False
        assert m.dtype == bool


def test_depth_conf_filters_gzip_no_shuffle(tmp_path):
    """fp16 0-1, most values 1.0: shuffle measured 3% LARGER than plain gzip
    (90.8 vs 93.6 KB on a 2x2 640x640 sample)."""
    s, out = _full_scene(tmp_path)
    s.close()
    import h5py
    with h5py.File(out) as h:
        c = h["depth_conf"]
        assert c.compression == "gzip" and c.compression_opts == 4
        assert c.shuffle is False
        assert c.dtype == np.float16


def test_K_T_stay_raw(tmp_path):
    """Small arrays: at typical sequence lengths gzip makes them BIGGER
    (h5 overhead + block header ~2 KB; measured K 3200->5101 B, T 4096->5402 B
    at 16 frames x 2 cams; break-even ~106 / ~64 frames)."""
    s, out = _full_scene(tmp_path)
    s.close()
    import h5py
    with h5py.File(out) as h:
        for name in ("K", "T"):
            assert h[name].compression is None, f"{name} must stay uncompressed"
            assert h[name].shuffle is False


# ---- size regression ---------------------------------------------------------

def test_depth_size_beats_raw_and_gzip_without_shuffle(tmp_path):
    """Smooth depth with 1 mm noise: well below raw, and the shuffle pays."""
    y, x = np.mgrid[:480, :640]
    d = (2000 + 2 * y + 300 * np.sin(x / 90) + np.random.default_rng(0).integers(-1, 2, x.shape)).astype(np.uint16)
    out = str(tmp_path / "depth_only.h5")
    with H5Cam.create(out, 1, 1, *d.shape) as s:
        s.set_depth_mm(d)
    with h5py.File(out) as h:
        stored = h["depth"].id.get_storage_size()
        plain = h5py.File(tmp_path / "plain.h5", "w").create_dataset("d", data=d, chunks=d.shape, compression="gzip", compression_opts=4)
        assert stored < 0.5 * d.nbytes and stored < plain.id.get_storage_size()
        plain.file.close()


def test_rgb_stored_jpg95_smaller_than_png_and_lossy(tmp_path):
    """The default encoding is lossy jpg, much smaller than png on a noisy picture."""
    import cv2
    img = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 256, (240, 320, 3)).astype(np.uint8), (0, 0), 2)
    out = str(tmp_path / "rgb_only.h5")
    with H5Cam.create(out, 1, 1, 240, 320) as s:
        s.set_rgb([img])
    with H5Cam.open(out) as s:
        assert len(s.img_bytes(0, 0)) < 0.5 * len(cv2.imencode(".png", img)[1])
        e = np.abs(s.rgb(0, 0).astype(int) - img)
        assert 0 < e.max() < 20


# ---- H5Geo (static geometry): see docs/compression.md ----------------------
# Owner decision: every multi-byte attribute (P, N, ptnum) keeps gzip4 + shuffle
# for consistency with /depth, although the sweep measured
# gzip6+sh marginally faster for P/N — recorded in docs/compression.md.
# Cd: gzip4, NO shuffle (1-byte: the byte-permute has nothing to split).
# Chunks: 262144 rows for the point attributes, 65536 for ptnum.

def _geo_scene(tmp_path, with_n=True, with_topology=True):
    rng = np.random.default_rng(0)
    M = 300000
    out = str(tmp_path / "geo.h5")
    g = H5Geo.create(out, rng.random((M, 3), dtype=np.float32))
    g.set_Cd(rng.integers(0, 256, (M, 3)).astype(np.uint8))
    if with_n:
        g.set_N(rng.random((M, 3), dtype=np.float32))
    if with_topology:
        g.set_triangles(np.array([[i, i + 1, i + 2] for i in range(M - 2)]))
    return g, out


def test_geo_P_N_ptnum_gzip_shuffle(tmp_path):
    """Multi-byte geometry attributes: gzip4 + shuffle on disk (owner decision:
    kept consistent with /depth and the library convention, although the sweep
    measured gzip6+sh marginally faster for P/N — docs/compression.md)."""
    g, out = _geo_scene(tmp_path)
    g.close()
    with h5py.File(out) as h:
        for key in ("points/P", "points/N", "vertices/ptnum"):
            d = h[key]
            assert d.compression == "gzip" and d.compression_opts == 4, key
            assert d.shuffle is True, key
    # and the pinned chunk rows (262144 points / 65536 ptnum)
    with h5py.File(out) as h:
        assert h["points/P"].chunks == (262144, 3)
        assert h["vertices/ptnum"].chunks == (65536,)


def test_geo_Cd_gzip_no_shuffle(tmp_path):
    """uint8 point colours: plain gzip4, NO shuffle (1 byte/value: the
    byte-permute filter has nothing to split — the same reasoning as 'mask';
    measured identical-or-worse size with shuffle, docs/compression.md)."""
    g, out = _geo_scene(tmp_path)
    g.close()
    with h5py.File(out) as h:
        d = h["points/Cd"]
        assert d.compression == "gzip" and d.compression_opts == 4
        assert d.shuffle is False
        assert d.dtype == np.uint8
        assert d.chunks == (262144, 3)
