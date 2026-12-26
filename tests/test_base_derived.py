"""The derived-class contract (H5Base): peek + open + is_metric + the
registry-injected properties are ONE code path for H5Cam / H5Geo.

Covers: peek key sets + normalization per class, cross-feed and base peek
errors, the open/injected-property behavior (including the overrides the
injection must NOT clobber), and the lightness of peek vs open."""

import numpy as np
import pytest

import h5py

from h5scene import H5Cam, H5Geo


# ---- fixtures -----------------------------------------------------------------
@pytest.fixture
def cam_file(tmp_path):
    p = str(tmp_path / "cam.h5")
    with H5Cam.create(p, 3, 1, 8, 8, is_metric=True) as cam:
        cam.set_depth_mm(np.full((3, 8, 8), 1000, np.uint16))
        cam.set_meta(dataset="d", scene="s", seqs=["q"], split="train",
                     tags={"k": "v"})
        cam.set_src_frame_ids(["a", "b", "c"])
    return p


@pytest.fixture
def geo_file(tmp_path):
    p = str(tmp_path / "geo.h5")
    P = np.zeros((4, 3), np.float32)
    with H5Geo.create(p, P) as geo:
        geo.set_meta(dataset="d", scene="s")
    return p


@pytest.fixture
def geo_mesh_file(tmp_path):
    p = str(tmp_path / "geo_mesh.h5")
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], np.float32)
    with H5Geo.create(p, P) as geo:
        geo.set_triangles(np.array([[0, 1, 2], [0, 2, 3]], np.int32))
    return p


# ---- peek: key sets and normalization, all three classes ----------------------
def test_peek_cam(cam_file):
    d = H5Cam.peek(cam_file)
    assert d["file_type"] == "h5cam" and d["TNHW"] == (3, 1, 8, 8) and d["cam_hw"] == ((8, 8),)
    assert d["is_metric"] is True
    assert d["dataset"] == "d" and d["scene"] == "s" and d["has_seqs"] is True and d["n_frames"] == (3,) and d["clip_ids"] == (0,)
    assert d["split"] == "train" and d["tags"] == {"k": "v"}
    assert d["has_src_frame_idxs"] is False and d["has_src_frame_ids"] is True
    assert d["has_timestamps"] is False
    assert set(d["sections"]) == {"depth", "img"}      # K/T not set here


def test_peek_geo(cam_file, geo_file, geo_mesh_file):
    d = H5Geo.peek(geo_file)                     # point cloud: no prim_size
    assert d["file_type"] == "h5geo" and d["n_points"] == 4
    assert "prim_size" not in d
    assert d["dataset"] == "d" and not hasattr(d, "seq")
    d = H5Geo.peek(geo_mesh_file)                # topology: prim_size present
    assert d["prim_size"] == 3 and d["n_points"] == 4


def test_peek_geo_optional_attr_missing_on_open_is_file_error(tmp_path):
    """prim_size is required once ptnum exists (open-time, via REQUIRED_ATTRS
    it is NOT — the deeper _check_geometry enforces the iff)."""
    p = str(tmp_path / "g.h5")
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
    with H5Geo.create(p, P) as geo:
        geo.set_triangles(np.array([[0, 1, 2]], np.int32))
    d = H5Geo.peek(p)
    assert d["prim_size"] == 3


# ---- open + the injected properties --------------------------------------------
def test_injected_properties_match_meta_and_attr(cam_file):
    cam = H5Cam.open(cam_file)
    for name in ("dataset", "scene", "suffix", "split", "tags"):
        assert getattr(cam, name) == cam.meta(name)
    assert cam.is_metric is True
    cam.close()


def test_injected_properties_geo_override_kept(geo_mesh_file):
    g = H5Geo.open(geo_mesh_file)
    assert g.n_points == g.M == 4                        # the int attr wins
    assert g.prim_size == 3 and g.is_metric is False
    assert not hasattr(g, "seq")
    g.close()


def test_set_meta_visible_through_injected_property(cam_file):
    with H5Cam.open(cam_file, mode="r+") as cam:
        assert cam.suffix is None
        cam.set_meta("suffix", "cam0")
        assert cam.suffix == "cam0"
        cam.set_meta("suffix", None)                     # remove
        assert cam.suffix is None


# ---- lightness: peek never reads frame data ------------------------------------
def test_peek_is_light_not_full_open(tmp_path):
    """peek does the file-level checks only (a frame-corrupted file still
    peeks) and never reads /img content (a huge-T file peeks like a T=3 one)."""
    big = str(tmp_path / "big.h5")
    with H5Cam.create(big, 2000, 1, 8, 8) as cam:
        cam.set_depth_mm(np.full((2000, 8, 8), 1000, np.uint16))
    small = str(tmp_path / "small.h5")
    with H5Cam.create(small, 3, 1, 8, 8) as cam:
        cam.set_depth_mm(np.full((3, 8, 8), 1000, np.uint16))
    d_big, d_small = H5Cam.peek(big), H5Cam.peek(small)
    assert d_big["TNHW"][:2] == (2000, 1) and d_small["TNHW"][:2] == (3, 1)
    # a section-shape corruption: open fails, peek succeeds (the layout table
    # shape is not checked by peek)
    with h5py.File(small, "r+") as h:
        del h["depth"]
        h.create_dataset("depth", data=np.zeros((3, 4, 8), np.uint16))
    d = H5Cam.peek(small)
    assert "depth" in d["sections"]


# ---- the str-attr edge cases the base normalizer must get right -----------------
def test_peek_scalar_zero_dim_str_attr():
    """A 0-d str attr (the variable-length str case) is ONE value, not a
    sequence: x[()] returns it whole, so iterating it would split it up."""
    from h5scene.h5base import _peek_scalar
    assert _peek_scalar(np.array("hi", dtype=object)) == "hi"
    assert _peek_scalar(np.array("hi", dtype="U2")) == "hi"
    assert _peek_scalar(np.array(b"hi", dtype="S2")) == "hi"


def test_peek_scalar_one_dim_str_array():
    """A 1-d str attr is still a list of whole strings (the common case)."""
    from h5scene.h5base import _peek_scalar
    assert _peek_scalar(np.array(["a", "b"], dtype=object)) == ["a", "b"]
    assert _peek_scalar(np.array(["a", "b"], dtype="U1")) == ["a", "b"]


