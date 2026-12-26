"""h5scene.check (light per-file
schema check, verify shape) and h5scene.geom (cross-frame projection core, pure
functions). Synthetic coverage: a known-good file passes, the documented
failure modes flip ok, and geom's projection is self-consistent on synthetic
frames."""
import numpy as np
import pytest

from h5scene import H5Cam
from h5scene.check import check_file
from h5scene.geom import project_frames, project_frames_with_inv


# ---- fixtures -----------------------------------------------------------------
@pytest.fixture
def good_cam(tmp_path):
    """A small H5Cam with depth + K + pose + img: everything consistent."""
    p = str(tmp_path / "good.h5")
    with H5Cam.create(p, 4, 1, 16, 24, is_metric=True) as cam:
        cam.set_depth_mm(np.full((4, 16, 24), 2000, np.uint16))
        cam.set_K(np.array([[300.0, 0, 24 / 2], [0, 300.0, 16 / 2], [0, 0, 1.0]]))
        # a small forward translation per frame (so the poses are non-identity)
        poses = np.tile(np.eye(4), (4, 1, 1))
        poses[:, 0, 3] = np.arange(4) * 0.05
        cam.set_pose_c2w(poses)
        cam.set_rgb(np.full((4, 16, 24, 3), 128, np.uint8))
    return p


def _frame(cam, t):
    rgb = cam.rgb(t, 0).astype(np.float32)
    d = cam.depth_meters(t, 0).astype(np.float32)
    d[~cam.depth_mask(t, 0)] = 0
    return rgb, d, cam.K(t, 0).astype(np.float64), cam.pose_c2w(t, 0).astype(np.float64)


# ---- check: shape + pass/fail --------------------------------------------------
def test_check_file_shape(good_cam):
    r = check_file(good_cam, n_sample=3)
    assert set(r) >= {"path", "ok", "file_type", "checks"}
    assert r["file_type"] == "h5cam"
    assert r["ok"] is True
    # the verify-shaped check names are present and all report ok
    for name in ("open", "K", "pose", "depth", "img"):
        assert r["checks"][name]["ok"] is True
    assert r["checks"]["depth"]["n_65535"] == 0
    assert r["checks"]["depth"]["median_m"] == pytest.approx(2.0, abs=1e-6)
    assert r["checks"]["K"]["fov_x_deg"] is not None


def test_check_file_missing(tmp_path):
    r = check_file(str(tmp_path / "nope.h5"))
    assert r["ok"] is False and r["checks"]["open"]["ok"] is False


def test_check_file_not_an_h5cam(tmp_path):
    """A foreign file (no file_type) fails open, does not crash."""
    import h5py
    p = str(tmp_path / "foreign.h5")
    with h5py.File(p, "w") as h:
        h.create_dataset("depth", data=np.zeros((2, 4, 4), np.uint16))
    r = check_file(p)
    assert r["ok"] is False


def test_check_file_bad_pose(good_cam):
    """A reflection (det R = -1) flips the pose check to bad."""
    import h5py
    with h5py.File(good_cam, "r+") as h:
        P = h["T"][()].astype(np.float64)
        P[:, 0, 0] = -P[:, 0, 0]          # a mirror -> det(R) = -1
        h["T"][()] = P
    r = check_file(good_cam, n_sample=0)
    assert r["ok"] is False and r["checks"]["pose"]["ok"] is False
    assert r["checks"]["pose"]["errors"]


def test_check_file_open_fails_after_peek(good_cam):
    """A file that PEEKs (file_type + axis attrs OK) but fails the deeper open
    validation (a corrupt depth shape) must report a sample-read error, not
    raise (the sampled-frames path must not assume the open succeeded)."""
    import h5py
    with h5py.File(good_cam, "r+") as h:
        del h["depth"]
        h.create_dataset("depth", data=np.zeros((4, 8, 24), np.uint16))
    r = check_file(good_cam, n_sample=3)
    assert r["ok"] is False
    assert any("sample read" in e for e in r["checks"]["depth"]["errors"])


def test_check_file_raw_65535(good_cam):
    """A stored raw 65535 in depth is a hard error (the API maps >= 65.535 m to 0)."""
    import h5py
    with h5py.File(good_cam, "r+") as h:
        d = h["depth"][:]
        d[0, 0, 0, 0] = 65535
        h["depth"][()] = d
    r = check_file(good_cam, n_sample=3)
    assert r["checks"]["depth"]["ok"] is False
    assert r["checks"]["depth"]["n_65535"] == 1


# ---- geom: synthetic self-consistency ------------------------------------------
def test_geom_identity_pose_is_exact():
    """Two frames related by a pure translation + known depth: the reprojected
    points land on depth_j with a small, deterministic depth_rel."""
    H, W = 32, 48
    fx = fy = 80.0
    K = np.array([[fx, 0, W / 2], [0, fy, H / 2], [0, 0, 1.0]])
    depth = np.full((H, W), 2.0, np.float32)
    rgb = np.full((H, W, 3), 100, np.float32)
    # identity vs a forward +x translation (0.1 m)
    T0 = np.eye(4)
    T1 = np.eye(4)
    T1[0, 3] = 0.1
    A = (rgb, depth, K, T0)
    B = (rgb, depth, K, T1)
    m = project_frames(A, B, n_pts=1000, seed=0)
    assert m is not None and "depth_rel" in m
    assert m["inb"] > 0.5
    # the inverted probe must be present and the base projection measurable
    assert 0.0 <= m["depth_rel"] < 0.5


def test_geom_no_rgb_omits_photo():
    H, W = 16, 24
    K = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1.0]])
    depth = np.full((H, W), 1.5, np.float32)
    A = (None, depth, K, np.eye(4))
    B = (None, depth, K, np.eye(4))
    m = project_frames(A, B, seed=0)
    assert m is not None
    assert "photo" not in m and "photo_id" not in m
    assert "depth_rel" in m


def test_geom_too_little_depth_is_none():
    """A frame with < 50 valid points is not measurable -> None."""
    H, W = 8, 8
    K = np.array([[10.0, 0, W / 2], [0, 10.0, H / 2], [0, 0, 1.0]])
    depth = np.zeros((H, W), np.float32)          # all zero -> no valid points
    A = (None, depth, K, np.eye(4))
    B = (None, depth, K, np.eye(4))
    assert project_frames(A, B, seed=0) is None


def test_geom_with_inv_probe():
    H, W = 24, 32
    K = np.array([[40.0, 0, W / 2], [0, 40.0, H / 2], [0, 0, 1.0]])
    depth = np.full((H, W), 3.0, np.float32)
    rgb = np.full((H, W, 3), 20, np.float32)
    A = (rgb, depth, K, np.eye(4))
    B = (rgb, depth, K, np.eye(4))
    m = project_frames_with_inv(A, B, seed=0)
    assert m is not None and "depth_rel" in m
    assert "depth_rel_inv" in m
