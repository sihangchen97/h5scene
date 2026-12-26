"""H5Cam as (T, N, H, W): slots, the order of the frames, who is synchronised, pack, and the refusal of the old
layouts and calls."""
import os
import subprocess
import sys

import h5py
import numpy as np
import pytest

import h5scene
from h5scene import DeprecatedLayoutError, EmptySlotError, H5Cam, H5Geo
from h5scene.check import check_file
from h5scene.verify import verify_any, verify_file

VALID = np.array([[1, 0, 1], [1, 1, 1], [1, 1, 0], [1, 1, 0]], bool)                      # 3 recordings; the 2nd starts late


def K(f=30.0, H=24, W=32):
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], np.float32)


def data(F, H=24, W=32, seed=0):
    r = np.random.default_rng(seed)
    P = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1))
    P[:, 0, 3] = np.arange(F)
    return r.integers(0, 255, (F, H, W, 3), dtype=np.uint8), r.integers(500, 5000, (F, H, W)).astype(np.uint16), np.stack([K(30.0 + i) for i in range(F)]), P


def make(path, valid=VALID, clip_ids=(0, 0, 1), **meta):
    F = int(valid.sum())
    rgb, d, k, P = data(F)
    with H5Cam.create(path, *valid.shape, 24, 32, is_metric=True, clip_ids=clip_ids, frame_valid=valid) as c:
        c.set_rgb(rgb, fmt="png"); c.set_depth_mm(d); c.set_mask(d > 1000); c.set_K(k); c.set_pose_c2w(P)
        c.set_depth_conf_01(np.full(d.shape, 0.5, np.float32))
        c.set_meta(dataset="d", scene="s", **meta)
    return rgb, d, k, P


def one(path, T, H=24, W=32, seed=0, t0=0.0, dt=0.1, stamps=True, scene="s", **meta):
    rgb, d, k, P = data(T, H, W, seed)
    with H5Cam.create(path, T, 1, H, W, is_metric=True) as c:
        c.set_rgb(rgb, fmt="png"); c.set_depth_mm(d); c.set_mask(d > 1000); c.set_K(k); c.set_pose_c2w(P)
        c.set_meta(dataset="d", scene=scene, seqs=[f"cam{seed}"], tags={"dynamics": "dynamic"}, **meta)
        if stamps:
            c.set_meta(timestamps=(t0 + dt * np.arange(T)).tolist())
    return str(path), rgb, d


# ---- slots and the order of the frames ----
def test_frames_go_recording_by_recording(tmp_path):
    rgb, d, k, P = make(tmp_path / "a.h5")
    with H5Cam.open(tmp_path / "a.h5") as c:
        assert c.shape == (4, 3, 24, 32) and len(c) == 9
        assert c.frames.tolist() == [[0, 0], [1, 0], [2, 0], [3, 0], [1, 1], [2, 1], [3, 1], [0, 2], [1, 2]]
        for i, (t, n) in enumerate(c.frames):
            assert (c.rgb(t, n) == rgb[i]).all() and (c.bgr(t, n) == rgb[i][..., ::-1]).all() and (c.depth_mm(t, n) == d[i]).all()
            assert (c.mask(t, n) == (d[i] > 1000)).all() and (c.K(t, n) == k[i]).all() and (c.pose_c2w(t, n) == P[i]).all()
            assert np.allclose(c.depth_meters(t, n), d[i] / 1000) and (c.depth_conf(t, n) == 0.5).all() and c.depth_mask(t, n).all()
        assert (c.stack("depth") == d).all() and (c.stack("K") == k).all() and (c.stack("T") == P).all() and (c.stack("mask") == (d > 1000)).all()
        with pytest.raises(ValueError, match="cam.frames"):
            c.stack("rgb")
        with pytest.raises(KeyError):
            c.stack("nothing")


@pytest.mark.parametrize("T,N", [(9, 1), (1, 9)])
def test_video_and_photos_keep_the_order(tmp_path, T, N):
    rgb, d, k, P = make(tmp_path / "a.h5", np.ones((T, N), bool), range(N))
    with H5Cam.open(tmp_path / "a.h5") as c:
        assert c.frames.tolist() == ([[i, 0] for i in range(9)] if N == 1 else [[0, i] for i in range(9)])
        assert (c.stack("depth") == d).all() and (c.stack("K") == k).all()
        assert (np.stack([c.rgb(t, n) for t, n in c.frames]) == rgb).all()


def test_empty_slots_are_loud_and_empty(tmp_path):
    make(tmp_path / "a.h5", cam_ids=np.arange(9), timestamps=None)
    with H5Cam.open(tmp_path / "a.h5") as c:
        for read in (c.rgb, c.bgr, c.img_bytes, c.depth_mm, c.depth_meters, c.depth_conf, c.mask, c.K, c.pose_c2w, c.depth_mask):
            with pytest.raises(EmptySlotError, match=r"recording 1 has frames in rows 1\.\.3 only.*cam.frames"):
                read(0, 1)
            with pytest.raises(IndexError, match="out of range"):
                read(4, 0)
        assert np.isnan(c.h["K"][0, 1]).all() and np.isnan(c.h["T"][3, 2]).all() and not c.h["depth"][0, 1].any() and "0_1" not in c.h["img"]
        assert c.cam_ids.tolist() == [[0, -1, 7], [1, 4, 8], [2, 5, -1], [3, 6, -1]] and c.stack("cam_ids").tolist() == list(range(9))
        assert c.timestamps is None and c.stack("timestamps") is None
    v = verify_file(tmp_path / "a.h5")
    assert v["ok"] and v["checks"]["img"]["n"] == 9 and check_file(tmp_path / "a.h5")["ok"]
    with h5py.File(tmp_path / "a.h5", "r+") as h:
        h["T"][0, 1] = np.eye(4)                                                         # a camera where there is no frame
    assert verify_file(tmp_path / "a.h5")["checks"]["pose"]["empty_slots_not_nan"] == 1


def test_a_file_that_lost_an_image_does_not_open(tmp_path):
    make(tmp_path / "a.h5")
    with h5py.File(tmp_path / "a.h5", "r+") as h:
        del h["img/1_1"]
    with pytest.raises(ValueError, match=r"does not match frame_valid: 1 missing, 0 too many \(e.g. \['1_1'\]"):
        H5Cam.open(tmp_path / "a.h5")
    with h5py.File(tmp_path / "a.h5", "r+") as h:
        del h["meta/clip_ids"]
    with pytest.raises(ValueError, match="clip_ids is missing"):
        H5Cam.open(tmp_path / "a.h5")


def test_extra_datasets_stack_too(tmp_path):
    make(tmp_path / "a.h5", np.ones((1, 9), bool), range(9))
    with h5py.File(tmp_path / "a.h5", "r+") as h:
        h["native_wh"] = np.arange(18).reshape(1, 9, 2)
        h["odd"] = np.zeros(5)
    with H5Cam.open(tmp_path / "a.h5") as c:
        assert c.stack("native_wh").tolist() == np.arange(18).reshape(9, 2).tolist()
        with pytest.raises(ValueError, match="not one entry per"):
            c.stack("odd")


def test_set_extra(tmp_path):
    make(tmp_path / "a.h5")
    with H5Cam.open(tmp_path / "a.h5", "r+") as c:
        c.set_extra("T_raw", np.arange(9 * 16.0).reshape(9, 4, 4), note="source")
        c.set_extra("native_wh", np.arange(18).reshape(9, 2))
        for bad, m in ((("K", np.zeros(9)), "its own writer"), (("x", np.zeros(8)), "each of the 9 frames")):
            with pytest.raises(ValueError, match=m):
                c.set_extra(*bad)
    with H5Cam.open(tmp_path / "a.h5") as c:
        assert (c.stack("T_raw") == np.arange(9 * 16.0).reshape(9, 4, 4)).all() and c.h["T_raw"].attrs["note"] == "source"
        assert np.isnan(c.h["T_raw"][0, 1]).all() and c.h["native_wh"][0, 1].tolist() == [-1, -1]


def test_create_checks(tmp_path):
    p = tmp_path / "a.h5"
    with pytest.raises(ValueError, match=r"clip_ids is missing.*\[0\] \* 3.*range\(3\)"):
        H5Cam.create(p, 4, 3, 8, 8)
    for bad, m in (([0, 0], "needs 3 integers"), ([0, 0, 1.5], "needs 3 integers"), ([True, False, True], "needs 3 integers")):
        with pytest.raises(ValueError, match=m):
            H5Cam.create(p, 4, 3, 8, 8, clip_ids=bad)
    for v, m in ((VALID.astype(int), "must be bool"), (VALID[:2], "must be bool"), (VALID & [True, True, False], "have no frame"), (np.vstack([VALID, [0, 0, 0]]).astype(bool), "last row")):
        with pytest.raises(ValueError, match=m):
            H5Cam.create(p, len(v) if len(v) > 4 else 4, 3, 8, 8, clip_ids=range(3), frame_valid=v)
    assert not p.exists()


def test_meta_lengths(tmp_path):
    make(tmp_path / "a.h5")
    with H5Cam.open(tmp_path / "a.h5", "r+") as c:
        with pytest.raises(ValueError, match="length 9"):
            c.set_meta(cam_ids=np.arange(4))
        with pytest.raises(ValueError, match="length 3"):
            c.set_meta(seqs=["a", "b"])
        with pytest.raises(TypeError):
            c.set_meta(cam_ids=np.arange(9) / 2)
        with pytest.raises(ValueError, match=">= 0"):
            c.set_meta(src_frame_idxs=np.arange(9) - 1)
        with pytest.raises(TypeError, match="strings"):
            c.set_src_frame_ids(list(range(9)))
        with pytest.raises(ValueError, match="unique"):
            c.set_src_frame_ids(["a"] * 9)
        with pytest.raises(ValueError, match="cannot be removed"):
            c.set_meta("clip_ids", None)
        c.set_src_frame_ids([f"f{i}" for i in range(9)])
        c.set_meta(seqs=["x", "y", "z"], src_frame_idxs=np.arange(9) * 2)
        assert c.index_of("f5") == (2, 1) and c.src_frame_ids[0, 1] == "" and c.src_frame_idxs[3, 2] == -1 and c.seqs == ["x", "y", "z"]
    assert H5Cam.peek(tmp_path / "a.h5")["n_frames"] == (4, 3, 2) and "cam_ids" not in H5Geo.META_KEYS


# ---- synchronised or not ----
def test_who_is_synchronised(tmp_path):
    make(tmp_path / "a.h5", clip_ids=(7, 7, 1))
    with H5Cam.open(tmp_path / "a.h5", "r+") as c:
        assert c.synced(0, 1) and not c.synced(0, 2) and not c.synced(0, 1, t=0) and c.synced(0, 1, t=2)
        assert c.views_at(0, 7) == [0] and c.views_at(3, 7) == [0, 1] and c.views_at(3, 1) == [] and c.rows(1).tolist() == [1, 2, 3]
        with pytest.raises(ValueError, match="not synchronised. Say which one"):
            c.views_at(3)
        c.set_clip_ids([0, 1, 2])
        assert c.clip_ids.tolist() == [0, 1, 2] and not c.synced(0, 1)
    with H5Cam.open(tmp_path / "a.h5") as c:
        assert c.clip_ids.tolist() == [0, 1, 2]


def test_one_clip_id_is_one_clock(tmp_path):
    make(tmp_path / "a.h5", clip_ids=(0, 0, 1))
    with H5Cam.open(tmp_path / "a.h5", "r+") as c:
        with pytest.raises(ValueError, match="synchronised, but at row 1 their timestamps differ by 5 s"):
            c.set_meta(timestamps=[0.0, 1, 2, 3, 6, 7, 8, 0, 1])
        c.set_meta(timestamps=[0.0, 1, 2, 3, 1, 2, 3, 50, 51])
        with pytest.raises(ValueError, match="differ by 50 s"):
            c.set_clip_ids([0, 0, 0])
        assert c.clip_ids.tolist() == [0, 0, 1]


# ---- pack ----
@pytest.fixture
def three(tmp_path):
    return [one(tmp_path / "a.h5", 6, seed=1), one(tmp_path / "b.h5", 4, seed=2, t0=0.2), one(tmp_path / "c.h5", 3, H=16, W=40, seed=3, t0=99.0)]


def test_pack_reads_back(tmp_path, three):
    with H5Cam.pack(tmp_path / "s.h5", [x[0] for x in three], clip_ids=[0, 0, 1], offsets=[0, 2, 0], suffix="q") as c:
        assert c.shape == (6, 3, 24, 40) and c.cam_hw == [(24, 32), (24, 32), (16, 40)] and c.frame_valid.sum(0).tolist() == [6, 4, 3]
        assert (c.dataset, c.scene, c.suffix, c.is_metric, c.seqs, c.tags) == ("d", "s", "q", True, ["cam1", "cam2", "cam3"], {"dynamics": "dynamic"})
        for n, ((_, rgb, d), o) in enumerate(zip(three, (0, 2, 0))):
            for t in range(len(d)):                                                       # every read at the recording's own size
                assert (c.rgb(o + t, n) == rgb[t]).all() and (c.depth_mm(o + t, n) == d[t]).all() and (c.mask(o + t, n) == (d[t] > 1000)).all()
                assert c.pose_c2w(o + t, n)[0, 3] == t and c.K(o + t, n)[0, 0] == 30 + t
        assert not c.h["depth"][0, 2, 16:].any() and np.allclose(c.timestamps[2:, 1], [0.2, 0.3, 0.4, 0.5]) and np.isnan(c.timestamps[:2, 1]).all()
    for x in three:
        os.remove(x[0])                                                                  # the data is in the file
    assert verify_any(tmp_path / "s.h5")["ok"]


def test_pack_refuses(tmp_path, three):
    P, out = [x[0] for x in three], tmp_path / "s.h5"
    H5Cam.pack(out, P[:1]).close()
    before = out.read_bytes()
    other = one(tmp_path / "x.h5", 3, seed=9, scene="other")[0]
    for args, kw, m in (((P,), {}, "clip_ids is missing"), ((P,), dict(clip_ids=range(3), offsets=[1, 2, 3]), "subtract 1"), ((P[:2],), dict(clip_ids=[0, 0]), "differ by 0.2 s.*offsets"),
                        (([P[0], other],), dict(clip_ids=[0, 1]), "scene mismatch"), (([P[0], P[0]],), dict(clip_ids=[0, 1]), "duplicate"), (([],), {}, "at least one"), ((P[0],), {}, "LIST")):
        with pytest.raises(ValueError, match=m):
            H5Cam.pack(out, *args, **kw)
    with pytest.raises(ValueError, match="one of its own cameras"):
        H5Cam.pack(P[0], P[:1])
    with pytest.raises(FileNotFoundError):
        H5Cam.pack(out, [tmp_path / "gone.h5"])
    H5Cam.pack(tmp_path / "two.h5", P[:2], clip_ids=[0, 0], time_tol=0.3).close()
    with pytest.raises(ValueError, match="ONE recording; these have more.*two.h5"):
        H5Cam.pack(out, [tmp_path / "two.h5", P[2]], clip_ids=[0, 1])
    assert out.read_bytes() == before and not list(tmp_path.glob("*.tmp.*"))


def test_pack_names_what_it_leaves_out(tmp_path, three):
    with h5py.File(three[0][0], "r+") as h:
        h["motion/object"] = np.zeros(3)
    with pytest.warns(UserWarning, match="not packed.*/motion"):
        H5Cam.pack(tmp_path / "s.h5", [three[0][0]]).close()


def test_padding_costs_no_disk(tmp_path):
    P = [one(tmp_path / f"c{i}.h5", 40 if i == 0 else 2, seed=i, H=96, W=128, stamps=False)[0] for i in range(6)]
    H5Cam.pack(tmp_path / "s.h5", P, clip_ids=range(6)).close()
    assert os.path.getsize(tmp_path / "s.h5") < 1.05 * sum(map(os.path.getsize, P))         # 50 of 240 slots are filled


def test_pack_command(tmp_path, three):
    run = lambda *a: subprocess.run([sys.executable, "-m", "h5scene.pack", *map(str, a)], capture_output=True, text=True)
    out = tmp_path / "s.h5"
    r = run(out, *[x[0] for x in three], "--clip-ids", 0, 0, 1, "--offsets", 0, 2, 0)
    assert r.returncode == 0 and "13 frames" in r.stdout, r.stderr
    assert "exists" in run(out, three[0][0]).stderr


# ---- streaming, different sizes ----
def test_write_frame_different_sizes(tmp_path):
    rgb = [np.random.default_rng(i).integers(0, 255, (h, w, 3), dtype=np.uint8) for i, (h, w) in enumerate([(24, 32), (16, 40)])]
    with H5Cam.create(tmp_path / "a.h5", 2, 2, 24, 40, clip_ids=[0, 1], frame_valid=np.array([[True, True], [True, False]]), cam_hw=[(24, 32), (16, 40)]) as c:
        with pytest.raises(ValueError, match="different sizes.*write_frame"):
            c.set_rgb(np.zeros((3, 24, 40, 3), np.uint8))
        c.allocate(("img", "depth", "mask", "K", "T"))
        for t, n in c.frames:
            h, w = c.cam_hw[n]
            c.write_frame(t, n, rgb=rgb[n], depth_mm=np.full((h, w), 1000 + n), mask=np.ones((h, w), bool), K=K(), pose_c2w=np.eye(4), rgb_fmt="png")
        with pytest.raises(EmptySlotError):
            c.write_frame(1, 1, K=K())
        c.finalize()
    with H5Cam.open(tmp_path / "a.h5") as c:
        assert (c.rgb(0, 1) == rgb[1]).all() and c.depth_mm(0, 1).shape == (16, 40) and (c.depth_mm(0, 1) == 1001).all() and c.mask(1, 0).all()
    assert verify_file(tmp_path / "a.h5")["ok"]


# ---- the old layouts and calls ----
def old_file(p, F=5, H=8, W=12, **attrs):
    with h5py.File(p, "w") as h:
        h.attrs.update(file_type="h5cam", THW=np.array([F, H, W], np.int64), is_metric=True, **attrs)
        h.create_group("meta")
    return p


def test_old_files_are_refused_with_the_command(tmp_path):
    p = old_file(tmp_path / "old.h5")
    for f in (H5Cam.open, H5Cam.peek):
        with pytest.raises(DeprecatedLayoutError, match=r"old \(T, H, W\) layout \(5, 8, 12\)[\s\S]*deprecated[\s\S]*h5scene.upgrade .*old.h5 --as video[\s\S]*--as photos"):
            f(p)
    assert "h5scene.upgrade" in verify_any(p)["checks"]["open"]["error"] and "h5scene.upgrade" in check_file(p)["checks"]["open"]["error"]
    with h5py.File(tmp_path / "rig.h5", "w") as h:
        h.attrs.update(file_type="h5camrig", TNHW=np.array([5, 2, 8, 12]))
    with pytest.raises(DeprecatedLayoutError, match="H5CamRig files are deprecated[\\s\\S]*h5scene.upgrade .*rig.h5 --out .*rig_new.h5"):
        H5Cam.open(tmp_path / "rig.h5")


def test_old_calls_say_what_to_write(tmp_path):
    make(tmp_path / "a.h5")
    with H5Cam.open(tmp_path / "a.h5") as c:
        for name in ("rgb", "bgr", "img_bytes", "depth_mm", "depth_meters", "depth_conf", "mask", "K", "pose_c2w", "depth_mask"):
            for args in ((), (0,)):
                with pytest.raises(TypeError, match=rf"{name}\(t, n\)\. The old {name}\(t\) is gone.*for t, n in cam.frames"):
                    getattr(c, name)(*args)
    with pytest.raises(TypeError, match=r"one video = \(T, 1, H, W\), photos of a static scene = \(1, N, H, W\)"):
        H5Cam.create(tmp_path / "b.h5", 5, 8, 8)
    with pytest.raises(ImportError, match="H5Cam.pack.*h5scene.upgrade rig.h5"):
        from h5scene import H5CamRig  # noqa: F401
    with pytest.raises(AttributeError):
        h5scene.nothing


def test_wrong_class_and_foreign_files(tmp_path):
    make(tmp_path / "a.h5")
    with pytest.raises(ValueError, match="not an H5Geo file.*open it with H5Cam"):
        H5Geo.open(tmp_path / "a.h5")
    H5Geo.create(str(tmp_path / "g.h5"), np.zeros((4, 3), np.float32)).close()
    for f in (H5Cam.open, H5Cam.peek):
        with pytest.raises(ValueError, match="not an H5Cam file.*open it with H5Geo"):
            f(tmp_path / "g.h5")
    with h5py.File(tmp_path / "x.h5", "w") as h:                                         # neither a tag nor is_metric
        h.attrs["TNHW"] = np.array([1, 1, 8, 8])
    with pytest.raises(ValueError, match="not an H5Cam file"):
        H5Cam.open(tmp_path / "x.h5")
    with h5py.File(tmp_path / "a.h5", "r+") as h:
        del h.attrs["is_metric"]
    with pytest.raises(ValueError, match="missing attrs: is_metric"):
        H5Cam.open(tmp_path / "a.h5")
