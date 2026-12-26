"""h5scene.upgrade: old (T, H, W) files and H5CamRig files -> (T, N, H, W), nothing re-encoded, the frame order kept."""
import os
import subprocess
import sys

import cv2
import h5py
import numpy as np
import pytest

from h5scene import H5Cam
from h5scene.upgrade import compare, upgrade
from h5scene.verify import verify_file

STR = h5py.string_dtype()


def old(p, F=6, H=16, W=24, seed=0, extra=True, chunks=True):
    """A file as the old library wrote it, by hand (there is no old code left)"""
    r = np.random.default_rng(seed)
    d = r.integers(500, 5000, (F, H, W)).astype(np.uint16)
    d[1] = 0                                                                              # a frame without depth
    P = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1))
    P[:, 0, 3] = np.arange(F) + 10 * seed
    with h5py.File(p, "w") as h:
        h.attrs.update(file_type="h5cam", THW=np.array([F, H, W], np.int64), is_metric=np.True_)
        g = h.create_group("img")
        for t in range(F):
            g[f"{t}"] = np.frombuffer(cv2.imencode(".png", r.integers(0, 255, (H, W, 3), dtype=np.uint8))[1].tobytes(), np.uint8)
        c = (1, H, W) if chunks else None
        h.create_dataset("depth", data=d, chunks=c, compression="gzip", compression_opts=4, shuffle=True).attrs["note"] = "a note"
        h.create_dataset("mask", data=d > 1000, chunks=c, compression="gzip", compression_opts=4)
        h["K"] = np.tile(np.array([[30, 0, W / 2], [0, 30, H / 2], [0, 0, 1]], np.float32), (F, 1, 1))
        h["T"] = P
        h["T"].attrs["unit_m"] = 1e-3
        m = h.create_group("meta")
        for k, v in dict(dataset="d", scene="s", split="test").items():
            m.create_dataset(k, data=v, dtype=STR)
        m.create_group("tags").create_dataset("scene_scale", data="0.5", dtype=STR)
        m["cam_ids"] = np.arange(F) % 2
        m["src_frame_idxs"] = np.arange(F) * 3
        if extra:
            h["K_native"], h["native_wh"], h["about"] = np.random.default_rng(1).random((F, 3, 3)), np.arange(2 * F).reshape(F, 2), np.arange(3)
    return str(p)


CASES = {"video": ((6, 1), [0], [[i, 0] for i in range(6)]), "photos": ((1, 6), list(range(6)), [[0, i] for i in range(6)])}


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("chunks", [True, False])
def test_upgrade_keeps_everything(tmp_path, kind, chunks):
    a, b = old(tmp_path / "a.h5", chunks=chunks), str(tmp_path / "new" / "a.h5")
    before = open(a, "rb").read()
    shape, ids, frames = CASES[kind]
    assert upgrade(a, b, kind) == (*shape, 16, 24)
    with H5Cam.open(b) as c, h5py.File(a) as h:
        assert c.frames.tolist() == frames and c.clip_ids.tolist() == ids and c.is_metric is True
        for i, (t, n) in enumerate(c.frames):
            assert c.img_bytes(t, n) == h["img"][f"{i}"][:].tobytes()
        for k in ("depth", "mask", "K", "T", "K_native", "native_wh"):
            assert (c.stack(k) == h[k][:]).all() and dict(c.h[k].attrs) == dict(h[k].attrs)
        assert c.h["about"][:].tolist() == [0, 1, 2] and c.tags == {"scene_scale": "0.5"} and c.split == "test"
        assert c.stack("cam_ids").tolist() == [0, 1] * 3 and c.stack("src_frame_idxs").tolist() == [0, 3, 6, 9, 12, 15]
        assert c.h["depth"].chunks == (1, 1, 16, 24)
    assert open(a, "rb").read() == before and verify_file(b)["ok"]
    assert abs(os.path.getsize(b) - os.path.getsize(a)) < 40000


def test_upgrade_clips(tmp_path):
    a, b = old(tmp_path / "a.h5", F=7), str(tmp_path / "b.h5")
    assert upgrade(a, b, clips=list("xxxyyzz"))[:2] == (3, 3)
    with H5Cam.open(b) as c, h5py.File(a) as h:
        assert c.seqs == ["x", "y", "z"] and c.clip_ids.tolist() == [0, 1, 2] and c.frame_valid.sum(0).tolist() == [3, 2, 2]
        assert c.frames.tolist() == [[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [0, 2], [1, 2]]
        assert (c.stack("depth") == h["depth"][:]).all() and (c.stack("K_native") == h["K_native"][:]).all()
        assert np.isnan(c.h["K_native"][2, 1]).all() and (c.h["native_wh"][2, 2] == -1).all()
    with pytest.raises(ValueError, match="'x' are not stored one after another"):
        upgrade(a, tmp_path / "c.h5", clips=list("xxyyxzz"))
    with pytest.raises(ValueError, match="one name per frame"):
        upgrade(a, tmp_path / "c.h5", clips=list("xxy"))


def test_upgrade_adds_meta(tmp_path):
    a = old(tmp_path / "a.h5")
    upgrade(a, tmp_path / "b.h5", "photos", meta=dict(seqs=["v"] * 6, src_frame_ids=[f"f{i}" for i in range(6)]))
    with H5Cam.open(tmp_path / "b.h5") as c:
        assert c.seqs == ["v"] * 6 and c.index_of("f4") == (0, 4)
    with pytest.raises(ValueError, match="has .'cam_ids'. already"):
        upgrade(a, tmp_path / "c.h5", "photos", meta=dict(cam_ids=range(6)))


def test_upgrade_refuses(tmp_path):
    a, b = old(tmp_path / "a.h5"), tmp_path / "b.h5"
    with pytest.raises(ValueError, match="say what the frames are"):
        upgrade(a, b)
    upgrade(a, b, "video")
    with pytest.raises(FileExistsError):
        upgrade(a, b, "video")
    with pytest.raises(ValueError, match="already"):
        upgrade(b, tmp_path / "c.h5", "video")
    with h5py.File(a, "r+") as h:
        h["meta/strange"] = 1
    with pytest.raises(ValueError, match=r"no place in the new layout: \['strange'\]"):
        upgrade(a, tmp_path / "c.h5", "video")
    assert not list(tmp_path.glob("c.h5*"))


@pytest.mark.parametrize("what", ["img/3_0", "depth", "K", "K_native", "meta/cam_ids"])
def test_compare_sees_one_changed_value(tmp_path, what):
    a, b = old(tmp_path / "a.h5"), tmp_path / "b.h5"
    upgrade(a, b, "video")
    compare(a, b)
    with h5py.File(b, "r+") as h:
        d = h[what]
        at = (40,) if what.startswith("img") else (3, 0) + (0,) * (d.ndim - 2)
        d[at] = d[at] + 1
    with pytest.raises(ValueError, match="differs"):
        compare(a, b)


def test_upgrade_command_on_a_folder(tmp_path):
    for i in range(3):
        old(tmp_path / "old" / f"{i}.h5" if (tmp_path / "old").mkdir(exist_ok=True) is None else None, seed=i)
    run = lambda *a: subprocess.run([sys.executable, "-m", "h5scene.upgrade", *map(str, a)], capture_output=True, text=True)
    r = run(tmp_path / "old", "--as", "photos", "--out", tmp_path / "new")
    assert r.returncode == 0 and "3 converted" in r.stdout, r.stderr
    assert [H5Cam.peek(tmp_path / "new" / f"{i}.h5")["TNHW"] for i in range(3)] == [(1, 6, 16, 24)] * 3
    assert "--as video" in run(tmp_path / "old", "--out", tmp_path / "x").stderr
    assert "another folder" in run(tmp_path / "old", "--as", "video", "--out", tmp_path / "old").stderr


def test_upgrade_a_rig(tmp_path):
    P = [old(tmp_path / f"{i}.h5", seed=i, extra=False) for i in range(2)]
    rig = tmp_path / "rig.h5"
    with h5py.File(rig, "w") as h:                                                        # as H5CamRig.build wrote it
        h.attrs.update(file_type="h5camrig", TNHW=np.array([6, 2, 16, 24]), is_metric=True, cam_files=np.array(["0.h5", "1.h5"], dtype=STR), cam_hw=np.array([[16, 24]] * 2))
        for t in range(6):
            for n in range(2):
                h[f"img/{t}_{n}"] = h5py.ExternalLink(f"{n}.h5", f"/img/{t}")
        for k, s in (("depth", (16, 24)), ("mask", (16, 24)), ("K", (3, 3)), ("T", (4, 4))):
            with h5py.File(P[0]) as c:
                lay = h5py.VirtualLayout((6, 2, *s), c[k].dtype)
            for n in range(2):
                lay[:, n] = h5py.VirtualSource(f"{n}.h5", k, (6, *s))
            h.create_virtual_dataset(k, lay)
        h["meta/dataset"], h["meta/scene"] = "d", "s"
    assert upgrade(rig, tmp_path / "new.h5") == (6, 2, 16, 24)
    with H5Cam.open(tmp_path / "new.h5") as c:
        assert c.clip_ids.tolist() == [0, 0] and c.synced(0, 1, t=3)
        for n in range(2):
            with h5py.File(P[n]) as h:
                assert (c.h["depth"][:, n] == h["depth"][:]).all() and c.img_bytes(4, n) == h["img/4"][:].tobytes() and (c.h["T"][:, n] == h["T"][:]).all()
    os.remove(P[1])
    with pytest.raises(FileNotFoundError, match="camera files that are gone"):
        upgrade(rig, tmp_path / "again.h5")
