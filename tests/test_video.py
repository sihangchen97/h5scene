"""H5Video: the frame that comes back is the frame asked for (every synthetic frame carries its number), offsets, one frame
rate, and the access H5Cam and H5Video share."""
import multiprocessing
import os
import shutil
import subprocess

import cv2
import h5py
import numpy as np
import pytest

from h5scene import EmptySlotError, H5Cam, H5Video
from h5scene.check import check_file
from h5scene.h5video import probe
from h5scene.verify import verify_any

BITS = 8


def image(i, H=48, W=64):
    """a picture with the number i as black and white bars, and something that moves"""
    f = np.full((H, W, 3), 128, np.uint8)
    for b in range(BITS):
        f[: H // 2, b * W // BITS:(b + 1) * W // BITS] = 255 * (i >> b & 1)
    f[H // 2:, i % W] = (255, 0, 0)
    return f


def number(f):
    H, W = f.shape[:2]
    return sum(int(f[H // 8:H // 3, b * W // BITS + 2:(b + 1) * W // BITS - 2].mean() > 128) << b for b in range(BITS))


def video(path, n, fps=24.0, first=0, H=48, W=64):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert w.isOpened()
    for i in range(n):
        w.write(image(first + i, H, W)[..., ::-1])
    w.release()
    return str(path)


@pytest.fixture
def two(tmp_path):
    """two synchronised cameras, the second starts 5 rows late: row t shows number t in both"""
    a, b = video(tmp_path / "a.mp4", 40), video(tmp_path / "b.mp4", 30, first=5, H=32, W=48)
    v = H5Video.create(tmp_path / "v.h5", [a, b], offsets=[0, 5], clip_ids=[0, 0])
    yield v, a, b
    v.close()


def test_every_frame_in_any_order(two):
    v, *_ = two
    assert v.shape == (40, 2, 48, 64) and len(v) == 70 and v.cam_hw == [(48, 64), (32, 48)]
    order = np.random.default_rng(0).permutation(len(v))
    for t, n in [*v.frames.tolist(), *v.frames[order].tolist()]:
        assert number(v.rgb(t, n)) == t
    assert v.rgb(7, 1).shape == (32, 48, 3)


def test_long_key_frame_interval(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs the ffmpeg program")
    src, out = video(tmp_path / "a.mp4", 120), tmp_path / "b.mp4"
    if subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-c:v", "libx264", "-g", "60", "-bf", "3", "-crf", "10", out]).returncode:
        pytest.skip("this ffmpeg has no libx264")
    with H5Video.create(tmp_path / "v.h5", out) as v:
        assert 1 < v.h["video/0"].attrs["gop"] <= 60
        for t in (119, 0, 61, 60, 59, 3, 100, 101, 99, 1):
            assert number(v.rgb(t, 0)) == t


def test_offsets_and_padding(two):
    v, *_ = two
    assert v.offsets.tolist() == [0, 5] and v.video_frame(5, 1) == 0 and v.video_frame(34, 1) == 29
    assert v.synced(0, 1, 10) and not v.synced(0, 1, 2) and v.views_at(2) == [0]
    for t in (4, 35):
        with pytest.raises(EmptySlotError):
            v.rgb(t, 1)
    with pytest.raises(ValueError, match="fixed at create"):
        v.set_meta("offsets", [0, 6])


def test_bytes_are_kept_and_nothing_else_needed(two, tmp_path):
    v, a, b = two
    path = v.path
    assert v.video_bytes(0) == open(a, "rb").read() and v.video_bytes(1) == open(b, "rb").read()
    v.close()
    os.remove(a), os.remove(b)
    moved = tmp_path / "an odd, name:with %signs.h5"
    os.rename(path, moved)
    with H5Video.open(moved) as w:
        assert number(w.rgb(33, 1)) == 33


def test_everything_else_is_h5cam(tmp_path):
    a, b = video(tmp_path / "a.mp4", 40), video(tmp_path / "b.mp4", 30, first=5)
    v = H5Video.create(tmp_path / "v.h5", [a, b], offsets=[0, 5], clip_ids=[0, 0])
    F, path = len(v), v.path
    P = np.tile(np.eye(4, dtype=np.float32), (F, 1, 1))
    P[:, 0, 3] = np.arange(F)
    v.set_K(np.array([[50, 0, 32], [0, 50, 24], [0, 0, 1.]]))
    v.set_pose_c2w(P)
    v.set_meta(dataset="d", scene="s", seqs=["left", "right"])
    v.close()
    with H5Video.open(path) as w:
        assert w.sections == {"img", "K", "T"} and w.fps == 24.0 and w.scene == "s"
        assert w.pose_c2w(5, 1)[0, 3] == 40 and np.isnan(w.h["T"][0, 1]).all()
        ts = w.timestamps
        assert ts[24, 0] == 1.0 and ts[24, 1] == 1.0 and np.isnan(ts[0, 1]) and len(w.stack("timestamps")) == F
    pk = H5Video.peek(path)
    assert pk["fps"] == 24.0 and pk["offsets"] == (0, 5) and pk["sections"] == ["K", "T", "img"] and pk["n_frames"] == (40, 30)
    for r in (verify_any(path), check_file(path)):
        assert r["ok"], r


def test_streaming_write_of_the_other_sections(two):
    v, *_ = two
    v.allocate(("K",))
    for t, n in v.frames:
        v.write_frame(t, n, K=np.array([[50. + t, 0, 20], [0, 50, 20], [0, 0, 1]]))
    v.finalize()
    assert v.K(9, 1)[0, 0] == 59


def test_shared_ways_of_reading(two, tmp_path):
    v, *_ = two
    with H5Cam.create(tmp_path / "c.h5", 40, 1, 48, 64) as c:
        c.set_rgb(np.stack([image(i) for i in range(40)]), fmt="png")
        for x in (c, v):
            assert [(t, number(f)) for t, f in x.iter_rgb(0, 3, 20, 4)] == [(t, t) for t in (3, 7, 11, 15, 19)]
            assert [number(f) for f in x.rgbs([30, 2, 30, 1], 0)] == [30, 2, 30, 1]
            assert x.rgbs([], 0).shape == (0, 48, 64, 3)
            with pytest.raises(IndexError):
                x.rgbs([1, 40], 0)
    assert [t for t, _ in v.iter_rgb(1)] == list(range(5, 35))


def test_in_order_and_batches_do_not_jump(two, monkeypatch):
    v, *_ = two
    jumps = []
    class Cap:                                                    # counts the jumps, passes everything on
        def __init__(self, c): self.c = c
        def set(self, k, x): jumps.append(x); return self.c.set(k, x)
        def __getattr__(self, k): return getattr(self.c, k)
    from h5scene import h5video
    real = h5video._open
    monkeypatch.setattr(h5video, "_open", lambda *a, **k: Cap(real(*a, **k)))
    for t in range(v.T):                                          # both cameras of a moment, moment by moment
        for n in v.views_at(t):
            assert number(v.rgb(t, n)) == t
    assert jumps == []
    v.rgbs([20, 3, 11], 0)
    assert len(jumps) == 1                                        # back to 3, then forward


def test_returned_images_are_independent(two):
    v, *_ = two
    v.rgb(3, 0)[:] = 0
    v.bgr(3, 0)[:] = 0
    assert number(v.rgb(3, 0)) == 3 and np.array_equal(v.bgr(3, 0), v.rgb(3, 0)[..., ::-1])


def _in_child(v, ts, out):
    out.put([number(f) for f in v.rgbs(ts, 0)])                   # an inherited object
    v.close()
    with H5Video.open(v.path) as w:                               # and a new one
        out.put(number(w.rgb(ts[0], 0)))


def test_after_a_fork(tmp_path):
    """what a data loader does: the parent has read already, workers are forked, read, close and end"""
    src = video(tmp_path / "a.mp4", 60, H=720, W=1280)            # large: decoder and cv2 use threads
    H5Video.create(tmp_path / "v.h5", src).close()
    with H5Video.open(tmp_path / "v.h5") as v:
        assert number(v.rgb(10, 0)) == 10
        ctx = multiprocessing.get_context("fork")
        out = ctx.Queue()
        for ts in ([11, 2, 59], [40, 41, 5]):
            p = ctx.Process(target=_in_child, args=(v, ts, out))
            p.start()
            try:
                assert out.get(timeout=60) == ts and out.get(timeout=60) == ts[0]
                p.join(60)
                assert p.exitcode == 0
            finally:
                p.kill()
        assert number(v.rgb(11, 0)) == 11                         # the parent goes on


def test_refused(tmp_path):
    a, b = video(tmp_path / "a.mp4", 60), video(tmp_path / "b.mp4", 60, fps=30.0)
    out = tmp_path / "v.h5"
    for bad, kw in ((dict(videos=[a, b], clip_ids=[0, 1]), "one frame rate per file"), (dict(videos=[a, a]), "clip_ids is missing"),
                    (dict(videos=[a, a], clip_ids=[0, 0], offsets=[2, 5]), "smallest must be 0"),
                    (dict(videos=[a, a], clip_ids=[0, 0], offsets=[0, 100]), "without any frame"), (dict(videos=[]), "at least one video")):
        with pytest.raises(ValueError, match=kw):
            H5Video.create(out, **bad)
        assert not out.exists()
    (tmp_path / "x.mp4").write_bytes(b"no video")
    with pytest.raises(ValueError, match="cannot be opened"):
        H5Video.create(out, tmp_path / "x.mp4")
    with pytest.raises(FileNotFoundError):
        H5Video.create(out, tmp_path / "missing.mp4")


def test_variable_frame_rate_is_refused(tmp_path):
    if not shutil.which("ffmpeg"):
        pytest.skip("needs the ffmpeg program")
    src, out = video(tmp_path / "a.mp4", 60), tmp_path / "vfr.mp4"
    if subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-vf", "setpts='if(lt(N,30),N,30+(N-30)*3)/24/TB'", "-fps_mode", "vfr", "-c:v", "mpeg4", out]).returncode:
        pytest.skip("this ffmpeg cannot write the test video")
    with pytest.raises(ValueError, match="not constant"):
        probe(out)


def test_image_calls_say_what_to_do(two):
    v, *_ = two
    for f in (lambda: v.img_bytes(0, 0), lambda: v.set_rgb(np.zeros((70, 48, 64, 3), np.uint8)), lambda: v.allocate(("img",)),
              lambda: v.del_section("img"), lambda: H5Video.pack("x", [])):
        with pytest.raises(TypeError):
            f()
    with pytest.raises(ValueError, match="open it with H5Video"):
        H5Cam.open(v.path)


def test_broken_files_do_not_open(two):
    v, *_ = two
    path = v.path
    v.close()
    with h5py.File(path, "r+") as h:
        h["meta/offsets"][1] = 6
    with pytest.raises(ValueError, match="does not fit its offset"):
        H5Video.open(path)
    with h5py.File(path, "r+") as h:
        h["meta/offsets"][1] = 5
        b = h["video/1"][:]
        a = dict(h["video/1"].attrs)
        del h["video/1"]
        d = h.create_dataset("video/1", data=b, chunks=(100,))
        for k, x in a.items():
            d.attrs[k] = x
    with pytest.raises(ValueError, match="not one block"):
        H5Video.open(path)


def test_extras_in_groups(two):
    v, *_ = two
    a = np.arange(len(v) * 2).reshape(-1, 2)
    v.set_extra("custom/actions", a, columns="x y")
    v.set_extra("source/pos", a / 2)
    assert np.array_equal(v.stack("custom/actions"), a) and np.array_equal(v.stack("source/pos"), a / 2)
    assert (v.h["custom/actions"][0, 1] == -1).all() and v.h["custom/actions"].attrs["columns"] == "x y"
    for bad in ("video/0", "meta/x", "K"):
        with pytest.raises(ValueError, match="its own writer"):
            v.set_extra(bad, a)
