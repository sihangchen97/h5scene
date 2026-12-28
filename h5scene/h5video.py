"""H5Video: an H5Cam whose images are videos. Everything else (K, poses, depth, mask, meta, clip ids, the
(T, N, H, W) grid) is H5Cam's, and so is the access: rgb(t, n), iter_rgb(n), rgbs(ts, n).

    attrs.file_type "h5video"; attrs.fps f64: ONE rate for the file
    /video/{n}      uint8, the video file of recording n byte for byte (never re-encoded), contiguous;
                    attrs frames (counted, not from the header), gop (frames per key frame, about)
    /meta/offsets   int64 (N,): the row frame 0 of recording n sits in. Row t shows frame t - offsets[n]

Synchronised recordings (the same clip id) are lined up by their offsets. timestamps, if not set, are row / fps.

Reading: the block of a recording is a plain stretch of the .h5 file, so the decoder reads it in place, as fast as a
separate video file. One decoder per recording stays open inside the object until close(). In time order a frame costs a
few ms, a jump costs up to a whole key frame interval (0.2-0.8 s for 1080p with 250 frames between key frames):
    for t, im in v.iter_rgb(0): …          # all frames of a recording, one in memory at a time
    for t in …: for n in …: v.rgb(t, n)    # all cameras of a moment, every camera still goes forward
    v.rgbs([900, 3, 4], 0)                 # a batch: decoded in time order, returned in the order asked for
Not thread-safe (one object per thread). After a fork every process opens its own decoders.
"""
import os
import os.path as osp
import weakref

import cv2
import numpy as np

from .codecs import SECTIONS
from .h5base import MetaSpec
from .h5cam import H5Cam

_BLOCK = 1 << 26


def _open(url, threads=0):
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads] if threads else [])
    if not cap.isOpened():
        raise ValueError(f"cannot be opened as a video: {url}")
    return cap


def _gop(url, frames):
    """Frames per key frame (average), from the packets, nothing is decoded; the frame count if it cannot be told."""
    cap = _open(url)
    try:
        if not cap.set(cv2.CAP_PROP_FORMAT, -1):
            return frames
        keys = 0
        while cap.grab():
            keys += cap.get(cv2.CAP_PROP_LRF_HAS_KEY_FRAME) != 0
    finally:
        cap.release()
    return int(np.ceil(frames / keys)) if keys else frames


def probe(path):
    """Read a video file once from start to end: {"frames", "hw", "fps", "gop"}. Refused: a frame rate that is not constant,
    and a file in which a jump lands on another frame than counting does."""
    path = osp.abspath(str(path))
    if not osp.isfile(path):
        raise FileNotFoundError(f"no such video: {path}")
    fix = (f"Make a clean copy first: ffmpeg -i {path} -fps_mode cfr -r FPS -c:v libx264 -crf 12 -g 30 OUT.mp4")
    cap = _open(path)
    try:
        fps, guess = float(cap.get(cv2.CAP_PROP_FPS)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not (np.isfinite(fps) and fps > 0):
            raise ValueError(f"{path}: no frame rate in the file. {fix}")
        keep, ms, hw = dict.fromkeys(sorted({0, guess // 3, 2 * guess // 3, guess - 1} - {-1})), [], None
        while cap.grab():
            i = len(ms)
            ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            if i in keep:
                keep[i] = cap.retrieve()[1]
                hw = keep[i].shape[:2]
        if not ms:
            raise ValueError(f"{path}: no frame could be decoded")
        late = np.abs(np.array(ms) - ms[0] - np.arange(len(ms)) * 1000 / fps).max() * fps / 1000
        if late > .5:
            raise ValueError(f"{path}: the frame rate is not constant: a frame is {late:.1f} frames off a steady {fps:g} fps. {fix}")
        for i in sorted((i for i, f in keep.items() if f is not None), reverse=True):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if not ok or not np.array_equal(f, keep[i]):
                raise ValueError(f"{path}: jumping to frame {i} gives another frame than counting to it. {fix}")
    finally:
        cap.release()
    return {"frames": len(ms), "hw": hw, "fps": fps, "gop": _gop(path, len(ms))}


class _Decoder:
    """One open video. read(i): the next frame and small steps forward are decoded in passing, anything else is a jump."""

    live, inherited = weakref.WeakSet(), []

    def __init__(self, url, gop, threads):
        self.url, self.gop, self.threads, self.cap = url, gop, threads, None
        self.live.add(self)

    def _start(self):
        self.cap, self.pos, self.last = _open(self.url, self.threads), 0, (None, None)

    @classmethod
    def _forked(cls):
        """In a new child process: the parent's decoders have no threads here, and even freeing one would wait for them
        for ever. Put them aside untouched; the next read opens a new one."""
        for d in list(cls.live):
            if d.cap is not None:
                cls.inherited.append(d.cap)
                d.cap = None

    def read(self, i):
        """frame i, (H, W, 3) uint8 BGR; the array is kept: do not write into it"""
        if self.cap is None:
            self._start()
        if self.last[0] == i:
            return self.last[1]
        if not self.pos <= i <= self.pos + self.gop:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self.pos = i
        while self.pos < i and self.cap.grab():
            self.pos += 1
        ok, f = self.cap.read()
        if not ok:
            self.close()
            raise OSError(f"frame {i} cannot be decoded: {self.url}")
        self.pos, self.last = i + 1, (i, f)
        return f

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = None


os.register_at_fork(after_in_child=_Decoder._forked)


class H5Video(H5Cam):
    """N videos of one frame rate in one file, on the grid of H5Cam: see the module docstring."""

    FILE_TYPE = "h5video"
    ATTR_KEYS = {**H5Cam.ATTR_KEYS, "fps": float}
    META_KEYS = {**H5Cam.META_KEYS, "offsets": MetaSpec(np.ndarray, dtype=np.int64, length="N")}

    # decoder threads per recording: 1 = 14 ms, 4 = 6 ms, 16 = 3.5 ms per 1080p frame; set it on the object before reading
    threads = 4

    # ---- create ----
    @classmethod
    def create(cls, path, videos, offsets=None, clip_ids=None, is_metric=False):
        """videos: the video files, one per recording (a single path = one recording). They are read once in full (frames
        counted, constant frame rate and jumps checked), then copied byte for byte.
        offsets: the row frame 0 of each video sits in (default 0): a camera that starts 5 frames late gets 5.
        clip_ids: as in H5Cam, the SAME id = synchronised; required for more than one video.
        Then, as in H5Cam: set_K, set_pose_c2w, set_depth_…, set_meta: one entry per frame, in the order of .frames."""
        videos = [videos] if isinstance(videos, (str, os.PathLike)) else list(videos)
        if not videos:
            raise ValueError("need at least one video")
        N = len(videos)
        ids = cls._clip_list(clip_ids, N)
        off = cls._int_list("offsets", [0] * N if offsets is None else offsets, N)
        if min(off) != 0:
            raise ValueError(f"offsets {off}: the smallest must be 0, the row the earliest video starts in")
        if osp.abspath(str(path)) in [osp.abspath(str(v)) for v in videos]:
            raise ValueError(f"the output {path} is one of the videos")
        info = [probe(v) for v in videos]
        T, fps = max(o + i["frames"] for o, i in zip(off, info)), info[0]["fps"]
        for v, i in zip(videos, info):                  # rates may differ in the last digits: at most half a frame apart at the end
            if abs(i["fps"] - fps) / fps * T > .5:
                raise ValueError(f"one frame rate per file: {videos[0]} has {fps:g} fps, {v} has {i['fps']:g}. Put them into "
                                 f"two files, or resample one: ffmpeg -i {v} -fps_mode cfr -r {fps:g} -c:v libx264 -crf 12 -g 30 OUT.mp4")
        valid = np.zeros((T, N), bool)
        for n, (o, i) in enumerate(zip(off, info)):
            valid[o:o + i["frames"], n] = True
        hw = np.array([i["hw"] for i in info])
        if not valid.any(1).all():
            raise ValueError(f"offsets {off} leave rows without any frame")
        cam = super().create(path, T, N, *hw.max(0).tolist(), is_metric=is_metric, clip_ids=ids, frame_valid=valid, cam_hw=hw)
        try:
            del cam._h["img"]
            cam.set_attr("fps", fps)
            cam._h["meta"].create_dataset("offsets", data=np.array(off, np.int64))
            for n, (v, i) in enumerate(zip(videos, info)):
                size = osp.getsize(v)
                d = cam._h.create_dataset(f"video/{n}", (size,), np.uint8)          # no chunks, no filter: one block in the file
                with open(v, "rb") as f:
                    for a in range(0, size, _BLOCK):
                        d[a:a + _BLOCK] = np.frombuffer(f.read(_BLOCK), np.uint8)
                d.attrs["frames"], d.attrs["gop"] = i["frames"], i["gop"]
            cam._h.flush()
            cam._init_state()
            cam._check_sections()
        except BaseException:
            cam._abort_create()
            raise
        return cam

    @classmethod
    def pack(cls, *a, **k):
        raise TypeError("H5Video.create takes all videos at once: create(path, [video, …], offsets=[…], clip_ids=[…])")

    # ---- open-time consistency ----
    def _init_state(self):
        super()._init_state()
        self._dec = {}
        m = self._h["meta"]
        self._off = m["offsets"][:].astype(np.int64) if "offsets" in m else None

    def _check_sections(self):
        super()._check_sections()
        bad = lambda s: ValueError(f"{self.path}: broken h5video file: {s}")
        if self._off is None or self._off.shape != (self.N,):
            raise bad("/meta/offsets is missing or not one per recording")
        if set(self._h.get("video") or ()) != {str(n) for n in range(self.N)}:
            raise bad(f"/video needs the entries 0 .. {self.N - 1}")
        for n in range(self.N):
            d = self._h[f"video/{n}"]
            if d.chunks is not None or d.id.get_offset() is None:
                raise bad(f"/video/{n} is not one block (h5repack with chunks or a filter?)")
            r = self.rows(n)
            if (int(r[0]), len(r), int(r[-1]) - int(r[0]) + 1) != (int(self._off[n]), int(d.attrs["frames"]), len(r)):
                raise bad(f"frame_valid of recording {n} does not fit its offset {self._off[n]} and {d.attrs['frames']} frames")

    def has(self, name):
        return "video" in self._h if name == "img" else super().has(name)

    @classmethod
    def _peek_extra(cls, h):
        out = super()._peek_extra(h)
        return {**out, "sections": sorted({*out["sections"], "img"}), "offsets": tuple(int(x) for x in h["meta/offsets"][:])}

    # ---- time ----
    @property
    def offsets(self):
        """int64 (N,): the row frame 0 of each recording sits in."""
        return self._off.copy()

    def video_frame(self, t, n):
        """The number of frame (t, n) in its own video: t - offsets[n]."""
        self._slot(t, n, "video_frame")
        return int(t - self._off[n])

    def _slots(self, name):
        v = super()._slots(name)
        if v is None and name == "timestamps":
            v = np.where(self._valid, np.arange(self.T)[:, None] / float(self.attr("fps")), np.nan)
        return v

    def _meta_check(self, name, value, new=None):
        if name == "offsets":
            raise ValueError("offsets are fixed at create: K, poses and depth are stored by row")
        return super()._meta_check(name, value, new)

    def _meta_value(self, name, value):
        if name == "offsets":
            raise ValueError("offsets cannot be removed")
        return super()._meta_value(name, value)

    # ---- reads ----
    def _video(self, n):
        if n not in self._dec:
            d = self._h[f"video/{n}"]
            a = d.id.get_offset()
            self._dec[n] = _Decoder(f"subfile,,start,{a},end,{a + d.size},,:{osp.abspath(self.path)}", int(d.attrs["gop"]), self.threads)
        return self._dec[n]

    def _bgr(self, t, n, what):
        self._slot(t, n, what)
        return self._video(int(n)).read(int(t - self._off[n]))

    def rgb(self, t=None, n=None):
        """Frame (t, n) decoded: (H, W, 3) uint8 RGB. Fast in time order, slow for jumps: see iter_rgb and rgbs."""
        return cv2.cvtColor(self._bgr(t, n, "rgb"), cv2.COLOR_BGR2RGB)

    def bgr(self, t=None, n=None):
        """Frame (t, n) decoded as (H, W, 3) uint8 BGR (a copy)."""
        return self._bgr(t, n, "bgr").copy()

    def video_bytes(self, n):
        """The video file of recording n, as it was given to create."""
        self.rows(n)
        return self._h[f"video/{n}"][:].tobytes()

    def close(self):
        for d in getattr(self, "_dec", {}).values():
            d.close()
        self._dec = {}
        super().close()

    # ---- what a video cannot do ----
    def _no(self, what):
        raise TypeError(f"{what}: the images of an H5Video are its videos, given to create and never changed. "
                        f"Single images: H5Cam. Reading: rgb(t, n), iter_rgb(n), rgbs(ts, n), video_bytes(n)")

    def img_bytes(self, t=None, n=None, _name="img_bytes"):
        self._no("img_bytes")

    def _store_img(self, hww):
        self._no("set_rgb / set_bgr")

    def allocate(self, sections=("depth", "K", "T"), depth_hw=None):
        if "img" in sections:
            self._no("allocate('img')")
        return super().allocate(sections, depth_hw)

    def del_section(self, name):
        if name == "img":
            self._no("del_section('img')")
        return super().del_section(name)
