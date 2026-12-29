"""H5Cam: N recordings of one scene in ONE file, (T, N, H, W).

T = time (rows), N = recordings (columns), padded to the longest recording:
    one video                     (T, 1)
    photos of a static scene      (1, N)
    several clips                 (longest, N), all clip_ids different
    synchronised cameras          (T, N), the SAME clip_id
/meta/clip_ids int64 (N,): recordings with the SAME id are synchronised — row t is one
moment in all of them (moving points may be triangulated across them); with DIFFERENT
ids row t means nothing across them. /meta/frame_valid bool (T, N): is there a frame.
An empty slot stores nothing (no /img/{t}_{n}, no depth / mask chunk), its K and T are
NaN, and every reader raises EmptySlotError. /mask is something else: is the DEPTH of a
pixel valid.

`cam.frames` lists the frames that exist as (t, n), recording by recording, each in time
order: THE order of a flat list of frames. The set_* writers take, and stack() returns,
one entry per frame in that order.

One code path per section — the layout table in codecs/sections.py drives the writers and
the filter policy. depth / depth_conf may be stored smaller (h, w) (same aspect ratio, all
recordings of one size); reads resize back. The old layouts (THW files, H5CamRig) are not
read: DeprecatedLayoutError with the command that converts them (upgrade.py).
"""
import operator
import os
import os.path as osp
import warnings

import numpy as np

from .codecs import (FRAME_SHAPE, SECTIONS, broadcast_matrix, check_K, check_pose,
                     conf_frame, depth_hw_ok, depth_mask as _dm, filter_args, has, img_hw,
                     mm_frame, meters_frame,
                     normalize_img_array, normalize_img_bytes, normalize_img_paths,
                     to_conf, to_mask, to_mm, to_meters_mm)
from .codecs.rgb import decode_rgb
from .h5base import H5Base, MetaSpec, _as_str


class EmptySlotError(IndexError):
    """A (t, n) slot that is padding: recording n has no frame at row t."""


# the value of an empty slot in a per-frame array, by dtype kind
_EMPTY = {"f": np.nan, "i": -1, "u": 0, "b": False, "U": "", "O": ""}


class H5Cam(H5Base):
    """N recordings (T, N, H, W) in one file: see the module docstring. create() makes an
    empty one, pack() merges single-recording files, open() reads (attrs + shapes checked)."""

    # the attrs.file_type value (base _check_file_type / peek compare it)
    FILE_TYPE = "h5cam"

    ATTR_KEYS = {"file_type": str,          # always "h5cam" (pinned at create)
                 "TNHW": np.ndarray,       # int64 (4,) = (T, N, Hmax, Wmax)
                 "cam_hw": np.ndarray,     # int64 (N, 2): each recording's own (H, W)
                 "is_metric": bool}
    # length "N" = one per recording, "F" = one per frame, given in the order of cam.frames
    # and stored (T, N) with an empty value in the padding
    META_KEYS = {"dataset": MetaSpec(str),        # top-level dataset name
                 "scene": MetaSpec(str),          # scene id
                 "suffix": MetaSpec(str),         # variant marker (train/val, version)
                 "split": MetaSpec(str),          # train/val split
                 "clip_ids": MetaSpec(np.ndarray, dtype=np.int64, length="N"),
                 "seqs": MetaSpec(str, dtype=np.str_, length="N"),      # the recordings' names
                 "src_frame_idxs": MetaSpec(np.ndarray, dtype=np.int64, length="F"),
                 "src_frame_ids": MetaSpec(str, dtype=np.str_, length="F"),
                                           # STRING ids (the unit is in the name)
                 "timestamps": MetaSpec(float, dtype=np.float64, length="F"),
                 "cam_ids": MetaSpec(np.ndarray, dtype=np.int64, length="F"),
                                           # calibration / lens of each frame
                 "tags": MetaSpec(dict)}          # /meta/tags/* utf-8 (str keys and values)

    # ---- open / create ----
    def __init__(self, path, mode="r"):
        """Open an existing file ("r" or "r+"). Construction goes through create / pack."""
        super().__init__(path, mode=mode)
        try:
            self._check_file_type()
            self._check_axis_attrs()
            self._init_state()
            self._check_sections()
        except Exception:                       # corrupt file, bad TNHW, ...
            self.close()
            raise

    def _init_state(self):
        self.T, self.N, self.H, self.W = (int(x) for x in self.attr("TNHW"))
        m = self._h.get("meta")
        for k in ("clip_ids", "frame_valid"):
            if m is None or k not in m:
                raise ValueError(f"{self.path}: broken h5cam file: /meta/{k} is missing")
        self._clip, self._valid = m["clip_ids"][:].astype(np.int64), m["frame_valid"][:].astype(bool)
        self._hw = [tuple(int(x) for x in r) for r in np.asarray(self.attr("cam_hw")).reshape(-1, 2)]
        if self._valid.shape != (self.T, self.N) or self._clip.shape != (self.N,) or len(self._hw) != self.N:
            raise ValueError(f"{self.path}: broken h5cam file: frame_valid {self._valid.shape}, clip_ids "
                             f"{self._clip.shape}, cam_hw {len(self._hw)} do not fit (T, N) = ({self.T}, {self.N})")
        self._set_frames()
        self._fid_index = None                  # the src_frame_ids lookup cache
        self._allocated, self._written = None, set()   # the streaming state

    def _set_frames(self):
        self._frames = np.argwhere(self._valid.T)[:, ::-1].copy()     # recording by recording, then time
        self._frames.setflags(write=False)

    @classmethod
    def create(cls, path, t=None, n=None, h=None, w=None, is_metric=False, clip_ids=None,
               frame_valid=None, cam_hw=None):
        """Create a new file (overwriting) for T rows, N recordings, H, W (integers >= 1).
        clip_ids: one id per recording, the SAME id = synchronised; required for N > 1.
        frame_valid: bool (T, N), default all True. cam_hw: (N, 2), default (H, W) for all."""
        dims = (t, n, h, w)
        if any(v is None for v in dims):
            raise TypeError("create needs (path, T, N, H, W): one video = (T, 1, H, W), photos of a static scene "
                            "= (1, N, H, W). The old create(path, T, H, W) is gone")
        if any(isinstance(v, bool) for v in dims):
            raise TypeError(f"create needs integral T, N, H, W, not a bool, got {dims}")
        try:
            t, n, h, w = (operator.index(v) for v in dims)
        except TypeError:
            raise TypeError(f"create needs integral T, N, H, W, got {dims}") from None
        if min(t, n, h, w) < 1:
            raise ValueError(f"create needs T, N, H, W >= 1, got {(t, n, h, w)}")
        ids = cls._clip_list(clip_ids, n)
        valid = np.ones((t, n), bool) if frame_valid is None else np.asarray(frame_valid)
        if valid.dtype != bool or valid.shape != (t, n):
            raise ValueError(f"frame_valid must be bool (T, N) = ({t}, {n}), got {valid.dtype} {valid.shape}")
        if not valid.any(0).all():
            raise ValueError(f"recording(s) {np.flatnonzero(~valid.any(0)).tolist()} have no frame")
        if not valid.any(1)[[0, -1]].all():
            raise ValueError("the first and the last row need a frame: T is the longest recording")
        hw = np.tile([h, w], (n, 1)) if cam_hw is None else np.asarray(cam_hw, np.int64)
        if hw.shape != (n, 2) or tuple(hw.max(0)) != (h, w) or hw.min() < 1:
            raise ValueError(f"cam_hw must be ({n}, 2) with the maximum ({h}, {w}), got {hw.tolist()}")
        cam = cls._new_create(path)            # create-mode handle (base)
        try:
            cam.set_attr("file_type", cls.FILE_TYPE)
            cam.set_attr("TNHW", np.array((t, n, h, w), np.int64))
            cam.set_attr("cam_hw", hw.astype(np.int64))
            cam.set_attr("is_metric", bool(is_metric))
            cam._h["meta"].create_dataset("clip_ids", data=np.array(ids, np.int64))
            cam._h["meta"].create_dataset("frame_valid", data=valid)
            cam._h.create_group("img")
            cam._init_state()
        except Exception:
            cam._abort_create()
            raise
        return cam

    @classmethod
    def _clip_list(cls, clip_ids, N):
        if clip_ids is None:
            if N > 1:
                raise ValueError(
                    f"clip_ids is missing: say which of the {N} recordings are synchronised, one id each. "
                    f"All synchronised: clip_ids=[0] * {N}. None, or photos: clip_ids=range({N}). "
                    f"Two synchronised pairs: clip_ids=[0, 0, 1, 1]")
            return [0]
        return cls._int_list("clip_ids", clip_ids, N)

    @staticmethod
    def _int_list(name, v, N):
        v = [v] if isinstance(v, (int, np.integer)) else list(v)
        if len(v) != N or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in v):
            raise ValueError(f"{name} needs {N} integers, one per recording, got {v}")
        return [int(x) for x in v]

    # ---- open-time consistency ----
    def _check_sections(self):
        rg, want = self._h.get("img"), {f"{t}_{n}" for t, n in self._frames}
        if rg is not None and len(rg) and set(rg) != want:
            got = set(rg)
            raise ValueError(f"/img does not match frame_valid: {len(want - got)} missing, {len(got - want)} too many "
                             f"(e.g. {sorted(want ^ got)[:3]})")
        for name in SECTIONS:
            if name not in self._h:
                continue
            s = self._h[name].shape
            if s[:2] != (self.T, self.N):
                raise ValueError(f"{name} axes 0, 1 = {s[:2]} != (T, N) = ({self.T}, {self.N})")
            if name in ("K", "T"):
                if s[2:] != FRAME_SHAPE[name]:
                    raise ValueError(f"{name} frame shape {s[2:]} != {FRAME_SHAPE[name]}")
            elif name == "mask":
                if s[2:] != (self.H, self.W):
                    raise ValueError(f"mask shape {s[2:]} != scene ({self.H}, {self.W})")
            else:
                self._check_depth_hw(name, *s[2:])

    @property
    def shape(self):
        return self.T, self.N, self.H, self.W

    def __len__(self):
        """The number of frames that exist (not T): len(cam.frames)."""
        return len(self._frames)

    @property
    def sections(self):
        """The present sections ('img' when any frames are stored)."""
        return {n for n in ("img", *SECTIONS) if self.has(n)}

    @classmethod
    def _peek_extra(cls, h):
        """The listing keys beyond the registries."""
        m = h["meta"]
        return {"sections": sorted(n for n in ("img", *SECTIONS) if n in h),
                "clip_ids": tuple(int(x) for x in m["clip_ids"][:]),
                "n_frames": tuple(int(x) for x in m["frame_valid"][:].sum(0))}

    def __repr__(self):
        return (f"<{type(self).__name__} {self.path} shape={self.shape} frames={len(self)} "
                f"sections={sorted(self.sections)}>")

    def has(self, name):
        return has(self._h, name)

    # ---- who is where: slots, recordings, synchronisation ----
    @property
    def frames(self):
        """int (F, 2): the (t, n) of every frame that exists, recording by recording, each in time order."""
        return self._frames

    @property
    def frame_valid(self):
        """bool (T, N): is there a frame in slot (t, n); False = padding."""
        return self._valid.copy()

    @property
    def clip_ids(self):
        """int64 (N,): the SAME id = synchronised recordings (row t is one moment)."""
        return self._clip.copy()

    @property
    def cam_hw(self):
        """[(H, W)] * N: the recordings' own sizes."""
        return list(self._hw)

    def set_clip_ids(self, ids):
        """Correct the clip ids (file opened "r+"); timestamps, if any, are checked again."""
        return self.set_meta("clip_ids", self._int_list("clip_ids", ids, self.N))

    def rows(self, n):
        """The rows recording n has a frame in, ascending."""
        if not 0 <= n < self.N:
            raise IndexError(f"recording {n} out of range (N={self.N})")
        return np.flatnonzero(self._valid[:, n])

    def synced(self, a, b, t=None):
        """May a and b be used as views of ONE moment (moving points triangulated)? With t: at this row."""
        ok = self._clip[a] == self._clip[b]
        return bool(ok if t is None else ok and self._valid[t, a] and self._valid[t, b])

    def views_at(self, t, clip_id=None):
        """The recordings that see the moment of row t: [n, …] of one clip. clip_id may be left out if the file has one."""
        ids = np.unique(self._clip)
        if clip_id is None:
            if len(ids) > 1:
                raise ValueError(f"row {t} is not one moment here: the file has clips {ids.tolist()} that are not "
                                 f"synchronised. Say which one: views_at({t}, clip_id=…)")
            clip_id = ids[0]
        return np.flatnonzero((self._clip == clip_id) & self._valid[t]).tolist()

    def stack(self, name):
        """(F, …): a (T, N, …) dataset of the file (a section, or an extra one such as K_native) or a per-frame
        meta key, only the frames that exist, in the order of cam.frames, as stored (depth: uint16 mm).
        None if a meta key is not set. Images: np.stack([cam.rgb(t, n) for t, n in cam.frames])."""
        spec = self.META_KEYS.get(name)
        if spec is not None and spec.length == "F":
            v = self._slots(name)
            return None if v is None else np.array([v[t, n] for t, n in self._frames], dtype=v.dtype)
        if name in ("img", "rgb"):
            raise ValueError("images are not stacked: np.stack([cam.rgb(t, n) for t, n in cam.frames])")
        if name not in self._h:
            raise KeyError(f"no {name} section")
        d = self._h[name]
        if d.shape[:2] != (self.T, self.N):
            raise ValueError(f"/{name} is {d.shape}, not one entry per (T, N) = ({self.T}, {self.N})")
        if len(self) == self.T * self.N and 1 in (self.T, self.N):
            return d[:, 0] if self.N == 1 else d[0]
        out = np.empty((len(self), *d.shape[2:]), d.dtype)
        for i, (t, n) in enumerate(self._frames):
            out[i] = d[t, n]
        return out

    # ---- per-frame meta: given flat (one per frame), stored (T, N) ----
    def _slots(self, name):
        m = self._h.get("meta")
        if m is None or name not in m:
            return None
        v = m[name][:]
        return np.array([[_as_str(x) for x in r] for r in v], dtype=object) if v.dtype.kind == "O" else v

    @property
    def src_frame_idxs(self):
        """int64 (T, N) source frame numbers, -1 = empty slot; None = not recorded. Flat: stack(...)."""
        return self._slots("src_frame_idxs")

    @property
    def src_frame_ids(self):
        """str (T, N) source ids, "" = empty slot; None = not recorded."""
        return self._slots("src_frame_ids")

    @property
    def timestamps(self):
        """f64 (T, N) seconds, NaN = empty slot; None = not recorded."""
        return self._slots("timestamps")

    @property
    def cam_ids(self):
        """int64 (T, N): the calibration / lens of each frame, -1 = empty slot; None = not recorded (NOT "one
        camera"). Ids only mean "same / different camera" within the file."""
        return self._slots("cam_ids")

    @property
    def seqs(self):
        """[str] * N: the recordings' names, or None."""
        m = self._h.get("meta")
        return None if m is None or "seqs" not in m else [_as_str(x) for x in m["seqs"][:]]

    def _meta_length(self, spec):
        return {"N": self.N, "F": len(self)}.get(spec.length)

    def _meta_check(self, name, value, new=None):
        """src_frame_ids: strings, unique. clip_ids / timestamps: one clip id = one clock."""
        if name == "src_frame_ids":
            ids = list(value)
            for i, x in enumerate(ids):
                if not isinstance(x, str) or not x:
                    raise TypeError(f"src_frame_ids must be non-empty strings (int-like: use "
                                    f"src_frame_idxs); element {i} is {x!r}")
            seen, dup = set(), set()
            for x in ids:                          # O(F) dup scan
                (dup if x in seen else seen).add(x)
            if dup:
                raise ValueError(f"src_frame_ids must be unique; {len(dup)} duplicated, e.g. {sorted(dup)[:5]}")
        elif name == "src_frame_idxs" and len(value) and min(value) < 0:
            raise ValueError("src_frame_idxs must be >= 0 (-1 marks an empty slot)")
        elif name == "clip_ids" and value is not None:
            if self.timestamps is not None and len(value) == self.N and (new or {}).get("timestamps") is None:
                self._check_sync(list(value), self._valid, self.timestamps, None, self._names())
        elif name == "timestamps" and len(value) == len(self) and np.asarray(value).dtype.kind in "fiu":
            ids = (new or {}).get("clip_ids")
            ids = self._clip.tolist() if ids is None or len(ids) != self.N else list(ids)
            self._check_sync(ids, self._valid, self._spread(np.asarray(value, np.float64)), None, self._names())
        return value

    def _names(self):
        return self.seqs or [f"recording {n}" for n in range(self.N)]

    def _spread(self, flat):
        """(F, …) in the order of cam.frames -> (T, N, …) with the empty value in the padding"""
        flat = np.asarray(flat)
        out = np.full((self.T, self.N, *flat.shape[1:]), _EMPTY[flat.dtype.kind], object if flat.dtype.kind == "U" else flat.dtype)
        out[self._frames[:, 0], self._frames[:, 1]] = flat
        return out

    def _meta_value(self, name, value):
        if name == "src_frame_ids":
            self._fid_index = None                  # the index_of cache is stale
        if value is None:
            if name == "clip_ids":
                raise ValueError("clip_ids cannot be removed")
            return None
        spec = self.META_KEYS[name]
        if name == "clip_ids":
            self._clip = np.array(list(value), np.int64)
        if spec.length == "F":
            return self._spread(np.asarray(list(value), dtype=spec.dtype))
        return value

    def set_src_frame_ids(self, ids):
        """[str] * F: the frames' source ids, unique, in the order of cam.frames."""
        return self.set_meta("src_frame_ids", ids)

    def index_of(self, fid):
        """The (t, n) of a source id (cached). KeyError on an unknown id."""
        if self._fid_index is None:
            ids = self.stack("src_frame_ids")
            if ids is None:
                raise ValueError("no src_frame_ids stored (set_src_frame_ids)")
            self._fid_index = {x: (int(t), int(n)) for x, (t, n) in zip(ids, self._frames)}
        if fid not in self._fid_index:
            raise KeyError(f"no frame with id {fid!r}")
        return self._fid_index[fid]

    def indices_of(self, fids):
        """[index_of(f) for f in fids] (the cache is shared)."""
        return [self.index_of(f) for f in fids]

    # ---- writers: one entry per frame, in the order of cam.frames ----
    # img: ONE entry per input kind (arrays / image bytes / file paths)
    def set_rgb(self, rgb, fmt="jpg"):
        """a uint8 RGB ARRAY (F,H,W,3), or an (H,W,3) frame (F=1). Each frame stored as jpg q95
        (fmt="jpg", default) or lossless png (fmt="png"); the policy lives in codecs.rgb.
        Image BYTES: set_rgb_bytes; FILE PATHS: set_rgb_paths."""
        self._store_img(normalize_img_array(rgb, fmt=fmt))

    def set_rgb_bytes(self, frames, fmt="jpg"):
        """a flat (F,) sequence of image BYTES. Per-frame policy in codecs.rgb (q<=95 verbatim,
        else re-encoded q95; fmt="png": png files kept lossless; fmt="keep": jpg and png files
        stored byte for byte, never re-encoded)."""
        self._store_img(normalize_img_bytes(frames, fmt=fmt))

    def set_rgb_paths(self, paths, fmt="jpg"):
        """FILE PATHS (a str/Path or a flat (F,) sequence) read from disk, same per-frame
        policy as set_rgb_bytes. fmt="png": png files kept lossless (RGB8 verbatim);
        fmt="keep": jpg and png files stored byte for byte."""
        self._store_img(normalize_img_paths(paths, fmt=fmt))

    def _one_size(self, what):
        if len(set(self._hw)) > 1:
            raise ValueError(f"{what}: the recordings have different sizes {self._hw} — use allocate + "
                             f"write_frame(t, n, …), or H5Cam.pack of one file per recording")

    def _store_img(self, hww):
        """(H, W, frames) -> /img/{t}_{n} (the frame count + size are checked)."""
        h, w, frames = hww
        self._one_size("set_rgb")
        if len(frames) != len(self):
            raise ValueError(f"rgb gives {len(frames)} frames but the file has {len(self)}")
        if (h, w) != (self.H, self.W):
            raise ValueError(f"rgb size ({h},{w}) != scene ({self.H},{self.W})")
        rg = self._h.require_group("img")
        for k in list(rg):
            del rg[k]
        for (t, n), b in zip(self._frames, frames):
            rg.create_dataset(f"{t}_{n}", data=np.frombuffer(b, np.uint8))

    def set_bgr(self, bgr, fmt="jpg"):
        """(F,H,W,3) uint8 BGR array / an (H,W,3) array (F=1); ARRAYS ONLY (the colour order
        of a file on disk is unknowable). Channels reversed to RGB, then set_rgb."""
        a = np.asarray(bgr)
        if a.dtype != np.uint8:
            raise TypeError(f"set_bgr wants a uint8 BGR array, got {a.dtype.name}")
        if a.ndim not in (3, 4) or a.shape[-1] != 3:
            raise ValueError(f"set_bgr needs 3 channels, (F,H,W,3) or (H,W,3), got {a.shape}")
        self.set_rgb(np.ascontiguousarray(a[..., ::-1]), fmt=fmt)

    def _new_section(self, name, hw=None):
        """The empty (T, N, …) dataset of a section. An unwritten chunk takes no space and reads the fill value."""
        s = SECTIONS[name]
        if name in self._h:
            del self._h[name]
        if s.frame2d:
            return self._h.create_dataset(name, (self.T, self.N, *hw), s.dtype, chunks=(1, 1, *hw),
                                          fillvalue=s.fillvalue, **filter_args(name))
        return self._h.create_dataset(name, (self.T, self.N, *FRAME_SHAPE[name]), s.dtype, fillvalue=np.nan)

    def _write_flat(self, name, a):
        self._one_size(f"set_{name}")
        d = self._new_section(name, a.shape[1:])
        if SECTIONS[name].frame2d:
            for (t, n), f in zip(self._frames, a):
                d[t, n] = f
        else:
            d[:] = self._spread(a.astype(d.dtype))

    def _flat(self, a):
        """(F, h, w), or one (h, w) frame when F == 1"""
        a = np.asarray(a)
        if a.ndim == 2:
            a = a[None]
        if a.ndim != 3 or a.shape[0] != len(self):
            raise ValueError(f"section input must be (F, h, w) with one entry for each of the {len(self)} frames "
                             f"(the order of cam.frames), got {a.shape}")
        return a

    def _set_depth(self, depth, to_mm):
        d = to_mm(self._flat(depth))
        self._check_depth_hw("depth", *d.shape[1:])
        self._write_flat("depth", d)

    def set_depth_mm(self, depth_mm):
        """(F, H, W) INTEGER mm; MM ONLY (a float means meters — use set_depth_meters). May be
        stored smaller (F, h, w) if the aspect ratio H/W matches. gzip4 + shuffle."""
        self._set_depth(depth_mm, to_mm)

    def set_depth_meters(self, depth_m):
        """(F, H, W) float METERS; METERS ONLY (an integer means mm — use set_depth_mm).
        d >= 65.535 m -> 0 (the invalid sentinel). Same (h, w) rules as set_depth_mm."""
        self._set_depth(depth_m, to_meters_mm)

    def set_depth_conf_01(self, conf):
        """(F, H, W) float 0-1; 0-1 FLOATS ONLY. Same (h, w) as depth; f16, gzip4."""
        c = to_conf(self._flat(conf))
        self._check_depth_hw("depth_conf", *c.shape[1:])
        self._write_flat("depth_conf", c)

    def set_mask(self, mask):
        """bool/uint8 (F, H, W) per pixel / (H, W) for all frames / (F,) whole frames; gzip4."""
        self._write_flat("mask", to_mask(mask, len(self), self.H, self.W))

    def set_K(self, K):
        """(3,3) for all frames or (F, 3, 3) float OpenCV PINHOLE intrinsics (check_K in
        codecs.pose). Stored raw."""
        self._write_flat("K", check_K(broadcast_matrix(K, len(self), (3, 3))))

    def set_pose_c2w(self, pose_c2w):
        """(4,4) for all frames or (F, 4, 4) float camera-to-world poses, x right / y down /
        z forward (check_pose in codecs.pose). Stored raw."""
        self._write_flat("T", check_pose(broadcast_matrix(pose_c2w, len(self), (4, 4))))

    def set_extra(self, name, values, **attrs):
        """An extra per-frame dataset h5scene has no rules for (T_raw, K_native, …): values (F, …) in the order of
        cam.frames, stored (T, N, …) with NaN / -1 / False in empty slots; read it with stack(name). attrs: attributes.
        A name may have a group. Convention: "custom/x" = the dataset's own data that is used, "source/x" = original values
        kept as a record only."""
        a = np.asarray(values)
        if name.split("/")[0] in (*SECTIONS, "img", "meta", "video"):
            raise ValueError(f"{name} has its own writer")
        if a.shape[:1] != (len(self),) or a.dtype.kind not in "fiub":
            raise ValueError(f"{name}: one number or array for each of the {len(self)} frames, got {a.dtype} {a.shape}")
        self.write_section(name, self._spread(a))
        for k, v in attrs.items():
            self._h[name].attrs[k] = v

    # ---- reads: ONE frame, slot (t, n), at the recording's own (H, W) ----
    def rgb(self, t=None, n=None):
        """Frame (t, n) decoded: (H, W, 3) uint8 RGB."""
        return decode_rgb(self.img_bytes(t, n, _name="rgb"))

    def img_bytes(self, t=None, n=None, _name="img_bytes"):
        """Frame (t, n)'s stored jpg/png BYTES, undecoded."""
        self._slot(t, n, _name)
        if not self.has("img"):
            raise KeyError("no img frames")
        return self._h["img"][f"{t}_{n}"][:].tobytes()

    def bgr(self, t=None, n=None):
        """Frame (t, n) decoded as (H, W, 3) uint8 BGR (a copy, for direct cv2 use)."""
        return decode_rgb(self.img_bytes(t, n, _name="bgr"))[:, :, ::-1].copy()

    def iter_rgb(self, n, start=0, stop=None, step=1):
        """(t, image) of recording n in time order, one image in memory at a time; rows start <= t < stop, every step-th
        of the frames that exist."""
        r = self.rows(n)
        for t in r[(r >= start) & (r < (self.T if stop is None else stop))][::step].tolist():
            yield t, self.rgb(t, n)

    def rgbs(self, ts, n):
        """(len(ts), H, W, 3) uint8 RGB: the rows ts of recording n, in the order given. Each is decoded once, in time order."""
        ts = [int(t) for t in ts]
        for t in ts:                                    # all or nothing, before the first image is decoded
            self._slot(t, n, "rgbs")
        out = np.empty((len(ts), *self._hw[n], 3), np.uint8)
        for t in sorted(set(ts)):
            out[[i for i, x in enumerate(ts) if x == t]] = self.rgb(t, n)
        return out

    def _own(self, f, n):
        h, w = self._hw[n]
        return f[:h, :w]

    def depth_mm(self, t=None, n=None):
        """Frame (t, n) depth in MM: (H, W) uint16 (a smaller section is resized back — nearest)."""
        return self._own(mm_frame(self._f("depth", t, n, "depth_mm"), self.H, self.W), n)

    def depth_meters(self, t=None, n=None):
        """Frame (t, n) depth in METERS: (H, W) float32."""
        return self._own(meters_frame(self._f("depth", t, n, "depth_meters"), self.H, self.W), n)

    def depth_conf(self, t=None, n=None):
        """Frame (t, n) confidence: (H, W) f32 0-1."""
        return self._own(conf_frame(self._f("depth_conf", t, n), self.H, self.W), n)

    def mask(self, t=None, n=None):
        """Frame (t, n): (H, W) bool, is the DEPTH of a pixel valid."""
        return self._own(self._f("mask", t, n), n)

    def K(self, t=None, n=None):
        return self._f("K", t, n)

    def pose_c2w(self, t=None, n=None):
        """Frame (t, n) c2w pose: (4, 4) float32 camera-to-world."""
        return self._f("T", t, n, "pose_c2w")

    def depth_mask(self, t=None, n=None, conf_min=None):
        """Frame (t, n) usable-depth mask: (H, W) bool, derived on read — depth not an invalid
        sentinel (0 AND 65535 excluded) and, if depth_conf is present, conf > (0 if conf_min
        is None, else conf_min)."""
        mm = mm_frame(self._f("depth", t, n, "depth_mask"), self.H, self.W)
        conf = conf_frame(self._f("depth_conf", t, n), self.H, self.W) if self.has("depth_conf") else None
        return self._own(_dm(mm, conf, conf_min), n)

    # ---- internals ----
    def _slot(self, t, n, what="read"):
        if t is None or n is None:
            raise TypeError(f"{what} needs a time AND a recording: {what}(t, n). The old {what}(t) is gone, a file is "
                            f"(T, N, H, W) now, here {self.shape}. All frames in order: "
                            f"[cam.{what}(t, n) for t, n in cam.frames]")
        if not (0 <= t < self.T and 0 <= n < self.N):
            raise IndexError(f"frame ({t},{n}) out of range (T={self.T}, N={self.N})")
        if not self._valid[t, n]:
            r = self.rows(n)
            raise EmptySlotError(
                f"slot (t={t}, n={n}) is padding: recording {n} has frames in rows {r[0]}..{r[-1]} only "
                f"({len(r)} of {self.T}). Loop over cam.frames or cam.rows({n}), or check cam.frame_valid[t, n]")

    def _f(self, name, t, n, what=None):
        self._slot(t, n, what or name)
        if not self.has(name):
            raise KeyError(f"no {name} section")
        return self._h[name][t, n]

    def del_section(self, name):
        """Delete a stored section (/img: all its frames). depth_conf must go before depth (it
        must share depth's (h, w))."""
        if name not in SECTIONS and name != "img":
            raise ValueError(f"unknown section {name!r}; known: ("
                             f"'img', {', '.join(repr(n) for n in SECTIONS)})")
        if self._allocated is not None and name in self._allocated:
            raise ValueError(f"{name!r} is allocated for write_frame: finalize() first")
        if name == "depth" and "depth" in self._h and "depth_conf" in self._h:
            raise ValueError("delete 'depth_conf' first (it must share depth's (h, w); "
                             "del_section('depth_conf') then del_section('depth'))")
        if name in self._h:
            del self._h[name]
        return self

    def _check_depth_hw(self, name, h, w):
        if not depth_hw_ok(h, w, self.H, self.W):
            raise ValueError(f"{name} size ({h},{w}) incompatible with scene "
                             f"({self.H},{self.W}): smaller but aspect ratio H/W must match")
        if (h, w) != (self.H, self.W):
            self._one_size(f"{name} stored smaller")
        other = {"depth": "depth_conf", "depth_conf": "depth"}[name]
        if other in self._h and self._h[other].shape[2:] != (h, w):
            raise ValueError(f"{name} size ({h},{w}) != {other} size {self._h[other].shape[2:]}")

    # ---- per-frame / streaming write ------------------------
    def allocate(self, sections=("depth", "K", "T"), depth_hw=None):
        """Pre-create the named sections ('img' or a SECTIONS name) for per-frame writing:
        write_frame(t, n, ...) then finalize(). A section already stored must be
        del_section()'d first. depth_hw: (h, w) for depth / depth_conf (default (H, W)).
        Everything is validated BEFORE any dataset is created."""
        if self._allocated is not None:
            raise ValueError("already allocated (write_frame / finalize)")
        names, hw = list(sections), (self.H, self.W)
        if depth_hw is not None:
            try:
                hw = tuple(operator.index(x) for x in depth_hw)
            except TypeError:
                raise TypeError(f"depth_hw must be 2 integers, got {depth_hw!r}") from None
            if len(hw) != 2 or not depth_hw_ok(*hw, self.H, self.W):
                raise ValueError(f"depth_hw {hw} incompatible with scene "
                                 f"({self.H},{self.W}): aspect ratio must match")
            if hw != (self.H, self.W):
                self._one_size("depth_hw")
        for name in names:
            if name == "img":
                if self.has("img"):
                    raise ValueError("img frames are already stored: del_section('img') before allocate")
            elif name not in SECTIONS:
                raise ValueError(f"unknown section {name!r}; known: "
                                 f"('img', {', '.join(repr(n) for n in SECTIONS)})")
            elif name in self._h:
                raise ValueError(f"{name} is already stored: del_section before allocate")
        self._allocated = set(names)                  # all validated — set the state
        self._written = {n: set() for n in names}
        for name in names:
            if name != "img":
                self._new_section(name, (self.H, self.W) if name == "mask" else hw)

    def _frame1(self, name, a):
        """(h, w) or (1, h, w) -> (1, h, w): ONE frame."""
        a = np.asarray(a)
        if a.ndim == 2:
            return a[None]
        if a.ndim == 3 and a.shape[0] == 1:
            return a
        raise ValueError(f"{name} frame must be (h, w) or (1, h, w), got {a.shape}")

    def write_frame(self, t=None, n=None, rgb=None, depth_mm=None, depth_meters=None,
                    depth_conf=None, mask=None, K=None, pose_c2w=None, rgb_fmt="jpg"):
        """Write ONE frame, slot (t, n), into the allocated sections: rgb (an (H,W,3) uint8
        array, stored per rgb_fmt jpg|png, or its jpg/png bytes, also "keep"), depth_mm | depth_meters (one
        of the two), depth_conf, mask, K, pose_c2w — same rules as the set_* methods, sizes =
        the recording's own (cam_hw[n]). EVERY input is validated before the first write."""
        if self._allocated is None:
            raise ValueError("allocate(sections=...) before write_frame")
        self._slot(t, n, "write_frame")
        t, n, (H, W) = int(t), int(n), self._hw[n]
        if depth_mm is not None and depth_meters is not None:
            raise ValueError("write_frame takes one of depth_mm / depth_meters "
                             "(the unit is in the name) — not both")
        conv = {}                                    # validate + convert first
        if rgb is not None:
            self._require_allocated("img")
            h, w, flat = (normalize_img_bytes([bytes(rgb)], fmt=rgb_fmt)
                          if isinstance(rgb, (bytes, bytearray, memoryview))
                          else normalize_img_array(rgb, fmt=rgb_fmt))
            if len(flat) != 1:                       # a (2,H,W,3) batch
                raise ValueError(f"rgb frame must be ONE (H,W,3) frame, got {len(flat)} frames")
            if (h, w) != (H, W):
                raise ValueError(f"rgb size ({h},{w}) != recording {n}'s size ({H},{W})")
            conv["img"] = flat[0]                    # the stored jpg/png bytes
        if depth_mm is not None:
            self._require_allocated("depth")
            conv["depth"] = to_mm(self._frame1("depth_mm", depth_mm))
        elif depth_meters is not None:
            self._require_allocated("depth")
            conv["depth"] = to_meters_mm(self._frame1("depth_meters", depth_meters))
        if depth_conf is not None:
            self._require_allocated("depth_conf")
            conv["depth_conf"] = to_conf(self._frame1("depth_conf", depth_conf))
        if mask is not None:
            self._require_allocated("mask")
            a = self._frame1("mask", mask)
            if a.shape[1:] != (H, W):
                raise ValueError(f"mask frame must be (H, W) = ({H},{W}), got {a.shape[1:]}")
            conv["mask"] = to_mask(a, 1, H, W)
        if K is not None:
            self._require_allocated("K")
            conv["K"] = check_K(self._mat1("K", K, (3, 3)))
        if pose_c2w is not None:
            self._require_allocated("T")
            conv["T"] = check_pose(self._mat1("pose_c2w", pose_c2w, (4, 4)))
        if not conv:
            raise ValueError("write_frame got nothing to write (pass at least "
                             "one of rgb / depth_mm / depth_meters / depth_conf / "
                             "mask / K / pose_c2w)")
        for name, d in conv.items():                 # state + shape checks too
            if (t, n) in self._written[name]:
                raise ValueError(f"frame ({t},{n}) {name} already written (it cannot be written twice)")
            if name in ("depth", "depth_conf"):
                full = self._h[name].shape[2:]
                want = full if full != (self.H, self.W) else (H, W)
                if d.shape[1:] != want:
                    raise ValueError(f"{name} frame shape {d.shape[1:]} != allocated {want}")
        # everything validated — now (and only now) write the frame
        for name, d in conv.items():
            if name == "img":
                self._h.require_group("img").create_dataset(f"{t}_{n}", data=np.frombuffer(d, np.uint8))
            elif name in ("K", "T"):
                self._h[name][t, n] = d
            else:
                self._put(self._h[name], t, n, d[0])
            self._written[name].add((t, n))
        return self

    @staticmethod
    def _put(ds, t, n, f):
        """One (h, w) frame into a (T, N, H, W) dataset, padded at the bottom / right."""
        if f.shape != ds.shape[2:]:
            g = np.zeros(ds.shape[2:], ds.dtype)
            g[:f.shape[0], :f.shape[1]] = f
            f = g
        ds[t, n] = f

    @staticmethod
    def _mat1(name, m, shape):
        """ONE (3,3) / (4,4) matrix as float32."""
        a = np.asarray(m, dtype=np.float32)
        if a.shape != shape:
            raise ValueError(f"{name} frame must be {shape}, got {a.shape}")
        return a

    def _require_allocated(self, name):
        if name not in self._allocated:
            raise ValueError(f"section {name!r} is not allocated (allocate(sections=...))")

    def finalize(self):
        """Check that every frame was written into every allocated section; clears the
        streaming state."""
        if self._allocated is None:
            raise ValueError("nothing was allocated")
        every = {(int(t), int(n)) for t, n in self._frames}
        missing = {k: sorted(every - s) for k, s in self._written.items() if s != every}
        if missing:
            raise ValueError("frames not written: "
                             + "; ".join(f"{k}: {s[:5]}{' …' if len(s) > 5 else ''}"
                                         for k, s in sorted(missing.items())))
        self._allocated, self._written = None, set()
        return self

    # ---- merge single recordings ----
    @classmethod
    def pack(cls, out_path, cam_paths, clip_ids=None, offsets=None, suffix="", time_tol=None):
        """N files with ONE recording each -> one file with their data, padded to the longest.
        clip_ids: one id per recording; the SAME id = synchronised, row t is one moment in all
          of them. Required for more than one recording.
        offsets: the row each recording starts at (default 0): a camera that starts 5 frames
          late gets 5.
        time_tol: seconds two synchronised recordings may differ in a row, where both have
          timestamps (default: half their median frame interval).
        cam_ids are copied as they are: the same id in two files means the same camera afterwards.
        src_frame_ids are kept when every recording has them and none repeats, else a warning.
        Same dataset / scene / is_metric / sections; lengths and sizes may differ. Written to a
        temp file, then renamed. The sources are not changed. -> the open file."""
        out_path = osp.abspath(str(out_path))
        if isinstance(cam_paths, (str, os.PathLike)):
            raise ValueError("cam_paths must be a LIST of H5Cam files")
        absp = [osp.abspath(str(p)) for p in cam_paths]
        if not absp:
            raise ValueError("need at least one camera path")
        if len(set(absp)) != len(absp):
            raise ValueError(f"duplicate camera paths: {sorted(set(absp))}")
        if out_path in absp:
            raise ValueError(f"the output path {out_path!r} is one of its own cameras — packing would overwrite it")
        missing = [p for p in absp if not osp.exists(p)]
        if missing:
            raise FileNotFoundError(f"camera source file(s) missing: {missing}")
        N = len(absp)
        ids = cls._clip_list(clip_ids, N)
        off = cls._int_list("offsets", [0] * N if offsets is None else offsets, N)
        if min(off) < 0:
            raise ValueError(f"offsets must be >= 0, got {off}")
        if min(off) > 0:
            raise ValueError(f"offsets {off}: no recording starts at row 0 — subtract {min(off)} from all")
        cams, tmp = [], f"{out_path}.tmp.{os.getpid()}"
        try:
            for p in absp:
                cams.append(cls.open(p))
            many = [osp.basename(p) for p, c in zip(absp, cams) if c.N != 1]
            if many:
                raise ValueError(f"pack merges files with ONE recording; these have more: {many}")

            def one(what, v):
                if len(set(v)) > 1:
                    raise ValueError(f"camera {what} mismatch: {sorted(set(v), key=repr)}")
                return v[0]
            dataset, scene = one("dataset", [c.dataset for c in cams]), one("scene", [c.scene for c in cams])
            metric, has_img = one("is_metric", [c.is_metric for c in cams]), one("img section", [c.has("img") for c in cams])
            secs = one("section set", [tuple(k for k in SECTIONS if k in c._h) for c in cams])
            extra = sorted({k for c in cams for k in c._h if k not in {"img", "meta", *SECTIONS}})
            if extra:
                warnings.warn(f"not packed (not part of the h5scene layout): /{', /'.join(extra)} — copy them yourself if "
                              f"you need them, the source files still have them", UserWarning, stacklevel=2)
            T = max(o + c.T for o, c in zip(off, cams))
            valid = np.zeros((T, N), bool)
            for n, (o, c) in enumerate(zip(off, cams)):
                valid[o:o + c.T, n] = c._valid[:, 0]
            stamp = np.full((T, N), np.nan)
            for n, (o, c) in enumerate(zip(off, cams)):
                if c.timestamps is not None:
                    stamp[o:o + c.T, n] = c.timestamps[:, 0]
            cls._check_sync(ids, valid, stamp, time_tol, [osp.basename(p) for p in absp])
            hw = [c._hw[0] for c in cams]
            out = cls.create(tmp, T, N, *np.max(hw, 0).tolist(), is_metric=metric, clip_ids=ids, frame_valid=valid, cam_hw=hw)
            try:
                out._fill_packed(cams, off, secs, has_img)
                keep = dict(dataset=dataset, scene=scene, suffix=suffix or None)
                for k in ("split", "tags"):                 # inherited only when every camera agrees
                    v = [c.meta(k) for c in cams]
                    if all(x is not None for x in v) and len({repr(x) for x in v}) == 1:
                        keep[k] = v[0]
                if any(c.seqs for c in cams):
                    keep["seqs"] = [(c.seqs or [""])[0] for c in cams]
                out.set_meta(**keep)
                if any(c.src_frame_ids is not None for c in cams):
                    flat = [x for c in cams for x in (c.stack("src_frame_ids") if c.src_frame_ids is not None else [""])]
                    if "" in flat or len(set(flat)) != len(flat):
                        warnings.warn("src_frame_ids not packed: they must be there for every recording and unique across "
                                      "them; the source files still have them", UserWarning, stacklevel=2)
                    else:
                        out.set_meta(src_frame_ids=flat)
                m = out._h["meta"]
                for k, empty in (("timestamps", np.nan), ("src_frame_idxs", -1), ("cam_ids", -1)):      # kept where given
                    if any(getattr(c, k) is not None for c in cams):
                        a = np.full((T, N), empty)
                        for n, (o, c) in enumerate(zip(off, cams)):
                            if getattr(c, k) is not None:
                                a[o:o + c.T, n] = getattr(c, k)[:, 0]
                        m.create_dataset(k, data=a)
                out.close()
                cls(tmp).close()                     # the full open checks, before it replaces anything
                os.replace(tmp, out_path)
            except BaseException:
                out._abort_create()
                raise
        finally:
            for c in cams:
                c.close()
        return cls(out_path)

    def _fill_packed(self, cams, off, secs, has_img):
        for name in secs:
            d = self._new_section(name, (self.H, self.W))
            for n, (o, c) in enumerate(zip(off, cams)):
                get = {"depth": c.depth_mm, "mask": c.mask, "depth_conf": c.depth_conf, "K": c.K, "T": c.pose_c2w}[name]
                for t in c.rows(0):
                    if SECTIONS[name].frame2d:
                        self._put(d, o + t, n, get(t, 0).astype(d.dtype))
                    else:
                        d[o + t, n] = get(t, 0)
        if has_img:
            for n, (o, c) in enumerate(zip(off, cams)):
                for t in c.rows(0):                      # the stored bytes, never re-encoded
                    b = c.img_bytes(t, 0)
                    if img_hw(b) not in (None, c._hw[0]):
                        raise ValueError(f"cam {n} img frame {t} size {img_hw(b)} != declared {c._hw[0]}")
                    self._h["img"].create_dataset(f"{o + t}_{n}", data=np.frombuffer(b, np.uint8))

    @staticmethod
    def _check_sync(ids, valid, stamp, tol, names):
        """Recordings with one clip id must agree in time, row by row, where both have timestamps."""
        for c in set(ids):
            g = [n for n, i in enumerate(ids) if i == c]
            for a, b in ((g[0], n) for n in g[1:]):
                k = valid[:, a] & valid[:, b] & np.isfinite(stamp[:, a]) & np.isfinite(stamp[:, b])
                if not k.any():
                    continue
                step = np.concatenate([np.diff(stamp[valid[:, n], n]) for n in (a, b)])
                lim = tol if tol is not None else (0.5 * float(np.median(np.abs(step))) if len(step) else 0.0)
                e = np.abs(stamp[k, a] - stamp[k, b])
                if e.max() > lim + 1e-9:
                    t = int(np.flatnonzero(k)[e.argmax()])
                    raise ValueError(
                        f"clip id {c} says {names[a]} and {names[b]} are synchronised, but at row {t} their timestamps "
                        f"differ by {e.max():.4g} s (limit {lim:.4g} s). Shift one with offsets=…, resample to one "
                        f"frame rate, give them different clip_ids, or pass time_tol")
