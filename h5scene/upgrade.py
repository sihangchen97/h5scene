"""h5scene.upgrade — old camera files -> the (T, N, H, W) layout. The only code that still reads the old ones.

    python -m h5scene.upgrade OLD.h5 --as video|photos --out NEW.h5
    python -m h5scene.upgrade OLD_DIR --as video|photos --out NEW_DIR      # every *.h5 in it
    python -m h5scene.upgrade rig.h5 --out NEW.h5                          # an H5CamRig: its cameras are synchronised

--as video   one recording, its frames in time order          -> (T, 1), clip id 0
--as photos  photos / views of a scene, each on its own        -> (1, N), clip ids 0..N-1 (not synchronised)
clips        several recordings one after another: upgrade(src, dst, clips=[name of every frame]) -> (longest, N)

Nothing is re-encoded: image bytes and compressed depth / mask chunks are copied as they are. The frames keep their
order: cam.frames[i] of the new file is frame i of the old one. Datasets h5scene does not know (K_native, T_raw, …)
move along when their first axis is the frames; attributes of all datasets are kept. Every new file is compared with
the old one, frame by frame, before it gets its name; the old file is never changed.
"""
import argparse
import os
import os.path as osp

import h5py
import numpy as np

from .codecs import SECTIONS
from .h5base import _as_str
from .h5cam import _EMPTY, H5Cam

_FLAT_META = ("src_frame_idxs", "timestamps", "cam_ids", "src_frame_ids")


def slots(T, kind=None, clips=None):
    """The (t, n) of each of T old frames, the recordings' names (or None) and the clip ids"""
    if (kind is None) == (clips is None):
        raise ValueError("say what the frames are: kind='video', kind='photos', or clips=[name of every frame]")
    if kind == "video":
        return [(i, 0) for i in range(T)], None, [0]
    if kind == "photos":
        return [(0, i) for i in range(T)], None, list(range(T))
    if kind is not None:
        raise ValueError(f"kind={kind!r}: video or photos")
    clips = list(clips)
    if len(clips) != T:
        raise ValueError(f"clips needs one name per frame ({T}), got {len(clips)}")
    names, at, count = [], [], []
    for c in clips:
        if not names or c != names[-1]:
            if c in names:
                raise ValueError(f"the frames of clip {c!r} are not stored one after another: the frame order would change")
            names.append(c)
            count.append(0)
        at.append((count[-1], len(names) - 1))
        count[-1] += 1
    return at, [str(c) for c in names], list(range(len(names)))


def _copy_chunk(s, d, i, t, n):
    """Frame i of an old (T, h, w) dataset -> slot (t, n), compressed bytes as they are where the chunks allow it"""
    if s.chunks == (1, *s.shape[1:]) and d.chunks == (1, 1, *s.shape[1:]) and (s.compression, s.compression_opts, s.shuffle, s.dtype) == (d.compression, d.compression_opts, d.shuffle, d.dtype):
        if s.id.get_chunk_info_by_coord((i, 0, 0)).byte_offset is None:                 # never written: the fill value
            return
        mask, raw = s.id.read_direct_chunk((i, 0, 0))
        d.id.write_direct_chunk((t, n, 0, 0), raw, mask)
    else:
        d[t, n] = s[i]


def upgrade(src, dst, kind=None, clips=None, meta=None, tags=None):
    """One old file -> dst (the folder is made; an existing dst is refused). meta: /meta keys the old file does not
    have (src_frame_idxs, src_frame_ids, seqs, …); tags: added to its tags. -> shape of the new file"""
    src, dst, add = osp.abspath(str(src)), osp.abspath(str(dst)), dict(meta or {})
    if osp.exists(dst):
        raise FileExistsError(f"{dst} exists")
    with h5py.File(src, "r") as h:
        ft = str(h.attrs.get("file_type", ""))
        if "TNHW" in h.attrs and ft == "h5cam":
            raise ValueError(f"{src}: already (T, N, H, W), nothing to do")
        if ft == "h5camrig":
            return _rig(h, src, dst)
        if ft != "h5cam" or "THW" not in h.attrs:
            raise ValueError(f"{src}: not an old H5Cam file (attrs.file_type = {ft!r})")
        F, H, W = (int(x) for x in h.attrs["THW"])
        at, names, ids = slots(F, kind, clips)
        T, N = max(t for t, _ in at) + 1, len(ids)
        valid = np.zeros((T, N), bool)
        for t, n in at:
            valid[t, n] = True
        m = h.get("meta", {})
        meta = {k: _as_str(m[k][()]) for k in ("dataset", "scene", "suffix", "split") if k in m}
        old_tags = {k: _as_str(v[()]) for k, v in m["tags"].items()} if "tags" in m else {}
        meta["tags"] = {**old_tags, **(tags or {})} or None
        meta["seqs"] = names or ([_as_str(m["seq"][()])] if "seq" in m and N == 1 else None)
        for k in _FLAT_META:
            if k in m:
                v = m[k][:]
                meta[k] = [_as_str(x) for x in v] if v.dtype.kind in "OS" else v
        twice = [k for k in add if meta.get(k) is not None]
        if twice:
            raise ValueError(f"{src}: has {twice} already")
        lost = [k for k in m if k not in {*meta, "seq", "tags"}]
        if lost or ("seq" in m and meta["seqs"] is None and "seqs" not in add):
            raise ValueError(f"{src}: /meta keys that have no place in the new layout: {lost or ['seq']}")
        meta.update(add)
        tmp = f"{dst}.tmp.{os.getpid()}"
        cam = H5Cam.create(tmp, T, N, H, W, is_metric=bool(h.attrs["is_metric"]), clip_ids=ids, frame_valid=valid)
        try:
            if [tuple(x) for x in cam.frames.tolist()] != at:
                raise ValueError(f"{src}: the frame order would change")
            for i, (t, n) in enumerate(at):
                if "img" in h and len(h["img"]):
                    cam.h["img"].create_dataset(f"{t}_{n}", data=h["img"][f"{i}"][:])
            for k in h:
                if k in ("img", "meta"):
                    continue
                s = h[k]
                if not isinstance(s, h5py.Dataset) or s.shape[:1] != (F,):
                    h.copy(k, cam.h)                                       # not per frame: as it is
                    continue
                if k in SECTIONS:
                    d = cam._new_section(k, s.shape[1:])
                else:
                    e = _EMPTY[s.dtype.kind]
                    c = dict(chunks=(1, 1, *s.shape[1:]), compression=s.compression, compression_opts=s.compression_opts, shuffle=s.shuffle) if s.chunks == (1, *s.shape[1:]) else {}
                    d = cam.h.create_dataset(k, (T, N, *s.shape[1:]), s.dtype, fillvalue=e, **c)
                if s.ndim == 3 and s.chunks:
                    for i, (t, n) in enumerate(at):
                        _copy_chunk(s, d, i, t, n)
                else:
                    a = np.full(d.shape, _EMPTY[s.dtype.kind], s.dtype)
                    a[tuple(np.array(at).T)] = s[:]
                    d[...] = a
                for x, y in s.attrs.items():
                    d.attrs[x] = y
            cam.set_meta(**{k: v for k, v in meta.items() if v is not None})
            cam.close()
            compare(src, tmp)
            os.replace(tmp, dst)
        except BaseException:
            cam._abort_create()
            raise
    return T, N, H, W


def compare(old, new):
    """Every frame of the old file against the new one (images byte by byte); raises on the first difference."""
    with h5py.File(str(old), "r") as h, H5Cam.open(new) as c:
        F, H, W = (int(x) for x in h.attrs["THW"])

        def same(what, a, b):
            if a is None or b is None or np.shape(a) != np.shape(b) or not np.array_equal(a, b, equal_nan=np.asarray(a).dtype.kind == "f"):
                raise ValueError(f"{new}: {what} differs from {old}")
        same("the number of frames", F, len(c))
        same("the size", (H, W), (c.H, c.W))
        same("is_metric", bool(h.attrs["is_metric"]), c.is_metric)
        for i, (t, n) in enumerate(c.frames):
            if "img" in h and len(h["img"]):
                same(f"image {i}", np.frombuffer(c.img_bytes(t, n), np.uint8), h["img"][f"{i}"][:])
        for k in h:
            if k in ("img", "meta"):
                continue
            s, d = h[k], c.h[k]
            if isinstance(s, h5py.Dataset):
                if s.shape[:1] != (F,):
                    same(f"/{k}", s[()], d[()])
                else:
                    for i, (t, n) in enumerate(c.frames):
                        same(f"/{k} of frame {i}", s[i], d[t, n])
                if sorted(s.attrs) != sorted(d.attrs) or any(np.any(s.attrs[x] != d.attrs[x]) for x in s.attrs):
                    raise ValueError(f"{new}: the attributes of /{k} differ from {old}")
        m = h.get("meta", {})
        for k in ("dataset", "scene", "suffix", "split"):
            if k in m and _as_str(m[k][()]) != c.meta(k):
                raise ValueError(f"{new}: /meta/{k} differs from {old}")
        for k in _FLAT_META:
            if k in m:
                a = m[k][:]
                same(f"/meta/{k}", np.array([_as_str(x) for x in a], object) if a.dtype.kind in "OS" else a, c.stack(k))
        for k, v in (m["tags"].items() if "tags" in m else ()):
            if c.tags.get(k) != _as_str(v[()]):
                raise ValueError(f"{new}: tag {k} differs from {old}")


def _rig(h, src, dst):
    """An H5CamRig file (links to camera files that must still be there): N synchronised cameras."""
    T, N, H, W = (int(x) for x in h.attrs["TNHW"])
    d = osp.dirname(src)
    gone = [p for p in (osp.normpath(osp.join(d, str(p))) for p in h.attrs.get("cam_files", [])) if not osp.exists(p)]
    if gone:
        raise FileNotFoundError(f"{src}: links to camera files that are gone (their data would read as 0): {gone}")
    tmp, m = f"{dst}.tmp.{os.getpid()}", h.get("meta", {})
    cam = H5Cam.create(tmp, T, N, H, W, is_metric=bool(h.attrs["is_metric"]), clip_ids=[0] * N, cam_hw=h.attrs["cam_hw"])
    try:
        for k in (k for k in SECTIONS if k in h):
            x = cam._new_section(k, (H, W))
            for t, n in cam.frames:
                x[t, n] = h[k][t, n]
        for t, n in cam.frames:
            if "img" in h and len(h["img"]):
                cam.h["img"].create_dataset(f"{t}_{n}", data=h["img"][f"{t}_{n}"][:])
        tags = {k: _as_str(v[()]) for k, v in m["tags"].items()} if "tags" in m else None
        cam.set_meta(tags=tags, **{k: _as_str(m[k][()]) for k in ("dataset", "scene", "suffix", "split") if k in m})
        cam.close()
        H5Cam.open(tmp).close()
        os.replace(tmp, dst)
    except BaseException:
        cam._abort_create()
        raise
    return T, N, H, W


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m h5scene.upgrade", description="old camera files -> (T, N, H, W); the old files stay")
    ap.add_argument("src", help="an old file, or a folder of them")
    ap.add_argument("--as", dest="kind", choices=("video", "photos"), help="what the frames are (not needed for an H5CamRig)")
    ap.add_argument("--out", required=True, help="the new file, or the new folder")
    a = ap.parse_args(argv)
    if osp.isdir(a.src):
        if osp.abspath(a.src) == osp.abspath(a.out):
            ap.error("--out must be another folder: the old files stay")
        todo = [(osp.join(a.src, f), osp.join(a.out, f)) for f in sorted(os.listdir(a.src)) if f.endswith(".h5")]
    else:
        todo = [(a.src, a.out)]
    for s, d in todo:
        with h5py.File(s, "r") as h:
            rig = str(h.attrs.get("file_type")) == "h5camrig"
        if not rig and a.kind is None:
            ap.error(f"{s}: say what its frames are: --as video (time order) or --as photos (static scene)")
        print(f"{d}: (T, N, H, W) = {upgrade(s, d, None if rig else a.kind)}", flush=True)
    print(f"{len(todo)} converted, compared with the old files")


if __name__ == "__main__":
    main()
