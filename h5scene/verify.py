"""h5scene.verify — the post-conversion check run:

    python -m h5scene.verify <file.h5 | dir> [--json out.json]

Per H5Cam file it reports: opens OK; (raw depth == 65535).sum() (must be 0 —
the API maps >= 65.535 m to 0, so a stored 65535 means foreign/corrupt
data); the valid-depth min/max; the K/pose convention checks; every img
frame decodes at the declared (H, W); the src_frame_ids uniqueness. The exit
code is 1 when any check fails. A directory is scanned for *.h5 (non-recursive).

For a light batch scan (10K files) use h5scene.check instead — it peeks and
samples a few frames only (verify is the full-read, single-file deep check;
same check names). The cross-frame geometry (pose convention) is
h5scene.geom.project_frames.
"""
import argparse
import json
import os
import os.path as osp
import sys

import h5py
import numpy as np

from .codecs import K_row_errors, pose_row_errors
from .h5cam import H5Cam
from .h5geo import H5Geo
from .h5hair import H5Hair
from .h5hairtex import H5HairTex
from .h5video import H5Video

# the invalid-sentinel value (0 and 65535 are both "invalid")
_U16_MAX = int(np.iinfo(np.uint16).max)


# the classes with recordings: read frame by frame
CAMS = {c.FILE_TYPE: c for c in (H5Cam, H5Video)}


def verify_file(path, cls=H5Cam):
    """One H5Cam file -> {"path", "ok", "checks" {name: {...}}}. A file that is not an H5Cam, is in
    an old layout, or does not exist is a hard failure. NOT a light read: it reads every depth
    frame (one at a time) and every img frame (H5Cam.peek is the light one)."""
    out = {"path": str(path), "ok": False, "checks": {}}
    if not osp.exists(path):
        out["checks"]["open"] = {"ok": False, "error": "file missing"}
        return out
    try:
        cam = cls.open(path)
    except Exception as e:
        out["checks"]["open"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return out
    c = out["checks"]
    c["open"] = {"ok": True}
    with cam:
        empty = ~cam.frame_valid
        if cam.has("depth"):
            # one frame at a time (a long sequence must not need all of it in RAM)
            d = cam._h["depth"]
            n65535 = nv = 0
            vmin, vmax = None, None
            for t, n in cam.frames:
                f = d[t, n]
                v = (f != 0) & (f != _U16_MAX)
                n65535 += int((f == _U16_MAX).sum())
                if v.any():
                    nv += int(v.sum())
                    lo, hi = int(f[v].min()), int(f[v].max())
                    vmin = lo if vmin is None else min(vmin, lo)
                    vmax = hi if vmax is None else max(vmax, hi)
            loose = [(int(t), int(n)) for t, n in np.argwhere(empty) if d[t, n].any()]
            c["depth"] = {"ok": n65535 == 0 and not loose, "n_65535": n65535,
                          "valid_min": vmin, "valid_max": vmax,
                          "valid_frac": round(nv / (len(cam) * d.shape[2] * d.shape[3]), 6),
                          "depth_in_empty_slots": loose[:10]}
        for key, name, errors in (("K", "K", K_row_errors), ("T", "pose", pose_row_errors)):
            if cam.has(key):
                errs = errors(cam.stack(key).astype(np.float64))
                loose = int(np.isfinite(cam._h[key][:][empty]).any(axis=(1, 2)).sum()) if empty.any() else 0
                c[name] = {"ok": not errs and not loose, "errors": errs, "empty_slots_not_nan": loose}
        if cam.has("img"):
            bad = []
            for t, n in cam.frames.tolist():
                try:
                    hw = cam.rgb(t, n).shape[:2]
                    if hw != cam.cam_hw[n]:
                        bad.append(((t, n), f"decoded {hw} != declared {cam.cam_hw[n]}"))
                except Exception as e:
                    bad.append(((t, n), f"{type(e).__name__}: {e}"))
            c["img"] = {"ok": not bad, "bad_frames": bad, "n": len(cam), "hw": [cam.H, cam.W]}
        ids = cam.stack("src_frame_ids")
        if ids is not None:
            from collections import Counter
            dup = sorted(x for x, k in Counter(ids).items() if k > 1)
            c["src_frame_ids"] = {"ok": not dup, "n": len(ids), "duplicates": dup}
    out["ok"] = all(x["ok"] for x in c.values())
    return out


# the classes whose checks live in their constructor (H5Hair: + the points per strand)
OPEN_ONLY = {c.FILE_TYPE: c for c in (H5Geo, H5Hair, H5HairTex)}


def verify_open(path, ft):
    """A file of an OPEN_ONLY type: it opens, and strands add up to the points."""
    res = {"path": str(path), "ok": True, "file_type": ft, "checks": {"open": {"ok": True}}}
    try:
        with OPEN_ONLY[ft].open(path) as f:
            if ft == H5Hair.FILE_TYPE:
                f.counts
    except Exception as e:
        res["ok"], res["checks"]["open"] = False, {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return res


def verify_dir(d):
    """Every *.h5 in d (non-recursive), sorted."""
    results = []
    for f in sorted(os.listdir(d)):
        p = osp.join(d, f)
        if f.endswith(".h5") and osp.isfile(p):
            results.append(verify_any(p))
    return results


def verify_any(path):
    """One EXISTING h5scene file, dispatched on attrs.file_type (a single
    file argument must verify as its own class, not as an H5Cam)."""
    try:
        with h5py.File(str(path), "r") as h:
            ft = str(h.attrs.get("file_type", ""))
    except Exception as e:
        return {"path": str(path), "ok": False, "checks": {"open": {
            "ok": False, "error": f"{type(e).__name__}: {e}"}}}
    if ft in CAMS or ft == "h5camrig":                   # an old layout fails at open, with the command to convert it
        return verify_file(path, CAMS.get(ft, H5Cam))
    if ft in OPEN_ONLY:
        return verify_open(path, ft)
    return {"path": str(path), "ok": False, "checks": {"open": {
        "ok": False, "error": f"not an h5scene file (attrs.file_type = {ft!r})"}}}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m h5scene.verify",
                                 description="check h5scene conversion files")
    ap.add_argument("paths", nargs="+",
                    help="H5Cam files or directories (non-recursive)")
    ap.add_argument("--json", metavar="OUT", help="write the results as JSON")
    args = ap.parse_args(argv)
    results = []
    for p in args.paths:
        if osp.isdir(p):
            results.extend(verify_dir(p))
        elif osp.exists(p):
            results.append(verify_any(p))
        else:
            results.append({"path": p, "ok": False, "checks": {
                "open": {"ok": False, "error": "file missing"}}})
    for r in results:
        mark = "OK  " if r["ok"] else "FAIL"
        detail = "; ".join(
            f"{k}: {v.get('error') or (v.get('errors') or v.get('bad_frames') or v.get('duplicates') or '')}"
            for k, v in r["checks"].items() if not v["ok"])
        line = f"{mark} {r['path']}"
        if r.get("file_type"):
            line += f"  [{r['file_type']}]"
        if detail:
            line += f"  [{detail}]"
        print(line)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"-> {args.json}")
    return 0 if results and all(r["ok"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
