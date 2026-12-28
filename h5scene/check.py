"""h5scene.check — the light per-file schema check.

    python -m h5scene.check <file.h5 | dir> [--sample 3] [--json out.json]

Per-file, LIGHT read (no full frame sweep):
  * H5Cam.peek (attrs + meta only): TNHW, is_metric, sections, dataset/scene/split
  * dataset shapes/dtypes (metadata only)
  * K and T read in full (small): finite, K[2,2]==1, cx inside the image, det(R) ~ +1
  * img/depth decoded on --sample frames only (first/mid/last): decode at (H, W),
    raw-65535 count, valid-depth median (m) as a unit sanity check

This is the BATCH-SCAN complement of h5scene.verify:
  * check  = light read (peek + a few sampled frames), fast, ~one file at a time —
             for scanning 10K files.
  * verify = full read (every depth frame, every img frame, one at a time) — for a
             single-file deep check.
The two keep the SAME check names for the same meaning (open / K / pose / depth /
img / src_frame_ids); check is a light subset (it samples, verify sweeps).

check_file(path) -> {"path", "ok", "file_type", "checks" {...}} — same shape as
verify.verify_file. `ok` is True when no check reported an error. A directory is
scanned for *.h5 (non-recursive). Exit code 1 when any file fails.
"""
import argparse
import json
import os
import os.path as osp
import sys

import h5py
import numpy as np

from .h5cam import H5Cam
from .verify import CAMS, OPEN_ONLY, verify_open

# the invalid-sentinel value in the stored raw depth (the same as verify.py)
_U16_MAX = int(np.iinfo(np.uint16).max)


def _check_cam(path, n_sample=3, cls=H5Cam):
    """One H5Cam file, light read. -> the checks dict (verify shape)."""
    out = {"ok": True, "checks": {}}
    try:
        pk = cls.peek(path)
    except Exception as e:  # noqa: BLE001 — a foreign/corrupt file must not crash the scan
        out["ok"] = False
        out["checks"]["open"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return out
    T, N, H, W = pk["TNHW"]
    F = sum(pk["n_frames"])
    out["checks"]["open"] = {"ok": True}
    # the listing fields peek gave us (the metadata-only part; "ok" is True —
    # reaching here means the file is a valid H5Cam at the attrs/meta level)
    out["checks"]["peek"] = {"ok": True, "TNHW": list(pk["TNHW"]), "n_frames": F}
    out["checks"]["peek"].update({k: pk[k] for k in
                                  ("is_metric", "sections", "clip_ids") if k in pk})
    out["checks"]["peek"].update({k: pk.get(k) for k in
                                  ("dataset", "scene", "split")})
    # the optional per-frame array meta keys: only the has_<key> booleans
    out["checks"]["peek"].update({k: pk[k] for k in pk if k.startswith("has_")})

    with h5py.File(path, "r") as h:
        # dataset shapes/dtypes (metadata only) + the src_frame_ids length
        shapes = {k: (list(h[k].shape), str(h[k].dtype))
                  for k in h if isinstance(h[k], h5py.Dataset)}
        out["shapes"] = shapes
        valid = h["meta/frame_valid"][()].astype(bool)
        if "img" in h and len(h["img"]):
            n_img = len(h["img"])
            out["checks"]["img"] = {"ok": n_img == F, "n": n_img, "expected": F}
            if n_img != F:
                out["checks"]["img"]["errors"] = [f"img frames {n_img} != {F}"]
        d = shapes.get("depth")
        if d and d[0][:2] != [T, N]:
            out["checks"]["depth"] = {"ok": False, "axes": d[0][:2], "expected": [T, N]}

        if "K" in h:
            K = h["K"][()][valid].astype(np.float64)
            kerr = []
            if not np.isfinite(K).all():
                kerr.append("K non-finite")
            k22 = K[..., 2, 2]
            if not np.allclose(k22, 1):
                kerr.append(f"K[2,2] != 1 ({np.unique(k22)[:3]})")
            cx = K[..., 0, 2]
            Wn = np.asarray(h.attrs["cam_hw"])[np.nonzero(valid)[1], 1]          # each recording's own width
            if np.any(cx <= 0) or np.any(cx >= Wn):
                kerr.append(f"cx outside image (median {np.median(cx):.1f}, W {W})")
            fx = K[..., 0, 0]
            out["checks"]["K"] = {"ok": not kerr, "errors": kerr,
                                  "fov_x_deg": round(
                                      float(np.degrees(2 * np.arctan(np.median(Wn / (2 * fx))))), 1)}

        if "T" in h:
            P = h["T"][()][valid].astype(np.float64)
            perr = []
            fin = np.isfinite(P).all(axis=(1, 2)) if P.ndim == 3 else np.array([np.isfinite(P).all()])
            if not fin.all():
                perr.append(f"non-finite pose rows: {int((~fin).sum())}")
            Pf = P[fin] if P.ndim == 3 else P[None]
            det = None
            if len(Pf):
                det = np.linalg.det(Pf[:, :3, :3])
                if np.any(np.abs(det - 1) > 1e-2):
                    perr.append(f"det(R) not +1 (min {det.min():.3f})")
            out["checks"]["pose"] = {"ok": not perr, "errors": perr,
                                     "detR": (None if det is None
                                              else [round(float(det.min()), 4),
                                                    round(float(det.max()), 4)])}

    if n_sample:
        ks = sorted({0, F // 2, F - 1})[:n_sample] if n_sample <= 3 else \
            sorted(set(np.linspace(0, F - 1, n_sample).astype(int).tolist()))
        ts = []
        img_err, dep_err = [], []
        n65535 = n_valid = 0
        meds = []
        has_depth = False           # set below; False if open failed before reaching it
        try:
            with cls.open(path) as cam:
                has_depth = cam.has("depth")
                ts = cam.frames[ks].tolist()
                for t, n in ts:
                    if cam.has("img"):
                        im = cam.rgb(t, n)
                        if im.shape != (*cam.cam_hw[n], 3):
                            img_err.append(f"img[{t}_{n}] shape {im.shape} != {(*cam.cam_hw[n], 3)}")
                    if has_depth:
                        raw = cam._h["depth"][t, n]
                        n65535 += int((raw == _U16_MAX).sum())
                        v = raw[(raw > 0) & (raw < _U16_MAX)]
                        n_valid += v.size
                        if v.size:
                            meds.append(float(np.median(v)) / 1000)
        except Exception as e:  # noqa: BLE001 — a read failure is a per-file error, not a crash
            msg = f"sample read: {type(e).__name__}: {e}"
            img_err.append(msg)
            dep_err.append(msg)
        if n65535:
            dep_err.append(f"depth has {n65535} raw {_U16_MAX} in sampled frames")
        if has_depth and n_valid == 0:
            dep_err.append(f"depth section present but all 0 in sampled frames {ts}")
        if img_err:
            out["checks"]["img"] = {"ok": False, "errors": img_err}
        if dep_err or meds or n_valid:
            depth = out["checks"].get("depth", {})
            depth.update({"ok": not dep_err, "errors": dep_err, "sampled": ts,
                          "n_65535": n65535,
                          "median_m": round(float(np.median(meds)), 3) if meds else None})
            out["checks"]["depth"] = depth

    out["ok"] = all(c["ok"] for c in out["checks"].values())
    return out


def check_file(path, n_sample=3):
    """One file -> {"path", "ok", "file_type", "checks" {...}} (verify shape)."""
    path = str(path)
    res = {"path": path, "ok": False, "file_type": None}
    if not osp.exists(path):
        res["file_type"] = "?"
        res["checks"] = {"open": {"ok": False, "error": "file missing"}}
        return res
    try:
        with h5py.File(path, "r") as h:
            ft = str(h.attrs.get("file_type", ""))
    except Exception as e:  # noqa: BLE001
        res["file_type"] = "?"
        res["checks"] = {"open": {"ok": False, "error": f"{type(e).__name__}: {e}"}}
        return res
    res["file_type"] = ft
    if ft in OPEN_ONLY:                                  # geometry and hair: opening them is the check
        return verify_open(path, ft)
    res.update(_check_cam(path, n_sample, CAMS.get(ft, H5Cam)))
    return res


def check_dir(d, n_sample=3):
    """Every *.h5 in d (non-recursive), sorted."""
    return [check_file(osp.join(d, f), n_sample) for f in sorted(os.listdir(d))
            if f.endswith(".h5") and osp.isfile(osp.join(d, f))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="a .h5 file or a dir (scanned non-recursively)")
    ap.add_argument("--sample", type=int, default=3, help="frames to decode (first/mid/last; 0 = none)")
    ap.add_argument("--json", dest="json_out", help="write the per-file results here")
    a = ap.parse_args(argv)
    files = []
    for p in a.paths:
        if osp.isdir(p):
            files += [osp.join(p, f) for f in sorted(os.listdir(p))
                      if f.endswith(".h5") and osp.isfile(osp.join(p, f))]
        else:
            files.append(p)
    results = [check_file(f, a.sample) for f in files]
    for r in results:
        if not r["ok"]:
            print(f"✗ {osp.basename(r['path'])}: "
                  f"{[ (k, c.get('error') or c.get('errors')) for k, c in r['checks'].items() if not c.get('ok') ]}")
    n_bad = sum(not r["ok"] for r in results)
    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(results, f, indent=1, default=str)
    print(f"TOTAL {len(results)} files, {n_bad} failing")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
