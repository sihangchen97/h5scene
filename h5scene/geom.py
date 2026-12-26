"""h5scene.geom — the cross-frame projection core.

Pure functions over arrays, no H5 dependency.

project_frames(frame_i, frame_j, n_pts=40000, seed=0, invert_poses=False)
    frame = (rgb, depth, K, c2w). Unproject depth_i with K_i + c2w_i, move the
    points into frame j, compare with depth_j.
    Metrics (medians over the sampled points):
      depth_rel    median |z_proj - depth_j| / depth_j       (convention PASS <= 0.03)
      in2 / in5    share of points within 2% / 5%
      inb          share of points landing inside frame j    (view overlap)
      photo / photo_id   mean |rgb_i - rgb_j(warped)| vs the same-pixel baseline
                 (only present when both frames have rgb; omitted otherwise)
    invert_poses=True inverts both poses first — the wrong-convention probe
    (a c2w/w2c flip makes the inverted projection clearly worse, so the caller
    compares depth_rel vs depth_rel_inv).
    Sampling uses np.random.default_rng(seed): a fixed seed gives the same points.

This module only measures: thresholds, skips and verdicts are the caller's.
"""
import numpy as np

# the minimum points before a pair is measurable (a frame pair with too little
# valid depth / overlap is not a geometry signal)
_MIN_VALID = 50
_MIN_OVERLAP = 30


def project_frames(frame_i, frame_j, n_pts=40000, seed=0, invert_poses=False):
    """One frame pair -> the metrics dict, or None (not enough valid depth), or
    a partial dict {"inb", "n"} (points land but no measurable overlap)."""
    rgb_i, dep_i, K_i, T_i = frame_i
    rgb_j, dep_j, K_j, T_j = frame_j
    if invert_poses:
        T_i, T_j = np.linalg.inv(T_i), np.linalg.inv(T_j)
    v, u = np.nonzero(dep_i > 0)
    if len(u) < _MIN_VALID:
        return None
    sel = np.random.default_rng(seed).choice(len(u), min(len(u), n_pts), replace=False)
    u, v = u[sel], v[sel]
    d = dep_i[v, u]
    pc = np.linalg.inv(K_i) @ (np.stack([u + .5, v + .5, np.ones(len(u))]) * d)
    pw = T_i[:3, :3] @ pc + T_i[:3, 3:4]
    Tj = np.linalg.inv(T_j)
    pj = Tj[:3, :3] @ pw + Tj[:3, 3:4]
    z = pj[2]
    x = K_j @ pj
    with np.errstate(divide="ignore", invalid="ignore"):
        uj, vj = x[0] / x[2] - .5, x[1] / x[2] - .5
    H, W = dep_j.shape
    ok = (z > 1e-3) & (uj >= 0) & (uj < W - 1) & (vj >= 0) & (vj < H - 1)
    if ok.sum() < _MIN_OVERLAP:
        return dict(inb=float(ok.mean()), n=int(ok.sum()))
    ui, vi = np.round(uj[ok]).astype(int), np.round(vj[ok]).astype(int)
    dd = dep_j[vi, ui]
    m = dd > 0
    if m.sum() < _MIN_OVERLAP:
        return dict(inb=float(ok.mean()), n=int(m.sum()))
    rel = np.abs(z[ok][m] - dd[m]) / dd[m]
    out = dict(inb=float(ok.mean()), n=int(m.sum()),
               depth_rel=float(np.median(rel)), in2=float(np.mean(rel < 0.02)),
               in5=float(np.mean(rel < 0.05)))
    if rgb_i is not None and rgb_j is not None:
        rgb_i, rgb_j = (a.astype(np.float64) if a.dtype.kind in "iu" else a for a in (rgb_i, rgb_j))      # uint8 would wrap
        c_src = rgb_i[v[ok], u[ok]]
        out["photo"] = float(np.abs(c_src - rgb_j[vi, ui]).mean())
        out["photo_id"] = float(np.abs(c_src - rgb_j[v[ok], u[ok]]).mean())
    return out


def project_frames_with_inv(frame_i, frame_j, n_pts=40000, seed=0):
    """project_frames + the inverted-pose probe (depth_rel_inv / photo_inv),
    for the c2w-vs-w2c convention check. None when the base pair has no
    depth_rel (a partial/None base result is not convention-revealing)."""
    m = project_frames(frame_i, frame_j, n_pts=n_pts, seed=seed)
    if not m or "depth_rel" not in m:
        return None
    mi = project_frames(frame_i, frame_j, n_pts=n_pts, seed=seed, invert_poses=True) or {}
    m["depth_rel_inv"] = mi.get("depth_rel", np.nan)
    m["photo_inv"] = mi.get("photo", np.nan)
    return m
