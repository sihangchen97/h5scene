"""Real sizes on a UV map: which skin a texel covers, how large it is, how the map stretches. Needed for anything per area or per length."""
import numpy as np


def _tris(geo):
    uv = geo.vertex_attr("uv")
    if uv is None or not geo.is_triangles:
        raise ValueError(f"{geo.path}: needs a triangle mesh with /vertices/uv")
    return geo.P().astype(np.float64), geo.triangles(), np.asarray(uv, np.float64).reshape(-1, 3, 2)


def rasterize(geo, H, W):
    """prim (H,W) int32: the triangle under each texel centre, -1 = none; bary (H,W,3). Row 0 = v 1. Where the uv overlaps, the last triangle wins."""
    _, T, uv = _tris(geo)
    prim, bary = np.full((H, W), -1, np.int32), np.zeros((H, W, 3), np.float32)
    x, y = uv[..., 0] * W - .5, (1 - uv[..., 1]) * H - .5                    # texel centres are integers here
    lo_x, hi_x = np.ceil(np.clip(x.min(1), 0, W)).astype(int), np.floor(np.clip(x.max(1), -1, W - 1)).astype(int)
    lo_y, hi_y = np.ceil(np.clip(y.min(1), 0, H)).astype(int), np.floor(np.clip(y.max(1), -1, H - 1)).astype(int)
    det = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    for f in np.where((hi_x >= lo_x) & (hi_y >= lo_y) & (np.abs(det) > 1e-12))[0]:
        j, i = np.meshgrid(np.arange(lo_x[f], hi_x[f] + 1), np.arange(lo_y[f], hi_y[f] + 1))
        dx, dy = j - x[f, 0], i - y[f, 0]
        b1 = (dx * (y[f, 2] - y[f, 0]) - dy * (x[f, 2] - x[f, 0])) / det[f]
        b2 = (dy * (x[f, 1] - x[f, 0]) - dx * (y[f, 1] - y[f, 0])) / det[f]
        ok = (b1 >= -1e-9) & (b2 >= -1e-9) & (b1 + b2 <= 1 + 1e-9)
        prim[i[ok], j[ok]] = f
        bary[i[ok], j[ok]] = np.stack([1 - b1 - b2, b1, b2], -1)[ok]
    return prim, bary


def _jacobian(geo):
    """(F,3,2) metres per unit u and v, and (F,) skin area per unit uv area."""
    P, T, uv = _tris(geo)
    E = np.stack([P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]], -1)
    D = np.stack([uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], -1)
    det = D[:, 0, 0] * D[:, 1, 1] - D[:, 0, 1] * D[:, 1, 0]
    det = np.where(np.abs(det) < 1e-14, np.nan, det)
    inv = np.stack([np.stack([D[:, 1, 1], -D[:, 0, 1]], -1), np.stack([-D[:, 1, 0], D[:, 0, 0]], -1)], 1) / det[:, None, None]
    J = np.nan_to_num(E @ inv)
    return J, np.linalg.norm(np.cross(J[..., 0], J[..., 1]), axis=1)


def skin_area(geo, H, W, sub=4):
    """(H,W) f32 the skin area a texel covers (the mesh's unit squared, m2 for a metric file), from sub x sub samples; sums to the mapped area."""
    prim, _ = rasterize(geo, H * sub, W * sub)
    a = np.where(prim >= 0, _jacobian(geo)[1][prim], 0) / (H * sub * W * sub)
    return a.reshape(H, sub, W, sub).sum((1, 3)).astype(np.float32)


def metric(geo, H, W):
    """(H,W,3) f32: the metric tensor per texel step, (|du|2, du.dv, |dv|2): the skin distance of a step (a, b) texels in (u, v)
    is sqrt(E a2 + 2 F a b + G b2). NaN outside the uv."""
    prim, _ = rasterize(geo, H, W)
    J = _jacobian(geo)[0] / np.array([W, H])
    m = np.stack([(J[..., 0] ** 2).sum(1), (J[..., 0] * J[..., 1]).sum(1), (J[..., 1] ** 2).sum(1)], -1)
    return np.where(prim[..., None] >= 0, m[prim], np.nan).astype(np.float32)


def resolution_for(geo, cell):
    """The square map size whose typical texel (median over the skin) is `cell` wide, in the mesh's unit; a multiple of 8."""
    P, T, _ = _tris(geo)
    k = np.sqrt(_jacobian(geo)[1])
    A = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1)
    o = np.argsort(k)
    med = k[o][np.searchsorted(np.cumsum(A[o]), A.sum() / 2)]
    return int(np.ceil(med / cell / 8 - 1e-6) * 8)
