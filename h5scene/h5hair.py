"""H5Hair: one groom (human hair or animal fur) as POINTS — strands with any number of points each, and optional motion.
The same hair as TEXTURES over the skin's UV is H5HairTex; the mesh it grows on is an H5Geo, linked, not copied.

    <name>.hair.h5
      attrs  n_strands int64 S, n_points int64 M (both pinned at create), is_metric bool, up "y" | "z",
             strand_size int64 K = every strand has K points, 0 = mixed; fps float (iff motion);
             mesh str (path relative to this file) + mesh_id str (its topology_id)                   [optional]
      /points/<attr>    rows M, strand after strand, root first:  P (M,3) f32 required, width (M,) f32 diameter, Cd (M,3) u8, …
      /strands/<attr>   rows S:  count (S,) i32 iff strand_size 0; root_uv (S,2) f32, root_prim (S,) i32 + root_bary (S,3) f32
                        (triangle of the mesh), layer / guide_id (S,) i32, …     a strand with 1 point = a root where nothing grows
      /motion/P         (T,M,3) f32, one chunk per frame                                               [optional]
      /meta/            dataset, scene, suffix, split, license str, tags/*

Points are stored as they came, never resampled: how many a strand needs depends on the hair (short fur 8-16, wavy hair 32,
tight curls 200+). `strands(K)` resamples on reading, to K points equally spaced along the strand.
"""
import os.path as osp

import numpy as np

from .h5base import H5Base, MetaSpec
from .h5geo import H5Geo, write_motion

_GZ = dict(compression="gzip", compression_opts=4, shuffle=True)
# name -> (dtype, trailing shape); other names are free: any numeric array with the right number of rows
POINT_ATTRS = {"P": (np.float32, (3,)), "width": (np.float32, ()), "Cd": (np.uint8, (3,))}
STRAND_ATTRS = {"count": (np.int32, ()), "root_uv": (np.float32, (2,)), "root_prim": (np.int32, ()), "root_bary": (np.float32, (3,)),
                "layer": (np.int32, ()), "guide_id": (np.int32, ())}


def set_mesh_link(f, path, kind):
    """attrs.mesh (relative path) + attrs.mesh_id of an H5Geo, for H5Hair and H5HairTex."""
    with H5Geo.open(path) as geo:
        i = getattr(geo, kind)()
    f.set_attr("mesh", osp.relpath(osp.abspath(path), osp.dirname(osp.abspath(f.path))))
    f.set_attr("mesh_id", i)


def open_mesh_link(f, kind):
    if f.attr("mesh") is None:
        raise ValueError(f"{f.path}: no mesh linked (set_mesh)")
    p = osp.normpath(osp.join(osp.dirname(osp.abspath(f.path)), f.attr("mesh")))
    if not osp.exists(p):
        raise FileNotFoundError(f"{f.path}: its mesh {p} is not there; keep the files together or call set_mesh again")
    geo = H5Geo.open(p)
    if getattr(geo, kind)() != f.attr("mesh_id"):
        geo.close()
        raise ValueError(f"{f.path}: {p} is not the mesh this was made for ({kind} differs)")
    return geo


def resample(P, count, K):
    """Flat strands (M,3) + points per strand (S,) -> (S,K,3), K points equally spaced along each strand (piecewise linear).
    Root and tip are kept exactly. A one-point strand becomes K copies of its root."""
    P, count = np.asarray(P, np.float64), np.asarray(count, np.int64)
    if K < 2:
        raise ValueError(f"resample needs K >= 2, got {K}")
    o = np.r_[0, np.cumsum(count)]
    seg = np.r_[0.0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
    seg[o[:-1]] = 0.0                                               # no length between two strands
    s = np.cumsum(seg)
    a, b = s[o[:-1]], s[o[1:] - 1]
    q = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, K)
    j = np.clip(np.searchsorted(s, q.ravel(), side="right").reshape(q.shape) - 1, o[:-1, None], np.maximum(o[1:, None] - 2, o[:-1, None]))
    k = np.minimum(j + 1, o[1:, None] - 1)
    d = s[k] - s[j]
    w = np.where(d > 0, (q - s[j]) / np.where(d > 0, d, 1), 0.0)[..., None]
    out = P[j] * (1 - w) + P[k] * w
    out[:, 0], out[:, -1] = P[o[:-1]], P[o[1:] - 1]
    return out.astype(np.float32)


class H5Hair(H5Base):
    """One groom. create(path, P, count) pins S and M; open checks every row count (shapes only)."""

    FILE_TYPE = "h5hair"
    REQUIRED_ATTRS = ("n_strands", "n_points", "strand_size", "is_metric", "up")
    ATTR_KEYS = {"file_type": str, "n_strands": int, "n_points": int, "strand_size": int, "is_metric": bool, "up": str,
                 "fps": float,                  "mesh": str, "mesh_id": str}
    META_KEYS = {"dataset": MetaSpec(str), "scene": MetaSpec(str), "suffix": MetaSpec(str), "split": MetaSpec(str),
                 "license": MetaSpec(str), "tags": MetaSpec(dict)}

    def __init__(self, path, mode="r"):
        """Open an existing file ("r" or "r+"). Construction goes through H5Hair.create."""
        super().__init__(path, mode=mode)
        try:
            self._check_file_type()
            self._check_axis_attrs()
            self.S, self.M = int(self.attr("n_strands")), int(self.attr("n_points"))
            self._check_rows()
        except Exception:
            self.close()
            raise

    @classmethod
    def create(cls, path, P, count=None, *, up, is_metric=False):
        """Create a new file (overwriting). P: (S,K,3), or (M,3) with count = points per strand (S,)."""
        P = np.asarray(P)
        if P.dtype not in (np.float32, np.float64):
            raise TypeError(f"create needs float P (f32/f64), got {P.dtype.name}")
        if up not in ("y", "z"):
            raise ValueError(f'up is "y" or "z", got {up!r}')
        if count is None:
            if P.ndim != 3 or P.shape[2] != 3:
                raise ValueError(f"create needs (S,K,3) P, or (M,3) P with count; got {P.shape}")
            count = np.full(P.shape[0], P.shape[1], np.int64)
            P = P.reshape(-1, 3)
        count = np.asarray(count)
        if P.ndim != 2 or P.shape[1] != 3 or count.ndim != 1 or count.dtype.kind not in "iu":
            raise ValueError(f"create needs (M,3) P and an integer (S,) count, got {P.shape} and {count.dtype} {count.shape}")
        if len(count) < 1 or count.min() < 1 or int(count.sum()) != len(P):
            raise ValueError(f"count must be >= 1 everywhere and sum to the {len(P)} points of P")
        if not np.isfinite(P).all():
            raise ValueError("P has NaN/inf")
        hair = cls._new_create(path)
        try:
            fixed = int(count[0]) if (count == count[0]).all() else 0
            hair.S, hair.M = len(count), len(P)
            for k, v in (("file_type", cls.FILE_TYPE), ("n_strands", hair.S), ("n_points", hair.M), ("strand_size", fixed),
                         ("is_metric", bool(is_metric)), ("up", up)):
                hair.set_attr(k, v)
            hair.set_point_attr("P", P)
            if not fixed:
                hair.set_strand_attr("count", count)
        except Exception:
            hair._abort_create()
            raise
        return hair

    def _check_rows(self):
        h, n = self._h, {"points": self.M, "strands": self.S}
        if "points/P" not in h:
            raise ValueError(f"{self.path}: no /points/P")
        for g, rows in n.items():
            for k, d in (h[g].items() if g in h else ()):
                if d.shape[0] != rows:
                    raise ValueError(f"{self.path}: /{g}/{k} has {d.shape[0]} rows, expected {rows}")
        if (self.attr("strand_size") == 0) != ("strands/count" in h):
            raise ValueError(f"{self.path}: /strands/count must exist exactly when strand_size is 0")
        if self.attr("strand_size") and self.attr("strand_size") * self.S != self.M:
            raise ValueError(f"{self.path}: strand_size x n_strands is not n_points")
        if "motion/P" in h and h["motion/P"].shape[1:] != (self.M, 3):
            raise ValueError(f"{self.path}: /motion/P is {h['motion/P'].shape}, expected (T,{self.M},3)")

    # ---- strands ----
    def __len__(self):
        return self.S

    def __repr__(self):
        k = self.attr("strand_size")
        return f"H5Hair({self.path}: {self.S} strands, {k if k else 'mixed'} points each, {self.n_frames} frames, mesh {self.attr('mesh')})"

    @property
    def counts(self):
        """(S,) int64 points per strand."""
        k = int(self.attr("strand_size"))
        c = np.full(self.S, k, np.int64) if k else self._h["strands/count"][()].astype(np.int64)
        if c.min() < 1 or c.sum() != self.M:
            raise ValueError(f"{self.path}: broken h5hair file: /strands/count sums to {c.sum()}, there are {self.M} points")
        return c

    @property
    def offsets(self):
        """(S+1,) int64: strand i is points offsets[i]:offsets[i+1]."""
        return np.r_[0, np.cumsum(self.counts)]

    def roots(self):
        """(S,3) f32 the first point of every strand."""
        return self.P()[self.offsets[:-1]]

    def P(self):
        """(M,3) f32, all points, strand after strand."""
        return self._h["points/P"][()]

    def strand(self, i):
        """(k,3) the stored points of one strand."""
        i = range(self.S)[i]
        a, b = self.offsets[i:i + 2]
        return self._h["points/P"][a:b]

    def strands(self, K=None, t=None):
        """(S,K,3). K=None: as stored (needs one strand_size); K=int: resampled by arc length. t = a motion frame."""
        P = self.P() if t is None else self.frame(t)
        if K is None:
            if not self.attr("strand_size"):
                raise ValueError("strands have different numbers of points: ask for strands(K), or use P with offsets")
            return P.reshape(self.S, -1, 3)
        return resample(P, self.counts, K)

    def level(self, K, t=None):
        """-> (S,K,3) float64 at K = 9, 17, 33, 65, 129 or 257 points (levels.py) and (S,) the largest distance to a stored point."""
        from .levels import error, fit
        P, c = self.P() if t is None else self.frame(t), self.counts
        C = fit(P, c, K)
        return C, error(C, P, c)

    # ---- attributes ----
    def _set(self, g, name, a, rows, table):
        if not name or "/" in name:
            raise ValueError(f"bad attribute name {name!r}")
        a = np.asarray(a)
        if a.dtype.kind not in "iufb" or a.ndim < 1 or a.shape[0] != rows:
            raise ValueError(f"/{g}/{name} needs a numeric array with {rows} rows, got {a.dtype} {a.shape}")
        if name in table:
            dt, tail = table[name]
            if a.shape[1:] != tail:
                raise ValueError(f"/{g}/{name} needs shape ({rows}, {', '.join(map(str, tail))}), got {a.shape}")
            if a.dtype != dt and not (np.issubdtype(dt, np.floating) and a.dtype.kind == "f"):
                if a.dtype.kind not in "iu" or dt not in (np.int32,) or a.size and (a.min() < -2**31 or a.max() >= 2**31):
                    raise TypeError(f"/{g}/{name} needs {np.dtype(dt).name}, got {a.dtype.name}")
            a = a.astype(dt)
        self.write_section(f"{g}/{name}", a, **_GZ)

    def set_point_attr(self, name, a):
        if name == "P" and not np.isfinite(np.asarray(a)).all():
            raise ValueError("P has NaN/inf")
        self._set("points", name, a, self.M, POINT_ATTRS)

    def set_strand_attr(self, name, a):
        if name == "count" and ("strands/count" in self._h or self.attr("strand_size")):
            raise ValueError("count is fixed at create: it says which points belong to which strand")
        self._set("strands", name, a, self.S, STRAND_ATTRS)

    def point_attr(self, name):
        return self._h[f"points/{name}"][()] if f"points/{name}" in self._h else None

    def strand_attr(self, name):
        return self._h[f"strands/{name}"][()] if f"strands/{name}" in self._h else None

    # ---- the mesh it grows on ----
    def set_mesh(self, path):
        """Link the H5Geo file the hair grows on: its path relative to this file + its topology_id."""
        set_mesh_link(self, path, "topology_id")

    def mesh(self):
        """The linked H5Geo, open for reading (close it yourself). Refused when it is another mesh, or moves for another number of frames."""
        geo = open_mesh_link(self, "topology_id")
        if self.n_frames and geo.n_frames and self.n_frames != geo.n_frames:
            n = geo.n_frames
            geo.close()
            raise ValueError(f"{self.path}: {self.n_frames} motion frames, its mesh has {n}")
        return geo

    # ---- motion ----
    @property
    def n_frames(self):
        return self._h["motion/P"].shape[0] if "motion/P" in self._h else 0

    def set_motion(self, P, fps):
        """(T,M,3) or (T,S,K,3) float, in the order of /points. For dense fur store the guide hairs only: all strands of a
        550k-strand groom are 11 GB for 7 seconds. The body's motion is in its own H5Geo."""
        write_motion(self, P, fps, self.M)

    def frame(self, t):
        """(M,3) f32 the points at motion frame t."""
        return self._h["motion/P"][range(self.n_frames)[t]]
