"""H5HairTex: hair as TEXTURES over the skin's UV, 2-D and 3-D (height above the skin) — what a network reads and writes, or a
simulation keeps on the skin. Dense arrays that move with the skin; not a voxel grid in world space.
The same hair as strands is H5Hair; p2g / g2p go between the two.

    <name>.hairtex.h5
      attrs  is_metric bool, up "y" | "z", fps float (iff a map has T), mesh + mesh_id (the H5Geo's uv_id)     [last two optional]
      /maps/<name>   any numeric dtype, stored as it came; attrs axes, frame, note, h_edges
      /meta/         dataset, scene, suffix, split, license str, tags/*

`axes` says what every dimension is, and must be given, because two of them look alike:
    HWC    one value per texel: density, length, mask, colour id …
    HWKC   K points ALONG THE STRAND that grows in the texel, root first (C = 3: offset from the root)
    HWLC   L layers of HEIGHT ABOVE THE SKIN, skin first: density, velocity, exposure, force; h_edges (L+1,) in metres
    a leading T (THWC, THWKC, THWLC) = motion frames
`frame` for vectors: "tangent" (skin tangent, bitangent, normal) or "world".
Every map has its own resolution (`shape(name)`); maps of different sizes over the same uv can share a file.
Row 0 is the top of the image, v = 1, like a PNG: texel (i, j) has its centre at u = (j + .5) / W, v = 1 - (i + .5) / H.

Textures are for smooth quantities: averaging strands into texels keeps their common shape, not the detail that differs from
strand to strand. Keep that in H5Hair.
"""
import numpy as np

from .h5base import H5Base, MetaSpec
from .h5hair import open_mesh_link, set_mesh_link

AXES = ("HWC", "HWKC", "HWLC", "THWC", "THWKC", "THWLC")


def texel(uv, H, W):
    """(S,2) uv in 0..1 -> (row, col) int64, clipped to the map."""
    uv = np.asarray(uv, np.float64)
    if not np.isfinite(uv).all():
        raise ValueError("uv has NaN/inf")
    return (np.clip(np.floor((1 - uv[:, 1]) * H), 0, H - 1).astype(np.int64),
            np.clip(np.floor(uv[:, 0] * W), 0, W - 1).astype(np.int64))


def p2g(uv, a, H, W, h=None, h_edges=None, reduce="mean"):
    """Points -> texture (the P2G of a particle/grid method). a (S,...) at uv (S,2) -> map (H,W,...) and count (H,W); empty texels are 0.
    With heights h (S,) and h_edges (L+1,): map (H,W,L,...), count (H,W,L); points outside the layers are left out.
    reduce "mean", or "sum" for quantities that add up (mass, momentum, area)."""
    a = np.asarray(a)
    if len(a) != len(uv) or reduce not in ("mean", "sum"):
        raise ValueError(f'need one row of a per uv and reduce "mean" | "sum", got {a.shape}, {np.shape(uv)}, {reduce!r}')
    i, j = texel(uv, H, W)
    k, shape = i * W + j, (H, W)
    if (h is None) != (h_edges is None):
        raise ValueError("h and h_edges come together")
    if h is not None:
        L = len(h_edges) - 1
        lay = np.searchsorted(h_edges, h, side="right") - 1
        ok = (lay >= 0) & (lay < L)
        k, a, shape = (k * L + lay)[ok], a[ok], (H, W, L)
    n = int(np.prod(shape))
    count = np.bincount(k, minlength=n)
    flat = a.reshape(len(a), -1).astype(np.float64)
    out = np.stack([np.bincount(k, c, n) for c in flat.T], 1)
    if reduce == "mean":
        out /= np.maximum(count, 1)[:, None]
    return out.reshape(shape + a.shape[1:]).astype(np.float32), count.reshape(shape)


def g2p(m, uv, mask=None, mode="bilinear"):
    """Texture -> points (G2P): map (H,W,...) read at uv (S,2) -> (S,...). mask (H,W) bool: texels that hold something; bilinear gives
    the others no weight, so islands do not fade at their border. A point with no valid texel around it gets NaN.
    It does not cross UV seams: the texel next door in 3-D may be elsewhere in the map."""
    m, uv = np.asarray(m), np.asarray(uv, np.float64)
    H, W = m.shape[:2]
    mask = np.ones((H, W), bool) if mask is None else np.asarray(mask, bool)
    if mode == "nearest":
        i, j = texel(uv, H, W)
        out = m[i, j].astype(np.float32)
        out[~mask[i, j]] = np.nan
        return out
    if mode != "bilinear":
        raise ValueError(f'mode is "bilinear" or "nearest", got {mode!r}')
    y, x = (1 - uv[:, 1]) * H - .5, uv[:, 0] * W - .5
    i0, j0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - i0, x - j0
    out, tot = 0.0, np.zeros(len(uv))
    for di, dj, w in ((0, 0, (1 - fy) * (1 - fx)), (0, 1, (1 - fy) * fx), (1, 0, fy * (1 - fx)), (1, 1, fy * fx)):
        i, j = i0 + di, j0 + dj
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        i, j = np.clip(i, 0, H - 1), np.clip(j, 0, W - 1)
        w = w * (ok & mask[i, j])
        out = out + m[i, j] * w.reshape((-1,) + (1,) * (m.ndim - 2))
        tot += w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = out / tot.reshape((-1,) + (1,) * (m.ndim - 2))
    return np.where(tot.reshape((-1,) + (1,) * (m.ndim - 2)) > 1e-9, out, np.nan).astype(np.float32)


class H5HairTex(H5Base):
    """Maps over one UV layout; each map has its own size and says its axes."""

    FILE_TYPE = "h5hairtex"
    REQUIRED_ATTRS = ("is_metric", "up")
    ATTR_KEYS = {"file_type": str, "is_metric": bool, "up": str, "fps": float, "mesh": str, "mesh_id": str}
    META_KEYS = {"dataset": MetaSpec(str), "scene": MetaSpec(str), "suffix": MetaSpec(str), "split": MetaSpec(str),
                 "license": MetaSpec(str), "tags": MetaSpec(dict)}

    def __init__(self, path, mode="r"):
        """Open an existing file ("r" or "r+"). Construction goes through H5HairTex.create."""
        super().__init__(path, mode=mode)
        try:
            self._check_file_type()
            self._check_axis_attrs()
            for k in self.maps:
                d = self._h[f"maps/{k}"]
                self._check(k, d.shape, d.dtype, d.attrs.get("axes"), d.attrs.get("h_edges"), d.attrs.get("frame", ""))
        except Exception:
            self.close()
            raise

    @classmethod
    def create(cls, path, *, up, is_metric=False):
        if up not in ("y", "z"):
            raise ValueError(f'up is "y" or "z", got {up!r}')
        g = cls._new_create(path)
        try:
            for k, v in (("file_type", cls.FILE_TYPE), ("is_metric", bool(is_metric)), ("up", up)):
                g.set_attr(k, v)
            g._h.create_group("maps")
        except Exception:
            g._abort_create()
            raise
        return g

    def _check(self, name, shape, dtype, axes, h_edges, frame):
        if axes not in AXES or len(shape) != len(axes) or min(shape) < 1:
            raise ValueError(f"map {name!r}: axes must be one of {AXES} and match the shape, got {axes!r} for {tuple(shape)}")
        if np.dtype(dtype).kind not in "iufb":
            raise ValueError(f"map {name!r}: numeric or bool, got {dtype}")
        if frame not in ("", "tangent", "world"):
            raise ValueError(f'map {name!r}: frame is "tangent" or "world", got {frame!r}')
        if ("L" in axes) != (h_edges is not None):
            raise ValueError(f"map {name!r}: h_edges goes with the L axis, and only with it")
        if h_edges is not None and (len(h_edges) != shape[axes.index("L")] + 1 or not (np.diff(h_edges) > 0).all()):
            raise ValueError(f"map {name!r}: h_edges needs {shape[axes.index('L')] + 1} increasing heights, got {len(h_edges)}")

    def __repr__(self):
        return f"H5HairTex({self.path}: " + ", ".join(f"{k} {self.axes(k)} {self._h['maps'][k].shape}" for k in self.maps) + ")"

    @property
    def maps(self):
        return sorted(self._h["maps"]) if "maps" in self._h else []

    def _ds(self, name):
        if name not in self.maps:
            raise KeyError(f"no map {name!r}; there are {self.maps}")
        return self._h[f"maps/{name}"]

    def set_map(self, name, a, axes, *, frame="", h_edges=None, note="", fps=None):
        """Write one map, dtype kept. axes: see the module docstring. fps is needed with T."""
        a = np.asarray(a)
        if "/" in name or not name:
            raise ValueError(f"bad map name {name!r}")
        h_edges = None if h_edges is None else np.asarray(h_edges, np.float64)
        self._check(name, a.shape, a.dtype, axes, h_edges, frame)
        if axes[0] == "T":
            if fps is None or self.attr("fps") not in (None, float(fps)):
                raise ValueError(f"map {name!r}: fps is needed with T and is one per file (file: {self.attr('fps')}, given: {fps})")
            n = {self._ds(k).shape[0] for k in self.maps if k != name and self.axes(k)[0] == "T"} - {a.shape[0]}
            if n:
                raise ValueError(f"map {name!r} has {a.shape[0]} frames, the other maps with T have {n.pop()}")
            self.set_attr("fps", float(fps))
        self.write_section(f"maps/{name}", a, compression="gzip", compression_opts=4, shuffle=a.dtype.itemsize > 1,
                           chunks=(1,) + a.shape[1:] if axes[0] == "T" else True)
        at = self._h[f"maps/{name}"].attrs
        at["axes"], at["frame"], at["note"] = axes, frame, note
        if h_edges is not None:
            at["h_edges"] = h_edges

    def map(self, name, t=None):
        """The array as stored; t = one motion frame of a map with T."""
        d = self._ds(name)
        if t is None:
            return d[()]
        if self.axes(name)[0] != "T":
            raise ValueError(f"map {name!r} has no T axis")
        return d[range(d.shape[0])[t]]

    def shape(self, name):
        """The map's own resolution by axis, without reading it: {"H": 256, "W": 256, "L": 8, "C": 1}."""
        return dict(zip(self.axes(name), self._ds(name).shape))

    def axes(self, name):
        return self._ds(name).attrs["axes"]

    def frame_of(self, name):
        return self._ds(name).attrs["frame"]

    def h_edges(self, name):
        """(L+1,) heights in metres, or None."""
        e = self._ds(name).attrs.get("h_edges")
        return None if e is None else np.asarray(e)

    def note(self, name):
        return self._ds(name).attrs["note"]

    def set_mesh(self, path):
        """Link the H5Geo whose /vertices/uv these maps use."""
        set_mesh_link(self, path, "uv_id")

    def mesh(self):
        """The linked H5Geo, open for reading. Refused when its UV layout is another one."""
        return open_mesh_link(self, "uv_id")
