"""H5Base: the file handle itself — open / create, the generic attr / set_attr and
meta / set_meta accessors (checked against the registries of the subclass), and one
low-level dataset write. No shape and no section semantics: those live in
    H5Cam(H5Base)  — recordings (T, N, H, W), attrs.TNHW
    H5Geo(H5Base)  — geometry
    H5Hair(H5Base), H5HairTex(H5Base) — hair as strands / as textures over a mesh's uv

A subclass that creates a file wraps its post-create setup in try/except and on failure
calls `self._abort_create()` (handle closed, half-made file removed).

Derived-class contract (one code path for every subclass):
- the subclass pins `FILE_TYPE` (the attrs.file_type value) and declares its
  ATTR_KEYS / META_KEYS registries; the base then provides, with no
  subclass code:
  * the `open(cls, path, mode)` classmethod;
  * the two open-time file-level checks (the `_check_file_type` /
    `_check_axis_attrs` hooks — the subclass __init__ runs its own deeper
    section/geometry validation after them);
  * the `is_metric` property (from attrs) and the `attr`-shortcut properties
    for every ATTR_KEYS key except file_type (a subclass-defined member of
    the same name always wins);
  * the `meta`-shortcut properties for every non-array META_KEYS key
    (array keys stay explicit `meta(name)` reads — pulling a T-length array
    through a property is not a listing concern);
  * the `peek(cls, path)` classmethod: a dict of listing fields WITHOUT the
    full open validation (file_type + every ATTR_KEYS key + the non-array
    meta keys; array keys reported as `has_<key>` booleans).
"""
import os
import os.path as osp

import h5py
import numpy as np

_STR = h5py.string_dtype(encoding="utf-8")

# numpy equivalents accepted for the scalar declared types
_NUM_EQUIV = {bool: (bool, np.bool_),
              int: (int, np.integer),
              float: (float, np.floating)}


class MetaSpec:
    """A meta key's declared type (+ optional array dtype / axis-0 length "T").
    Array keys declare dtype int64 (src_frame_idxs), float64 (timestamps) or
    utf-8 str (src_frame_ids) — the ELEMENT types are checked on write, not
    just the ndarray dtype. Subclasses derive their registries from it:
        META_KEYS = {k: v for k, v in H5Cam.META_KEYS.items()
                    if k not in ("seq", "src_frame_idxs", "src_frame_ids",
                                 "timestamps")}
    """
    __slots__ = ("type", "dtype", "length")

    def __init__(self, type_, dtype=None, length=None):
        self.type = type_
        self.dtype = dtype          # int64 / float64 / str array keys
        self.length = length        # axis-0 length; "T" = the scene's T

    def check(self, name, value, T=None):
        if self.dtype is not None:                     # an array key
            self._check_array(name, value, T)
            return
        ok = _NUM_EQUIV.get(self.type, (self.type,))
        if not isinstance(value, ok):
            raise TypeError(f"meta {name!r} expects {self.type.__name__}, "
                            f"got {type(value).__name__}")
        if self.type is dict:                      # a /meta/<name>/ group: str
            if any(not isinstance(k, str) for k in value):
                raise TypeError(f"meta {name!r} keys must be str")
            for k, v in value.items():
                if not isinstance(v, str):
                    raise TypeError(f"meta {name!r} value {k!r} must be a str, "
                                    f"got {type(v).__name__}")

    def _check_array(self, name, value, T):
        if not isinstance(value, (list, tuple, np.ndarray)):
            raise TypeError(f"meta {name!r} expects a "
                            f"{np.dtype(self.dtype).name} array, "
                            f"got {type(value).__name__}")
        kind = np.dtype(self.dtype).kind
        want = (str,) if kind == "U" else (
            (int, float, np.integer, np.floating) if kind == "f"
            else (int, np.integer))
        for v in value:                              # element types, per value
            if isinstance(v, bool) or not isinstance(v, want):
                raise TypeError(f"meta {name!r} expects {np.dtype(self.dtype).name} "
                                f"elements, got a {type(v).__name__}")
        a = np.asarray(list(value), dtype=self.dtype)
        if a.ndim != 1:
            raise ValueError(f"meta {name!r} must be a 1-D array")
        if self.length is not None:
            L = T if isinstance(self.length, str) else self.length
            if L is not None and a.shape[0] != L:
                raise ValueError(f"meta {name!r} must be length {L}, "
                                f"got {a.shape[0]}")

    def __repr__(self):
        d = f", dtype={np.dtype(self.dtype).name}" if self.dtype else ""
        l = f", length={self.length!r}" if self.length else ""
        return f"MetaSpec({self.type.__name__}{d}{l})"


def write_section(g, name, data, **kw):
    """Replace /<name> with data (del first if present). Low-level write."""
    if name in g:
        del g[name]
    g.create_dataset(name, data=data, **kw)


class DeprecatedLayoutError(ValueError):
    """A file in an old layout. It is not read; the message has the command that converts it."""


def refuse_old_layout(path, attrs):
    """Raise for a camera file older than (T, N, H, W): attrs.THW, or an H5CamRig file."""
    ft = str(attrs.get("file_type", ""))
    if ft == "h5camrig":
        raise DeprecatedLayoutError(
            f"{path}: H5CamRig files are deprecated and no longer read: H5Cam itself is (T, N, H, W) now. Convert it "
            f"(a copy, the old file stays):\n    python -m h5scene.upgrade {path} --out {osp.splitext(str(path))[0]}_new.h5")
    if ft == "h5cam" and "THW" in attrs and "TNHW" not in attrs:
        raise DeprecatedLayoutError(
            f"{path}: this file is in the old (T, H, W) layout {tuple(int(x) for x in attrs['THW'])}, which is deprecated and "
            f"no longer read: H5Cam is (T, N, H, W) now. Convert it (a copy, the old file stays) and say what its frames are:\n"
            f"    python -m h5scene.upgrade {path} --as video --out NEW.h5     # one recording in time order -> (T, 1)\n"
            f"    python -m h5scene.upgrade {path} --as photos --out NEW.h5    # photos of a static scene -> (1, N)\n"
            f"A folder works too (--out = another folder). Several clips in one file: h5scene.upgrade.upgrade(..., clips=[…])")


def wrong_class_hint(path, file_type):
    """What to do with a file that was opened with the wrong class."""
    return {"h5cam": " — these are recordings (T, N, H, W): open it with H5Cam",
            "h5video": " — these are recordings stored as videos: open it with H5Video",
            "h5geo": " — this is geometry: open it with H5Geo",
            "h5hair": " — these are hair strands: open it with H5Hair",
            "h5hairtex": " — these are hair textures: open it with H5HairTex"}.get(str(file_type), "")


def _as_str(x):
    return x.decode() if isinstance(x, bytes) else x


def _peek_scalar(x):
    """Normalize a root attr value for the listing dict (the peek shape):
    a str array -> list[str]; a 1-D numeric array -> tuple; a 2-D numeric
    array -> nested tuples; numpy scalars -> python scalars; else as-is.
    A 0-d str array (a variable-length str attr) is one scalar, not a
    sequence — x[()] returns it whole (iterating would split it up)."""
    if isinstance(x, np.ndarray):
        if x.dtype.kind in ("U", "S", "O"):       # O: a variable-length str attr
            if x.ndim == 0:
                return _as_str(x[()])
            return [_as_str(v) for v in x[()]]
        if x.ndim == 1:
            return tuple(int(v) for v in x[()])
        return tuple(tuple(int(v) for v in row) for row in x[()])
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _peek_meta_scalar(m, name):
    """A non-array /meta/<name> value for the listing dict (str, or a dict for
    a tags group); None when absent. Array keys are NOT read here."""
    if m is None or name not in m:
        return None
    v = m[name]
    if isinstance(v, h5py.Group):
        return {k: _as_str(v[k][()]) for k in v}
    out = v[()]
    return _as_str(out) if isinstance(out, bytes) else out


def _registry_attr_prop(name, cls):
    def _prop(self):
        return self.attr(name)
    _prop.__name__ = name
    _prop.__qualname__ = f"{cls.__name__}.{name}"
    return property(_prop)


def _registry_meta_prop(name, cls):
    def _prop(self):
        return self.meta(name)
    _prop.__name__ = name
    _prop.__qualname__ = f"{cls.__name__}.{name}"
    return property(_prop)


def _member_wins(cls, name):
    """Whether a member already owns `name` anywhere in the class chain
    (the base itself OR any subclass above it): the first MRO hit from the
    back owns it, so the registry injection must not set/overwrite it
    (the base is_metric keeps its bool() read, H5Geo.n_points its int attribute)."""
    return any(name in k.__dict__ for k in reversed(cls.__mro__))


class H5Base:
    """A thin handle over one open h5py.File: lifecycle + the generic
    attr/set_attr + meta/set_meta accessors (registry-checked, type-checked)
    + one low-level dataset write. open(path, mode="r") opens an EXISTING
    file ("r" or "r+"); create(path, mode="w") makes the parent dir, an empty
    file and the /meta group — the subclass pins its axis attrs right after
    (before any reader sees the file)."""

    # registries: ATTR_KEYS name -> type (isinstance-checked); META_KEYS
    # name -> MetaSpec (type + optional dtype / axis-0 length). Each subclass
    # declares its own, or derives from another:
    #     META_KEYS = {k: v for k, v in H5Cam.META_KEYS.items()
    #                  if k not in ("seq", "src_frame_idxs", "src_frame_ids",
    #                               "timestamps")}
    ATTR_KEYS = {}
    META_KEYS = {}

    # the attrs.file_type value this class's files pin (None on the base:
    # open/peek raise for it); subclasses set it to their tag string.
    FILE_TYPE = None

    # the ATTR_KEYS required to be present at open/peek time (file_type
    # always is, so it is excluded here); None = every ATTR_KEYS key.
    # H5Geo relaxes this: a point cloud has no prim_size (no topology).
    REQUIRED_ATTRS = None

    @classmethod
    def _required_attr_names(cls):
        keys = cls.REQUIRED_ATTRS if cls.REQUIRED_ATTRS is not None \
            else cls.ATTR_KEYS
        return [k for k in keys if k != "file_type"]

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        cls._inject_registry_props()

    @classmethod
    def _inject_registry_props(cls):
        """Derive read-only shortcut properties from the class registries
        (the derived-class contract): a member defined anywhere above the
        base always wins (e.g. H5Geo.n_points keeps its int attribute, the
        base is_metric its bool() read). Array META_KEYS keys are skipped:
        they stay explicit meta(name) reads."""
        for name in cls.ATTR_KEYS:
            if name == "file_type" or _member_wins(cls, name):
                continue
            setattr(cls, name, _registry_attr_prop(name, cls))
        for name, spec in cls.META_KEYS.items():
            if spec.dtype is not None or _member_wins(cls, name):
                continue
            setattr(cls, name, _registry_meta_prop(name, cls))

    def __init__(self, path, create=False, mode=None):
        self.path = str(path)
        self._created = bool(create)
        if create:
            os.makedirs(osp.dirname(osp.abspath(self.path)), exist_ok=True)
            self._h = h5py.File(self.path, mode or "w")
            self._h.create_group("meta")
        else:
            if mode is None:
                mode = "r"
            if mode not in ("r", "r+"):
                raise ValueError(f"open mode must be 'r' or 'r+', got {mode!r} — "
                                 f"'w' would truncate the file (use create to build one)")
            if not osp.exists(self.path):
                raise FileNotFoundError(f"no such file: {self.path}")
            self._h = h5py.File(self.path, mode)

    def _abort_create(self):
        """Close the handle and remove a half-made file (create-mode only)."""
        try:
            self.close()
        finally:
            if self._created:
                try:
                    os.remove(self.path)
                except OSError:
                    pass

    # ---- the handle ----
    @property
    def h(self):
        """The open h5py.File (escape hatch for raw group/attr access)."""
        return self._h

    # ---- the open path (shared) ----
    @classmethod
    def open(cls, path, mode="r"):
        """Open an existing file ("r" or "r+"); the subclass __init__ runs
        its full checks."""
        return cls(path, mode=mode)

    # ---- open-time file-level checks (the first part of every subclass
    #      __init__; the deeper section/geometry validation stays there) ----
    def _check_file_type(self):
        """attrs.file_type must be present and equal to FILE_TYPE."""
        if self.FILE_TYPE is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not define a FILE_TYPE")
        ft = self._h.attrs.get("file_type")
        refuse_old_layout(self.path, self._h.attrs)
        if ft is None or str(ft) != self.FILE_TYPE:
            raise ValueError(f"{self.path}: not an {type(self).__name__} file "
                             f"(attrs.file_type = {ft!r})"
                             f"{wrong_class_hint(self.path, ft)}")

    def _check_axis_attrs(self):
        """Every required ATTR_KEYS key must be present (a file whose axis
        attrs are missing is a foreign file, not just an empty one)."""
        missing = [k for k in self._required_attr_names()
                   if k not in self._h.attrs]
        if missing:
            raise ValueError(f"{self.path}: not an {type(self).__name__} file "
                             f"(missing attrs: {', '.join(missing)})")

    # ---- the light listing read (no full open validation) ----
    @classmethod
    def peek(cls, path):
        """A dict of listing fields WITHOUT the full open validation (section
        shapes / img completeness are skipped):
        file_type + the REQUIRED_ATTRS keys (missing raises) + the optional
        ATTR_KEYS keys when present + the non-array /meta keys (absent -> None);
        array meta keys are reported as `has_<key>` booleans (their T-length
        content is not read). A file that is not this class's (or is missing)
        raises ValueError /
        FileNotFoundError. Directly on the base (FILE_TYPE None) raises."""
        if cls.FILE_TYPE is None:
            raise NotImplementedError(
                f"{cls.__name__} does not define a FILE_TYPE")
        path = str(path)
        if not osp.exists(path):
            raise FileNotFoundError(f"no such file: {path}")
        with h5py.File(path, "r") as h:
            ft = h.attrs.get("file_type")
            refuse_old_layout(path, h.attrs)
            if ft is None or str(ft) != cls.FILE_TYPE:
                raise ValueError(f"{path}: not an {cls.__name__} file "
                                 f"(attrs.file_type = {ft!r}){wrong_class_hint(path, ft)}")
            out = {"file_type": cls.FILE_TYPE}
            for name in cls._required_attr_names():
                if name not in h.attrs:
                    raise ValueError(f"{path}: not an {cls.__name__} file "
                                     f"(missing attrs: {name})")
                out[name] = _peek_scalar(h.attrs[name])
            for name in cls.ATTR_KEYS:            # optional keys: as-present
                if name != "file_type" and name in out:
                    continue
                if name in h.attrs:
                    out[name] = _peek_scalar(h.attrs[name])
            m = h.get("meta")
            for name, spec in cls.META_KEYS.items():
                if spec.dtype is not None:
                    out[f"has_{name}"] = m is not None and name in m
                else:
                    out[name] = _peek_meta_scalar(m, name)
            out.update(cls._peek_extra(h))
            return out

    @classmethod
    def _peek_extra(cls, h):
        """Class-specific extra peek keys (base: none; the cameras add
        'sections' from their codecs table)."""
        return {}

    @classmethod
    def _new_create(cls, path):
        """An instance with the create-mode handle open (bypassing the
        open-only __init__); the subclass pins its attrs in a try/except and
        calls _abort_create on failure."""
        inst = object.__new__(cls)
        H5Base.__init__(inst, path, create=True)
        return inst

    # ---- generic attr access (checked against ATTR_KEYS) ----
    def attr(self, name):
        """attrs[name] (a known ATTR_KEYS key), or None when absent."""
        if name not in self.ATTR_KEYS:
            raise ValueError(f"unknown attr {name!r}; known: {tuple(self.ATTR_KEYS)}")
        return self._h.attrs.get(name)

    def set_attr(self, name, value):
        """Set attrs[name] (a known ATTR_KEYS key); value is checked against
        the declared type (numpy scalars accepted for the scalar types)."""
        if name not in self.ATTR_KEYS:
            raise ValueError(f"unknown attr {name!r}; known: {tuple(self.ATTR_KEYS)}")
        self._check_attr_value(name, value)
        self._h.attrs[name] = value
        return self

    # ---- generic /meta access (checked against META_KEYS) ----
    def meta(self, name):
        """/meta/<name>: str (or dict for tags, np.ndarray for src_frame_idxs),
        None when absent."""
        if name not in self.META_KEYS:
            raise ValueError(f"unknown meta key {name!r}; known: {tuple(self.META_KEYS)}")
        m = self._h.get("meta")
        if m is None or name not in m:
            return None
        v = m[name]
        if isinstance(v, h5py.Group):
            return {k: _as_str(v[k][()]) for k in v}
        if v.dtype.kind in ("U", "S", "O") or v.dtype == object:
            out = v[()]
            return out.decode() if isinstance(out, bytes) else out
        return v[:]

    def set_meta(self, name=None, value=None, **kw):
        """/meta/<name>: two equivalent forms (the base form is the ONLY
        set_meta — subclasses do not override it):
          - set_meta(name, value): a single key; value = set/replace (str,
            an int64 array for src_frame_idxs, or a dict[str, str] for tags),
            None = remove if present.
          - set_meta(dataset=…, scene=…, …): a multi-key convenience — set
            the given keys, leave the rest as-is (a keyword given as None
            means "do not touch"; for a single key, None = remove).
        Mixing both forms (a positional name AND keywords) raises. Every value is validated BEFORE the
        first write (a bad second key never leaves the first one written)."""
        if name is not None:                        # single-key form
            if kw:
                raise ValueError(f"set_meta takes one form: (name, value) OR "
                                 f"keywords — not both (got {name!r} and {kw!r})")
            if name not in self.META_KEYS:
                raise ValueError(f"unknown meta key {name!r}; known: {tuple(self.META_KEYS)}")
            if value is not None:                   # validate first
                value = self._meta_check(name, value)   # subclass guard (clearer message)
                self.META_KEYS[name].check(name, value, T=self._meta_length(self.META_KEYS[name]))
            return self._write_meta(name, value)
        if not kw:                                  # set_meta() with nothing to do
            return self
        for k, v in kw.items():                     # validate EVERY key first
            if v is None:                           # multi-key: None = leave as-is
                continue
            if k not in self.META_KEYS:
                raise ValueError(f"unknown meta key {k!r}; known: {tuple(self.META_KEYS)}")
            self._meta_check(k, v, kw)             # subclass guard (clearer message)
            self.META_KEYS[k].check(k, v, T=self._meta_length(self.META_KEYS[k]))
        for name, value in kw.items():
            if value is not None:
                self._write_meta(name, value)
        return self

    def _write_meta(self, name, value):
        """Write one validated key; None = remove."""
        value = self._meta_value(name, value)      # subclass transform (None = drop)
        m = self._h.require_group("meta")
        if name in m:
            del m[name]
        if value is None:                       # None = remove if present
            return self
        if isinstance(value, dict):             # a /meta/<name>/ group of str
            tg = m.create_group(name)
            for k, v in value.items():
                tg.create_dataset(k, data=np.array(v, dtype=_STR))
        elif isinstance(value, (list, tuple, np.ndarray)):
            spec = self.META_KEYS[name]        # an array key (dtype-checked)
            if np.dtype(spec.dtype).kind == "U":
                m.create_dataset(name, data=np.array(list(value), dtype=_STR))
            else:
                m.create_dataset(name, data=np.asarray(list(value),
                                                       dtype=spec.dtype))
        else:                                   # a str key
            m.create_dataset(name, data=np.array(str(value), dtype=_STR))
        return self

    # ---- subclass hook: the axis-0 length behind a spec's length name (H5Cam: "N", "F") ----
    def _meta_length(self, spec):
        return getattr(self, "T", None)

    # ---- subclass hook: extra validation of a value that passed the
    #    MetaSpec (H5Cam: src_frame_ids uniqueness); new = the other keys set in the same call ----
    def _meta_check(self, name, value, new=None):
        return value

    # ---- subclass hook: transform a validated value (None = drop, e.g. H5Cam
    #    does not store a dense src_frame_idxs) ----
    def _meta_value(self, name, value):
        return value

    # ---- type checking (shared) ----
    def _check_attr_value(self, name, value):
        # invariant: ATTR_KEYS values are always types (isinstance-checked)
        t = self.ATTR_KEYS[name]
        ok = _NUM_EQUIV.get(t, (t,))
        if not isinstance(value, ok):
            raise TypeError(f"attr {name!r} expects {t.__name__}, "
                            f"got {type(value).__name__}")


    # ---- shared data-side properties (pinned by every create/build) ----
    @property
    def is_metric(self):
        """bool, from attrs.is_metric (data-side)."""
        return bool(self._h.attrs["is_metric"])

    # ---- lifecycle ----
    def close(self):
        if self._h is not None:
            self._h.close()
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        try:
            self.close()
        except Exception:
            if exc[0] is None:
                raise            # a fresh close error: surface it

    # ---- the one low-level dataset write ----
    def write_section(self, name, data, **kw):
        """Replace /<name> with data (del first if present)."""
        write_section(self._h, name, data, **kw)

