# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Environment is managed by pixi (`pyproject.toml` `[tool.pixi.*]`); the package is installed editable into it.

```bash
pixi run test                                          # full suite (pytest tests/ -q; the smoke script is named smoke_*.py so pytest never collects it)
pixi run -e test python -m pytest tests/test_tnhw.py -q  # one file
pixi run -e test python -m pytest tests/test_tnhw.py::test_pack_reads_back -q   # one test
pixi run smoke-img IMAGE                               # tests/smoke_image_formats.py: rgb format/quality comparison (pillow + scikit-image, imgtest env only)
```

No linter/formatter is configured. Without pixi: `pip install -e .[test]` (numpy, opencv-python, h5py).

## Architecture

A small library of per-scene HDF5 writers/readers. Public classes (`h5scene/__init__.py`, whose docstring is the canonical layout + usage spec — keep it, `README.md`, and `docs/schema.md` in sync when changing the format):

- **`H5Base`** (`h5base.py`) — a *pure file handle*: open/create (`mode` optional: `"r"`/`"r+"` on open, `"w"` on create), context-manager lifecycle, generic `attr`/`set_attr` and `meta`/`set_meta` accessors, `write_section`. Holds no shape or data. **Derived-class contract** (one code path for all classes — a subclass pins `FILE_TYPE` and declares `ATTR_KEYS` / `META_KEYS`; the base then provides, with no subclass code): the `open(cls, path, mode)` classmethod; the open-time file-level checks `_check_file_type` / `_check_axis_attrs` (a subclass may relax REQUIRED_ATTRS — the geo `prim_size` is absent until topology); the `is_metric` property; read-only `attr`-shortcut properties for every non-`file_type` ATTR_KEYS key and `meta`-shortcut properties for every non-array META_KEYS key — a subclass/base-defined member of the same name always wins (the geo `n_points`); `_new_create` for the create-mode handle; and `peek(cls, path)` — a listing dict (file_type + the ATTR_KEYS keys + the non-array /meta keys; array meta keys as `has_<key>` booleans) WITHOUT the full open validation (the cameras add `sections` via the `_peek_extra` hook; a `FILE_TYPE` mismatch raises "not an <Class> file"). Keys are validated against the **subclass's** `ATTR_KEYS` / `META_KEYS` registries (dict name → Python type, `isinstance`-checked on write — numpy scalars accepted for `bool`/`int`/`float`; unknown names raise). `META_KEYS` values are `MetaSpec(type, dtype=…, length=…)` for array keys: dtype and axis-0 length ("N" recordings, "F" frames) are checked in the base layer (int timestamps are upcast, non-numeric rejected; `tags` is a `dict[str, str]`). `set_meta` validates every key BEFORE deleting an old value, and keys set in one call are checked against each other's NEW values (`_meta_check(name, value, new)`); `None` removes; both single- and multi-key forms return self. `create` / `open` are the only public entry points; a failed subclass constructor after create calls `_abort_create()` (handle closed, file removed).
- **`H5Cam`** (`h5cam.py`) — N recordings `(T, N, H, W)` in one file, padded to the longest; `/meta/clip_ids` (the same id = synchronised), `/meta/frame_valid`; empty slots store nothing, K / T NaN, readers raise `EmptySlotError`. `cam.frames` = the (t, n) that exist, recording by recording, then time: the order of every flat list (`set_*`, `stack`). All reads take (t, n). `pack` merges single recordings. Tests: `test_tnhw.py`.
- **`H5Video`** (`h5video.py`) — subclass of `H5Cam`: images come from videos stored byte for byte in `/video/{n}` (contiguous, read in place by offset through ffmpeg's `subfile`), one `attrs.fps`, `/meta/offsets`. Only the image side is overridden (`rgb`, `bgr`, `has("img")`, the img writers refuse); anything new that reads images must go through `rgb(t, n)` / `iter_rgb` / `rgbs`, never `/img`. One lazily opened decoder per recording, reopened after a fork. Tests: `test_video.py` (every synthetic frame carries its number).
- **`H5Geo`** (`h5geo.py`) — a point cloud or mesh (points / vertices / prims), optional `/motion/P` (T,M,3) and PNG textures over `/vertices/uv`. `topology_id()` / `uv_id()` = fingerprints other files link to. Tests: `test_geo.py`.
- **`H5Hair`** (`h5hair.py`) — one groom as points, stored as they came (never resampled on write), `count` points per strand; `set_mesh` links an H5Geo (relative path + `topology_id`), `mesh()` refuses another one. **`H5HairTex`** (`h5hairtex.py`) — the same hair as maps over the UV; every map names its axes (`HWC` / `HWKC` / `HWLC`, leading `T` = motion), row 0 is v = 1; `h2t` / `t2h` convert. `uvmetric.py` — sizes on a uv map in real units. `levels.py` — more points: `refine` / `coarsen` (K -> 2K-1, stored points untouched); fewer: levels of 2**n + 1 points (natural cubic splines, nested exactly). Readings, never stored in place of the points. Tests: `test_hair.py`, `test_uvmetric.py`, `test_levels.py`.
- **`verify.py`** (reads every frame) and **`check.py`** (light, samples) — the same check names; geometry and hair files are checked by opening them (`OPEN_ONLY` / `verify_open`, used by both). `geom.py` — cross-frame projection on arrays, measures only.
- **No compatibility** (owner's decision 2026-12-26): old files, `H5CamRig` and old calls raise with the command / call to use instead; only `upgrade.py` reads the old layouts (`test_upgrade.py`).

Helper package (`h5scene/codecs/` — one code path per section):
- `codecs/sections.py` — the declarative `SECTIONS` table (`Spec`: dtype / compression / compression_opts / shuffle / fillvalue / frame2d); it drives the H5Cam writers, `has()`, and `test_compression_policy`. `has()` answers sections and the img section only (meta keys: `meta(name) is not None`). `is_metric()` reads `attrs.is_metric` (always written by create).
- `codecs/depth.py` — the `to_mm`/`to_meters_mm` converters (int = mm, float = meters) and the 0/65535 sentinel rules, the `(h, w)` aspect-ratio + `INTER_NEAREST` resize rules, the 0-1 `to_conf` guard (float-only), the derived `depth_mask`.
- `codecs/rgb.py` — jpg q≤95 encoding + DQT-table quality fingerprinting; the **colour-order boundary** (public API is RGB; cv2's BGR is converted at encode/decode); the rgb input normalizers are SPLIT BY KIND — `normalize_img_array` (uint8 arrays only) / `normalize_img_bytes` (image bytes; q≤95 cv2 jpgs kept verbatim, everything else re-encoded q95, also photos whose EXIF tag turns them; png kept only with `fmt="png"`; `fmt="keep"` = every jpg / 8-bit png byte for byte, refused instead of re-encoded) / `normalize_img_paths` (file paths); `jpeg_hw()` reads a frame's size from the SOF header alone.
- `codecs/pose.py` — K `(3,3)` / T `(4,4)` broadcast + the convention checks: `check_K` enforces the OpenCV PINHOLE form (fx, fy > 0, K[2,2]=1, zero skew K[0,1] / K[1,0] / K[2,1] / K[2,0]); `check_pose` enforces camera-to-world (last row [0,0,0,1], orthonormal R, det 1) — `set_K` / `set_pose_c2w` run them on every row before writing.

### Format invariants worth knowing before editing

- **img** (the `rgb`/`bgr` accessors): stored in `/img/{t}_{n}` as jpg bytes with quality ≤ 95 in **RGB channel order** (a red image has a high R channel in the stored jpg and reads back red). With `fmt="keep"` (bytes / paths only) the original file is stored whatever its quality. Otherwise an incoming jpg with detected cv2/libjpeg q > 95 or other encodings (PNG, …) is re-encoded to q95; detection only knows the cv2 fingerprint qualities `{1,20,50,70,90,95,99,100}` (a q80 cv2 jpg is "unknown" → re-encoded). Choice justified in `docs/compression.md`.
- **depth**: uint16 millimetres; **both 0 and 65535 are invalid** sentinels. Writer maps >= 65.535 m to 0 (never saturates); reader re-clips `>= 65535 -> 0` — 65535 is never a valid depth, so the max representable value cannot round-trip as valid. gzip4 + shuffle. May be stored at smaller `(h, w)` only if `h*W == w*H`; reads resize with `INTER_NEAREST` so sentinels are never interpolated. `depth_conf` (f16) must share depth's `(h, w)`.
- **mask** bool gzip4 no shuffle; **K / T** stored raw (gzip measured larger for short sequences). `tests/test_compression_policy.py` pins these filter choices.
- **uv** (rule): u left to right, v bottom to top; array column = u W, row = (1 - v) H, so row 0 is v = 1. Never flip on reading; importers correct the uv and keep the source's as `root_uv_source`. Pinned by `test_hair.py::test_texel_convention_matches_images`.
- **attrs vs /meta**: data-side properties (`TNHW`, `cam_hw`, `is_metric`) are file attrs, and every h5scene file also pins `attrs.file_type` (`"h5cam"` / `"h5geo"` / `"h5hair"` / `"h5hairtex"`) at create — the constructors reject a mismatched tag; dataset-side context goes in `/meta` (`dataset`, `scene`, `suffix`, `split`, `seqs`, per-frame `src_frame_idxs` / `src_frame_ids` (unique strings) / `timestamps` / `cam_ids`, `tags/*` str).

`docs/schema.md` (Chinese) documents the per-class file schema (attrs, sections, /meta keys); keep it in sync when adding/removing keys.

### Tests

`tests/` uses pytest with `tmp_path` and synthetic data only. `tests/test_issue_bugs.py` pins the reviewed-bug fixes (numbers = `ISSUE.md`).

Keep this repository self-contained: no names, paths, plans or requests of the projects that use it, in code, comments, docs or commit messages.
