# ISSUE.md — h5scene review

✅ fixed · ⏭️ dropped on purpose · ❌ false positive · 🔲 open
**[verified]** = reproduced with a scratch script.

## Closed: pre-release review #1–#70 (2026-11-12 → 2026-11-13)

Four review passes plus an independent audit. Everything is fixed, dropped on purpose, or was a false positive. Regression tests for the fixes are in `tests/test_issue_bugs.py`; the per-pass tables are in git history (`git log -p ISSUE.md`).

- **Rig correctness:** VDS selects the right frame, with one mapping per camera (#1, #54). Build validates, writes a temp file, then `os.replace`; a failed build leaves no partial file and no empty dir (#5, #42, #46, #47). It rejects:
  - downsampled depth (#2);
  - rgb in only some cameras (#6);
  - empty or duplicate camera paths (#18);
  - an output path that is one of the cameras (#36).
- **Rig sources:** `cam_files` are relative to the rig and the content fingerprint is `(T, H, W, size)`, which lets a rig survive `cp` or a move (#20, #39, #40). Open also checks that every mapped section and `/img` frame is still there with the mapped shape (#51, #57). Only the 4-column `cam_fp` is accepted, and `cam_fp`/`cam_hw` are required (#60, #61).
- **Formats:**
  - **rgb:** public API is RGB (#8). A jpg is stored only if its quality is ≤ 95 (#14, #45). `jpeg_hw` reads the SOF header and skips the DHT/JPG/DAC markers (#19, #44, #50).
  - **depth:** explicit-unit writers (#9). 65.535 m is written as 0 (audit). `depth_conf` accepts 0-1 floats only (#41).
- **Meta and attrs:**
  - `set_meta` validates every key before it writes, and mixing its two call styles raises (#4, #37, #38). It is defined once, in the base class (#31).
  - The base class checks `MetaSpec`; the rig's registry is derived from the camera's (#32, #48).
  - `is_metric` is read only from attrs (#62). `has()` answers sections and img only (#63).
- **API:**
  - `create`/`open`/`build` are the only constructors (#11, #30, #65).
  - `/rgb` was renamed to `/img`, and `set_depth_mm`/`set_depth_meters`/`set_depth_conf_01`/`set_pose_c2w` and `bgr` were added. Nothing was released, so this needs no migration.
  - `del_section` was added (#43, #52).
- **Structure and cleanup:**
  - Code is split into `codecs/*` and `h5base`/`h5cam`/`h5camrig` (#27). One `SECTIONS` table drives the writers, VDS, `has()` and the compression test (#28).
  - Dead code, stale text and unused `T` parameters were removed (#16, #17, #49, #55, #59, #66, #67). The legacy layout branches in `rig_scan.py` are gone (#68, #69). The pixi `test` task now runs in the test env (#53).
- **Dropped on purpose:**
  - the reader mixin and the in-memory `CamRig` (#29, #33);
  - batch reads (#34);
  - an atomic `set_rgb` replace (audit).
- **False positives:** `Image.NEAREST` ×2 and "`filter_args` unused" (audit).

## Closed: review passes 5–6 #71–#81 (2026-11-13)

- **Rig fingerprint (#71, #79):** removed. `cam_fp` is gone; open compares each camera's `attrs.THW` with `(T, *cam_hw[n])` and checks every mapped section. A metadata edit on a camera no longer breaks the rig, because a VDS is a live reference.
- **Input guards:**
  - `depth_hw_ok` requires `h, w >= 1` (#74).
  - `H5Cam.create` rejects non-integral or `bool` T/H/W with a `TypeError` (#75, #80).
  - `open` requires `attrs.is_metric` on both classes (#76).
- **Docs, text and tests:** stale per-frame-VDS and fingerprint wording removed, plus small leftovers (#72, #73, #78, #81). Regression tests were added for each fix.
- ⏭️ #77: `_tobedelete/` is the gitignored local mv-not-rm holding area, not repo content.

## Closed: review passes 7–8 #82–#113 (2026-11-13)

All fixed. Each fix has a regression test in `tests/test_issue_bugs.py`; the per-issue text is in git history.

- **Legacy removed (#82–#85, #113):** `attrs.file_type` is required by every `open` and by `peek`/`verify`. rgb accepts flat `(T,)` input only (the `(T,N)` adapter is gone). `peek` requires `is_metric`.
- **Streaming writer (#86–#90, #101, #105–#107, #110, #111):** `write_frame` uses the same unit guards as `set_*`. It validates everything (shape, state, K/pose `(3,3)`/`(4,4)`, a single rgb frame) before the first write, and tracks writes per section. `allocate` validates first, rejects existing img frames and needs an integer `depth_hw`. `del_section` is refused while a section is allocated.
- **K / pose (#91, #94, #100):** `check_K`/`check_pose` reject NaN/inf and return the input (stored float32). `K_row_errors`/`pose_row_errors` are the one rule set, also used by `verify`.
- **src_frame_ids (#92, #93, #97, #108, #109):** one shared guard for both `set_meta` forms (strings, length T, unique, O(T), bounded error). The `index_of` cache is dropped on set/replace/remove.
- **verify (#95, #98, #112):** one `file_type` dispatch (`verify_any`, used by files and dirs). Depth is read one frame at a time.
- **H5Geo (#96, #99):** `/` in attr names rejected; uint triangle indices accepted.
- **Docs (#102–#104):** unused imports removed; stale registry and `peek` wording fixed.

## Closed: review of the (T, N, H, W) layout and the hair classes #114–#126 (2026-12-26)

All reproduced first, then fixed; regression tests in `tests/test_issue_bugs.py`.

- **K (#114):** `check_K` tested K[1,0] and called it the skew; the real skew K[0,1] passed. Both must be 0 now.
- **depth_conf (#115):** a NaN in the array hid values outside 0-1.
- **rgb (#116):** a jpg with an EXIF rotation tag was kept verbatim, so its stored size was not its decoded size. It is stored upright now.
- **geom (#117):** `photo` / `photo_id` wrapped around on uint8 images.
- **pack (#118):** `src_frame_ids` were dropped without a word; kept when complete and unique, else a warning.
- **H5Hair (#119, #120):** `count` could be overwritten with values that do not add up; an attribute name with `/` made the file unreadable.
- **H5HairTex (#121, #122):** maps with different numbers of frames in one file; an unclear error for a NaN uv in `h2t`.
- **verify / check (#123, #124):** valid hair files failed `verify`, valid H5Geo files failed `check`.
- **set_meta (#125):** `clip_ids` and `timestamps` set in one call were checked against the old values.
- **check (#126):** cx was compared with the widest recording, not with its own.

## Open

- 🔲 #127: `geom.project_frames` puts pixel centres at (u + 0.5, v + 0.5), the schema at (u, v). Both frames are treated the same way, so the effect is about half a pixel.
