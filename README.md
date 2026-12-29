# h5scene

Per-scene HDF5 writers and readers, one layout. Since 2026-12-26 `H5Cam` is **(T, N, H, W)**; older files, `H5CamRig` and the old `rgb(t)` calls are refused with a message that says what to do.

```
- H5Cam  (h5cam.py)  — N recordings of one scene in ONE file, (T, N, H, W): T = time
  (rows), N = recordings (columns), padded to the longest.
- H5Video (h5video.py) — an H5Cam whose images are videos: the same grid, K, poses, depth and calls; the video files are
  stored byte for byte, one fps per file, offsets[n] = the row frame 0 of recording n sits in.
- H5Geo  (h5geo.py)  — world-frame geometry (points / vertices / prims), optional motion and colour textures.
- H5Hair (h5hair.py) — one groom (hair or fur) as points: strands with any number of points, optional motion.
- H5HairTex (h5hairtex.py) — hair as textures over the skin's UV: 2-D maps, strand maps, 3-D textures (height above the skin); h2t / t2h.
- H5Base (h5base.py) — the file handle under all of them: open/create, attr / set_attr, meta /
  set_meta (checked against the subclass's ATTR_KEYS / META_KEYS), peek.

What goes where:

    one video                 (T, 1)
    photos of a static scene  (1, N)        clip_ids all different
    several clips             (longest, N)  clip_ids all different
    synchronised cameras      (T, N)        the SAME clip_id

File layout:

    <scene>.h5
      attrs: file_type "h5cam", TNHW int64 (4,), cam_hw int64 (N, 2) each recording's own
             (H, W), is_metric bool
      /img/{t}_{n}   uint8 1-D image BYTES (jpg q<=95, lossless 8-bit png, or the original jpg / png file with fmt="keep"), own (H, W)
      /depth         uint16 (T,N,h,w) mm, 0 AND 65535 invalid, gzip4+shuffle    [optional]
      /mask          bool   (T,N,H,W) is the DEPTH of the pixel valid, gzip4    [optional]
      /K             f32    (T,N,3,3) OpenCV pinhole                            [optional]
      /T             f32    (T,N,4,4) camera to world                           [optional]
      /depth_conf    f16    (T,N,h,w) 0-1, same (h,w) as /depth, gzip4          [optional]
      /meta/clip_ids      int64 (N,)   the SAME id = synchronised: row t is one moment
      /meta/frame_valid   bool  (T,N)  is there a frame; False = padding
      /meta/{timestamps f64, src_frame_idxs int64, src_frame_ids str, cam_ids int64} (T,N)   [optional]
      /meta/seqs          str   (N,)   the recordings' names                    [optional]
      /meta/{dataset,scene,suffix,split} str, /meta/tags/* str                  [optional]
    An empty slot stores nothing: no image, no depth / mask chunk; K, T, timestamps NaN;
    src_frame_idxs, cam_ids -1; src_frame_ids "".

Writing:

    cam = H5Cam.create(path, T, N, H, W, is_metric=False, clip_ids=[0, 0, 1], frame_valid=None)
    cam.frames                  # (F, 2): the (t, n) that exist, recording by recording, then time
    cam.set_rgb(rgb, fmt="png") # one entry per frame, in the order of cam.frames: (F,H,W,3)
    # image files, never re-encoded: cam.set_rgb_paths(paths, fmt="keep")
    cam.set_rgb_bytes(b); cam.set_rgb_paths(p); cam.set_bgr(bgr)
    cam.set_depth_mm(d); cam.set_depth_meters(d); cam.set_depth_conf_01(c); cam.set_mask(m)
    cam.set_K(K); cam.set_pose_c2w(P)            # conventions checked
    cam.set_meta(dataset=…, scene=…, seqs=[…], timestamps=[…], cam_ids=[…], tags={…})
    cam.set_extra("T_raw", a, note=…)            # any other per-frame data (F, …)
    # one frame at a time (different sizes too):
    cam.allocate(sections=("img", "depth", "K", "T"))
    for t, n in cam.frames: cam.write_frame(t, n, rgb=…, depth_mm=…, K=…, pose_c2w=…)
    cam.finalize()
    # files with one recording each -> one file:
    H5Cam.pack(path, ["cam0.h5", "cam1.h5"], clip_ids=[0, 0], offsets=[0, 5])

Reading:

    with H5Cam.open(path) as cam:
        cam.shape; len(cam)                       # (T, N, H, W); the number of frames
        for t, n in cam.frames:
            cam.rgb(t, n); cam.bgr(t, n); cam.img_bytes(t, n)
            cam.depth_mm(t, n); cam.depth_meters(t, n); cam.mask(t, n); cam.depth_mask(t, n)
            cam.K(t, n); cam.pose_c2w(t, n)
        cam.stack("depth"); cam.stack("K"); cam.stack("cam_ids")   # (F, …), the order of cam.frames
        for t, im in cam.iter_rgb(n, start=0, stop=None, step=1): …   # one recording in time order
        cam.rgbs([30, 2, 7], n)                   # a batch, (3, H, W, 3), in the order asked for
        cam.clip_ids; cam.synced(a, b, t); cam.views_at(t, clip_id=0); cam.rows(n)

Old files (T, H, W) and H5CamRig are not read: DeprecatedLayoutError with the command, e.g.
    python -m h5scene.upgrade OLD_DIR --as video|photos --out NEW_DIR
Checks: python -m h5scene.verify <file | dir> (every frame), python -m h5scene.check (light).
```

A static scene filmed by one camera is still `(T, 1)`: T is the order of recording. Frames may be far apart (sampled videos): `src_frame_idxs` / `timestamps` say how far.
Padding costs no disk space; reading a whole padded array costs memory, so read frame by frame or with `stack`.

## H5Video: recordings as videos

```
v = H5Video.create("scene.h5", ["left.mp4", "right.mp4"], offsets=[0, 5], clip_ids=[0, 0])   # frame 0 of right.mp4 is row 5
v.set_K(K); v.set_pose_c2w(P); v.set_meta(…)          # as in H5Cam, one entry per frame in the order of v.frames

with H5Video.open("scene.h5") as v:
    v.fps; v.offsets; v.video_frame(t, n)             # = t - offsets[n]
    v.timestamps                                      # row / fps, if none were set
    for t, im in v.iter_rgb(0): …                     # in time order: fast
    v.rgb(t, n); v.rgbs([30, 2, 7], 0)                # any frame; a batch is decoded in time order
    v.video_bytes(0)                                  # the original file
```

`create` reads every video once: the frames are counted, a frame rate that is not constant and files in which jumps land on a wrong frame are refused (the message has the ffmpeg command for a clean copy). Videos of different rates go into different files.
The videos are read in place, inside the .h5 file; one decoder per recording stays open until `close()`. 1080p HEVC with a key frame every 242 frames: 3.4 ms per frame in order with 16 threads, 6.3 ms with 4 (the default, `v.threads`), 14.5 ms with 1; a jump 0.8 to 3.2 s in the same test. So read in order, use `rgbs` for batches, and give training data with random access a short key frame interval (`-g 30`) or an H5Cam. One object per thread; after a fork each process opens its own decoders.

Install editable: `pip install -e .` (numpy, opencv-python, h5py). Test: `pixi run -e test test`.
Planned, not implemented: `/motion/object` (T,N,H,W), `/object/{level,pose}`, `/tracks/*`.

## Hair: H5Geo + H5Hair + H5HairTex

```
geo = H5Geo.create("skin.geo.h5", V, is_metric=True)                 # the skin: mesh, uv, colour, its motion
geo.set_triangles(tri); geo.set_vertex_attr("uv", uv); geo.set_texture("albedo", rgb_u8); geo.set_motion(V_t, fps=24)

hair = H5Hair.create("groom.hair.h5", P, count, up="z", is_metric=True)   # points: P (S,K,3), or (M,3) with count = points per strand
hair.set_strand_attr("root_uv", uv); hair.set_point_attr("width", w); hair.set_motion(X_t, fps=24); hair.set_mesh("skin.geo.h5")
hair.strand(i); hair.strands(32); hair.strands(32, t=5); hair.P(), hair.roots(), hair.offsets, hair.counts; hair.mesh()

tex = H5HairTex.create("groom.hairtex.h5", up="z", is_metric=True)     # textures: every map says its axes
tex.set_map("length", a, "HWC"); tex.set_map("offset", a, "HWKC", frame="tangent"); tex.set_map("density", a, "HWLC", h_edges=e)
tex.set_mesh("skin.geo.h5"); tex.map("offset")

m, n = h2t(uv, a, H, W, h=h, h_edges=e)     # points -> texture       from h5scene.h5hairtex import h2t, t2h
b = t2h(m, uv, mask=n > 0)                  # texture -> points
```

`h5scene.uvmetric`: real sizes on a uv map. `skin_area(geo, H, W)`, `metric(geo, H, W)` (metric tensor per texel step), `resolution_for(geo, cell=.001)` (map size for 1 mm texels), `rasterize`.
K = points along the strand, L = height above the skin: not the same axis. Row 0 of a map is the top of the image (v = 1).

**UV rule, for every uv in every file:** u goes left to right, v goes bottom to top, both 0-1. In an array: column = u W, row = (1 - v) H.
Data with another convention, or with a wrong uv, is corrected when it is imported, not when it is read; keep the source values in an attribute of their own (`root_uv_source`). To test a uv: the point it names on the mesh must be the strand's root.
Hair points are stored as they came; `strands(K)` resamples by arc length on reading.
`refine(P, count, m)` (`h5scene.levels`) adds points between the stored ones, 8 -> 15 -> 29, and leaves those where they are; `coarsen` undoes it.
`C, err = hair.level(33)`: 9, 17, 33, 65, 129 or 257 points on a fitted spline, for fewer points than stored or one size for all strands; going up and down is exact (`h5scene.levels`: `fit`, `up`, `down`, `split`, `join`, `evaluate`). `mesh()` refuses another mesh, or another uv layout for textures.
Layouts: the docstrings of `h5hair.py` and `h5hairtex.py`.
