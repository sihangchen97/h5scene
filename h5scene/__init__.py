"""h5scene: per-scene HDF5 writers + file handles, one layout.

- H5Cam  (h5cam.py)  — N recordings of one scene in ONE file, (T, N, H, W): T = time
  (rows), N = recordings (columns), padded to the longest.
- H5Video (h5video.py) — an H5Cam whose images are videos: the same grid, K, poses, depth and calls; the video files are
  stored byte for byte, one fps per file, offsets[n] = the row frame 0 of recording n sits in.
- H5Geo  (h5geo.py)  — world-frame geometry (points / vertices / prims), optional motion and colour textures.
- H5Hair (h5hair.py) — one groom (hair or fur) as points: strands with any number of points, optional motion.
- H5HairTex (h5hairtex.py) — hair as textures over the skin's UV: 2-D maps, strand maps, 3-D textures; h2t / t2h.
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
"""
from .h5base import DeprecatedLayoutError, H5Base, MetaSpec
from .h5cam import EmptySlotError, H5Cam
from .h5geo import H5Geo
from .h5hair import H5Hair
from .h5hairtex import H5HairTex
from .h5video import H5Video

__all__ = ["DeprecatedLayoutError", "EmptySlotError", "H5Base", "H5Cam", "H5Geo", "H5Hair", "H5HairTex", "H5Video", "MetaSpec"]


def __getattr__(name):
    if name == "H5CamRig":
        raise ImportError("H5CamRig is deprecated and gone: H5Cam itself is (T, N, H, W) now. H5Cam.pack(out, cams, "
                          "clip_ids=…) merges recordings, H5Cam.open reads them: rgb(t, n), depth_mm(t, n), … Old rig "
                          "files: python -m h5scene.upgrade rig.h5 --out new.h5")
    raise AttributeError(f"module 'h5scene' has no attribute {name!r}")
