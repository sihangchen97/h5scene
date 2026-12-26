"""h5scene.pack — files with ONE recording each -> one (T, N, H, W) file, padded to the longest.

    python -m h5scene.pack out.h5 cam0.h5 cam1.h5 cam2.h5 --clip-ids 0 0 1 [--offsets 0 5 0] [--suffix q]

--clip-ids: one id per recording, the SAME id = synchronised (row t is one moment in them).
--offsets: the row each recording starts at (a camera that starts late).
The data is copied, the source files stay; an existing output is refused unless --overwrite is given.
"""
import argparse
import os
import os.path as osp

from .h5cam import H5Cam


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m h5scene.pack", description="single recordings -> one (T, N, H, W) file")
    ap.add_argument("out")
    ap.add_argument("cams", nargs="+", help="H5Cam files, one recording each")
    ap.add_argument("--clip-ids", type=int, nargs="+", help="one id per recording; the same id = synchronised")
    ap.add_argument("--offsets", type=int, nargs="+", help="row each recording starts at (default 0)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--time-tol", type=float, default=None, help="seconds synchronised recordings may differ in a row")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if osp.exists(a.out) and not a.overwrite:
        ap.error(f"{a.out} exists (--overwrite replaces it)")
    with H5Cam.pack(a.out, a.cams, clip_ids=a.clip_ids, offsets=a.offsets, suffix=a.suffix, time_tol=a.time_tol) as c:
        print(f"{a.out}: shape {c.shape}, {len(c)} frames, clip ids {c.clip_ids.tolist()}, {os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
