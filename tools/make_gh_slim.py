"""Pack only what Stage 1 needs from Greatest Hits into dist/gh-slim.zip (~1.6 GB):
<rec>_denoised.mp4 (456x256 video + audio track) and <rec>_times.txt (human hit times)
for the 973 recordings used by Video-Foley's train/test lists.

Upload the zip to Kaggle as a dataset named "gh-slim" (Kaggle unzips it).

python tools/make_gh_slim.py --data Dataset/dataset-20gb/vis-data-256
"""
import argparse
import os
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from foleyscore.data import greatest_hits as GH  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "Dataset", "dataset-20gb", "vis-data-256"))
    ap.add_argument("--out", default=os.path.join(ROOT, "dist", "gh-slim.zip"))
    args = ap.parse_args()
    clips = [c for s in ("train", "test") for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, s)]
    recs = sorted({GH.recording_of(c) for c in clips})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    total = 0
    # mp4 is already compressed: store without recompression (fast)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:
        for i, r in enumerate(recs):
            for suf in ("_denoised.mp4", "_times.txt"):
                p = os.path.join(args.data, r + suf)
                z.write(p, f"gh-slim/{r}{suf}")
                total += os.path.getsize(p)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(recs)} recordings")
    print(f"wrote {args.out}: {len(recs)} recordings, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
