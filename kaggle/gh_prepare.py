"""Kaggle job 1: Greatest Hits -> per-clip feature files for Stage 1.

For every clip in Video-Foley's train/test lists:
  cut [10k, 10k+10) from the denoised recording (16 kHz mono audio; video frames either every
  native 29.97 fps frame with its true time = data version 2, or ffmpeg fps=30 = version 1),
  compute targets (RMS, events, brightness) and human-annotation onsets,
  extract frozen features (fdiff, dino, sync, optional clip),
  save <out>/clips/<clip_id>.npz  (features float16, ~1 MB per clip).

Resumable: clips that already have an .npz with all requested streams are skipped,
so the job can be re-run after a Kaggle session ends. Run e.g.

  python kaggle/gh_prepare.py --zip_url https://web.eecs.umich.edu/~ahowens/vis/vis-data-256.zip \
      --work /tmp/gh --out /kaggle/working/gh_feats --streams fdiff dino sync
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from foleyscore import targets as T  # noqa: E402
from foleyscore.data import greatest_hits as GH  # noqa: E402


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(url: str, dst: str):
    """wget with resume; retried a few times."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for attempt in range(5):
        r = subprocess.run(["wget", "-c", "-q", "--show-progress", "--progress=dot:giga", "-O", dst, url])
        if r.returncode == 0:
            return
        print(f"download failed (attempt {attempt + 1}), retrying in 20 s")
        time.sleep(20)
    raise RuntimeError(f"could not download {url}")


def _video_score(base: str) -> int:
    """Prefer <rec>_denoised.mp4 (what Video-Foley used), then the thumb, never the raw mic track."""
    if base.endswith("_denoised.mp4"):
        return 3
    if base.endswith("_denoised_thumb.mp4"):
        return 2
    return 0


def index_names(names) -> tuple[dict, dict]:
    """recording id -> best video path/member, recording id -> *_times.txt path/member."""
    videos, times = {}, {}
    for n in names:
        base = os.path.basename(n)
        if base.endswith("_times.txt"):
            times[base[: -len("_times.txt")]] = n
        elif base.endswith(".mp4") and _video_score(base) > 0:
            rec = base.split("_")[0]
            if rec not in videos or _video_score(base) > videos[rec][1]:
                videos[rec] = (n, _video_score(base))
    return {k: v[0] for k, v in videos.items()}, times


def index_dir(root: str) -> tuple[dict, dict]:
    names = [os.path.join(dp, f) for dp, _, fs in os.walk(root, followlinks=True) for f in fs]
    return index_names(names)


def needed_streams(path: str, streams: list[str], native: bool = True) -> list[str]:
    if not os.path.exists(path):
        return streams
    try:
        with np.load(path) as z:
            if native and "vid_t" not in z.files:   # old-pipeline file: redo everything
                return streams
            return [s for s in streams if s not in z.files]
    except Exception:                               # corrupt file from an interrupted run: redo it
        return streams


def load_partial(path: str, native: bool = True) -> dict:
    """Existing clip file (to add missing streams), or {} if absent/corrupt/old pipeline."""
    if not os.path.exists(path):
        return {}
    try:
        with np.load(path) as z:
            if native and "vid_t" not in z.files:
                return {}
            return {k: z[k] for k in z.files}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video_dir", default=None,
                    help="folder with <rec>_denoised.mp4 + <rec>_times.txt; 'auto' searches /kaggle/input")
    ap.add_argument("--max_height", type=int, default=256,
                    help="downscale taller (full-res) videos to this height before feature extraction")
    ap.add_argument("--zip_url", default="https://web.eecs.umich.edu/~ahowens/vis/vis-data-256.zip")
    ap.add_argument("--zip_path", default=None, help="use an existing zip instead of downloading")
    ap.add_argument("--work", default="/tmp/gh")
    ap.add_argument("--out", default="/kaggle/working/gh_feats")
    ap.add_argument("--streams", nargs="+", default=["fdiff", "dino", "sync"])
    ap.add_argument("--splits", nargs="+", default=["test", "train"])
    ap.add_argument("--sync_ckpt", default="/tmp/ext/synchformer_state_dict.pth")
    ap.add_argument("--limit", type=int, default=0, help="process only N clips (debug)")
    ap.add_argument("--time_budget_h", type=float, default=11.0, help="stop cleanly before Kaggle's limit")
    ap.add_argument("--timing", choices=["native", "fps30"], default="native",
                    help="native (data v2): every real 29.97 fps frame with its true time; "
                         "fps30 (v1): ffmpeg fps=30 resampling, frame i assumed at i/30 s")
    args = ap.parse_args()
    t_start = time.time()

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.out, "clips"), exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    print("free disk (GB):", shutil.disk_usage(args.work).free / 1e9, "| device:", device)

    # ---- data: a plain folder (preferred) or the original zip
    zf = None
    if args.video_dir:
        if args.video_dir == "auto":
            args.video_dir = GH.find_video_dir()
        videos, times = index_dir(args.video_dir)
        src = "folder"
    else:
        zip_path = args.zip_path or os.path.join(args.work, "vis-data.zip")
        if not args.zip_path:
            download(args.zip_url, zip_path)
        zf = zipfile.ZipFile(zip_path)
        videos, times = index_names(zf.namelist())
        src = "zip"
    print(f"{src}: {len(videos)} videos, {len(times)} annotation files")

    def get_file(name: str) -> tuple[str, bool]:
        """Local path of a video/annotation, and whether it is a temporary extract."""
        if zf is None:
            return name, False
        return zf.extract(name, args.work), True

    clips = []
    for split in args.splits:
        clips += [(c, split) for c, _ in GH.read_split(GH.DEFAULT_LIST_DIR, split)]
    if args.limit:
        clips = clips[: args.limit]
    native = args.timing == "native"
    todo = [(c, s) for c, s in clips
            if needed_streams(os.path.join(args.out, "clips", f"{c}.npz"), args.streams, native)]
    recs = {GH.recording_of(c) for c, _ in clips}
    print(f"{len(clips)} clips listed, {len(todo)} still to do | recordings found: "
          f"{len(recs & set(videos))}/{len(recs)} videos, {len(recs & set(times))}/{len(recs)} hit-label files")

    # ---- models (only those needed)
    ext = {}
    if "dino" in args.streams:
        from foleyscore.features.extractors import DinoExtractor
        ext["dino"] = DinoExtractor(device)
    if "sync" in args.streams:
        from foleyscore.features.extractors import SYNC_MD5, SYNC_URL, SyncExtractor
        if not os.path.exists(args.sync_ckpt):
            download(SYNC_URL, args.sync_ckpt)
        assert md5(args.sync_ckpt) == SYNC_MD5, "synchformer checkpoint md5 mismatch"
        ext["sync"] = SyncExtractor(device, args.sync_ckpt)
    if "clip" in args.streams:
        from foleyscore.features.extractors import ClipExtractor
        ext["clip"] = ClipExtractor(device)

    # ---- process recording by recording (extract each video from the zip once)
    by_rec = {}
    for c, s in todo:
        by_rec.setdefault(GH.recording_of(c), []).append(c)
    n_done, missing, failed = 0, [], []
    for rec, cids in sorted(by_rec.items()):
        if (time.time() - t_start) / 3600 > args.time_budget_h:
            print("time budget reached; re-run to continue")
            break
        if rec not in videos:
            missing.append(rec)
            continue
        try:
            vpath, is_tmp = get_file(videos[rec])
            rows = GH.parse_times(get_file(times[rec])[0]) if rec in times else []
        except Exception as e:                      # unreadable recording: log it, keep going
            failed += [(c, f"recording: {type(e).__name__}: {e}") for c in cids]
            print(f"[skip] {rec}: {type(e).__name__}: {e}", flush=True)
            continue
        for cid in cids:
            try:
                k = GH.clip_index(cid)
                out_path = os.path.join(args.out, "clips", f"{cid}.npz")
                need = needed_streams(out_path, args.streams, native)
                data = load_partial(out_path, native)
                if native:
                    frames, vid_t, n_real = GH.read_clip_frames_native(vpath, k * 10, 10, max_h=args.max_height)
                    data.update(vid_t=vid_t.astype(np.float32), n_vid=np.int32(n_real), data_version=np.int32(2))
                else:
                    frames = GH.read_clip_frames(vpath, k * 10, 10, fps=30, max_h=args.max_height)
                    vid_t, n_real = None, len(frames)
                if "rms_cls" not in data:
                    wav = GH.read_clip_audio(vpath, k * 10, 10, sr=16000)
                    n = 10 * 16000                  # exactly 10 s, so every file has the same shapes
                    wav = np.pad(wav[:n], (0, max(0, n - len(wav))))
                    tg = T.all_targets(wav, frame_t=vid_t)
                    ann = GH.clip_annotations(rows, k)
                    data.update({key: v for key, v in tg.items()})
                    data["gt_onsets"] = ann["onsets"]
                    data["text_prompt"] = np.array(ann["text_prompt"])
                    data["materials"] = np.array(" ".join(ann["materials"]))
                    data["actions"] = np.array(" ".join(ann["actions"]))
                for s in need:
                    if s == "fdiff":
                        from foleyscore.features.extractors import framediff_features
                        data[s] = framediff_features(frames).astype(np.float16)
                    elif s == "sync" and native:
                        tok, sync_t = ext[s](frames, times=vid_t, n_real=n_real)
                        data[s], data["sync_t"] = tok.astype(np.float16), sync_t.astype(np.float32)
                    else:
                        data[s] = ext[s](frames).astype(np.float16)
                tmp = out_path[:-4] + ".tmp.npz"       # write then rename: no half-written files
                np.savez_compressed(tmp, **data)
                os.replace(tmp, out_path)
            except Exception as e:                  # one bad clip must not stop a multi-hour job
                failed.append((cid, f"{type(e).__name__}: {e}"))
                print(f"[skip] {cid}: {type(e).__name__}: {e}", flush=True)
                continue
            n_done += 1
            if n_done % 50 == 0:
                el = (time.time() - t_start) / 60
                print(f"{n_done}/{len(todo)} clips | {el:.1f} min | {el / n_done * 60:.1f} s/clip", flush=True)
        if is_tmp:
            os.remove(vpath)
    n_files = len([f for f in os.listdir(os.path.join(args.out, "clips")) if f.endswith(".npz") and ".tmp" not in f])
    print(f"done {n_done} clips this run | {n_files} clip files in {args.out}/clips | "
          f"failed {len(failed)} | recordings missing: {missing[:10]}{'...' if len(missing) > 10 else ''}")
    for cid, err in failed[:20]:
        print("  failed:", cid, err)


if __name__ == "__main__":
    main()
