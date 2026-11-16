"""Helpers for the guide demo (notebooks/ImpactFormer_guide_demo.ipynb and tools/make_guide_page.py):
run a trained ImpactFormer on one real Greatest Hits clip on the CPU.

Two modes, chosen automatically:

* FINAL (preferred): the final ImpactFormer (v2_envformer_full_s0, Job 2b) with all three streams and true frame
  times, exactly as in the paper. Needs two files on this PC:
    models/envformer_final/best.pt                         (repository release v1.0 = Job 2b Kaggle output)
    .cache/mmaudio/ext_weights/synchformer_state_dict.pth  (MMAudio release v0.1, MD5 5b2f5594…)
* JOB2 (fallback): the Job 2 ImpactFormer checkpoint already on this PC (first data version, 30 fps frames), run with
  DINOv2 + frame difference only. Weaker; used only when the final files are missing.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "external", "MMAudio"))


def ffmpeg():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


os.environ.setdefault("FFMPEG", ffmpeg())          # used by foleyscore.data.greatest_hits
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from foleyscore.data import greatest_hits as GH  # noqa: E402
from foleyscore.engine import build_model  # noqa: E402

GH.FFMPEG = ffmpeg()      # also when greatest_hits was imported before this module set the environment variable

VIDEO_DIR = os.path.join(ROOT, "Dataset", "dataset-20gb", "vis-data-256")
RUN = os.path.join(ROOT, "results", "job2", "results", "runs", "envformer_full")             # Job 2 checkpoint
FINAL_CKPT = os.path.join(ROOT, "models", "envformer_final", "best.pt")
FINAL_CFG = os.path.join(ROOT, "configs", "envformer_final.yaml")   # = runs/v2_envformer_full_s0/config.yaml of Job 2b
SYNC_CKPT = os.path.join(ROOT, ".cache", "mmaudio", "ext_weights", "synchformer_state_dict.pth")
SYNC_MD5 = "5b2f5594b0730f70e41e549b7c94390c"


def _video(clip_id):
    rec, k = clip_id.rsplit("_", 1)
    return os.path.join(VIDEO_DIR, rec + "_denoised.mp4"), int(k)


def read_frames(clip_id: str, fps: int = 30, size=(456, 256)) -> np.ndarray:
    path, k = _video(clip_id)
    w, h = size
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{k * 10:.3f}", "-t", "10.000", "-i", path,
           "-vf", f"fps={fps},scale={w}:{h}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    n = 10 * fps
    if len(fr) < n:
        fr = np.concatenate([fr, np.repeat(fr[-1:], n - len(fr), 0)])
    return fr[:n]


def read_audio(clip_id: str, sr: int = 16000) -> np.ndarray:
    path, k = _video(clip_id)
    cmd = [ffmpeg(), "-v", "error", "-ss", f"{k * 10:.3f}", "-t", "10.000", "-i", path,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32).copy()


def labelled_hits(clip_id: str) -> tuple[np.ndarray, list[str]]:
    rec, k = clip_id.rsplit("_", 1)
    rows = GH.parse_times(os.path.join(VIDEO_DIR, rec + "_times.txt"))
    a = GH.clip_annotations(rows, int(k))
    return np.asarray(a["onsets"], float), list(a.get("materials", []))


# ------------------------------------------------------------------ modes

def _md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def final_available(check_md5: bool = False) -> bool:
    ok = os.path.exists(FINAL_CKPT) and os.path.exists(SYNC_CKPT) and os.path.exists(FINAL_CFG)
    return ok and (not check_md5 or _md5(SYNC_CKPT) == SYNC_MD5)


def load_model(kind: str | None = None):
    """Returns (model, cfg, epoch, kind). kind: 'final' if its files exist, else 'job2'."""
    kind = kind or ("final" if final_available() else "job2")
    ckpt, cfg_path = (FINAL_CKPT, FINAL_CFG) if kind == "final" else (os.path.join(RUN, "best.pt"),
                                                                       os.path.join(RUN, "config.yaml"))
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = yaml.safe_load(open(cfg_path))
    model = build_model(cfg)
    model.load_state_dict(ck["model"], strict=True)     # every weight must match the architecture
    return model.eval(), cfg, ck.get("epoch"), kind


def describe(kind: str) -> str:
    if kind == "final":
        return ("Final ImpactFormer (Job 2b, seed 0): all three streams (Synchformer, DINOv2, frame difference), "
                "every real frame with its true timestamp — the model behind the paper's numbers.")
    return ("Job 2 ImpactFormer checkpoint (first data version, frames resampled to 30 fps), run with DINOv2 + frame "
            "difference only because the Synchformer weights are not on this PC. Weaker than the final model.")


def live_features(clip_id: str, kind: str) -> tuple[dict, np.ndarray]:
    """Features exactly as the chosen model was trained on. Returns (feats with batch dim, frames for display)."""
    from foleyscore.features.extractors import DinoExtractor, framediff_features
    dev = torch.device("cpu")
    if kind == "final":
        path, k = _video(clip_id)
        frames, vid_t, n_real = GH.read_clip_frames_native(path, k * 10, 10, max_h=256)
        from foleyscore.features.extractors import SyncExtractor
        tok, sync_t = SyncExtractor(dev, SYNC_CKPT)(frames, times=vid_t, n_real=n_real)
        f = {"sync": tok, "dino": DinoExtractor(dev)(frames, batch=50), "fdiff": framediff_features(frames),
             "vid_t": vid_t, "sync_t": sync_t}
    else:
        frames = read_frames(clip_id)
        f = {"dino": DinoExtractor(dev)(frames, batch=50), "fdiff": framediff_features(frames)}
    return {k: torch.tensor(np.asarray(v, np.float32))[None] for k, v in f.items()}, frames


def features(frames: np.ndarray) -> dict:
    """Job 2 mode features from 30 fps frames (kept for compatibility)."""
    from foleyscore.features.extractors import DinoExtractor, framediff_features
    return {"dino": torch.tensor(DinoExtractor(torch.device("cpu"))(frames, batch=50))[None].float(),
            "fdiff": torch.tensor(framediff_features(frames))[None].float()}
