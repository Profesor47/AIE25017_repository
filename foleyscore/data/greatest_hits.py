"""Greatest Hits: Video-Foley's split, human hit annotations, clip cutting.

Clip id "<recording>_<k>" = seconds [10k, 10k+10) of recording <recording>.
Split lists come from external/video-foley/filelists/GreatestHits/<material>_{train,test}.txt.
Annotation file "<recording>_times.txt": lines "time material action reaction".
"""
from __future__ import annotations

import glob
import os
import random
import subprocess
from collections import defaultdict

import numpy as np

DEFAULT_LIST_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "external", "video-foley",
                                "filelists", "GreatestHits")
CLIP_SEC = 10


def read_split(list_dir: str = DEFAULT_LIST_DIR, split: str = "train") -> list[tuple[str, str]]:
    """[(clip_id, material_list_name), ...] sorted, for split in {train, test}."""
    out = []
    for f in sorted(glob.glob(os.path.join(list_dir, f"*_{split}.txt"))):
        mat = os.path.basename(f)[: -len(f"_{split}.txt")]
        with open(f, encoding="utf-8") as fh:
            out += [(ln.strip(), mat) for ln in fh if ln.strip()]
    return sorted(set(out))


def recording_of(clip_id: str) -> str:
    return clip_id.rsplit("_", 1)[0]


def clip_index(clip_id: str) -> int:
    return int(clip_id.rsplit("_", 1)[1])


def train_val_split(train_ids: list[str], val_frac: float = 0.1, seed: int = 0) -> tuple[list[str], list[str]]:
    """Hold out whole recordings (no leakage between neighbouring clips)."""
    recs = sorted({recording_of(c) for c in train_ids})
    rng = random.Random(seed)
    rng.shuffle(recs)
    n_val = max(1, int(round(val_frac * len(recs))))
    val_recs = set(recs[:n_val])
    tr = [c for c in train_ids if recording_of(c) not in val_recs]
    va = [c for c in train_ids if recording_of(c) in val_recs]
    return tr, va


def parse_times(path: str) -> list[tuple[float, str, str, str]]:
    rows = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            parts = ln.strip().split()
            if not parts:
                continue
            try:
                t = float(parts[0])
            except ValueError:
                continue
            mat, act, rea = (parts[1:4] + ["None"] * 3)[:3]
            rows.append((t, mat, act, rea))
    return rows


def clip_annotations(rows, k: int, clip_sec: int = CLIP_SEC) -> dict:
    """Hits inside clip k: relative onset times + labels + Video-Foley's text prompt."""
    t0, t1 = k * clip_sec, (k + 1) * clip_sec
    sel = [(t - t0, m, a, r) for (t, m, a, r) in rows if t0 <= t < t1]
    prompts = []
    for _, m, a, _ in sel:
        if m in (None, "None") or a in (None, "None"):
            continue
        prompts.append(f"a person {a} {m} with a wooden stick.")
    text = " After that, ".join(prompts) if prompts else "a person hit something with a wooden stick."
    text = text[0].upper() + text[1:]
    return {
        "onsets": np.array([s[0] for s in sel], np.float32),
        "materials": [s[1] for s in sel],
        "actions": [s[2] for s in sel],
        "text_prompt": text,
    }


# ------------------------------------------------------------------ cutting

def ffprobe_duration(path: str) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                          "default=noprint_wrappers=1:nokey=1", path], capture_output=True, text=True)
    return float(out.stdout.strip())


def read_clip_audio(path: str, start: float, dur: float = CLIP_SEC, sr: int = 16000) -> np.ndarray:
    """Mono float32 audio of [start, start+dur) resampled to sr (ffmpeg)."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path,
           "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def read_clip_frames(path: str, start: float, dur: float = CLIP_SEC, fps: int = 30,
                     size: tuple[int, int] | None = None, max_h: int | None = None) -> np.ndarray:
    """RGB uint8 frames (T, H, W, 3) of [start, start+dur) at a constant fps.

    max_h: downscale taller videos to this height (keeps aspect, even width), so the
    full-res Greatest Hits gives the same input as the 256-px release.
    """
    if size is None:
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True)
        first = probe.stdout.strip().splitlines()[0]
        w, h = (int(v) for v in first.split(",")[:2])
        if max_h and h > max_h:
            size = (int(round(w * max_h / h / 2)) * 2, max_h)
    if size:
        w, h = size
    vf = f"fps={fps}" + (f",scale={w}:{h}" if size else "")
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path,
           "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    n = int(round(dur * fps))
    if len(frames) < n:                                  # pad by repeating the last frame
        pad = np.repeat(frames[-1:], n - len(frames), axis=0) if len(frames) else np.zeros((n, h, w, 3), np.uint8)
        frames = np.concatenate([frames, pad])
    return frames[:n]


FFMPEG = os.environ.get("FFMPEG", "ffmpeg")
NATIVE_FPS = 30000 / 1001          # Greatest Hits videos are 29.97 fps (constant frame rate)
N_NATIVE = 300                     # frames stored per 10 s clip (299 or 300 real ones; padded)
_PASSTHRU = None


def _passthrough_args() -> list[str]:
    """ffmpeg >= 5.1 has -fps_mode; older builds (Kaggle's apt ffmpeg) only -vsync."""
    global _PASSTHRU
    if _PASSTHRU is None:
        h = subprocess.run([FFMPEG, "-hide_banner", "-h", "long"], capture_output=True, text=True).stdout
        _PASSTHRU = ["-fps_mode", "passthrough"] if "-fps_mode" in h else ["-vsync", "0"]
    return _PASSTHRU


def read_clip_frames_native(path: str, start: float, dur: float = CLIP_SEC, max_h: int | None = None,
                            n_out: int = N_NATIVE) -> tuple[np.ndarray, np.ndarray, int]:
    """Every decoded frame of [start, start+dur) once (no fps filter, so no repeated or
    dropped frames), with its presentation time relative to `start` from ffmpeg showinfo.

    Returns frames (n_out, H, W, 3) uint8, times (n_out,) float64 seconds, n_real.
    Missing frames at the end are padded with the last frame at extrapolated times."""
    import re
    probe = subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", probe)
    w, h = int(m.group(1)), int(m.group(2))
    vf = "showinfo"
    if max_h and h > max_h:
        w, h = int(round(w * max_h / h / 2)) * 2, max_h
        vf += f",scale={w}:{h}"
    cmd = [FFMPEG, "-v", "info", "-hide_banner", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", path, "-an",
           "-vf", vf, *_passthrough_args(), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    r = subprocess.run(cmd, capture_output=True, check=True)
    frames = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3)
    times = np.array([float(x) for x in re.findall(r"Parsed_showinfo_\d+.*?\bpts_time:(\S+)",
                                                   r.stderr.decode("utf-8", "ignore"))])
    if len(times) != len(frames) or len(frames) == 0:
        raise RuntimeError(f"{len(frames)} frames but {len(times)} timestamps for {path} @ {start}")
    keep = (times >= -1e-6) & (times < dur)
    frames, times = frames[keep], times[keep]
    n_real = min(len(frames), n_out)
    frames, times = frames[:n_out], times[:n_out]
    if n_real < n_out:
        k = n_out - n_real
        frames = np.concatenate([frames, np.repeat(frames[-1:], k, axis=0)])
        times = np.concatenate([times, times[-1] + np.arange(1, k + 1) / NATIVE_FPS])
    return frames, times, n_real


def pick_frames_at(times: np.ndarray, n_real: int, fps: float, dur: float = CLIP_SEC) -> np.ndarray:
    """Index of the real frame nearest to each k/fps (for models that need a fixed rate)."""
    tt = times[:n_real]
    q = np.arange(int(round(dur * fps))) / fps
    j = np.clip(np.searchsorted(tt, q), 1, len(tt) - 1)
    j = np.where(np.abs(tt[j - 1] - q) <= np.abs(tt[j] - q), j - 1, j)
    return j


def sample_fps(frames: np.ndarray, src_fps: float, dst_fps: float, dur: float = CLIP_SEC) -> np.ndarray:
    """Nearest-frame resampling of a constant-fps clip (e.g. 30 -> 25 or 8 fps)."""
    n = int(round(dur * dst_fps))
    idx = np.clip(np.round(np.arange(n) * src_fps / dst_fps).astype(int), 0, len(frames) - 1)
    return frames[idx]


def group_by_recording(clip_ids) -> dict[str, list[int]]:
    g = defaultdict(list)
    for c in clip_ids:
        g[recording_of(c)].append(clip_index(c))
    return {k: sorted(v) for k, v in g.items()}


def find_video_dir(root: str = "/kaggle/input") -> str:
    """Folder with the most <rec>_denoised.mp4; on a tie the smallest one (the 256-px release)."""
    stats = {}
    for dp, _, fs in os.walk(root, followlinks=True):
        vids = [f for f in fs if f.endswith("_denoised.mp4")]
        if vids:
            stats[dp] = (len(vids), sum(os.path.getsize(os.path.join(dp, f)) for f in vids))
    if not stats:
        raise FileNotFoundError(f"no *_denoised.mp4 under {root}: attach the Greatest Hits dataset")
    for d, (n, b) in sorted(stats.items()):
        print(f"  {n:5d} videos {b / 1e9:6.1f} GB  {d}")
    best = min(stats, key=lambda d: (-stats[d][0], stats[d][1]))
    print("using", best)
    return best
