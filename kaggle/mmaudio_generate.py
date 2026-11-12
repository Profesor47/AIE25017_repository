"""Job 6b: MMAudio (Cheng et al., CVPR 2025) on the 240 Greatest Hits test clips of Job 5.

MMAudio generates sound straight from the silent video (no loudness curve). Settings follow its demo.py
(Euler flow matching, 25 steps, CFG 4.5, empty negative prompt); duration 10 s, the clip length.
Two conditions, same seed per clip as Job 5:
  mmaudio         video + a clean label prompt ("A person hitting metal, then ... with a wooden drumstick.")
  mmaudio_notext  video only
Each clip is cut from the recording with ffmpeg (video stream only, re-encoded so the cut is
frame-exact), so MMAudio never sees the real audio. Output is resampled to 16 kHz (the rate of
Video-Foley's generator and of all our scoring) and scaled to peak 0.8, the post-processing
Video-Foley's generator applies to every output; the raw peak is logged in peaks.csv.

    python kaggle/mmaudio_generate.py --video_dir <dir with *_denoised.mp4> --out /kaggle/working/gen \
        --weights /kaggle/working/mmaudio_weights --shard 0/2
Output: <out>/<cond>/<clip>.wav. Existing files are skipped (resume).
"""
import argparse
import dataclasses
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MM = os.path.join(ROOT, "external", "MMAudio")
SR_OUT, PEAK = 16000, 0.8
CONDS = ("mmaudio", "mmaudio_notext")


def ffmpeg_exe():
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def cut_video(src, start, dur, dst):
    """Video stream only, frame-exact cut (re-encode), same start as the audio our scoring reads."""
    cmd = [ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", src,
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", dst]
    subprocess.run(cmd, check=True)


def model_config(variant, weights):
    sys.path.insert(0, MM)
    from mmaudio.eval_utils import all_model_cfg
    cfg = all_model_cfg[variant]
    w = Path(weights)
    cfg = dataclasses.replace(
        cfg, model_path=w / "weights" / cfg.model_path.name, vae_path=w / "ext_weights" / cfg.vae_path.name,
        bigvgan_16k_path=None if cfg.bigvgan_16k_path is None else w / "ext_weights" / cfg.bigvgan_16k_path.name,
        synchformer_ckpt=w / "ext_weights" / cfg.synchformer_ckpt.name)
    cfg.download_if_needed()
    return cfg


class Generator:
    def __init__(self, cfg, device, dtype, steps, cfg_strength):
        from mmaudio.model.flow_matching import FlowMatching
        from mmaudio.model.networks import get_my_mmaudio
        from mmaudio.model.utils.features_utils import FeaturesUtils
        self.cfg, self.device, self.cfg_strength = cfg, device, cfg_strength
        self.net = get_my_mmaudio(cfg.model_name).to(device, dtype).eval()
        self.net.load_weights(torch.load(cfg.model_path, map_location=device, weights_only=True))
        self.fm = FlowMatching(min_sigma=0, inference_mode="euler", num_steps=steps)
        self.fu = FeaturesUtils(tod_vae_ckpt=cfg.vae_path, synchformer_ckpt=cfg.synchformer_ckpt,
                                enable_conditions=True, mode=cfg.mode, bigvgan_vocoder_ckpt=cfg.bigvgan_16k_path,
                                need_vae_encoder=False).to(device, dtype).eval()
        self.rng = torch.Generator(device=device)
        self.duration = None

    def set_duration(self, d):
        if d != self.duration:
            sc = self.cfg.seq_cfg
            sc.duration = d
            self.net.update_seq_lengths(sc.latent_seq_len, sc.clip_seq_len, sc.sync_seq_len)
            self.duration = d

    @torch.inference_mode()
    def __call__(self, video_path, duration, prompt, seed):
        from mmaudio.eval_utils import generate, load_video
        info = load_video(video_path, duration, load_all_frames=False)
        self.set_duration(info.duration_sec)
        self.rng.manual_seed(int(seed))
        # no prompt = empty string, as MMAudio's demo.py (prompt and negative prompt default to '')
        audio = generate(info.clip_frames.unsqueeze(0), info.sync_frames.unsqueeze(0),
                         [prompt or ""], negative_text=[""],
                         feature_utils=self.fu, net=self.net, fm=self.fm, rng=self.rng,
                         cfg_strength=self.cfg_strength)
        return audio.float().cpu()[0], self.cfg.seq_cfg.sampling_rate, info.duration_sec


def to_output(audio, sr, n_out):
    """Mono, resampled to 16 kHz, padded/trimmed to n_out samples, peak 0.8 (as Video-Foley's generator)."""
    import torchaudio.functional as AF
    x = audio.reshape(-1, audio.shape[-1]).mean(0)
    x = AF.resample(x, sr, SR_OUT).numpy().astype(np.float32)
    x = np.pad(x, (0, max(0, n_out - len(x))))[:n_out]
    peak = float(np.abs(x).max())
    return (x * (PEAK / peak) if peak > 0 else x), peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=os.path.join(ROOT, "kaggle", "job6_mmaudio.npz"))
    ap.add_argument("--video_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", required=True, help="writable dir for MMAudio weights (downloaded if missing)")
    ap.add_argument("--variant", default="large_44k_v2")
    ap.add_argument("--conds", nargs="*", default=list(CONDS))
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--cfg_strength", type=float, default=4.5)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--dtype", default="fp32", choices=("fp32", "fp16", "bf16"))
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--time_budget_h", type=float, default=11.0)
    a = ap.parse_args()

    import soundfile as sf
    z = np.load(a.items)
    g, n = (int(x) for x in a.shard.split("/"))
    clips = [(str(c), int(s), str(p), float(t)) for c, s, p, t in zip(z["clip"], z["seed"], z["prompt"], z["start_s"])]
    mine = sorted(clips)[g::n]
    todo = [(c, s, p, t, cond) for c, s, p, t in mine for cond in a.conds
            if not os.path.exists(os.path.join(a.out, cond, c + ".wav"))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"shard {g}/{n}: {len(todo)} to generate", flush=True)
    if not todo:
        return
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[a.dtype]
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    gen = Generator(model_config(a.variant, a.weights), dev, dtype, a.steps, a.cfg_strength)
    print(f"MMAudio {a.variant} loaded on {dev} ({a.dtype}), {a.steps} steps, cfg {a.cfg_strength}", flush=True)
    n_out = int(round(10.24 * SR_OUT))            # same length as Video-Foley's generator output
    os.makedirs(a.out, exist_ok=True)
    peaks = open(os.path.join(a.out, f"peaks_{g}.csv"), "a")
    tmp = tempfile.mkdtemp()
    t0, cut = time.time(), {}
    for k, (cid, seed, prompt, start, cond) in enumerate(todo):
        if time.time() - t0 > a.time_budget_h * 3600:
            print("time budget reached", flush=True)
            break
        rec = cid.rsplit("_", 1)[0]
        if cid not in cut:
            for f in cut.values():
                os.remove(f)
            cut = {cid: os.path.join(tmp, cid + ".mp4")}
            cut_video(os.path.join(a.video_dir, rec + "_denoised.mp4"), start, a.duration, cut[cid])
        audio, sr, dur = gen(cut[cid], a.duration, prompt if cond == "mmaudio" else None, seed)
        wav, peak = to_output(audio, sr, n_out)
        path = os.path.join(a.out, cond, cid + ".wav")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sf.write(path + ".tmp.wav", wav, SR_OUT)
        os.replace(path + ".tmp.wav", path)
        peaks.write(f"{cond},{cid},{peak:.5f},{dur:.3f}\n")
        peaks.flush()
        el = time.time() - t0
        print(f"shard {g}/{n}: {k + 1}/{len(todo)} {cond}/{cid} | {dur:.2f} s video | {el / 60:.1f} min | "
              f"{el / (k + 1):.1f} s/item", flush=True)
    print(f"shard {g}/{n}: done", flush=True)


if __name__ == "__main__":
    main()
