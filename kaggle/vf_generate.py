"""Job 5: generate audio with Video-Foley's RMS-ControlNet (Stage 2) from different loudness curves.

Faithful to Video-Foley's infer.py: class sequence -> RMS.undiscretize_rms (their µ-law bins,
ignore_min) -> interpolate_rms_for_rms2sound (nearest, zero pad to 10.24 s) ->
AudioLDMControlNet.generate(text_prompt=..., rms=...) with their settings (DDIM 200 steps,
guidance 3.5). One change: the model is built without its training-only loss module
(LPIPS + discriminator, which would download VGG weights); inference never uses it, and every
other weight is loaded strictly from ControlNetstep300000.pth.

    python kaggle/vf_generate.py --items kaggle/job5_items.npz --ckpt <dir with ControlNetstep300000.pth> \
        --out /kaggle/working/gen --shard 0/2
Output: <out>/<cond>/<clip>.wav (16 kHz, 10.24 s). Existing files are skipped (resume).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CN_DIR = os.path.join(ROOT, "external", "video-foley", "RMS_ControlNet_Inference")
SR, AUDIO_SEC, LDM_SAMPLES, FRAME_LEN, HOP_LEN = 16000, 10, int(16000 * 10.24), 1024, 160
RMS_MU, RMS_BINS, RMS_MIN = 63, 64, 0.01          # Video2RMS opts.yml


BPE = os.path.join(CN_DIR, "AudioLDMControlNetInfer", "Model", "AudioLdm", "audioldm_train", "modules",
                   "clap", "open_clip", "bpe_simple_vocab_16e6.txt.gz")


def restore_bpe():
    """Kaggle's dataset upload unpacks .gz files, so the CLAP tokenizer's vocabulary may arrive as
    a plain .txt (or a folder of that name). Rebuild the .gz the tokenizer expects."""
    import gzip
    import shutil
    if os.path.isfile(BPE):
        return
    if os.path.isdir(BPE):                       # unpacked into a folder named like the archive
        inner = [os.path.join(dp, f) for dp, _, fs in os.walk(BPE) for f in fs]
        tmp = BPE + ".unpacked"
        shutil.move(BPE, tmp)
        src = inner[0].replace(BPE, tmp, 1) if inner else None
    else:
        src = next((p for p in (BPE + ".bin", BPE[:-3]) if os.path.isfile(p)), None)
    assert src, f"CLAP vocabulary missing: {BPE}"
    if src.endswith(".bin"):                     # our untouched copy of the .gz
        shutil.copyfile(src, BPE)
    else:
        with open(src, "rb") as fi, gzip.open(BPE, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    print("restored", BPE, "from", src, flush=True)


def _paths():
    restore_bpe()
    for p in (CN_DIR, os.path.join(CN_DIR, "AudioLDMControlNetInfer", "Model", "AudioLdm")):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_generator(ckpt_path, device):
    """AudioLDMControlNet.get_model + pretrained_load, minus the training loss."""
    _paths()
    import yaml
    from AudioLDMControlNetInfer.Model.ControlNet.LatentDiffusionControlRMS import LatentDiffusionControlRMS
    cfg_dir = os.path.join(CN_DIR, "AudioLDMControlNetInfer", "Config")
    configs = yaml.load(open(os.path.join(cfg_dir, "audioldm_original.yaml")), Loader=yaml.FullLoader)
    fs = configs["model"]["params"]["first_stage_config"]["params"]
    fs["reload_from_ckpt"] = None
    fs["vocoder_path"] = os.path.join(cfg_dir, "hifigan_16k_64bins")
    fs["lossconfig"] = {"target": "torch.nn.Identity", "params": {}}
    if "precision" in configs:
        torch.set_float32_matmul_precision(configs["precision"])
    args = configs["model"]["params"]
    args["unet_config"]["target"] = "AudioLDMControlNetInfer.Model.ControlNet.UNetWControlNetRMS.UNetWControlNetRMS"
    model = LatentDiffusionControlRMS(**args)
    sd = torch.load(ckpt_path, map_location="cpu")
    sd = {k: v for k, v in sd.items() if not k.startswith("first_stage_model.loss.")}
    own = model.state_dict()
    missing = [k for k in own if k not in sd]
    for k in missing:                       # same as their pretrained_load: keep init for absent keys
        sd[k] = own[k]
    model.load_state_dict(sd, strict=True)
    print(f"generator loaded; {len(missing)} weights not in the checkpoint kept at init"
          + (f" (e.g. {missing[:3]})" if missing else ""), flush=True)
    return model.to(device).eval()


def mu_bins():
    """Video-Foley RMS.get_mu_bins (rms_mu 63, 64 bins, rms_min 0.01)."""
    mu = torch.tensor(float(RMS_MU))
    lo = torch.log(1 + mu * RMS_MIN) / torch.log(1 + mu)
    y = torch.linspace(float(lo), 1, steps=RMS_BINS)
    return torch.sign(y) * ((1 + mu) ** torch.abs(y) - 1) / mu


def rms_condition(cls):
    """Their undiscretize_rms(ignore_min) + interpolate_rms_for_rms2sound -> (1, 1024)."""
    import librosa
    bins = mu_bins()
    bins[0] = 0.0
    rms = bins[torch.as_tensor(np.asarray(cls), dtype=torch.long)].float().unsqueeze(0)    # (1, 1250)

    def n_frames(n_samples):
        pad = int((FRAME_LEN - HOP_LEN) / 2)
        x = np.pad(np.zeros(n_samples), (pad, pad), mode="reflect")
        return int(librosa.feature.rms(y=x, frame_length=FRAME_LEN, hop_length=HOP_LEN, center=False).shape[1])

    target, ldm = n_frames(AUDIO_SEC * SR), n_frames(LDM_SAMPLES)
    r = torch.nn.functional.interpolate(rms.unsqueeze(0).unsqueeze(0), size=(1, target), mode="nearest")
    r = r.squeeze(0).squeeze(0)
    return torch.nn.functional.pad(r, (0, ldm - target))


@torch.no_grad()
def generate(model, prompt, cls, seed, device, steps=200, guidance=3.5):
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    rms = rms_condition(cls)
    wav = model.generate_sample(
        [{"waveform": None, "text": [prompt], "control_net_condition": rms.unsqueeze(1).unsqueeze(-1).to(device).float()}],
        unconditional_guidance_scale=guidance, ddim_steps=steps, clap_embed_mode="text")[0]
    return np.asarray(wav, np.float32).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default=os.path.join(ROOT, "kaggle", "job5_items.npz"))
    ap.add_argument("--ckpt", required=True, help="dir with ControlNetstep300000.pth, or the file")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", nargs="*", default=None, help="conditions to run (default all)")
    ap.add_argument("--time_budget_h", type=float, default=11.0)
    a = ap.parse_args()

    import soundfile as sf
    z = np.load(a.items)
    g, n = (int(x) for x in a.shard.split("/"))
    order = [i for i in range(len(z["name"])) if a.only is None or str(z["cond"][i]) in a.only]
    # clip-major order so that every condition of a clip is finished together (paired results early)
    order = sorted(order, key=lambda i: (str(z["clip"][i]), str(z["cond"][i])))
    clips = sorted({str(z["clip"][i]) for i in order})
    mine = set(clips[g::n])
    todo = [i for i in order if str(z["clip"][i]) in mine
            and not os.path.exists(os.path.join(a.out, str(z["name"][i]) + ".wav"))]
    if a.limit:
        todo = todo[:a.limit]
    print(f"shard {g}/{n}: {len(todo)} to generate", flush=True)
    if not todo:
        return
    ck = a.ckpt if a.ckpt.endswith(".pth") else os.path.join(a.ckpt, "ControlNetstep300000.pth")
    dev = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = build_generator(ck, dev)
    t0 = time.time()
    for k, i in enumerate(todo):
        if time.time() - t0 > a.time_budget_h * 3600:
            print("time budget reached", flush=True)
            break
        path = os.path.join(a.out, str(z["name"][i]) + ".wav")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        wav = generate(model, str(z["prompt"][i]), z["cls"][i], int(z["seed"][i]), dev, steps=a.steps)
        sf.write(path + ".tmp.wav", wav, SR)
        os.replace(path + ".tmp.wav", path)
        el = time.time() - t0
        print(f"shard {g}/{n}: {k + 1}/{len(todo)} {z['name'][i]} | {el / 60:.1f} min | {el / (k + 1):.1f} s/item", flush=True)
    print(f"shard {g}/{n}: done", flush=True)


if __name__ == "__main__":
    main()
