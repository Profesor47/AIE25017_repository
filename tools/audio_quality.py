"""Audio quality of generated clips (Jobs 5 and 6): FAD and CLAP, as in Video-Foley's paper.

FAD  fadtk "panns-wavegram-logmel" (the FAD of Video-Foley's paper): one 2048-d PANNs Wavegram-Logmel-CNN14
     embedding per clip (32 kHz input, int16 rounding as fadtk's load_wav), Frechet distance between the
     generated set and the real audio of the same clips. Real audio is read at 16 kHz like every
     generated clip, so both sets have the same bandwidth. With 240 clips FAD-inf (fadtk --inf, needs
     >= 500) is not defined; plain FAD on identical clip sets is compared, with a recording bootstrap.
CLAP Video-Foley's evaluate_v2s: AudioLDM's CLAP (HTSAT-base, music_speech_audioset_epoch_15_esc_89.98.pt),
     16 kHz input cropped/padded to 10.24 s, cosine similarity of the generated clip with
       CLAP-A  the real audio of the clip (their default)
       CLAP-T  the clip's label prompt (their --text mode; Video-Foley's prompt for every condition).
     One fix: their CLAP wrapper replaces 10 % of embeddings at random with the empty-text embedding
     (unconditional_prob=0.1, also at evaluation); here unconditional_prob=0.

    python tools/audio_quality.py results/job5/gen results/job6/gen [--out results/quality]
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF
from scipy import linalg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
from analyze_job5 import read_audio  # noqa: E402
from foleyscore.data.greatest_hits import recording_of  # noqa: E402

SR = 16000
CN_DIR = os.path.join(ROOT, "external", "video-foley", "RMS_ControlNet_Inference")
ORDER = ("gt", "full", "ours", "rewas", "vf", "mmaudio", "mmaudio_notext")


def gen_files(dirs):
    out = defaultdict(dict)
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*", "*.wav")):
            cond = os.path.basename(os.path.dirname(f))
            if not cond.startswith("edit_"):
                out[cond][os.path.basename(f)[:-4]] = f
    return out


def load16(path):
    x, sr = sf.read(path, dtype="float32")
    x = x.reshape(len(x), -1).mean(1) if x.ndim > 1 else x
    if sr != SR:
        x = AF.resample(torch.from_numpy(x), sr, SR).numpy()
    return x


def fix_len(x, n):
    return np.pad(x, (0, max(0, n - len(x))))[:n].astype(np.float32)


class Panns:
    def __init__(self, ckpt, device):
        from foleyscore.eval import panns_wlc14
        self.m, self.dev = panns_wlc14.load(ckpt, device), device

    def __call__(self, wavs16):
        x = torch.from_numpy(np.stack([fix_len(w, 10 * SR) for w in wavs16]))
        x = AF.resample(x, SR, 32000)
        x = torch.round(x.clamp(-1, 32767 / 32768) * 32768) / 32768        # fadtk reads int16 files
        return self.m(x.to(self.dev))["embedding"].cpu().numpy().astype(np.float64)


class Clap:
    def __init__(self, ckpt, device):
        for p in (CN_DIR, os.path.join(CN_DIR, "AudioLDMControlNetInfer", "Model", "AudioLdm")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from AudioLDMControlNetInfer.Model.AudioLdm.audioldm_train.conditional_models import \
            CLAPAudioEmbeddingClassifierFreev2
        c = CLAPAudioEmbeddingClassifierFreev2(pretrained_path=ckpt, sampling_rate=SR, embed_mode="audio",
                                               amodel="HTSAT-base", unconditional_prob=0.0)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        if next(iter(sd)).startswith("module"):
            sd = {k[7:]: v for k, v in sd.items()}
        # as their load_pretrained_clap (strict); newer transformers no longer store RoBERTa's fixed
        # position_ids buffer (0..513), so that one key is dropped after checking it is the plain range
        pid = sd.pop("text_branch.embeddings.position_ids", None)
        if pid is not None:
            assert torch.equal(pid.reshape(-1).long(), torch.arange(pid.numel())), "unexpected position_ids"
        c.model.load_state_dict(sd)
        c.model.eval()
        self.c, self.dev = c.to(device).eval(), device
        self.c.device = device

    @torch.no_grad()
    def audio(self, wavs16):
        self.c.embed_mode = "audio"
        x = torch.from_numpy(np.stack([fix_len(w, int(SR * 10.24)) for w in wavs16])).to(self.dev)
        return self.c(x.unsqueeze(1))[:, 0].cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def text(self, prompts):
        self.c.embed_mode = "text"
        return self.c(list(prompts))[:, 0].cpu().numpy().astype(np.float64)


def frechet_scipy(a, b):
    """Reference formula (as fadtk / pytorch-fid): |mu1-mu2|^2 + tr(S1 + S2 - 2 sqrtm(S1 S2))."""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean.real))


def frechet(a, b):
    """Same value, exact and fast when clips < dims: with S1 = A'A/(n1-1), S2 = B'B/(n2-1) (A, B centred),
    the non-zero eigenvalues of S1 S2 are the squared singular values of A B' / sqrt((n1-1)(n2-1)),
    so tr sqrtm(S1 S2) = sum of those singular values (an n1 x n2 problem instead of d x d)."""
    A, B = a - a.mean(0), b - b.mean(0)
    n1, n2 = len(a) - 1, len(b) - 1
    tr_sqrt = np.linalg.svd(A @ B.T, compute_uv=False).sum() / np.sqrt(n1 * n2)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + (A ** 2).sum() / n1 + (B ** 2).sum() / n2 - 2 * tr_sqrt)


def cos(a, b):
    return np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)


def embed_all(fn, items, batch, label):
    out = []
    for i in range(0, len(items), batch):
        out.append(fn(items[i:i + batch]))
        print(f"  {label}: {min(i + batch, len(items))}/{len(items)}", end="\r", flush=True)
    print()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gen_dirs", nargs="+")
    ap.add_argument("--items", default=os.path.join(ROOT, "kaggle", "job5_items.npz"), help="for the prompts")
    ap.add_argument("--video_dir", default=os.path.join(ROOT, "Dataset/dataset-20gb/vis-data-256"))
    ap.add_argument("--panns", default=os.path.join(ROOT, ".cache/eval/Wavegram_Logmel_Cnn14_mAP=0.439.pth"))
    ap.add_argument("--clap", default=os.path.join(ROOT, ".cache/eval/music_speech_audioset_epoch_15_esc_89.98.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/quality"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--boot_fad", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="first N common clips (testing)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files = gen_files(a.gen_dirs)
    conds = [c for c in ORDER if c in files] + sorted(c for c in files if c not in ORDER)
    clips = sorted(set.intersection(*(set(files[c]) for c in conds)))[:a.limit]
    recs = [recording_of(c) for c in clips]
    z = np.load(a.items)
    prompt = {str(c): str(p) for c, p, k in zip(z["clip"], z["prompt"], z["cond"]) if str(k) == "gt"}
    print(f"{len(clips)} clips ({len(set(recs))} recordings) in all of {conds}")

    cache = os.path.join(a.out, "embeddings.npz")
    emb = dict(np.load(cache)) if os.path.exists(cache) else {}
    need = [c for c in ["real"] + conds if f"panns/{c}" not in emb or len(emb[f"panns/{c}"]) != len(clips)
            or list(emb.get(f"clips/{c}", [])) != clips]
    if need:
        panns, clap = Panns(a.panns, a.device), Clap(a.clap, a.device)
        if "text" not in emb or len(emb["text"]) != len(clips):
            emb["text"] = embed_all(clap.text, [prompt[c] for c in clips], a.batch, "CLAP text")
        for c in need:
            wavs = [read_audio(a.video_dir, cid) for cid in clips] if c == "real" else [load16(files[c][cid]) for cid in clips]
            emb[f"panns/{c}"] = embed_all(panns, wavs, a.batch, f"PANNs {c}")
            emb[f"clap/{c}"] = embed_all(clap.audio, wavs, a.batch, f"CLAP {c}")
            emb[f"clips/{c}"] = np.array(clips)
            np.savez(cache, **emb)

    clap_a = {c: cos(emb[f"clap/{c}"], emb["clap/real"]) for c in conds}
    clap_t = {c: cos(emb[f"clap/{c}"], emb["text"]) for c in conds + ["real"]}
    by_rec = defaultdict(list)
    for i, r in enumerate(recs):
        by_rec[r].append(i)
    keys = sorted(by_rec)
    rng = np.random.default_rng(0)
    draws = [np.concatenate([by_rec[r] for r in rng.choice(keys, len(keys))]) for _ in range(max(a.boot, a.boot_fad))]

    res = {"clips": len(clips), "recordings": len(keys), "conditions": {}}
    fad_draws = {}
    for c in conds:
        fad = frechet(emb[f"panns/{c}"], emb["panns/real"])
        fd = np.array([frechet(emb[f"panns/{c}"][d], emb["panns/real"][d]) for d in draws[:a.boot_fad]])
        fad_draws[c] = fd
        res["conditions"][c] = {"FAD": fad, "FAD 95% CI": [float(np.percentile(fd, 2.5)), float(np.percentile(fd, 97.5))],
                                "CLAP-A": float(clap_a[c].mean()), "CLAP-T": float(clap_t[c].mean())}
        print(f"{c:15s} FAD {fad:7.2f} | CLAP-A {clap_a[c].mean():.4f} | CLAP-T {clap_t[c].mean():.4f}")
    res["real CLAP-T"] = float(clap_t["real"].mean())

    main_c = "full" if "full" in conds else "ours"
    res["paired"] = {}
    for b in conds:
        if b == main_c or b == "gt":
            continue
        d_fad = fad_draws[main_c] - fad_draws[b]
        out = {"FAD": (res["conditions"][main_c]["FAD"] - res["conditions"][b]["FAD"],
                       float(np.percentile(d_fad, 2.5)), float(np.percentile(d_fad, 97.5)), float(np.mean(d_fad >= 0)))}
        for name, s in (("CLAP-A", clap_a), ("CLAP-T", clap_t)):
            diff = s[main_c] - s[b]
            dd = np.array([diff[d].mean() for d in draws[:a.boot]])
            out[name] = (float(diff.mean()), float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5)), float(np.mean(dd <= 0)))
        res["paired"][f"{main_c}-{b}"] = out

    lines = [f"# Audio quality of generated clips\n\n{len(clips)} test clips ({len(keys)} recordings), identical "
             "for every condition. FAD: PANNs Wavegram-Logmel (fadtk panns-wavegram-logmel) vs the real audio of "
             "the same clips (lower is better). CLAP-A: similarity to the real audio; CLAP-T: to the label prompt "
             f"(higher is better; real audio CLAP-T = {res['real CLAP-T']:.4f}).\n",
             "| condition | FAD | FAD 95% CI | CLAP-A | CLAP-T |", "|---|---|---|---|---|"]
    for c, s in res["conditions"].items():
        lo, hi = s["FAD 95% CI"]
        lines.append(f"| {c} | {s['FAD']:.2f} | [{lo:.2f}, {hi:.2f}] | {s['CLAP-A']:.4f} | {s['CLAP-T']:.4f} |")
    for k, out in res["paired"].items():
        lines += [f"\n## {k} (paired recording bootstrap; one-sided p that {main_c} is not better)\n",
                  "| metric | difference | 95% CI | p |", "|---|---|---|---|"]
        for m, (d, lo, hi, p) in out.items():
            lines.append(f"| {m} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {p:.3f} |")
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(lines))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
