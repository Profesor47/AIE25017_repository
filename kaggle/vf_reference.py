"""Job 4: the released Video-Foley Video2RMS checkpoint, run through Video-Foley's OWN pipeline.

For every clip of the Greatest Hits test split (and our validation recordings, used only to
calibrate timing in tools/analyze_runs.py):
  1. cut the 10 s segment with Video-Foley's exact ffmpeg commands (preprocess/extract_audio_and_video.py:
     libx264 + aac 98k cut, 16 kHz mono wav, `-r 30` re-encode)
  2. RAFT optical flow + RGB frames at 344x256 (preprocess/extract_rgb_flow_raft.py functions)
  3. BN-Inception RGB and Flow features (preprocess/extract_feature.py), 1024 + 1024 per frame
  4. save <clip>.npz in our feature format: stream `tsn` (300, 2048) + every target/label key copied
     from the gh-feats-v2 clip file (same human labels and audio targets as our models)
Frames/flow JPEGs are deleted chunk by chunk to keep disk use small. Finished clips are skipped.

Then `score`:
  a. Video-Foley's own evaluate.py on their own cut audio (their metric code, both silence rules)
  b. our engine: preds_val.npz / preds_test.npz in runs/vf_released, so analyze_runs.py treats it like
     any of our runs (active-step accuracy, timing vs human labels, bootstrap against ImpactFormer)

Deviation from their script, stated in the paper: we cut each segment straight from the recording
instead of first re-encoding the whole recording (their `pipline_align` only trims to audio length).

    python kaggle/vf_reference.py extract --gh_root GH --feats_v2 FEATS --vf_repo external/video-foley \
        --work W --out OUT [--shard 0/2] [--device 0]
    python kaggle/vf_reference.py score --ckpt_dir CKPT --vf_repo external/video-foley --work W --out OUT
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FF = os.environ.get("FFMPEG", "ffmpeg")
DUR = 10
SR = 16000
FPS = 30
W, H = 344, 256
STREAM_KEYS = ("sync", "dino", "fdiff", "clip", "tsn")


def clip_list(list_dir):
    """[(clip_id, material, split)] for the test split and our validation recordings."""
    from foleyscore.data import greatest_hits as GH
    test = GH.read_split(list_dir, "test")
    train = GH.read_split(list_dir, "train")
    _, va = GH.train_val_split([c for c, _ in train], 0.1, seed=0)
    va = set(va)
    return [(c, m, "test") for c, m in test] + [(c, m, "val") for c, m in train if c in va]


def run(cmd):
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr.decode("utf-8", "ignore")[-800:])


def cut_clip(src, cid, work):
    """Video-Foley's pipline_cut commands for one segment (paths under work/)."""
    k = int(cid.rsplit("_", 1)[1])
    d = {n: os.path.join(work, n) for n in ("cut", "wav", "wav16", "v30")}
    for p in d.values():
        os.makedirs(p, exist_ok=True)
    cut = os.path.join(d["cut"], cid + ".mp4")
    run([FF, "-y", "-ss", str(k * DUR), "-to", str((k + 1) * DUR), "-i", src, "-loglevel", "error",
         "-c:v", "libx264", "-c:a", "aac", "-strict", "experimental", "-b:a", "98k", cut])
    wav = os.path.join(d["wav"], cid + ".wav")
    run([FF, "-y", "-i", cut, "-loglevel", "error", "-f", "wav", "-vn", wav])
    wav16 = os.path.join(d["wav16"], cid + ".wav")
    run([FF, "-y", "-i", wav, "-loglevel", "error", "-ac", "1", "-ab", "16k", "-ar", str(SR), wav16])
    v30 = os.path.join(d["v30"], cid + ".mp4")
    run([FF, "-y", "-i", cut, "-loglevel", "error", "-r", str(FPS), "-c:v", "libx264", "-strict", "-2", v30])
    os.remove(cut), os.remove(wav)
    return v30, wav16


def read_frames(path):
    import torch
    try:
        import torchvision
        fr, _, _ = torchvision.io.read_video(str(path), output_format="TCHW", pts_unit="sec")
        if len(fr):
            return fr
    except Exception:
        pass
    r = subprocess.run([FF, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True)
    pr = subprocess.run([FF, "-hide_banner", "-i", path], capture_output=True).stderr.decode("utf-8", "ignore")
    import re
    w, h = map(int, re.search(r"Video:.*?, (\d{2,5})x(\d{2,5})", pr).groups())
    a = np.frombuffer(r.stdout, np.uint8).reshape(-1, h, w, 3)
    return torch.from_numpy(a.copy()).permute(0, 3, 1, 2)


class Raft:
    """extract_rgb_flow_raft.cal_for_frames with the model loaded once."""

    def __init__(self, device_id, batch_size=16):
        from preprocess.extract_rgb_flow_raft import load_model_Raft
        self.tf, self.model = load_model_Raft(device_id)
        self.dev, self.bs = device_id, batch_size

    def __call__(self, video_path, out_dir):
        import torch
        import torchvision
        from preprocess.extract_rgb_flow_raft import compute_RAFT_optical_flow, preprocess_frames
        os.makedirs(out_dir, exist_ok=True)
        frames = read_frames(video_path)
        with torch.no_grad():
            for s in range(0, len(frames) - 1, self.bs):
                e = min(s + self.bs, len(frames) - 1)
                prev, curr, curr_raw = preprocess_frames(frames[s:e].clone(), frames[s + 1:e + 1].clone(), self.tf, H, W)
                for i in range(len(curr)):
                    torchvision.io.write_jpeg(curr_raw[i], os.path.join(out_dir, f"img_{s + 1 + i:05d}.jpg"))
                _, fl = compute_RAFT_optical_flow(prev, curr, self.model, device_id=self.dev)
                for i in range(len(fl)):
                    for c, ax in ((0, "x"), (1, "y")):
                        torchvision.io.write_jpeg(fl[i, c][None].repeat(3, 1, 1),
                                                  os.path.join(out_dir, f"flow_{ax}_{s + 1 + i:05d}.jpg"))
        return len(frames)


def pad300(x):
    out = np.zeros((300, x.shape[1]), np.float32)
    out[: min(300, len(x))] = x[:300]
    return out


def patch_legacy():
    """Their 2017 BN-Inception loader calls yaml.load(stream) without a Loader (an error in PyYAML >= 6)."""
    import yaml
    if getattr(yaml.load, "_vf_patched", False):
        return
    orig = yaml.load

    def load(stream, Loader=yaml.FullLoader):
        return orig(stream, Loader=Loader)
    load._vf_patched = True
    yaml.load = load


def extract(a):
    patch_legacy()
    sys.path.insert(0, os.path.abspath(a.vf_repo))
    os.chdir(os.path.abspath(a.vf_repo))                  # their modules use relative imports/paths
    import librosa
    from preprocess.extract_feature import extract_bn_inception_feature
    sys.path.insert(0, os.path.join(ROOT, "kaggle"))
    from gh_prepare import index_dir
    videos, _ = index_dir(a.gh_root)
    clips = clip_list(a.list_dir)
    i_sh, n_sh = map(int, a.shard.split("/"))
    clips = clips[i_sh::n_sh][: a.limit or None]
    os.makedirs(a.out, exist_ok=True)
    todo = [c for c in clips if not os.path.exists(os.path.join(a.out, c[0] + ".npz"))]
    print(f"shard {a.shard}: {len(clips)} clips, {len(todo)} to do", flush=True)
    raft = Raft(a.device, a.raft_batch)
    work = os.path.join(a.work, f"shard{i_sh}")
    vf_dir = os.path.join(a.work, "vf_layout")
    for s in range(0, len(todo), a.chunk):
        chunk = todo[s:s + a.chunk]
        of_dir = os.path.join(work, "OF")
        ok = []
        for cid, mat, split in chunk:
            rec = cid.rsplit("_", 1)[0]
            src = os.path.join(a.feats_v2, cid + ".npz")
            if rec not in videos or not os.path.exists(src):
                print("skip (no video or no gh-feats-v2 clip):", cid, flush=True)
                continue
            try:
                v30, wav16 = cut_clip(videos[rec], cid, work)
                n = raft(v30, os.path.join(of_dir, cid))
                os.remove(v30)
                # their extract_mel_spectrogram audio file (what their evaluate.py scores against)
                y, _ = librosa.load(wav16, sr=None)
                yy = np.zeros(DUR * SR)
                yy[: min(len(y), len(yy))] = y[: len(yy)]
                md = os.path.join(vf_dir, mat, "melspec_10s_16000hz")
                os.makedirs(md, exist_ok=True)
                np.save(os.path.join(md, cid + "_audio.npy"), yy)
                os.remove(wav16)
                ok.append((cid, mat, split, n))
            except Exception as e:
                print("FAILED", cid, str(e)[-400:], flush=True)
        if not ok:
            continue
        lst = os.path.join(work, "chunk.txt")
        with open(lst, "w") as f:
            f.write("\n".join(c[0] for c in ok) + "\n")
        feat = {}
        for mod in ("RGB", "Flow"):
            od = os.path.join(work, f"feat_{mod}")
            extract_bn_inception_feature(input_dir=of_dir, output_dir=od, modality=mod, test_list=lst,
                                         workers=a.tsn_workers, device_id=a.device)
            feat[mod] = od
        for cid, mat, split, n in ok:
            try:
                rgb = pickle.load(open(os.path.join(feat["RGB"], cid + ".pkl"), "rb"))
                flo = pickle.load(open(os.path.join(feat["Flow"], cid + ".pkl"), "rb"))
            except FileNotFoundError:
                print("FAILED features", cid, flush=True)
                continue
            for mod, x in (("rgb", rgb), ("flow", flo)):     # their layout, for their evaluate.py
                fd = os.path.join(vf_dir, mat, f"feature_{mod}_bninception_dim1024_30fps")
                os.makedirs(fd, exist_ok=True)
                pickle.dump(x, open(os.path.join(fd, cid + ".pkl"), "wb"))
            with np.load(os.path.join(a.feats_v2, cid + ".npz"), allow_pickle=False) as z:
                d = {k: z[k] for k in z.files if k not in STREAM_KEYS}
            d["tsn"] = np.concatenate([pad300(rgb), pad300(flo)], 1).astype(np.float16)
            d["vf_n_frames"] = np.int32(n)
            d["vf_split"] = np.array(split)
            d["vf_material"] = np.array(mat)
            np.savez_compressed(os.path.join(a.out, cid + ".npz"), **d)
        shutil.rmtree(of_dir, ignore_errors=True)
        for mod in feat.values():
            shutil.rmtree(mod, ignore_errors=True)
        print(f"shard {a.shard}: {min(s + a.chunk, len(todo))}/{len(todo)} done", flush=True)


def score(a):
    import torch
    from torch.utils.data import DataLoader
    from foleyscore import engine as E
    from foleyscore.data.dataset import ClipFeatureDataset, collate
    from foleyscore.models import Video2RMS
    clips = clip_list(a.list_dir)
    have = [c for c in clips if os.path.exists(os.path.join(a.out, c[0] + ".npz"))]
    print(f"{len(have)} of {len(clips)} clips extracted")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = [f for f in os.listdir(a.ckpt_dir) if f.endswith("_Video2RMS.pt")][0]
    model = Video2RMS.load_released(os.path.join(a.ckpt_dir, ck)).to(dev).eval()
    run_dir = os.path.join(a.runs, "vf_released")
    os.makedirs(run_dir, exist_ok=True)

    class Wrap(torch.nn.Module):                 # engine.predict passes a dict of streams
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, f):
            return self.m(f["tsn"])
    net = Wrap(model)
    res = {"model": "Video-Foley released Video2RMS (checkpoint_000500), Video-Foley feature pipeline"}
    for split in ("val", "test"):
        ids = [c for c, _, s in have if s == split]
        dl = DataLoader(ClipFeatureDataset(a.out, ids, ["tsn"], cache=False), 16, collate_fn=collate)
        preds = E.predict(net, dl, dev, ["tsn"], amp=False, use_times=False)
        E.save_predictions(preds, os.path.join(run_dir, f"preds_{split}.npz"))
        if split == "test":
            for drop in ("both", "target", "none"):
                res[f"ours_drop_{drop}"] = E.rms_scores(preds, "argmax", drop=drop)
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        f.write("model: {type: video2rms_released}\ndata: {streams: [tsn]}\n")
    # Video-Foley's own evaluate.py on their own audio files
    try:
        res.update(their_eval(a, [c for c in have if c[2] == "test"]))
    except Exception as e:
        res["their_eval_error"] = str(e)[-1000:]
        print("their evaluate.py failed:", e)
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=2, default=float)
    print(json.dumps(res, indent=2, default=float))


def their_eval(a, test_clips):
    vf = os.path.abspath(a.vf_repo)
    sys.path.insert(0, vf)
    os.chdir(vf)
    import types

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    # util.py imports the audio generator and moviepy.editor at the top; scoring uses neither
    try:
        import moviepy.editor  # noqa: F401
    except Exception:
        stub("moviepy"), stub("moviepy.editor")
    try:
        from AudioLDMControlNetInfer.AudioLDMControlNet import AudioLDMControlNet  # noqa: F401
    except Exception:
        stub("AudioLDMControlNetInfer"), stub("AudioLDMControlNetInfer.AudioLDMControlNet", AudioLDMControlNet=object)
    import evaluate as VE
    from util import load_config
    lay = os.path.join(a.work, "vf_layout")
    test_clips = [c for c in test_clips if all(os.path.exists(os.path.join(lay, c[1], f)) for f in (
        f"feature_rgb_bninception_dim1024_30fps/{c[0]}.pkl", f"feature_flow_bninception_dim1024_30fps/{c[0]}.pkl",
        f"melspec_10s_16000hz/{c[0]}_audio.npy"))]
    print(len(test_clips), "test clips for their evaluate.py")
    lists = os.path.join(a.work, "vf_lists")
    os.makedirs(lists, exist_ok=True)
    mats = sorted({m for _, m, _ in test_clips})
    for m in mats:
        with open(os.path.join(lists, f"{m}_test.txt"), "w") as f:
            f.write("\n".join(c for c, mm, _ in test_clips if mm == m) + "\n")
    cfg = load_config(os.path.join(a.ckpt_dir, "opts.yml"))
    cfg.defrost()
    cfg.data.test_files = [os.path.join(lists, f"{m}_test.txt") for m in mats]
    cfg.data.training_files = []
    cfg.data.rgb_feature_dirs = [os.path.join(lay, m, "feature_rgb_bninception_dim1024_30fps") for m in mats]
    cfg.data.flow_feature_dirs = [os.path.join(lay, m, "feature_flow_bninception_dim1024_30fps") for m in mats]
    cfg.data.mel_dirs = [os.path.join(lay, m, "melspec_10s_16000hz") for m in mats]
    cfg.freeze()
    out = {}
    for drop in (True, False):
        r = VE.evaluate(epoch=500, ckpt_dir=a.ckpt_dir, config=cfg, drop_correct_0=drop, average="micro")
        out[f"their_eval_drop_both_silent={drop}"] = {k: float(v) for k, v in r.items()}
    out["their_eval_n_clips"] = len(test_clips)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "score"])
    ap.add_argument("--gh_root")
    ap.add_argument("--feats_v2")
    ap.add_argument("--vf_repo", default=os.path.join(ROOT, "external", "video-foley"))
    ap.add_argument("--list_dir", default=None)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True, help="our-format clip files with the tsn stream")
    ap.add_argument("--runs", default=None, help="where runs/vf_released goes (score)")
    ap.add_argument("--ckpt_dir")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=24)
    ap.add_argument("--raft_batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N clips of the shard")
    ap.add_argument("--tsn_workers", type=int, default=2)
    a = ap.parse_args()
    from foleyscore.data import greatest_hits as GH
    a.list_dir = os.path.abspath(a.list_dir or GH.DEFAULT_LIST_DIR)
    for k in ("gh_root", "feats_v2", "work", "out", "runs", "ckpt_dir"):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(getattr(a, k)))
    a.runs = a.runs or os.path.join(os.path.dirname(a.out), "runs")
    extract(a) if a.cmd == "extract" else score(a)


if __name__ == "__main__":
    main()
