"""Train a Stage-1 model (Video2RMS baseline or ImpactFormer) on Greatest Hits features.

python -m foleyscore.train_stage1 --config configs/stage1_envformer.yaml \
    --data_root /kaggle/input/gh-feats/clips --out runs/envformer_v1 [key=value ...]

Model selection uses a validation split of whole training recordings; the test
split is evaluated once at the end with the best checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from . import engine as E
from . import losses as L
from .data import greatest_hits as GH
from .data.dataset import ClipFeatureDataset, collate, load_resync


def load_cfg(path: str, overrides: list[str]) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for o in overrides:
        key, val = o.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        v = yaml.safe_load(val)
        if isinstance(v, str):               # YAML 1.1 reads "1e-3" as a string
            try:
                v = float(v)
            except ValueError:
                pass
        node[parts[-1]] = v
    return cfg


def seed_all(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--list_dir", default=GH.DEFAULT_LIST_DIR)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.overrides)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    seed_all(cfg["train"].get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    streams = cfg["data"]["streams"]
    use_times = cfg["data"].get("use_times", True)

    train_all = [c for c, _ in GH.read_split(args.list_dir, "train")]
    test_ids = [c for c, _ in GH.read_split(args.list_dir, "test")]
    tr_ids, va_ids = GH.train_val_split(train_all, cfg["data"].get("val_frac", 0.1), seed=0)
    if cfg["data"].get("max_train"):
        tr_ids = tr_ids[: cfg["data"]["max_train"]]
    mk = lambda ids, rs=None: ClipFeatureDataset(args.data_root, ids, streams, cache=cfg["data"].get("cache", True),
                                                 resync=rs)
    resync = load_resync(cfg["data"].get("resync"), cfg["data"].get("resync_scale", 1.0))
    if resync:
        print(f"re-synced training: {sum(GH.recording_of(c) in resync for c in tr_ids)} of {len(tr_ids)} train clips shifted")
    ds_tr, ds_va, ds_te = mk(tr_ids, resync), mk(va_ids), mk(test_ids)
    print(f"train {len(ds_tr)} | val {len(ds_va)} | test {len(ds_te)} clips")
    bs = cfg["train"]["batch_size"]
    nw = cfg["train"].get("workers", 2)
    dl_tr = DataLoader(ds_tr, bs, shuffle=True, drop_last=len(ds_tr) > bs, num_workers=nw, collate_fn=collate)
    dl_va = DataLoader(ds_va, 32, num_workers=nw, collate_fn=collate)
    dl_te = DataLoader(ds_te, 32, num_workers=nw, collate_fn=collate)

    model = E.build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model {cfg['model']['type']}: {n_params / 1e6:.2f}M trainable params")
    opt, sched = E.make_optimizer(model, cfg, len(dl_tr))
    ema = E.EMA(model, cfg["train"].get("ema", 0.999)) if cfg["train"].get("ema") else None
    ce = L.CEGaussianSmoothed(64, cfg["loss"].get("gls_range", 2)).to(device)
    use_amp = device.type == "cuda" and cfg["train"].get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, best_epoch, log_path = float("inf"), -1, os.path.join(args.out, "log.jsonl")
    sel_metric = cfg["train"].get("select", "e_l1")
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        model.train()
        t0, agg = time.time(), {}
        for batch in dl_tr:
            batch = E.to_device(batch, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(E.feats_of(batch, streams, use_times))
            loss, logs = E.compute_loss(out, batch, cfg, ce)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg["train"].get("clip_grad"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip_grad"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            for k, v in logs.items():
                agg.setdefault(k, []).append(v)
        rec = {"epoch": epoch, "time": round(time.time() - t0, 1), "lr": opt.param_groups[0]["lr"],
               **{f"train_{k}": float(np.mean(v)) for k, v in agg.items()}}
        if epoch % cfg["train"].get("eval_every", 5) == 0 or epoch == cfg["train"]["epochs"]:
            net = ema.shadow if ema else model
            vp = E.predict(net, dl_va, device, streams, use_amp, use_times)
            val_both, val_act = E.rms_scores(vp, "argmax"), E.rms_scores(vp, "argmax", drop="target")
            rec.update({f"val_{k}": v for k, v in val_both.items()})
            rec.update({f"val_active_{k}": v for k, v in val_act.items()})
            # select_drop="target" picks the checkpoint on active steps (a near-silent model cannot game it)
            val = val_act if cfg["train"].get("select_drop", "both") == "target" else val_both
            score = val[sel_metric] if sel_metric == "e_l1" else -val[sel_metric]
            if score < best:
                best, best_epoch = score, epoch
                torch.save({"model": net.state_dict(), "cfg": cfg, "epoch": epoch}, os.path.join(args.out, "best.pt"))
            print(f"ep {epoch:4d} | loss {rec['train_total']:.4f} | val e_l1 {val['e_l1']:.4f} "
                  f"acc±3dB {val['acc_3db']:.3f} | best ep {best_epoch} | {rec['time']}s")
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # final: best checkpoint on val (for decoding / bias choices) and test
    ck = torch.load(os.path.join(args.out, "best.pt"), map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    val_p = E.predict(model, dl_va, device, streams, use_amp, use_times)
    test_p = E.predict(model, dl_te, device, streams, use_amp, use_times)
    E.save_predictions(val_p, os.path.join(args.out, "preds_val.npz"))
    E.save_predictions(test_p, os.path.join(args.out, "preds_test.npz"))
    res = {"best_epoch": best_epoch, "params_M": n_params / 1e6, **E.full_eval(val_p, test_p)}
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
