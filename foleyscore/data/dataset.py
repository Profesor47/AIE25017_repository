"""Feature dataset: one compressed .npz per clip, written by kaggle/gh_prepare.py.

Keys in each .npz
  streams : sync (124,768) · dino (300,400) · fdiff (300,64) · clip (80,1024) · tsn (300,2048)
  targets : rms_cont (1250,) · rms_cls (1250,) · bright_cls (1250,)
            ev_y · ev_soft · ev_off · ev_amp · ev_logtau (300,)
  eval    : gt_onsets (K,) human hit times (s, relative to clip) · text_prompt (str)
"""
from __future__ import annotations

import os

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import targets as T
from .greatest_hits import recording_of

RESYNC_DEFAULT = os.path.join(os.path.dirname(__file__), "resync_gh.json")


def load_resync(spec, scale: float = 1.0) -> dict:
    """spec: True (shipped Greatest Hits map), a path, or falsy. Returns {recording: seconds}."""
    if not spec:
        return {}
    path = RESYNC_DEFAULT if spec is True or spec == "default" else spec
    with open(path, encoding="utf-8") as f:
        ms = json.load(f)["delta_ms"]
    return {k: scale * v / 1000.0 for k, v in ms.items()}

TARGET_KEYS = ["rms_cont", "rms_cls", "bright_cls", "ev_y", "ev_soft", "ev_off", "ev_amp", "ev_logtau"]
TIME_KEYS = ["vid_t", "sync_t"]          # data version 2 (true frame / token times)
META_KEYS = ["auto_onsets", "materials", "actions"]


class ClipFeatureDataset(Dataset):
    def __init__(self, root: str, clip_ids: list[str], streams: list[str], cache: bool = True,
                 resync: dict | None = None):
        self.root, self.ids, self.streams = root, list(clip_ids), list(streams)
        self.resync = resync or {}
        missing = [c for c in self.ids if not os.path.exists(self.path(c))]
        if missing:
            print(f"[dataset] {len(missing)} of {len(self.ids)} clips missing in {root}, skipping them")
            self.ids = [c for c in self.ids if c not in set(missing)]
        self.cache = {} if cache else None

    def path(self, cid: str) -> str:
        return os.path.join(self.root, f"{cid}.npz")

    def _load(self, cid: str) -> dict:
        if self.cache is not None and cid in self.cache:
            return self.cache[cid]
        with np.load(self.path(cid), allow_pickle=False) as z:
            d = {k: z[k] for k in self.streams + TARGET_KEYS + TIME_KEYS if k in z.files}
            for k in META_KEYS:
                if k in z.files:
                    d[k] = z[k]
            d["gt_onsets"] = z["gt_onsets"] if "gt_onsets" in z.files else np.zeros(0, np.float32)
        delta = self.resync.get(recording_of(cid), 0.0)
        if delta:
            d = T.shift_targets(d, delta)       # training only: sound targets re-synced to video
        if self.cache is not None:
            self.cache[cid] = d
        return d

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cid = self.ids[i]
        d = self._load(cid)
        item = {"id": cid}
        for k in self.streams:
            item[k] = torch.from_numpy(d[k].astype(np.float32))
        for k in TARGET_KEYS:
            if k in d:
                v = d[k]
                item[k] = torch.from_numpy(v.astype(np.int64 if k.endswith("cls") else np.float32))
        for k in TIME_KEYS:
            if k in d:
                item[k] = torch.from_numpy(d[k].astype(np.float32))
        item["gt_onsets"] = d["gt_onsets"]
        for k in META_KEYS:
            if k in d:
                item[k] = d[k]
        return item


def collate(batch: list[dict]) -> dict:
    out = {"id": [b["id"] for b in batch], "gt_onsets": [b["gt_onsets"] for b in batch]}
    for k in META_KEYS:
        if k in batch[0]:
            out[k] = [b.get(k) for b in batch]
    for k in batch[0]:
        if k in out:
            continue
        out[k] = torch.stack([b[k] for b in batch])
    return out
