"""Frozen visual feature extractors for Stage 1.

Input: RGB uint8 frames (T, H, W, 3) of a 10 s clip: either 30 fps (old pipeline) or every
native 29.97 fps frame with its true time (data version 2; Synchformer then also returns token times).

fdiff  (300, 64)  : mean |frame_t - frame_{t-1}| on an 8x8 grid (grayscale), no network
dino   (300, 400) : DINOv2-S/14 CLS token (384) + 4x4 grid of patch-feature change (16)
sync   (124, 768) : Synchformer visual tokens (MMAudio's extractor), overlapping windows averaged
clip   (80, 1024) : CLIP DFN5B ViT-H/14-384 image embeddings at 8 fps (MMAudio's extractor)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..data.greatest_hits import pick_frames_at, sample_fps

SYNC_URL = "https://github.com/hkchengrex/MMAudio/releases/download/v0.1/synchformer_state_dict.pth"
SYNC_MD5 = "5b2f5594b0730f70e41e549b7c94390c"


# ---------------------------------------------------------------- frame difference

def framediff_features(frames: np.ndarray, grid: int = 8) -> np.ndarray:
    g = frames.astype(np.float32).mean(-1) / 255.0                        # (T, H, W)
    d = np.abs(np.diff(g, axis=0, prepend=g[:1]))
    T, H, W = d.shape
    h, w = H // grid, W // grid
    d = d[:, : h * grid, : w * grid].reshape(T, grid, h, grid, w).mean((2, 4))
    return d.reshape(T, grid * grid).astype(np.float32)


# ---------------------------------------------------------------- DINOv2

class DinoExtractor:
    def __init__(self, device, name: str = "vit_small_patch14_dinov2.lvd142m", size=(224, 392), grid: int = 4):
        import timm
        self.model = timm.create_model(name, pretrained=True, num_classes=0, img_size=size).to(device).eval()
        self.device, self.size, self.grid = device, size, grid
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, frames: np.ndarray, batch: int = 100) -> np.ndarray:
        cls_all, tok_all = [], []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i:i + batch]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=self.size, mode="bicubic", align_corners=False)
            x = (x - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
                t = self.model.forward_features(x)                         # (B, 1+reg+N, 384)
            n_patch = (self.size[0] // 14) * (self.size[1] // 14)
            cls_all.append(t[:, 0].float())
            tok_all.append(t[:, -n_patch:].float())
        cls = torch.cat(cls_all)                                            # (T, 384)
        tok = torch.cat(tok_all)                                            # (T, N, 384)
        ph, pw = self.size[0] // 14, self.size[1] // 14
        change = (tok - torch.cat([tok[:1], tok[:-1]])).norm(dim=-1)        # (T, N)
        change = change.view(-1, 1, ph, pw)
        change = F.adaptive_avg_pool2d(change, self.grid).flatten(1)        # (T, 16)
        return torch.cat([cls, change], dim=1).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------- Synchformer (MMAudio)

class SyncExtractor:
    """Re-implements MMAudio FeaturesUtils.encode_video_with_sync + load_video's sync transform:
    25 fps, resize short side to 224 (bicubic), centre crop 224, scale to [-1, 1];
    16-frame windows with stride 8, 8 tokens per window. Tokens from overlapping windows
    covering the same 2 frames are averaged -> one token per 80 ms position."""

    def __init__(self, device, ckpt: str):
        from mmaudio.ext.synchformer import Synchformer
        self.model = Synchformer()
        self.model.load_state_dict(torch.load(ckpt, weights_only=True, map_location="cpu"))
        self.model = self.model.to(device).eval()
        self.device = device

    def _prep(self, frames: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        H, W = x.shape[-2:]
        s = 224 / min(H, W)
        x = F.interpolate(x, size=(round(H * s), round(W * s)), mode="bicubic", align_corners=False)
        h, w = x.shape[-2:]
        top, left = (h - 224) // 2, (w - 224) // 2
        x = x[..., top:top + 224, left:left + 224].clamp(0, 1)
        return (x - 0.5) / 0.5                                              # (T, 3, 224, 224)

    @torch.inference_mode()
    def __call__(self, frames30: np.ndarray, batch: int = 16, times: np.ndarray | None = None,
                 n_real: int | None = None):
        """frames30: 30 fps frames (old pipeline) or native frames with `times` (seconds).
        With times, the 25 fps input is the real frame nearest to each k/25 and the
        result is (tokens, token_times): token p covers input frames 2p and 2p+1, so its
        time is the mean of their true times."""
        if times is None:
            frames = sample_fps(frames30, 30, 25)                           # 250 frames
        else:
            sel = pick_frames_at(times, n_real or len(times), 25.0)
            frames, sel_t = frames30[sel], np.asarray(times, np.float64)[sel]
        x = self._prep(frames)
        T = x.shape[0]
        S = (T - 16) // 8 + 1
        segs = torch.stack([x[i * 8: i * 8 + 16] for i in range(S)])[:, None]   # (S, 1, 16, 3, 224, 224)
        outs = []
        for i in range(0, S, batch):
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
                outs.append(self.model(segs[i:i + batch]).float())          # (b, 1, 8, 768)
        tok = torch.cat(outs)[:, 0]                                         # (S, 8, 768)
        n_pos = 4 * (S - 1) + 8
        acc = torch.zeros(n_pos, tok.shape[-1], device=tok.device)
        cnt = torch.zeros(n_pos, 1, device=tok.device)
        for s in range(S):
            acc[4 * s: 4 * s + 8] += tok[s]
            cnt[4 * s: 4 * s + 8] += 1
        tok = (acc / cnt).cpu().numpy().astype(np.float32)                 # (124, 768)
        if times is None:
            return tok
        return tok, 0.5 * (sel_t[0:2 * n_pos:2] + sel_t[1:2 * n_pos:2])


# ---------------------------------------------------------------- CLIP (MMAudio)

class ClipExtractor:
    """MMAudio's CLIP (DFN5B ViT-H/14-384): 8 fps, resize to 384x384 (bicubic), CLIP norm, L2-normalised."""

    def __init__(self, device):
        import open_clip
        self.model = open_clip.create_model_from_pretrained("hf-hub:apple/DFN5B-CLIP-ViT-H-14-384",
                                                            return_transform=False).to(device).eval()
        self.device = device
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def __call__(self, frames30: np.ndarray, batch: int = 40) -> np.ndarray:
        frames = sample_fps(frames30, 30, 8)                                # 80 frames
        outs = []
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(frames[i:i + batch]).to(self.device).permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(384, 384), mode="bicubic", align_corners=False).clamp(0, 1)
            x = (x - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
                outs.append(self.model.encode_image(x, normalize=True).float())
        return torch.cat(outs).cpu().numpy().astype(np.float32)
