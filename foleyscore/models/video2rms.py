"""Re-implementation of Video-Foley's Video2RMS (external/video-foley/model.py).

Parameter names match the released checkpoint (checkpoint_000500_Video2RMS.pt,
key 'optimizer_Video2RMS'), so `load_released()` loads it without the original
code base. With other input features an `input_proj` Linear maps them to the
2048-d embedding (used for the "Video2RMS architecture + our features" baseline).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNorm(nn.Module):
    def __init__(self, cin, cout, k=5):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, kernel_size=k, padding=(k - 1) // 2)
        nn.init.xavier_uniform_(self.conv.weight, gain=nn.init.calculate_gain("relu"))

    def forward(self, x):
        return self.conv(x)


class Encoder(nn.Module):
    def __init__(self, emb=2048, k=5, n_conv=3, n_lstm=2, video_samples=300, rms_samples=1250,
                 num_bins=64, relu_logits=True):
        super().__init__()
        self.convolutions = nn.ModuleList(
            [nn.Sequential(ConvNorm(emb, emb, k), nn.BatchNorm1d(emb)) for _ in range(n_conv)])
        self.BiLSTM = nn.LSTM(emb, emb // 4, n_lstm, batch_first=True, bidirectional=True)
        self.BiLSTM_projs = nn.ModuleList([nn.Linear(video_samples, rms_samples),
                                           nn.Linear(emb // 2, num_bins)])
        self.relu_logits = relu_logits

    def forward(self, x):                       # x (B, T_video, emb)
        x = x.transpose(1, 2)
        for conv in self.convolutions:
            x = F.dropout(F.relu(conv(x)), 0.5, self.training)
        x = x.transpose(1, 2)
        x, _ = self.BiLSTM(x)                    # (B, T, emb/2)
        r = x
        for proj in self.BiLSTM_projs:           # time-axis Linear, then class Linear
            r = proj(r.transpose(1, 2))
        if self.relu_logits:                     # (original applies ReLU to the logits)
            r = F.relu(r)
        return r.transpose(1, 2)                 # (B, num_bins, T_rms)


class Video2RMS(nn.Module):
    def __init__(self, in_dim: int = 2048, emb: int = 2048, video_samples: int = 300,
                 rms_samples: int = 1250, num_bins: int = 64, relu_logits: bool = True):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, emb) if in_dim != emb else None
        self.encoder = Encoder(emb, video_samples=video_samples, rms_samples=rms_samples,
                               num_bins=num_bins, relu_logits=relu_logits)

    def forward(self, x: torch.Tensor) -> dict:
        if self.input_proj is not None:
            x = self.input_proj(x)
        return {"logits": self.encoder(x)}

    @classmethod
    def load_released(cls, path: str) -> "Video2RMS":
        sd = torch.load(path, map_location="cpu", weights_only=True)["optimizer_Video2RMS"]
        model = cls(in_dim=2048)
        model.load_state_dict(sd, strict=True)
        return model


class Video2RMSStreams(nn.Module):
    """Video2RMS fed with any set of feature streams: each stream is resampled to
    the 30 fps frame grid by time interpolation, then all are concatenated."""

    def __init__(self, streams: dict[str, int], duration: float = 10.0, fps: int = 30, **kw):
        super().__init__()
        from ..streams import STREAM_TIMES, frame_times, interp_matrix
        self.names = sorted(streams)
        dst = frame_times(duration, fps)
        for n in self.names:
            self.register_buffer(f"M_{n}", torch.tensor(interp_matrix(STREAM_TIMES[n](duration), dst)),
                                 persistent=False)
        self.register_buffer("grid", torch.tensor(dst, dtype=torch.float32), persistent=False)
        self.net = Video2RMS(in_dim=sum(streams.values()), video_samples=len(dst), **kw)

    def forward(self, feats: dict) -> dict:
        from ..streams import interp_batch, native_stream_times
        vid_t = feats.get("vid_t")
        if vid_t is None:                      # data v1: fixed stream times
            xs = [torch.einsum("ts,bsd->btd", getattr(self, f"M_{n}"), feats[n].float()) for n in self.names]
        else:                                  # data v2: true times, resampled to an exact i/30 s grid
            dst = self.grid.to(vid_t.device)
            xs = [interp_batch(feats[n].float(), native_stream_times(n, vid_t, feats.get("sync_t")), dst)
                  for n in self.names]
        return self.net(torch.cat(xs, dim=-1))
