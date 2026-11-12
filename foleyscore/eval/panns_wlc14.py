"""PANNs Wavegram-Logmel-CNN14 (Kong et al., 2020), inference only.

Same layers and parameter names as Wavegram_Logmel_Cnn14 in qiuqiangkong/audioset_tagging_cnn
(pytorch/models.py, MIT licence), so the released checkpoint Wavegram_Logmel_Cnn14_mAP=0.439.pth loads
strictly. This is the embedding fadtk uses for "panns-wavegram-logmel" (the FAD of Video-Foley's paper):
32 kHz input, window 1024, hop 320, 64 mel bins, 50-14000 Hz, output "embedding" (2048-d, one per clip).
Training-only parts (SpecAugment, mixup, dropout) are left out; in eval mode they do nothing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import LogmelFilterBank, Spectrogram


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, (3, 3), (1, 1), (1, 1), bias=False)
        self.conv2 = nn.Conv2d(cout, cout, (3, 3), (1, 1), (1, 1), bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(cout), nn.BatchNorm2d(cout)

    def forward(self, x, pool_size=(2, 2)):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool_size)


class ConvPreWavBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, 3, 1, padding=1, bias=False)
        self.conv2 = nn.Conv1d(cout, cout, 3, 1, dilation=2, padding=2, bias=False)
        self.bn1, self.bn2 = nn.BatchNorm1d(cout), nn.BatchNorm1d(cout)

    def forward(self, x, pool_size):
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.max_pool1d(x, kernel_size=pool_size)


class WavegramLogmelCnn14(nn.Module):
    SR = 32000

    def __init__(self, sample_rate=32000, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                 classes_num=527):
        super().__init__()
        self.pre_conv0 = nn.Conv1d(1, 64, kernel_size=11, stride=5, padding=5, bias=False)
        self.pre_bn0 = nn.BatchNorm1d(64)
        self.pre_block1 = ConvPreWavBlock(64, 64)
        self.pre_block2 = ConvPreWavBlock(64, 128)
        self.pre_block3 = ConvPreWavBlock(128, 128)
        self.pre_block4 = ConvBlock(4, 64)
        self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size, win_length=window_size,
                                                 window="hann", center=True, pad_mode="reflect", freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin,
                                                 fmax=fmax, ref=1.0, amin=1e-10, top_db=None, freeze_parameters=True)
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(128, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.conv_block5 = ConvBlock(512, 1024)
        self.conv_block6 = ConvBlock(1024, 2048)
        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)

    @torch.no_grad()
    def forward(self, wav):
        """wav: (batch, samples) at 32 kHz -> {'embedding': (batch, 2048), 'clipwise_output': (batch, 527)}"""
        a1 = F.relu_(self.pre_bn0(self.pre_conv0(wav[:, None, :])))
        a1 = self.pre_block1(a1, pool_size=4)
        a1 = self.pre_block2(a1, pool_size=4)
        a1 = self.pre_block3(a1, pool_size=4)
        a1 = a1.reshape((a1.shape[0], -1, 32, a1.shape[-1])).transpose(2, 3)
        a1 = self.pre_block4(a1, pool_size=(2, 1))
        x = self.logmel_extractor(self.spectrogram_extractor(wav))
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        x = self.conv_block1(x, pool_size=(2, 2))
        x = torch.cat((x, a1), dim=1)
        for blk in (self.conv_block2, self.conv_block3, self.conv_block4, self.conv_block5):
            x = blk(x, pool_size=(2, 2))
        x = self.conv_block6(x, pool_size=(1, 1))
        x = torch.mean(x, dim=3)
        x = torch.max(x, dim=2)[0] + torch.mean(x, dim=2)
        x = F.relu_(self.fc1(x))
        return {"embedding": x, "clipwise_output": torch.sigmoid(self.fc_audioset(x))}


def load(ckpt_path, device="cpu"):
    m = WavegramLogmelCnn14()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(sd["model"] if "model" in sd else sd, strict=True)
    return m.to(device).eval()
