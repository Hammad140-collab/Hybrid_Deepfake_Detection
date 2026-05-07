# models/frequency_branch.py

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class ResidualFreqBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = ConvBNAct(ch, ch)
        self.conv2 = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        return self.act(out)


class FFTFeatureExtractor(nn.Module):
    """
    Builds frequency-domain features inside the model:
    - grayscale conversion
    - FFT2 + FFTShift
    - log amplitude + phase
    - optional high-frequency emphasis
    """
    def __init__(self, high_freq_boost=1.5, eps=1e-6):
        super().__init__()
        self.high_freq_boost = high_freq_boost
        self.eps = eps

    def _normalize_per_sample(self, x):
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        return (x - mean) / std

    def _build_high_freq_mask(self, h, w, device, dtype):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
            indexing="ij",
        )
        rr = torch.sqrt(xx**2 + yy**2)  # center low-freq, edges high-freq
        rr = rr / rr.max().clamp_min(self.eps)

        # values near center ~1, edges boosted toward high_freq_boost
        mask = 1.0 + (self.high_freq_boost - 1.0) * rr
        return mask.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

    def forward(self, rgb):
        # rgb: [B, 3, H, W], expected normalized or unnormalized both work reasonably
        gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]  # [B,1,H,W]
        gray = gray.squeeze(1)  # [B,H,W]

        fft = torch.fft.fft2(gray, norm="ortho")
        fft = torch.fft.fftshift(fft, dim=(-2, -1))

        amplitude = torch.abs(fft)
        phase = torch.angle(fft)

        log_amp = torch.log1p(amplitude)

        h, w = log_amp.shape[-2], log_amp.shape[-1]
        hf_mask = self._build_high_freq_mask(h, w, log_amp.device, log_amp.dtype).squeeze(1)  # [1,H,W]

        log_amp = log_amp * hf_mask
        phase = phase * hf_mask

        log_amp = self._normalize_per_sample(log_amp.unsqueeze(1))  # [B,1,H,W]
        phase = self._normalize_per_sample(phase.unsqueeze(1))      # [B,1,H,W]

        freq = torch.cat([log_amp, phase], dim=1)  # [B,2,H,W]
        return freq


class FreqNetStyleBranch(nn.Module):
    """
    FreqNet-inspired branch:
    FFT -> amplitude/phase -> frequency stem -> residual blocks -> pooled embedding
    """
    def __init__(self, out_dim=512, high_freq_boost=1.5):
        super().__init__()
        self.fft_extractor = FFTFeatureExtractor(high_freq_boost=high_freq_boost)

        self.stem = nn.Sequential(
            ConvBNAct(2, 32),
            ConvBNAct(32, 32),
            nn.MaxPool2d(2),   # H/2
        )

        self.stage2 = nn.Sequential(
            ConvBNAct(32, 64),
            ResidualFreqBlock(64),
            nn.MaxPool2d(2),   # H/4
        )

        self.stage3 = nn.Sequential(
            ConvBNAct(64, 128),
            ResidualFreqBlock(128),
            nn.MaxPool2d(2),   # H/8
        )

        self.stage4 = nn.Sequential(
            ConvBNAct(128, 256),
            ResidualFreqBlock(256),
            nn.MaxPool2d(2),   # H/16
        )

        self.stage5 = nn.Sequential(
            ConvBNAct(256, 512),
            ResidualFreqBlock(512),
            nn.MaxPool2d(2),   # H/16
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(512, out_dim)

    def forward(self, rgb):
        # rgb: [B,3,H,W]
        x = self.fft_extractor(rgb)   # [B,2,H,W]
        x = self.stem(x)              # [B,32,H/2,W/2]
        x = self.stage2(x)            # [B,64,H/4,W/4]
        x = self.stage3(x)            # [B,128,H/8,W/8]
        x = self.stage4(x)
        x = self.stage5(x)
        x = self.pool(x)              # [B,128,1,1]
        x = torch.flatten(x, 1)       # [B,128]
        x = self.proj(x)              # [B,out_dim]
        return x