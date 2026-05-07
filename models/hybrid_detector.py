# models/hybrid_detector.py

import torch.nn as nn
from .spatial_backbone import SpatialBackbone
from .frequency_branch import FreqNetStyleBranch
from .fusion_head import FusionHead


class HybridDeepfakeNet(nn.Module):
    def __init__(self, source_classes=4, use_source_head=False, pretrained=True):
        super().__init__()

        self.spatial = SpatialBackbone(pretrained=pretrained)
        self.use_source_head = use_source_head
        # output 128-d frequency embedding
        self.frequency = FreqNetStyleBranch(out_dim=512, high_freq_boost=1.5)

        self.head = FusionHead(
            spatial_dim=self.spatial.out_dim,
            freq_dim=512,
            source_classes=source_classes,
            use_source_head=use_source_head,
        )

    def forward(self, rgb, freq=None):
        # freq arg kept only so existing trainer code does not break
        spatial_feat = self.spatial(rgb)
        freq_feat = self.frequency(rgb)   # FFT now computed INSIDE the model
        return self.head(spatial_feat, freq_feat)

def set_backbone_trainable(model, trainable: bool):
    for p in model.spatial.parameters():
        p.requires_grad = trainable