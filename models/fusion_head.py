import torch
import torch.nn as nn


class FusionHead(nn.Module):
    def __init__(self, spatial_dim: int, freq_dim: int, source_classes: int = 4, use_source_head: bool = True, dropout: float = 0.3):
        super().__init__()
        self.use_source_head = use_source_head
        fusion_dim = spatial_dim + freq_dim

        self.shared = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.binary_head = nn.Linear(256, 1)
        if use_source_head:
            self.source_head = nn.Linear(256, source_classes)

    def forward(self, spatial_feat: torch.Tensor, freq_feat: torch.Tensor):
        z = torch.cat([spatial_feat, freq_feat], dim=1)
        z = self.shared(z)
        out = {
            'binary_logits': self.binary_head(z).squeeze(1)
        }
        if self.use_source_head:
            out['source_logits'] = self.source_head(z)
        return out
