"""A tiny deterministic model for tests (CPU, no weights to download)."""
import zlib
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import nn

from cirlens import CIRModel, register_model


class _Tower(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(4)
        self.proj = nn.Linear(8 * 16, dim)

    def forward(self, x):
        return self.proj(self.pool(self.conv(x)).flatten(1))


@register_model("toy")
class ToyModel(CIRModel):
    def __init__(self, dim: int = 32, text_weight: float = 1.0, device: Optional[str] = "cpu",
                 precision: str = "fp32"):
        super().__init__(device or "cpu", precision)
        from torchvision import transforms as T

        g = torch.Generator().manual_seed(0)
        self.tower = _Tower(dim)
        for p in self.tower.parameters():
            p.data = torch.randn(p.shape, generator=g) * 0.3
            p.requires_grad_(False)
        self.words = torch.randn(1024, dim, generator=g)
        self.text_weight = text_weight
        self.tower.to(self.device)
        self.words = self.words.to(self.device)
        self.transform = T.Compose([T.Lambda(lambda im: im.convert("RGB")), T.Resize((32, 32)), T.ToTensor()])

    def encode_gallery(self, pixels):
        return F.normalize(self.tower(pixels), dim=-1)

    def encode_reference(self, pixels):
        return self.tower(pixels)

    def _text(self, texts: List[str]):
        out = torch.zeros(len(texts), self.words.shape[1], device=self.device)
        for i, t in enumerate(texts):
            # order-aware bag: each word's vector depends on the word and its position
            for j, w in enumerate(t.lower().split()):
                out[i] += self.words[zlib.crc32(f"{j}:{w}".encode()) % 1024]
        return out

    def compose(self, ref_feats, texts: List[str]):
        return F.normalize(ref_feats + self.text_weight * self._text(texts), dim=-1)

    def gradcam_layer(self, side: str):
        return self.tower.conv
