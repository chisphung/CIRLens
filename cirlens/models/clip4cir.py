"""CLIP4Cir (Baldrati et al., CVPRW 2022 / TOMM 2023): CLIP features fused by a Combiner.

Weights come from the authors' release (https://github.com/ABaldrati/CLIP4Cir):
``clip_weights`` is the fine-tuned CLIP (``*_clip_*.pt``, or 'openai' for the
frozen-CLIP variants) and ``combiner_weights`` is the Combiner (``*_comb_*.pt``).
The Combiner below follows the authors' implementation (MIT license).
"""
from __future__ import annotations

from typing import List, Optional

from ..registry import register_model
from .base import CIRModel
from .clip_utils import build_clip, gradcam_layer, image_size
from .transforms import CLIP_MEAN, CLIP_STD, build_transform


def _combiner_class():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class Combiner(nn.Module):
        def __init__(self, clip_feature_dim: int, projection_dim: int, hidden_dim: int):
            super().__init__()
            self.text_projection_layer = nn.Linear(clip_feature_dim, projection_dim)
            self.image_projection_layer = nn.Linear(clip_feature_dim, projection_dim)
            self.dropout1 = nn.Dropout(0.5)
            self.dropout2 = nn.Dropout(0.5)
            self.combiner_layer = nn.Linear(projection_dim * 2, hidden_dim)
            self.output_layer = nn.Linear(hidden_dim, clip_feature_dim)
            self.dropout3 = nn.Dropout(0.5)
            self.dynamic_scalar = nn.Sequential(
                nn.Linear(projection_dim * 2, hidden_dim), nn.ReLU(), nn.Dropout(0.5),
                nn.Linear(hidden_dim, 1), nn.Sigmoid(),
            )

        def combine_features(self, image_features, text_features):
            text_proj = self.dropout1(F.relu(self.text_projection_layer(text_features)))
            image_proj = self.dropout2(F.relu(self.image_projection_layer(image_features)))
            raw = torch.cat((text_proj, image_proj), -1)
            combined = self.dropout3(F.relu(self.combiner_layer(raw)))
            alpha = self.dynamic_scalar(raw)
            out = self.output_layer(combined) + alpha * text_features + (1 - alpha) * image_features
            return F.normalize(out, dim=-1)

    return Combiner


@register_model("clip4cir")
class CLIP4Cir(CIRModel):
    def __init__(self, combiner_weights: str, arch: str = "RN50x4",
                 clip_weights: Optional[str] = "openai", transform: str = "targetpad",
                 target_ratio: float = 1.25, device: Optional[str] = None,
                 precision: str = "fp32"):
        super().__init__(device, precision)
        import torch

        self.arch = arch
        self.model, self.tokenizer = build_clip(arch, clip_weights)
        self.model.to(self.device)
        ckpt = torch.load(combiner_weights, map_location="cpu", weights_only=False)
        sd = ckpt.get("Combiner", ckpt)
        feat_dim = sd["text_projection_layer.weight"].shape[1]
        proj_dim = sd["text_projection_layer.weight"].shape[0]
        hidden_dim = sd["combiner_layer.weight"].shape[0]
        self.combiner = _combiner_class()(feat_dim, proj_dim, hidden_dim)
        self.combiner.load_state_dict(sd)
        self.combiner.to(self.device).eval()
        for p in self.combiner.parameters():
            p.requires_grad_(False)
        self.pixel_mean, self.pixel_std = CLIP_MEAN, CLIP_STD
        self.transform = build_transform(transform, image_size(self.model), target_ratio=target_ratio)
        self._dims = (feat_dim, proj_dim, hidden_dim)

    def encode_reference(self, pixels):
        # The Combiner takes unnormalized CLIP image features.
        return self.model.encode_image(pixels).float()

    def encode_gallery(self, pixels):
        import torch.nn.functional as F

        return F.normalize(self.model.encode_image(pixels).float(), dim=-1)

    def compose(self, ref_feats, texts: List[str]):
        tokens = self.tokenizer(list(texts)).to(self.device)
        txt = self.model.encode_text(tokens).float()
        return self.combiner.combine_features(ref_feats.float(), txt)

    def gradcam_layer(self, side: str):
        return gradcam_layer(self.model)

    def describe(self):
        f, p, h = self._dims
        return {"arch": self.arch, "feature_dim": f, "projection_dim": p, "hidden_dim": h}
