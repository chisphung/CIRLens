"""Zero-shot baseline: the sum of CLIP image and text embeddings.

The composed query is ``normalize((1 - w) * img + w * txt)`` with both
embeddings L2-normalized first; ``text_weight`` w = 0.5 is the plain sum.
w = 0 gives image-only retrieval and w = 1 text-only retrieval.
"""
from __future__ import annotations

from typing import List, Optional

from ..registry import register_model
from .base import CIRModel
from .clip_utils import build_clip, gradcam_layer, image_size
from .transforms import CLIP_MEAN, CLIP_STD, build_transform


@register_model("clip_sum")
class CLIPSum(CIRModel):
    def __init__(self, arch: str = "ViT-B-32", weights: Optional[str] = "openai",
                 text_weight: float = 0.5, transform: str = "clip",
                 device: Optional[str] = None, precision: str = "fp32"):
        super().__init__(device, precision)
        self.arch, self.weights, self.text_weight = arch, weights, float(text_weight)
        self.model, self.tokenizer = build_clip(arch, weights)
        self.model.to(self.device)
        self.pixel_mean, self.pixel_std = CLIP_MEAN, CLIP_STD
        self.transform = build_transform(transform, image_size(self.model))

    def encode_gallery(self, pixels):
        import torch.nn.functional as F

        return F.normalize(self.model.encode_image(pixels).float(), dim=-1)

    def encode_reference(self, pixels):
        return self.encode_gallery(pixels)

    def compose(self, ref_feats, texts: List[str]):
        import torch.nn.functional as F

        tokens = self.tokenizer(list(texts)).to(self.device)
        txt = F.normalize(self.model.encode_text(tokens).float(), dim=-1)
        w = self.text_weight
        return F.normalize((1 - w) * ref_feats.float() + w * txt, dim=-1)

    def gradcam_layer(self, side: str):
        return gradcam_layer(self.model)

    def describe(self):
        return {"arch": self.arch, "weights": str(self.weights), "text_weight": self.text_weight}
