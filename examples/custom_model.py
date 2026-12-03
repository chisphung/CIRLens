"""Template for plugging your own CIR model into CIRLens.

Load it with ``--plugin examples/custom_model.py`` on both ``cirlens run`` and
``cirlens serve``. The three methods below are all CIRLens needs; every probe,
Grad-CAM map, occlusion map and live text edit is built on them.

This example is a working model, the zero-shot "CLIP sum" baseline with one
change (a prompt before the text), so you can run it as is:

    cirlens run --plugin examples/custom_model.py --dataset jsonl --data-root toy_data \\
        --model my_clip_prompt --model-arg arch=ViT-B-32 --out runs/toy_prompt
"""
from typing import List, Optional

import torch
import torch.nn.functional as F

from cirlens import CIRModel, register_model
from cirlens.models.clip_utils import build_clip, gradcam_layer, image_size
from cirlens.models.transforms import CLIP_MEAN, CLIP_STD, build_transform


@register_model("my_clip_prompt")
class MyCLIPPrompt(CIRModel):
    def __init__(self, arch: str = "ViT-B-32", weights: str = "openai",
                 prompt: str = "a photo that", device: Optional[str] = None, precision: str = "fp32"):
        super().__init__(device, precision)  # sets self.device and self.precision
        self.model, self.tokenizer = build_clip(arch, weights)
        self.model.to(self.device)
        self.prompt = prompt
        # PIL image -> (C, H, W) tensor. CIRLens passes images as stored on disk (any mode).
        self.transform = build_transform("clip", image_size(self.model))
        # Used to show the model's input view next to Grad-CAM maps.
        self.pixel_mean, self.pixel_std = CLIP_MEAN, CLIP_STD

    # Candidate images -> (B, D). CIRLens L2-normalizes the output.
    def encode_gallery(self, pixels: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.model.encode_image(pixels).float(), dim=-1)

    # Reference images -> whatever compose() needs (a tensor or a dict of tensors,
    # batch first). Here the same embedding as the gallery side.
    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.encode_gallery(pixels)

    # Reference features + texts -> (B, D) composed queries.
    # Do not wrap this in torch.no_grad(): Grad-CAM needs gradients.
    def compose(self, ref_feats: torch.Tensor, texts: List[str]) -> torch.Tensor:
        tokens = self.tokenizer([f"{self.prompt} {t}".strip() for t in texts]).to(self.device)
        txt = F.normalize(self.model.encode_text(tokens).float(), dim=-1)
        return F.normalize(ref_feats.float() + txt, dim=-1)

    # Optional: the module Grad-CAM hooks. Without it, the viewer uses occlusion maps.
    def gradcam_layer(self, side: str):
        return gradcam_layer(self.model)
