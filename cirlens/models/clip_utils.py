"""Helpers for CLIP-based models built with open_clip."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

_OPENAI_EXTRA_KEYS = ("input_resolution", "context_length", "vocab_size")


def load_state_dict(path: str, key: Optional[str] = None) -> dict:
    """Load a CLIP state dict from a plain checkpoint, a wrapped one or an OpenAI JIT archive."""
    import torch

    path = str(Path(path).expanduser())
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except RuntimeError:
        ckpt = None
    if ckpt is None or isinstance(ckpt, torch.jit.ScriptModule):
        ckpt = torch.jit.load(path, map_location="cpu").state_dict()
    if isinstance(ckpt, dict) and key and key in ckpt:
        ckpt = ckpt[key]
    elif isinstance(ckpt, dict):
        for k in ("CLIP", "state_dict", "model"):
            if k in ckpt and isinstance(ckpt[k], dict):
                ckpt = ckpt[k]
                break
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ckpt.items()}
    for k in _OPENAI_EXTRA_KEYS:
        sd.pop(k, None)
    return sd


def build_clip(arch: str, weights: Optional[str] = "openai"):
    """Create an open_clip model.

    ``weights`` is an open_clip pretrained tag (such as 'openai' or
    'laion2b_s34b_b79k') or a path to a checkpoint in OpenAI's format,
    for example a CLIP4Cir fine-tuned CLIP or ``~/.cache/clip/RN50x4.pt``.
    """
    import open_clip

    if weights and Path(str(weights)).expanduser().exists():
        model = open_clip.create_model(arch, pretrained=None, force_quick_gelu=True)
        sd = load_state_dict(weights)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"checkpoint {weights} does not match {arch}: "
                f"missing {missing[:5]}, unexpected {unexpected[:5]}"
            )
    else:
        model = open_clip.create_model(arch, pretrained=weights or None)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(arch)
    return model, tokenizer


def image_size(model) -> int:
    size = getattr(model.visual, "image_size", 224)
    if isinstance(size, (tuple, list)):
        size = size[0]
    return int(size)


def gradcam_layer(model):
    """Last spatial layer of a CLIP image tower.

    For a ResNet it is ``layer4``, whose output feeds the attention pool. For a
    ViT it is the second-to-last block: the pooled token reads the patch tokens
    in the last block, so the last block's own patch outputs get no gradient.
    """
    visual = model.visual
    if hasattr(visual, "layer4"):
        return visual.layer4
    blocks = getattr(getattr(visual, "transformer", None), "resblocks", None)
    if blocks is not None and len(blocks) >= 2:
        return blocks[-2]
    trunk = getattr(visual, "trunk", None)  # timm towers
    if trunk is not None and hasattr(trunk, "blocks") and len(trunk.blocks) >= 2:
        return trunk.blocks[-2]
    return None
