"""The model interface.

A CIR model in CIRLens is three functions:

* ``encode_gallery(pixels)`` embeds candidate images (the target side);
* ``encode_reference(pixels)`` embeds reference images in whatever form
  ``compose`` needs (pooled features, patch tokens, a dict of tensors, ...);
* ``compose(ref_feats, texts)`` returns the composed query embeddings.

Scores are dot products of L2-normalized query and gallery embeddings.
Everything else in CIRLens (ranks, probes, Grad-CAM, occlusion maps, live
text edits) is built on these three functions, so a new architecture only has
to implement them. Optional hooks unlock more:

* ``gradcam_layer(side)`` returns the module whose activations Grad-CAM uses.
  Without it, the "explain" button falls back to occlusion maps.

Models must not wrap their forward passes in ``torch.no_grad()``: the runner
disables gradients itself, and Grad-CAM needs them.

Reference features may be a tensor or a dict of tensors, as long as the first
dimension is the batch.
"""
from __future__ import annotations

import contextlib
from typing import Any, Callable, Dict, List, Optional, Sequence


class CIRModel:
    #: registry name, set by ``@register_model``
    name: str = "model"
    #: callable mapping a PIL image to a (C, H, W) tensor; set in ``__init__``
    transform: Optional[Callable] = None
    #: per-channel normalization of ``transform`` (used to display the model's input view)
    pixel_mean: Sequence[float] = (0.0, 0.0, 0.0)
    pixel_std: Sequence[float] = (1.0, 1.0, 1.0)

    def __init__(self, device: Optional[str] = None, precision: str = "fp32"):
        import torch

        if device in (None, "auto"):
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if precision not in ("fp32", "fp16", "bf16"):
            raise ValueError("precision must be fp32, fp16 or bf16")
        self.precision = precision

    # -- required -----------------------------------------------------------
    def encode_gallery(self, pixels):
        """(B, C, H, W) -> (B, D) embeddings of candidate images."""
        raise NotImplementedError

    def compose(self, ref_feats, texts: List[str]):
        """Reference features for B queries + B texts -> (B, D) query embeddings."""
        raise NotImplementedError

    # -- optional -----------------------------------------------------------
    def encode_reference(self, pixels):
        """(B, C, H, W) -> reference features consumed by :meth:`compose`."""
        return self.encode_gallery(pixels)

    def gradcam_layer(self, side: str):
        """Module hooked by Grad-CAM. ``side`` is "reference" or "target"."""
        return None

    def describe(self) -> Dict[str, Any]:
        """Extra information stored in the results bundle."""
        return {}

    # -- helpers ------------------------------------------------------------
    def autocast(self):
        import torch

        if self.precision == "fp32" or self.device.type != "cuda":
            return contextlib.nullcontext()
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return torch.autocast("cuda", dtype=dtype)


# -- utilities for reference features that may be tensors or dicts -------------

def feats_index(feats, idx):
    if isinstance(feats, dict):
        return {k: v[idx] for k, v in feats.items()}
    return feats[idx]


def feats_to(feats, device, dtype=None):
    import torch

    if isinstance(feats, dict):
        return {k: feats_to(v, device, dtype) for k, v in feats.items()}
    # Non-blocking copies are only safe host -> device; a non-blocking copy to
    # the CPU can be read before it has finished.
    out = feats.to(device, non_blocking=torch.device(device).type == "cuda")
    if dtype is not None and out.is_floating_point():
        out = out.to(dtype)
    return out


def feats_cat(chunks: List):
    import torch

    if isinstance(chunks[0], dict):
        return {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    return torch.cat(chunks)


def feats_expand(feats, n: int):
    if isinstance(feats, dict):
        return {k: feats_expand(v, n) for k, v in feats.items()}
    return feats.expand(n, *feats.shape[1:])
