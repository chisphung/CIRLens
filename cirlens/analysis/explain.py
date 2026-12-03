"""Explanations computed for one query on request: Grad-CAM, occlusion maps, word attributions.

All three explain the same number, the retrieval score ``s = q . g`` between
the composed query q and a gallery image g.

* Reference side: which parts of the reference image raise s.
* Target side: which parts of the candidate image raise s, with q fixed.

Grad-CAM needs ``model.gradcam_layer(side)``. Occlusion works for any model:
it hides one window of the image at a time with the model's mean color and
records how much the score drops.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np

from . import textops


def _normalize(x):
    import torch.nn.functional as F

    return F.normalize(x.float(), dim=-1)


def input_view(model, pixels) -> "Image.Image":
    """The model's input (after resizing, cropping and padding) as a PIL image."""
    from PIL import Image

    x = pixels[0].detach().float().cpu().numpy()
    mean = np.array(model.pixel_mean, dtype=np.float32)[:, None, None]
    std = np.array(model.pixel_std, dtype=np.float32)[:, None, None]
    x = np.clip((x * std + mean) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(x.transpose(1, 2, 0))


# no_grad, not inference_mode: these vectors are reused as constants in Grad-CAM's backward pass.
def query_vector(model, ref_pixels, text: str):
    import torch

    with torch.no_grad():
        return _normalize(model.compose(model.encode_reference(ref_pixels), [text]))[0]


def gallery_vector(model, pixels):
    import torch

    with torch.no_grad():
        return _normalize(model.encode_gallery(pixels))[0]


def _cam(act, grad) -> np.ndarray:
    """Class activation map with per-location weights relu(grad) * activation.

    This is the LayerCAM form (Jiang et al., 2021) of Grad-CAM. Plain Grad-CAM
    averages the gradient over the whole map first, which often cancels out
    for CLIP's attention-pooled features and leaves an empty map.
    """
    import torch

    if act.dim() == 4:  # (1, C, h, w)
        cam = torch.relu((torch.relu(grad) * act).sum(1))[0]
        return cam.detach().float().cpu().numpy()
    if act.dim() == 3:  # tokens, batch-first (1, N, C) or sequence-first (N, 1, C)
        if act.shape[0] == 1:
            a, g = act[0], grad[0]
        elif act.shape[1] == 1:
            a, g = act[:, 0], grad[:, 0]
        else:
            raise ValueError(f"cannot read token layout {tuple(act.shape)}")
        n = a.shape[0]
        side = int(np.floor(np.sqrt(n)))
        while side > 0 and n - side * side > 8:  # allow a class token and registers
            side -= 1
        if side == 0:
            raise ValueError(f"tokens do not form a square grid ({n})")
        a, g = a[-side * side:], g[-side * side:]
        cam = torch.relu((torch.relu(g) * a).sum(-1)).reshape(side, side)
        return cam.detach().float().cpu().numpy()
    raise ValueError(f"unsupported activation shape {tuple(act.shape)}")


def gradcam(model, side: str, pixels, *, text: Optional[str] = None, other=None) -> Tuple[np.ndarray, float]:
    """Grad-CAM of the retrieval score.

    side="reference": ``pixels`` is the reference, ``text`` the modification
    and ``other`` the (fixed) gallery vector. side="target": ``pixels`` is the
    candidate and ``other`` the (fixed) query vector.
    """
    import torch

    layer = model.gradcam_layer(side)
    if layer is None:
        raise NotImplementedError(f"{type(model).__name__} has no gradcam_layer")
    store = {}

    def hook(_module, _inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        t.retain_grad()
        store["act"] = t

    handle = layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            px = pixels.detach().clone().requires_grad_(True)
            if side == "reference":
                v = _normalize(model.compose(model.encode_reference(px), [text]))[0]
            else:
                v = _normalize(model.encode_gallery(px))[0]
            score = (v * other).sum()
            score.backward()
    finally:
        handle.remove()
    act = store.get("act")
    if act is None or act.grad is None:
        raise RuntimeError("the Grad-CAM layer received no gradient")
    return _cam(act, act.grad), float(score.detach())


def occlusion(score_fn: Callable, pixels, window: float = 0.25, stride: float = 0.125,
              batch: int = 32) -> Tuple[np.ndarray, float]:
    """Score drop when each window is filled with the mean color (0 after normalization)."""
    import torch

    _, _, H, W = pixels.shape
    wh, ww = max(1, int(H * window)), max(1, int(W * window))
    sh, sw = max(1, int(H * stride)), max(1, int(W * stride))
    ys = list(range(0, H - wh + 1, sh))
    xs = list(range(0, W - ww + 1, sw))
    if ys[-1] != H - wh:
        ys.append(H - wh)
    if xs[-1] != W - ww:
        xs.append(W - ww)
    positions = [(y, x) for y in ys for x in xs]
    with torch.inference_mode():
        base = float(score_fn(pixels)[0])
        heat = torch.zeros(H, W)
        count = torch.zeros(H, W)
        for s in range(0, len(positions), batch):
            chunk = positions[s:s + batch]
            x = pixels.repeat(len(chunk), 1, 1, 1)
            for j, (y0, x0) in enumerate(chunk):
                x[j, :, y0:y0 + wh, x0:x0 + ww] = 0.0
            drops = base - score_fn(x).float().cpu()
            for j, (y0, x0) in enumerate(chunk):
                heat[y0:y0 + wh, x0:x0 + ww] += drops[j]
                count[y0:y0 + wh, x0:x0 + ww] += 1
    return (heat / count.clamp(min=1)).numpy(), base


def occlusion_reference(model, ref_pixels, text: str, gallery_vec, **kw):
    def score(x):
        q = _normalize(model.compose(model.encode_reference(x), [text] * len(x)))
        return q @ gallery_vec

    return occlusion(score, ref_pixels, **kw)


def occlusion_target(model, pixels, query_vec, **kw):
    def score(x):
        return _normalize(model.encode_gallery(x)) @ query_vec

    return occlusion(score, pixels, **kw)


def word_attribution(model, ref_pixels, text: str, gallery_vec) -> List[dict]:
    """Score drop when each word is removed (positive = the word supports the match)."""
    import torch

    variants = textops.drop_each_word(text)
    if not variants:
        return []
    with torch.inference_mode():
        ref = model.encode_reference(ref_pixels)
        base = float(_normalize(model.compose(ref, [text]))[0] @ gallery_vec)
        texts = [v for _, v in variants]
        from ..models.base import feats_expand

        q = _normalize(model.compose(feats_expand(ref, len(texts)), texts))
        scores = (q @ gallery_vec).float().cpu().numpy()
    return [{"word": w, "delta": float(base - s)} for (w, _), s in zip(variants, scores)]


# -- rendering ------------------------------------------------------------------

_INFERNO = [(0, 0, 4), (40, 11, 84), (101, 21, 110), (159, 42, 99), (212, 72, 66),
            (245, 125, 21), (250, 193, 39), (252, 255, 164)]


def _lut() -> np.ndarray:
    anchors = np.array(_INFERNO, dtype=np.float32)
    pos = np.linspace(0, 255, len(anchors))
    x = np.arange(256)
    return np.stack([np.interp(x, pos, anchors[:, c]) for c in range(3)], 1).astype(np.uint8)


_LUT = _lut()


def overlay(view, heat: np.ndarray, alpha: float = 0.7):
    """Blend a heat map over the model's input view; cold areas stay unchanged.

    Returns the blended image and the largest heat value (the color scale).
    """
    from PIL import Image

    h = np.maximum(np.asarray(heat, dtype=np.float32), 0)
    top = float(h.max()) if h.size else 0.0
    norm = h / top if top > 0 else np.zeros_like(h)
    small = Image.fromarray((np.clip(norm, 0, 1) * 255).astype(np.uint8))
    up = np.asarray(small.resize(view.size, Image.BILINEAR)).astype(np.float32) / 255.0
    colored = _LUT[(up * 255).astype(np.uint8)].astype(np.float32)
    base = np.asarray(view.convert("RGB")).astype(np.float32)
    a = (alpha * up)[..., None]
    out = base * (1 - a) + colored * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)), top
