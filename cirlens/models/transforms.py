"""Image transforms used by CIR models (CLIP-style resizing and padding variants)."""
from __future__ import annotations

from typing import Sequence

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _to_rgb(image):
    return image.convert("RGB")


class SquarePad:
    """Pad to a square with black borders (CLIP4Cir's 'squarepad')."""

    def __call__(self, image):
        import torchvision.transforms.functional as F

        w, h = image.size
        m = max(w, h)
        hp, vp = int((m - w) / 2), int((m - h) / 2)
        return F.pad(image, [hp, vp, hp, vp], 0, "constant")


class TargetPad:
    """Pad only images whose aspect ratio exceeds ``target_ratio`` (CLIP4Cir's 'targetpad')."""

    def __init__(self, target_ratio: float = 1.25):
        self.target_ratio = target_ratio

    def __call__(self, image):
        import torchvision.transforms.functional as F

        w, h = image.size
        if max(w, h) / min(w, h) < self.target_ratio:
            return image
        scaled = max(w, h) / self.target_ratio
        hp, vp = max(int((scaled - w) / 2), 0), max(int((scaled - h) / 2), 0)
        return F.pad(image, [hp, vp, hp, vp], 0, "constant")


def build_transform(kind: str, size: int, mean: Sequence[float] = CLIP_MEAN,
                    std: Sequence[float] = CLIP_STD, target_ratio: float = 1.25):
    """``kind`` is 'clip' (resize + center crop), 'squarepad' or 'targetpad'."""
    from PIL import Image
    from torchvision import transforms as T

    steps = []
    if kind == "squarepad":
        steps.append(SquarePad())
    elif kind == "targetpad":
        steps.append(TargetPad(target_ratio))
    elif kind != "clip":
        raise ValueError(f"unknown transform {kind!r}; use clip, squarepad or targetpad")
    steps += [
        T.Resize(size, interpolation=Image.BICUBIC),
        T.CenterCrop(size),
        _to_rgb,
        T.ToTensor(),
        T.Normalize(mean, std),
    ]
    return T.Compose(steps)
