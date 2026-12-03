"""Resized copies of dataset images, cached on disk. The dataset itself is never modified."""
from __future__ import annotations

import hashlib
import io
import os
import threading
from pathlib import Path
from typing import Optional

SIZES = {"thumb": (256, 82), "view": (512, 86), "zoom": (1024, 90)}


def cache_dir() -> Path:
    base = os.environ.get("CIRLENS_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "cirlens")
    p = Path(base) / "images"
    p.mkdir(parents=True, exist_ok=True)
    return p


_PLACEHOLDER = None


def placeholder() -> bytes:
    global _PLACEHOLDER
    if _PLACEHOLDER is None:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (256, 256), (205, 205, 205))
        d = ImageDraw.Draw(img)
        d.line([(0, 0), (255, 255)], fill=(170, 170, 170), width=3)
        d.line([(0, 255), (255, 0)], fill=(170, 170, 170), width=3)
        d.text((88, 120), "image missing", fill=(90, 90, 90))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        _PLACEHOLDER = buf.getvalue()
    return _PLACEHOLDER


def resized(path: Path, size: str) -> Optional[bytes]:
    """JPEG bytes of ``path`` scaled to fit ``size``; None if the file cannot be read."""
    from PIL import Image

    px, quality = SIZES.get(size, SIZES["thumb"])
    try:
        st = path.stat()
    except OSError:
        return None
    key = hashlib.sha1(f"{path}|{st.st_mtime_ns}|{st.st_size}|{px}|{quality}".encode()).hexdigest()
    cached = cache_dir() / key[:2] / f"{key}.jpg"
    if cached.exists():
        return cached.read_bytes()
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((px, px), Image.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality)
    except Exception:
        return None
    data = buf.getvalue()
    cached.parent.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_name(f"{cached.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(cached)
    return data
