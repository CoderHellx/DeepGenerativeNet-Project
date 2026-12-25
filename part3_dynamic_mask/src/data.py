"""Download a small pool of real CelebAMask-HQ photos from the Hugging Face mirror."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import requests

ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=v-xchen-v/celebamask_hq&config=default&split=train"
)


def _session() -> requests.Session:
    session = requests.Session()
    session.headers["User-Agent"] = "cs485-part3-building-blocks"
    return session


def download_pool(cache_dir: Path, count: int = 120) -> list[Path]:
    """Save ``count`` CelebAMask-HQ training images. Skips files already on disk."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    session = _session()
    saved: list[Path] = []
    offset = 0
    print(f"downloading {count} CelebAMask-HQ images into {cache_dir}", flush=True)
    while len(saved) < count:
        response = session.get(f"{ROWS_URL}&offset={offset}&length=100", timeout=120)
        response.raise_for_status()
        rows = response.json().get("rows", [])
        if not rows:
            break
        for row in rows:
            index = int(row["row_idx"])
            path = cache_dir / f"{index:05d}.jpg"
            if not path.is_file() or path.stat().st_size < 1000:
                image_url = row["row"]["image"]["src"]
                payload = session.get(image_url, timeout=60)
                payload.raise_for_status()
                path.write_bytes(payload.content)
            saved.append(path)
            if len(saved) % 20 == 0 or len(saved) == count:
                print(f"  images on disk: {len(saved)}/{count}", flush=True)
            if len(saved) >= count:
                break
        offset += 100
    return saved


def read_rgb(path: Path, size: int = 512) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb


def write_rgb(path: Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])


def load_selection(path: Path) -> dict | None:
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
