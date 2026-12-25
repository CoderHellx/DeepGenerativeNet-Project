"""Pretrained BiSeNet face parser (CelebAMask-HQ, 19 classes)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .bisenet import BiSeNet

INPUT_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

WEIGHT_URL = (
    "https://huggingface.co/ManyOtherFunctions/face-parse-bisent"
    "/resolve/main/79999_iter.pth"
)


def ensure_bisenet_weights(path: Path) -> Path:
    path = Path(path)
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    import requests

    tmp = path.with_suffix(".pth.part")
    with requests.get(WEIGHT_URL, stream=True, timeout=120) as response:
        response.raise_for_status()
        with tmp.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    handle.write(chunk)
    tmp.replace(path)
    return path


class FaceParser:
    """Run the pretrained BiSeNet and return a class map at the image size."""

    def __init__(self, weight_path: Path, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        weight_path = ensure_bisenet_weights(Path(weight_path))
        net = BiSeNet(n_classes=19)
        state = torch.load(weight_path, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if isinstance(state, dict):
            state = {key.replace("module.", "", 1): value for key, value in state.items()}
        net.load_state_dict(state)
        net.to(self.device)
        net.eval()
        self.net = net
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device)
        self._mean = mean.view(1, 3, 1, 1)
        self._std = std.view(1, 3, 1, 1)

    @torch.no_grad()
    def parse(self, image_rgb: np.ndarray) -> np.ndarray:
        """Parse an RGB uint8 image. Returns an int64 class map, same H×W."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError("expected an RGB image")
        height, width = image_rgb.shape[:2]
        resized = cv2.resize(image_rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(resized).to(self.device)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0).float() / 255.0
        tensor = (tensor - self._mean) / self._std
        logits = self.net(tensor)[0]
        parsing = logits.argmax(dim=1)[0].detach().cpu().numpy().astype(np.int64)
        if (height, width) != (INPUT_SIZE, INPUT_SIZE):
            parsing = cv2.resize(parsing, (width, height), interpolation=cv2.INTER_NEAREST)
        return parsing
