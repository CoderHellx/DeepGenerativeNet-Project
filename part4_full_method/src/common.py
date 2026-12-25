"""Shared models: StyleGAN2 forward pass, BiSeNet parser, ArcFace, dynamic mask."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PART4 = Path(__file__).resolve().parents[1]
REPO = PART4.parent
LELSD_DIR = PART4 / "third_party" / "LELSD"
WEIGHTS = PART4 / "weights"
RESULTS = PART4 / "results"

# LELSD ships NVIDIA's StyleGAN code, which imports dnnlib/torch_utils top-level.
sys.path.insert(0, str(LELSD_DIR / "models" / "stylegan3"))
# Part 3 is used as is: same mask function, same class ids, same BiSeNet. Its
# package is also called "src", so it is loaded under another name.
_part3 = REPO / "part3_dynamic_mask" / "src"
_spec = importlib.util.spec_from_file_location(
    "src_part3", _part3 / "__init__.py", submodule_search_locations=[str(_part3)]
)
sys.modules["src_part3"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sys.modules["src_part3"])

from src_part3 import labels as L  # noqa: E402
from src_part3.bisenet import BiSeNet  # noqa: E402
from src_part3.dynamic_mask import build_dynamic_mask  # noqa: E402

ATTRIBUTES = {
    "smile": {
        "ids": L.SMILE_IDS,
        "zone_ids": L.SMILE_ZONE_IDS,
        "zone_radius": 18,
    },
    "eyeglasses": {
        # Only the attribute's own class is rewarded. With Part 3's ids, which
        # include the eyes, training opens and closes the eyes instead; that
        # version is kept as "part3_ids" for the ablation.
        "ids": [6],
        "part3_ids": L.EYEGLASSES_IDS,
        "warm_id": 6,
        "zone_ids": L.EYEGLASSES_ZONE_IDS,
        "zone_radius": 26,
    },
    "hat": {
        # A hat lands on the hair, which Part 3 keeps out of the face zone, so
        # hair and hat are allowed here, but only above the eyebrows.
        "ids": [18],
        "warm_id": 18,
        "zone_ids": [17, 18],
        "zone_radius": 26,
        "allowed_ids": L.FACE_PART_IDS + [17, 18],
        "above_brows": True,
    },
}
DILATE_RADIUS = 8


class Generator:
    """StyleGAN2-FFHQ. Returns the image and the feature maps LELSD scores."""

    def __init__(self, device: str, path: Path = WEIGHTS / "stylegan2-ffhq-1024x1024.pkl"):
        import legacy
        from torch_utils.ops import bias_act, upfirdn2d

        # The compiled CUDA kernels need a C++ compiler; the reference
        # implementation gives the same output.
        bias_act._init = lambda: False
        upfirdn2d._init = lambda: False
        with open(path, "rb") as handle:
            self.G = legacy.load_network_pkl(handle)["G_ema"].eval().requires_grad_(False).to(device)
        self.device = device
        self.resolutions = self.G.synthesis.block_resolutions
        self.num_ws = self.G.num_ws

    @torch.no_grad()
    def sample_w(self, seeds, psi: float = 0.7) -> torch.Tensor:
        z = np.stack([np.random.RandomState(s).randn(512) for s in seeds]).astype(np.float32)
        return self.G.mapping(torch.from_numpy(z).to(self.device), None, truncation_psi=psi)

    def _block(self, res, index, x, img, ws):
        from torch_utils.ops import upfirdn2d

        block = getattr(self.G.synthesis, f"b{res}")
        opts = dict(noise_mode="const", fused_modconv=True)
        if res == 4:
            first = block.const.unsqueeze(0).repeat(len(ws), 1, 1, 1)
            second = block.conv1(first, ws[:, 0], **opts)
            rgb = block.torgb(second, ws[:, 1], fused_modconv=True)
            return first, second, rgb
        first = block.conv0(x, ws[:, index], **opts)
        second = block.conv1(first, ws[:, index + 1], **opts)
        rgb = block.torgb(second, ws[:, index + 2], fused_modconv=True)
        return first, second, upfirdn2d.upsample2d(img, block.resample_filter) + rgb

    def forward(self, ws: torch.Tensor, features: bool = False):
        """Features are keyed 0..17 like LELSD's ``layer_i``."""
        x = img = None
        feats, index = [], 0
        for res in self.resolutions:
            args = (res, index, x, img, ws)
            if torch.is_grad_enabled() and ws.requires_grad and res >= 64:
                first, x, img = checkpoint(self._block, *args, use_reentrant=False)
            else:
                first, x, img = self._block(*args)
            index += 1 if res == 4 else 2
            if features:
                feats += [first, x]
        return (img.clamp(-1, 1), feats) if features else img.clamp(-1, 1)


class Parser:
    """BiSeNet on [-1, 1] image tensors. Returns (B, 512, 512) class ids."""

    def __init__(self, device: str, path: Path = WEIGHTS / "79999_iter.pth"):
        self.net = BiSeNet(n_classes=19)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval().requires_grad_(False).to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        x = F.interpolate((image + 1) / 2, size=(512, 512), mode="area")
        return self.net((x - self.mean) / self.std)[0].argmax(1)


class ArcFace:
    """Differentiable InsightFace w600k_r50 (the network Part 3 measures with).

    Part 3 aligns with a detector, which has no gradient. FFHQ-style generator
    output is already aligned, so a fixed crop to the ArcFace template is used:
    a similarity fit from the average FFHQ landmarks to the 112 px template.
    """

    FFHQ_1024 = [[384.0, 480.0], [640.0, 480.0], [512.0, 615.0], [414.0, 737.0], [610.0, 737.0]]
    TEMPLATE_112 = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]]

    def __init__(self, device: str, path: Path = WEIGHTS / "w600k_r50.onnx"):
        import onnx
        from onnx2torch import convert

        self.net = convert(onnx.load(str(path))).eval().requires_grad_(False).to(device)
        src = np.asarray(self.TEMPLATE_112)
        dst = np.asarray(self.FFHQ_1024)
        # Similarity transform template -> FFHQ, in grid_sample coordinates.
        rows, target = [], []
        for (x, y), (u, v) in zip(src, dst):
            rows += [[x, -y, 1, 0], [y, x, 0, 1]]
            target += [u, v]
        a, b, tx, ty = np.linalg.lstsq(np.asarray(rows), np.asarray(target), rcond=None)[0]
        grid_y, grid_x = np.mgrid[0:112, 0:112].astype(np.float64)
        u = a * grid_x - b * grid_y + tx
        v = b * grid_x + a * grid_y + ty
        grid = np.stack([(2 * u + 1) / 1024 - 1, (2 * v + 1) / 1024 - 1], axis=-1)
        self.grid = torch.tensor(grid, dtype=torch.float32, device=device)[None]

    def crop(self, image: torch.Tensor) -> torch.Tensor:
        small = F.interpolate(image, size=(256, 256), mode="area")  # anti-alias
        return F.grid_sample(small, self.grid.expand(len(image), -1, -1, -1), align_corners=False)

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(self.crop(image)), dim=1)


def class_mask(parse: torch.Tensor, ids) -> torch.Tensor:
    return torch.isin(parse, torch.tensor(ids, device=parse.device)).float()


def training_mask(parse_orig, parse_edit, attribute: str, mode: str) -> torch.Tensor:
    """(B, 1, 512, 512) mask for the localization loss.

    ``lelsd``       official LELSD: average of the original and edited class masks.
    ``dynamic``     Part 3: dilate(M_orig U M_edit) restricted to the facial zone.
    ``part3``       the same, but the eyes also count as the attribute.
    ``fixed``       the same, but from the original face only (the proposal's ablation).
    """
    cfg = ATTRIBUTES[attribute]
    ids = cfg["part3_ids"] if mode == "part3" else cfg["ids"]
    if mode == "lelsd":
        return (0.5 * class_mask(parse_orig, ids) + 0.5 * class_mask(parse_edit, ids))[:, None]
    if mode not in ("dynamic", "fixed", "part3"):
        raise ValueError(mode)
    out = []
    for o, e in zip(parse_orig.cpu().numpy(), parse_edit.cpu().numpy()):
        masks = build_dynamic_mask(o, e, ids, cfg["zone_ids"], DILATE_RADIUS, cfg["zone_radius"],
                                   cfg.get("allowed_ids", L.FACE_PART_IDS))
        mask = masks["static" if mode == "fixed" else "dynamic"].copy()
        brows = np.where(np.isin(o, [2, 3]))[0]
        if cfg.get("above_brows") and len(brows):
            mask[int(brows.mean()):] = False
        out.append(mask)
    return torch.from_numpy(np.stack(out)).float().to(parse_orig.device)[:, None]


def localization_loss(feats_orig, feats_edit, mask) -> torch.Tensor:
    """LELSD objective: minus the share of feature change that falls inside the mask."""
    total, layers = 0.0, range(1, 18)
    for i in layers:
        res = feats_edit[i].shape[-1]
        m = mask if res == mask.shape[-1] else F.interpolate(mask, (res, res), mode="bilinear", align_corners=True)
        diff = (feats_orig[i] - feats_edit[i]).square().mean(1)
        total = total - (diff * m[:, 0]).sum((1, 2)) / (diff.sum((1, 2)) + 1e-6)
    return (total / len(layers)).mean()
