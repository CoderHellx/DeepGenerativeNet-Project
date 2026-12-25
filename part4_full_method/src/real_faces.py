"""The same comparison on real photos and human-labeled masks from CelebAMask-HQ.

1. ``select``  photos labeled as not smiling, without eyeglasses and without a hat.
2. ``invert``  each photo into StyleGAN2's W+ space by optimization.
3. ``edit``    apply the directions learned on generated faces, with the sign
               (and SeFa index) already chosen there. Nothing is tuned on photos.

Metrics compare the edit with the inverted photo, so the inversion error, which
is the same for every method, is reported separately. The original face's
region comes from the dataset's annotation instead of the parser.

The dataset license forbids redistributing the images: photos, inversions and
anything rendered from them stay in ignored folders.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .common import ATTRIBUTES, PART4, RESULTS, ArcFace, Generator, Parser
from .evaluate import STRENGTHS, Judges, describe, gain, measure
from .sefa import sefa_directions, sefa_vector

DATA = PART4 / "data" / "celebamask_hq"
ZIP = DATA / "CelebAMask-HQ.zip"
CLASSES = ["skin", "l_brow", "r_brow", "l_eye", "r_eye", "eye_g", "l_ear", "r_ear", "ear_r", "nose",
           "mouth", "u_lip", "l_lip", "neck", "neck_l", "cloth", "hair", "hat"]


def select(count: int, seed: int = 0, path=ZIP) -> list[int]:
    with zipfile.ZipFile(path) as z:
        lines = z.read("CelebAMask-HQ/CelebAMask-HQ-attribute-anno.txt").decode().splitlines()
    names = lines[1].split()
    wanted = [names.index(n) for n in ("Smiling", "Eyeglasses", "Wearing_Hat")]
    rows = [line.split() for line in lines[2:] if line.strip()]
    keep = [int(r[0].split(".")[0]) for r in rows if all(r[1 + k] == "-1" for k in wanted)]
    return sorted(np.random.RandomState(seed).choice(keep, count, replace=False).tolist())


def load(z, index: int, device):
    photo = Image.open(io.BytesIO(z.read(f"CelebAMask-HQ/CelebA-HQ-img/{index}.jpg"))).convert("RGB")
    image = torch.from_numpy(np.asarray(photo).copy()).to(device).permute(2, 0, 1)[None].float() / 127.5 - 1
    parse = np.zeros((512, 512), np.int64)
    names = set(z.namelist())
    for class_id, name in enumerate(CLASSES, 1):
        path = f"CelebAMask-HQ/CelebAMask-HQ-mask-anno/{index // 2000}/{index:05d}_{name}.png"
        if path in names:
            parse[np.asarray(Image.open(io.BytesIO(z.read(path))).convert("L")) > 127] = class_id
    return image, torch.from_numpy(parse).to(device)[None]


def invert(gen, lpips, arcface, photo, average, steps=300):
    """LPIPS + pixel + identity loss, kept close to one shared w so the result stays editable."""
    base = average.clone().requires_grad_(True)
    offset = torch.zeros(1, gen.num_ws, 512, device=gen.device, requires_grad=True)
    optimizer = torch.optim.Adam([{"params": [base], "lr": 0.05}, {"params": [offset], "lr": 0.02}])
    target = F.interpolate(photo, (256, 256), mode="area")
    with torch.no_grad():
        person = arcface(photo)
    for step in range(steps):
        scale = min(1.0, (steps - step) / (0.25 * steps))
        optimizer.param_groups[0]["lr"], optimizer.param_groups[1]["lr"] = 0.05 * scale, 0.02 * scale
        full = gen.forward(base + offset)
        image = F.interpolate(full, (256, 256), mode="area")
        loss = lpips(image, target).mean() + 0.5 * F.mse_loss(image, target) + 2e-3 * offset.square().sum(2).mean()
        loss = loss + 0.3 * (1 - (arcface(full) * person).sum())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return (base + offset).detach(), loss.item()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--faces", type=int, default=32)
    args.add_argument("--steps", type=int, default=300)
    args.add_argument("--invert-only", action="store_true")
    a = args.parse_args()
    device = "cuda"
    models = Generator(device), Parser(device), ArcFace(device)
    gen, parser, arcface = models
    judges = Judges(device)
    judges.lpips.requires_grad_(False)
    average = gen.sample_w(range(10_000, 14_096), psi=1.0).mean((0, 1), keepdim=True)
    (DATA / "w").mkdir(exist_ok=True)

    ws, parses, quality = [], [], []
    with zipfile.ZipFile(ZIP) as z:
        for index in select(a.faces):
            photo, parse = load(z, index, device)
            path = DATA / "w" / f"{index}.pt"
            if not path.exists():
                torch.save(invert(gen, judges.lpips, arcface, photo, average, a.steps)[0].cpu(), path)
            w = torch.load(path, weights_only=True).to(device)
            with torch.no_grad():
                image = gen.forward(w)
                small = [F.interpolate(x, (256, 256), mode="area") for x in (photo, image)]
                quality.append(dict(
                    index=index,
                    lpips=judges.lpips(*small).item(),
                    id_arcface=(arcface(photo) * arcface(image)).sum().item(),
                    id_facenet=(judges.identity(photo) * judges.identity(image)).sum().item(),
                    parser_agreement=(parser(image) == parse).float().mean().item(),
                ))
            print(quality[-1], flush=True)
            ws.append(w)
            parses.append(parse)
    out = RESULTS / "eval_real"
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / "inversion.json").write_text(json.dumps(quality, indent=1))
    if a.invert_only:
        return

    ws, sefa = torch.cat(ws), sefa_directions(gen.G)
    for attribute in ATTRIBUTES:
        originals = [describe(models, judges, w, attribute) for w in ws.split(1)]
        for original, parse in zip(originals, parses):
            original["parse"] = parse
        for source in sorted((RESULTS / "eval").glob(f"{attribute}_*.json")):
            info, target = json.loads(source.read_text()), out / source.name
            if target.exists():
                continue
            if info["method"].startswith("sefa"):
                vector = sefa_vector(sefa, info["index"], info["layers"])
            else:
                vector = torch.load(RESULTS / "directions" / f"{source.stem}.pt", weights_only=True).to(device)
            grid = {s: measure(models, judges, ws, vector, info["sign"] * s, attribute, originals) for s in STRENGTHS}
            print(source.stem, [round(gain(r), 3) for r in grid.values()], flush=True)
            info.update(seeds=[q["index"] for q in quality], grid=grid)
            target.write_text(json.dumps(info))


if __name__ == "__main__":
    main()
