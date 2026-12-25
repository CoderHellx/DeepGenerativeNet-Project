"""Image grids: rows are faces, columns are the original and every method.

Smile is shown at the matched strength from comparison.csv. Eyeglasses and hat
are shown where half of the faces that lacked the attribute got it, or at the
strongest tested edit when a method never gets there. Faces are the first test faces, not hand-picked ones. ``--real`` renders CelebAMask-HQ
inversions into an ignored folder, as the license forbids sharing them.
"""

import argparse
import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from .common import RESULTS, Generator
from .report import NAMES, at_share, load
from .sefa import sefa_directions, sefa_vector

SIZE = 224


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def tile(image):
    x = F.interpolate((image + 1) * 127.5, (SIZE, SIZE), mode="area")
    return x.clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy()


@torch.no_grad()
def grid(gen, ws, columns, path):
    canvas = Image.new("RGB", (SIZE * (len(columns) + 1), 26 + SIZE * len(ws)), "white")
    draw = ImageDraw.Draw(canvas)
    for c, (name, shift) in enumerate([("Original", 0.0)] + columns):
        draw.text((SIZE * c + SIZE // 2, 13), name, fill="black", font=font(11), anchor="mm")
        for r, w in enumerate(ws.split(1)):
            canvas.paste(Image.fromarray(tile(gen.forward(w + shift))), (SIZE * c, 26 + SIZE * r))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    print(path)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--real", action="store_true")
    args.add_argument("--faces", type=int, default=6)
    a = args.parse_args()
    gen = Generator("cuda")
    sefa, suffix = sefa_directions(gen.G), "_real" if a.real else ""
    runs = load(f"eval{suffix}")
    rows = list(csv.DictReader(open(RESULTS / f"comparison{suffix}.csv")))
    for attribute in dict.fromkeys(r["attribute"] for r in rows):
        columns = []
        for r in rows:
            if r["attribute"] != attribute:
                continue
            info = json.loads((RESULTS / f"eval{suffix}" / f"{attribute}_{r['method']}.json").read_text())
            if r["method"].startswith("sefa"):
                vector = sefa_vector(sefa, info["index"], info["layers"])
            else:
                vector = torch.load(RESULTS / "directions" / f"{attribute}_{r['method']}.pt", weights_only=True).cuda()
            alpha, name = float(r["alpha"]), NAMES[r["method"]]
            if attribute != "smile":
                run = runs[attribute, r["method"]]
                half = at_share(run, 0.5)
                alpha = run["alphas"][-1] if half is None else half["alpha"]
                name += " (50%)" if half else f" (max {100 * run['faces']['present'][-1, ~run['had']].mean():.0f}%)"
            columns.append((name, info["sign"] * alpha * vector))
        seeds = info["seeds"][: a.faces]
        if a.real:
            from .real_faces import DATA

            ws = torch.cat([torch.load(DATA / "w" / f"{s}.pt", weights_only=True) for s in seeds]).cuda()
            grid(gen, ws, columns, RESULTS / "real_private" / f"{attribute}.png")
        else:
            grid(gen, gen.sample_w(seeds), columns, RESULTS / f"{attribute}_comparison.png")


if __name__ == "__main__":
    main()
