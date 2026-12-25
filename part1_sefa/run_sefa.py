"""Part 1 figures and table: SeFa, the global baseline.

SeFa takes the directions straight from the generator weights, without training
(Shen & Zhou, 2021). The factorization is part4_full_method/src/sefa.py, and the
direction numbers come from Part 4's search on validation faces, so all parts
share one generator and the same faces. Run from the repository root, after
Part 4's weights are in place:

    python part1_sefa/run_sefa.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "part4_full_method"))

from src.common import RESULTS as PART4_RESULTS  # noqa: E402
from src.common import Generator  # noqa: E402
from src.figures import grid  # noqa: E402
from src.report import NAMES, load  # noqa: E402
from src.sefa import sefa_directions, sefa_vector  # noqa: E402

OUT = ROOT / "results"
FACES = [100, 101, 103, 104]  # 102 has artifacts before any edit (see Part 2)
METHODS = ("sefa", "sefa_layers")


def overview(gen, directions):
    """What the strongest directions do in both signs, all layers, one face."""
    w = gen.sample_w([100])
    for name, alpha in (("minus", -3.0), ("plus", 3.0)):
        columns = [(f"direction {i}", alpha * directions[i]) for i in range(12)]
        grid(gen, w, columns, OUT / f"directions_{name}.png")


def strips(gen, directions):
    ws = gen.sample_w(FACES)
    for attribute in ("smile", "eyeglasses", "hat"):
        for method in METHODS:
            info = json.loads((PART4_RESULTS / "eval" / f"{attribute}_{method}.json").read_text())
            vector = info["sign"] * sefa_vector(directions, info["index"], info["layers"])
            columns = [(f"alpha {a:g}", a * vector) for a in (1, 2, 3, 5)]
            grid(gen, ws, columns, OUT / f"{attribute}_{method}.png")


def table():
    lines = []
    for folder, title in (("eval", "64 generated faces"), ("eval_real", "32 inverted CelebAMask-HQ photos")):
        runs = load(folder)
        if not runs:
            continue
        lines += [f"### {title}\n",
                  "| Attribute | Version | Direction | Layers | alpha | Inside change (MSE x1000) | Outside change (MSE x1000) | FaceNet | CLIP gain | Added |",
                  "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for attribute in ("smile", "eyeglasses", "hat"):
            for method in METHODS:
                run = runs[attribute, method]
                f = run["faces"]
                for i, alpha in enumerate(run["alphas"]):
                    if alpha not in (1, 3, 5):
                        continue
                    added = "n/a" if attribute == "smile" else f"{100 * f['present'][i, ~run['had']].mean():.0f}%"
                    lo, hi = run["layers"]
                    lines.append(f"| {attribute} | {NAMES[method]} | {run['index']} | {lo}-{hi - 1} | {run['sign'] * alpha:+g} | "
                                 f"{1000 * f['inside'][i].mean():.1f} | {1000 * f['outside'][i].mean():.1f} | "
                                 f"{f['id_facenet'][i].mean():.3f} | {f['gain'][i].mean():+.3f} | {added} |")
        lines.append("")
    (OUT / "metrics.md").write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    OUT.mkdir(exist_ok=True)
    gen = Generator("cuda")
    directions = sefa_directions(gen.G)
    gram = directions @ directions.T
    assert np.allclose(gram.cpu().numpy(), np.eye(len(directions)), atol=1e-3), "directions are not orthonormal"
    overview(gen, directions)
    strips(gen, directions)
    table()


if __name__ == "__main__":
    main()
