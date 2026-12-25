"""Starting directions for attributes most faces do not have (eyeglasses, hat).

A localization loss never says what to add. From a random start it settles on
an edit that is already possible in the region: opening and closing the eyes.
So generated faces are split by the same BiSeNet parser into with / without the
attribute, and the start is the difference of their mean w. No labels are used.
"""

import torch

from .common import ATTRIBUTES, RESULTS, Generator, Parser, class_mask

COUNT, PRESENT = 2400, 0.01
FILE = RESULTS / "warm_start.pt"


@torch.no_grad()
def collect(gen, parser):
    ws, areas = [], []
    for i in range(0, COUNT, 4):
        w = gen.sample_w(range(3_000_000 + i, 3_000_004 + i))
        parse = parser(gen.forward(w))
        ws.append(w[:, 0].cpu())
        areas.append(torch.stack([class_mask(parse, [c]).mean((1, 2)) for c in range(19)], 1).cpu())
    return torch.cat(ws), torch.cat(areas)


def save_as_baseline(out):
    """The start itself is evaluated too: a plain global direction."""
    (RESULTS / "directions").mkdir(parents=True, exist_ok=True)
    for name, direction in out.items():
        torch.save(direction, RESULTS / "directions" / f"{name}_warm.pt")


def main():
    gen, parser = Generator("cuda"), Parser("cuda")
    ws, areas = collect(gen, parser)
    out = {}
    for name, cfg in ATTRIBUTES.items():
        if "warm_id" not in cfg:
            continue
        area = areas[:, cfg["warm_id"]]
        has, lacks = area > PRESENT, area == 0
        difference = ws[has].mean(0) - ws[lacks].mean(0)
        out[name] = (difference / difference.norm())[None]
        print(f"{name}: with {int(has.sum())}, without {int(lacks.sum())}, distance {difference.norm():.2f}", flush=True)
    torch.save(out, FILE)
    save_as_baseline(out)


if __name__ == "__main__":
    main()
