"""Generated faces for the Part 3 demo, so the repository holds no dataset photos.

Part 3's own rules pick the subject, the glasses donor and the other person
from 120 StyleGAN2 samples. Samples with a second face, or with the eyes away from
FFHQ's aligned position, are dropped first, because pasting glasses needs one eye
pair. The subject's mouth is closed, since the demo adds the smile. After this, run part3_dynamic_mask/scripts/run_demo.py.
"""

import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import REPO, WEIGHTS, Generator  # registers src_part3

from src_part3.data import read_rgb, write_rgb  # isort: skip
from src_part3.parser import FaceParser  # isort: skip
from src_part3.pipeline import choose_faces  # isort: skip

SEEDS = range(3000, 3120)  # not used for training, validation or testing


def single_face(parse):
    ys, xs = np.where(np.isin(parse, [4, 5, 6]))
    return len(xs) > 0 and 110 < xs.min() and xs.max() < 402 and 180 < ys.min() and ys.max() < 320


@torch.no_grad()
def main():
    gen = Generator("cuda")
    out = REPO / "part3_dynamic_mask" / "data" / "examples"
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for seed in SEEDS:
            x = F.interpolate((gen.forward(gen.sample_w([seed])) + 1) * 127.5, (512, 512), mode="area")
            paths.append(Path(folder) / f"{seed}.png")
            write_rgb(paths[-1], x.clamp(0, 255).byte()[0].permute(1, 2, 0).cpu().numpy().astype(np.uint8))
        parser = FaceParser(WEIGHTS / "79999_iter.pth")
        parses = {path: parser.parse(read_rgb(path)) for path in paths}
        # Closed mouth: no inner-mouth pixels. Donors are exempt.
        paths = [p for p in paths if single_face(parses[p])
                 and ((parses[p] == 6).sum() >= 2500 or (parses[p] == 11).sum() == 0)]
        picked = choose_faces(parser, paths)
        for key, name in (("subject", "subject"), ("donor", "glasses_donor"), ("other", "other_identity")):
            write_rgb(out / f"{name}.jpg", read_rgb(picked[key]))
            print(name, "seed", picked[key].stem)


if __name__ == "__main__":
    main()
