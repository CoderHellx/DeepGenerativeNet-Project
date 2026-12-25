"""FID of edited faces against unedited generator samples, at the matched strength.

The reference is 1000 other unedited samples, so "no edit" is the floor: it is
not zero because the two sets hold different faces. Lower is better.
"""

import csv
import json

import numpy as np
import torch
import torch.nn.functional as F
from pytorch_fid.fid_score import calculate_frechet_distance
from pytorch_fid.inception import InceptionV3

from .common import RESULTS, Generator
from .sefa import sefa_directions, sefa_vector

N = 1000
METHODS = ("sefa", "sefa_layers", "warm", "lelsd", "mask", "id", "full")


@torch.no_grad()
def statistics(gen, net, seeds, shift=0.0):
    rows = []
    for i in range(0, len(seeds), 4):
        image = gen.forward(gen.sample_w(seeds[i : i + 4]) + shift)
        x = F.interpolate((image + 1) / 2, (299, 299), mode="area")
        rows.append(net(x)[0].flatten(1).cpu().double().numpy())
    x = np.concatenate(rows)
    # Fewer images than the 2048 features: project to 256 so the covariance has full rank.
    return x


def main():
    gen = Generator("cuda")
    net = InceptionV3([3], resize_input=False).cuda().eval()
    reference = statistics(gen, net, list(range(50_000, 50_000 + N)))
    centre = reference.mean(0)
    basis = np.linalg.svd(reference - centre, full_matrices=False)[2][:256].T

    def fid(x):
        a, b = (reference - centre) @ basis, (x - centre) @ basis
        return calculate_frechet_distance(a.mean(0), np.cov(a.T), b.mean(0), np.cov(b.T))

    seeds = list(range(60_000, 60_000 + N))
    out = [dict(attribute="none", method="no edit", fid=fid(statistics(gen, net, seeds)))]
    print(out[0], flush=True)
    sefa = sefa_directions(gen.G)
    for row in csv.DictReader(open(RESULTS / "comparison.csv")):
        if row["method"] not in METHODS:
            continue
        info = json.loads((RESULTS / "eval" / f"{row['attribute']}_{row['method']}.json").read_text())
        if row["method"].startswith("sefa"):
            vector = sefa_vector(sefa, info["index"], info["layers"])
        else:
            vector = torch.load(RESULTS / "directions" / f"{row['attribute']}_{row['method']}.pt", weights_only=True).cuda()
        value = fid(statistics(gen, net, seeds, info["sign"] * float(row["alpha"]) * vector))
        out.append(dict(attribute=row["attribute"], method=row["method"], fid=value))
        print(out[-1], flush=True)
    (RESULTS / "fid.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
