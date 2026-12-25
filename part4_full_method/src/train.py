"""Learn one W direction with LELSD, plus our dynamic mask and identity loss.

The loop follows LELSD.fit (W space, L2, Adam halved four times,
200 steps of 2 faces, as in Part 2). These differences apply to every
method equally: the two faces go one at a time with accumulated gradients (8 GB
GPU); the direction is renormalized each step (LELSD's unit_norm=True) so the
identity loss cannot win by shrinking the edit; the learning rate is 1e-2, since
with 1e-3 and 200 steps directions stayed close to their random start; and alpha
covers [-3, 3], so the re-parsed face really differs from the original. Eyeglasses and hat start
from warm_start.py, smile from a random direction as in LELSD.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .common import ATTRIBUTES, RESULTS, ArcFace, Generator, Parser, localization_loss, training_mask
from .warm_start import FILE

METHODS = {  # name: (mask mode, uses the identity loss)
    "lelsd": ("lelsd", False),
    "id": ("lelsd", True),
    "fixed": ("fixed", False),
    "fixed_id": ("fixed", True),
    "mask": ("dynamic", False),
    "full": ("dynamic", True),
    "part3": ("part3", True),  # Part 3's class ids, where the eyes also count
}


def train(models, attribute, method, steps=200, batch=2, lambda_id=0.2, seed=1234, tag="", save=True, lr=1e-2,
          max_alpha=3.0):
    gen, parser, arcface = models
    mask_mode, use_id = METHODS[method]
    rng = np.random.RandomState(seed)
    start = torch.randn(1, 1, 512, generator=torch.Generator().manual_seed(seed)).to(gen.device)
    warm = "warm_id" in ATTRIBUTES[attribute]
    if warm:
        start = torch.load(FILE, weights_only=True)[attribute][None].to(gen.device)
    direction = (start / start.norm()).requires_grad_(True)
    optimizer = torch.optim.Adam([direction], lr=lr)
    decay, log, began = max(1, steps // 4), [], time.time()
    for step in range(steps):
        if step % decay == decay - 1:
            optimizer.param_groups[0]["lr"] /= 2
        alpha = rng.uniform(-max_alpha, max_alpha)
        ws = gen.sample_w([1_000_000 + seed * 10_000 + step * batch + k for k in range(batch)])
        row = {"step": step, "loc": 0.0, "id": 0.0, "mask": 0.0}
        for w in ws.split(1):
            with torch.no_grad():
                img0, feats0 = gen.forward(w, features=True)
                parse0 = parser(img0)
            img1, feats1 = gen.forward(w + alpha * direction, features=True)
            mask = training_mask(parse0, parser(img1.detach()), attribute, mask_mode)
            loc = localization_loss(feats0, feats1, mask)
            loss = loc
            if use_id:
                with torch.no_grad():
                    target = arcface(img0)
                identity = (1 - (arcface(img1) * target).sum(1)).mean()
                loss = loss + lambda_id * identity
                row["id"] += identity.item() / batch
            (loss / batch).backward()
            row["loc"] += loc.item() / batch
            row["mask"] += mask.mean().item() / batch
            del feats0, feats1, img0, img1, loss, loc
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():
            direction /= direction.norm()
        log.append(row)
        if step % 20 == 0 or step == steps - 1:
            print(f"{attribute}/{method}{tag} {step:3d} loc {row['loc']:.3f} id {row['id']:.3f} "
                  f"mask {row['mask']:.4f} {time.time() - began:.0f}s", flush=True)
    out = direction.detach().cpu()[0]
    if save:
        folder = RESULTS / "directions"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{attribute}_{method}{tag}"
        torch.save(out, folder / f"{name}.pt")
        meta = dict(attribute=attribute, method=method, steps=steps, batch=batch, seed=seed, lr=lr, max_alpha=max_alpha, warm=warm,
                    lambda_id=lambda_id if use_id else 0.0, log=log)
        (folder / f"{name}.json").write_text(json.dumps(meta))
    return out


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--runs", nargs="+", required=True, help="attribute:method, e.g. smile:full")
    args.add_argument("--steps", type=int, default=200)
    args.add_argument("--batch", type=int, default=2)
    args.add_argument("--lambda-id", type=float, default=0.2)
    args.add_argument("--seed", type=int, default=1234)
    args.add_argument("--lr", type=float, default=1e-2)
    args.add_argument("--max-alpha", type=float, default=3.0)
    args.add_argument("--tag", default="")
    args.add_argument("--device", default="cuda")
    a = args.parse_args()
    models = Generator(a.device), Parser(a.device), ArcFace(a.device)
    for run in a.runs:
        attribute, method = run.split(":")
        if (RESULTS / "directions" / f"{attribute}_{method}{a.tag}.pt").exists():
            print("exists, skipped:", run, flush=True)
            continue
        train(models, attribute, method, a.steps, a.batch, a.lambda_id, a.seed, a.tag, lr=a.lr,
              max_alpha=a.max_alpha)
