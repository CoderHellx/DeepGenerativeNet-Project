"""Compare SeFa, LELSD and our variants on the same generated faces.

1. On validation faces, pick each direction's sign (and SeFa's direction index and layers).
2. On separate test faces, measure a grid of strengths and store per-face numbers.
``report.py`` then compares methods at equal edit strength.
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F

from .common import ATTRIBUTES, RESULTS, ArcFace, Generator, Parser, class_mask
from .sefa import LAYERS, sefa_directions, sefa_vector

VAL_SEEDS = list(range(2000, 2016))
TEST_SEEDS = list(range(100, 164))  # 100-115 are Part 2's test faces
STRENGTHS = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
REGION = {"smile": [11, 12, 13], "eyeglasses": [2, 3, 4, 5, 6], "hat": [17, 18]}  # as in Part 2
PROMPTS = {
    "smile": ["a photo of a smiling person", "a photo of a person with a neutral expression"],
    "eyeglasses": ["a photo of a person wearing eyeglasses", "a photo of a person without eyeglasses"],
    "hat": ["a photo of a person wearing a hat", "a photo of a person without a hat"],
}


class Judges:
    """Networks used only to measure. CLIP and FaceNet are not part of any loss."""

    def __init__(self, device):
        import lpips
        from facenet_pytorch import InceptionResnetV1
        from transformers import CLIPModel, CLIPTokenizer

        name = "openai/clip-vit-base-patch32"
        self.clip = CLIPModel.from_pretrained(name).to(device).eval()
        tokens = CLIPTokenizer.from_pretrained(name)
        with torch.no_grad():
            self.text = {
                k: F.normalize(self.clip.get_text_features(**tokens(v, padding=True, return_tensors="pt").to(device)), dim=1)
                for k, v in PROMPTS.items()
            }
        self.facenet = InceptionResnetV1(pretrained="vggface2").to(device).eval()
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.mean = torch.tensor([0.4815, 0.4578, 0.4082], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.2686, 0.2613, 0.2758], device=device).view(1, 3, 1, 1)

    def attribute(self, image, attribute):
        x = F.interpolate((image + 1) / 2, (224, 224), mode="area")
        emb = F.normalize(self.clip.get_image_features((x - self.mean) / self.std), dim=1)
        return (100 * emb @ self.text[attribute].T).softmax(1)[:, 0]

    def identity(self, image):
        crop = image[:, :, 192:832, 192:832]  # Part 2's crop
        return F.normalize(self.facenet(F.interpolate(crop, (160, 160), mode="bilinear", align_corners=False)), dim=1)


@torch.no_grad()
def describe(models, judges, w, attribute):
    """Everything that depends on one image only, so originals are computed once."""
    gen, parser, arcface = models
    image = gen.forward(w)
    return {
        "image": F.interpolate(image, (512, 512), mode="area"),
        "parse": parser(image),
        "arcface": arcface(image),
        "facenet": judges.identity(image),
        "attr": float(judges.attribute(image, attribute)[0]),
    }


@torch.no_grad()
def measure(models, judges, ws, direction, alpha, attribute, originals=None):
    """One value per face for every metric."""
    ids, out = REGION[attribute], {}
    if originals is None:
        originals = [describe(models, judges, w, attribute) for w in ws.split(1)]
    for w, a in zip(ws.split(1), originals):
        b = describe(models, judges, w + alpha * direction, attribute)
        region = torch.maximum(class_mask(a["parse"], ids), class_mask(b["parse"], ids))[:, None]
        region = F.max_pool2d(region, 33, 1, 16)
        diff = ((a["image"] - b["image"]) / 2).square().mean(1, keepdim=True)
        small = [F.interpolate(x["image"], (256, 256), mode="area") for x in (a, b)]
        row = {
            "inside": (diff * region).sum() / region.sum().clamp(min=1),
            "outside": (diff * (1 - region)).sum() / (1 - region).sum().clamp(min=1),
            "lpips": judges.lpips(*small).mean(),
            "id_arcface": (a["arcface"] * b["arcface"]).sum(),
            "id_facenet": (a["facenet"] * b["facenet"]).sum(),
            "attr_before": a["attr"],
            "attr_after": b["attr"],
        }
        for name, class_id in (("glasses", 6), ("hat", 18)):
            row[f"{name}_before"] = (a["parse"] == class_id).float().mean()
            row[f"{name}_after"] = (b["parse"] == class_id).float().mean()
        for key, value in row.items():
            out.setdefault(key, []).append(float(value))
    return out


def gain(result):
    return sum(b - a for a, b in zip(result["attr_before"], result["attr_after"])) / len(result["attr_after"])


@torch.no_grad()
def attribute_gain(gen, judges, ws, direction, alpha, attribute, base):
    after = torch.cat([judges.attribute(gen.forward(w + alpha * direction), attribute) for w in ws.split(1)])
    return (after - base).mean().item()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--attributes", nargs="+", default=list(ATTRIBUTES))
    args.add_argument("--faces", type=int, default=len(TEST_SEEDS))
    args.add_argument("--strengths", type=float, nargs="+", default=STRENGTHS)
    args.add_argument("--sefa-top", type=int, default=30)
    args.add_argument("--device", default="cuda")
    a = args.parse_args()
    models = Generator(a.device), Parser(a.device), ArcFace(a.device)
    gen, judges = models[0], Judges(a.device)
    val, test = gen.sample_w(VAL_SEEDS), gen.sample_w(TEST_SEEDS[: a.faces])
    sefa = sefa_directions(gen.G)
    (RESULTS / "eval").mkdir(parents=True, exist_ok=True)

    for attribute in a.attributes:
        with torch.no_grad():
            base = torch.cat([judges.attribute(gen.forward(w), attribute) for w in val.split(1)])
        originals = [describe(models, judges, w, attribute) for w in test.split(1)]
        candidates = {name: [((i, layers), sefa_vector(sefa, i, layers)) for layers in ranges for i in range(a.sefa_top)]
                      for name, ranges in LAYERS.items()}
        for path in sorted((RESULTS / "directions").glob(f"{attribute}_*.pt")):
            vector = torch.load(path, weights_only=True).to(a.device)
            candidates[path.stem[len(attribute) + 1 :]] = [(None, vector)]
        for method, options in candidates.items():
            path = RESULTS / "eval" / f"{attribute}_{method}.json"
            if path.exists():
                continue
            # SeFa has to be found among many directions, so they are screened on 6
            # faces, at the strongest tested edit: weaker ones miss the glasses direction.
            is_sefa = method in LAYERS
            faces, screen = (6, max(a.strengths)) if is_sefa else (len(val), 3.0)
            score, sign, found, vector = max(
                ((attribute_gain(gen, judges, val[:faces], v, s * screen, attribute, base[:faces]), s, i, v)
                 for i, v in options for s in (1, -1)),
                key=lambda item: item[0],
            )
            index, layers = found or (None, None)
            print(f"{attribute}/{method}: index {index} layers {layers} sign {sign:+d} validation gain {score:+.3f}", flush=True)
            grid = {}
            for strength in a.strengths:
                grid[strength] = measure(models, judges, test, vector, sign * strength, attribute, originals)
                r = grid[strength]
                n = len(r["inside"])
                print(f"  a={strength}: gain {gain(r):+.3f} outside {sum(r['outside'])/n:.5f} "
                      f"arcface {sum(r['id_arcface'])/n:.3f}", flush=True)
            path.write_text(json.dumps(dict(attribute=attribute, method=method, index=index, layers=layers, sign=sign,
                                            seeds=TEST_SEEDS[: a.faces], grid=grid)))


if __name__ == "__main__":
    main()
