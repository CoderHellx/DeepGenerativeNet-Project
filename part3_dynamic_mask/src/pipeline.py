"""Build the Part 3 figures: dynamic masks and the ArcFace identity loss."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import download_pool, read_rgb, write_rgb
from .dynamic_mask import _self_check, build_dynamic_mask, coverage
from .edits import paste_eyeglasses, smile_warp
from .identity import ArcFaceEmbedder, cosine_similarity, identity_loss
from .labels import EYEGLASSES_IDS, EYEGLASSES_ZONE_IDS, SMILE_IDS, SMILE_ZONE_IDS
from .parser import FaceParser
from .visualize import save_identity_figure, save_mask_figure, save_parsing_figure

# Capped. The zone radius is the attribute's facial neighborhood, not the
# whole head. The dilation radius is the small extra border on the union.
DILATE_RADIUS = 8
GLASSES_ZONE_RADIUS = 26
SMILE_ZONE_RADIUS = 18
POOL_SIZE = 120


def _pair_span(parsing: np.ndarray, class_ids: list[int]) -> tuple[float, int]:
    ys, xs = np.where(np.isin(parsing, class_ids))
    if len(xs) < 40:
        return 0.0, 0
    midpoint = float(np.median(xs))
    left, right = xs <= midpoint, xs > midpoint
    if int(left.sum()) < 15 or int(right.sum()) < 15:
        return 0.0, int(len(xs))
    left_x, right_x = float(xs[left].mean()), float(xs[right].mean())
    left_y, right_y = float(ys[left].mean()), float(ys[right].mean())
    return float(np.hypot(left_x - right_x, left_y - right_y)), int(len(xs))


def choose_faces(parser: FaceParser, paths: list[Path]) -> dict:
    """One face without glasses, one real glasses donor, one other identity."""
    bare = []
    donors = []
    for path in paths:
        image = read_rgb(path)
        parsing = parser.parse(image)
        eye_distance, eye_area = _pair_span(parsing, [4, 5])
        glasses = int((parsing == 6).sum())
        glasses_span = 0
        if glasses > 0:
            ys, xs = np.where(parsing == 6)
            glasses_span = int(xs.max() - xs.min())
        mouth = int(np.isin(parsing, SMILE_IDS).sum())
        skin = int((parsing == 1).sum())
        hat = int((parsing == 18).sum())
        row = {
            "path": path,
            "eye_distance": eye_distance,
            "eye_area": eye_area,
            "glasses": glasses,
            "glasses_span": glasses_span,
            "mouth": mouth,
            "skin": skin,
            "hat": hat,
        }
        if glasses < 25 and eye_distance >= 70 and eye_area >= 350 and mouth >= 250 and skin >= 8000 and hat < 400:
            bare.append(row)
        if glasses >= 2500 and glasses_span >= 160 and mouth >= 200 and skin >= 8000:
            donors.append(row)

    if not bare:
        raise RuntimeError("No frontal face without glasses in the pool")
    if not donors:
        raise RuntimeError("No real eyeglasses face in the pool")

    subject = max(bare, key=lambda row: row["eye_area"])
    # Thinner real frames paste more cleanly than a full pair of sunglasses.
    donor = min(donors, key=lambda row: row["glasses"])
    others = [row for row in bare if row["path"] != subject["path"]]
    other = others[0]
    return {
        "subject": subject["path"],
        "donor": donor["path"],
        "other": other["path"],
        "pool": len(paths),
        "bare_faces": len(bare),
        "donors": len(donors),
    }


def _pair(source: np.ndarray, edited: np.ndarray) -> dict[str, float]:
    cosine = cosine_similarity(source, edited)
    return {"cosine": cosine, "identity_loss": identity_loss(source, edited)}


def run(root: Path | str) -> dict:
    _self_check()
    root = Path(root)
    results = root / "results"
    examples = root / "data" / "examples"
    results.mkdir(parents=True, exist_ok=True)
    examples.mkdir(parents=True, exist_ok=True)

    print("loading BiSeNet", flush=True)
    parser = FaceParser(root / "weights" / "79999_iter.pth")
    subject_file = examples / "subject.jpg"
    donor_file = examples / "glasses_donor.jpg"
    other_file = examples / "other_identity.jpg"
    if subject_file.is_file() and donor_file.is_file() and other_file.is_file():
        selection = {
            "subject": subject_file.relative_to(root).as_posix(),
            "donor": donor_file.relative_to(root).as_posix(),
            "other": other_file.relative_to(root).as_posix(),
            "reused": True,
        }
    else:
        paths = download_pool(root / "data" / "cache", count=POOL_SIZE)
        print(f"parsing {len(paths)} faces", flush=True)
        selection = choose_faces(parser, paths)
        print(
            f"subject {selection['subject'].name}, "
            f"donor {selection['donor'].name}, "
            f"other {selection['other'].name}",
            flush=True,
        )
        write_rgb(subject_file, read_rgb(selection["subject"]))
        write_rgb(donor_file, read_rgb(selection["donor"]))
        write_rgb(other_file, read_rgb(selection["other"]))

    original = read_rgb(subject_file)
    donor = read_rgb(donor_file)
    other = read_rgb(other_file)
    parse_original = parser.parse(original)
    parse_donor = parser.parse(donor)

    edited_glasses = paste_eyeglasses(original, parse_original, donor, parse_donor)
    parse_glasses = parser.parse(edited_glasses)
    detected = int((parse_glasses == 6).sum())
    print(f"eyeglasses pixels on the edit: {detected}", flush=True)
    write_rgb(results / "edited_glasses.jpg", edited_glasses)
    if detected < 150:
        raise RuntimeError("BiSeNet did not see the pasted frame. The mask demo would be empty.")

    smile = smile_warp(original, parse_original, corner_lift=0.36)
    parse_smile = parser.parse(smile)

    glasses_masks = build_dynamic_mask(
        parse_original,
        parse_glasses,
        EYEGLASSES_IDS,
        EYEGLASSES_ZONE_IDS,
        DILATE_RADIUS,
        GLASSES_ZONE_RADIUS,
    )
    smile_masks = build_dynamic_mask(
        parse_original,
        parse_smile,
        SMILE_IDS,
        SMILE_ZONE_IDS,
        DILATE_RADIUS,
        SMILE_ZONE_RADIUS,
    )

    frame = parse_glasses == 6
    new_lips = smile_masks["edited"] & ~smile_masks["original"]
    glasses_static = coverage(frame, glasses_masks["static"])
    glasses_dynamic = coverage(frame, glasses_masks["dynamic"])
    smile_static = coverage(new_lips, smile_masks["static"])
    smile_dynamic = coverage(new_lips, smile_masks["dynamic"])
    glasses_note = (
        f"Frame pixels covered — static {glasses_static * 100:.0f}%, dynamic {glasses_dynamic * 100:.0f}%."
        f"  Dilation capped at {DILATE_RADIUS}px, then clipped to the eye zone."
    )
    smile_note = (
        f"New lip pixels covered — static {smile_static * 100:.0f}%, dynamic {smile_dynamic * 100:.0f}%."
        f"  Dilation capped at {DILATE_RADIUS}px, then clipped to the mouth zone."
    )

    save_parsing_figure(donor, parse_donor, results / "parsing_bisenet.png")
    save_mask_figure(
        original,
        edited_glasses,
        glasses_masks,
        results / "eyeglasses_dynamic_mask.png",
        "Eyeglasses — union of the original eyes and the edited frame",
        glasses_note,
    )
    save_mask_figure(
        original,
        smile,
        smile_masks,
        results / "smile_dynamic_mask.png",
        "Smile — union of the mouth before and after it changes shape",
        smile_note,
    )

    print("loading ArcFace (first run downloads buffalo_l)", flush=True)
    embedder = ArcFaceEmbedder(root / "weights" / "insightface")
    embeddings = {
        "original": embedder.embed(original),
        "eyeglasses": embedder.embed(edited_glasses),
        "smile": embedder.embed(smile),
        "other": embedder.embed(other),
    }
    source = embeddings["original"]
    pairs = {name: _pair(source, vector) for name, vector in embeddings.items()}

    save_identity_figure(
        [
            ("Original", original, pairs["original"]["cosine"], pairs["original"]["identity_loss"]),
            ("Eyeglasses edit", edited_glasses, pairs["eyeglasses"]["cosine"], pairs["eyeglasses"]["identity_loss"]),
            ("Smile edit", smile, pairs["smile"]["cosine"], pairs["smile"]["identity_loss"]),
            ("Other person", other, pairs["other"]["cosine"], pairs["other"]["identity_loss"]),
        ],
        results / "identity_loss.png",
    )

    write_rgb(results / "original.jpg", original)
    write_rgb(results / "edited_glasses.jpg", edited_glasses)
    write_rgb(results / "edited_smile.jpg", smile)
    write_rgb(results / "other_identity.jpg", other)
    write_rgb(results / "glasses_donor.jpg", donor)

    metrics = {
        "images": "StyleGAN2-FFHQ samples (part4_full_method/src/part3_examples.py)"
        if selection.get("reused")
        else "CelebAMask-HQ (Hugging Face mirror v-xchen-v/celebamask_hq)",
        "parser": "BiSeNet, zllrunning/face-parsing.PyTorch, checkpoint 79999_iter.pth, 19 CelebAMask-HQ classes",
        "arcface": "InsightFace buffalo_l recognition model w600k_r50 (ArcFace)",
        "method": {
            "dynamic_mask": "dilate(M_orig union M_edit) intersect attribute_zone",
            "dilate_radius_px": DILATE_RADIUS,
            "eyeglasses_zone_radius_px": GLASSES_ZONE_RADIUS,
            "smile_zone_radius_px": SMILE_ZONE_RADIUS,
            "identity_loss": "1 - cosine(ArcFace(original), ArcFace(edited))",
        },
        "image_size": 512,
        "selection": {key: str(value) for key, value in selection.items()},
        "eyeglasses_class_pixels_on_edit": detected,
        "eyeglasses_class_pixels_on_original": int((parse_original == 6).sum()),
        "eyeglasses_coverage_static": glasses_static,
        "eyeglasses_coverage_dynamic": glasses_dynamic,
        "smile_new_pixels": int(new_lips.sum()),
        "smile_coverage_static": smile_static,
        "smile_coverage_dynamic": smile_dynamic,
        "identity": pairs,
        "providers": list(embedder.providers),
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
