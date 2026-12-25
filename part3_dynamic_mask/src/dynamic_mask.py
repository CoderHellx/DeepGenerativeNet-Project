"""Dynamic attribute mask.

LELSD averages the class masks of the original and the edited face. While
neither face has the attribute (eyeglasses, hat, earrings) that mask is
empty. At each edit step we take both target regions, with ids that include
the area where the attribute will appear:

    M = dilate(M_orig ∪ M_edit) ∩ attribute_zone

Dilation is capped. ``attribute_zone`` is the facial zone of that
attribute (eye region, or mouth region), with hair, hat, cloth, neck,
and background removed, so the mask cannot grow without a limit.
"""

from __future__ import annotations

import cv2
import numpy as np

from .labels import FACE_PART_IDS


def class_mask(parsing: np.ndarray, class_ids: list[int]) -> np.ndarray:
    return np.isin(parsing, np.asarray(class_ids, dtype=parsing.dtype))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Binary dilation with an elliptical kernel. ``radius`` is in pixels."""
    mask_u8 = mask.astype(np.uint8)
    if radius <= 0:
        return mask_u8.astype(bool)
    size = 2 * int(radius) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask_u8, kernel).astype(bool)


def attribute_zone(
    parsing: np.ndarray, zone_ids: list[int], zone_radius: int, allowed_ids: list[int] = FACE_PART_IDS
) -> np.ndarray:
    """Capped neighborhood of the attribute, clipped to ``allowed_ids`` (facial parts)."""
    anchor = class_mask(parsing, zone_ids)
    face = class_mask(parsing, allowed_ids)
    return dilate(anchor, zone_radius) & face


def build_dynamic_mask(
    parse_orig: np.ndarray,
    parse_edit: np.ndarray,
    attribute_ids: list[int],
    zone_ids: list[int],
    dilate_radius: int = 8,
    zone_radius: int = 26,
    allowed_ids: list[int] = FACE_PART_IDS,
) -> dict[str, np.ndarray]:
    """Original mask, edited mask, union, capped dilation, zone, and both finals.

    ``static`` is a reference: dilation of the original attribute only. It is
    not LELSD's mask, which also uses the edited face.
    ``dynamic`` re-parses the edit, unions the two target regions, dilates
    by a capped radius, and intersects the attribute's facial zone.
    """
    if parse_orig.shape != parse_edit.shape:
        raise ValueError("original and edited parses must have the same shape")

    original = class_mask(parse_orig, attribute_ids)
    edited = class_mask(parse_edit, attribute_ids)
    union = original | edited
    dilated = dilate(union, dilate_radius)

    zone_orig = attribute_zone(parse_orig, zone_ids, zone_radius, allowed_ids)
    zone_edit = attribute_zone(parse_edit, zone_ids, zone_radius, allowed_ids)
    face_zone = zone_orig | zone_edit

    static = dilate(original, dilate_radius) & zone_orig
    dynamic = dilated & face_zone
    return {
        "original": original,
        "edited": edited,
        "union": union,
        "dilated": dilated,
        "face_zone": face_zone,
        "static": static,
        "dynamic": dynamic,
    }


def coverage(target: np.ndarray, mask: np.ndarray) -> float:
    """Fraction of ``target`` pixels that ``mask`` covers. 1 when target is empty."""
    target = target.astype(bool)
    total = int(target.sum())
    if total == 0:
        return 1.0
    return float((target & mask.astype(bool)).sum()) / float(total)


def _self_check() -> None:
    """The union must catch an eyeglasses frame the original mask does not have."""
    orig = np.ones((48, 48), dtype=np.int64)  # skin
    orig[:6, :] = 17  # hair, outside the face zone
    orig[18:24, 8:16] = 4
    orig[18:24, 32:40] = 5
    edit = orig.copy()
    edit[16:26, 6:42] = 6
    edit[18:24, 8:16] = 4
    edit[18:24, 32:40] = 5

    masks = build_dynamic_mask(
        orig, edit, [4, 5, 6], [4, 5, 6], dilate_radius=2, zone_radius=4
    )
    frame = edit == 6
    assert masks["union"].shape == orig.shape
    assert np.array_equal(masks["union"], masks["original"] | masks["edited"])
    assert np.all(masks["dynamic"] <= masks["face_zone"])
    assert not np.any(masks["dynamic"][:6, :])  # hair stays out
    static_hit = int((frame & masks["static"]).sum())
    dynamic_hit = int((frame & masks["dynamic"]).sum())
    assert dynamic_hit > static_hit
    assert coverage(frame, masks["dynamic"]) > coverage(frame, masks["static"])
