"""Save the mask and identity figures."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .labels import CLASS_NAMES, PALETTE


def _overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float = 0.48) -> np.ndarray:
    out = image.copy()
    if mask is None:
        return out
    selected = mask.astype(bool)
    if not np.any(selected):
        return out
    tint = np.array(color, dtype=np.float32)
    out[selected] = (
        out[selected].astype(np.float32) * (1.0 - alpha) + tint * alpha
    ).astype(np.uint8)
    contours, _ = cv2.findContours(selected.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, color, 2, lineType=cv2.LINE_AA)
    return out


def colorize_parsing(parsing: np.ndarray) -> np.ndarray:
    color = np.zeros(parsing.shape + (3,), dtype=np.uint8)
    for class_id, rgb in enumerate(PALETTE):
        color[parsing == class_id] = rgb
    return color


def save_parsing_figure(image: np.ndarray, parsing: np.ndarray, path: Path) -> None:
    color = colorize_parsing(parsing)
    blend = (
        image.astype(np.float32) * 0.45 + color.astype(np.float32) * 0.55
    ).astype(np.uint8)
    present = [class_id for class_id in range(1, 19) if np.any(parsing == class_id)]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    axes[1].imshow(color)
    axes[1].set_title("BiSeNet classes")
    axes[2].imshow(blend)
    axes[2].set_title("Parser over the photo")
    for axis in axes:
        axis.axis("off")

    handles = [
        plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=np.array(PALETTE[i]) / 255.0, markersize=8, label=CLASS_NAMES[i])
        for i in present
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(8, len(handles)), frameon=False, fontsize=8)
    fig.suptitle("Pretrained BiSeNet face parsing", fontsize=14)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_mask_figure(
    original: np.ndarray,
    edited: np.ndarray,
    masks: dict[str, np.ndarray],
    path: Path,
    title: str,
    note: str,
) -> None:
    """Eight panels, in the order the method is defined."""
    red = (220, 30, 45)
    green = (15, 160, 70)
    blue = (25, 110, 220)
    panels = [
        (_overlay(original, masks["original"], red), "1  Original mask"),
        (_overlay(edited, masks["edited"], red), "2  Edited-face mask"),
        (_overlay(edited, masks["union"], red), "3  Union"),
        (_overlay(edited, masks["dilated"], (230, 120, 20)), "4  Dilated union"),
        (_overlay(edited, masks["face_zone"], blue), "5  Attribute zone"),
        (_overlay(edited, masks["dynamic"], green), "6  Dynamic mask"),
        (_overlay(edited, masks["static"], (230, 120, 20)), "Static mask\n(original only)"),
        (_overlay(edited, masks["dynamic"], green), "Dynamic on the edit"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(14.5, 7.6))
    for axis, (panel, label) in zip(axes.ravel(), panels):
        axis.imshow(panel)
        axis.set_title(label, fontsize=11)
        axis.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.text(0.5, 0.02, note, ha="center", va="bottom", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def save_identity_figure(
    faces: list[tuple[str, np.ndarray, float, float]],
    path: Path,
) -> None:
    """``faces`` is (label, rgb, cosine, loss) against the source embedding."""
    fig = plt.figure(figsize=(13.5, 5.4))
    grid = fig.add_gridspec(1, len(faces) + 1, width_ratios=[1] * len(faces) + [1.15])

    for index, (label, image, cosine, loss) in enumerate(faces):
        axis = fig.add_subplot(grid[0, index])
        axis.imshow(image)
        axis.set_title(label, fontsize=11)
        axis.set_xlabel(f"cos {cosine:.2f}\nL_id {loss:.2f}", fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])

    axis = fig.add_subplot(grid[0, -1])
    names = [item[0] for item in faces]
    losses = [item[3] for item in faces]
    colors = ["#4c78a8" if loss < 0.45 else "#e45756" for loss in losses]
    positions = np.arange(len(faces))
    axis.barh(positions, losses, color=colors)
    axis.invert_yaxis()
    axis.set_yticks(positions)
    axis.set_yticklabels(names, fontsize=9)
    axis.set_xlabel("identity loss  L_id = 1 − cos")
    axis.set_xlim(0, max(1.0, max(losses) * 1.15))
    axis.set_title("Same person stays low")
    axis.axvline(0.45, color="#888888", ls="--", lw=0.8)

    fig.suptitle("ArcFace identity loss on the same person", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
