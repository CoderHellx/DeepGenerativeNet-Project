"""ArcFace identity loss.

The embedding network is InsightFace ``buffalo_l`` (``w600k_r50``), an
ArcFace model: a ResNet-50 trained with an additive angular margin on
WebFace600K. ``FaceAnalysis`` detects the face, aligns it, and returns an
L2-normalized embedding.

The loss we use while editing is

    L_id(I, I_edit) = 1 - cos(ArcFace(I), ArcFace(I_edit))

It is 0 when the edit keeps the same identity and the same pose, and it
grows as the two faces point in different directions on the hypersphere.
"""

from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings(
    "ignore",
    message=".*estimate.*deprecated.*",
    category=FutureWarning,
)


def cosine_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
    a = np.asarray(embedding_a, dtype=np.float64).reshape(-1)
    b = np.asarray(embedding_b, dtype=np.float64).reshape(-1)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b))


def identity_loss(embedding_source: np.ndarray, embedding_edited: np.ndarray) -> float:
    """Identity penalty between a source face and an edited face.

    Both inputs are ArcFace embeddings (normalization is redone here so a
    caller can pass either raw or already-normalized features).

        L_id = 1 - cos(e_source, e_edited)
    """
    return 1.0 - cosine_similarity(embedding_source, embedding_edited)


class ArcFaceEmbedder:
    """InsightFace ArcFace (buffalo_l / w600k_r50) with a CPU fallback."""

    def __init__(self, root: Path):
        from insightface.app import FaceAnalysis

        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        self.app = None
        errors = []
        # This machine's onnxruntime build has no CUDA provider. CPU is the
        # one that actually loads the detector.
        attempts = [
            (["CPUExecutionProvider"], -1),
            (["CUDAExecutionProvider", "CPUExecutionProvider"], 0),
        ]
        for providers, ctx_id in attempts:
            try:
                app = FaceAnalysis(name="buffalo_l", root=str(root), providers=providers)
                app.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.05)
                self.app = app
                self.providers = providers
                break
            except Exception as exc:  # try the other provider next
                errors.append(f"{providers}: {exc}")
        if self.app is None:
            raise RuntimeError("Could not start ArcFace.\n" + "\n".join(errors))

    def embed(self, image_rgb: np.ndarray) -> np.ndarray:
        """Return the L2-normalized ArcFace embedding of the largest face."""
        if image_rgb.dtype != np.uint8:
            raise ValueError("expected a uint8 RGB image")
        bgr = np.ascontiguousarray(image_rgb[:, :, ::-1])
        faces = self.app.get(bgr)
        if not faces:
            raise RuntimeError("ArcFace did not find a face")
        face = max(faces, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1]))
        embedding = np.asarray(face.normed_embedding, dtype=np.float32)
        norm = np.linalg.norm(embedding) + 1e-12
        return embedding / norm
