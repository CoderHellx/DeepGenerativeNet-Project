"""SeFa: closed-form directions from the generator weights (Shen & Zhou, 2021).

Written against the same NVIDIA generator the other methods use, so the
comparison is on identical faces. Part 1 uses a different checkpoint and
inverted photos; its direction numbers do not carry over.
"""

import torch


def sefa_directions(G) -> torch.Tensor:
    """Eigenvectors of the style (affine) weights, strongest first. Rows are unit norm."""
    weights = []
    for res in G.synthesis.block_resolutions:
        block = getattr(G.synthesis, f"b{res}")
        for name in ("conv0", "conv1", "torgb"):
            if hasattr(block, name):
                affine = getattr(block, name).affine
                weights.append(affine.weight.detach() * affine.weight_gain)
    weight = torch.cat(weights).float()
    weight = weight / weight.norm(dim=0, keepdim=True)
    return torch.linalg.svd(weight, full_matrices=False).Vh


# (first, last + 1) of the 18 layer inputs. SeFa edits either all layers or a range.
LAYERS = {"sefa": [(0, 18)], "sefa_layers": [(0, 4), (4, 8), (0, 8)]}


def sefa_vector(directions, index, layers) -> torch.Tensor:
    """One direction applied to a range of layers: 18 x 512, zero elsewhere."""
    out = torch.zeros(18, directions.shape[1], device=directions.device)
    out[layers[0] : layers[1]] = directions[index]
    return out
