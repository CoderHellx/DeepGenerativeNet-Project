"""BiSeNet face parser from zllrunning/face-parsing.PyTorch (MIT).

The ResNet-18 backbone is constructed without the ImageNet download.
``79999_iter.pth`` already contains those weights.
"""

from .model import BiSeNet

__all__ = ["BiSeNet"]
