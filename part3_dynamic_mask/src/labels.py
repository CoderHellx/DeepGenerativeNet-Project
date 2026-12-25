"""CelebAMask-HQ class indices used by the pretrained BiSeNet checkpoint."""

# Order matches zllrunning/face-parsing.PyTorch (19 classes, background = 0).
CLASS_NAMES = {
    0: "background",
    1: "skin",
    2: "l_brow",
    3: "r_brow",
    4: "l_eye",
    5: "r_eye",
    6: "eyeglasses",
    7: "l_ear",
    8: "r_ear",
    9: "earring",
    10: "nose",
    11: "mouth",
    12: "u_lip",
    13: "l_lip",
    14: "neck",
    15: "necklace",
    16: "cloth",
    17: "hair",
    18: "hat",
}

# Skin and facial parts. Hair, hat, cloth, neck, and background are outside.
FACE_PART_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]

# What the edit is allowed to change. Eyes stay in the eyeglasses set so a
# face that does not wear glasses still has a non-empty original mask.
EYEGLASSES_IDS = [4, 5, 6]
SMILE_IDS = [11, 12, 13]

# Anatomical zone of each attribute. Dilation is capped, then clipped to
# this zone, so an eyeglasses mask cannot grow into the mouth or the hair.
EYEGLASSES_ZONE_IDS = [2, 3, 4, 5, 6]
SMILE_ZONE_IDS = [11, 12, 13]

# Official face-parsing.PyTorch palette, indexed by class id.
PALETTE = [
    [0, 0, 0],
    [255, 85, 0],
    [255, 170, 0],
    [255, 0, 85],
    [255, 0, 170],
    [0, 255, 0],
    [85, 255, 0],
    [170, 255, 0],
    [0, 255, 85],
    [0, 255, 170],
    [0, 0, 255],
    [85, 0, 255],
    [170, 0, 255],
    [0, 85, 255],
    [0, 170, 255],
    [255, 255, 0],
    [255, 255, 85],
    [255, 255, 170],
    [255, 0, 255],
]
