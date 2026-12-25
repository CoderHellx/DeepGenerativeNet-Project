# Part 3 — Dynamic mask and identity loss

This folder sits next to `part2_lelsd/` in [DeepGenerativeNet-Project](https://github.com/CoderHellx/DeepGenerativeNet-Project). Part 2 trains the LELSD directions and saves them in `part2_lelsd/results/directions/`. Part 3 is the two terms that go on top of that direction: a mask recomputed from the original face and the edited face, and an ArcFace identity loss.

Two additions on top of LELSD. SeFa edits the whole image. LELSD keeps the change local. It already re-parses the edited face at every step and combines the two class masks (average by default, union or intersection as options), so the union alone is not new. What we change is the region: our mask also covers the facial area where the attribute will appear, grows by a capped border, and is clipped to that attribute's zone. For eyeglasses this matters because LELSD's mask is empty while neither face has glasses. LELSD also has no term that protects identity.

## What we ran

- Faces sampled from StyleGAN2-FFHQ (512 px). The first version used CelebAMask-HQ photos, but the dataset may not be redistributed, so `part4_full_method/src/part3_examples.py` replaced them. If `data/examples/` is empty, the demo still downloads CelebAMask-HQ photos.
- Pretrained BiSeNet face parser, `zllrunning/face-parsing.PyTorch`, checkpoint `79999_iter.pth`. 19 CelebAMask-HQ classes, including eyeglasses.
- ArcFace via InsightFace `buffalo_l` (`w600k_r50`): detect, align, L2-normalized embedding.

The StyleGAN direction is Parts 1 and 2. This folder only builds the mask and the loss. The eyeglasses "edit" copies the glasses from one face onto another face that has none, so the parser sees an attribute the original mask does not contain. The smile is a warp of the mouth only. Hair and background stay put.

```text
M = dilate(M_orig ∪ M_edit) ∩ attribute_zone
L_id = 1 - cos(ArcFace(I), ArcFace(I_edit))
```

Dilation is capped at 8 px. The eyeglasses zone is brows, eyes, and the frame (26 px neighborhood, clipped to the face). The smile zone is the mouth and the lips (18 px). Hair, hat, cloth, neck, and background are outside both zones.

Part 4 trains with this mask and changes one thing: only the eyeglasses class counts as eyeglasses, not the eyes. With the eyes included, training learned to open the eyes instead of adding glasses.

## What we saw

The static mask below is a reference that uses the original face only. It is **not** LELSD's mask. The dynamic mask covers 100% by construction, because the pixels being counted come from the edited parse that is part of the union. Read the table as how much a mask from the original face alone would miss. The comparison against LELSD itself is in `part4_full_method/`.

| | Static mask (original only) | Dynamic mask |
| --- | --- | --- |
| Eyeglasses pixels | 34% | 100% |
| New lip pixels | 91% | 100% |

The original parse has 0 eyeglasses pixels. After the edit, BiSeNet marks 12626. The static mask is the eyes, so most of the frame sits outside it.

ArcFace cosine against the original face:

| Pair | cos | L_id |
| --- | --- | --- |
| Same image | 1.00 | 0.00 |
| Smile edit | 0.88 | 0.12 |
| Eyeglasses edit | 0.63 | 0.37 |
| Different person | 0.01 | 0.99 |

A local edit moves identity a little. A different person moves it a lot. That gap is why the loss belongs in the objective. LELSD does not have it.

## Files

- `notebook/building_blocks.ipynb` — reruns the demo and shows the saved figures.
- `results/parsing_bisenet.png`
- `results/eyeglasses_dynamic_mask.png`
- `results/smile_dynamic_mask.png`
- `results/identity_loss.png`
- `src/dynamic_mask.py` — the mask.
- `src/identity.py` — the loss.

## Rerun

From `part3_dynamic_mask`:

```text
python scripts/run_demo.py
```

The first run downloads the BiSeNet checkpoint and the ArcFace pack into `weights/`. CelebAMask-HQ is for non-commercial research only and may not be redistributed.
