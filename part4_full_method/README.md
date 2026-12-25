# Part 4: Full method and comparison

Part 3's dynamic mask and ArcFace identity loss put into LELSD training, compared with SeFa and LELSD on the same StyleGAN2-FFHQ generator (1024 px, W space). Attributes: smile, eyeglasses, hat.

```text
L = L_loc(M) + 0.2 * (1 - cos(ArcFace(G(w)), ArcFace(G(w + alpha * d))))
M = dilate(M_orig ∪ M_edit, 8 px) ∩ attribute_zone
```

`L_loc` is LELSD's localization loss. Only the direction `d` is learned. The generator, BiSeNet and ArcFace stay frozen.

## Main findings

1. **Eyeglasses: better than LELSD, and the most local edit.** With glasses added to half of the faces, FaceNet identity is 0.78 for ours and 0.65 for LELSD, with less change outside the region (4.5 vs 6.3, MSE x1000). A second training seed gives 0.77 vs 0.64. On 32 real photos it is 0.72 vs 0.53.
2. **Our identity is not better than a well-chosen SeFa edit.** SeFa on all layers is far worse than ours (0.55). SeFa limited to the first four layer inputs reaches 0.80, about the same as ours on generated faces, and it is better on real photos (0.78 vs 0.72). It changes the rest of the image about 3.5 times as much (15.8 vs 4.5). Our gain over SeFa is locality.
3. **Hat: the full method fails.** The identity loss stops the hat from appearing (at most 11% of faces). The dynamic mask alone reaches 52%, against 25% for LELSD, and keeps identity better than SeFa. It still does not beat its own starting direction.
4. **Smile: no reliable gain over LELSD.** At the same edit size ours keeps identity slightly better, but it also smiles less. At the same amount of smile the differences are small on generated faces, and LELSD is better on real photos. The sign of the difference also changes with the training seed.
5. **The dynamic mask helps when the attribute is not in the original image.** The identity loss is a trade-off: better identity, weaker addition.

![Eyeglasses](results/eyeglasses_comparison.png)

Rows are the first six test faces, not selected ones. "(50%)" means the strength at which half of the faces without glasses got them. "(max n%)" means the method never reached half, so its strongest tested edit is shown.

## Results

Same share of faces with the attribute added, 64 generated test faces:

| | Highest share | FaceNet @50% | Outside change @50% (MSE x1000) |
| --- | ---: | ---: | ---: |
| **Eyeglasses** | | | |
| SeFa, all layers | 73% | 0.546 | 43.96 |
| SeFa, best layer range | 73% | **0.798** | 15.82 |
| Mean difference (start) | 100% | 0.716 | 14.23 |
| LELSD | 62% | 0.650 | 6.26 |
| LELSD + identity loss | 21% | - | - |
| Fixed mask | 43% | - | - |
| Fixed mask + identity loss | 21% | - | - |
| Dynamic mask | 93% | 0.758 | **4.14** |
| Dynamic mask + identity loss (ours) | 70% | 0.778 | 4.51 |
| **Hat** | | | |
| SeFa, all layers | 19% | - | - |
| SeFa, best layer range | 59% | 0.545 | 29.00 |
| Mean difference (start) | 86% | **0.813** | **14.04** |
| LELSD | 25% | - | - |
| LELSD + identity loss | 10% | - | - |
| Fixed mask | 29% | - | - |
| Fixed mask + identity loss | 10% | - | - |
| Dynamic mask | 52% | 0.763 | 14.49 |
| Dynamic mask + identity loss (ours) | 11% | - | - |

A dash means the method never reached 50% within the tested strengths (up to alpha = 5).

Ours minus LELSD for eyeglasses at 50%, paired over faces: FaceNet +0.127 [+0.099, +0.157], outside change -1.75 [-2.05, -1.48]. Ours minus SeFa with its best layers: FaceNet -0.020 [-0.052, +0.012], outside change -11.3 [-13.5, -9.4]. Brackets are 95% bootstrap intervals over faces.

Same 50% level on 32 inverted CelebAMask-HQ photos:

| | Highest share | FaceNet @50% | Outside change @50% (MSE x1000) |
| --- | ---: | ---: | ---: |
| Eyeglasses, SeFa, best layer range | 88% | **0.783** | 17.62 |
| Eyeglasses, LELSD | 78% | 0.532 | 8.60 |
| Eyeglasses, dynamic mask | 100% | 0.694 | **4.33** |
| Eyeglasses, ours | 78% | 0.717 | 5.71 |
| Hat, mean difference (start) | 100% | **0.795** | **10.07** |
| Hat, SeFa, best layer range | 55% | 0.415 | 37.52 |
| Hat, LELSD | 6% | - | - |
| Hat, dynamic mask | 65% | 0.626 | 14.32 |
| Hat, ours | 0% | - | - |

FID against unedited samples at the matched edit size (lower is better, "no edit" is 7.19):

| | SeFa, all layers | SeFa, best layers | Mean difference | LELSD | LELSD + identity | Dynamic mask | Ours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smile | 10.61 | 9.97 | n/a | 7.84 | 7.80 | **7.62** | 7.64 |
| Eyeglasses | 9.06 | 8.78 | 10.27 | **7.87** | 9.39 | 8.11 | 8.36 |
| Hat | 10.57 | 7.82 | **7.51** | 8.95 | 9.11 | 8.07 | 7.62 |

At this edit size few faces have the attribute yet, so FID shows image quality, not success. It uses 1000 images per set and 256 projected Inception features. The values are comparable only within this table, not with published FID.

All methods, metrics, intervals and the second seed: [comparison.md](results/comparison.md), [comparison_real.md](results/comparison_real.md), [tradeoff.png](results/tradeoff.png).

## What had to change from the proposal

- **Warm start.** From a random start, no method learned to add glasses. Training only opened and closed the eyes, because a localization loss says where to change, not what to add. Eyeglasses and hat therefore start from the mean `w` difference between generated faces with and without the attribute, labeled by BiSeNet. LELSD and every ablation get the same start. Smile starts from a random direction.
- **Only the attribute's own class is in the mask.** Part 3 also counts the eyes as part of the eyeglasses region. In training that gives wide-open eyes and no glasses (last column of the figure, "Ours, eyes in mask", 0%).
- **Hat zone.** Hair and hat are allowed, above the eyebrows only.

LELSD parses the edited face as well and averages the two masks. The difference from ours is not that LELSD looks only at the original. While neither face has glasses its mask is empty, and averaging gives half weight to pixels that only one face has. "Fixed mask" is the original face's mask alone. It is an ablation, not LELSD.

## How methods are compared

- Direction signs, SeFa's index and layer range, and the identity weight (0.2) were chosen on validation seeds 2000-2015. Results use test seeds 100-163.
- A weak edit always preserves more, so methods are compared at the same inside-region change, and again at the same achieved result: added share for eyeglasses and hat, CLIP gain for smile.
- Training uses ArcFace, so identity is judged with FaceNet (VGGFace2), which no method saw. ArcFace is reported next to it.
- "Added" means BiSeNet labels more than 0.3% of the image as the attribute on a face that did not have it. For hats it also counts headbands.

## Limitations

- BiSeNet makes the training mask and also counts the added attributes. CLIP is the independent check, and it agrees for eyeglasses.
- LELSD here is our reimplementation: learning rate 1e-2, 200 steps with 2 faces, warm start. Its numbers are not the paper's.
- SeFa is searched over its first 30 directions and three layer ranges, by CLIP gain on six validation faces at strength 5. An earlier search at strength 3 missed its eyeglasses direction, so a wider search could still find better ones.
- Two seeds, and only for LELSD and ours. The intervals cover test faces, not training runs.
- The directions are learned on generated faces. CelebAMask-HQ is used only to test real photos, and through the pretrained parser.
- Real-photo metrics compare the edit with the inverted photo. The inversion itself loses some identity: FaceNet to the photo is 0.77 on average.
- Some edits change more than the attribute. LELSD's glasses can turn into sunglasses, and strong hat edits recolor the background.

## Run

Python 3.12, PyTorch 2.5 with CUDA, 8 GB GPU. The whole pipeline takes about three and a half hours.

```text
cd part4_full_method
pip install -r requirements.txt
pip install --no-deps facenet-pytorch
git clone --recursive https://github.com/IVRL/LELSD third_party/LELSD
bash scripts/run_all.sh python
```

Put these in `weights/`:

- `stylegan2-ffhq-1024x1024.pkl` from NVIDIA
- `79999_iter.pth`, the BiSeNet checkpoint (Part 3's demo downloads it)
- `w600k_r50.onnx` from InsightFace `buffalo_l` (Part 3's demo downloads the pack)

Finished pieces are skipped, so the script can be stopped and restarted.

| File | Purpose |
| --- | --- |
| `src/common.py` | generator, parser, ArcFace, masks, localization loss |
| `src/warm_start.py`, `src/train.py` | learn the directions |
| `src/sefa.py` | SeFa on the same generator |
| `src/evaluate.py`, `src/realism.py`, `src/real_faces.py` | generated faces, FID, real photos |
| `src/report.py`, `src/figures.py` | tables and figures |
| `src/part3_examples.py` | generated faces for the Part 3 demo |

CelebAMask-HQ is for non-commercial research only and may not be redistributed. The photos, their inversions and every figure made from them stay in ignored folders (`data/`, `results/real_private/`). Do not commit them.
