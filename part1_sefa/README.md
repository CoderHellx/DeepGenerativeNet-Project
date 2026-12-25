# Part 1 - Global Baseline (SeFa)

## Objective
Evaluate global latent space manipulation for facial
attribute editing and investigate its limitations in
spatial control and identity preservation.

## Methodology
- Pretrained StyleGAN2 (FFHQ)
- SeFa closed-form semantic factorization
- CelebAMask-HQ dataset
- GAN inversion into W+ latent space
- Smile editing: direction 17, alpha -4
- Eyeglasses editing: direction 12, alpha +6
- Five real face images per attribute

## Preliminary Results

| Metric | Smile | Eyeglasses |
|---|---:|---:|
| Number of images | 5 | 5 |
| Global MAE | 0.0690 | 0.1274 |
| Inside-mask MAE | 0.0806 | 0.1156 |
| Outside-mask MAE | 0.0684 | 0.1280 |
| Outside preservation | 93.16% | 87.20% |
| Editing identity similarity | 0.7227 | 0.6353 |
| Attribute improvement rate | 80% | 80% |
| Attribute success rate | 0% | 60% |

## Key Findings
- SeFa enables semantic facial attribute manipulation.
- Global editing introduces unwanted changes in
  non-target regions.
- Identity similarity decreases after editing.
- Eyeglasses editing produces greater outside-mask
  changes than smile editing.
- Masks are used for evaluation, not for editing.

## Conclusion
The preliminary results motivate localized editing,
dynamic masks, and identity-preserving optimization.

## Limitations
The evaluation is limited to five images per attribute.
The results should not be interpreted as general
performance estimates.

## References
- SeFa: https://arxiv.org/abs/2007.06600
- StyleGAN2 implementation:
  https://github.com/rosinality/stylegan2-pytorch
- CelebAMask-HQ:
  https://github.com/switchablenorms/CelebAMask-HQ

## Code and results on the shared generator

The table above comes from an earlier run with the rosinality checkpoint and five photos per attribute. Its code is not in this repository. `run_sefa.py` repeats the baseline on the NVIDIA StyleGAN2-FFHQ generator that Parts 2 and 4 use, with 64 generated faces and 32 inverted CelebAMask-HQ photos. Direction numbers differ between checkpoints.

| Attribute | Direction | Layer inputs | Result |
|---|---:|---|---|
| Smile | 20 | all | smile appears, but the whole image changes |
| Eyeglasses | 12 | all | glasses on 73% of faces at alpha 5, FaceNet identity 0.29 |
| Eyeglasses | 12 | 0-3 | glasses on 73% of faces at alpha 5, FaceNet identity 0.66 |
| Hat | 2 | 0-7 | hat on 59% of faces at alpha -5, FaceNet identity 0.49 |

Limiting the edit to the first layers keeps identity much better. The change outside the target region stays large in every case, which is what a local method should fix.

![SeFa eyeglasses, layers 0-3](results/eyeglasses_sefa_layers.png)

Full table: [results/metrics.md](results/metrics.md). The first 12 directions: `results/directions_minus.png`, `results/directions_plus.png`.

To run, set up `part4_full_method/` first (weights, LELSD copy, evaluation), then from the repository root:

```text
python part1_sefa/run_sefa.py
```
