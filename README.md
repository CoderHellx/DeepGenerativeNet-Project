# Mask-Guided Latent Space Manipulation for Identity-Preserving Face Attribute Editing

CS485 project by Ertuğ Hengirmen, Aypars Ateş Hazantekin and Melek İlhan.

We edit smile, eyeglasses and hat in StyleGAN2-FFHQ faces. The aim is to change only the attribute and keep the person the same. Our method adds a dynamic mask and an ArcFace identity loss to LELSD.

| Part | Content |
| --- | --- |
| [part1_sefa](part1_sefa/) | SeFa, the global baseline |
| [part2_lelsd](part2_lelsd/) | LELSD, the local baseline (Colab notebook) |
| [part3_dynamic_mask](part3_dynamic_mask/) | the dynamic mask and the identity loss, shown on example faces |
| [part4_full_method](part4_full_method/) | the full method, trained and compared with all baselines |

![Eyeglasses comparison](part4_full_method/results/eyeglasses_comparison.png)

## Result in short

With eyeglasses added to half of 64 test faces:

| Method | Identity (FaceNet, higher is better) | Change outside the region (MSE x1000, lower is better) |
| --- | ---: | ---: |
| SeFa, all layers | 0.55 | 44.0 |
| SeFa, best layer range | **0.80** | 15.8 |
| LELSD | 0.65 | 6.3 |
| Dynamic mask | 0.76 | **4.1** |
| Dynamic mask + identity loss (ours) | 0.78 | 4.5 |

Our edit is more local than every baseline and keeps identity better than LELSD. SeFa on selected layers keeps identity equally well but changes much more of the image. On hats the identity loss prevents the edit, and on smiles there is no reliable gain over LELSD. Details, real-photo results and limitations are in [part4_full_method](part4_full_method/README.md).

## Data

CelebAMask-HQ is for non-commercial research only and may not be redistributed. No dataset photos are in the current files. Do not commit any.
