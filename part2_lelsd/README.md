# Part 2: LELSD baseline (local editing)

This part reproduces **LELSD** (Pajouheshgar, Zhang & Süsstrunk, *"Optimizing latent space directions for GAN-based local image editing"*, ICASSP 2022), the local-editing method our project builds on. It also measures the two weaknesses our method targets.

## What the notebook does

`lelsd_baseline.ipynb` runs on Colab (T4 GPU) and does everything end to end:

1. Clones the official LELSD code ([IVRL/LELSD](https://github.com/IVRL/LELSD)) and downloads:
   - a pretrained **StyleGAN2-FFHQ 1024** generator (official NVIDIA weights)
   - a **BiSeNet face parser** trained on CelebAMask-HQ
2. Trains LELSD edit directions in W space, using the official hyperparameters:
   - **mouth** (smile). This attribute already exists in the face.
   - **eyeglass**. This attribute is usually *absent* in the face, so the edit has to add it. Trained with two of LELSD's mask-aggregation modes (`average`, `intersection`).
3. Edits 16 fixed test faces (seeds 100–115) at α ∈ {−1.5 … 1.5}.
4. Measures:
   | Metric | What it shows |
   |---|---|
   | MSE outside the edit region | Is the edit local? |
   | MSE inside the edit region | Did the edit actually do something? |
   | LPIPS | Overall perceptual change |
   | Identity similarity (FaceNet/VGGFace2 cosine, stand-in for ArcFace) | **Gap 1:** does the person stay the same? |
   | % faces with eyeglasses detected | **Gap 2:** can LELSD add a new attribute? |

## How to run

1. Open `lelsd_baseline.ipynb` in Google Colab (File → Upload notebook, or open it from GitHub).
2. Runtime → Change runtime type → **T4 GPU**.
3. Runtime → **Run all**. It takes about 30–45 min in total, mostly training.
4. At the end, `part2_results.zip` downloads automatically. Unzip it into `part2_lelsd/results/` and push.

Troubleshooting:
- **CUDA out of memory:** the training cell uses `BATCH = 2`; batch 4 does not fit on a 15 GB T4.
- **`gdown` fails:** download the parser weights manually (link in the notebook) and upload them to `/content/LELSD/pretrained/face_bisenet/model.pth`.
- **Custom CUDA kernels fail to compile:** the notebook automatically falls back to the pure-PyTorch implementation. It's slower, but the results are the same.

## Outputs (`results/`)

- `grid_<edit>_<mask>.jpg`: edit grids, 6 faces × 7 α values
- `metrics.csv`, `metrics_plots.png`: all numbers and plots
- `masks_eyeglass_<mask>.jpg`: original and edited eyeglass masks, plus a difference heatmap
- `identity_worst_mouth.jpg`: the faces whose identity changed most under the mouth edit
- `directions/*.pt`: the learned LELSD directions (512-d vectors), reusable by Part 3

## Observations (first run: Colab T4, 200 training batches, 16 test faces)

Full numbers are in `results/metrics.csv`, and the plots in `results/metrics_plots.png`.

| Edit | α | MSE outside region | MSE inside region | Identity sim (mean / worst face) | Faces with glasses |
|---|---|---|---|---|---|
| mouth | −1.5 | 0.00055 | 0.0087 | 0.954 / 0.866 | 6% |
| mouth | +1.5 | 0.00060 | 0.0114 | 0.970 / 0.926 | 6% |
| eyeglass (average) | −1.5 | 0.00106 | 0.0055 | 0.936 / **0.503** | **19%** |
| eyeglass (intersection) | −1.5 | 0.00118 | 0.0059 | 0.934 / **0.503** | **19%** |

Before editing, 6% of the faces (1 of 16) have eyeglasses.

1. **LELSD edits are local.** For the mouth edit, the change inside the region is about 15–20× larger than outside it.
2. **Gap 1, identity drift, is confirmed.** Identity similarity drops as the edit gets stronger. For the eyeglasses edit, the worst face falls to 0.50 cosine similarity. Part of this drop can come from the glasses themselves changing the face-recognition embedding, so the final evaluation should also measure identity on the face *without* the eye region.
3. **Gap 2, adding attributes, is partly confirmed.** LELSD already re-parses the edited image at every step, but the eyeglasses direction added glasses to only **2 of the 15** faces that didn't have them (6% → 19%). The `average` and `intersection` mask modes behave almost the same, so the way LELSD combines masks is not what limits it.
4. In this run, the learned eyeglasses direction *adds* glasses for negative α and *removes* them for positive α. A direction's sign is arbitrary, so the notebook now picks the sign that adds glasses automatically.
5. One test face (seed 102) already has StyleGAN artifacts on the forehead and nose before any edit. Keep that in mind when looking at the grids.
