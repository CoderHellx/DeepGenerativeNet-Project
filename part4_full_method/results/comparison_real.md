### smile: every method at the same inside-region change (RMS 0.133)

| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 13.79 | 0.110 | 0.792 | 0.889 | +0.203 | n/a |
| SeFa (best layer range) | 17.28 | 0.151 | 0.654 | 0.765 | +0.262 | n/a |
| LELSD | 1.25 | 0.037 | 0.817 | 0.905 | +0.081 | n/a |
| LELSD + identity loss | 1.33 | 0.038 | 0.833 | 0.920 | +0.078 | n/a |
| Fixed mask | 1.12 | 0.034 | 0.821 | 0.912 | +0.073 | n/a |
| Fixed mask + identity loss | 1.10 | 0.033 | 0.845 | 0.930 | +0.064 | n/a |
| Dynamic mask | 0.98 | 0.031 | 0.835 | 0.925 | +0.051 | n/a |
| Ours (mask + identity) | 1.03 | 0.032 | 0.854 | 0.938 | +0.046 | n/a |

Ours minus SeFa (all layers), paired over faces, 95% bootstrap interval:
- outside (x1000): -12.764 [-15.918, -10.340]
- id_arcface: +0.062 [+0.047, +0.079]
- id_facenet: +0.049 [+0.036, +0.063]
- gain: -0.157 [-0.211, -0.108]

Ours minus SeFa (best layer range), paired over faces, 95% bootstrap interval:
- outside (x1000): -16.255 [-19.023, -13.718]
- id_arcface: +0.201 [+0.179, +0.223]
- id_facenet: +0.173 [+0.149, +0.199]
- gain: -0.216 [-0.279, -0.156]

Ours minus LELSD, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.224 [-0.285, -0.172]
- id_arcface: +0.037 [+0.032, +0.042]
- id_facenet: +0.033 [+0.027, +0.040]
- gain: -0.035 [-0.050, -0.022]

Ours minus LELSD + identity loss, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.302 [-0.357, -0.252]
- id_arcface: +0.021 [+0.017, +0.026]
- id_facenet: +0.018 [+0.014, +0.022]
- gain: -0.032 [-0.046, -0.020]

Ours minus Fixed mask, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.095 [-0.132, -0.066]
- id_arcface: +0.034 [+0.029, +0.038]
- id_facenet: +0.026 [+0.021, +0.032]
- gain: -0.027 [-0.038, -0.017]

Ours minus Dynamic mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.050 [+0.027, +0.072]
- id_arcface: +0.019 [+0.015, +0.023]
- id_facenet: +0.013 [+0.010, +0.016]
- gain: -0.005 [-0.010, -0.001]

Paired difference at the same achieved result, 95% bootstrap interval:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| CLIP gain 0.05 | Dynamic mask - SeFa (best layer range) | -1.714 [-2.025, -1.436] | -0.031 [-0.041, -0.022] | -0.089 [-0.101, -0.077] |
| CLIP gain 0.05 | Dynamic mask - LELSD | +0.295 [+0.261, +0.332] | -0.019 [-0.023, -0.016] | -0.052 [-0.057, -0.047] |
| CLIP gain 0.05 | Dynamic mask - Fixed mask | +0.286 [+0.255, +0.320] | -0.017 [-0.020, -0.014] | -0.040 [-0.044, -0.037] |
| CLIP gain 0.05 | Ours (mask + identity) - SeFa (best layer range) | -1.509 [-1.816, -1.233] | -0.026 [-0.037, -0.017] | -0.087 [-0.099, -0.075] |
| CLIP gain 0.05 | Ours (mask + identity) - LELSD | +0.501 [+0.440, +0.567] | -0.015 [-0.019, -0.012] | -0.050 [-0.056, -0.044] |
| CLIP gain 0.05 | Ours (mask + identity) - Fixed mask | +0.491 [+0.434, +0.555] | -0.013 [-0.016, -0.010] | -0.038 [-0.045, -0.033] |
| CLIP gain 0.10 | Dynamic mask - SeFa (all layers) | -2.675 [-3.870, -1.717] | -0.156 [-0.187, -0.129] | -0.249 [-0.267, -0.231] |
| CLIP gain 0.10 | Dynamic mask - SeFa (best layer range) | -3.089 [-3.792, -2.442] | -0.111 [-0.142, -0.085] | -0.189 [-0.206, -0.172] |
| CLIP gain 0.10 | Dynamic mask - LELSD | +1.278 [+1.135, +1.436] | -0.081 [-0.098, -0.066] | -0.117 [-0.128, -0.106] |
| CLIP gain 0.10 | Dynamic mask - Fixed mask | +1.172 [+1.045, +1.318] | -0.071 [-0.087, -0.058] | -0.096 [-0.105, -0.088] |

### eyeglasses: every method at the same inside-region change (RMS 0.073)

| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 9.66 | 0.099 | 0.844 | 0.899 | -0.001 | 0% |
| SeFa (best layer range) | 8.85 | 0.103 | 0.864 | 0.905 | +0.182 | 29% |
| Mean difference (start) | 7.76 | 0.100 | 0.797 | 0.845 | +0.105 | 22% |
| LELSD | 0.77 | 0.020 | 0.917 | 0.930 | -0.005 | 0% |
| LELSD + identity loss | 4.33 | 0.078 | 0.828 | 0.883 | +0.055 | 10% |
| Fixed mask | 1.41 | 0.031 | 0.903 | 0.933 | +0.004 | 0% |
| Fixed mask + identity loss | 4.10 | 0.074 | 0.827 | 0.891 | +0.072 | 11% |
| Dynamic mask | 1.17 | 0.027 | 0.907 | 0.922 | +0.066 | 9% |
| Ours (mask + identity) | 2.11 | 0.049 | 0.879 | 0.907 | +0.169 | 20% |
| Ours, eyes in mask | 0.12 | 0.009 | 0.944 | 0.941 | +0.015 | 0% |

Ours minus SeFa (all layers), paired over faces, 95% bootstrap interval:
- outside (x1000): -7.544 [-8.674, -6.457]
- id_arcface: +0.035 [+0.003, +0.065]
- id_facenet: +0.008 [-0.025, +0.036]
- gain: +0.170 [+0.079, +0.276]

Ours minus SeFa (best layer range), paired over faces, 95% bootstrap interval:
- outside (x1000): -6.737 [-7.990, -5.670]
- id_arcface: +0.015 [+0.002, +0.028]
- id_facenet: +0.002 [-0.014, +0.016]
- gain: -0.013 [-0.054, +0.023]

Ours minus Mean difference (start), paired over faces, 95% bootstrap interval:
- outside (x1000): -5.646 [-6.780, -4.666]
- id_arcface: +0.082 [+0.066, +0.098]
- id_facenet: +0.061 [+0.045, +0.077]
- gain: +0.064 [+0.021, +0.105]

Ours minus LELSD, paired over faces, 95% bootstrap interval:
- outside (x1000): +1.346 [+1.154, +1.549]
- id_arcface: -0.038 [-0.067, -0.013]
- id_facenet: -0.023 [-0.055, +0.004]
- gain: +0.174 [+0.087, +0.273]

Ours minus LELSD + identity loss, paired over faces, 95% bootstrap interval:
- outside (x1000): -2.218 [-2.565, -1.898]
- id_arcface: +0.051 [+0.029, +0.071]
- id_facenet: +0.024 [+0.004, +0.042]
- gain: +0.114 [+0.058, +0.180]

Ours minus Fixed mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.704 [+0.538, +0.869]
- id_arcface: -0.023 [-0.052, +0.002]
- id_facenet: -0.027 [-0.058, +0.001]
- gain: +0.165 [+0.079, +0.263]

Ours minus Dynamic mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.946 [+0.797, +1.126]
- id_arcface: -0.027 [-0.046, -0.011]
- id_facenet: -0.016 [-0.034, +0.001]
- gain: +0.104 [+0.045, +0.169]

Identity when the attribute was added to the same share of faces that lacked it (parser):

| Method | FaceNet @25% | FaceNet @50% | ArcFace @50% | Outside change @50% (x1000) | Highest share |
| --- | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 0.656 | 0.397 | 0.302 | 59.312 | 81% |
| SeFa (best layer range) | 0.914 | 0.783 | 0.705 | 17.621 | 88% |
| Mean difference (start) | 0.829 | 0.636 | 0.570 | 15.737 | 100% |
| LELSD | 0.717 | 0.532 | 0.498 | 8.595 | 78% |
| LELSD + identity loss | - | - | - | - | 16% |
| Fixed mask | 0.705 | 0.479 | 0.381 | 15.166 | 50% |
| Fixed mask + identity loss | - | - | - | - | 16% |
| Dynamic mask | 0.850 | 0.694 | 0.652 | 4.326 | 100% |
| Ours (mask + identity) | 0.880 | 0.717 | 0.671 | 5.709 | 78% |
| Ours, eyes in mask | - | - | - | - | 3% |

Paired difference at the same achieved result, 95% bootstrap interval:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| 25% added | Dynamic mask - SeFa (all layers) | -26.960 [-30.663, -23.411] | +0.194 [+0.154, +0.232] | +0.276 [+0.245, +0.309] |
| 25% added | Dynamic mask - SeFa (best layer range) | -6.251 [-7.401, -5.246] | -0.064 [-0.086, -0.042] | -0.052 [-0.070, -0.035] |
| 25% added | Dynamic mask - Mean difference (start) | -6.285 [-7.479, -5.222] | +0.021 [-0.003, +0.044] | +0.047 [+0.029, +0.065] |
| 25% added | Dynamic mask - LELSD | -1.526 [-1.868, -1.209] | +0.133 [+0.109, +0.156] | +0.130 [+0.116, +0.145] |
| 25% added | Dynamic mask - Fixed mask | -4.837 [-5.691, -4.068] | +0.145 [+0.124, +0.165] | +0.198 [+0.180, +0.215] |
| 25% added | Ours (mask + identity) - SeFa (all layers) | -26.465 [-30.176, -22.889] | +0.224 [+0.184, +0.264] | +0.300 [+0.264, +0.338] |
| 25% added | Ours (mask + identity) - SeFa (best layer range) | -5.755 [-6.941, -4.723] | -0.033 [-0.049, -0.019] | -0.028 [-0.038, -0.018] |
| 25% added | Ours (mask + identity) - Mean difference (start) | -5.789 [-7.018, -4.733] | +0.051 [+0.031, +0.070] | +0.071 [+0.052, +0.089] |
| 25% added | Ours (mask + identity) - LELSD | -1.030 [-1.258, -0.815] | +0.163 [+0.132, +0.194] | +0.154 [+0.129, +0.179] |
| 25% added | Ours (mask + identity) - Fixed mask | -4.341 [-5.107, -3.648] | +0.175 [+0.150, +0.201] | +0.222 [+0.195, +0.246] |
| 50% added | Dynamic mask - SeFa (all layers) | -54.986 [-64.343, -46.580] | +0.297 [+0.246, +0.345] | +0.350 [+0.316, +0.384] |
| 50% added | Dynamic mask - SeFa (best layer range) | -13.295 [-15.927, -11.020] | -0.090 [-0.124, -0.054] | -0.054 [-0.081, -0.025] |
| 50% added | Dynamic mask - Mean difference (start) | -11.411 [-13.808, -9.265] | +0.057 [+0.016, +0.099] | +0.082 [+0.054, +0.109] |
| 50% added | Dynamic mask - LELSD | -4.269 [-5.190, -3.421] | +0.161 [+0.122, +0.199] | +0.154 [+0.131, +0.176] |
| 50% added | Dynamic mask - Fixed mask | -10.840 [-12.784, -9.051] | +0.215 [+0.176, +0.250] | +0.271 [+0.249, +0.294] |
| 50% added | Ours (mask + identity) - SeFa (all layers) | -53.603 [-62.871, -45.314] | +0.321 [+0.264, +0.374] | +0.369 [+0.324, +0.412] |
| 50% added | Ours (mask + identity) - SeFa (best layer range) | -11.912 [-14.574, -9.617] | -0.066 [-0.102, -0.030] | -0.034 [-0.060, -0.009] |
| 50% added | Ours (mask + identity) - Mean difference (start) | -10.028 [-12.501, -7.887] | +0.081 [+0.031, +0.133] | +0.101 [+0.060, +0.140] |
| 50% added | Ours (mask + identity) - LELSD | -2.886 [-3.479, -2.324] | +0.185 [+0.137, +0.231] | +0.173 [+0.139, +0.205] |
| 50% added | Ours (mask + identity) - Fixed mask | -9.457 [-11.232, -7.906] | +0.238 [+0.187, +0.284] | +0.290 [+0.257, +0.321] |

### hat: every method at the same inside-region change (RMS 0.102)

| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 2.06 | 0.083 | 0.866 | 0.904 | -0.014 | 0% |
| SeFa (best layer range) | 4.49 | 0.102 | 0.862 | 0.908 | +0.016 | 0% |
| Mean difference (start) | 3.76 | 0.101 | 0.900 | 0.944 | +0.014 | 2% |
| LELSD | 7.45 | 0.091 | 0.882 | 0.929 | +0.001 | 0% |
| LELSD + identity loss | 7.24 | 0.085 | 0.896 | 0.938 | -0.023 | 0% |
| Fixed mask | 7.50 | 0.103 | 0.859 | 0.914 | +0.008 | 0% |
| Fixed mask + identity loss | 6.97 | 0.105 | 0.848 | 0.912 | -0.026 | 0% |
| Dynamic mask | 3.35 | 0.107 | 0.860 | 0.914 | +0.015 | 3% |
| Ours (mask + identity) | 4.66 | 0.100 | 0.847 | 0.910 | -0.034 | 0% |

Ours minus SeFa (all layers), paired over faces, 95% bootstrap interval:
- outside (x1000): +2.606 [+1.042, +5.257]
- id_arcface: -0.019 [-0.030, -0.008]
- id_facenet: +0.006 [-0.013, +0.027]
- gain: -0.020 [-0.044, +0.004]

Ours minus SeFa (best layer range), paired over faces, 95% bootstrap interval:
- outside (x1000): +0.172 [-1.613, +2.884]
- id_arcface: -0.015 [-0.027, -0.003]
- id_facenet: +0.002 [-0.018, +0.028]
- gain: -0.049 [-0.085, -0.013]

Ours minus Mean difference (start), paired over faces, 95% bootstrap interval:
- outside (x1000): +0.909 [-0.610, +3.288]
- id_arcface: -0.053 [-0.064, -0.041]
- id_facenet: -0.034 [-0.045, -0.024]
- gain: -0.048 [-0.084, -0.014]

Ours minus LELSD, paired over faces, 95% bootstrap interval:
- outside (x1000): -2.790 [-6.815, +1.087]
- id_arcface: -0.035 [-0.046, -0.025]
- id_facenet: -0.020 [-0.030, -0.009]
- gain: -0.035 [-0.068, -0.004]

Ours minus LELSD + identity loss, paired over faces, 95% bootstrap interval:
- outside (x1000): -2.575 [-6.404, +1.147]
- id_arcface: -0.049 [-0.056, -0.043]
- id_facenet: -0.029 [-0.036, -0.022]
- gain: -0.010 [-0.035, +0.012]

Ours minus Fixed mask, paired over faces, 95% bootstrap interval:
- outside (x1000): -2.840 [-6.533, +0.760]
- id_arcface: -0.012 [-0.023, -0.002]
- id_facenet: -0.005 [-0.018, +0.008]
- gain: -0.041 [-0.075, -0.010]

Ours minus Dynamic mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +1.314 [-0.224, +3.905]
- id_arcface: -0.013 [-0.023, -0.001]
- id_facenet: -0.004 [-0.015, +0.006]
- gain: -0.049 [-0.087, -0.014]

Identity when the attribute was added to the same share of faces that lacked it (parser):

| Method | FaceNet @25% | FaceNet @50% | ArcFace @50% | Outside change @50% (x1000) | Highest share |
| --- | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | - | - | - | - | 0% |
| SeFa (best layer range) | 0.559 | 0.415 | 0.296 | 37.519 | 55% |
| Mean difference (start) | 0.851 | 0.795 | 0.704 | 10.073 | 100% |
| LELSD | - | - | - | - | 6% |
| LELSD + identity loss | - | - | - | - | 0% |
| Fixed mask | - | - | - | - | 6% |
| Fixed mask + identity loss | - | - | - | - | 0% |
| Dynamic mask | 0.739 | 0.626 | 0.551 | 14.319 | 65% |
| Ours (mask + identity) | - | - | - | - | 0% |

Paired difference at the same achieved result, 95% bootstrap interval:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| 25% added | Dynamic mask - SeFa (best layer range) | -14.910 [-18.177, -11.793] | +0.180 [+0.131, +0.231] | +0.220 [+0.189, +0.253] |
| 25% added | Dynamic mask - Mean difference (start) | +2.271 [+0.086, +4.582] | -0.111 [-0.135, -0.091] | -0.112 [-0.131, -0.092] |
| 50% added | Dynamic mask - SeFa (best layer range) | -23.201 [-30.065, -17.022] | +0.211 [+0.150, +0.273] | +0.255 [+0.216, +0.297] |
| 50% added | Dynamic mask - Mean difference (start) | +4.246 [+1.127, +7.683] | -0.168 [-0.199, -0.142] | -0.152 [-0.178, -0.128] |

### Second training seed

| Attribute | Method | Seed | Highest added share | FaceNet @50% added | Outside @50% (x1000) | FaceNet @ gain 0.10 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| smile | LELSD | first | n/a | n/a | n/a | 0.874 |
| smile | LELSD | second | n/a | n/a | n/a | - |
| smile | Ours (mask + identity) | first | n/a | n/a | n/a | - |
| smile | Ours (mask + identity) | second | n/a | n/a | n/a | 0.703 |
| eyeglasses | LELSD | first | 78% | 0.532 | 8.59 | n/a |
| eyeglasses | LELSD | second | 78% | 0.511 | 9.76 | n/a |
| eyeglasses | Ours (mask + identity) | first | 78% | 0.717 | 5.71 | n/a |
| eyeglasses | Ours (mask + identity) | second | 56% | 0.709 | 9.04 | n/a |
| hat | LELSD | first | 6% | - | - | n/a |
| hat | LELSD | second | 0% | - | - | n/a |
| hat | Ours (mask + identity) | first | 0% | - | - | n/a |
| hat | Ours (mask + identity) | second | 0% | - | - | n/a |

Second seed, paired difference at the same result:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| eyeglasses, 25% added | Ours (mask + identity) - LELSD | +0.152 [-0.088, +0.388] | +0.207 [+0.170, +0.243] | +0.179 [+0.153, +0.205] |
| eyeglasses, 50% added | Ours (mask + identity) - LELSD | -0.724 [-1.422, -0.066] | +0.198 [+0.138, +0.257] | +0.173 [+0.132, +0.213] |
