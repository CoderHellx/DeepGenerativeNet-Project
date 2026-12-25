### smile: every method at the same inside-region change (RMS 0.105)

| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 11.54 | 0.087 | 0.869 | 0.925 | +0.154 | n/a |
| SeFa (best layer range) | 10.89 | 0.102 | 0.779 | 0.867 | +0.160 | n/a |
| LELSD | 0.47 | 0.015 | 0.894 | 0.955 | +0.109 | n/a |
| LELSD + identity loss | 0.50 | 0.016 | 0.903 | 0.961 | +0.111 | n/a |
| Fixed mask | 0.44 | 0.014 | 0.893 | 0.957 | +0.106 | n/a |
| Fixed mask + identity loss | 0.46 | 0.015 | 0.904 | 0.963 | +0.107 | n/a |
| Dynamic mask | 0.40 | 0.013 | 0.898 | 0.963 | +0.094 | n/a |
| Ours (mask + identity) | 0.44 | 0.014 | 0.907 | 0.967 | +0.095 | n/a |

Ours minus SeFa (all layers), paired over faces, 95% bootstrap interval:
- outside (x1000): -11.103 [-12.067, -10.198]
- id_arcface: +0.039 [+0.030, +0.048]
- id_facenet: +0.042 [+0.035, +0.050]
- gain: -0.059 [-0.084, -0.037]

Ours minus SeFa (best layer range), paired over faces, 95% bootstrap interval:
- outside (x1000): -10.455 [-12.042, -9.093]
- id_arcface: +0.129 [+0.112, +0.146]
- id_facenet: +0.100 [+0.084, +0.117]
- gain: -0.065 [-0.089, -0.042]

Ours minus LELSD, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.030 [-0.046, -0.016]
- id_arcface: +0.013 [+0.011, +0.014]
- id_facenet: +0.013 [+0.011, +0.014]
- gain: -0.014 [-0.019, -0.010]

Ours minus LELSD + identity loss, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.065 [-0.078, -0.053]
- id_arcface: +0.004 [+0.002, +0.006]
- id_facenet: +0.006 [+0.005, +0.008]
- gain: -0.016 [-0.021, -0.011]

Ours minus Fixed mask, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.001 [-0.009, +0.007]
- id_arcface: +0.014 [+0.012, +0.015]
- id_facenet: +0.010 [+0.009, +0.011]
- gain: -0.011 [-0.016, -0.008]

Ours minus Dynamic mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.043 [+0.033, +0.053]
- id_arcface: +0.009 [+0.007, +0.011]
- id_facenet: +0.004 [+0.003, +0.005]
- gain: +0.001 [-0.001, +0.003]

Paired difference at the same achieved result, 95% bootstrap interval:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| CLIP gain 0.05 | Dynamic mask - SeFa (best layer range) | -1.376 [-1.548, -1.210] | +0.005 [+0.001, +0.008] | -0.005 [-0.009, -0.001] |
| CLIP gain 0.05 | Dynamic mask - LELSD | +0.018 [+0.015, +0.022] | -0.001 [-0.002, -0.000] | -0.008 [-0.009, -0.007] |
| CLIP gain 0.05 | Dynamic mask - Fixed mask | +0.018 [+0.016, +0.021] | -0.001 [-0.002, -0.001] | -0.006 [-0.006, -0.005] |
| CLIP gain 0.05 | Ours (mask + identity) - SeFa (best layer range) | -1.372 [-1.544, -1.206] | +0.006 [+0.003, +0.010] | -0.000 [-0.004, +0.003] |
| CLIP gain 0.05 | Ours (mask + identity) - LELSD | +0.022 [+0.018, +0.026] | +0.001 [+0.000, +0.001] | -0.003 [-0.004, -0.003] |
| CLIP gain 0.05 | Ours (mask + identity) - Fixed mask | +0.022 [+0.019, +0.026] | +0.001 [+0.000, +0.001] | -0.001 [-0.002, -0.001] |
| CLIP gain 0.10 | Dynamic mask - SeFa (all layers) | -4.775 [-5.211, -4.364] | -0.006 [-0.011, -0.001] | -0.049 [-0.057, -0.041] |
| CLIP gain 0.10 | Dynamic mask - SeFa (best layer range) | -4.536 [-5.161, -3.971] | +0.019 [+0.011, +0.027] | -0.008 [-0.019, +0.003] |
| CLIP gain 0.10 | Dynamic mask - LELSD | +0.077 [+0.064, +0.090] | -0.004 [-0.005, -0.002] | -0.024 [-0.027, -0.022] |
| CLIP gain 0.10 | Dynamic mask - Fixed mask | +0.078 [+0.069, +0.087] | -0.004 [-0.005, -0.003] | -0.018 [-0.020, -0.017] |
| CLIP gain 0.10 | Ours (mask + identity) - SeFa (all layers) | -4.751 [-5.186, -4.340] | +0.000 [-0.005, +0.005] | -0.036 [-0.043, -0.028] |
| CLIP gain 0.10 | Ours (mask + identity) - SeFa (best layer range) | -4.512 [-5.138, -3.947] | +0.025 [+0.017, +0.033] | +0.005 [-0.004, +0.015] |
| CLIP gain 0.10 | Ours (mask + identity) - LELSD | +0.101 [+0.084, +0.118] | +0.003 [+0.002, +0.004] | -0.011 [-0.013, -0.009] |
| CLIP gain 0.10 | Ours (mask + identity) - Fixed mask | +0.102 [+0.089, +0.116] | +0.003 [+0.001, +0.003] | -0.005 [-0.006, -0.003] |
| CLIP gain 0.15 | Dynamic mask - SeFa (all layers) | -9.509 [-10.437, -8.634] | -0.041 [-0.051, -0.031] | -0.125 [-0.138, -0.113] |
| CLIP gain 0.15 | Dynamic mask - SeFa (best layer range) | -8.423 [-9.816, -7.222] | +0.008 [-0.007, +0.023] | -0.049 [-0.065, -0.031] |
| CLIP gain 0.15 | Dynamic mask - LELSD | +0.420 [+0.377, +0.467] | -0.023 [-0.027, -0.020] | -0.062 [-0.067, -0.057] |
| CLIP gain 0.15 | Dynamic mask - Fixed mask | +0.421 [+0.385, +0.461] | -0.025 [-0.028, -0.022] | -0.054 [-0.058, -0.051] |
| CLIP gain 0.15 | Ours (mask + identity) - SeFa (all layers) | -9.440 [-10.366, -8.569] | -0.021 [-0.031, -0.012] | -0.101 [-0.114, -0.089] |
| CLIP gain 0.15 | Ours (mask + identity) - SeFa (best layer range) | -8.354 [-9.743, -7.154] | +0.027 [+0.013, +0.042] | -0.025 [-0.040, -0.008] |
| CLIP gain 0.15 | Ours (mask + identity) - LELSD | +0.490 [+0.435, +0.549] | -0.004 [-0.007, -0.001] | -0.038 [-0.042, -0.034] |
| CLIP gain 0.15 | Ours (mask + identity) - Fixed mask | +0.491 [+0.445, +0.540] | -0.005 [-0.009, -0.002] | -0.030 [-0.035, -0.026] |

### eyeglasses: every method at the same inside-region change (RMS 0.072)

| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 7.77 | 0.083 | 0.880 | 0.910 | +0.065 | 15% |
| SeFa (best layer range) | 7.22 | 0.087 | 0.878 | 0.918 | +0.093 | 21% |
| Mean difference (start) | 5.74 | 0.079 | 0.843 | 0.875 | +0.081 | 23% |
| LELSD | 0.72 | 0.024 | 0.921 | 0.932 | +0.050 | 11% |
| LELSD + identity loss | 2.32 | 0.050 | 0.893 | 0.918 | +0.066 | 17% |
| Fixed mask | 1.09 | 0.030 | 0.921 | 0.938 | +0.048 | 9% |
| Fixed mask + identity loss | 1.82 | 0.046 | 0.891 | 0.914 | +0.075 | 17% |
| Dynamic mask | 0.88 | 0.028 | 0.920 | 0.936 | +0.073 | 15% |
| Ours (mask + identity) | 1.07 | 0.035 | 0.914 | 0.936 | +0.097 | 21% |
| Ours, eyes in mask | 0.18 | 0.012 | 0.925 | 0.935 | +0.011 | 0% |

Ours minus SeFa (all layers), paired over faces, 95% bootstrap interval:
- outside (x1000): -6.701 [-7.473, -5.993]
- id_arcface: +0.035 [+0.019, +0.051]
- id_facenet: +0.025 [+0.011, +0.039]
- gain: +0.032 [+0.008, +0.056]

Ours minus SeFa (best layer range), paired over faces, 95% bootstrap interval:
- outside (x1000): -6.158 [-7.184, -5.220]
- id_arcface: +0.036 [+0.023, +0.049]
- id_facenet: +0.018 [+0.009, +0.028]
- gain: +0.003 [-0.014, +0.021]

Ours minus Mean difference (start), paired over faces, 95% bootstrap interval:
- outside (x1000): -4.677 [-5.264, -4.130]
- id_arcface: +0.072 [+0.054, +0.091]
- id_facenet: +0.061 [+0.042, +0.082]
- gain: +0.016 [-0.009, +0.038]

Ours minus LELSD, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.350 [+0.298, +0.406]
- id_arcface: -0.007 [-0.019, +0.006]
- id_facenet: +0.003 [-0.008, +0.015]
- gain: +0.047 [+0.023, +0.074]

Ours minus LELSD + identity loss, paired over faces, 95% bootstrap interval:
- outside (x1000): -1.257 [-1.460, -1.086]
- id_arcface: +0.021 [+0.015, +0.028]
- id_facenet: +0.018 [+0.012, +0.024]
- gain: +0.031 [+0.017, +0.045]

Ours minus Fixed mask, paired over faces, 95% bootstrap interval:
- outside (x1000): -0.022 [-0.199, +0.120]
- id_arcface: -0.006 [-0.020, +0.006]
- id_facenet: -0.002 [-0.015, +0.009]
- gain: +0.049 [+0.021, +0.081]

Ours minus Dynamic mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.187 [+0.137, +0.236]
- id_arcface: -0.006 [-0.014, +0.002]
- id_facenet: -0.000 [-0.007, +0.007]
- gain: +0.024 [+0.011, +0.038]

Identity when the attribute was added to the same share of faces that lacked it (parser):

| Method | FaceNet @25% | FaceNet @50% | ArcFace @50% | Outside change @50% (x1000) | Highest share |
| --- | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 0.776 | 0.546 | 0.420 | 43.956 | 73% |
| SeFa (best layer range) | 0.901 | 0.798 | 0.720 | 15.818 | 73% |
| Mean difference (start) | 0.861 | 0.716 | 0.649 | 14.232 | 100% |
| LELSD | 0.817 | 0.650 | 0.564 | 6.258 | 62% |
| LELSD + identity loss | - | - | - | - | 21% |
| Fixed mask | 0.803 | - | - | - | 43% |
| Fixed mask + identity loss | - | - | - | - | 21% |
| Dynamic mask | 0.881 | 0.758 | 0.694 | 4.144 | 93% |
| Ours (mask + identity) | 0.918 | 0.778 | 0.707 | 4.507 | 70% |
| Ours, eyes in mask | - | - | - | - | 0% |

Paired difference at the same achieved result, 95% bootstrap interval:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| 25% added | Dynamic mask - SeFa (all layers) | -19.333 [-21.255, -17.474] | +0.105 [+0.086, +0.124] | +0.158 [+0.140, +0.177] |
| 25% added | Dynamic mask - SeFa (best layer range) | -6.827 [-8.053, -5.722] | -0.020 [-0.029, -0.010] | -0.007 [-0.018, +0.005] |
| 25% added | Dynamic mask - Mean difference (start) | -4.592 [-5.217, -4.021] | +0.019 [+0.003, +0.038] | +0.021 [+0.006, +0.038] |
| 25% added | Dynamic mask - LELSD | -0.568 [-0.731, -0.414] | +0.064 [+0.053, +0.076] | +0.068 [+0.059, +0.076] |
| 25% added | Dynamic mask - Fixed mask | -2.366 [-2.830, -1.963] | +0.078 [+0.062, +0.095] | +0.102 [+0.089, +0.117] |
| 25% added | Ours (mask + identity) - SeFa (all layers) | -19.746 [-21.672, -17.880] | +0.142 [+0.118, +0.167] | +0.202 [+0.179, +0.226] |
| 25% added | Ours (mask + identity) - SeFa (best layer range) | -7.241 [-8.465, -6.120] | +0.017 [+0.005, +0.030] | +0.037 [+0.022, +0.052] |
| 25% added | Ours (mask + identity) - Mean difference (start) | -5.005 [-5.652, -4.402] | +0.057 [+0.037, +0.079] | +0.065 [+0.044, +0.086] |
| 25% added | Ours (mask + identity) - LELSD | -0.981 [-1.112, -0.860] | +0.102 [+0.085, +0.119] | +0.112 [+0.098, +0.125] |
| 25% added | Ours (mask + identity) - Fixed mask | -2.779 [-3.248, -2.361] | +0.115 [+0.100, +0.131] | +0.147 [+0.134, +0.159] |
| 50% added | Dynamic mask - SeFa (all layers) | -39.812 [-43.540, -36.287] | +0.212 [+0.178, +0.245] | +0.274 [+0.249, +0.298] |
| 50% added | Dynamic mask - SeFa (best layer range) | -11.673 [-13.902, -9.715] | -0.040 [-0.062, -0.018] | -0.027 [-0.043, -0.008] |
| 50% added | Dynamic mask - Mean difference (start) | -10.088 [-11.773, -8.647] | +0.042 [+0.016, +0.070] | +0.044 [+0.020, +0.068] |
| 50% added | Dynamic mask - LELSD | -2.114 [-2.505, -1.741] | +0.107 [+0.089, +0.125] | +0.129 [+0.115, +0.142] |
| 50% added | Ours (mask + identity) - SeFa (all layers) | -39.448 [-43.083, -35.984] | +0.232 [+0.184, +0.279] | +0.287 [+0.250, +0.323] |
| 50% added | Ours (mask + identity) - SeFa (best layer range) | -11.310 [-13.514, -9.418] | -0.020 [-0.052, +0.012] | -0.013 [-0.040, +0.014] |
| 50% added | Ours (mask + identity) - Mean difference (start) | -9.724 [-11.436, -8.276] | +0.062 [+0.023, +0.102] | +0.058 [+0.020, +0.095] |
| 50% added | Ours (mask + identity) - LELSD | -1.750 [-2.053, -1.476] | +0.127 [+0.099, +0.157] | +0.143 [+0.118, +0.167] |

### hat: every method at the same inside-region change (RMS 0.087)

| Method | Outside change (MSE x1000) | LPIPS | ArcFace sim | FaceNet sim | CLIP gain | Added (parser) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | 2.61 | 0.069 | 0.859 | 0.890 | +0.015 | 2% |
| SeFa (best layer range) | 5.48 | 0.077 | 0.935 | 0.957 | +0.045 | 8% |
| Mean difference (start) | 3.87 | 0.070 | 0.947 | 0.967 | +0.066 | 12% |
| LELSD | 5.94 | 0.065 | 0.942 | 0.965 | +0.030 | 10% |
| LELSD + identity loss | 6.79 | 0.065 | 0.950 | 0.972 | +0.034 | 3% |
| Fixed mask | 5.19 | 0.070 | 0.936 | 0.961 | +0.039 | 9% |
| Fixed mask + identity loss | 5.56 | 0.077 | 0.930 | 0.962 | +0.040 | 7% |
| Dynamic mask | 2.62 | 0.066 | 0.941 | 0.962 | +0.053 | 11% |
| Ours (mask + identity) | 3.14 | 0.067 | 0.935 | 0.962 | +0.053 | 10% |

Ours minus SeFa (all layers), paired over faces, 95% bootstrap interval:
- outside (x1000): +0.528 [+0.178, +0.904]
- id_arcface: +0.076 [+0.062, +0.090]
- id_facenet: +0.072 [+0.056, +0.088]
- gain: +0.038 [+0.015, +0.066]

Ours minus SeFa (best layer range), paired over faces, 95% bootstrap interval:
- outside (x1000): -2.345 [-3.388, -1.393]
- id_arcface: -0.001 [-0.006, +0.005]
- id_facenet: +0.005 [-0.004, +0.014]
- gain: +0.008 [-0.012, +0.028]

Ours minus Mean difference (start), paired over faces, 95% bootstrap interval:
- outside (x1000): -0.731 [-1.388, -0.150]
- id_arcface: -0.012 [-0.018, -0.006]
- id_facenet: -0.005 [-0.011, +0.002]
- gain: -0.013 [-0.033, +0.004]

Ours minus LELSD, paired over faces, 95% bootstrap interval:
- outside (x1000): -2.798 [-3.925, -1.799]
- id_arcface: -0.007 [-0.011, -0.004]
- id_facenet: -0.002 [-0.008, +0.003]
- gain: +0.023 [+0.012, +0.035]

Ours minus LELSD + identity loss, paired over faces, 95% bootstrap interval:
- outside (x1000): -3.648 [-4.918, -2.505]
- id_arcface: -0.016 [-0.019, -0.013]
- id_facenet: -0.010 [-0.015, -0.005]
- gain: +0.019 [+0.006, +0.034]

Ours minus Fixed mask, paired over faces, 95% bootstrap interval:
- outside (x1000): -2.055 [-2.808, -1.373]
- id_arcface: -0.002 [-0.005, +0.002]
- id_facenet: +0.001 [-0.004, +0.006]
- gain: +0.015 [+0.002, +0.028]

Ours minus Dynamic mask, paired over faces, 95% bootstrap interval:
- outside (x1000): +0.519 [+0.172, +0.878]
- id_arcface: -0.007 [-0.011, -0.003]
- id_facenet: -0.000 [-0.004, +0.004]
- gain: -0.000 [-0.012, +0.011]

Identity when the attribute was added to the same share of faces that lacked it (parser):

| Method | FaceNet @25% | FaceNet @50% | ArcFace @50% | Outside change @50% (x1000) | Highest share |
| --- | ---: | ---: | ---: | ---: | ---: |
| SeFa (all layers) | - | - | - | - | 19% |
| SeFa (best layer range) | 0.706 | 0.545 | 0.418 | 28.996 | 59% |
| Mean difference (start) | 0.897 | 0.813 | 0.713 | 14.043 | 86% |
| LELSD | 0.780 | - | - | - | 25% |
| LELSD + identity loss | - | - | - | - | 10% |
| Fixed mask | 0.795 | - | - | - | 29% |
| Fixed mask + identity loss | - | - | - | - | 10% |
| Dynamic mask | 0.873 | 0.763 | 0.657 | 14.491 | 52% |
| Ours (mask + identity) | - | - | - | - | 11% |

Paired difference at the same achieved result, 95% bootstrap interval:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| 25% added | Dynamic mask - SeFa (best layer range) | -11.774 [-14.542, -9.163] | +0.167 [+0.138, +0.198] | +0.192 [+0.168, +0.216] |
| 25% added | Dynamic mask - Mean difference (start) | -1.178 [-1.959, -0.424] | -0.024 [-0.034, -0.015] | -0.032 [-0.042, -0.022] |
| 25% added | Dynamic mask - LELSD | -23.106 [-29.032, -17.786] | +0.093 [+0.076, +0.111] | +0.123 [+0.110, +0.136] |
| 25% added | Dynamic mask - Fixed mask | -20.313 [-25.245, -15.982] | +0.077 [+0.064, +0.091] | +0.112 [+0.100, +0.124] |
| 50% added | Dynamic mask - SeFa (best layer range) | -14.506 [-19.216, -10.151] | +0.218 [+0.176, +0.263] | +0.239 [+0.208, +0.270] |
| 50% added | Dynamic mask - Mean difference (start) | +0.447 [-1.063, +2.065] | -0.050 [-0.069, -0.032] | -0.056 [-0.072, -0.040] |

### Second training seed

| Attribute | Method | Seed | Highest added share | FaceNet @50% added | Outside @50% (x1000) | FaceNet @ gain 0.10 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| smile | LELSD | first | n/a | n/a | n/a | 0.961 |
| smile | LELSD | second | n/a | n/a | n/a | - |
| smile | Ours (mask + identity) | first | n/a | n/a | n/a | 0.964 |
| smile | Ours (mask + identity) | second | n/a | n/a | n/a | 0.931 |
| eyeglasses | LELSD | first | 62% | 0.650 | 6.26 | n/a |
| eyeglasses | LELSD | second | 70% | 0.638 | 5.59 | n/a |
| eyeglasses | Ours (mask + identity) | first | 70% | 0.778 | 4.51 | n/a |
| eyeglasses | Ours (mask + identity) | second | 50% | 0.772 | 5.20 | n/a |
| hat | LELSD | first | 25% | - | - | n/a |
| hat | LELSD | second | 0% | - | - | n/a |
| hat | Ours (mask + identity) | first | 11% | - | - | n/a |
| hat | Ours (mask + identity) | second | 14% | - | - | n/a |

Second seed, paired difference at the same result:

| Level | Difference | Outside (x1000) | FaceNet | ArcFace |
| --- | --- | ---: | ---: | ---: |
| smile, CLIP gain 0.05 | Ours (mask + identity) - LELSD | -0.055 [-0.061, -0.049] | +0.014 [+0.012, +0.016] | +0.029 [+0.026, +0.032] |
| eyeglasses, 25% added | Ours (mask + identity) - LELSD | -0.198 [-0.292, -0.107] | +0.114 [+0.091, +0.137] | +0.115 [+0.096, +0.134] |
| eyeglasses, 50% added | Ours (mask + identity) - LELSD | -0.396 [-0.609, -0.187] | +0.134 [+0.094, +0.173] | +0.136 [+0.101, +0.172] |
