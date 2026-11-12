# Generated audio: Video-Foley's RMS-ControlNet driven by loudness curves (gt/full/ours/rewas/vf), and MMAudio from the video

240 test clips (155 recordings) generated under every condition; same seed per clip.

| condition | F1@25 (labels) | F1@50 (labels) | F1@100 (labels) | F1@25 (real-audio onsets) | F1@50 (real-audio onsets) | F1@100 (real-audio onsets) | E-L1 (evaluate_v2s) | E-L1 (filtered curve) | hit count error |
|---|---|---|---|---|---|---|---|---|---|
| gt | 0.751 | 0.799 | 0.812 | 0.751 | 0.817 | 0.833 | 0.0087 | 0.0085 | 4.783 |
| full | 0.533 | 0.705 | 0.763 | 0.512 | 0.694 | 0.755 | 0.0135 | 0.0138 | 4.654 |
| ours | 0.518 | 0.690 | 0.751 | 0.493 | 0.674 | 0.742 | 0.0138 | 0.0141 | 4.833 |
| rewas | 0.472 | 0.644 | 0.725 | 0.460 | 0.640 | 0.725 | 0.0145 | 0.0148 | 6.267 |
| vf | 0.346 | 0.517 | 0.621 | 0.337 | 0.511 | 0.613 | 0.0160 | 0.0166 | 4.967 |
| mmaudio | 0.138 | 0.269 | 0.502 | 0.146 | 0.282 | 0.508 | 0.0255 | 0.0262 | 5.492 |
| mmaudio_notext | 0.137 | 0.264 | 0.460 | 0.144 | 0.277 | 0.478 | 0.0449 | 0.0450 | 12.058 |

## full - gt (paired over 155 recordings; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | -0.2180 | [-0.2601, -0.1789] | 1.000 |
| F1@50 (labels) | -0.0945 | [-0.1214, -0.0694] | 1.000 |
| F1@100 (labels) | -0.0491 | [-0.0725, -0.0276] | 1.000 |
| F1@25 (real-audio onsets) | -0.2392 | [-0.2785, -0.2021] | 1.000 |
| F1@50 (real-audio onsets) | -0.1230 | [-0.1512, -0.0975] | 1.000 |
| F1@100 (real-audio onsets) | -0.0780 | [-0.1024, -0.0552] | 1.000 |
| E-L1 (evaluate_v2s) | +0.0047 | [+0.0043, +0.0051] | 1.000 |
| E-L1 (filtered curve) | +0.0053 | [+0.0048, +0.0057] | 1.000 |
| hit count error | -0.1292 | [-0.7781, +0.5470] | 0.365 |

## full - ours (paired over 155 recordings; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | +0.0154 | [+0.0008, +0.0299] | 0.019 |
| F1@50 (labels) | +0.0151 | [+0.0014, +0.0287] | 0.018 |
| F1@100 (labels) | +0.0119 | [+0.0001, +0.0237] | 0.025 |
| F1@25 (real-audio onsets) | +0.0191 | [+0.0060, +0.0319] | 0.002 |
| F1@50 (real-audio onsets) | +0.0193 | [+0.0070, +0.0323] | 0.001 |
| F1@100 (real-audio onsets) | +0.0136 | [+0.0028, +0.0247] | 0.006 |
| E-L1 (evaluate_v2s) | -0.0003 | [-0.0005, -0.0001] | 0.003 |
| E-L1 (filtered curve) | -0.0003 | [-0.0006, -0.0001] | 0.002 |
| hit count error | -0.1792 | [-0.5771, +0.2512] | 0.207 |

## full - rewas (paired over 155 recordings; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | +0.0605 | [+0.0341, +0.0839] | 0.000 |
| F1@50 (labels) | +0.0612 | [+0.0448, +0.0780] | 0.000 |
| F1@100 (labels) | +0.0375 | [+0.0222, +0.0530] | 0.000 |
| F1@25 (real-audio onsets) | +0.0516 | [+0.0292, +0.0719] | 0.000 |
| F1@50 (real-audio onsets) | +0.0539 | [+0.0388, +0.0688] | 0.000 |
| F1@100 (real-audio onsets) | +0.0301 | [+0.0166, +0.0442] | 0.000 |
| E-L1 (evaluate_v2s) | -0.0011 | [-0.0015, -0.0007] | 0.000 |
| E-L1 (filtered curve) | -0.0010 | [-0.0015, -0.0006] | 0.000 |
| hit count error | -1.6125 | [-2.3478, -0.9341] | 0.000 |

## full - vf (paired over 155 recordings; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | +0.1873 | [+0.1541, +0.2204] | 0.000 |
| F1@50 (labels) | +0.1876 | [+0.1564, +0.2200] | 0.000 |
| F1@100 (labels) | +0.1414 | [+0.1156, +0.1684] | 0.000 |
| F1@25 (real-audio onsets) | +0.1748 | [+0.1455, +0.2036] | 0.000 |
| F1@50 (real-audio onsets) | +0.1828 | [+0.1545, +0.2130] | 0.000 |
| F1@100 (real-audio onsets) | +0.1425 | [+0.1190, +0.1667] | 0.000 |
| E-L1 (evaluate_v2s) | -0.0025 | [-0.0032, -0.0019] | 0.000 |
| E-L1 (filtered curve) | -0.0028 | [-0.0034, -0.0022] | 0.000 |
| hit count error | -0.3125 | [-1.1031, +0.4979] | 0.222 |

## full - mmaudio (paired over 155 recordings; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | +0.3953 | [+0.3530, +0.4363] | 0.000 |
| F1@50 (labels) | +0.4357 | [+0.3911, +0.4784] | 0.000 |
| F1@100 (labels) | +0.2604 | [+0.2190, +0.3048] | 0.000 |
| F1@25 (real-audio onsets) | +0.3655 | [+0.3235, +0.4051] | 0.000 |
| F1@50 (real-audio onsets) | +0.4120 | [+0.3681, +0.4564] | 0.000 |
| F1@100 (real-audio onsets) | +0.2477 | [+0.2079, +0.2890] | 0.000 |
| E-L1 (evaluate_v2s) | -0.0120 | [-0.0136, -0.0104] | 0.000 |
| E-L1 (filtered curve) | -0.0125 | [-0.0140, -0.0109] | 0.000 |
| hit count error | -0.8375 | [-1.8232, +0.1702] | 0.050 |

## full - mmaudio_notext (paired over 155 recordings; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | +0.3959 | [+0.3557, +0.4333] | 0.000 |
| F1@50 (labels) | +0.4410 | [+0.4042, +0.4756] | 0.000 |
| F1@100 (labels) | +0.3023 | [+0.2676, +0.3339] | 0.000 |
| F1@25 (real-audio onsets) | +0.3676 | [+0.3279, +0.4056] | 0.000 |
| F1@50 (real-audio onsets) | +0.4166 | [+0.3763, +0.4531] | 0.000 |
| F1@100 (real-audio onsets) | +0.2774 | [+0.2419, +0.3085] | 0.000 |
| E-L1 (evaluate_v2s) | -0.0314 | [-0.0362, -0.0269] | 0.000 |
| E-L1 (filtered curve) | -0.0312 | [-0.0358, -0.0267] | 0.000 |
| hit count error | -7.4042 | [-9.6816, -5.2614] | 0.000 |

## ours - vf (paired over 155 recordings; one-sided p that ours is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | +0.1719 | [+0.1372, +0.2070] | 0.000 |
| F1@50 (labels) | +0.1725 | [+0.1433, +0.2024] | 0.000 |
| F1@100 (labels) | +0.1295 | [+0.1060, +0.1556] | 0.000 |
| F1@25 (real-audio onsets) | +0.1557 | [+0.1238, +0.1873] | 0.000 |
| F1@50 (real-audio onsets) | +0.1635 | [+0.1350, +0.1943] | 0.000 |
| F1@100 (real-audio onsets) | +0.1289 | [+0.1057, +0.1532] | 0.000 |
| E-L1 (evaluate_v2s) | -0.0022 | [-0.0029, -0.0016] | 0.000 |
| E-L1 (filtered curve) | -0.0024 | [-0.0031, -0.0019] | 0.000 |
| hit count error | -0.1333 | [-0.9164, +0.6319] | 0.366 |

## vf - gt (paired over 155 recordings; one-sided p that vf is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | -0.4053 | [-0.4461, -0.3609] | 1.000 |
| F1@50 (labels) | -0.2821 | [-0.3237, -0.2412] | 1.000 |
| F1@100 (labels) | -0.1905 | [-0.2246, -0.1568] | 1.000 |
| F1@25 (real-audio onsets) | -0.4140 | [-0.4510, -0.3759] | 1.000 |
| F1@50 (real-audio onsets) | -0.3058 | [-0.3457, -0.2663] | 1.000 |
| F1@100 (real-audio onsets) | -0.2205 | [-0.2528, -0.1894] | 1.000 |
| E-L1 (evaluate_v2s) | +0.0073 | [+0.0067, +0.0079] | 1.000 |
| E-L1 (filtered curve) | +0.0080 | [+0.0074, +0.0087] | 1.000 |
| hit count error | +0.1833 | [-0.6438, +1.0754] | 0.667 |

## Editing one predicted event (same seed and prompt as the unedited clip)

| measure | value |
|---|---|
| clips | 40 |
| hit present in base audio | 0.975 |
| hit present after REMOVE | 0.025 |
| onset at new time after SHIFT | 0.95 |
| onset at new time in base (chance) | 0.15 |
| onset at old time after SHIFT | 0.0 |
| median decay ratio DECAY/base (target x4) | 3.36 |
| share with longer decay | 0.95 |
| RMS corr. away from the edit (remove/shift/decay) | [0.9945957359176514, 0.9943473543178298, 0.9935534530696504] |
