# Job 5: audio from Video-Foley's RMS-ControlNet

240 test clips (155 recordings) generated under every condition; same prompt and seed per clip.

| condition | F1@25 (labels) | F1@50 (labels) | F1@100 (labels) | F1@25 (real-audio onsets) | F1@50 (real-audio onsets) | F1@100 (real-audio onsets) | E-L1 (evaluate_v2s) | E-L1 (filtered curve) | hit count error |
|---|---|---|---|---|---|---|---|---|---|
| gt | 0.751 | 0.799 | 0.812 | 0.751 | 0.817 | 0.833 | 0.0087 | 0.0085 | 4.783 |
| ours | 0.518 | 0.690 | 0.751 | 0.493 | 0.674 | 0.742 | 0.0138 | 0.0141 | 4.833 |
| vf | 0.346 | 0.517 | 0.621 | 0.337 | 0.511 | 0.613 | 0.0160 | 0.0166 | 4.967 |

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

## ours - gt (paired over 155 recordings; one-sided p that ours is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| F1@25 (labels) | -0.2333 | [-0.2757, -0.1916] | 1.000 |
| F1@50 (labels) | -0.1096 | [-0.1387, -0.0817] | 1.000 |
| F1@100 (labels) | -0.0610 | [-0.0840, -0.0391] | 1.000 |
| F1@25 (real-audio onsets) | -0.2583 | [-0.2986, -0.2195] | 1.000 |
| F1@50 (real-audio onsets) | -0.1423 | [-0.1742, -0.1146] | 1.000 |
| F1@100 (real-audio onsets) | -0.0916 | [-0.1155, -0.0690] | 1.000 |
| E-L1 (evaluate_v2s) | +0.0051 | [+0.0046, +0.0055] | 1.000 |
| E-L1 (filtered curve) | +0.0056 | [+0.0051, +0.0061] | 1.000 |
| hit count error | +0.0500 | [-0.5649, +0.6654] | 0.566 |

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
