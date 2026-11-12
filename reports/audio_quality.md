# Audio quality of generated clips

240 test clips (155 recordings), identical for every condition. FAD: PANNs Wavegram-Logmel (fadtk panns-wavegram-logmel) vs the real audio of the same clips (lower is better). CLAP-A: similarity to the real audio; CLAP-T: to the label prompt (higher is better; real audio CLAP-T = 0.2719).

| condition | FAD | FAD 95% CI | CLAP-A | CLAP-T |
|---|---|---|---|---|
| gt | 69.15 | [67.84, 78.01] | 0.5895 | 0.2019 |
| full | 68.92 | [66.91, 78.44] | 0.5865 | 0.2054 |
| ours | 68.72 | [67.29, 77.53] | 0.5860 | 0.2071 |
| rewas | 68.57 | [67.30, 77.22] | 0.5848 | 0.2042 |
| vf | 69.70 | [68.15, 77.44] | 0.5847 | 0.2059 |
| mmaudio | 48.94 | [49.98, 56.86] | 0.6450 | 0.2546 |
| mmaudio_notext | 84.76 | [85.04, 95.13] | 0.5329 | 0.2041 |

## full-ours (paired recording bootstrap; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| FAD | +0.2070 | [-1.2317, +1.9548] | 0.635 |
| CLAP-A | +0.0005 | [-0.0038, +0.0046] | 0.397 |
| CLAP-T | -0.0017 | [-0.0056, +0.0020] | 0.808 |

## full-rewas (paired recording bootstrap; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| FAD | +0.3505 | [-1.5720, +2.1652] | 0.605 |
| CLAP-A | +0.0017 | [-0.0040, +0.0074] | 0.265 |
| CLAP-T | +0.0012 | [-0.0026, +0.0053] | 0.276 |

## full-vf (paired recording bootstrap; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| FAD | -0.7730 | [-3.3231, +2.3030] | 0.340 |
| CLAP-A | +0.0019 | [-0.0048, +0.0086] | 0.298 |
| CLAP-T | -0.0004 | [-0.0054, +0.0044] | 0.581 |

## full-mmaudio (paired recording bootstrap; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| FAD | +19.9841 | [+13.1210, +24.9475] | 1.000 |
| CLAP-A | -0.0585 | [-0.0736, -0.0430] | 1.000 |
| CLAP-T | -0.0492 | [-0.0600, -0.0386] | 1.000 |

## full-mmaudio_notext (paired recording bootstrap; one-sided p that full is not better)

| metric | difference | 95% CI | p |
|---|---|---|---|
| FAD | -15.8360 | [-23.4294, -11.5888] | 0.000 |
| CLAP-A | +0.0536 | [+0.0326, +0.0742] | 0.000 |
| CLAP-T | +0.0014 | [-0.0136, +0.0155] | 0.434 |
