# Job 3 diagnostics

Clips: val 211, test 732. Silent share of test target steps: 0.748

## 1. Frame-time offsets (shown picture time − assumed time)

| clips | mean |offset| ms | 95% |offset| ms | max |offset| ms | range ms | first frame mean ms | clips with a repeated frame |
|---|---|---|---|---|---|---|
| 943 | 8.5 | 15.9 | 30.0 | -16.7 … 30.0 | 10.6 | 585 |

## 2. Loudness scores under each scoring variant (test)

Published Video-Foley rows: random 0.299 / 7.7 / 16.5 / 24.8 %, quantised GT 0.018, Video2RMS 0.080 / 16.5 / 36.1 / 50.6 %.

**lin / drop both-silent**

| model | E-L1 | ±1 dB | ±3 dB | ±6 dB |
|---|---|---|---|---|
| quantised GT | 0.0021 | 100.0 | 100.0 | 100.0 |
| random | 0.2519 | 4.3 | 10.1 | 15.6 |
| all silent (class 0) | 0.0536 | 14.2 | 29.9 | 41.8 |
| always class 1 | 0.0186 | 79.5 | 83.0 | 85.8 |
| envformer_dense | 0.0364 | 20.9 | 43.6 | 59.6 |
| envformer_full | 0.0362 | 20.9 | 43.8 | 59.8 |
| envformer_novote | 0.0364 | 20.9 | 43.5 | 59.4 |
| v2rms_ourfeats | 0.0407 | 18.5 | 40.2 | 55.6 |

**lin / drop target-silent**

| model | E-L1 | ±1 dB | ±3 dB | ±6 dB |
|---|---|---|---|---|
| quantised GT | 0.0021 | 100.0 | 100.0 | 100.0 |
| random | 0.2286 | 7.6 | 16.0 | 23.8 |
| all silent (class 0) | 0.0536 | 14.2 | 29.9 | 41.8 |
| always class 1 | 0.0422 | 19.9 | 34.1 | 45.3 |
| envformer_dense | 0.0379 | 22.4 | 44.2 | 59.9 |
| envformer_full | 0.0375 | 22.9 | 44.6 | 60.4 |
| envformer_novote | 0.0377 | 22.3 | 44.0 | 59.8 |
| v2rms_ourfeats | 0.0417 | 20.5 | 41.1 | 56.4 |

**lin / drop none**

| model | E-L1 | ±1 dB | ±3 dB | ±6 dB |
|---|---|---|---|---|
| quantised GT | 0.0018 | 100.0 | 100.0 | 100.0 |
| random | 0.2490 | 5.4 | 11.1 | 16.6 |
| all silent (class 0) | 0.0154 | 78.1 | 81.9 | 84.9 |
| always class 1 | 0.0186 | 79.5 | 83.0 | 85.8 |
| envformer_dense | 0.0125 | 75.5 | 82.5 | 87.4 |
| envformer_full | 0.0125 | 75.5 | 82.5 | 87.4 |
| envformer_novote | 0.0125 | 75.6 | 82.5 | 87.4 |
| v2rms_ourfeats | 0.0138 | 74.8 | 81.5 | 86.3 |

**mu / drop both-silent**

| model | E-L1 | ±1 dB | ±3 dB | ±6 dB |
|---|---|---|---|---|
| quantised GT | 0.0071 | 100.0 | 100.0 | 100.0 |
| random | 0.4873 | 4.3 | 10.1 | 15.6 |
| all silent (class 0) | 0.3019 | 14.2 | 29.9 | 41.8 |
| always class 1 | 0.1267 | 79.5 | 83.0 | 85.8 |
| envformer_dense | 0.1736 | 20.9 | 43.6 | 59.6 |
| envformer_full | 0.1711 | 20.9 | 43.8 | 59.8 |
| envformer_novote | 0.1733 | 20.9 | 43.5 | 59.4 |
| v2rms_ourfeats | 0.1926 | 18.5 | 40.2 | 55.6 |

**mu / drop target-silent**

| model | E-L1 | ±1 dB | ±3 dB | ±6 dB |
|---|---|---|---|---|
| quantised GT | 0.0071 | 100.0 | 100.0 | 100.0 |
| random | 0.3254 | 7.6 | 16.0 | 23.8 |
| all silent (class 0) | 0.3019 | 14.2 | 29.9 | 41.8 |
| always class 1 | 0.1715 | 19.9 | 34.1 | 45.3 |
| envformer_dense | 0.1666 | 22.4 | 44.2 | 59.9 |
| envformer_full | 0.1628 | 22.9 | 44.6 | 60.4 |
| envformer_novote | 0.1654 | 22.3 | 44.0 | 59.8 |
| v2rms_ourfeats | 0.1837 | 20.5 | 41.1 | 56.4 |

**mu / drop none**

| model | E-L1 | ±1 dB | ±3 dB | ±6 dB |
|---|---|---|---|---|
| quantised GT | 0.0183 | 100.0 | 100.0 | 100.0 |
| random | 0.4818 | 5.4 | 11.1 | 16.6 |
| all silent (class 0) | 0.0943 | 78.1 | 81.9 | 84.9 |
| always class 1 | 0.1267 | 79.5 | 83.0 | 85.8 |
| envformer_dense | 0.0680 | 75.5 | 82.5 | 87.4 |
| envformer_full | 0.0672 | 75.5 | 82.5 | 87.4 |
| envformer_novote | 0.0679 | 75.6 | 82.5 | 87.4 |
| v2rms_ourfeats | 0.0733 | 74.8 | 81.5 | 86.3 |

## 3. Timing against human hit labels (test; threshold and bias chosen on val)

| source | F1@10 | F1@25 | F1@50 | median ms | bias ms |
|---|---|---|---|---|---|
| auto onsets (training targets) | 0.796 | 0.861 | 0.891 | 0.4 | -1.9 |
| envformer_dense · curve | 0.257 | 0.531 | 0.704 | 15.7 | -32.4 |
| envformer_full · curve | 0.269 | 0.553 | 0.724 | 15.3 | -33.7 |
| envformer_full · events | 0.299 | 0.604 | 0.782 | 15.1 | -2.7 |
| envformer_novote · curve | 0.268 | 0.543 | 0.708 | 15.4 | -32.7 |
| envformer_novote · events | 0.296 | 0.599 | 0.771 | 14.8 | -1.6 |
| v2rms_ourfeats · curve | 0.216 | 0.486 | 0.709 | 20.1 | -23.9 |

**With exact frame-time correction** (offsets above added to predicted times; bias refit on val; 'minus' = opposite sign, as a check):

| source | F1@10 | F1@25 | F1@50 | median ms |
|---|---|---|---|---|
| envformer_dense · curve (plus) | 0.273 | 0.550 | 0.711 | 14.9 |
| envformer_dense · curve (minus) | 0.199 | 0.458 | 0.681 | 20.0 |
| envformer_full · curve (plus) | 0.289 | 0.572 | 0.727 | 14.2 |
| envformer_full · curve (minus) | 0.210 | 0.476 | 0.703 | 19.8 |
| envformer_full · events (plus) | 0.317 | 0.624 | 0.784 | 14.0 |
| envformer_full · events (minus) | 0.233 | 0.517 | 0.758 | 19.7 |
| envformer_novote · curve (plus) | 0.287 | 0.558 | 0.712 | 14.3 |
| envformer_novote · curve (minus) | 0.206 | 0.467 | 0.686 | 19.8 |
| envformer_novote · events (plus) | 0.325 | 0.620 | 0.776 | 13.6 |
| envformer_novote · events (minus) | 0.231 | 0.511 | 0.745 | 19.3 |
| v2rms_ourfeats · curve (plus) | 0.232 | 0.506 | 0.717 | 18.8 |
| v2rms_ourfeats · curve (minus) | 0.182 | 0.428 | 0.682 | 23.3 |

**Where the errors come from** (matched hits within 100 ms):

| source | same frame | off by 1 | off by 2+ | inside-frame MAE ms (model / centre guess) | per-clip bias std ms | F1@10 if per-clip bias removed |
|---|---|---|---|---|---|---|
| auto onsets (training targets) | 91% | 8% | 1% | 1.3 / 8.3 | 1.6 | 0.797 |
| envformer_dense · curve | 49% | 43% | 9% | 9.5 / 8.1 | 18.2 | 0.392 |
| envformer_full · curve | 50% | 42% | 8% | 9.3 / 8.1 | 18.0 | 0.410 |
| envformer_full · events | 50% | 41% | 8% | 9.3 / 8.1 | 17.4 | 0.451 |
| envformer_novote · curve | 49% | 43% | 9% | 9.3 / 8.0 | 17.4 | 0.402 |
| envformer_novote · events | 51% | 42% | 8% | 8.7 / 8.0 | 17.9 | 0.445 |
| v2rms_ourfeats · curve | 41% | 46% | 13% | 10.2 / 8.3 | 19.2 | 0.311 |

## 4. Decay time per material (matched test hits)

**envformer_full**: Spearman(predicted τ, target τ) = 0.66 over 8396 hits

| material | hits | predicted τ ms (median) | target τ ms (median) |
|---|---|---|---|
| metal | 557 | 60 | 69 |
| tile | 45 | 76 | 65 |
| drywall | 88 | 60 | 65 |
| plastic-bag | 84 | 59 | 60 |
| ceramic | 112 | 41 | 56 |
| plastic | 506 | 49 | 54 |
| carpet | 67 | 49 | 48 |
| glass | 75 | 73 | 47 |
| None | 3412 | 46 | 46 |
| paper | 368 | 47 | 46 |
| cloth | 482 | 46 | 45 |
| leaf | 446 | 38 | 44 |
| wood | 725 | 48 | 43 |
| gravel | 95 | 18 | 35 |
| water | 160 | 36 | 23 |
| dirt | 560 | 14 | 16 |
| grass | 112 | 13 | 13 |
| rock | 502 | 15 | 13 |

**envformer_novote**: Spearman(predicted τ, target τ) = 0.67 over 7943 hits

| material | hits | predicted τ ms (median) | target τ ms (median) |
|---|---|---|---|
| metal | 530 | 61 | 69 |
| tile | 43 | 84 | 65 |
| drywall | 74 | 54 | 63 |
| plastic-bag | 83 | 55 | 61 |
| plastic | 473 | 51 | 54 |
| ceramic | 96 | 41 | 54 |
| carpet | 66 | 51 | 49 |
| glass | 74 | 82 | 48 |
| paper | 370 | 50 | 46 |
| None | 3212 | 46 | 45 |
| cloth | 474 | 46 | 45 |
| wood | 703 | 45 | 43 |
| leaf | 423 | 35 | 43 |
| gravel | 89 | 16 | 26 |
| water | 136 | 33 | 21 |
| dirt | 513 | 13 | 14 |
| grass | 107 | 14 | 13 |
| rock | 477 | 15 | 12 |

## Runs

| run | best epoch | weights |
|---|---|---|
| envformer_dense | 150 | 13,381,376 |
| envformer_full | 150 | 13,534,086 |
| envformer_novote | 150 | 13,533,316 |
| v2rms_ourfeats | 490 | 82,693,626 |

