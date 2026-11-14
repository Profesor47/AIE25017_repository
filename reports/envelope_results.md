# Stage-1 analysis (test set, mean ± std over seeds)

## Loudness

| group | seeds | E-L1 (official) | acc ±1/3/6 dB (official) | active-step acc ±1/3/6 dB | µ-law E-L1 (all steps) |
|---|---|---|---|---|---|
| v1_envformer_novote | 3 | 0.036 ± 0.000 | 0.211 ± 0.001 / 0.438 ± 0.003 / 0.596 ± 0.003 | 0.224 ± 0.001 / 0.441 ± 0.001 / 0.599 ± 0.002 | 0.068 ± 0.000 |
| v2_envformer_dense | 3 | 0.035 ± 0.000 | 0.216 ± 0.003 / 0.447 ± 0.003 / 0.610 ± 0.002 | 0.230 ± 0.002 / 0.451 ± 0.001 / 0.611 ± 0.001 | 0.066 ± 0.000 |
| v2_envformer_frame | 3 | 0.035 ± 0.000 | 0.219 ± 0.004 / 0.450 ± 0.003 / 0.611 ± 0.002 | 0.231 ± 0.003 / 0.452 ± 0.003 / 0.610 ± 0.003 | 0.066 ± 0.000 |
| v2_envformer_full | 3 | 0.035 ± 0.000 | 0.213 ± 0.002 / 0.448 ± 0.002 / 0.611 ± 0.002 | 0.231 ± 0.003 / 0.454 ± 0.002 / 0.614 ± 0.001 | 0.066 ± 0.000 |
| v2_envformer_novote | 3 | 0.035 ± 0.000 | 0.216 ± 0.001 / 0.446 ± 0.005 / 0.608 ± 0.002 | 0.229 ± 0.001 / 0.450 ± 0.002 / 0.608 ± 0.001 | 0.066 ± 0.000 |
| v2_envformer_resync | 3 | 0.036 ± 0.000 | 0.213 ± 0.003 / 0.441 ± 0.002 / 0.601 ± 0.001 | 0.226 ± 0.002 / 0.446 ± 0.001 / 0.603 ± 0.001 | 0.067 ± 0.000 |
| v2_envformer_resyncframe | 3 | 0.036 ± 0.000 | 0.212 ± 0.001 / 0.441 ± 0.002 / 0.602 ± 0.002 | 0.225 ± 0.001 / 0.443 ± 0.001 / 0.603 ± 0.001 | 0.067 ± 0.000 |
| v2_rewas | 3 | 0.019 ± 0.000 | 0.694 ± 0.024 / 0.829 ± 0.004 / 0.871 ± 0.001 | 0.245 ± 0.005 / 0.405 ± 0.007 / 0.517 ± 0.008 | 0.128 ± 0.001 |
| v2_rewasacc | 3 | 0.028 ± 0.002 | 0.411 ± 0.032 / 0.582 ± 0.026 / 0.701 ± 0.020 | 0.235 ± 0.003 / 0.442 ± 0.003 / 0.595 ± 0.003 | 0.067 ± 0.001 |
| v2_rewasact | 3 | 0.032 ± 0.005 | 0.181 ± 0.249 / 0.264 ± 0.312 / 0.335 ± 0.343 | 0.176 ± 0.053 / 0.366 ± 0.064 / 0.553 ± 0.035 | 0.174 ± 0.090 |
| v2_v2rms | 1 | 0.040 | 0.191 / 0.406 / 0.561 | 0.212 / 0.419 / 0.572 | 0.072 |
| vf_released | 1 | 0.044 | 0.165 / 0.357 / 0.499 | 0.182 / 0.368 / 0.510 | 0.083 |

## Timing against human hit labels

| group | source | F1@10 | F1@25 | F1@50 | median ms | AP | same frame | inside-frame MAE ms (model / centre) | per-rec bias std ms | recording-calibrated F1@10 / F1@25 |
|---|---|---|---|---|---|---|---|---|---|---|
| v1_envformer_novote | event | 0.297 ± 0.005 | 0.600 ± 0.004 | 0.771 ± 0.004 | 14.952 ± 0.188 | 0.750 ± 0.007 | – | – / – | 16.680 ± 0.093 | 0.327 ± 0.008 / 0.649 ± 0.004 |
| v1_envformer_novote | curve | 0.267 ± 0.002 | 0.545 ± 0.001 | 0.712 ± 0.004 | 15.549 ± 0.175 | – | – | – / – | 16.186 ± 0.447 | 0.299 ± 0.006 / 0.590 ± 0.003 |
| v2_envformer_dense | curve | 0.305 ± 0.002 | 0.576 ± 0.002 | 0.718 ± 0.001 | 13.344 ± 0.099 | – | 0.537 ± 0.005 | 8.769 ± 0.165 / 7.907 ± 0.021 | 16.208 ± 0.251 | 0.388 ± 0.005 / 0.640 ± 0.000 |
| v2_envformer_frame | event | 0.299 ± 0.002 | 0.602 ± 0.003 | 0.773 ± 0.002 | 14.722 ± 0.129 | 0.744 ± 0.004 | 0.550 ± 0.005 | 7.939 ± 0.046 / 7.840 ± 0.045 | 16.890 ± 0.343 | 0.349 ± 0.001 / 0.671 ± 0.000 |
| v2_envformer_frame | curve | 0.300 ± 0.004 | 0.573 ± 0.007 | 0.716 ± 0.006 | 13.561 ± 0.215 | – | 0.531 ± 0.008 | 8.777 ± 0.073 / 7.873 ± 0.022 | 16.577 ± 0.563 | 0.386 ± 0.003 / 0.636 ± 0.004 |
| v2_envformer_full | event | 0.358 ± 0.004 | 0.647 ± 0.005 | 0.793 ± 0.002 | 12.430 ± 0.066 | 0.771 ± 0.001 | 0.555 ± 0.005 | 8.445 ± 0.076 / 7.797 ± 0.010 | 16.315 ± 0.374 | 0.462 ± 0.007 / 0.719 ± 0.004 |
| v2_envformer_full | curve | 0.319 ± 0.006 | 0.592 ± 0.005 | 0.730 ± 0.004 | 12.760 ± 0.219 | – | 0.552 ± 0.006 | 8.651 ± 0.061 / 7.826 ± 0.029 | 15.685 ± 0.086 | 0.416 ± 0.008 / 0.661 ± 0.004 |
| v2_envformer_novote | event | 0.343 ± 0.002 | 0.634 ± 0.003 | 0.779 ± 0.003 | 12.694 ± 0.102 | 0.745 ± 0.003 | 0.553 ± 0.008 | 8.171 ± 0.054 / 7.858 ± 0.036 | 16.314 ± 0.460 | 0.454 ± 0.005 / 0.709 ± 0.005 |
| v2_envformer_novote | curve | 0.309 ± 0.001 | 0.576 ± 0.002 | 0.716 ± 0.002 | 13.198 ± 0.037 | – | 0.537 ± 0.006 | 8.625 ± 0.096 / 7.892 ± 0.016 | 15.951 ± 0.426 | 0.392 ± 0.004 / 0.641 ± 0.003 |
| v2_envformer_resync | event | 0.304 ± 0.002 | 0.608 ± 0.003 | 0.774 ± 0.001 | 14.299 ± 0.053 | 0.746 ± 0.003 | 0.513 ± 0.005 | 8.537 ± 0.026 / 7.940 ± 0.008 | 18.498 ± 0.156 | 0.430 ± 0.011 / 0.698 ± 0.004 |
| v2_envformer_resync | curve | 0.269 ± 0.002 | 0.561 ± 0.004 | 0.720 ± 0.006 | 15.137 ± 0.132 | – | 0.499 ± 0.003 | 9.437 ± 0.068 / 7.990 ± 0.058 | 18.594 ± 0.402 | 0.383 ± 0.003 / 0.641 ± 0.004 |
| v2_envformer_resyncframe | event | 0.268 ± 0.004 | 0.569 ± 0.006 | 0.768 ± 0.002 | 16.302 ± 0.221 | 0.746 ± 0.002 | 0.510 ± 0.006 | 7.924 ± 0.035 / 7.914 ± 0.045 | 19.112 ± 0.379 | 0.337 ± 0.001 / 0.661 ± 0.003 |
| v2_envformer_resyncframe | curve | 0.264 ± 0.004 | 0.555 ± 0.004 | 0.720 ± 0.005 | 15.333 ± 0.298 | – | 0.495 ± 0.004 | 9.470 ± 0.103 / 7.973 ± 0.044 | 18.059 ± 0.439 | 0.374 ± 0.006 / 0.636 ± 0.006 |
| v2_rewas | curve | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | – | – | – | – / – | – | – / – |
| v2_rewasacc | curve | 0.245 ± 0.009 | 0.532 ± 0.011 | 0.736 ± 0.012 | 17.868 ± 0.402 | – | 0.437 ± 0.005 | 9.866 ± 0.162 / 8.006 ± 0.056 | 17.504 ± 0.279 | 0.285 ± 0.005 / 0.583 ± 0.015 |
| v2_rewasact | curve | 0.078 ± 0.136 | 0.171 ± 0.295 | 0.237 ± 0.411 | 18.448 | – | 0.438 | 9.801 / 8.097 | 17.703 | 0.275 / 0.563 |
| v2_v2rms | curve | 0.241 | 0.511 | 0.713 | 18.015 | – | 0.445 | 9.714 / 8.097 | 17.260 | 0.275 / 0.561 |
| vf_released | curve | 0.174 | 0.388 | 0.580 | 21.589 | – | 0.377 | 10.016 / 8.054 | 19.485 | 0.187 / 0.408 |

## Timing after calibrating with K labelled hits of the same recording (other clips only)

| group | source | raw F1@10 / F1@25 | K=1 | K=3 | K=10 | all other clips |
|---|---|---|---|---|---|---|
| v1_envformer_novote | event | 0.297 ± 0.005 / 0.600 ± 0.004 | 0.248 ± 0.001 / 0.536 ± 0.000 | 0.285 ± 0.004 / 0.599 ± 0.003 | 0.317 ± 0.007 / 0.637 ± 0.008 | 0.327 ± 0.008 / 0.649 ± 0.004 |
| v1_envformer_novote | curve | 0.267 ± 0.002 / 0.545 ± 0.001 | 0.218 ± 0.004 / 0.479 ± 0.002 | 0.255 ± 0.003 / 0.537 ± 0.001 | 0.285 ± 0.007 / 0.579 ± 0.007 | 0.299 ± 0.006 / 0.590 ± 0.003 |
| v2_envformer_dense | curve | 0.305 ± 0.002 / 0.576 ± 0.002 | 0.273 ± 0.004 / 0.534 ± 0.003 | 0.329 ± 0.005 / 0.596 ± 0.006 | 0.377 ± 0.006 / 0.634 ± 0.000 | 0.388 ± 0.005 / 0.640 ± 0.000 |
| v2_envformer_frame | event | 0.299 ± 0.002 / 0.602 ± 0.003 | 0.259 ± 0.005 / 0.549 ± 0.005 | 0.302 ± 0.006 / 0.614 ± 0.004 | 0.336 ± 0.005 / 0.655 ± 0.004 | 0.349 ± 0.001 / 0.671 ± 0.000 |
| v2_envformer_frame | curve | 0.300 ± 0.004 / 0.573 ± 0.007 | 0.272 ± 0.005 / 0.530 ± 0.005 | 0.329 ± 0.007 / 0.596 ± 0.006 | 0.368 ± 0.003 / 0.627 ± 0.008 | 0.386 ± 0.003 / 0.636 ± 0.004 |
| v2_envformer_full | event | 0.358 ± 0.004 / 0.647 ± 0.005 | 0.333 ± 0.008 / 0.609 ± 0.014 | 0.397 ± 0.012 / 0.683 ± 0.007 | 0.448 ± 0.006 / 0.712 ± 0.005 | 0.462 ± 0.007 / 0.719 ± 0.004 |
| v2_envformer_full | curve | 0.319 ± 0.006 / 0.592 ± 0.005 | 0.290 ± 0.008 / 0.551 ± 0.004 | 0.352 ± 0.003 / 0.621 ± 0.005 | 0.399 ± 0.006 / 0.655 ± 0.005 | 0.416 ± 0.008 / 0.661 ± 0.004 |
| v2_envformer_novote | event | 0.343 ± 0.002 / 0.634 ± 0.003 | 0.331 ± 0.007 / 0.618 ± 0.004 | 0.387 ± 0.007 / 0.671 ± 0.001 | 0.434 ± 0.004 / 0.699 ± 0.005 | 0.454 ± 0.005 / 0.709 ± 0.005 |
| v2_envformer_novote | curve | 0.309 ± 0.001 / 0.576 ± 0.002 | 0.276 ± 0.004 / 0.536 ± 0.007 | 0.333 ± 0.005 / 0.604 ± 0.003 | 0.379 ± 0.010 / 0.635 ± 0.002 | 0.392 ± 0.004 / 0.641 ± 0.003 |
| v2_envformer_resync | event | 0.304 ± 0.002 / 0.608 ± 0.003 | 0.322 ± 0.011 / 0.612 ± 0.013 | 0.375 ± 0.006 / 0.664 ± 0.004 | 0.413 ± 0.008 / 0.688 ± 0.003 | 0.430 ± 0.011 / 0.698 ± 0.004 |
| v2_envformer_resync | curve | 0.269 ± 0.002 / 0.561 ± 0.004 | 0.270 ± 0.005 / 0.540 ± 0.006 | 0.320 ± 0.009 / 0.596 ± 0.009 | 0.367 ± 0.006 / 0.630 ± 0.003 | 0.383 ± 0.003 / 0.641 ± 0.004 |
| v2_envformer_resyncframe | event | 0.268 ± 0.004 / 0.569 ± 0.006 | 0.240 ± 0.004 / 0.530 ± 0.003 | 0.294 ± 0.005 / 0.605 ± 0.003 | 0.321 ± 0.005 / 0.641 ± 0.006 | 0.337 ± 0.001 / 0.661 ± 0.003 |
| v2_envformer_resyncframe | curve | 0.264 ± 0.004 / 0.555 ± 0.004 | 0.266 ± 0.006 / 0.523 ± 0.004 | 0.323 ± 0.005 / 0.594 ± 0.003 | 0.359 ± 0.008 / 0.626 ± 0.003 | 0.374 ± 0.006 / 0.636 ± 0.006 |
| v2_rewas | curve | 0.000 ± 0.000 / 0.000 ± 0.000 | – / – | – / – | – / – | – / – |
| v2_rewasacc | curve | 0.245 ± 0.009 / 0.532 ± 0.011 | 0.201 ± 0.010 / 0.453 ± 0.011 | 0.240 ± 0.007 / 0.519 ± 0.008 | 0.278 ± 0.007 / 0.573 ± 0.013 | 0.285 ± 0.005 / 0.583 ± 0.015 |
| v2_rewasact | curve | 0.078 ± 0.136 / 0.171 ± 0.295 | 0.195 / 0.436 | 0.235 / 0.510 | 0.268 / 0.553 | 0.275 / 0.563 |
| v2_v2rms | curve | 0.241 / 0.511 | 0.192 / 0.424 | 0.234 / 0.502 | 0.263 / 0.549 | 0.275 / 0.561 |
| vf_released | curve | 0.174 / 0.388 | 0.140 / 0.324 | 0.161 / 0.366 | 0.179 / 0.400 | 0.187 / 0.408 |

## Is the model's timing bias the dataset offset? (test recordings with >= 16 audit hits)

Per-recording median timing error of the model vs the model-free audit lag of the same recording.

| group | source | recordings | Pearson r | slope | bias std ms (raw -> after removing audit lag) |
|---|---|---|---|---|---|
| v1_envformer_novote | event | 144.000 ± 0.000 | 0.364 ± 0.014 | 0.284 ± 0.010 | 17.107 ± 0.142 -> 15.932 ± 0.187 |
| v1_envformer_novote | curve | 143.667 ± 0.577 | 0.380 ± 0.027 | 0.294 ± 0.022 | 16.946 ± 0.269 -> 15.667 ± 0.315 |
| v2_envformer_dense | curve | 144.000 ± 0.000 | 0.396 ± 0.015 | 0.295 ± 0.009 | 16.390 ± 0.366 -> 15.053 ± 0.407 |
| v2_envformer_frame | event | 144.000 ± 0.000 | 0.371 ± 0.004 | 0.291 ± 0.011 | 17.178 ± 0.517 -> 15.949 ± 0.467 |
| v2_envformer_frame | curve | 143.667 ± 0.577 | 0.392 ± 0.005 | 0.299 ± 0.007 | 16.712 ± 0.193 -> 15.370 ± 0.147 |
| v2_envformer_full | event | 144.000 ± 0.000 | 0.351 ± 0.012 | 0.267 ± 0.009 | 16.683 ± 0.034 -> 15.617 ± 0.089 |
| v2_envformer_full | curve | 143.667 ± 0.577 | 0.362 ± 0.008 | 0.274 ± 0.008 | 16.573 ± 0.163 -> 15.447 ± 0.120 |
| v2_envformer_novote | event | 143.667 ± 0.577 | 0.370 ± 0.001 | 0.285 ± 0.005 | 16.886 ± 0.268 -> 15.689 ± 0.245 |
| v2_envformer_novote | curve | 143.667 ± 0.577 | 0.377 ± 0.020 | 0.289 ± 0.019 | 16.838 ± 0.210 -> 15.595 ± 0.058 |
| v2_envformer_resync | event | 144.000 ± 0.000 | 0.576 ± 0.005 | 0.493 ± 0.009 | 18.797 ± 0.164 -> 15.370 ± 0.078 |
| v2_envformer_resync | curve | 144.000 ± 0.000 | 0.596 ± 0.009 | 0.510 ± 0.010 | 18.750 ± 0.118 -> 15.053 ± 0.112 |
| v2_envformer_resyncframe | event | 144.000 ± 0.000 | 0.569 ± 0.010 | 0.493 ± 0.018 | 18.983 ± 0.674 -> 15.607 ± 0.590 |
| v2_envformer_resyncframe | curve | 143.667 ± 0.577 | 0.650 ± 0.082 | 0.522 ± 0.047 | 17.668 ± 0.745 -> 13.363 ± 1.817 |
| v2_rewasacc | curve | 144.000 ± 0.000 | 0.412 ± 0.038 | 0.325 ± 0.033 | 17.311 ± 0.216 -> 15.763 ± 0.137 |
| v2_v2rms | curve | 144.000 | 0.354 | 0.277 | 17.197 -> 16.086 |
| vf_released | curve | 144.000 | 0.302 | 0.259 | 18.826 -> 17.948 |

## Decay time (matched hits)

Spearman correlation with the decay measured from the audio. 'material only' predicts each hit's decay as its material's median (from validation): what knowing the material alone gives. 'curve fit' fits the decay to the model's dense curve.

| group | hits | event head | curve fit | material only | event, within material | curve fit, within material |
|---|---|---|---|---|---|---|
| v1_envformer_novote | 7850.667 ± 72.280 | 0.674 ± 0.003 | 0.580 ± 0.007 | 0.241 ± 0.010 | 0.492 ± 0.008 | 0.425 ± 0.020 |
| v2_envformer_dense | 8299.000 ± 31.765 | – | 0.564 ± 0.015 | 0.231 ± 0.005 | – | – |
| v2_envformer_frame | 7844.667 ± 47.899 | 0.672 ± 0.004 | 0.589 ± 0.009 | 0.237 ± 0.008 | 0.501 ± 0.010 | 0.439 ± 0.016 |
| v2_envformer_full | 8298.000 ± 29.513 | 0.659 ± 0.009 | 0.594 ± 0.009 | 0.229 ± 0.006 | 0.493 ± 0.026 | 0.448 ± 0.018 |
| v2_envformer_novote | 7911.667 ± 27.683 | 0.663 ± 0.001 | 0.572 ± 0.008 | 0.243 ± 0.009 | 0.479 ± 0.004 | 0.421 ± 0.013 |
| v2_envformer_resync | 7861.333 ± 35.388 | 0.667 ± 0.005 | 0.574 ± 0.003 | 0.243 ± 0.010 | 0.487 ± 0.004 | 0.423 ± 0.008 |
| v2_envformer_resyncframe | 7809.000 ± 26.211 | 0.668 ± 0.004 | 0.580 ± 0.003 | 0.229 ± 0.003 | 0.482 ± 0.006 | 0.429 ± 0.004 |
| v2_rewas | 0.000 ± 0.000 | – | – | – | – | – |
| v2_rewasacc | 7995.000 ± 150.808 | – | 0.541 ± 0.015 | 0.226 ± 0.002 | – | – |
| v2_rewasact | 2583.000 ± 4473.887 | – | 0.507 | 0.229 | – | – |
| v2_v2rms | 8046.000 | – | 0.516 | 0.215 | – | – |
| vf_released | 6126.000 | – | 0.398 | 0.224 | – | – |

## Paired recording-level bootstrap (A − B; 95% CI; one-sided p)

| A | B | metric | A − B | 95% CI | p |
|---|---|---|---|---|---|
| v2_envformer_novote (event) | v1_envformer_novote (event) | F1@10 ms | +0.046 | [+0.033, +0.059] | 0.000 |
| v2_envformer_novote (event) | v1_envformer_novote (event) | F1@25 ms | +0.034 | [+0.024, +0.043] | 0.000 |
| v2_envformer_novote (event) | v1_envformer_novote (event) | F1@50 ms | +0.008 | [+0.003, +0.013] | 0.000 |
| v2_envformer_novote | v1_envformer_novote | recording-calibrated F1@10 ms | +0.127 | [+0.112, +0.141] | 0.000 |
| v2_envformer_novote | v1_envformer_novote | recording-calibrated F1@25 ms | +0.061 | [+0.053, +0.069] | 0.000 |
| v2_envformer_novote | v1_envformer_novote | E-L1 (official) | -0.0008 | [-0.0011, -0.0006] | 0.000 |
| v2_envformer_novote | v1_envformer_novote | active acc ±3 dB | +0.0081 | [+0.0047, +0.0114] | 0.000 |
| v2_envformer_novote (event) | v2_envformer_frame (event) | F1@10 ms | +0.044 | [+0.031, +0.057] | 0.000 |
| v2_envformer_novote (event) | v2_envformer_frame (event) | F1@25 ms | +0.033 | [+0.025, +0.039] | 0.000 |
| v2_envformer_novote (event) | v2_envformer_frame (event) | F1@50 ms | +0.006 | [+0.001, +0.011] | 0.005 |
| v2_envformer_novote | v2_envformer_frame | recording-calibrated F1@10 ms | +0.105 | [+0.092, +0.117] | 0.000 |
| v2_envformer_novote | v2_envformer_frame | recording-calibrated F1@25 ms | +0.038 | [+0.032, +0.044] | 0.000 |
| v2_envformer_novote | v2_envformer_frame | E-L1 (official) | +0.0001 | [-0.0001, +0.0003] | 0.112 |
| v2_envformer_novote | v2_envformer_frame | active acc ±3 dB | -0.0023 | [-0.0048, +0.0001] | 0.032 |
| v2_envformer_novote (event) | v2_envformer_dense (curve) | F1@10 ms | +0.038 | [+0.027, +0.049] | 0.000 |
| v2_envformer_novote (event) | v2_envformer_dense (curve) | F1@25 ms | +0.058 | [+0.047, +0.070] | 0.000 |
| v2_envformer_novote (event) | v2_envformer_dense (curve) | F1@50 ms | +0.061 | [+0.050, +0.072] | 0.000 |
| v2_envformer_novote | v2_envformer_dense | recording-calibrated F1@10 ms | +0.066 | [+0.056, +0.077] | 0.000 |
| v2_envformer_novote | v2_envformer_dense | recording-calibrated F1@25 ms | +0.069 | [+0.058, +0.080] | 0.000 |
| v2_envformer_novote | v2_envformer_dense | E-L1 (official) | +0.0002 | [+0.0000, +0.0004] | 0.009 |
| v2_envformer_novote | v2_envformer_dense | active acc ±3 dB | -0.0019 | [-0.0047, +0.0007] | 0.076 |
| v2_envformer_full (event) | v2_envformer_novote (event) | F1@10 ms | +0.015 | [+0.007, +0.023] | 0.000 |
| v2_envformer_full (event) | v2_envformer_novote (event) | F1@25 ms | +0.013 | [+0.006, +0.020] | 0.001 |
| v2_envformer_full (event) | v2_envformer_novote (event) | F1@50 ms | +0.014 | [+0.009, +0.019] | 0.000 |
| v2_envformer_full | v2_envformer_novote | recording-calibrated F1@10 ms | +0.008 | [+0.001, +0.016] | 0.018 |
| v2_envformer_full | v2_envformer_novote | recording-calibrated F1@25 ms | +0.010 | [+0.004, +0.015] | 0.001 |
| v2_envformer_full | v2_envformer_novote | E-L1 (official) | -0.0002 | [-0.0004, +0.0001] | 0.068 |
| v2_envformer_full | v2_envformer_novote | active acc ±3 dB | +0.0044 | [+0.0012, +0.0078] | 0.006 |
| v2_envformer_novote (event) | v2_rewas (curve) | F1@10 ms | +0.343 | [+0.318, +0.368] | 0.000 |
| v2_envformer_novote (event) | v2_rewas (curve) | F1@25 ms | +0.634 | [+0.606, +0.662] | 0.000 |
| v2_envformer_novote (event) | v2_rewas (curve) | F1@50 ms | +0.779 | [+0.759, +0.799] | 0.000 |
| v2_envformer_novote | v2_rewas | E-L1 (official) | +0.0168 | [+0.0157, +0.0178] | 0.000 |
| v2_envformer_novote | v2_rewas | active acc ±3 dB | +0.0444 | [+0.0296, +0.0604] | 0.000 |
| v2_envformer_novote (event) | v2_rewasact (curve) | F1@10 ms | +0.224 | [+0.202, +0.245] | 0.000 |
| v2_envformer_novote (event) | v2_rewasact (curve) | F1@25 ms | +0.374 | [+0.353, +0.394] | 0.000 |
| v2_envformer_novote (event) | v2_rewasact (curve) | F1@50 ms | +0.418 | [+0.406, +0.429] | 0.000 |
| v2_envformer_novote | v2_rewasact | E-L1 (official) | +0.0038 | [+0.0028, +0.0047] | 0.000 |
| v2_envformer_novote | v2_rewasact | active acc ±3 dB | +0.0838 | [+0.0707, +0.0970] | 0.000 |
| v2_envformer_novote (event) | v2_v2rms (curve) | F1@10 ms | +0.102 | [+0.083, +0.120] | 0.000 |
| v2_envformer_novote (event) | v2_v2rms (curve) | F1@25 ms | +0.124 | [+0.107, +0.140] | 0.000 |
| v2_envformer_novote (event) | v2_v2rms (curve) | F1@50 ms | +0.066 | [+0.058, +0.075] | 0.000 |
| v2_envformer_novote | v2_v2rms | recording-calibrated F1@10 ms | +0.179 | [+0.163, +0.195] | 0.000 |
| v2_envformer_novote | v2_v2rms | recording-calibrated F1@25 ms | +0.149 | [+0.136, +0.161] | 0.000 |
| v2_envformer_novote | v2_v2rms | E-L1 (official) | -0.0043 | [-0.0051, -0.0035] | 0.000 |
| v2_envformer_novote | v2_v2rms | active acc ±3 dB | +0.0304 | [+0.0228, +0.0382] | 0.000 |
| v2_envformer_resync (event) | v2_envformer_novote (event) | F1@10 ms | -0.039 | [-0.057, -0.021] | 0.000 |
| v2_envformer_resync (event) | v2_envformer_novote (event) | F1@25 ms | -0.026 | [-0.042, -0.011] | 0.000 |
| v2_envformer_resync (event) | v2_envformer_novote (event) | F1@50 ms | -0.005 | [-0.011, +0.002] | 0.074 |
| v2_envformer_resync | v2_envformer_novote | recording-calibrated F1@10 ms | -0.025 | [-0.036, -0.014] | 0.000 |
| v2_envformer_resync | v2_envformer_novote | recording-calibrated F1@25 ms | -0.011 | [-0.017, -0.004] | 0.002 |
| v2_envformer_resync | v2_envformer_novote | E-L1 (official) | +0.0004 | [+0.0000, +0.0008] | 0.018 |
| v2_envformer_resync | v2_envformer_novote | active acc ±3 dB | -0.0037 | [-0.0082, +0.0013] | 0.073 |
| v2_envformer_resync (event) | v2_envformer_resyncframe (event) | F1@10 ms | +0.036 | [+0.024, +0.047] | 0.000 |
| v2_envformer_resync (event) | v2_envformer_resyncframe (event) | F1@25 ms | +0.039 | [+0.031, +0.048] | 0.000 |
| v2_envformer_resync (event) | v2_envformer_resyncframe (event) | F1@50 ms | +0.006 | [+0.002, +0.011] | 0.003 |
| v2_envformer_resync | v2_envformer_resyncframe | recording-calibrated F1@10 ms | +0.092 | [+0.080, +0.104] | 0.000 |
| v2_envformer_resync | v2_envformer_resyncframe | recording-calibrated F1@25 ms | +0.037 | [+0.031, +0.044] | 0.000 |
| v2_envformer_resync | v2_envformer_resyncframe | E-L1 (official) | -0.0000 | [-0.0002, +0.0001] | 0.362 |
| v2_envformer_resync | v2_envformer_resyncframe | active acc ±3 dB | +0.0023 | [-0.0004, +0.0051] | 0.049 |
| v2_envformer_resync (event) | v2_envformer_dense (curve) | F1@10 ms | -0.001 | [-0.019, +0.017] | 0.445 |
| v2_envformer_resync (event) | v2_envformer_dense (curve) | F1@25 ms | +0.032 | [+0.014, +0.050] | 0.000 |
| v2_envformer_resync (event) | v2_envformer_dense (curve) | F1@50 ms | +0.056 | [+0.043, +0.069] | 0.000 |
| v2_envformer_resync | v2_envformer_dense | recording-calibrated F1@10 ms | +0.042 | [+0.028, +0.056] | 0.000 |
| v2_envformer_resync | v2_envformer_dense | recording-calibrated F1@25 ms | +0.058 | [+0.045, +0.071] | 0.000 |
| v2_envformer_resync | v2_envformer_dense | E-L1 (official) | +0.0007 | [+0.0003, +0.0011] | 0.001 |
| v2_envformer_resync | v2_envformer_dense | active acc ±3 dB | -0.0056 | [-0.0107, -0.0004] | 0.018 |
| v2_envformer_resync (event) | v2_rewas (curve) | F1@10 ms | +0.304 | [+0.279, +0.327] | 0.000 |
| v2_envformer_resync (event) | v2_rewas (curve) | F1@25 ms | +0.608 | [+0.580, +0.635] | 0.000 |
| v2_envformer_resync (event) | v2_rewas (curve) | F1@50 ms | +0.774 | [+0.752, +0.795] | 0.000 |
| v2_envformer_resync | v2_rewas | E-L1 (official) | +0.0172 | [+0.0161, +0.0183] | 0.000 |
| v2_envformer_resync | v2_rewas | active acc ±3 dB | +0.0407 | [+0.0256, +0.0576] | 0.000 |
| v2_envformer_resync (event) | v2_v2rms (curve) | F1@10 ms | +0.063 | [+0.043, +0.082] | 0.000 |
| v2_envformer_resync (event) | v2_v2rms (curve) | F1@25 ms | +0.097 | [+0.078, +0.116] | 0.000 |
| v2_envformer_resync (event) | v2_v2rms (curve) | F1@50 ms | +0.062 | [+0.052, +0.072] | 0.000 |
| v2_envformer_resync | v2_v2rms | recording-calibrated F1@10 ms | +0.154 | [+0.138, +0.170] | 0.000 |
| v2_envformer_resync | v2_v2rms | recording-calibrated F1@25 ms | +0.138 | [+0.125, +0.151] | 0.000 |
| v2_envformer_resync | v2_v2rms | E-L1 (official) | -0.0038 | [-0.0046, -0.0031] | 0.000 |
| v2_envformer_resync | v2_v2rms | active acc ±3 dB | +0.0268 | [+0.0191, +0.0349] | 0.000 |
| v2_envformer_novote (event) | vf_released (curve) | F1@10 ms | +0.169 | [+0.146, +0.191] | 0.000 |
| v2_envformer_novote (event) | vf_released (curve) | F1@25 ms | +0.247 | [+0.224, +0.269] | 0.000 |
| v2_envformer_novote (event) | vf_released (curve) | F1@50 ms | +0.199 | [+0.182, +0.217] | 0.000 |
| v2_envformer_novote | vf_released | recording-calibrated F1@10 ms | +0.267 | [+0.248, +0.286] | 0.000 |
| v2_envformer_novote | vf_released | recording-calibrated F1@25 ms | +0.302 | [+0.282, +0.321] | 0.000 |
| v2_envformer_novote | vf_released | E-L1 (official) | -0.0090 | [-0.0101, -0.0079] | 0.000 |
| v2_envformer_novote | vf_released | active acc ±3 dB | +0.0817 | [+0.0715, +0.0929] | 0.000 |
| v2_envformer_resync (event) | vf_released (curve) | F1@10 ms | +0.130 | [+0.107, +0.151] | 0.000 |
| v2_envformer_resync (event) | vf_released (curve) | F1@25 ms | +0.221 | [+0.196, +0.246] | 0.000 |
| v2_envformer_resync (event) | vf_released (curve) | F1@50 ms | +0.195 | [+0.177, +0.213] | 0.000 |
| v2_envformer_resync | vf_released | recording-calibrated F1@10 ms | +0.243 | [+0.224, +0.262] | 0.000 |
| v2_envformer_resync | vf_released | recording-calibrated F1@25 ms | +0.291 | [+0.271, +0.311] | 0.000 |
| v2_envformer_resync | vf_released | E-L1 (official) | -0.0085 | [-0.0096, -0.0075] | 0.000 |
| v2_envformer_resync | vf_released | active acc ±3 dB | +0.0781 | [+0.0679, +0.0893] | 0.000 |
| v2_envformer_full (event) | v2_envformer_frame (event) | F1@10 ms | +0.059 | [+0.044, +0.072] | 0.000 |
| v2_envformer_full (event) | v2_envformer_frame (event) | F1@25 ms | +0.045 | [+0.038, +0.052] | 0.000 |
| v2_envformer_full (event) | v2_envformer_frame (event) | F1@50 ms | +0.020 | [+0.015, +0.025] | 0.000 |
| v2_envformer_full | v2_envformer_frame | recording-calibrated F1@10 ms | +0.113 | [+0.101, +0.125] | 0.000 |
| v2_envformer_full | v2_envformer_frame | recording-calibrated F1@25 ms | +0.048 | [+0.042, +0.054] | 0.000 |
| v2_envformer_full | v2_envformer_frame | E-L1 (official) | -0.0001 | [-0.0003, +0.0002] | 0.278 |
| v2_envformer_full | v2_envformer_frame | active acc ±3 dB | +0.0021 | [-0.0011, +0.0056] | 0.108 |
| v2_envformer_full (event) | v2_envformer_dense (curve) | F1@10 ms | +0.052 | [+0.040, +0.064] | 0.000 |
| v2_envformer_full (event) | v2_envformer_dense (curve) | F1@25 ms | +0.071 | [+0.060, +0.082] | 0.000 |
| v2_envformer_full (event) | v2_envformer_dense (curve) | F1@50 ms | +0.075 | [+0.064, +0.086] | 0.000 |
| v2_envformer_full | v2_envformer_dense | recording-calibrated F1@10 ms | +0.075 | [+0.063, +0.085] | 0.000 |
| v2_envformer_full | v2_envformer_dense | recording-calibrated F1@25 ms | +0.078 | [+0.067, +0.090] | 0.000 |
| v2_envformer_full | v2_envformer_dense | E-L1 (official) | +0.0001 | [-0.0002, +0.0003] | 0.321 |
| v2_envformer_full | v2_envformer_dense | active acc ±3 dB | +0.0025 | [-0.0007, +0.0059] | 0.068 |
| v2_envformer_full (event) | v2_v2rms (curve) | F1@10 ms | +0.116 | [+0.096, +0.136] | 0.000 |
| v2_envformer_full (event) | v2_v2rms (curve) | F1@25 ms | +0.136 | [+0.120, +0.152] | 0.000 |
| v2_envformer_full (event) | v2_v2rms (curve) | F1@50 ms | +0.081 | [+0.072, +0.090] | 0.000 |
| v2_envformer_full | v2_v2rms | recording-calibrated F1@10 ms | +0.187 | [+0.171, +0.203] | 0.000 |
| v2_envformer_full | v2_v2rms | recording-calibrated F1@25 ms | +0.158 | [+0.146, +0.170] | 0.000 |
| v2_envformer_full | v2_v2rms | E-L1 (official) | -0.0045 | [-0.0052, -0.0038] | 0.000 |
| v2_envformer_full | v2_v2rms | active acc ±3 dB | +0.0349 | [+0.0269, +0.0427] | 0.000 |
| v2_envformer_full (event) | v2_rewasact (curve) | F1@10 ms | +0.238 | [+0.216, +0.260] | 0.000 |
| v2_envformer_full (event) | v2_rewasact (curve) | F1@25 ms | +0.387 | [+0.367, +0.406] | 0.000 |
| v2_envformer_full (event) | v2_rewasact (curve) | F1@50 ms | +0.432 | [+0.421, +0.442] | 0.000 |
| v2_envformer_full | v2_rewasact | E-L1 (official) | +0.0036 | [+0.0026, +0.0045] | 0.000 |
| v2_envformer_full | v2_rewasact | active acc ±3 dB | +0.0882 | [+0.0753, +0.1015] | 0.000 |
| v2_envformer_full (event) | vf_released (curve) | F1@10 ms | +0.183 | [+0.159, +0.207] | 0.000 |
| v2_envformer_full (event) | vf_released (curve) | F1@25 ms | +0.260 | [+0.236, +0.282] | 0.000 |
| v2_envformer_full (event) | vf_released (curve) | F1@50 ms | +0.213 | [+0.195, +0.232] | 0.000 |
| v2_envformer_full | vf_released | recording-calibrated F1@10 ms | +0.275 | [+0.257, +0.295] | 0.000 |
| v2_envformer_full | vf_released | recording-calibrated F1@25 ms | +0.311 | [+0.291, +0.331] | 0.000 |
| v2_envformer_full | vf_released | E-L1 (official) | -0.0092 | [-0.0103, -0.0081] | 0.000 |
| v2_envformer_full | vf_released | active acc ±3 dB | +0.0862 | [+0.0757, +0.0977] | 0.000 |
| v2_envformer_full (event) | v2_rewasacc (curve) | F1@10 ms | +0.112 | [+0.092, +0.131] | 0.000 |
| v2_envformer_full (event) | v2_rewasacc (curve) | F1@25 ms | +0.115 | [+0.098, +0.131] | 0.000 |
| v2_envformer_full (event) | v2_rewasacc (curve) | F1@50 ms | +0.057 | [+0.048, +0.067] | 0.000 |
| v2_envformer_full | v2_rewasacc | recording-calibrated F1@10 ms | +0.177 | [+0.164, +0.190] | 0.000 |
| v2_envformer_full | v2_rewasacc | recording-calibrated F1@25 ms | +0.136 | [+0.125, +0.147] | 0.000 |
| v2_envformer_full | v2_rewasacc | E-L1 (official) | +0.0075 | [+0.0068, +0.0082] | 0.000 |
| v2_envformer_full | v2_rewasacc | active acc ±3 dB | +0.0118 | [+0.0043, +0.0199] | 0.001 |
