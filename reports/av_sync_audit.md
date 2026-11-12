# Audio-video timing audit of Greatest Hits (model-free)

18602 labelled hits in 813 recordings; motion = mean absolute difference of consecutive
real frames (64x36 grey), placed at their true times. Hit phases inside the frame are uniform
([1812, 1921, 1829, 1962, 1892, 1810, 1836, 1945, 1814, 1780]), so the hit-locked average has sub-frame resolution.

- Motion peaks about 50 ms before the labelled hit (stick swinging down) and is lowest about 25 ms after (stick at rest).
- Per-recording lag between visible motion and the labelled hit (579 recordings with >= 16 hits):
  median -2.0 ms, std 23.5 ms, 5-95% -30 .. 56 ms.
- Split-half reliability (odd vs even hits): r = 0.93; estimation noise 4.5 ms;
  stable spread between recordings 22.9 ms.
- Part of it is physical and visible: by material (pooled) {'ceramic': -16.0, 'drywall': -14.0, 'glass': -14.0, 'carpet': -10.0, 'metal': -9.0, 'plastic': -8.0, 'rock': -5.0, 'wood': -4.0, 'paper': 1.0, 'water': 4.0, 'cloth': 11.0, 'dirt': 12.0, 'leaf': 14.0, 'grass': 22.0, 'plastic-bag': 29.0}.
  Material effect std 11.4 ms; recording effect left after material 21.1 ms.

Reading: a per-recording offset of about +-20 ms that no video-only model can see bounds
fine timing (F1 at 10 ms) on this benchmark. Report timing also after calibrating each clip with
the other clips of its recording (tools/analyze_runs.py).
