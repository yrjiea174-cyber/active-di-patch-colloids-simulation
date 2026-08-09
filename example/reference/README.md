# Reference example

This directory contains the standard 512-particle example generated with:

```bash
python run.py --output example/reference
```

Parameters:

```text
particles = 512
area fraction = 0.58
steps = 180000
stored frames = 501
seed = 25
```

Final measurements:

```text
local open-order fraction = 0.703125
largest open-order domain = 0.701171875
strict six-member holes = 42
late hole persistence = 0.9761907182
```

Files in this directory:

- `initial_snapshot.png` and `final_snapshot.png`: full system views;
- `orientation_zoom.png`: close-up of particle axes and poles;
- `evolution.gif`: time evolution;
- `history.png`: structural measurements over time;
- `frame_metrics.csv`: measurements for each stored frame; and
- `summary.json`: parameters and final results.

The archived files preserve the original illustrative run. Current reruns use
the stricter empty-interior hole test, so early-time hole counts can differ;
the 42 highlighted holes in the final reference state are empty pores.
