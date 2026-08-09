# Reference checks

The standard 512-particle setup was run with three random seeds to check that
the open network is reproducible. Each run used area fraction 0.58, 180,000
steps and 501 stored frames.

| seed | local open order | largest domain | strict six-member holes | late hole persistence |
|---:|---:|---:|---:|---:|
| 25 | 0.703125 | 0.701172 | 42 | 0.976191 |
| 73 | 0.751953 | 0.734375 | 46 | 0.968742 |
| 137 | 0.791016 | 0.789062 | 57 | 0.976764 |

All three runs produced a connected open network with persistent six-member
holes. Seed 25 is used as the repository example because its complete
trajectory and figures are included in `example/reference/`.

The full comparison table is available in
[`ablation_results.csv`](ablation_results.csv).
