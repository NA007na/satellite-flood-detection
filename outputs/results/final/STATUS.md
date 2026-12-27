# Final status (frozen detector: liteunet_lag7)

Checkpoint `outputs\models\liteunet_lag7.pt` sha256 `b7d141716f4e1d66…`, 482,593 params, p ≥ 0.5. Selected on validation IoU; test evaluated once.

## Detection — one-time test evaluation (3,400 tiles, 10 events)

| detector | IoU | precision | recall | F1 | macro-event IoU | val IoU |
|---|---|---|---|---|---|---|
| LiteUNet filtered (FROZEN) | 0.626 | 0.834 | 0.716 | 0.770 | 0.485 | 0.737 |
| LiteUNet original | 0.558 | 0.797 | 0.650 | 0.716 | 0.436 | 0.695 |
| Threshold band1<0.23 | 0.663 | 0.803 | 0.792 | 0.797 | 0.458 | 0.710 |

| label-gap group | tiles | filtered | original | threshold |
|---|---|---|---|---|
| gap_lt_7d (10 events) | 2775 | 0.640 | 0.556 | 0.675 |
| gap_ge_7d (EMSR265) | 625 | 0.562 | 0.567 | 0.601 |

Filtered LiteUNet beats the threshold on 4/10 test events; inference 0.65 ms/tile (NVIDIA RTX 500 Ada Generation Laptop GPU).

## Semantic codec (frozen detector masks)

| scene | tiles | raw MB | semantic kB | ratio | IoU L0+L1 | IoU full | on-board IoU vs GT |
|---|---|---|---|---|---|---|---|
| EMSR629 | 1089 | 142.7 | 429.3 | 333× | 0.870 | 1.000 | 0.673 |
| EMSR265 | 929 | 121.8 | 179.4 | 679× | 0.869 | 1.000 | 0.514 |
| EMSR502 | 544 | 71.3 | 72.3 | 986× | 0.860 | 1.000 | 0.727 |
| EMSR324 | 227 | 29.8 | 40.6 | 732× | 0.812 | 1.000 | 0.481 |

## Transmission — ns-3.45 (480 sessions, 3 batched runs, 2026-12-15 09:35:49)

Mean over 4 scenes and both orbits; 30 s pass window.

| rate kbps | loss | alerts FAPPT | alerts FIFO | alerts raw | IoU-onboard FAPPT | FIFO | raw | IoU-GT FAPPT | FIFO |
|---|---|---|---|---|---|---|---|---|---|
| 16 | 0.00 | 1.000 | 0.488 | 0.000 | 0.921 | 0.422 | 0.000 | 0.589 | 0.233 |
| 16 | 0.02 | 1.000 | 0.479 | 0.000 | 0.916 | 0.415 | 0.000 | 0.588 | 0.230 |
| 16 | 0.05 | 1.000 | 0.461 | 0.000 | 0.915 | 0.397 | 0.000 | 0.586 | 0.224 |
| 16 | 0.10 | 0.964 | 0.436 | 0.000 | 0.903 | 0.358 | 0.000 | 0.582 | 0.208 |
| 16 | 0.20 | 0.923 | 0.388 | 0.000 | 0.874 | 0.333 | 0.000 | 0.568 | 0.194 |
| 64 | 0.00 | 1.000 | 0.876 | 0.001 | 0.979 | 0.885 | 0.000 | 0.596 | 0.519 |
| 64 | 0.02 | 1.000 | 0.860 | 0.000 | 0.977 | 0.874 | 0.000 | 0.596 | 0.514 |
| 64 | 0.05 | 1.000 | 0.833 | 0.000 | 0.971 | 0.848 | 0.000 | 0.595 | 0.502 |
| 64 | 0.10 | 0.964 | 0.787 | 0.000 | 0.966 | 0.801 | 0.000 | 0.594 | 0.480 |
| 64 | 0.20 | 1.000 | 0.702 | 0.000 | 0.941 | 0.729 | 0.000 | 0.585 | 0.438 |
| 256 | 0.00 | 1.000 | 1.000 | 0.008 | 1.000 | 1.000 | 0.004 | 0.599 | 0.599 |
| 256 | 0.02 | 1.000 | 0.981 | 0.002 | 0.995 | 0.981 | 0.001 | 0.598 | 0.591 |
| 256 | 0.05 | 1.000 | 0.949 | 0.000 | 0.995 | 0.954 | 0.000 | 0.598 | 0.573 |
| 256 | 0.10 | 1.000 | 0.910 | 0.000 | 0.987 | 0.906 | 0.000 | 0.597 | 0.554 |
| 256 | 0.20 | 1.000 | 0.791 | 0.000 | 0.960 | 0.788 | 0.000 | 0.593 | 0.486 |
| 1000 | 0.00 | 1.000 | 1.000 | 0.048 | 1.000 | 1.000 | 0.018 | 0.599 | 0.599 |
| 1000 | 0.02 | 1.000 | 0.976 | 0.005 | 0.998 | 0.977 | 0.002 | 0.599 | 0.590 |
| 1000 | 0.05 | 1.000 | 0.950 | 0.000 | 0.991 | 0.947 | 0.000 | 0.597 | 0.570 |
| 1000 | 0.10 | 1.000 | 0.897 | 0.000 | 0.982 | 0.886 | 0.000 | 0.595 | 0.548 |
| 1000 | 0.20 | 1.000 | 0.796 | 0.000 | 0.947 | 0.795 | 0.000 | 0.579 | 0.496 |

## Limitations

- Frozen detector is below the threshold baseline on pooled test IoU (0.626 vs 0.663); higher precision and macro-event IoU; recall is the weakness.
- FAPPT worst ns-3 session: alert coverage 0.381 (EMSR324, 16 kbps, LEO, loss 0.2) — an aggregated P0 packet lost in all ARQ rounds. Not fixed.
- Link parameters are scenario assumptions; i.i.d. packet loss (ns-3 RateErrorModel), no burst/fading model; ARQ rounds are separate ns-3 runs started at t_end + RTT.
- STURM mask legend (codes 1–5) unverified; binary water target follows the official code.
- Single seed per model; no hyper-parameter search.