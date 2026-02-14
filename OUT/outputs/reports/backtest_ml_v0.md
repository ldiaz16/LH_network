# Backtest ML v0 - 2026-01-19

## Configuration
- score_col: `route_score_ml_v0`
- model_version: ml_v0
- model_hash: c71d1db731cb
- train_max_launch_period_id: 8091

## Data Summary
- Total rows (label_ok=TRUE, with score): 969
- Train rows: 0
- Test rows: 969
- Evaluation set: Test (969 rows)
- Baseline success rate: 0.536

## Key Metrics
- **Gradient (d10 - d1)**: 0.329
- **hit@10%**: 0.604
- **hit@20%**: 0.642

## Decile Calibration Table
| decile | n | success_rate | avg_score |
| --- | --- | --- | --- |
| 1 | 98 | 0.276 | 0.226 |
| 2 | 96 | 0.396 | 0.318 |
| 3 | 97 | 0.536 | 0.400 |
| 4 | 97 | 0.557 | 0.469 |
| 5 | 97 | 0.515 | 0.541 |
| 6 | 96 | 0.583 | 0.599 |
| 7 | 97 | 0.660 | 0.658 |
| 8 | 97 | 0.546 | 0.702 |
| 9 | 98 | 0.684 | 0.773 |
| 10 | 96 | 0.604 | 0.899 |

## Hit@K Table
| metric | success_rate | n |
| --- | --- | --- |
| hit@10% | 0.604 | 96 |
| hit@20% | 0.642 | 193 |

## Lag Sensitivity Table
| lag | n | success_rate | avg_score | gradient | hit@10% |
| --- | --- | --- | --- | --- | --- |
| 2.0 | 323 | 0.536 | 0.555 | 0.182 | 0.469 |
| 3.0 | 323 | 0.536 | 0.562 | 0.242 | 0.562 |
| 4.0 | 323 | 0.536 | 0.558 | 0.475 | 0.688 |

## Error Buckets by Decile
| decile | n | TP | FP | TN | FN | avg_score |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 98 | 0 | 0 | 71 | 27 | 0.226 |
| 2 | 96 | 0 | 0 | 58 | 38 | 0.318 |
| 3 | 97 | 0 | 0 | 45 | 52 | 0.400 |
| 4 | 97 | 7 | 1 | 42 | 47 | 0.469 |
| 5 | 97 | 50 | 47 | 0 | 0 | 0.541 |
| 6 | 96 | 56 | 40 | 0 | 0 | 0.599 |
| 7 | 97 | 64 | 33 | 0 | 0 | 0.658 |
| 8 | 97 | 53 | 44 | 0 | 0 | 0.702 |
| 9 | 98 | 67 | 31 | 0 | 0 | 0.773 |
| 10 | 96 | 58 | 38 | 0 | 0 | 0.899 |

## Conclusion
**Positive gradient (+0.329)**: higher scores predict higher success rates.