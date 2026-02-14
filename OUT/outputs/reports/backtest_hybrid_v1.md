# Backtest Hybrid v1 - 2026-01-19

## Configuration
- score_col: `route_score_hybrid_v1`
- model_version: ml_v1_residual
- model_hash: ee4223d017aa
- train_max_launch_period_id: 8091
- alpha: 0.5

## Delta vs V2.2 (Primary Metrics)

| Metric | V2.2 | Hybrid v1 | Delta |
| --- | --- | --- | --- |
| hit@10% | 0.125 | 0.667 | +0.542 |
| hit@20% | 0.292 | 0.604 | +0.312 |
| Gradient (d10-d1) | -0.080 | 0.600 | +0.680 |
| Decile 1 | 0.240 | 0.040 | -0.200 |
| Decile 10 | 0.160 | 0.640 | +0.480 |

## Data Summary
- Total rows (label_ok=TRUE, with score): 969
- Train rows: 726
- Test rows: 243
- Evaluation set: Test (243 rows)
- Baseline success rate: 0.395

## Key Metrics (Hybrid v1)
- **Gradient (d10 - d1)**: 0.600
- **hit@10%**: 0.667
- **hit@20%**: 0.604

## Decile Calibration Table
| decile | n | success_rate | avg_score |
| --- | --- | --- | --- |
| 1 | 25 | 0.040 | 0.342 |
| 2 | 24 | 0.208 | 0.448 |
| 3 | 24 | 0.417 | 0.481 |
| 4 | 24 | 0.208 | 0.515 |
| 5 | 25 | 0.520 | 0.543 |
| 6 | 24 | 0.333 | 0.562 |
| 7 | 24 | 0.500 | 0.584 |
| 8 | 24 | 0.542 | 0.621 |
| 9 | 24 | 0.542 | 0.663 |
| 10 | 25 | 0.640 | 0.730 |

## Hit@K Table
| metric | success_rate | n |
| --- | --- | --- |
| hit@10% | 0.667 | 24 |
| hit@20% | 0.604 | 48 |

## Lag Sensitivity Table
| lag | n | success_rate | avg_score | gradient | hit@10% |
| --- | --- | --- | --- | --- | --- |
| 2.0 | 81 | 0.395 | 0.547 | 0.625 | 0.625 |
| 3.0 | 81 | 0.395 | 0.544 | 0.639 | 0.750 |
| 4.0 | 81 | 0.395 | 0.555 | 0.750 | 0.750 |

## Error Buckets by Decile
| decile | n | TP | FP | TN | FN | avg_score |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 25 | 0 | 0 | 24 | 1 | 0.342 |
| 2 | 24 | 0 | 0 | 19 | 5 | 0.448 |
| 3 | 24 | 0 | 0 | 14 | 10 | 0.481 |
| 4 | 24 | 5 | 19 | 0 | 0 | 0.515 |
| 5 | 25 | 13 | 12 | 0 | 0 | 0.543 |
| 6 | 24 | 8 | 16 | 0 | 0 | 0.562 |
| 7 | 24 | 12 | 12 | 0 | 0 | 0.584 |
| 8 | 24 | 13 | 11 | 0 | 0 | 0.621 |
| 9 | 24 | 13 | 11 | 0 | 0 | 0.663 |
| 10 | 25 | 16 | 9 | 0 | 0 | 0.730 |

## Audit Flags Analysis

### FP Risk (high V2.2 score, ML predicts failure)
- Flagged count: 0
- Flagged success rate: N/A
- Unflagged success rate: 0.395

### FN Risk (low V2.2 score, ML predicts success)
- Flagged count: 0
- Flagged success rate: N/A
- Unflagged success rate: 0.395

## Conclusion
**Positive gradient (+0.600)**: Hybrid v1 maintains directional calibration.