# Backtest v2 - 2026-01-19

## Configuration
- score_col: `route_score_v2_1`
- config_version: v2.1
- weights: {"competition": 0.25, "demand": 0.25, "network": 0.25, "stability": 0.25}

## Data summary
- snapshots rows (with score): 2223
- evaluation set: label_ok count (323)
- backtest rows: 969
- baseline success rate: 0.536

## Key metrics
- **Gradient (d10 - d1)**: -0.119
- **hit@10%**: 0.495
- **hit@20%**: 0.577

## Decile calibration table
| decile | n | success_rate | avg_score | avg_demand | avg_network | avg_competition | avg_stability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 97 | 0.608 | 0.337 | 0.341 | 0.417 | 0.628 | 0.399 |
| 2 | 97 | 0.649 | 0.370 | 0.417 | 0.590 | 0.626 | 0.405 |
| 3 | 97 | 0.567 | 0.391 | 0.378 | 0.615 | 0.665 | 0.465 |
| 4 | 97 | 0.546 | 0.414 | 0.330 | 0.669 | 0.749 | 0.490 |
| 5 | 97 | 0.515 | 0.428 | 0.161 | 0.401 | 0.866 | 0.748 |
| 6 | 97 | 0.443 | 0.451 | 0.270 | 0.751 | 0.824 | 0.580 |
| 7 | 97 | 0.299 | 0.477 | 0.319 | 0.791 | 0.812 | 0.585 |
| 8 | 97 | 0.577 | 0.504 | 0.269 | 0.775 | 0.861 | 0.564 |
| 9 | 97 | 0.660 | 0.527 | 0.270 | 0.779 | 0.865 | 0.629 |
| 10 | 96 | 0.490 | 0.576 | 0.410 | 0.726 | 0.788 | 0.647 |

## Hit@K table
| metric | success_rate | n |
| --- | --- | --- |
| hit@10% | 0.495 | 97 |
| hit@20% | 0.577 | 194 |

## Conclusion
**Negative gradient (-0.119)**: success drops from decile 1 (0.608) to decile 10 (0.490), with hit@10% at 0.495.
