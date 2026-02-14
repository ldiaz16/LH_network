# Backtest v2 - 2026-01-19

## Configuration
- score_col: `route_score_v2_2`
- config_version: v2.1
- weights: {"competition": 0.25, "demand": 0.25, "network": 0.25, "stability": 0.25}

## Data summary
- snapshots rows (with score): 2223
- evaluation set: label_ok count (323)
- backtest rows: 969
- baseline success rate: 0.536

## Key metrics
- **Gradient (d10 - d1)**: 0.099
- **hit@10%**: 0.577
- **hit@20%**: 0.567

## Decile calibration table
| decile | n | success_rate | avg_score | avg_demand | avg_network | avg_competition | avg_stability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 97 | 0.474 | 0.349 | 0.177 | 0.478 | 0.767 | 0.486 |
| 2 | 97 | 0.536 | 0.391 | 0.258 | 0.670 | 0.743 | 0.491 |
| 3 | 97 | 0.557 | 0.419 | 0.203 | 0.383 | 0.815 | 0.709 |
| 4 | 97 | 0.619 | 0.435 | 0.276 | 0.668 | 0.762 | 0.521 |
| 5 | 97 | 0.557 | 0.458 | 0.412 | 0.699 | 0.657 | 0.471 |
| 6 | 97 | 0.433 | 0.479 | 0.472 | 0.689 | 0.694 | 0.460 |
| 7 | 97 | 0.402 | 0.499 | 0.363 | 0.713 | 0.762 | 0.565 |
| 8 | 97 | 0.649 | 0.523 | 0.240 | 0.738 | 0.862 | 0.618 |
| 9 | 97 | 0.557 | 0.554 | 0.422 | 0.759 | 0.797 | 0.536 |
| 10 | 96 | 0.573 | 0.618 | 0.339 | 0.717 | 0.826 | 0.655 |

## Hit@K table
| metric | success_rate | n |
| --- | --- | --- |
| hit@10% | 0.577 | 97 |
| hit@20% | 0.567 | 194 |

## Conclusion
**Positive gradient (+0.099)**: success rises from decile 1 (0.474) to decile 10 (0.573), with hit@10% at 0.577.
