# Backtest v1 - 2026-01-19 - feature_spec_version: v1

## Data summary
- snapshots rows: 2223
- launch events: 741
- lags: {2,3,4}
- evaluation set: label_ok count (323)
- evaluation unit: snapshot-level (label_ok = TRUE)
- config_hash: 5c61f367a757
- config_version: v1
- sanity_warnings: none

## Label tiers table
| label_tier | count |
| --- | --- |
| A | 219 |
| B | 104 |
| C | 418 |

## Decile calibration table
| decile | n | success_rate | avg_score | avg_demand | avg_network | avg_competition | avg_stability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 97 | 0.701 | 0.398 | 0.432 | 0.119 | 0.636 | 0.407 |
| 2 | 97 | 0.629 | 0.494 | 0.321 | 0.271 | 0.726 | 0.656 |
| 3 | 97 | 0.505 | 0.523 | 0.489 | 0.683 | 0.516 | 0.402 |
| 4 | 97 | 0.639 | 0.553 | 0.374 | 0.660 | 0.704 | 0.473 |
| 5 | 97 | 0.588 | 0.577 | 0.206 | 0.750 | 0.833 | 0.517 |
| 6 | 97 | 0.495 | 0.590 | 0.201 | 0.771 | 0.874 | 0.513 |
| 7 | 97 | 0.495 | 0.604 | 0.215 | 0.799 | 0.875 | 0.527 |
| 8 | 97 | 0.474 | 0.620 | 0.266 | 0.795 | 0.861 | 0.558 |
| 9 | 97 | 0.454 | 0.652 | 0.458 | 0.833 | 0.764 | 0.553 |
| 10 | 96 | 0.375 | 0.709 | 0.199 | 0.834 | 0.896 | 0.908 |

## Hit@K table
| metric | success_rate | n |
| --- | --- | --- |
| hit@10% | 0.371 | 97 |
| hit@20% | 0.412 | 194 |

## Lag sensitivity table
| decision_lag_q | n | success_rate | hit_at_10pct |
| --- | --- | --- | --- |
| 2 | 323 | 0.536 | 0.364 |
| 3 | 323 | 0.536 | 0.394 |
| 4 | 323 | 0.536 | 0.394 |

## Appendix: Best-lag-per-launch (route-level)
- launches (label_ok): 323
- selection rule: max(route_score_v1) per launch across lags (tie-breaker: smallest lag)

### Decile calibration table (best-lag)
| decile | n | success_rate | avg_score | avg_demand | avg_network | avg_competition | avg_stability |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 33 | 0.697 | 0.430 | 0.452 | 0.178 | 0.637 | 0.455 |
| 2 | 33 | 0.545 | 0.515 | 0.471 | 0.479 | 0.598 | 0.510 |
| 3 | 33 | 0.545 | 0.549 | 0.518 | 0.620 | 0.619 | 0.438 |
| 4 | 32 | 0.719 | 0.577 | 0.211 | 0.695 | 0.828 | 0.575 |
| 5 | 32 | 0.656 | 0.591 | 0.243 | 0.732 | 0.852 | 0.538 |
| 6 | 32 | 0.406 | 0.606 | 0.194 | 0.809 | 0.882 | 0.537 |
| 7 | 32 | 0.500 | 0.616 | 0.335 | 0.789 | 0.844 | 0.499 |
| 8 | 32 | 0.500 | 0.633 | 0.388 | 0.808 | 0.779 | 0.558 |
| 9 | 32 | 0.406 | 0.677 | 0.419 | 0.842 | 0.802 | 0.645 |
| 10 | 32 | 0.375 | 0.731 | 0.261 | 0.821 | 0.854 | 0.988 |

### Hit@K table (best-lag)
| metric | success_rate | n |
| --- | --- | --- |
| hit@10% | 0.394 | 33 |
| hit@20% | 0.400 | 65 |

## Error buckets
High-score failures (FP):
| carrier | orig | dest | launch_period | decision_lag_q | route_score_v1 | demand_score | network_score | competition_score | stability_score | success_h2 | label_tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AA | PHX | LHR | 2022Q2 | 2 | 0.796 | 0.656 | 0.862 | 0.667 | 1.000 | FALSE | A |
| VS | AUS | LHR | 2022Q2 | 2 | 0.794 | 0.660 | 0.850 | 0.667 | 1.000 | FALSE | A |
| KL | BOS | AMS | 2019Q2 | 3 | 0.790 | 0.770 | 0.723 | 0.667 | 1.000 | FALSE | B |
| KL | AMS | BOS | 2019Q2 | 3 | 0.790 | 0.770 | 0.723 | 0.667 | 1.000 | FALSE | B |
| BA | MSY | LHR | 2022Q2 | 2 | 0.777 | 0.529 | 0.911 | 0.667 | 1.000 | FALSE | A |
| BA | SJC | LHR | 2022Q2 | 2 | 0.728 | 0.000 | 0.911 | 1.000 | 1.000 | FALSE | A |
| TP | LIS | IAD | 2019Q3 | 4 | 0.726 | 0.618 | 0.618 | 0.667 | 1.000 | FALSE | B |
| TP | IAD | LIS | 2019Q3 | 4 | 0.726 | 0.618 | 0.618 | 0.667 | 1.000 | FALSE | B |
| DL | STR | ATL | 2023Q2 | 2 | 0.725 | 0.000 | 0.900 | 1.000 | 1.000 | FALSE | B |
| LH | STL | FRA | 2022Q2 | 2 | 0.724 | 0.000 | 0.897 | 1.000 | 1.000 | FALSE | A |
| DL | STR | ATL | 2023Q2 | 3 | 0.723 | 0.000 | 0.891 | 1.000 | 1.000 | FALSE | B |
| LH | STL | FRA | 2022Q2 | 3 | 0.721 | 0.000 | 0.883 | 1.000 | 1.000 | FALSE | A |
| EI | BDL | DUB | 2023Q2 | 2 | 0.721 | 0.000 | 0.882 | 1.000 | 1.000 | FALSE | A |
| EI | CLE | DUB | 2023Q2 | 2 | 0.721 | 0.000 | 0.882 | 1.000 | 1.000 | FALSE | A |
| BA | PDX | LHR | 2022Q2 | 3 | 0.720 | 0.000 | 0.879 | 1.000 | 1.000 | FALSE | A |
| BA | MSY | LHR | 2022Q2 | 3 | 0.720 | 0.000 | 0.879 | 1.000 | 1.000 | FALSE | A |
| BA | SJC | LHR | 2022Q2 | 3 | 0.720 | 0.000 | 0.879 | 1.000 | 1.000 | FALSE | A |
| LH | AUS | FRA | 2022Q2 | 4 | 0.717 | 0.339 | 0.864 | 0.667 | 1.000 | FALSE | A |
| BA | MSY | LHR | 2022Q2 | 4 | 0.717 | 0.000 | 0.866 | 1.000 | 1.000 | FALSE | A |
| BA | SJC | LHR | 2022Q2 | 4 | 0.717 | 0.000 | 0.866 | 1.000 | 1.000 | FALSE | A |
| BA | PDX | LHR | 2022Q2 | 4 | 0.717 | 0.000 | 0.866 | 1.000 | 1.000 | FALSE | A |
| LH | STL | FRA | 2022Q2 | 4 | 0.716 | 0.000 | 0.864 | 1.000 | 1.000 | FALSE | A |
| EI | BDL | DUB | 2023Q2 | 3 | 0.716 | 0.000 | 0.862 | 1.000 | 1.000 | FALSE | A |
| EI | CLE | DUB | 2023Q2 | 3 | 0.716 | 0.000 | 0.862 | 1.000 | 1.000 | FALSE | A |
| KL | AUS | AMS | 2022Q2 | 2 | 0.713 | 0.000 | 0.852 | 1.000 | 1.000 | FALSE | A |

Low-score successes (FN):
| carrier | orig | dest | launch_period | decision_lag_q | route_score_v1 | demand_score | network_score | competition_score | stability_score | success_h2 | label_tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B6 | LHR | JFK | 2021Q3 | 3 | 0.299 | 0.939 | 0.000 | 0.226 | 0.033 | TRUE | A |
| B6 | JFK | LHR | 2021Q3 | 3 | 0.299 | 0.939 | 0.000 | 0.226 | 0.033 | TRUE | A |
| B6 | LHR | JFK | 2021Q3 | 4 | 0.305 | 0.993 | 0.000 | 0.226 | 0.000 | TRUE | A |
| B6 | JFK | LHR | 2021Q3 | 4 | 0.305 | 0.993 | 0.000 | 0.226 | 0.000 | TRUE | A |
| B6 | JFK | LHR | 2021Q3 | 2 | 0.324 | 0.825 | 0.000 | 0.226 | 0.247 | TRUE | A |
| B6 | LHR | JFK | 2021Q3 | 2 | 0.324 | 0.825 | 0.000 | 0.226 | 0.247 | TRUE | A |
| Z0 | JFK | LGW | 2023Q2 | 3 | 0.337 | 0.841 | 0.000 | 0.333 | 0.174 | TRUE | A |
| Z0 | LGW | JFK | 2023Q2 | 3 | 0.338 | 0.841 | 0.000 | 0.333 | 0.178 | TRUE | A |
| OG | KEF | BOS | 2022Q2 | 2 | 0.341 | 0.814 | 0.000 | 0.333 | 0.218 | TRUE | A |
| NOS | JFK | MXP | 2022Q1 | 4 | 0.341 | 0.615 | 0.000 | 0.333 | 0.417 | TRUE | A |
| Z0 | JFK | LGW | 2023Q2 | 2 | 0.342 | 0.877 | 0.000 | 0.333 | 0.158 | TRUE | A |
| Z0 | LGW | JFK | 2023Q2 | 2 | 0.343 | 0.877 | 0.000 | 0.333 | 0.160 | TRUE | A |
| NOS | JFK | MXP | 2022Q1 | 3 | 0.350 | 0.730 | 0.334 | 0.064 | 0.270 | TRUE | A |
| N0 | JFK | BER | 2022Q3 | 3 | 0.364 | 0.000 | 0.000 | 1.000 | 0.456 | TRUE | B |
| N0 | JFK | BER | 2022Q3 | 4 | 0.365 | 0.000 | 0.000 | 1.000 | 0.461 | TRUE | B |
| OG | KEF | BOS | 2022Q2 | 3 | 0.369 | 0.793 | 0.000 | 0.472 | 0.210 | TRUE | A |
| N0 | JFK | BER | 2022Q3 | 2 | 0.371 | 0.000 | 0.000 | 1.000 | 0.486 | TRUE | B |
| Z0 | JFK | LGW | 2023Q2 | 4 | 0.374 | 0.773 | 0.000 | 0.472 | 0.251 | TRUE | A |
| OG | KEF | BOS | 2022Q2 | 4 | 0.374 | 0.715 | 0.000 | 0.472 | 0.308 | TRUE | A |
| Z0 | LGW | JFK | 2023Q2 | 4 | 0.376 | 0.773 | 0.000 | 0.472 | 0.258 | TRUE | A |
| B6 | JFK | LGW | 2021Q4 | 3 | 0.377 | 0.000 | 0.000 | 1.000 | 0.507 | TRUE | A |
| OG | KEF | BWI | 2022Q2 | 3 | 0.379 | 0.000 | 0.000 | 1.000 | 0.517 | TRUE | A |
| OG | KEF | SWF | 2022Q2 | 3 | 0.379 | 0.000 | 0.000 | 1.000 | 0.517 | TRUE | A |
| B6 | JFK | LGW | 2021Q4 | 2 | 0.380 | 0.000 | 0.000 | 1.000 | 0.519 | TRUE | A |
| NOS | JFK | MXP | 2022Q1 | 2 | 0.381 | 0.821 | 0.463 | 0.064 | 0.174 | TRUE | A |

## Conclusions + v2 next step
The model is not directionally calibrated: success drops from decile 1 (0.701) to decile 10 (0.375), with hit@10% at 0.371. Biggest miss pattern: high-score failures are skewed toward higher network_score than low-score successes (0.844 vs 0.032; gap 0.812). V2 focus: hub-bank alignment.
