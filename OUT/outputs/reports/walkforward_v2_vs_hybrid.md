# Walk-forward Backtest: V2.2 vs Hybrid v1 — 2026-01-20

## Configuration
- Test years: 2022, 2023, 2024, 2025
- Min rows per fold: 30
- Hybrid train_max_launch_period_id: 8091

## Data Summary
- Total evaluation rows (label_ok=TRUE, both scores): 2,907
- Total distinct launches: 323
- Overall baseline success rate: 0.536

## Fold Definitions

| Fold | Test Year | Description |
| --- | --- | --- |
| Fold 2022 | 2022 | Evaluate ranking performance on 2022 launches (in-sample for Hybrid) |
| Fold 2023 | 2023 | Evaluate ranking performance on 2023 launches (out-of-sample for Hybrid) |
| Fold 2024 | 2024 | Evaluate ranking performance on 2024 launches (out-of-sample for Hybrid) |

## Fold-level Results

| Fold | Test Year | Model | n_rows | n_launches | baseline | hit@10% | hit@20% | decile1 | decile10 | gradient |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fold 2022 | 2022 | v2_2 | 1890 | 210 | 0.552 | 0.651 | 0.643 | 0.476 | 0.651 | 0.175 |
| Fold 2022 | 2022 | hybrid_v1 | 1890 | 210 | 0.552 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| Fold 2023 | 2023 | v2_2 | 549 | 61 | 0.459 | 0.182 | 0.300 | 0.211 | 0.167 | -0.044 |
| Fold 2023 | 2023 | hybrid_v1 | 549 | 61 | 0.459 | 0.727 | 0.673 | 0.105 | 0.722 | 0.617 |
| Fold 2024 | 2024 | v2_2 | 180 | 20 | 0.200 | 0.000 | 0.250 | 0.000 | 0.000 | 0.000 |
| Fold 2024 | 2024 | hybrid_v1 | 180 | 20 | 0.200 | 0.000 | 0.167 | 0.000 | 0.000 | 0.000 |

## Deltas (Hybrid v1 minus V2.2)

| Fold | Test Year | Δhit@10% | Δhit@20% | Δgradient |
| --- | --- | --- | --- | --- |
| Fold 2022 | 2022 | +0.349 | +0.357 | +0.825 |
| Fold 2023 | 2023 | +0.545 | +0.373 | +0.661 |
| Fold 2024 | 2024 | +0.000 | -0.083 | +0.000 |

## Summary Statistics

| Model | n_folds | mean_baseline | mean_hit@10% | min_hit@10% | max_hit@10% | mean_gradient | min_gradient | max_gradient |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2_2 | 3 | 0.404 | 0.278 | 0.000 | 0.651 | 0.044 | -0.044 | 0.175 |
| hybrid_v1 | 3 | 0.404 | 0.576 | 0.000 | 1.000 | 0.539 | 0.000 | 1.000 |
| delta_hybrid_minus_v22 | 3 | — | 0.298 | 0.000 | 0.545 | 0.495 | 0.000 | 0.825 |

## Notes

- **V2.2 inverted (negative gradient)** in years: 2023
- **Hybrid v1 improves hit@10%** in 2 of 3 folds. Best improvement: 2023 (+0.545).