# Walk-forward Backtest v2: V2.2 vs Hybrid (Production Guardrails) — 2026-01-20

## Configuration
- Test years: 2022, 2023, 2024, 2025
- Min test rows: 50
- Min test launches: 10
- Alpha (user): 0.5

### Safety Thresholds
- Min train rows (hard): 200
- Min train launches (hard): 50
- Shrink rows (soft): 300

## Hybrid Activation + Safety

| Year | Train≤ | n_train_rows | n_train_launches | hybrid_active | shrink_factor | alpha_eff | Reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | 2021 | 96 | 32 | ✗ | 0.32 | 0.000 | rows<200; launches<50 |
| 2023 | 2022 | 726 | 242 | ✓ | 1.00 | 0.500 | — |
| 2024 | 2023 | 909 | 303 | ✓ | 1.00 | 0.500 | — |

## Data Summary
- Total evaluation rows: 969
- Total distinct launches: 323
- Overall baseline success: 0.536
- Folds processed: 3
- Folds with Hybrid active: 2

## Fold-level Results (Snapshot)

| Year | hybrid | n_rows | n_launch | baseline | V2.2 hit10 | Hy hit10 | Δhit10 | V2.2 grad | Hy grad | Δgrad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | ✗ | 630 | 210 | 0.552 | 0.651 | 0.651 | +0.000 | 0.175 | 0.175 | +0.000 |
| 2023 | ✓ | 183 | 61 | 0.459 | 0.211 | 0.737 | +0.526 | 0.000 | 0.632 | +0.632 |
| 2024 | ✓ | 60 | 20 | 0.200 | 0.000 | 0.500 | +0.500 | 0.000 | 0.500 | +0.500 |

## Fold-level Results (Launch-level)

| Year | hybrid | n_launch | baseline | V2.2 hit10 | Hy hit10 | Δhit10 | V2.2 grad | Hy grad | Δgrad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022 | ✗ | 210 | 0.552 | 0.667 | 0.667 | +0.000 | 0.190 | 0.190 | +0.000 |
| 2023 | ✓ | 61 | 0.459 | 0.143 | 0.714 | +0.571 | -0.119 | 0.542 | +0.661 |
| 2024 | ✓ | 20 | 0.200 | 0.000 | 0.500 | +0.500 | 0.000 | 0.500 | +0.500 |

## Audit Flags (Quantile-based, per fold)

| Year | FP-risk n | FP-risk success | FN-risk n | FN-risk success | Audit files |
| --- | --- | --- | --- | --- | --- |
| 2022 | 9 | 1.000 | 31 | 0.355 | fp_2022.csv, fn_2022.csv |
| 2023 | 3 | 0.000 | 0 | — | fp_2023.csv |
| 2024 | 6 | 0.000 | 0 | — | fp_2024.csv |

## Summary Statistics

### Snapshot-level

| Model | n_folds | mean_baseline | mean_hit10 | min_hit10 | max_hit10 | mean_grad | min_grad | max_grad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2_2 | 3 | 0.404 | 0.287 | 0.000 | 0.651 | 0.058 | 0.000 | 0.175 |
| hybrid | 3 | 0.404 | 0.629 | 0.500 | 0.737 | 0.435 | 0.175 | 0.632 |
| delta_hy_minus_v2 | 3 | — | 0.342 | 0.000 | 0.526 | 0.377 | 0.000 | 0.632 |

### Launch-level

| Model | n_folds | mean_baseline | mean_hit10 | min_hit10 | max_hit10 | mean_grad | min_grad | max_grad |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2_2 | 3 | 0.404 | 0.270 | 0.000 | 0.667 | 0.024 | -0.119 | 0.190 |
| hybrid | 3 | 0.404 | 0.627 | 0.500 | 0.714 | 0.411 | 0.190 | 0.542 |
| delta_hy_minus_v2 | 3 | — | 0.357 | 0.000 | 0.571 | 0.387 | 0.000 | 0.661 |

## Notes

- **Hybrid inactive** in years: 2022 (insufficient training support). In these folds, Hybrid = V2.2 (no correction applied).
- V2.2 maintained positive gradient in all folds.
- **Hybrid improves or matches V2.2** in all active folds (snapshot-level).
- **Small sample sizes** (< 30 launches) in years: 2024. Interpret with caution.

## Methodology

- **Per-fold retraining**: For each test year Y, the Hybrid residual model is trained ONLY on data from years < Y. This ensures no leakage.
- **Hard safety (fallback)**: If training data is below thresholds, Hybrid is disabled and falls back to V2.2 (no correction).
- **Soft safety (alpha shrink)**: When training data is modest, alpha is scaled down proportionally: `alpha_eff = alpha_user × min(1, n_train_rows / 300)`.
- **Snapshot-level**: Each decision snapshot (lag 2/3/4) is evaluated separately.
- **Launch-level**: Scores are aggregated to max(score) per launch across all lags.
- **Quantile audit flags**: FP-risk = (score ≥ P90) AND (residual ≤ P10); FN-risk = (score ≤ P10) AND (residual ≥ P90). Computed per fold.

## Audit Files Written

- `OUT/outputs/tables/walkforward_v2_audit_fp_2022.csv`
- `OUT/outputs/tables/walkforward_v2_audit_fn_2022.csv`
- `OUT/outputs/tables/walkforward_v2_audit_fp_2023.csv`
- `OUT/outputs/tables/walkforward_v2_audit_fp_2024.csv`