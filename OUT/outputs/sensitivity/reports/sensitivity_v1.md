# Sensitivity v1

## Scenarios
| scenario | min_dep | min_pax | label_ok_h2_min | label_ok_lf_min | label_ok_count | hit@10 | decile1 | decile10 | gradient |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | 12 | 1000 | 5 | 3 | 323 | 0.371 | 0.701 | 0.375 | -0.326 |
| min_pax_800 | 12 | 800 | 5 | 3 | 323 | 0.371 | 0.701 | 0.375 | -0.326 |
| min_pax_1200 | 12 | 1200 | 5 | 3 | 323 | 0.361 | 0.701 | 0.365 | -0.336 |
| min_dep_8 | 8 | 1000 | 5 | 3 | 323 | 0.371 | 0.804 | 0.375 | -0.429 |
| min_dep_16 | 16 | 1000 | 5 | 3 | 323 | 0.361 | 0.701 | 0.365 | -0.336 |
| label_ok_6_4 | 12 | 1000 | 6 | 4 | 219 | 0.288 | 0.803 | 0.277 | -0.526 |

## Stability summary
- hit@10 range: 0.288 to 0.371
- decile gradient range: -0.526 to -0.326
