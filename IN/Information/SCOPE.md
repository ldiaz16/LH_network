# Scope definitions

This project maintains a full truth layer for international route-quarter facts and
explicit scope rules for downstream transatlantic strategy analyses.

## Airport allowlist

Airports are marked as allowed using `IN/Information/airport_allowlist.csv`, which is
generated from T-100 data using seat and departure thresholds. The allowlist is used
to define which airports are in the commercial universe; out-of-scope airports remain
in the truth layer but are excluded from in-scope metrics.

## Carrier scope

Carriers are marked as in-scope or excluded using `IN/Information/carrier_scope.csv`
with a `scope` value of `core` (or `include`) vs `exclude`. A `scope` value of
`review` is treated as excluded for downstream filters while remaining visible in
the truth layer.

## In-scope transatlantic definition

`in_scope_transatlantic` is defined in `MACHINE/build_route_quarter_facts.py` as:

- `is_transatlantic` is true (NA <-> EU)
- `is_region_missing` is false
- `allowlist_ok` is true

Downstream analyses should additionally require `carrier_in_scope = TRUE`.
