# RULE=3: Season 1 rules (user's decision, 2026-12-27 07:10). This replaces RULE=2 as the only target. SPEC2.md stays as a description of today's game; do not build its points that are off here.
| Point | RULE=3 |
|---|---|
| Spins of pieces other than T | plain clears, break B2B (as in RULE=1); search unchanged (SPINS=T) |
| Garbage bonus | none |
| Surge | none. B2B = flat +1 as in RULE=1. Switch CHAIN=1 (default 0) for the Season 1 chain bonus: B2B count 1-2: +1, 3-7: +2, 8-23: +3, 24-66: +4 in place of the flat +1 (thresholds from memory, to be confirmed; not used for tuning unless the user says so) |
| Opener double cancel | none |
| All clear | +10 (secondary source for Season 1; +5 as robustness test) |
| Combo | x(1+.25c), floor; ln(1+1.25c) for base 0 (as RULE=1) |
| Attacks of the same turn | cancel each other (as measured) |
| Entry | from turn t+3 on (as measured; robustness 2 and 4) |
| Cap, order, holes | 8 rows per lock, oldest first, one hole per attack |
Search elements (SPEC.md part A): rule_attack = attack of RULE=3; the weight surge has no use and is left out; chain_len stays only for CHAIN=1.

## Change 2026-12-27 (user's decision): CHAIN=1 is now the default of RULE=3
The flat +1 is replaced by the Season 1 chain bonus. k = number of continuations: 0 for the first hard clear after a break, 1 for the second in a row, and so on. For k >= 1, with L = ln(1 + 0.8 k):
  bonus(k) = floor(1 + L) + (k == 1 ? 0 : (1 + frac(L)) / 3)
base = clear value + bonus(k); then the combo factor (1 + .25 c); then one floor at the end. (k 1: 1; 2: 1.65; 3: 2.41; 8: 3.33; 24: 4.34; 67: 5.33.)
A plain clear ends the chain; a lock without a clear does not. No surge. A quad and every T-spin with a clear is hard, minis too.
The formula is from memory of the Season 1 game and waits for a source (agent "meter" looks for it); keep it in one function. CHAIN=0 (flat +1) stays as a robustness test.
rule_attack in the search uses the same function; chain_len is an element of part A again. Fractions: the search may use the floored attack exactly as the rules pay it.
