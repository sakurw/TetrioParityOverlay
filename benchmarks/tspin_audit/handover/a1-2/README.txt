Hand-over A1-2 of the complete T-spin core (2026-12-24): TSpinCompleteCoreA1 behind ITSpinCore, a copy that is not changed any more.
Later work goes on in benchmarks/tspin_audit/core under the same file names; this folder is the checked state.

Files: TSpinCompleteCoreA1.cs, TSpinCompleteCoreA1.Derive.cs, TSpinPlanesNext.cs (all three are needed; they stand beside the contract
file TSpinCore.cs in tools/ContinuationRuntime). a1_rule_cases.tsv: the positions of the rule tests (check program, command "rules").
Same interface and same finds as TSpinCompleteCore (hand-over 3); the difference is which placements of the last setup piece become boards.
Against A1-1: only TSpinCompleteCoreA1.Derive.cs differs (the parent step finds the T places on whole planes; tables per piece are made only when needed).

Checked on exactly these files:
  same units as TSpinCompleteCore: 800 positions at most 4 (155,655), 300 at most 5 (275,521), 87 at most 6 where both are complete (320,681)
  every way replayed by the truth tool: 155,655 / 275,521 / 358,983, all according to the rules
  CoreTests.SameUnits and the unit comparison with ReferenceCore: every 3rd and 7th start at most 3, every 61st at most 4
  8 rule tests: each fails with its rule switched off (static TSpinCompleteCoreA1.TestOff; one thread)
Switches: environment TSPIN_CORE_A1=0 or static UseA1 = false: every placement is made (as before). TestOff must stay 0 outside tests.
