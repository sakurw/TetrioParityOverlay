# T-Spin Free-Piece Parking and Next-T-Spin Simulation (`new/`)

## Contents

- `TSpinParking.cs` — runtime parking and follow-up T-spin finder (`TetrioParity.ContinuationRuntime.TSpinParking`).
- `ParkingTests.cs` — full-rules replay, slot/essential preservation, HOLD order, unseen-piece honesty, cancel/reuse determinism, and one small hand-verified case per rule (`TetrioParity.ContinuationRuntime.Tests.ParkingTests`).
- `ParkingSim.csproj` & `Program.cs` — paired 7-bag game simulator (30 and 60 pieces, start boards from a `TSpinCoreCheck` states TSV file and empty boards) plus test runner.

## Commands

Run all unit and replay tests in `ParkingTests.cs` (from the repository root):

```powershell
dotnet run -c Release --project new/ParkingSim.csproj -- test
dotnet run -c Release --project new/ParkingSim.csproj -- test benchmarks/tspin_audit/core/a1_rule_cases.tsv
```

Run the paired 7-bag simulation (`arguments: <states-file> <games> <threads> <seed>`):

```powershell
dotnet run -c Release --project new/ParkingSim.csproj -- <path-to-states.tsv> 200 4 1
```

Run on empty boards only (`-` or `empty` as the states-file argument):

```powershell
dotnet run -c Release --project new/ParkingSim.csproj -- empty 200 4 1
```

If building against an external tree snapshot (matching `TSpinCoreCheck.csproj`):

```powershell
dotnet run -c Release --project new/ParkingSim.csproj -p:SnapRoot=.. -- <path-to-states.tsv> 200 4 1
```

## Protocol & Metrics

For each game seed, both arms start from the exact same initial position (`TSpinCoreCheck` TSV format: `id \t rows_csv \t current \t hold \t hold_used \t next_csv [\t bag]`, or an empty board) and draw from the exact same garbage-free 7-bag stream for **30** and **60** placements. Paired games run in parallel across the `threads` argument using deterministic per-game seeds and isolated per-worker `ITSpinCore` / `TSpinParking` instances:

- **Today (`TSpinFindSelection` order, net score omitted):** enumerates up to 5 placements with `TSpinCompleteCoreA1` and plays `TSpinFindSelection.Shown(store, ..., search: null, ...)[0].Steps[0]`.
- **`TSpinParking` (net score omitted):** keeps the committed plan (first T-spin and next-spin parking target) across turns unless a clearly better kind appears without adding holes; among equal T-spins prefers the pair `(this T-spin, next T-spin)` with more doubles and triples; avoids creating holes; treats `HOLD` as a parking place; and plays step 0.
- **No way known:** both arms fall back to the identical `SimpleFallback` surface-hygiene placement.

Per side and as a paired per-game difference (`parking - today` with standard error across games), `ParkingSim` reports:
1. Full T-spins per piece (`fullSpins / horizon`, penalizing early dead ends),
2. Doubles + triples per piece (`tsdOrTst / horizon`),
3. Attack lines per piece by the standard table (`TSS = 2, TSD = 4, TST = 6, Tetris = 4, ordinary/mini 1/2/3-line clears = 0/1/2`, no combo or B2B),
4. Share of turns with a free present piece (`(essential & 1) == 0` on the chosen route),
5. Share of turns with a different choice (placement cells, piece, or `HOLD` differing from today's rule on the same state),
6. Share and count of turns where the previously shown pending T-spin was given up,
7. `T` pieces used for a full T-spin, for a double or triple, or wasted (non-spin `T` placement or mini T-spin),
8. Board holes, highest column, and bumpiness (sum of adjacent height steps) immediately after each full T-spin,
9. Pieces placed after each full T-spin until the next full T-spin slot is ready on the board (`0` if already ready right after the clear),
10. Pieces between full T-spins (per-game censored gap `(horizon - fullSpins) / (fullSpins + 1)` with paired SE, plus observed consecutive gaps),
11. Dead ends (games with no legal placement below row 20 before completing the horizon),
12. Mean and 95th-percentile (`95%`) wall time in milliseconds of the `TSpinParking` step.

## Pre-Fixed Adoption Threshold

**Why the threshold was revised before the next run (7-bag ceiling):** a 7-bag deals exactly one `T` every 7 pieces, so full T-spins per piece have a hard ceiling of `1/7 ≈ 0.1429`. Today's 5-piece enumerator already reaches `0.121–0.129` full T-spins per piece (~85–90% of the `1/7` ceiling, and `0.1417` on 30-piece mid-game states), leaving almost no headroom to raise total full T-spin frequency by `+5%`. Meanwhile, only `~0.070–0.074` per piece are doubles or triples (over 40% of full T-spins settle for singles) and careless free-piece placements leave avoidable holes and uneven surfaces. The real objective of free-piece parking and plan stability is converting singles into doubles/triples without losing total full T-spin rate or adding post-spin holes.

Fixed before the next run; **adopt `TSpinParking` if and only if all five conditions pass**:

1. **Doubles + triples per piece** rise by **at least 8%** relative (`(parking - today) / today >= 0.08`) **and** by **more than 2 standard errors** (`diff_dt > 2 * SE_dt`).
2. **Full T-spins per piece** do **not** fall by more than **1 standard error** (`diff_full >= -1 * SE_full`).
3. **Holes right after a full T-spin** do **not** rise (`diff_after_holes <= 0`).
4. **Dead ends** do **not** rise by more than **2 standard errors** (`diff_dead <= 2 * SE_dead`).
5. **Parking step latency** stays **under 30 ms at 95%** (`p95 < 30.0 ms`).
