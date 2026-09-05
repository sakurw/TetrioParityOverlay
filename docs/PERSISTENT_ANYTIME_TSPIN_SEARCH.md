# Persistent anytime T-Spin search

## Phase A: measured baseline and compatibility (2026-09-06)

Reference revision: `23a87c6d31424aebb1bfcd22bbe6164309e0dc04`.
The user-supplied phase specification is in `tetrio-parity-tspin-db/` (kept as supplied).
This phase adds objective, coverage and generator provenance contracts without changing
the one-shot facade or its legacy stopping behavior. CandidateDiscovery activation is
Phase B. `FullyVerified` describes an ordered/SRS/spin/simulation-verified candidate;
it does **not** certify search coverage. Generator provenance never enters the rank.

Release baseline: all 10 console test projects passed (247 top-level PASS records).
The benchmark used the existing three scenes, total pieces 1 through 7, 10 timed samples
per scene/depth, two warmups, 100 ms, 1,500 structural states, 40 results, and 100 memo entries.
Same machine/runtime: Windows x64, .NET SDK 9.0.312 / runtime 9.0.14, 32 logical processors.

| Measurement | Baseline |
| --- | ---: |
| Timed samples | 210 |
| Elapsed p50 / p95 / p99 (ms) | 25.318 / 105.209 / 109.758 |
| Allocated per sample p50 / p95 (MiB) | 45.904 / 175.098 |
| Process peak working set (MiB) | 69.770 |
| Complete / no reachable T | 40 / 50 |
| State-limited / time-limited | 98 / 22 |
| Sum of distinct first-move counts | 430 |
| Top-5 observations TSM / TSS / TSD / TST | 310 / 60 / 0 / 0 |

The clear-class ratio is for **serialized TopCandidates**, not every discovered path:
TSM 83.784%, TSS 16.216%. Counts include repeated benchmark observations.
N=4/5 reached at most layer 3; N=6/7 reached at most layer 5. The limited corpus cannot
establish TSD/TST recall. Timeout-interrupted layers do not expose complete old metrics:
request-wide state totals are available for 188/210 samples only. No missing value is
treated as zero or as an exact total.

Raw evidence (ignored local artifacts, reproducible with the command below):

- [baseline JSON](../artifacts/benchmarks/persistent-phase-a-baseline.json)
- [baseline test log](../artifacts/benchmarks/persistent-phase-a-tests.log)
- [baseline analysis](../artifacts/benchmarks/persistent-phase-a-analysis.log)
- [Phase A Search test log](../artifacts/benchmarks/persistent-phase-a-search-tests.log)

JSON SHA-256: `13460127D01DE4278AF11A4219365D99E2B9AE193857EBD93BE25ED7D5F4F548`.
Search assembly SHA-256: `B6F9920100E9FCD5408609A8EED83CD55389515139840FF4624FD16F19B8F006`.

```powershell
dotnet run --project benchmarks/TetrioParity.Search.Benchmarks -c Release -- --samples 10 --warmup 2 --timeout-ms 100 --max-states 1500 --max-results 40 --max-memo 100 --source-revision 23a87c6d31424aebb1bfcd22bbe6164309e0dc04 --output artifacts/benchmarks/persistent-phase-a-baseline.json --no-stdout
```

Run the baseline command at the reference revision in a separate worktree to reproduce
old behavior. A later assembly must not be labeled with the baseline source revision.

Phase A tests additionally cover objective transport, all legacy coverage mappings,
non-certification of an empty result, and exact provenance for a real immediate TSD.
