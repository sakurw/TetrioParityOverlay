# Offline T-spin pattern generator

This tool generates discovery templates, not trusted runtime proofs. Runtime
matching always uses the current board, actual NEXT/HOLD flow and common exact
ordered/SRS/spin/after-board/parity verification. No production DB is required.

## Inspect and manually add patterns

The desktop app provides a browser/editor under search settings, with in-app help.
See the [Japanese UI and CLI guide](../../docs/PATTERN_DB_EDITOR_GUIDE.md).

```powershell
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --inspect embedded --export-json artifacts/patterns/embedded-view.json
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --add-manual tools/TetrioParity.PatternDb.Generator/examples/manual-tsd.json --base-db empty --output artifacts/patterns/manual.tspdb
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- --inspect artifacts/patterns/manual.tspdb
```

`--base-db` accepts `empty`, `embedded` (default), or a `.tspdb` path. Manual inputs
contain `BoardTopDown` (10 characters per row, top down, `#` occupied / `.` empty),
`Steps` (`T Reverse 6 0`, etc., in actual order), and `Policy` (optional;
`StrictRelevant` by default). The final piece must be T; total depth is 1..7.
Append `park` to an explicitly parked setup and select a sufficient parking policy.
Inputs are at most 64 KiB; unknown fields are rejected. Verification has a 15-second
cancellation limit. Invalid/unreachable/non-spin/intermediate-clear constructions
are rejected. New additions are normalized, deduplicated, and do not claim scope
completeness. Runtime still verifies current board and actual NEXT/HOLD.

Inspection JSON is read-only normalized template data, not the manual-input format.
Keep the input JSON to re-edit the original board/order. Existing output files are
rejected unless `--overwrite` is supplied. Use distinct input/output paths; outputs
must use `.json` for inspection and `.tspdb` for database files.

## Deterministic test pack

The current default embedded DB is the 113-pattern TFDB-expanded pack. The original
30-pattern pack below remains embedded separately for deterministic regression tests.
To reproduce the expanded pack, use `--import-tfdb INPUT.csv --base-db
src/TetrioParity.Search/Patterns/Data/test-patterns-v1.tspdb --output OUTPUT.tspdb
--report REPORT.json`. Use distinct input/output/report paths. See the
[TFDB source, minimization and receipt](../../docs/TFDB_PATTERN_IMPORT.md).
The actual CSV column is `FumenPage01`; the final 10 bits are the Fumen garbage row,
not the playable bottom row. Import proves immediate line-clearing T-spins on the
actual source field, re-proves cell deletion, and deduplicates against minimized
aliases of existing ready-T patterns. It does not invent setup orders.

From the repository root (PowerShell):

```powershell
dotnet run --project tools/TetrioParity.PatternDb.Generator -c Release -- `
  --max-total-pieces 2 --seed-mode smoke --time-ms 30000 `
  --max-states 2000000 --max-ordered 100000 --max-patterns 10000 `
  --window-width 10 --window-height 8 --policy StrictRelevant `
  --source-revision 98c89c1+phase-i-v1 `
  --output artifacts/patterns/reproduced-test-patterns-v1.tspdb `
  --report artifacts/benchmarks/reproduced-test-patterns-v1.json
Get-FileHash artifacts/patterns/reproduced-test-patterns-v1.tspdb -Algorithm SHA256
```

Expected whole-file SHA256:

```text
A7902FC995DE47F9376FF7BDDA39218B949CDA0106AB8F0C9D4A74CBB5777778
```

The source-revision label is deliberately pinned to the phase's input commit plus
generator version, so the command reproduces metadata as well as patterns. The
generator source belongs to the Phase I commit; the label does not claim that the
input commit already contained it. Output/report files are never replaced without
`--overwrite`, and they must be distinct paths. Elapsed time is written only to the
separate JSON report, not the deterministic binary. Byte reproducibility is tested
on the supported .NET 9 runtime; compressed byte identity across future compression
library versions is not promised.

The pack at `src/TetrioParity.Search/Patterns/Data/test-patterns-v1.tspdb` is embedded
under `TetrioParity.Search.Patterns.test-patterns-v1.tspdb`. It is 2,741 bytes, contains
30 templates (28 single-clear, one TSD, one TST), and covers total depth one (6) and
two (24). Its seed SHA256 is
`9ca4b93a05577ebe3287d6779dcf9536877acef8f4d190333fb5459199be0f4d`.
Generation completed 5,233 structural states and 894 exact ordered calls, with 111
verified source constructions and 623 generated goals. The measured final run took
1,184.6747ms with peak estimated retained payload 15,792,696 bytes. These are actual
measurements of this four-seed grammar, not throughput estimates for seven pieces.

## Inputs and finite scope

`--max-total-pieces` accepts 1..7, including terminal T. Select `--clear-counts 1,2,3`,
`--orientations Spawn,Right,Reverse,Left`, a 1..10 by 1..40 local window and
`--policy StrictRelevant|ExactOneParking|HeuristicTwoParking`. Movement currently
supports `--movement tetrio-srs-plus`; spin supports `--spin all-mini-plus|t-spins`.
The codec stores the full built-in movement/spin signature, including spawn and kick
semantics, and runtime indexes by content rather than profile-name identity alone.

`--seed-mode smoke` uses four deterministic real boards. `fixed-wells` adds a finite
enumeration of geometric wells; those wells are hypotheses and can be unreachable.
Only constructions that pass exact verification become patterns. An external
`--boards-json path` may provide an array such as:

```json
[{"Id":"ready-single","BottomRows":["####...###","...#..#..."]}]
```

Seed IDs must be unique, boards cannot already contain full rows, and the input is
bounded to 10,000 seeds. The completed grammar is exactly these explicit seeds ×
setup multisets × distinct no-HOLD orders × selected planned-terminal goals, within
the declared local window and policy. Normalization also identifies reflections.
The runtime rebinds actual HOLD/flow independently. `PatternScopeComplete` says
nothing about arbitrary runtime roots or larger/offline-unselected piece counts.

`--time-ms`, `--max-states`, `--max-ordered`, `--max-patterns` and `--memory-mib` bound
generation. A limit preserves partial output and sets scope completion false.
Heuristic two-parking is always incomplete. Cancellation interrupts the CLI without
claiming that an unfinished file is valid. Estimated retained memory includes seeds,
current plans, structural/parking frontiers, both caches and generated templates;
it is not process RSS. Individual exact verification/catalog atoms can overshoot a
time quantum. The JSON report includes effective options, stop reason, counts,
elapsed time, peak estimate, seed checksum and whole-file checksum.

## Binary schema v1

The 64-byte little-endian container header is:

| Offset | Field |
| --- | --- |
| 0 | ASCII `TPDBv001` (8 bytes) |
| 8 | container version, Int32 = 1 |
| 12 | flags byte: bit 0 = Brotli; 3 reserved zero bytes |
| 16 | uncompressed payload length, Int64 |
| 24 | stored payload length, Int64 |
| 32 | SHA256 of the complete uncompressed payload (32 bytes) |
| 64 | stored payload |

The payload holds schema version, exact finite-scope/seed identity, generation
metadata, completion flag, and sorted templates. Each template contains its
canonical SHA256 PatternId, terminal pose and source rotation witnesses, added/
support/empty bitboards, setup multiset and placements, support-order hints, actual
clear rows, classification/policy/window/floor provenance and the complete rules.
Every string is length-prefixed strict UTF-8; each 10x40 bitboard is seven UInt64
words with the final word restricted to 16 valid bits.

Read/write bounds: default 256MiB payload, at most 64MiB compressed, 100,000 patterns,
4KiB strings, 64 terminal witnesses, six setup placements, 36 dependencies and 128
spin-upgrade rules. Runtime additionally enforces its configured payload/index
allowance. Unknown versions/enums/flags, nonzero reserved or padding bits, invalid
lengths/counts/masks/IDs, checksum mismatch, truncated data, decompression mismatch
and trailing bytes (including bytes after the Brotli terminator) are rejected.
SHA256 is an integrity check, not an authenticity signature; the runtime verifier
does not trust packs even when they have a valid hash.

See [runtime contract and measured ablation](../../docs/TSPIN_PARKING_AND_PATTERN_DB.md).
