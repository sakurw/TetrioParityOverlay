# Parity specification v4

## Scope and coordinates

This specification defines the value displayed for the physical left roof,
physical right roof, and axis column.

- Board width `W = 10`
- Internal height `H = 40`
- `x = 0..9`: left to right
- `y = 0..39`: floor to top
- Displayed column number: `x + 1`
- `occupied(x,y)`: a locked mino or garbage cell
- Active and ghost pieces are excluded from the authoritative parity board

The live pipeline predicts active-piece motion from input, but parity is recounted
from the confirmed settled-board snapshot.

## Axis selection: deepest surface, leftmost tie

For every column:

```text
height[x] = 0                                  if column x is empty
height[x] = max(y where occupied(x,y)) + 1     otherwise

axis = arg min over x of (height[x], x)
```

In words, choose the column with the lowest surface; if several columns have the
same surface height, choose the leftmost one. The UI displays `axis + 1`.

This policy is named `deepest-surface-leftmost-v1`. An internal cavity below a
column's skyline does not lower `height[x]`, so this is not yet a garbage-hole
selector. Standard garbage rises already update the confirmed board; `IAxisSelector`
remains replaceable for a future lower-hole-specific axis policy.

The axis is recalculated from the current confirmed board after every observation.
It is not historical state.

## Reference row: first row above a pending downward TSD

The reference row is derived again from each current confirmed board. It is not
carried from an earlier placement or reconstructed from line-clear history.
This version targets the pre-lock terrain for a standard downward, single-column
TSD. TSTs, special overhangs, floating T-spins, and lower-hole selection are out
of scope.

After selecting `axis`, an interior axis has two adjacent columns:

```text
leftNeighbour  = axis - 1
rightNeighbour = axis + 1
```

Scan rows from the top of the internal board toward the floor and select the
first row where both adjacent cells are occupied. Call that detected row `d`:

```text
d = max(y | occupied(axis - 1, y) and occupied(axis + 1, y))
r = d + 2
```

Operationally, the scan order is `y = H - 1, H - 2, ..., 0`; for the standard
board this is `39 -> 0`. In the supported pre-lock downward-TSD geometry, `d` is
the lower clear row where the T stem will fill the axis cell. Row `d + 1` is the
upper clear row where the T bar will fill three cells. Both TSD rows are excluded,
so parity starts at `r = d + 2`. Only the UI converts `r` to the one-based
displayed row number `r + 1`.

The reference row is unresolved when either condition holds:

- `axis` is an edge column (`0` or `W - 1`), so two in-board neighbours do not
  exist;
- no row contains occupied cells in both adjacent columns;
- the highest detected row has `d + 2 >= H`, so the TSD-above reference would
  lie outside the internal board.

An unresolved reference is a normal board state, not an error and not row zero.
The UI continues to display the confirmed-board axis, but withholds the physical
LEFT/RIGHT parity types and displays no reference-row value. The implementation
must represent this state explicitly; it must not use `0` or `-1` as a sentinel.

This rule applies equally to live, recovered, static, and mock confirmed boards.
A known-empty game start or Retry has no matching neighbour pair, so its reference
row and parity are unresolved until a later confirmed board satisfies the rule.

Line-clear rows remain important evidence for proving the chronological settled
board transition. They do not move or establish the parity reference row in this
restricted pre-TSD model. After a clear, the reference is selected from the
confirmed post-collapse board by the same `d + 2` rule.

## Side domains and checkerboard weights

The axis column itself is not counted. Only occupied cells at or above the
reference row are counted.

```text
left domain  L = {(x,y) | 0 <= x < axis, r <= y < H}
right domain R = {(x,y) | axis < x < W, r <= y < H}
```

At row `r`, the outside playfield cell on each physical side is assigned the
positive/sky colour. For occupied cells:

```text
left, x < axis:
  weight(x,y) = +1 if (x + y - r) is even
                -1 otherwise

right, x > axis:
  weight(x,y) = +1 if ((W - 1 - x) + y - r) is even
                -1 otherwise
```

The right formula measures horizontal distance from the physical right edge. It
is deliberately not the left formula continued across the excluded axis.

For each side:

```text
skyCount    = count of occupied cells whose weight is +1
yellowCount = count of occupied cells whose weight is -1
delta       = skyCount - yellowCount
residue     = ((delta % 4) + 4) % 4

0 -> alpha (α)
1 -> beta  (β)
2 -> gamma (γ)
3 -> delta (δ)
```

The double modulo normalizes negative language-level remainders into `0..3`.
Both `delta` and `residue` are retained internally: for example, `delta = 0` and
`delta = 4` both display `α` but have different raw imbalance.

## Physical display and canonical order

The overlay labels the actual regions as `LEFT` and `RIGHT`. Literature may write
a two-letter state in even-width-side then odd-width-side order; that canonical
order is not always physical left-to-right.

For zero-based axis `c` on a 10-column board:

```text
left width  = c
right width = 9 - c
```

- If `c` is even, LEFT is the even-width side and RIGHT is the odd-width side.
- If `c` is odd, RIGHT is the even-width side and LEFT is the odd-width side.

The UI can display both the physical labels and the canonical even→odd state, but
must never swap the physical roof labels.

## Why the board is recounted

At most 400 cells are scanned for the parity recount, and the reference-row scan
adds at most 40 pair checks. After each confirmed lock, clear, or visual
resynchronization, deriving the axis, reference row, and residues from the current
board is inexpensive and avoids drift from accumulated transition mistakes. No
parity reference-row history is retained.

A transition-only implementation would have to carry hidden parity state for axis
moves, odd clears, and donations. Direct derivation also lets the image recognizer
repair settled-cell errors without replaying the entire input history.

## Mid-game initialization and history loss

Board synchronization still requires chronological evidence so active/ghost pixels,
missed placements, and line clears are not accepted as a settled board. That visual
lineage is separate from parity derivation.

Once a mid-game board or a post-`HistoryLost` board has become authoritative, the
axis and reference row are calculated from that board alone. A matching neighbour
pair whose `d + 2` remains in bounds makes LEFT/RIGHT parity available immediately;
it does not wait for a later line clear. If the authoritative board has an edge
axis, no matching pair, or an out-of-bounds `d + 2`, only the axis is available
until a later confirmed board resolves the reference.

## Worked axis tie example

Suppose the lowest surface height is `3` in columns `x = 2, 5, 8`. Lexicographic
minimization of `(height[x], x)` selects `x = 2`, so the overlay displays
`軸 3 列目`. Columns `0..1` form physical LEFT, columns `3..9` form physical
RIGHT, and column `2` is excluded from both counts.

## Sources

- [パリティ追跡理論 入門 — ABABC](https://note.com/ababc_note/n/n61fe741ecc9d)
- [塗り方の定義とライン消去の扱い — Ogonek:Macron](https://note.com/ogonek_macron/n/n46e7a56372a3)
- [扱いたい操作とアフィン変換 — Ogonek:Macron](https://note.com/ogonek_macron/n/n16cb392cd1ab)
