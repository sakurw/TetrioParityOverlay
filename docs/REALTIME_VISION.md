# Real-time capture and recognition

## Runtime path

```text
visible TETR.IO client area
  -> BitBlt BGRA32 capture at 60 Hz
       |-> synchronous 10 x 20 sample -> 360-entry board-evidence ring
       `-> capacity-one latest-frame channel (DropOldest)
  -> full-width NEXT-linked or independent-grid board candidates
  -> leftmost valid 10 x 20 board + RGB555 colour classification
  -> latest NEXT validation + causal board-evidence reconciliation
  -> deepest-column/leftmost-tie axis and left/right parity display
```

There is no artificial 100 ms delay or debounce timer. A high-confidence NEXT
shift is emitted from its first captured frame. Ambiguous evidence requires the
next frame, normally about 16.7 ms later at 60 Hz. Stale frames are discarded;
full BGRA images are never queued and replayed after recognition falls behind.
An unchanged, confidently classified NEXT is refreshed every 50 ms. This reuses
the same semantic queue revision, never invents a lock, and does not delay new shifts.

The desktop forwards confident NEXT changes to the decision coordinator on this
recognition thread before dispatching any UI work. Active search is cancelled
without waiting for a board commit, recovery, or the WPF dispatcher. A timestamp
barrier rejects old-queue UI requests and a context check rejects old publications;
unchanged refreshes preserve existing work. The live computation budget is 100 ms
(including immediate-T elapsed time), not a 100 ms capture/display delay. See
[event quality and NEXT search guard](EVENT_QUALITY_AND_NEXT_SEARCH_GUARD.md).

Before they can be dropped, however, their classified 10 x 20 board evidence is
copied into a small chronological ring for legal-placement recovery.

The causal frame timestamp is sampled immediately before `BitBlt`, while a separate
completion timestamp is sampled immediately after it. Hard Drop/HOLD input is attached
only when its source timestamp is not later than capture start. Input arriving during
the copy is therefore deferred to the next frame instead of being assigned to pixels
that may already have been copied. The capture observer sees a borrowed frame before
the latest-only channel and, once layout is known, retains sequence, start/completion
timestamps, 200 cells and confidence, not the full pixel buffer. Both the capture-side ring and temporal raw
history retain at most 360 samples (about six seconds at the production 60 Hz cadence).

This is screen analysis, including when TETR.IO is displaying a replay. There is no
replay-file parser, replay loader, or playback controller; only the board and NEXT
currently visible in the captured client are consumed.

The Windows fallback captures the pixels currently visible in the target client
rectangle. Keep the TETR.IO window restored and do not cover its board/NEXT area.
The capture adapter is isolated so Windows Graphics Capture can replace it
without changing recognition or parity logic.

The tool's own HUD is intentionally capturable. On source initialization it resets
window display affinity to `WDA_NONE`, and uses a stable titled, opaque top-level
window so OBS can select it as a separate Window Capture source. A GDI regression
verifies that the HUD pixels remain visible in display-style capture. Because this
fallback also sees occluding desktop windows, live connection places the HUD outside
the complete target client: first on free space of the same monitor, then another
monitor, and finally outside the virtual desktop. Placement uses native physical pixels
and rechecks the resulting rectangle after mixed-DPI moves. A manually moved HUD must
also remain outside the target client.

Layout location scans the usable client height across the full image width and merges
two fail-closed candidate sources. The first forms five-component vertical NEXT
sequences with compatible scale/spacing, then validates the corresponding board. The
second starts from a continuous board-bottom edge and independently requires a fully
in-frame 1:2 rectangle, both outer edges, at least 8 of 11 vertical grid boundaries,
at least 14 of 21 horizontal grid boundaries, and stronger periodic edges than the
half-cell control samples. It therefore admits a real 10 x 20 field whose NEXT is
absent, occluded, or Unknown, while rejecting a border-only panel. After overlapping
layouts are deduplicated, an observed board+NEXT layout is preferred for the same
field, but the candidate with the smallest screen-space `Board.X` wins across fields.
An isolated NEXT-like colour column without a board frame is still rejected.

The cached layout is revalidated at no more than 20 Hz (about every 50 ms), rather
than by repeating the heavy full-width search on every 60 Hz capture. The first
failed cached NEXT also requests an immediate search. At 4K and above component
discovery samples source pixels adaptively, rents its large work arrays from
`ArrayPool`, and bounds both retained components and sequence-search nodes. Independent
grid validation is likewise limited to the strongest 64 continuous lower-edge seeds
and samples each candidate's grid boundaries at a bounded density. Thus unrelated UI
separators cannot stall the sequential NEXT-before-board path, while a left valid board
that appears later in a same-resolution scene replaces a still-valid right board without
a 12-frame failure wait.

Every materially different geometry advances `LayoutRevision`. Queue acceptance,
capture-side board evidence, and the temporal board tracker all require the same
revision. Evidence sampled concurrently from the prior rectangle is rejected, and a
player switch emits one explicit `HistoryLost` before the new tracker starts at V1,
so the desktop commit gate can reset rather than treating the new board as stale.
In automatic mode Retry clears the cached layout and forces a fresh leftmost decision. Here, "valid
board" means either a board paired with a visible five-slot NEXT column, or a complete
grid-only board that passes the stricter independent lattice proof. A grid-only layout
stores no synthetic NEXT slots: unrelated coloured UI can never be accepted as its
queue.

Layout identity accepts board X/Y refinement up to
`max(2 px, 2.0 * maxCellSize)` and cell-size drift up to
`max(0.75 px, 0.25 * maxCellSize)`. NEXT rectangles do not participate in identity.
A materially distinct leftmost board must also be rediscovered in three consecutive
layout searches before it advances `LayoutRevision`. This lets coherent
NEXT-derived/grid-only refinements refresh sampling rectangles without clearing
queue/CURRENT lineage, rejects transient internal-grid hits, and still switches to a
genuinely separate side-by-side field after bounded confirmation.

Identity tolerance is not a sampling tolerance. A change to any board-rectangle
corner larger than `max(1.5 px, 0.15 * minCellSize)` also requires three consistent
layout searches before cell sampling changes. Alternating one-row detections do
not discard frame evidence. The NEXT-based floor search validates up to 24 edge
candidates against the complete 10 x 20 lattice, so a bright stack edge cannot
outvote a faint, structurally supported floor. Border-only skins retain the
existing edge fallback only when no grid evidence is present; lattice validation is
not a claim of support for all skins. Periodicity alone is insufficient: hidden
rows above the field and a strong footer can produce an equally plausible rectangle
one complete row away. The locator now requires both walls and inner-grid evidence
in the bottom-row band, with the walls and most inner lines ending below the floor.
Connected garbage surfaces may leave only the hole's boundary visible, so the test
does not require all nine internal lines in this final band. If a grid is present
but no candidate passes its floor-termination proof, brightness-only fallback cannot
resurrect a rejected one-row alias.

## Optional manual board calibration

The recognition panel's `盤面を指定` button requests a single future capture and
opens a scaled preview with a 10-column, 20-row selection grid. Drag the inside of
the visible board, excluding hidden rows and including the entire lowest row, then
choose `この範囲で固定`. Mouse coordinates map through the viewbox to source pixels;
invalid bounds and non-1:2 regions beyond a 6% aspect tolerance cannot be confirmed.
Keep other windows off the game board while capturing: this preview uses the same
visible-pixel GDI source as normal recognition.

The selected rectangle is pinned, not a hint to automatic detection. NEXT remains
colour-recognized but must be adjacent to that rectangle at the matching scale;
another player's NEXT cannot replace it. A pin without matching NEXT is still a
board-only layout, with the existing unknown-piece limitations. Automatic mode
continues to choose the leftmost valid field; `自動に戻す` restores that mode.

Confirmation starts a new vision session and clears the old board, CURRENT/HOLD,
and recommendations. A timestamp barrier rejects old board/NEXT/input callbacks.
Retry and same-size reconnect keep the pin during this application process, but
the pin is not saved across application restarts. An image-size mismatch rejects
sampling and invalidates old recommendations until re-selection or return to the
original size. An in-game zoom or layout change at unchanged image dimensions is
not automatically detected: re-select the rectangle or return to automatic mode.

The capture observer still samples normal board evidence every frame. It copies
the full BGRA image only for an explicit preview request, freezes the owned bitmap,
and never retains the capture pool's borrowed buffer. No continuous screenshot
history or new board-colour configuration is introduced.

With no readable NEXT, the board path remains useful but deliberately narrower. Two
stable images can establish an initial locked field, and an explicit `HistoryLost` can
later re-seed only after the existing multi-frame stable consensus. From an already
accepted board, a unique `PlacementCount = 0` structural garbage rise can also commit
without a queue. A placement-bearing difference still needs a known piece/boundary;
the recognizer does not guess one of seven tetrominoes from an arbitrary image delta.
If that lineage cannot be proven it enters finite `HistoryLost` recovery rather than
publishing parity from an unverified placement or clear history.

## Deterministic CURRENT lineage

The application does not publish or consume a current-piece kind from moving
active/ghost pixels. The temporal board path may still enumerate active/ghost
hypotheses, but only to remove transient pixels from the settled-board candidate.

The first NEXT image alone does not identify CURRENT. After an accepted Hard Drop,
the pre-boundary `NEXT[0]` becomes the new CURRENT; a known-empty HOLD performs the
same causal promotion, while a known occupied HOLD swaps with the stored held kind.
A strict one-entry NEXT shift can independently prove the same promotion when an
input callback was late or missed. These transitions consume the old queue prefix and
later require the full NEXT image to match it, so the visible first preview is never
used as an unconditional CURRENT fallback.

When the ordinary four-slot overlap is missing, a unique overlap of at least two
remaining entries can recover the last consumed CURRENT across skipped NEXT
frames, including an overdue refresh after an input-predicted drop. The board
still needs an independent visual commit. Contradictory transitions clear both
the old pose and kind, and rebase the queue so the following shift can recover;
re-seeding a board must never revive that stale CURRENT. Rejected old NEXT frames
also cannot overwrite the desktop queue used for recovery comparisons.

The live desktop now uses `CausalPieceFlowHistory` independently of the legacy pose
tracker. A 384-event journal (trimmed to a checkpoint plus 256 retained events) orders
NEXT captures and Hard Drop/HOLD by source timestamp, with input first on an exact tie.
Ordered events update incrementally; late callbacks replay the bounded journal rather
than consuming NEXT a second time. Only unanimous CURRENT/HOLD facts are published.
Matching input-consumed suffixes take precedence over additional unlogged locks.

Board recovery never erases this independent history. Contradictory NEXT rebases CURRENT
but retains independently known HOLD; a subsequent valid overlap recovers CURRENT.
Player/layout identity changes and Retry bootstrap failures reset unknown state. Retry
starts a new session with known-empty HOLD. Hidden-row loss still blocks board analysis
until Retry, even though it need not erase independent piece identities. Unobserved
startup CURRENT/HOLD is genuinely unknown and is never invented from active pixels.

While NEXT acknowledgement is pending, the internally consumed queue suffix is
valid lineage, not a mismatch with the older full image. A recovery commit also
keeps new piece-flow evidence established after the original recovery boundary,
instead of applying an old reset flag a second time.

### September 2026 regression coverage

- Fifteen skin-colour image scenes: three cell sizes, five terrain heights, faint
  floor and bright stacks; board top/bottom and horizontal alignment are checked.
  The pre-fix locator was displaced by one row in the two-row, 12-pixel scene.
- Alternating one-row layout errors retain sample geometry/evidence; consistent
  resize/player changes still update it after confirmation.
- Twenty-four additional one-row-alias scenes combine three cell sizes, offsets
  in both directions, hidden rows, false footer edges, and garbage holes at the
  left, centre, or right. The old locator chose the false floor one full cell away
  in the 12-pixel reproducer; the corrected locator passes all cases.
- Manual-region tests pin a gridless right board beside an automatic left board,
  match only its NEXT, retain its bottom-row block, reject automatic shifts, keep
  the pin across Retry, reject resized/stale frames, and recover to automatic mode.
- Desktop tests cover preview ownership/cancellation, scaled reverse drag, invalid
  selection rejection, 10 x 20 grid rendering, stale-session invalidation, and the
  resize/re-selection warning. They do not substitute for real mouse/gameplay tests.
- 1,920 logical piece transitions with 100/250 ms event spacing, three movement
  inputs per drop, NEXT observed every one/three placements, missing drop callbacks,
  repeated queue tails, and out-of-order NEXT delivery. This isolates piece-flow
  correctness during board recovery; it is not a wall-clock capture benchmark.
- Desktop recovery during the drop-to-NEXT acknowledgement gap, subsequent board
  commit, and rejection of stale NEXT frames; identity changes still reset flow.

These are automated synthetic regressions motivated by local gameplay logs. They
do not establish an end-to-end recognition rate on a newly captured live session.

## Why the classifier differs from the Zenn Random Forest

The referenced Zenn article crops the centre of each cell, averages RGB, converts
the average to HSV and trains a Random Forest. Its published training table has
394 examples and is strongly class-imbalanced. The article also corrects the
initial hue feature: `sin(hue)` alone aliases different hues, so `cos(hue)` or an
equivalent circular representation is required. It does not publish a held-out
accuracy, confusion matrix or inference-latency result.

This project has a narrower and more useful condition: the active 1024x1024 skin
atlas is known. It therefore learns three robust colour prototypes per tetromino
(dark, base and highlight) directly from `assets/skins/mino_skin.png`, measures
perceptual distance in OKLab, and rejects a sample unless both distance and winner
margin pass. ROI voting tolerates glow, scale and cell-edge contamination. The
runtime single-pixel path uses a 32,768-entry RGB555 lookup table built before
capture starts.

This is not a claim that palette matching is universally better than a Random
Forest. It is the better fit for a fixed known skin because it needs no manually
labelled training set, adapts immediately when a supported atlas is replaced,
has an explicit Unknown result, and is directly testable against the supplied
skin.

Current local evidence:

- all 20 NEXT slots across four sampled reference-video frames were correct;
- the synthetic scale/effect/stride suite passes for all seven pieces;
- mixed colours and background are rejected instead of forced to a piece;
- the Release benchmark exceeds 10,000 12x12 ROI classifications per second;
- the RGB555 lookup exceeds 250 million pixel classifications per second on this
  machine;
- capture-side 10 x 20 sampling is regression-guarded below 8 ms mean, half of the
  60 Hz frame budget;
- a synthetic dropped-full-frame scenario preserves four delayed Hard Drop boundaries
  from compact capture evidence when the fourth placement clears a line.

These figures are development measurements, not a general accuracy guarantee for
other skins or future TETR.IO visual changes.

## Input scope

The low-level Windows hook is deliberately not a general key logger. It emits
only configured `GameAction` values and Down/Up transitions while the exact
selected TETR.IO HWND is foreground. Unknown keys, characters, scan codes and
injected input never leave the native callback. Repeated OS Down messages are removed
until the corresponding physical Up, preventing one held Hard Drop from creating
multiple lock intents. Accepted physical transitions use a FIFO channel; a 50,000-event
stress test retains order and every event.

Held-key DAS/ARR movement happens inside TETR.IO and cannot be reconstructed from
physical Down/Up events alone without adding handling settings. Inputs therefore
create placement hypotheses and Hard Drop boundary hints only; an input prediction
is never published as parity. Hard Drop and HOLD boundaries are delivered to each
frame as an ordered batch and are never collapsed to the latest action. The
authoritative identity is the parent/child visual `BoardRevision`, independent from
NEXT `QueueEpoch`. A Hard Drop boundary also keeps legal placement search running
when a NEXT frame is missed. Ambiguous frames show a pending state, while the visible
settings remain limited to key bindings.

## Visible garbage-rise evidence

Garbage is not predicted from input or attack timing. The board sampler identifies
low-chroma grey cells on the visible 10 x 20 field and suppresses isolated grey noise.
Starting at the bottom edge, a standard structural garbage row is one with exactly nine
`CellKind.Garbage` cells; the remaining cell is its observed hole. Consecutive rows may
have different holes, so neither the hole column nor the number of rows is configured.

For every one-lock hypothesis, reconciliation evaluates this order:

```text
legal placement -> line collapse -> observed garbage rise -> full visible-image score
```

If the raw image has `k` consecutive structural garbage rows at the bottom, the legal
placement competes at every rise count `n = 0..k`. For `n > 0`, its post-clear settled
field is shifted upward, the bottom `n` rows are populated from the observed grey cells,
and the resulting 200 cells are scored against the same frame. A piece-coloured
active/ghost pixel is permitted in the one hole because the other nine grey cells prove
the row structure. The normal and risen candidates share uniqueness and mismatch
thresholds; a garbage-like row alone cannot commit unless the rest of the prior board
shows the corresponding upward shift.

`GarbageRowsAdded` records the proven rise, but it is not another lock. A rise in the
first complete post-lock frame shares the placement transition. A later or split batch is
committed immediately as a structural visual transition with `PlacementCount = 0`; it
advances `BoardRevision` once without consuming the next pending lock. The raw-history
path performs the combined match one lock at a time, so distinct rise counts and hole
positions can be recovered when compact intermediate evidence is available.

The proof boundary is deliberately the visible 20 rows. If a unique candidate would push
any confirmed occupied cell above row 20, the tracker emits
`history-lost-hidden-rows` once and remains latched until Retry/reset; it never resumes
from a stable but cropped 20-row image. Non-standard garbage rows, non-bottom insertions,
and non-unique matches also fail closed. No hidden cell is inferred from grey pixels.

Garbage updates the confirmed board used by parity, but it does not change axis policy.
There is no garbage-hole-specific selector yet: the axis remains the deepest surface
column, choosing the leftmost on equal depth.

## Confirmed-board parity derivation

The temporal tracker keeps chronological placement and line-clear evidence to prove the
settled board. That board-synchronization history is not parity reference-row history.
For every authoritative board, parity geometry is recalculated in this order:

```text
axis = column with the lowest surface; leftmost on equal depth
referenceRow =
    highest y from board.Height - 1 down to 0
    where occupied(axis - 1, y) and occupied(axis + 1, y)
```

The reference is unresolved when the axis is column `0` or `W - 1`, or when no
common occupied row exists. This is represented explicitly rather than falling back to
row zero. The confirmed axis remains displayable, while LEFT/RIGHT type and the
main-only reference-row field remain unavailable.

A live mid-game attachment can publish parity immediately after visual consensus when
the neighbour-pair scan resolves. It does not replay old clears. A known-empty Retry V1
also has no matching pair and therefore no reference row or parity, although its
confirmed axis is available. Retry still starts a separate freshness/input-readiness
gate for accepting later input and pixels.

A Retry readiness frame must have colour confidence `>= 0.70` and represent one of:
an actually empty field, one legal tetromino touching the spawn band, or a disjoint
active/ghost pair of one kind with the same orientation and the same X origin. A
non-empty candidate must also differ from the retained pre-Retry 10 x 20 visible-cell
fingerprint. Readiness opens only after two consecutive qualifying frames with strictly
increasing capture-start timestamps. Processing the same timestamp again cannot
increment the count, and a non-qualifying newer frame resets it.

A Hard Drop or HOLD received before that gate opens is quarantined as tentative, not
enqueued as a normal visual boundary. The callback may have occurred while Retry
animation still ignored input, so the input alone never fabricates a lock. It is promoted
only when a `>= 0.70` post-input frame is not a readiness shape, contains plausible fresh
first-placement pixels (no garbage, 4 to 12 occupied cells, and at least four cells novel
against the pre-Retry fingerprint), and includes a tentative Hard Drop no later than the
frame. The temporal tracker must still prove the legal placement from empty V1.

If neither readiness nor that first-placement proof is available, the recognizer refuses
to adopt the old fingerprint. After at least four distinct post-input frames and at least
50 ms from the rejected input, it emits `HistoryLost` and leaves the known-empty lineage
for visual rebootstrap. Raw-frame stability is deliberately not a watchdog condition, so
a moving active/ghost rendering cannot extend Retry bootstrap indefinitely.

Each accepted input is assigned only to a frame whose conservative capture-start
timestamp is at or after the input timestamp; there is no future-side 50 ms look-ahead.
Queue-first evidence is provisional for one capture frame and remains in a short
tombstone journal, allowing a delayed Hard Drop or HOLD to merge exactly once. Occupied
HOLD is tracked as hold-slot state and cannot consume a later lock shift. When repeated
NEXT values permit several shift distances, the tracker subtracts Hard Drop and known-
empty HOLD consumption, combines the remaining hypotheses across queue revisions, and
includes already-pending locks in the allowed total. It commits only a placement count
and piece sequence uniquely supported by the board pixels. Every hypothesized placement
retains its queue-revision observation timestamp, so a delayed input targets only its
causal segment. A proven prefix can commit without deleting the remaining segments.
Both the capture-side
evidence queue and temporal raw history retain at most 360 board samples.

For each reconciliation pass, the tracker first replays those chronological raw samples
one legal edge at a time. Only when no intermediate image proves the edge does it search
the current/stable image for up to three legal placements under a global 8,192-candidate
budget. History replay and legal search share a 35 ms wall-clock deadline for that pass.
Time or candidate-budget exhaustion fails closed; no truncated competitor set is used
as proof of uniqueness. A four-or-more-placement hypothesis cannot be selected as a
shallower candidate merely because four rendered cells look like an active piece. A
shallow exact match also remains uncommitted when an unsearched `depth + 5k` hypothesis
could reach the same occupied-cell count after `2k` line clears. A multi-placement span
containing any line clear is committed only through chronological
intermediate evidence, one edge at a time; without that ordered proof it also fails
closed because the result contract cannot safely collapse several clear events.

An unresolved fail-closed state is finite. With at most three pending placements,
rebootstrap requires eight failed processed frames and a minimum 50 ms evidence window;
when more than three placements are pending, the frame requirement is two but the 50 ms
minimum remains. The tracker then emits `HistoryLost` instead of remaining permanently
pending. Each frame enumerates the exact active/ghost normalization plus every bounded
collapsed four-cell locked-board hypothesis described above. A `StableConsensus` seed
requires one locked-field hypothesis to remain across three chronological frames;
different candidates are never combined, and a collapsed CURRENT additionally needs
motion proof unless the whole-empty-row support invariant independently proves
the separated active/ghost pixels. A queue/input causal change resets that consensus count.

Desktop clears the commit gate on `HistoryLost`. During visual rebootstrap the main UI
shows `盤面確定待ち` and no axis, reference row, or parity. Once a board has been
reseeded, the axis and downward-TSD reference two rows above the highest common
adjacent-neighbour row are recalculated from that seed. A resolved reference publishes
LEFT/RIGHT parity immediately. An edge axis, no common occupied neighbour row, or an
out-of-bounds two-row offset instead shows `盤面確定 / 基準段なし`: LEFT/RIGHT
type and the main-only reference-row field are `—`, while the reseeded-board axis is
shown. Each later confirmed board repeats the same calculation; a line clear has no
special reference-row transition.

An ordinary `HistoryLost` observation carries the previous accepted board while its raw
recovery candidate is still unproven. Comparing those cells with the deterministic board
would be a self-comparison: it cannot validate terrain. The independent NEXT/input journal
does not use this comparison and survives the board gap. Search resumes only after a real
visual commit whose source time acknowledges the most recent lock. A `NoChange` frame's
refreshed observation clock cannot acknowledge that lock against the previous board.

During visual rebootstrap, a known CURRENT colour may prune impossible other-colour
active/ghost hypotheses only when visible fragments above a wholly empty row match it.
This resolves stationary fragmented-current scenes with unrelated fixed tetrominoes.
The hint is never used to acquire CURRENT; it only helps remove transient hypotheses.
It must match session/layout and cannot cross a future timestamp. A grounded same-colour
ambiguity still requires independent motion/evidence; waiting alone cannot prove it locked.

NEXT freshness is source-specific. Late frames inside the journal may refine causal
history but cannot roll back the visible NEXT strip. Retry rejects earlier sessions and
checkpoint-expired evidence is ignored. Move/Rotate never participates in kind tracking.
An unknown initial HOLD branches into empty/occupied interpretations until NEXT and
subsequent inputs disambiguate them; it is not blindly treated as an empty slot.

The desktop commit gate has a second finite-loss guard for callback ordering. A legal
observation whose parent `BoardRevision` is still missing is buffered so a normal
out-of-order `V3 -> V2` delivery can drain in order. If four legal gap observations
arrive without that parent, the gate emits and latches `HistoryLost`, clears pending and
buffered lineage, and stops accepting lock generations until reset. Desktop then seeds
the latest legal board as a new initial visual revision and deliberately discards that
observation's unprovable clear metadata. Parity availability is determined solely from
the newly confirmed board's downward-TSD `d + 2` reference.

## Whole-row support guard and stationary recovery

An occupied row in a settled board requires at least one occupied cell in the
row immediately below it (except the floor). Pixels above a completely empty
row are removed from an unconfirmed history candidate. Against an already
accepted board this shortcut is allowed only when every accepted cell still
matches, no accepted cell would be removed, and every extra is above the gap.
A missing confirmed support row therefore cannot be hidden as CURRENT cleanup.

An exact active/ghost pairing whose upper pose is proven transient by this row
invariant can rebootstrap after three chronological consensus frames without
waiting for a soft drop or rotation. A stationary active==ghost ambiguity with
no empty row remains unproven. Public CURRENT still comes from causal NEXT/HOLD
tracking, not from the transient pixels used for subtraction.

Regression cases and search/UI changes are recorded in
[the 2026-09-05 improvement notes](LIVE_RECOGNITION_SEARCH_FIXES.md).

## Use restriction

TETR.IO's current Community Rules prohibit third-party assistance tools that give
an advantage. A 100 ms delay would neither make an assistance overlay compliant
nor preserve the requested recognition cadence. The real-time implementation is
therefore guarded and documented for permitted solo, replay and development use;
do not use it during competitive or multiplayer play.

## Sources

- <https://zenn.dev/csdotnet/articles/d4eab84d12b70f>
- <https://learn.microsoft.com/en-us/dotnet/core/extensions/channels>
- <https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-bitblt>
- <https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity>
- <https://note.com/ababc_note/n/n61fe741ecc9d>
- <https://note.com/ogonek_macron/n/n46e7a56372a3>
- <https://note.com/ogonek_macron/n/n16cb392cd1ab>
- <https://tetr.io/about/rules/>
