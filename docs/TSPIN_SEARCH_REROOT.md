# Authoritative T-spin search reroot

Phase E transfers verified continuation geometry only after a committed, single,
no-clear lock. Movement/ghost observations never authorize reroot. The NEXT recognition
thread still cancels active work immediately and prevents stale publication, but the
default coordinator retains the old session as `PendingReroot` until the board boundary
arrives. Only one retained root exists. Explicit recovery/reset invalidation discards it.

The coordinator requires the same visual session and the exact next visual revision:
`old revision == ParentBoardRevision`, `BoardRevision == ParentBoardRevision + 1`, and
the submitted revision equals that committed revision. The lock must postdate the old
root. A pending boundary expires after five seconds. The first invalidation timestamp
is captured synchronously and carried through the latest-only queue, so coalescing or
delayed processing cannot extend the deadline. The input Hard Drop `Generation` is
diagnostic; it is not assumed to equal visual revisions or NEXT epochs. Visual-only
recovery may have input generation zero. The authoritative generation boundary is the
visual session plus parent/child revision pair.

`VerifiedPlanTrie` inserts every published exact gameplay path and indexes all its setup
prefixes by full state: all 40 board rows, original immutable known NEXT plus consumed
index, CURRENT, held piece/knowledge/availability, full movement/spin semantics, objective,
scope and construction policy. Equal states share a DAG node. A terminal clear is stored
as a suffix, never as a setup child. Unique retained paths are conservatively charged at
64 KiB each, in addition to node/edge overhead and the candidate pool. Session resource
ceilings include that estimate; it is not a measured working set.

Matching rejects unknown CURRENT/HOLD/hidden evidence, non-authoritative or low-confidence
boundaries, extra garbage, intermediate clears, multiple placements, non-four-cell or
contradictory geometry, changed rules/scope, and any before/after-board difference.
The exact HOLD action is replayed against the original queue. If no explicit action was
provided, **exactly one** action must fit the actual piece and every observed flow fact.
Equal CURRENT/HOLD ambiguity is rejected. Every old unconsumed NEXT cell must match;
newly observed pieces may append to that entire prefix but may not replace or truncate it.
This is knowledge refinement, not guessing an unknown queue suffix.

An exact root edge is preferred. A full-state index hit can also transfer continuations,
for example when a non-T rotation alias has the same cells/child state but differs from
the stored representative pose. It cannot bypass the physical, rule or flow checks.
Immediate known-held T / empty-HOLD-to-known-T proofs remain available with unknown
CURRENT, but produce no child state and cannot authorize reroot.

The successor renumbers turns, rebuilds the remaining exact piece-flow binding and
construction envelope, and checks the suffix through the existing ordered verifier.
This preserves non-T pose multiplicities and strict removal relevance instead of
copying old prefix counts. Only the identical terminal-before-board, actual clear rows
and terminal-after-board qualify as reused terminal evidence. Direct parity, holes,
remaining total pieces, first move and candidate aggregation are recomputed. Same-board
reachability entries can be reused under their full keys. Old structural frontiers and
root-dependent dead/unreachable memos never transfer to a different root. Consequently
`ReusedStructuralStates` is currently zero; no unmeasured structural reuse is claimed.

On mismatch, a fresh session starts. Immutable exact-key reachability entries may remain
in the bounded LRU, but changed-board negative answers cannot hit. Reuse status, attempts,
exact-edge/transposition successes, suffix checks and accepted reused suffix counts are
exposed separately from coverage. No reuse status is a best/Top-5 certificate.

Verification covers real L-to-held-T and O-roof-to-T paths, all HOLD forms, ambiguous
same-piece HOLD, exact aliases, queue refinement/conflict/truncation, hidden cells,
profiles, scope and confidence. Reroot and fresh N2 sessions have identical first moves,
ranks and represented path counts. Same-board reroot saves fresh BFS work. Cancellation
retains verified proofs. Default-coordinator tests cover NEXT-before-lock, revision/session
mismatch, missing boundary, low confidence and fake-clock expiry; desktop tests reject
seed/clear/garbage/ambiguous/hidden-unknown commit inputs.

## Phase K transition measurements

The real L-to-held-T fixture matched an exact child in all three measured runs;
the hidden-row mismatch rejected transfer in all three runs. All six first-result
first-move/rank sets matched a fresh search. Successful transfer required zero
additional BFS misses versus one fresh miss, with median first publication
0.73ms versus 1.81ms. Parent preparation is recorded separately and is not
included in these transition timings. Suffix rebinding still performs exact
ordered work, so not every counter is lower.

`Reuse.ReusedStructuralStates` remains zero. The final benchmark calls newly
performed child work `ReusedSessionNewStructuralStates` and
`ReusedSessionNewOrderedCalls`, avoiding confusion with transferred frontier state.
Raw data, full-state mismatch controls and reproduction commands are in the
[final benchmark report](TSPIN_ANYTIME_FINAL_BENCHMARKS.md).
