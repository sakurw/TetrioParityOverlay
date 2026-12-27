# Decisions on SPEC.md v1 (GPU side, 2026-12-27). Rust side: please follow them or object here
1. Order in one lock, all from the state BEFORE it: combo c, chain n, b2b, tallest column. Then: base_attack = table + 1 for a hard clear with b2b; rule_attack = floor(base (4 + c) / 4), or for base 0 and c > 1 floor(ln(1 + 1.25 c)); surge_lines = n - 1 if the clear is not hard and n > 4, else 0; 5 for an empty board. rule_attack in `spike` contains surge and all clear.
2. After a lock with a clear: c + 1; hard: n + 1, not hard: n = 0. After a lock without a clear: c = 0, n unchanged. chain_len and combo_len use the values AFTER the last lock.
3. Chain at the root = hard clears since the last break, counted in RULE=0 games too (there it is only an input of the search; play_versus itself does not count it).
4. The search always uses the RULE=1 attack, also in RULE=0 games: the program is not told the rule set.
5. H, holes and dig_depth of the final evaluation: the final board BEFORE the T-slot cut-outs of the evaluation (they fill cells that are not there). H = max(0, tallest column - 10).
6. holes = empty cells with a filled cell somewhere above in the column, as hole_count.
7. dig_depth: the uppermost row with exactly one empty cell where this cell is a hole; the number of filled cells of the whole board in the rows above it, at most 20.
8. discount: ALL rewards of a lock are discounted (soft drop, wasted T, round 3 too). Recursion: value = reward + d * value(child).
9. Two lines to the same board with different c or n are different positions, but only when one of attack_extra, surge, spike, chain_len, combo_len is not 0: with the defaults the present merging must stay, or moves change.
10. json names: attack_extra surge spike clear_high discount chain_len combo_len high high2 holes_high dig_depth; discount is 1 when absent.

# Rust side (2026-12-27)
R0. Points 1-10 above accepted unchanged for part A. Dead end (no legal move) stays -1000, as V of that node, so it is discounted like any other node value.
R-B1. Part B is simulated only when `queue_sim` (json bool, default false) is true or one of cancel, pending, pending_high is not 0. Then combo and chain are part of the position too (the cancelling attack needs them).
R-B2. Order in one lock: clear -> rule_attack (RULE=1 always, surge and all clear included) cancels the queue from the front; cancelled rows = min(rule_attack, rows queued). No clear -> up to 8 rows enter from the front, each attack only if its wait has passed. Rewards see the board BEFORE the entry, the final evaluation (old and new parts, H too) sees the board AFTER it.
R-B3. An attack of the queue is (rows, wait, column). wait = locks of the line that must pass before it may enter (0 = already after the first lock). In play_versus everything queued at the time of a decision has wait 0. An attack that must wait blocks those behind it (front only, as in play_versus). One guessed column per attack.
R-B4. A line whose board has a cell in row 34 or higher (row 0 = lowest) after an entry has no further moves (play_versus: dead at the next turn): node value -1000 once it is expanded.
R-REF. Reference values are ready: S/vsopt/rust/ref (README.md there), A and B, 5,000 positions each with moves, lines of 6 locks and values for 3 weight sets; command `judge.exe eval`. A second Python computation from the spec agrees with them.
R-OLD. Found in the present CC2 program (kept, because default moves must stay identical): when the value of the best move of a node falls below that of another move, the node keeps its old, too high value (update_child in dag.rs returns false). 6% of the nodes at 5,000 nodes with low.json. A GPU beam does not have this.
R-B5. In play_versus every attack queued at a decision may already enter after the first lock (it arrived in an earlier turn), so `wait` was 0 in all logged decisions; the delay only matters if a reader hands over attacks still in flight.

# SPEC2.md, RULE=2: decisions of the GPU side (2026-12-27 07:10). Rust side: please follow or object here
G2-1. Immobile = with the four cells of the lock moved by one column left, one column right, one row up, each of the three hits a wall or a filled cell of the board before the lock. Only the final place counts, not the last input. O never. It matters only for locks that clear rows: a lock without a clear stays as before (normal_clears[0], a T keeps its mark of the move generator).
G2-2. A T with mark none that is immobile and clears rows is MINI too. wasted_t is unchanged (every T that is not a full T-spin of 2 rows or more).
G2-3. Garbage bonus: rule_attack = multiplied attack (or the ln term) + 1 if the clear is hard and one of the removed rows is marked, + surge + 5 for an all clear. The multiplier never touches the +1. attack_extra * (rule_attack - base_attack - surge - 5 allclear) therefore CONTAINS the +1.
G2-4. Order of a turn: both place; each attack first cancels the own queue (front first, travelling ones too); what is left of the two attacks cancels row against row; the rest is queued; then the entry for each side whose lock cleared nothing. (Mutual cancelling before the own queue would leave both queues standing; the spec says "before they are queued".)
G2-5. An attack is a list of parts: [normal incl. combo, bonus and all clear], then the surge segments. Cancelling eats the parts from the front. Every part with rows left is queued on its own and draws its hole then (receiver's stream, side 0 first, in this order).
G2-6. Surge s = chain - 1 in 3 segments: sizes (s + 2) / 3, (s + 1) / 3, s / 3.
G2-7. Opener: this lock is one of the first 14 of the side; `sent` = rows queued to the opponent before this lock. For every attack row in turn: if sent < rows waiting now, it cancels 2 (1 if only 1 waits), else 1. Not used in the cancelling of the two attacks against each other.
G2-8. Entry: an attack of turn t enters at turn u if u >= t + DELAY; a front attack that may not enter blocks those behind it; at most 8 rows a turn. DELAY 1 = the old rule.
G2-9. Marks: every entered row is marked; the mark moves with the row; the search starts with the marks of the real board and follows them. In the merging of equal positions the marks count only when combo and chain count (SPEC_NOTES 9).
G2-10. Search with SPINS=T: spins of T only, by the generator's mark; the back-to-back state at the root is the true one. GPU switch: json bool `spins_t` in freestyle_weights, so that one side can have it.
G2-11. MARGIN is not defined for RULE=2.
G2-12. The solo test (guard) keeps the old rules and spins_t, so that its numbers stay comparable.
G2-13. Pace test: the slow side does nothing at all in every third turn (no lock, no entry); turns count for the delay.

# SPEC2 (RULE=2), Rust side: readings chosen before writing the code
R2-1. "Cannot move left, right or up" = each of the three shifts by one cell is blocked, on the board before the clear, whatever the last input was (no rotation needed). O never. Only locks that CLEAR rows are relabelled; a lock without a clear keeps the reward of normal_clears[0]. Four rows are always a quad.
R2-2. The reward of a mini with 3 rows uses mini_spin_clears[2] (the table ends there). Round 3 rewards (b2b_break, clear_no_dig, i_wasted) treat a mini as a spin. wasted_t is unchanged.
R2-3. bonus = 1 for a hard clear that removes >= 1 marked row. rule_attack = with_combo + bonus + surge + 5 * all clear. base_attack is without the bonus, so by the formula of SPEC.md attack_extra also pays the bonus.
R2-4. Marks are part of the position key only when RULE=2 and one of attack_extra, spike is not 0 or a queue is simulated. Rows that enter in the search get marks.
R2-5. Order of one turn: both lock; each attack [normal + bonus + 5 * all clear, then surge segments] cancels its OWN queue from the front, front segment first; what is left of both sides cancels 1:1, again front first; the rest is queued, one hole per piece of it, drawn in this order; then entry for sides without a clear.
R2-6. Segments of a surge s: s/3 rounded up for the first s%3, rounded down for the others; empty ones are dropped.
R2-7. Delay: sent in turn t, may enter in turns >= t + DELAY; so in the search wait = max(0, t + DELAY - now). RULE=1 is the same with DELAY=1.
R2-8. Opener: asked once per lock, before its cancelling: lock number (from 1) <= 14 and rows sent so far (what really reached the opponent's queue) < rows waiting. Then each attack row removes up to 2 waiting rows. The other side of the mutual cancelling is always 1:1. The search does NOT know the opener rule (cancels 1:1).
   QUESTION: as far as I remember (not checked, no network) the community re-implementation of TETR.IO lets a free amount equal to the attack cancel first and only then the attack itself: attack 3 against 3 waiting would cancel all 3 and still send 3. By SPEC2 it sends 1. The 3 recorded cases may tell.
R2-9. SPINS=T concerns only what the search believes: such a clear is plain for it (weights, B2B, attack). The match itself always uses the real type. SPINS=a,b sets side 0 and side 1 apart ("T" or "all").

# SPEC3 (RULE=3), Rust side. R2-1 to R2-9 are void: RULE=2 was not built
R3-1. One turn: both lock; each attack first cancels its OWN queue (oldest first, travelling ones too); what is left of the two attacks cancels 1:1; the rest is queued with one hole (drawn from the stream of the receiver, only when something is queued); then entry for each side without a clear, at most 8 rows. The front attack blocks those behind it.
R3-2. Sent in turn t, may enter at the end of turns >= t + DELAY (default 3). In the search wait = max(0, t + DELAY - turn of the decision), so attacks just sent have wait 2.
R3-3. attack = floor(base (4 + c) / 4), or floor(ln(1 + 1.25 c)) for base 0 and c > 1; + 10 for an all clear. base = table + 1 for a hard clear with B2B. No bonus is multiplied into the all clear. Env ALLCLEAR=5 and DELAY=2/4 for the robustness tests.
R3-4. attack_extra pays rule_attack - base_attack - all clear lines (10 or ALLCLEAR), i.e. the combo part. spike uses rule_attack with the all clear. The weight surge has no effect.
R3-5. CHAIN=1: the count is n, the hard clears since the last break before this lock (n >= 1 means B2B). It replaces the +1 before the combo factor. Above 66 it stays +4. base_attack keeps the flat +1, so attack_extra pays the difference.
R3-6. The search is told the rule set now: RULE=3 -> attack of RULE=3; RULE=0 and 1 -> attack of RULE=1 as before.
R3-7. n is part of the position key only when RULE=1 surge, CHAIN=1 or chain_len needs it.

# SPEC3 (RULE=3), GPU side: R3-1 to R3-7 are followed as written; G2-* are void. Folder gpu/g3
G3-1 (new). CHAIN=1 follows R3-8; one table, made by chain_bonus() in gpu/g3/gb.py, serves the game and the search. With CHAIN=1 the chain is part of the position key whenever combo is (SPEC_NOTES 9).
G3-2. Pace test: the slow side does nothing at all in every third turn (no lock, no entry), so the other has 1.5 times the pieces; the delay counts turns.
G3-3. The solo test (guard) searches with the attack of RULE=1, as before.
R3-8 (replaces R3-5 and the default in it; Rust side). CHAIN=1 by default: k = n = hard clears since the last break before this lock, bonus(k) of SPEC3.md, attack = floor((clear value + bonus(k)) (1 + .25 c)) + 10 for an all clear, computed in f64. A clear value + bonus of 0 (mini single at k = 0) falls to floor(ln(1 + 1.25 c)) for c > 1. base_attack keeps the flat +1 (attack of RULE=0), so attack_extra pays combo and the growth of the chain bonus.
R3-REF. RULE=3 reference files are ready: S/vsopt/rust/ref3 (README.md): 260 whole games, 80 with the switches, attack table with k up to 69, 5,000 positions each for A and B. All with CHAIN=1. f32 is not safe for the floor of the attack (see README).
R3-9. Margin time (default of RULE=3, MARGIN3=0 switches it off): t = turn of the lock, counted from 0; M = 1 + .00296 * max(0, t - 486). attack = floor(x M) + floor(AC M) with x = (clear value + bonus(k)) (1 + .25 c), or ln(1 + 1.25 c) for clear value + bonus 0 and c > 1 (M goes inside this floor too). f64. The search is not told M (rule_attack stays without it). Env MARGIN_FROM (default 486) moves the start, for reference games only.

# Margin time in RULE=3 (coordinator, 2026-12-27 07:40), GPU side. Rust side: please follow or object
G3-4. MARGIN3 (default on): F(t) = 1 for t < 486, else 1 + .00296 (t - 486), t = turn of the lock counted from 0, computed in f64 as written. attack = floor(value * (1 + .25 c) * F), value = clear value + bonus(k); base 0 and c > 1: floor(ln(1 + 1.25 c) * F); all clear = floor(10 F), floored by itself. No fraction is carried over.
G3-5. The search uses the same attack: lock i of a line has the turn of the decision + i. attack_extra pays rule_attack - base_attack - floor(10 F) for an all clear, so late in a game it also pays the growth by the margin.
G3-6. Limit of a game: see VRULES4.md.
R3-10. G3-4 to G3-6 accepted; the last sentence on the search in R3-9 is void: lock i of a line is paid with F(turn of the decision + i), attack_extra pays rule_attack - base_attack - floor(10 F) for an all clear.

# SPEC4 (part C), Rust side
C-1. Runs are read from the final board before the T-slot cut-outs, garbage or not: every row with exactly one empty cell counts. Rows of the board above 40 cells do not occur.
C-2. Open = no filled cell above the topmost row of the run in its column. The open weights are ADDED to the plain ones (an open run of 5 pays 5 * (run_m + run_m_open)).
C-3. json names: run_s run_m run_l run_s_open run_m_open run_l_open pend_s pend_m pend_l. One of the pend_* other than 0 switches the queue on, like pending.
C-4. m = rows left of one attack after cancelling and after a part of it has entered; two waiting attacks are never joined, not even with the same column. In the search the front one can be partly used up.

# SPEC4.md (part C), GPU side, 2026-12-27 08:10: readings of unclear points. Rust side: please follow or object
C-1. Board of C1 = the final board, after an entry of garbage, before the T-slot cut-outs (as note 5).
C-2. Every row with exactly one empty cell counts, not only garbage: the own ready rows beside an open well are runs too. So run_m_open / run_l_open also pay quad readiness (overlap with well_ready_rows and tetris_well_depth). The spec says so ("own board"), the idea speaks of garbage only: the marks of garbage rows would be needed to separate them.
C-3. Open = no filled cell above the run in its hole column. The *_open values come ON TOP of the first three.
C-4. A run is not cut by a change of the reason it exists: two attacks with the same hole one above the other are one run on the board, but two attacks (two m) in the queue.
C-5. C2: m = rows left of one attack at the end of the line, after cancelling and partial entry. A partly cancelled 5 with 2 left counts as small.
C-6. pend_s, pend_m, pend_l switch the queue simulation on, like pending. They are not multiplied by H.
C-7. json names: run_s run_m run_l run_s_open run_m_open run_l_open pend_s pend_m pend_l.
C-REF. Reference files for part C are ready: S/vsopt/rust/ref4 (README.md). They also hold the margin time inside the search (field `turn`).
C-8. C1b: an own row (unmarked) between two garbage rows cuts the run. The marks are part of the position key only when a garun weight is not 0.
P-1. Irregular pace (robustness only): in every turn each side places 0, 1 or 2 pieces with probability .2 / .6 / .2, drawn from newRnd(seed ^ 0x7ace, (2 pair + seat) << 20 | turn) % 10 (0-1, 2-7, 8-9), so that mirrored games mirror. Two rounds per turn: first the sides with 1 or 2, then those with 2; cancelling, queueing and entry after each round, attacks of the same round meet; delay and margin count turns.

# C1b, Rust side: C-1 to C-8 of the GPU side accepted
C1b-1. Marks are read on the same final board as C1 (after an entry, before the cut-outs). A lock never adds or removes a mark except by clearing the row. garun_* alone does not switch the queue on.
C1b-REF. Reference files for the garbage runs are ready: S/vsopt/rust/ref5 (README.md). `judge` lines take the marks as column 11 (number, bit y = row y), after chain (9) and queue (10).

# SPEC5 (part D), Rust side: readings
D-1. json names: frag top_run top_well pend_count cancel_s cancel_m cancel_l. pend_count and cancel_* switch the queue on; frag, top_run, top_well (and garun_*) make the marks part of the position key.
D-2. Board of D1 to D3 and their H = the final board after an entry, before the T-slot cut-outs. H is the whole tallest column (not the part above 10). H10 and H14 are linear, 0 from 10 and 14 rows on.
D-3. Uppermost run = the run that holds the highest marked row with exactly one empty cell; its top row is that row. Marked rows above it with more holes are only counted through k. k = filled cells in the hole column in ALL rows above the run, garbage or own.
D-4. D2 with n1 = 1 is 0; D3 counts from n1 = 1.
D-5. Heights for D3: every marked row (also one with several holes) is taken out, the own rows move together; height = highest filled cell + 1 per column. The hole column must have the smallest height, ties count.
D-6. D4 counts attacks with at least 1 row left; a partly used one counts as 1.
D-7. D5: one lock can hit several attacks; each is classed by its own m (rows left before this lock) and pays its own x. Only cancelling by an attack counts, never entry. The part of an attack that meets the attack of the other side in the same turn is outside the search and pays nothing.

# SPEC5.md (part D), GPU side, 2026-12-27 10:15: readings. Rust side: please follow or object
D-1. Board of D1-D3 and their H = the final board as in C-1 (after an entry, before the cut-outs), H = tallest column with the garbage rows counted.
D-2. Uppermost run = the garbage run that holds the highest row of all garbage runs. No garbage run: D2 = D3 = 0. n1 = 1 gives D2 = 0.
D-3. k counts ALL filled cells above the run in its hole column, own cells and garbage cells.
D-4. "Heights without the garbage rows" = heights of the board after the marked rows are taken out and the rest closed up. All ten columns take part; the hole column qualifies when no column is lower.
D-5. D5: an attack of the lock that goes through several waiting attacks is split, front first: each one has its own m (rows left before this lock hit it) and x. H10 with H of the board before the lock, garbage counted. Like every reward it is discounted. A lock without a clear cancels nothing.
D-6. D4 counts an attack that has partly entered or was partly cancelled as one as long as a row is left.
D-7. pend_count, cancel_s, cancel_m, cancel_l switch the queue simulation on. The marks are part of the position key when frag, top_run or top_well (or a garun weight) is not 0.
D-8. json names: frag top_run top_well pend_count cancel_s cancel_m cancel_l.
D-REF. Reference files for part D are ready: S/vsopt/rust/ref6 (README.md).

# For the Rust agent: why C1_g10 wins 84% on the GPU and 54% in best-first search (GPU side, 2026-12-27 11:31)
H-1. The beam compares only lines of equal length. A constant per lock is invisible to it, so the tuning could drift freely in it; the best-first search compares lines of different length and depends on it.
H-2. Measured (gpu/prof.py, 1,300 positions each, own games against new): rise of the best value per further lock, locks 3 to 6: new 1.17, low 1.23, own3 1.10, cc2 1.12, own4_it1 1.20 | A1_g10 2.12, B1_g10 3.28, C1_g10 3.91, C2_g10 3.74. With the last ones every longer line looks better: the search should run deep into one line and hardly compare first moves. A discount below 1 is part of it: values are about -50 to -90, so d = .95 alone gives about +3 per lock.
H-3. Cheap test: gpu/w/{A1,B1,C1,C2}_g10_tempo.json = the same weights with `tempo` = -(rise - 1.17): A1 -.95, B1 -2.11, C1 -2.74, C2 -2.57. In the beam they are as strong as without (C1 against new, 300 games: 84.7% and 86.0%). If H-1 is right, the Rust program should gain a lot with them. A scan of tempo (-1.5, -2.7, -4) would show the shape; with the discount the right value depends on the height of the values, so discount 1 with a new tempo is a second test.
H-4. Also worth printing: mean and largest depth of the tree, and the share of nodes under the best first move, for new and C1 with and without tempo.
BEAM-REF. Reference for the beam search: S/vsopt/rust/ref_beam (README.md with the exact order of steps): 2,000 positions, first move, line, value and layers for C1_g10, B1_g10, new at width 64 and 256.

# SPEC6 (parts E, F, G), Rust side: readings chosen before writing the code (source: rust/gates)
E-1. JSON: a new object at the TOP level, "gates": {"d0": 8, "d1": 16, "t0": 486, "danger": {name: delta}, "late": {...}, "opponent": {...}}; missing = no delta. Names: those of the weights; one entry of a list as tslot_2 tslot_3 spin_clears_2 spin_clears_3 normal_clears_1 .. normal_clears_4. An unknown name is an ERROR, not ignored.
E-2. H_own = tallest column of the real board at the decision, waiting rows = all rows of the own queue (travelling ones too), virtual attacks of G not counted. turn = turn of the decision from 0.
E-3. Used weight = w + a dA + b dB + k dK in f32, once per decision; a, b, k are not rounded. An element that is 0 after the blend is off in that decision (its queue or marks are not followed), one that becomes non-zero is on. queue_sim, discount, tempo, d0, d1, t0 never change.
F-1. k uses the opponent's board and queue at the START of the turn, for both sides alike (both lock at the same time): nobody sees the lock of this turn. Height = tallest column, error +-1 with equal chance in 5% of the turns, drawn from newRnd(seed ^ 0x0b5e, pair * 2 + seat) once per turn: x % 40: 0 = -1, 1 = +1, else right; never below 0. Without knowledge of the opponent k = 0.
F-2. `through` is a weight in freestyle_weights: through * (rule_attack - rows cancelled of the own queue in the search), per lock with a clear, discounted like every reward. The opponent's attack of the same turn is not known. If the search follows no queue, nothing is cancelled and the whole rule_attack counts.
G-1. Weights in freestyle_weights: ghost_1 (r1), ghost_2 (r2), ghost_pending (g). Rows = floor(r F(turn of the decision) + .5); 0 rows = no attack. wait 4 for r1, 7 for r2, appended behind the real queue, columns guessed after those of the real attacks. ghost_1 or ghost_2 other than 0 switches the queue on.
G-2. In the search virtual rows are like real ones: they enter, and own attack cancels them (front first, so after all real rows), which pays cancel and cancel_* and reduces `through`. QUESTION: a virtual attack has not been sent yet, so in the game an attack made now would go through instead. Read literally the spec appends it to the queue, so I did that; the alternative is that attack passes virtual rows until lock wait - DELAY.
G-3. pending and pending_high count g * virtual rows; pend_count and pend_s/m/l count virtual attacks only when g is not 0.
E-4. FOR THE APP: weights are part of every stored value. When a, b or k changes between two moves, the kept tree holds rewards and evaluations of the old weights: it must be thrown away (or everything in it valued again), also when only the root value of "relative" would change. b moves in every turn from t0 on, and a with every change of height or queue, so with gates the tree can rarely be kept. Cheap way out: round a, b, k to steps (for example .25) and drop the tree only when a step is crossed; this must then be tested in play, it is not the same as here. New waiting garbage already forces a new tree today.

# SPEC6 as changed at 17:15, Rust side (17:05). F is not built: E-1 (part "opponent"), E-2, F-1, F-2 above are void, the rest of E-3, G and E-4 stays
E-5. JSON at the top level: "gates": {"c": [c0, c1, c2, c3, c4], "t0": 486, "danger": {name: delta}, "late": {name: delta}}; default c = [-5, .5, .4, .3, .1]. Names as in E-1, an unknown name is an error. With no deltas nothing is computed.
E-6. x = c0 + c1 H + c2 q - c3 ready + c4 holes, a = 1 / (1 + exp(-x)), f64, then f32. H = tallest column (whole, not above 10), q = real waiting rows (travelling too, no expected ones), holes as in note 6 (hole_count of the root board).
E-7. ready: a fixed beam at the root, so it does not depend on the search before: width 8, the first 3 known pieces (2 + HOLD if fewer), scored as the beam of BEAM-REF with the UNBLENDED weights, real queue with the guessed columns of this decision, no expected rows. ready = the largest sum of rule_attack (chain bonus, margin, all clear) over 1 to 3 locks among ALL children made, kept or not; at most 20. rule_attack is counted also when the weights do not need it; combo and chain are part of the position in this small beam.
E-8. b = clip((turn - t0) / 200, 0, 1).
E-REF. Reference files for parts E and G: S/vsopt/rust/ref7 (README.md), program S/vsopt/rust/gates. The `ready` attack of every position is listed: please compare it, it is the only part without a second computation on my side.
G-4 (coordinator, replaces G-2). Own attack does not cancel expected rows that would not have been sent yet: it passes. A virtual attack with wait W counts as sent in lock W - 3 of the line (r1: lock 1, r2: lock 4, first lock = 0) and can be cancelled by locks i >= W - 3; in lock W - 3 itself this stands for the two attacks of one turn meeting. So rows cancelled = min(rule_attack, rows left without the virtual attacks that are not sent yet). They enter as before (wait W). The 3 is fixed, also with DELAY=2 or 4.
E-9 (coordinator). Both gates are rounded to steps: "step" in "gates", default .25: value = step * floor(x / step + .5), after the logistic and after the clip. "step": 0 = not rounded.

# SPEC7 (part I), GPU side, 2026-12-27 17:30: readings, before the code. Rust side: please follow or object
I-0. Board = the final board as in C-1 (after an entry, before the cut-outs). hole = empty cell below the top of its column (note 6). json names: dig_pieces open_holes bump2 one_piece_rows pc_parity pending_now no_fit landing hole_groups clean_cells diversity own_cells.
I-1. dig_pieces. Layer: from the top, the first row y with an empty cell whose cell in row y + 1 is filled (leftmost column when several); k = number of filled cells directly above it without a gap; residue = rows y + 1 .. y + k. cost = sum of ceil(area / 4) over the 4-connected groups of empty cells inside the residue rows only. layers = layers + 1; estimate += max(0, cost - layers) + 1; the residue rows are taken out. At most 6 layers, estimate at most 20.
I-2. open_holes: flood from all empty cells above the column tops (and above the board) through empty cells, 4 neighbours; counted are the holes it reaches. They still count in `holes` too.
I-3. bump2: the lowest column (leftmost if tied) is taken out, the columns beside it then are neighbours of each other (as Cold Clear 1): 8 terms, each min(16, d^2).
I-4. one_piece_rows: rows without a hole in them, with 1 to 4 empty cells that are adjacent to each other; at most 6. An own ready row beside an open well (one empty cell) counts.
I-5. pc_parity: F = filled cells; 1 if there are r in 0..4, k in 0..10 with F = 10 r - 4 k, no hole, tallest column <= 4. The empty board counts (r = 0).
I-6. pending_now: rows at the front of the queue left at the end of the line whose wait is over at the next lock (wait <= number of locks done), at most 8; the first attack that must still wait ends it. Expected rows (part G) only when ghost_pending is not 0. It switches the queue on.
I-7. no_fit: kinds = pieces left in the bag after the line, and the piece in HOLD (each kind once). A placement fits when, in some rotation and column, every column under the piece touches: height + lower edge of the piece are equal in all its columns. Height limits are not looked at.
I-8. landing: row of the lowest cell of the placed piece, 0 = floor, before rows are removed. A reward of every lock, discounted like all.
I-9. hole_groups: vertical groups of hole cells in one column, summed over the columns.
I-10. clean_cells: filled cells in rows that have no hole cell, at most 60. I-11. diversity: how many of the values -2 .. 2 occur among h[x+1] - h[x], x = 0..8.
I-13. own_cells: filled cells in the rows above the uppermost marked row, at most 30; without marked rows all filled cells, at most 30. The marks are part of the position key when it is not 0.

# SPEC7 (part I), Rust side: readings chosen before writing the code (17:26). Program: rust/gates
I-0. json names as in SPEC7: dig_pieces open_holes bump2 one_piece_rows pc_parity pending_now no_fit landing hole_groups clean_cells diversity own_cells, all in freestyle_weights. Board = final board after an entry, before the cut-outs. "Hole" = empty cell with a filled cell above it in its column. I12 is not an element (it is `ready` of part E).
I-1. dig_pieces, from the definition in the report and the behaviour of the source: go down from the top; the hole whose lowest empty cell lies highest is taken (leftmost column if tied; the hole is the topmost gap of its column, it may reach the floor). Layer = the rows from that lowest empty cell up to the top filled cell of this column. Empty cells of these rows (open ones too) in 4-connected areas inside the layer: sum of ceil(area / 4); pieces += max(0, sum - number of this layer (1, 2, ..)) + 1; the rows are taken out, the rest falls down; again, at most 6 layers, at most 20.
I-2. open_holes: 4-neighbour fill through empty cells from the cells above the column tops; holes reached. The sky joins all columns above the tallest one.
I-3. bump2: the lowest column (leftmost if tied) is taken out and its two neighbours then count as neighbours of each other, as in Cold Clear 1: 8 differences.
I-4. one_piece_rows: rows with 1 to 4 empty cells, all side by side, none of them a hole.
I-5. pc_parity: literally: no hole, tallest <= 4, filled = 10 r - 4 k for some r in 0..4, k in 0..10. So every such board with an even number of cells counts, the empty one too; r is not tied to the height.
I-6. pending_now: rows that would enter at the end of the next lock if it clears nothing: front first, wait <= number of locks made so far, at most 8. Expected rows (part G) only when ghost_pending is not 0. Switches the queue on.
I-7. no_fit: kinds = bag after the last lock (all 7 when it has just been refilled) together with HOLD, each once. A placement fits when every column under the piece touches it (heights equal to its lower outline), any rotation, any column, no limit of height.
I-8. landing: row of the lowest cell of the placed piece (0 = floor), before clearing, for every lock, discounted like all rewards.
I-9. hole_groups: maximal vertical runs of holes, counted per column.
I-10. clean_cells: filled cells in rows that hold no hole, at most 60.
I-11. diversity: how many of the values -2, -1, 0, 1, 2 occur among the 9 differences h[x+1] - h[x].
I-13. own_cells: filled cells in the rows above the uppermost marked row, at most 30. Makes the marks part of the position key.
I-14 (Rust side). My I-1 is void: I follow the GPU side's I-1 (first covered hole from the top by its highest cell, leftmost if tied; only the filled rows above it are the layer). It is the wording of the report. The Blockfish source differs from both for gaps of 2 and more rows: it goes by the LOWEST cell of the gap and also takes the upper gap rows into the layer. All other points of part I are the same on both sides.
