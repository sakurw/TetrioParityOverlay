# Part E, F, G: phases, opponent state, expected garbage (2026-12-27 17:05; advice of two models agrees on E and F as the largest gains)
All gates are computed ONCE per decision from the root position and are constant within one search, so nothing is added per node: the search simply gets blended weights. Default: all deltas 0 = identical moves.

## E. Two phases (changed 17:15 after the user's objection: a high board can be an attacking position)
 The gate is not "height" but "danger that the own means do not answer":
   x = c0 + c1 * H_own + c2 * waiting rows - c3 * ready + c4 * holes ;  a = 1 / (1 + exp(-x))
   ready = attack that the root position can make at once with pieces in sight: the largest rule_attack sum of a line within the first 3 locks found by the search of the previous decision or by a small fixed beam (width 8, 3 locks) at the root, at most 20 rows.
 c0..c4 are tuned together with the deltas (start: c1 = .5 per row above 10 (c0 = -5), c2 = .4, c3 = .3, c4 = .1), so the data decide what counts as danger. If c3 is tuned to 0, the user's objection does not matter for the bot; report it.
 late phase b = clip((turn - 486) / 200, 0, 1); unknown turn = 0. weights used = w + a * dA + b * dB, dA and dB for the list: attack_extra, spike, cancel, pending, garbage_rows, frag, holes, height, height_upper_half, height_upper_quarter, tst_slot, tslot[2], tslot[3], spin_clears[2], spin_clears[3], normal_clears[1..4], wasted_t, back_to_back_clear, has_back_to_back, combo_len, dig_depth.
## F. DROPPED (user's decision 17:10: no information about the opponent is used). Do not build it.
## G. Expected garbage (needs nothing new)
 At the root append virtual attacks to the own queue: r1 rows entering from turn +4, r2 rows from turn +7 (guessed columns as usual), r1, r2 in 0..4, times the margin factor, rounded. They count for `pending` only with factor g (0 or 1, a switch).

## H. Column of the open well (user's idea)
 In place of well_at_edge / well_at_center: well_col[5] for the pairs of columns 0|9, 1|8, 2|7, 3|6, 4|5 (same condition: an active well). Second form only if this one shows an effect: times the rows ready in it.
## Ablation first
 Before H and finer length classes are built: how much do the present elements matter? Knock-out on C2 gen30 (V4): one element set to 0 against V4 unchanged and against one other strong formula: well_at_center + well_at_edge together; and on D gen40 or C gen20: frag; cancel_s/m/l together; top_run + top_well. Rule: if removing it costs less than 1 point, a finer version is not worth building (the user's own condition).
