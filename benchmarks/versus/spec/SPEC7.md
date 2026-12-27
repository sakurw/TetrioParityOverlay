# Part I: elements from the survey of about 100 bots (2026-12-27 17:30)
All evaluation of the final board unless noted, before the T-slot cut-outs, defaults 0 = identical moves. h[x] = column heights, hole = empty cell below its column top.
 I1 dig_pieces  * P : pieces needed to open the covered holes, after Blockfish `piece_estimate` (survey/versus/REPORT.md and survey/classic/REPORT.md give the source and the exact form): from the top hole downwards, layer by layer, for each connected empty region that has to be filled ceil(area / 4), summed, at most 20.
 I2 open_holes * (holes that are connected to the sky by empty cells, 4-neighbour flood fill: a tuck may reach them); closed holes stay in `holes`.
 I3 bump2 * sum over neighbouring columns of (h[x]-h[x+1])^2, the lowest column (the well, leftmost if tied) left out, each term at most 16.
 I4 one_piece_rows * (rows without covered empty cell whose empty cells are 1 to 4 adjacent cells: one piece could complete them), at most 6.
 I5 pc_parity * 1 if an all clear is possible in principle within the next 10 pieces: filled cells of the board = 10 r - 4 k for some r <= 4, k <= 10, no covered hole, tallest column <= 4.
 I6 pending_now * (own waiting rows that can enter at the next lock without a clear), besides `pending` for all.
 I7 no_fit * (number of piece kinds still in the bag or in HOLD without a placement that makes no new hole, all rotations, straight drop only).
 I8 landing * (height of the lowest cell of the placed piece); a REWARD per placement.
 I9 hole_groups * (vertical groups of holes, all columns).
 I10 clean_cells * (filled cells in rows without any hole, at most 60).
 I11 diversity * (number of different neighbour differences h[x+1]-h[x] with absolute value <= 2).
 I12 reserve * (largest rule_attack sum that some line of this search reaches within the next 3 locks after the root) : only as input of the gate of SPEC6 E, not here.
Test: one small tuning of these 11 weights only, all others fixed at the best formula, then 10,000 games against the unchanged formula and knock-outs of each. An element stays if removing it costs at least 1 point (GPU, 2 SE), then the app search must confirm the whole.
 I13 own_cells * min(30, filled cells above the uppermost garbage row) (marks as in C1b; without garbage: all filled cells, same cap).
 I1 exactly as in survey/versus/REPORT.md, rank 1 (residue rows, ceil(area/4) per connected area, minus the number of layers so far but not below 0, plus 1, repeat; cap 20, at most 6 layers).
