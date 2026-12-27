# Is one medium attack worth more than several small ones? Fixed on 2026-12-27 before the first continuation
Positions: 2,000 of new.json (side 0) from versus games new-low, RULE=3, 20,000 nodes, seed 74001: start of a turn, tallest column 4-10, own queue empty, at least 30 own locks so far, at most 4 per game (drawn at random).
From each the same next 30 pieces, solo, new.json at 30,000 nodes, attack of RULE=3 (chain bonus, no margin time), same search seeds in all arms.
Arms: none, 1x4, 2x2, 4x1, 1x6, 3x2, 6x1 (attacks x rows ... read as "number of attacks x rows": 1x4 = one attack of 4 rows). Rows go under the board before the first piece, the first attack first (so later ones lie below it). Columns c1..c6 are drawn once per position, uniform; an arm with k attacks uses c1..ck. Second set: c1 = present well column (lowest column, leftmost of equals), c2..c6 as before.
Attack after a death counts 0. SE from differences within positions, summed by game pair (positions of one game and of its mirrored game are not independent).
Decision (first set): "grouping helps" if attack(1x4) - attack(4x1) at 30 pieces >= +.5 and > 2 SE.
Reported: (attack(1x4) - attack(none)) / 4 per row, against the 1 attack per row that cancelling costs. All also for heights 4-6, 7-8, 9-10.
