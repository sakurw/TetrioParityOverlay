# Part D: garbage runs, second form (2026-12-27). Replaces run_*, garun_* and pend_* in arm C (they stay available, default 0).
Why: advice of two models and the paired experiment (S/vsopt/rust/group/analysis.txt): one attack of 4 or 6 rows gives more attack than the same rows in pieces (1x4-2x2 +1.04, 1x6-6x1 +2.08, 1x4-4x1 +.47 over 30 pieces), most on low boards, four times as much when the hole lies in the own well; the old form had steps that punished digging and could not express "take".
All computed on marked garbage rows (marks as in C1b). Runs as in C1b. H10 = max(0, 1 - H/10), H14 = max(0, 1 - H/14), H = tallest column of the board in question.
Final evaluation:
 D1 frag * (number of garbage runs on the board)
 D2 top_run * min(n1 - 1, 5) * .65^k * H14     n1 = rows of the uppermost run, k = filled cells above it in its hole column
 D3 top_well * min(n1, 6) * H14 if the hole column of the uppermost run is the lowest column of the board measured above the garbage (heights without the garbage rows; ties: any of the lowest), else 0
 D4 pend_count * (number of attacks still waiting at the end of the line)
Rewards, per lock that cancels (own attack hits a waiting attack that had m rows left before the hit, x rows cancelled of it; H of the board before the lock):
 D5 cancel_s * x * H10 for m <= 2 ; cancel_m * x * H10 for 3 <= m <= 6 ; cancel_l * x * H10 for m >= 7
   (in addition to `cancel`). Negative cancel_m = do not spend attack on medium ones while the board is low.
D1 to D3 need no knowledge of waiting garbage, D4 and D5 do. All defaults 0 = identical moves.
