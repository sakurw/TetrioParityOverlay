# Part C: aligned garbage holes by length (idea of the user, 2026-12-27)
Idea: holes of garbage below are a resource for quads and T-spins. Avoid receiving small attacks (many short, scattered holes), accept medium ones (one long aligned hole): this gives more material in total. So the value depends on the length of the aligned run: 1-2, 3-7, 8 and more, each with its own weight.
C1, own board (needs nothing new; final evaluation). A run = a maximal group of vertically adjacent rows, each with exactly one empty cell, all in the same column. n = its number of rows.
  run_s * (rows in runs with n <= 2) + run_m * (rows in runs with 3 <= n <= 7) + run_l * (rows in runs with n >= 8)
  The same three again only for runs whose hole column is open to the sky (no filled cell above in that column): run_s_open, run_m_open, run_l_open.
C2, waiting garbage (needs part B). For every attack still queued at the end of the line, m = its rows left:
  pend_s * m if m <= 2, pend_m * m if 3 <= m <= 7, pend_l * m if m >= 8, in addition to pending.
  (One attack has one hole column, so m is the length of the run that would enter.)
All defaults 0 = identical moves.

## C1b (added 2026-12-27 by the GPU side on the coordinator's order): runs of GARBAGE rows only
Every row that enters as garbage is marked; the mark moves with the row and goes when the row is cleared. A garbage run = a maximal group of vertically adjacent MARKED rows, each with exactly one empty cell, all in the same column; n = its number of rows. Final evaluation: garun_s * n for n <= 2, garun_m * n for 3 <= n <= 7, garun_l * n for n >= 8. The hole may be covered or open, no separate weights. The search starts with the marks of the real board; garbage that enters along the line (part B) is marked. In arm C these three replace run_s ... run_l_open. Defaults 0 = identical moves.
