"""Checks the only pruning rule of EdgeVerify ub-clair (StructRemain) against real play: at every recorded decision the
rule must allow at least the T-spins that the player really made afterwards on the same pieces."""
import glob
import os
import re

import numpy as np

import strong_play as S

st = {}
n = bad = tight = 0
for f in sorted(glob.glob(os.path.join(S.OUT, "episodes", "*__e*.npz"))):
    m = re.fullmatch(r"(eval|train0n2000)__(?!clair|proof)(.+)__e(\d+)\.npz", os.path.basename(f))
    if not m:
        continue
    if m[1] not in st:
        x = S.load_set(m[1][:5].rstrip("0"))
        st[m[1]] = {k: v[:2000] for k, v in x.items()} if m[1] != "eval" else x
    seq = S.sequences(st[m[1]], int(m[3]))[0].cpu().numpy()
    z = np.load(f)
    cells = np.unpackbits(z["m_rows"].copy().view(np.uint8), axis=1).sum(1)
    further = z["spins"][z["m_start"]] - (5 - z["m_need"].astype(int))
    for i in range(0, len(cells), 7):
        s, t, h = seq[z["m_start"][i]], int(z["m_t"][i]), int(z["m_hold"][i]) & 7
        assert (s[t:t + 6] == z["m_pieces"][i]).all()
        # same rule as UpperBound.cs StructRemain
        c, non, k, cap, lim = int(cells[i]), int(h not in (5, 7)), 0, int(z["m_need"][i]), None
        if h == 5:
            if c + 4 > 183:
                lim = 0
            k = 1
        q = t
        while lim is None and q < 128 and k < cap:
            if s[q] != 5:
                non += 1
            elif c + 4 * max(0, non - 1) - 26 * k + 4 > 183:
                lim = k
            else:
                k += 1
            q += 1
        lim = cap if lim is None else lim
        n += 1; bad += lim < further[i]; tight += lim < cap
print("decisions", n, "rule below real play", bad, "decisions where the rule limits something", tight)
