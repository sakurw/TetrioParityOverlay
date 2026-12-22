"""Mean error of fixed search settings against the acceptance references (acceptance.py), by min height: which use of the time pays?
    deadline_error.py <bounds> <values.tsv> [<values.tsv> ...]
bounds: name of a results/m2/acceptance/shown-<name>.tsv; its proven bounds of the app (lo, hi) are applied to every value file, so that only
the search differs. A value file has the state number in column 0 and P_1..P_5 of the search alone from column --column on, counted from 0
(default 6: a shown-*.tsv itself). The first value file is the base: the others also get the difference of the mean error with a 95% interval (games resampled whole).
The reference of values without a proof is a played rate, a LOWER BOUND of the optimum."""
import os
import sys

import numpy as np

import acceptance as A
import acceptance_report as R

args = sys.argv[1:]
column = 6
if "--column" in args:
    k = args.index("--column")
    column = int(args[k + 1])
    del args[k:k + 2]
sys.argv = sys.argv[:1]


def average(v):
    """Least-squares non-increasing fit of every row (ContinuationMonotone.Average)."""
    out = v.copy()
    for a in out:
        blocks = []
        for x in a:
            blocks.append([x, 1])
            while len(blocks) > 1 and blocks[-1][0] * blocks[-2][1] > blocks[-2][0] * blocks[-1][1]:
                s, n = blocks.pop()
                blocks[-1][0] += s
                blocks[-1][1] += n
        a[:] = np.concatenate([[s / n] * n for s, n in blocks])
    return out


z = A.load()
N = len(z["rec"])
t = A.table(os.path.join(A.D, f"shown-{args[0]}.tsv"))
app = np.array([t[i] for i in range(N)])
lo, hi = app[:, 10:15], app[:, 15:20]
ref = R.reference(N)
exact = ref["hi"] - ref["lo"] <= 1e-4
truth = np.where(exact, (ref["lo"] + ref["hi"]) / 2, np.clip(ref["m"], ref["lo"], ref["hi"]))
ok, w = ~np.isnan(truth), z["w"]
games = z["game"].max() + 1
rng = np.random.default_rng(1)
draws = np.stack([np.bincount(rng.integers(0, games, games), minlength=games) for _ in range(2000)])[:, z["game"]]
groups = {"all": z["band"] >= 0, "min height >= 6": z["band"] >= 1} | {f"{a}-{b}": z["band"] == k for k, (a, b) in enumerate(A.BANDS)}
base = None
for path in args[1:]:
    table = A.table(path)
    v = np.array([table[i][column - 1:column + 4] for i in range(N)])
    v = np.clip(average(np.clip(v, lo, hi)), lo, hi)
    error = np.where(ok, np.abs(v - truth), 0)
    print(os.path.basename(path))
    for name, s in groups.items():
        e = (w * s)[:, None] * error
        mean = e.sum(0) / ((w * s)[:, None] * ok).sum(0)
        line = f"  {name:16} mean {mean.mean():.4f}  P_1..P_5 " + " ".join(f"{x:.4f}" for x in mean)
        if base is not None:
            d = w * s * (error - base).mean(1)
            boot = (draws * d).sum(1) / np.maximum((draws * w * s).sum(1), 1e-12)
            line += f"  against the first {d.sum() / (w * s).sum():+.5f} [{np.quantile(boot, .025):+.5f}, {np.quantile(boot, .975):+.5f}]"
        print(line)
    base = error if base is None else base
