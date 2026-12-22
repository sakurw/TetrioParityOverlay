"""Which depth of the display search should each P_n be read from? Chosen on one half of the acceptance states, confirmed on the other half.
    depth_choice.py <folder with D-<weights>-d<depth>.tsv> <weights>=<shown name> [...]
D-files: state number, two times, then P_1..P_5 of a beam of fixed depth without any monotone correction; shown name: the
results/m2/acceptance/shown-<name>.tsv whose proven bounds are applied. Halves are split by game. The choice is one rule for all weights
(mean over them), the confirmation is per weights, with 95% intervals from whole games resampled. References without a proof are played
rates, LOWER BOUNDS of the optimum, so "too high" can also mean better than our players."""
import itertools
import os
import sys

import numpy as np

import acceptance as A
import acceptance_report as R

folder, names = sys.argv[1], dict(x.split("=") for x in sys.argv[2:])
sys.argv = sys.argv[:1]
z = A.load()
N = len(z["rec"])
ref = R.reference(N)
exact = ref["hi"] - ref["lo"] <= 1e-4
truth = np.where(exact, (ref["lo"] + ref["hi"]) / 2, np.clip(ref["m"], ref["lo"], ref["hi"]))
ok, w, band, game = ~np.isnan(truth), z["w"], z["band"], z["game"]
games = game.max() + 1
READ = {"1": (1,), "3": (3,), "5": (5,), "1+3": (1, 3), "3+5": (3, 5), "1+5": (1, 5), "1+3+5": (1, 3, 5)}


def average(v):
    out = v.copy()
    for k in np.nonzero((np.diff(v, axis=1) > 0).any(1))[0]:
        blocks = []
        for x in out[k]:
            blocks.append([x, 1])
            while len(blocks) > 1 and blocks[-1][0] * blocks[-2][1] > blocks[-2][0] * blocks[-1][1]:
                s, n = blocks.pop()
                blocks[-1][0] += s
                blocks[-1][1] += n
        out[k] = np.concatenate([[s / n] * n for s, n in blocks])
    return out


raw, bound = {}, {}
for m, shown in names.items():
    raw[m] = {}
    for d in (1, 3, 5):
        t = np.loadtxt(os.path.join(folder, f"D-{m}-d{d}.tsv"))
        raw[m][d] = t[np.argsort(t[:, 0])][:, 3:8]
        assert len(raw[m][d]) == N
    t = A.table(os.path.join(A.D, f"shown-{shown}.tsv"))
    t = np.array([t[i] for i in range(N)])
    bound[m] = t[:, 10:15], t[:, 15:20]


def values(m, rule):
    """rule: a name of READ per n. As the search does it: P_n = max(P_n .. P_5), then the proven bounds."""
    v = np.stack([np.mean([raw[m][d][:, n] for d in READ[rule[n]]], 0) for n in range(5)], 1)
    v = np.maximum.accumulate(v[:, ::-1], 1)[:, ::-1]
    lo, hi = bound[m]
    return np.clip(average(np.clip(v, lo, hi)), lo, hi)


def error(m, rule):
    return np.where(ok, np.abs(values(m, rule) - truth), 0)


def mean(e, s):
    return ((w * s)[:, None] * e).sum(0) / ((w * s)[:, None] * ok).sum(0)


FIVE, PAIR3 = ("5",) * 5, ("5", "3", "5", "5", "5")


def choose(s):
    """One P_n after the other, the others read from depth 5."""
    rule = []
    for n in range(5):
        cost = {k: np.mean([mean(error(m, FIVE[:n] + (k,) + FIVE[n + 1:]), s)[n] for m in names]) for k in READ}
        best = min(cost, key=cost.get)
        rule.append(best if cost[best] < cost["5"] - 1e-6 else "5")
    return tuple(rule)


def interval(d, s, seed=1):
    rng = np.random.default_rng(seed)
    draws = np.stack([np.bincount(rng.integers(0, games, games), minlength=games) for _ in range(2000)])[:, game]
    b = (draws * d * w * s).sum(1) / np.maximum((draws * w * s).sum(1), 1e-12)
    return f"{(d * w * s).sum() / (w * s).sum():+.5f} [{np.quantile(b, .025):+.5f}, {np.quantile(b, .975):+.5f}]"


def compare(rule, base, s, title):
    for m in names:
        d = error(m, rule) - error(m, base)
        print(f"  {title} {m:6} all five {interval(d.mean(1), s)} | " + " | ".join(f"P{n + 1} {interval(d[:, n], s)}" for n in range(5) if rule[n] != base[n]))


groups = {">=6": band >= 1, "6-9": band == 1, "10-20": band == 2}
print("mean error, bias and share proven wrong of P_1..P_5 by depth, all states")
for m, (g, s), k in itertools.product(names, groups.items(), ("1", "3", "5")):
    v = values(m, (k,) * 5)
    e = np.where(ok, v - truth, 0)
    wrong = R.verdict(v, ref) == 1
    print(f"  {m:6} {g:6} depth {k}  error " + " ".join(f"{x:.4f}" for x in mean(abs(e), s)) + "  bias " + " ".join(f"{x:+.4f}" for x in mean(e, s)) + "  wrong " + " ".join(f"{x:.3f}" for x in mean(wrong * ok, s)))
half = np.random.default_rng(20261223).permutation(games) % 2
for a in (0, 1):
    A_, B_ = half[game] == a, half[game] != a
    print(f"\nchosen on half {a} ({A_.sum()} states), confirmed on the other ({B_.sum()})")
    rule = choose(A_ & (band >= 1))
    print("  rule for min height >= 6:", rule)
    for g, s in groups.items():
        compare(rule, FIVE, B_ & s, f"against depth 5, {g:5}")
        compare(rule, PAIR3, B_ & s, f"against P_2 at 3 {g:5}")
    for b, g in ((1, "6-9"), (2, "10-20")):
        own = choose(A_ & (band == b))
        print(f"  own rule for {g}: {own}")
        compare(own, rule, B_ & (band == b), f"against the common rule, {g:5}")
print("\nhow often each depth is chosen over 100 random halves (min height >= 6)")
count = [dict.fromkeys(READ, 0) for _ in range(5)]
for seed in range(100):
    h = np.random.default_rng(seed).permutation(games) % 2 == 0
    for n, k in enumerate(choose(h[game] & (band >= 1))):
        count[n][k] += 1
for n in range(5):
    print(f"  P{n + 1}", {k: c for k, c in count[n].items() if c})
high = band >= 1
print("\nchoose on one random half, measure on the other, 200 times (min height >= 6): mean difference to P_2 at depth 3 and the rest at 5, and how often it is worse")
gain = {m: [] for m in names}
for seed in range(1000, 1200):
    h = (np.random.default_rng(seed).permutation(games) % 2 == 0)[game]
    rule = choose(h & high)
    for m in names:
        d = (error(m, rule) - error(m, PAIR3)).mean(1)
        gain[m].append((d * w)[~h & high].sum() / w[~h & high].sum())
for m in names:
    print(f"  {m:6} {np.mean(gain[m]):+.5f}  worse in {np.mean(np.array(gain[m]) > 0):.0%}")
print("\nsingle changes to P_2 at depth 3 and the rest at 5, all states of min height >= 6 (NOT held out: seen by the choice above), and both halves of the first split")
for n, k in ((1, "5"), (1, "1+3"), (2, "3+5"), (3, "3+5")):
    rule = PAIR3[:n] + (k,) + PAIR3[n + 1:]
    print(f"  P{n + 1} from {k}")
    for g, s in (("all", high), ("half 0", high & (half[game] == 0)), ("half 1", high & (half[game] == 1))):
        compare(rule, PAIR3, s, f"{g:6}")
print("\nP_2 of min height 10-20: error, bias, share proven wrong (too high / too low)")
for m, k in itertools.product(names, ("1", "3", "1+3", "3+5", "5")):
    s, v = band == 2, values(m, ("5", k, "5", "5", "5"))
    e, wrong = np.where(ok, v - truth, 0), (R.verdict(v, ref) == 1)[:, 1]
    up = wrong & (v[:, 1] > truth[:, 1])
    print(f"  {m:6} {k:4} {mean(abs(e), s)[1]:.4f} {mean(e, s)[1]:+.4f}  {(w * s * wrong).sum() / (w * s).sum():.3f} ({(w * s * up).sum() / (w * s).sum():.3f} / {(w * s * (wrong & ~up)).sum() / (w * s).sum():.3f})")
print("\nP_2 from depth 3 against depth 5: change of the share proven wrong, and of the share within 0.01 of the reference")
for m, (g, s) in itertools.product(names, (("all", band >= 0), (">=6", high), ("10-20", band == 2))):
    a_, b_ = values(m, PAIR3), values(m, FIVE)
    wrong = (R.verdict(a_, ref) == 1)[:, 1].astype(float) - (R.verdict(b_, ref) == 1)[:, 1]
    near = (np.abs(a_ - truth) <= .01)[:, 1].astype(float) - (np.abs(b_ - truth) <= .01)[:, 1]
    print(f"  {m:6} {g:6} wrong {interval(wrong, s)}  within 0.01 {interval(near * ok[:, 1], s)}")
