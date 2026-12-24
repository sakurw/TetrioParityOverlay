"""Ranges shown instead of two decimals where a P_n is undecided (docs/SHOWN_RANGES_20261224.md). Data: v3 and v4, development since their reports. CPU only, no training of a net.
    shown_ranges.py fit        chooses form and numbers on 60% of the real games -> results/shown-ranges-frozen-20261224.json (once; its hash counts from then on)
    shown_ranges.py test       the frozen rule on the other 40%, once -> results/shown-ranges-test-20261224.json
    shown_ranges.py vectors    test vectors for C# -> results/shown-ranges-vectors-20261224.json
Undecided value: not certified by the proof of the app and .005 < shown < .995. low, high = lines in the logit of the shown value, one per end; see interval() and display()."""
import hashlib
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
FROZEN, TEST, VECTORS = (os.path.join(R, f"shown-ranges-{x}-20261224.json") for x in ("frozen", "test", "vectors"))
SHARE, STEP, LEAST = .6, .05, .02
NG = np.array([0, 0, 1, 2, 2])                                # P_1 and P_2, P_3, P_4 and P_5
FORMS = {"one line": (0, 0), "height": (1, 0), "height and P_n": (1, 1)}
lg, sg = (lambda x: np.log(x / (1 - x))), (lambda x: 1 / (1 + np.exp(-x)))


# ------------------------------------------------ the rule, as in C# ------------------------------------------------
def interval(f, v, n, lowest, lo=0.0, hi=1.0):
    """Unrounded range of one undecided value. n 1..5, lowest = lowest column, lo and hi = proven bounds of the app (0 and 1 without)."""
    x, t, g = np.log(v / (1 - v)), int(lowest >= 10), NG[n - 1]
    a, b = (1 / (1 + np.exp(-(q["slope"] * x + q["base"] + q["tall"] * t + q["n"][g]))) for q in (f["low"], f["high"]))
    a, b = min(a, v), max(b, v)
    return min(max(a, lo), max(lo, hi)), min(max(b, lo), max(lo, hi))


def display(f, v, cert, lowest, lo=None, hi=None):
    """v, cert, lo, hi: 5 values. Returns 5 entries: None = two decimals, else (low, high) in steps of .05."""
    lo, hi = np.zeros(5) if lo is None else lo, np.ones(5) if hi is None else hi
    mid = [not cert[c] and .005 < v[c] < .995 for c in range(5)]
    out = [None] * 5
    if not any(mid):
        return out
    raw = [None] * 5
    for c in range(5):
        if mid[c]:
            raw[c] = interval(f, v[c], c + 1, lowest, lo[c], hi[c])
        elif not cert[c] and v[c] <= .005:                    # an unproven 0.00 beside undecided values
            raw[c] = (max(0.0, lo[c]), min(max(f["zero_high"], v[c]), max(hi[c], v[c])))
    for c in range(3, -1, -1):                                # P_1 >= ... >= P_5 for both ends
        if raw[c] is not None:
            below = next((raw[j] or (v[j], v[j]) for j in range(c + 1, 5)), None)
            raw[c] = (max(raw[c][0], min(below[0], v[c])), max(raw[c][1], below[1]))
    for c in range(1, 5):
        if raw[c] is not None:
            above = raw[c - 1] or (v[c - 1], v[c - 1])
            raw[c] = (raw[c][0], max(min(raw[c][1], above[1]), v[c]))
    for c in range(5):
        if raw[c] is not None and raw[c][1] - raw[c][0] >= LEAST:
            a, b = np.floor(raw[c][0] / STEP + 1e-9) * STEP, np.ceil(raw[c][1] / STEP - 1e-9) * STEP
            out[c] = (round(float(max(a, 0)), 2), round(float(min(b, 1)), 2))
    return out


# ------------------------------------------------ data ------------------------------------------------
def data():
    import range_data as D
    z = D.both()
    f = os.path.join(R, "m2", "shown-ranges-v3-real.npy")
    if not os.path.exists(f):                                 # real game of every state of v3: the first part of acceptance_v3_clusters.py, nothing of it is written
        import subprocess                                     # in its own process: here acceptance_v3 is the one of the pack of v4
        code = "import numpy as np; s = open('acceptance_v3_clusters.py', encoding='utf-8').read().split('\\nn = game_ids()\\n')[0]; g = {}; exec(s + \"\\nreal = t['real'][game_ids()]\\n\", g); np.save(" + repr(f) + ", g['real'])"
        subprocess.run([sys.executable, "-c", code], cwd=HERE, check=True)
    real = np.load(f)
    three = z["set"] == 3
    z["game"] = np.concatenate([np.unique(real, return_inverse=True)[1], z["game"][~three] + 100_000])       # v4 has one recording per real game and none that is in v3
    u = np.unique(z["game"])
    z["fit"] = np.isin(z["game"], np.random.default_rng(20261224).permutation(u)[:round(SHARE * len(u))])
    return z


def pack(z, sel):
    i, c = np.nonzero(z["mid"] & z["player"][:, None] & sel[:, None])
    return dict(i=i, c=c, v=z["v"][i, c], tall=(z["band"][i] == 2) * 1, g=NG[c], ref=z["ref"][i, c], se=z["se"][i, c], game=z["game"][i])


def design(d, form):
    h, n = FORMS[form]
    x = [lg(d["v"]), np.ones(len(d["v"]))] + ([d["tall"]] if h else []) + ([d["g"] == 0, d["g"] == 1] if n else [])
    return np.stack(x, 1).astype(float)


def line(d, form, tau, start=None):
    """Quantile tau of the reference as a line in the logit of the shown value: least pinball loss on the scale of probabilities, light pull toward slope 1."""
    A = design(d, form)
    b = np.zeros(A.shape[1]) if start is None else start.copy()
    b[0] = b[0] or 1
    for w in (.05, .01, .003):                                # smoothed corner, then sharper
        m = s = np.zeros(len(b))
        for t in range(1, 1500):
            q = sg(A @ b)
            e = d["ref"] - q
            g = -(tau - sg(-e / w)) * q * (1 - q)
            g = A.T @ g / len(e) + 2e-4 * (b - np.eye(len(b))[0])
            m, s = .9 * m + .1 * g, .999 * s + .001 * g * g
            b = b - .02 * (m / (1 - .9 ** t)) / (np.sqrt(s / (1 - .999 ** t)) + 1e-9)
    return b


def as_rule(form, a, b, zero=.05):
    h, n = FORMS[form]

    def one(x):
        x = x.tolist()
        k = x[3:] if n else [0, 0]
        return {"slope": round(x[0], 4), "base": round(x[1], 4), "tall": round(x[2], 4) if h else 0.0, "n": [round(k[0], 4), round(k[1], 4), 0.0]}
    return {"low": one(a), "high": one(b), "zero_high": zero}


def score(f, z, sel):
    """Per undecided value of the chosen positions: inside, width, below, above, as displayed (where two decimals stay: within .01 counts as inside)."""
    out = []
    for i in np.nonzero(sel & z["mid"].any(1) & z["player"])[0]:
        s = display(f, z["v"][i], z["cert"][i], z["low_col"][i])
        for c in range(5):
            if z["mid"][i, c] or s[c] is not None:
                a, b = s[c] or (z["v"][i, c] - .01, z["v"][i, c] + .01)
                out.append((i, c, a, b, z["ref"][i, c], z["se"][i, c], z["mid"][i, c], s[c] is not None))
    return np.array(out, float)


def without_noise(o, seed=0):
    """Share inside if the win rates had no sampling error: more noise is added in steps and the line is carried back to none."""
    rng, x, y = np.random.default_rng(seed), [0, .5, 1, 1.5, 2], []
    for t in x:
        e = rng.normal(size=(200, len(o))) * np.sqrt(t) * o[:, 5] if t else np.zeros((1, len(o)))
        r = np.clip(o[:, 4] + e, 0, 1)
        y.append(((r >= o[:, 2] - 1e-9) & (r <= o[:, 3] + 1e-9)).mean())
    return float(min(1, np.polyval(np.polyfit(x, y, 2), -1)))


def table(o, z):
    ins = (o[:, 4] >= o[:, 2] - 1e-9) & (o[:, 4] <= o[:, 3] + 1e-9)
    i, c = o[:, 0].astype(int), o[:, 1].astype(int)
    m = o[:, 6] > 0
    g = z["game"][i]
    u, k = np.unique(g, return_inverse=True)
    B = np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000)
    band, st = z["band"][i], z["set"][i]
    r = lambda q: None if not q.any() else {"values": int(q.sum()), "inside %": round(100 * float(ins[q].mean()), 1), "se over games": round(100 * float(np.nanstd((B @ np.bincount(k, ins * q)) / np.maximum(B @ np.bincount(k, q * 1.), 1e-9))), 1),      # noqa: E731
                                            "inside % without game noise": round(100 * without_noise(o[q]), 1), "above the range %": round(100 * float((o[q, 4] > o[q, 3] + 1e-9).mean()), 1), "below %": round(100 * float((o[q, 4] < o[q, 2] - 1e-9).mean()), 1),
                                            "mean width": round(float((o[q, 3] - o[q, 2]).mean()), 3), "two decimals kept": int((o[q, 7] == 0).sum())}
    v = z["v"][i, c]
    return {"all": r(m), "0-5": r(m & (band == 0)), "6-9": r(m & (band == 1)), "10+": r(m & (band == 2)), **{f"P_{n + 1}": r(m & (c == n)) for n in range(5)}, **{f"10+ P_{n + 1}": r(m & (c == n) & (band == 2)) for n in range(5)}, "v3": r(m & (st == 3)), "v4": r(m & (st == 4)),
            **{f"shown {a}-{b}": r(m & (v >= a) & (v < b)) for a, b in ((0, .05), (.05, .25), (.25, .75), (.75, .95), (.95, 1))}, "cut by the time limit": r(m & z["cut"][i]), "exact value known": r(m & (o[:, 5] == 0)), "unproven 0.00 beside undecided values": r(~m)}


def folds(d, k=5):
    u = np.unique(d["game"])
    f = np.random.default_rng(5).permutation(len(u)) % k
    return f[np.searchsorted(u, d["game"])]


def prepare():
    z = data()
    z["low_col"] = np.where(z["band"] == 2, 10, np.where(z["band"] == 1, 6, 0))
    return z


def fit():
    assert not os.path.exists(FROZEN), "already frozen"
    z = prepare()
    d = pack(z, z["fit"])
    F, tries = folds(d), []
    fold_of = {int(g): int(f) for g, f in zip(d["game"], F)}
    zf = np.array([fold_of.get(int(g), -1) for g in z["game"]])
    for form in FORMS:
        for t in (.05, .07, .09, .11, .13):                   # both ends the same share outside; before rounding outward, so the best level is above .05
            o = []
            for k in range(5):
                q = {n: x[F != k] for n, x in d.items()}
                o.append(score(as_rule(form, line(q, form, t), line(q, form, 1 - t)), z, z["fit"] & (zf == k)))
            o = np.concatenate(o)
            m = o[:, 6] > 0
            ins = ((o[:, 4] >= o[:, 2] - 1e-9) & (o[:, 4] <= o[:, 3] + 1e-9))[m]
            tall = z["band"][o[m, 0].astype(int)] == 2
            tries.append({"form": form, "outside per end": t, "inside % without game noise": round(100 * without_noise(o[m]), 1), "10+ / under 10": [round(100 * without_noise(o[m][x]), 1) for x in (tall, ~tall)], "raw %": round(100 * float(ins.mean()), 1), "mean width": round(float((o[m, 3] - o[m, 2]).mean()), 4)})
            print(tries[-1], flush=True)
    good = [x for x in tries if x["inside % without game noise"] >= 90 and min(x["10+ / under 10"]) >= 87] or [max(tries, key=lambda x: x["inside % without game noise"])]
    best = min(good, key=lambda x: x["mean width"])
    f = as_rule(best["form"], line(d, best["form"], best["outside per end"]), line(d, best["form"], 1 - best["outside per end"]))
    J = {"rule": "docs/SHOWN_RANGES_20261224.md; interval() and display() of shown_ranges.py", "chosen on": f"{round(100 * SHARE)}% of the real games of v3 and v4, by 5 parts of whole games: the narrowest with 90% inside (without game noise) in all and at least 87% at 10+ and under 10",
         "chosen": best, "parameters": f, "step": STEP, "two decimals under a width of": LEAST, "tries": tries, "values": len(d["v"]), "real games with an undecided value": int(len(np.unique(d["game"]))), "on the fitted games themselves": table(score(f, z, z["fit"]), z),
         "check, fixed before the other 40% are looked at": "holds if inside (without game noise) is 85 to 95% in all; heights and P_n are reported"}
    json.dump(J, open(FROZEN, "w", newline="\n"), indent=1)
    print(json.dumps({"chosen": best, "parameters": f, "on the fitted games": J["on the fitted games themselves"]["all"]}, indent=1), "\nsha256", hashlib.sha256(open(FROZEN, "rb").read()).hexdigest())


def test():
    assert not os.path.exists(TEST), "tested once already"
    z, J = prepare(), json.load(open(FROZEN))
    o = score(J["parameters"], z, ~z["fit"])
    T = table(o, z)
    i, c = o[:, 0].astype(int), o[:, 1].astype(int)
    old = o.copy()                                            # the ranges the app has now, unrounded and rounded outward
    old[:, 2], old[:, 3] = z["low"][i, c], z["high"][i, c]
    old5 = old.copy()
    old5[:, 2], old5[:, 3] = np.floor(old[:, 2] / STEP + 1e-9) * STEP, np.minimum(1, np.ceil(old[:, 3] / STEP - 1e-9) * STEP)
    x = T["all"]["inside % without game noise"]
    out = {"frozen sha256": hashlib.sha256(open(FROZEN, "rb").read()).hexdigest(), "holds": bool(85 <= x <= 95), "table": T, "present ranges of the app on the same values": {n: {k: table(y, z)[k] for k in ("all", "0-5", "6-9", "10+", "P_2", "P_3", "P_4", "P_5")} for n, y in (("unrounded", old), ("steps of .05", old5))}}
    json.dump(out, open(TEST, "w", newline="\n"), indent=1)
    print(json.dumps(out, indent=1))


def vectors():
    z, f = prepare(), json.load(open(FROZEN))["parameters"]
    rng, V = np.random.default_rng(1), []
    for i in rng.permutation(np.nonzero(z["mid"].any(1))[0])[:40]:
        V.append((z["v"][i], z["cert"][i], int(rng.choice([[0, 5], [6, 9], [10, 17]][z["band"][i]])), np.zeros(5), np.ones(5)))
    for v, cert, low, lo, hi in (((1, 1, .9, .5, .2), (1, 1, 0, 0, 0), 12, (.99, .99, .2, 0, 0), (1, 1, 1, .7, .7)), ((.996, .5, .004, .003, 0), (0, 0, 0, 0, 1), 10, (0,) * 5, (1, 1, 1, 1, 0)), ((.0051, .0051, .005, .004, .001), (0,) * 5, 9, (0,) * 5, (1,) * 5),
                                 ((1, 1, 1, .9949, .9949), (0,) * 5, 0, (0,) * 5, (1,) * 5), ((.5,) * 5, (0,) * 5, 13, (.45,) * 5, (.46,) * 5), ((1, 1, 1, 1, 1), (0,) * 5, 3, (0,) * 5, (1,) * 5)):
        V.append((np.array(v, float), np.array(cert, bool), low, np.array(lo, float), np.array(hi, float)))
    out = []
    for v, cert, low, lo, hi in V:
        s = display(f, v, cert, low, lo, hi)
        out.append({"v": [float(x) for x in v], "certified": [bool(x) for x in cert], "lowest_column": low, "proven_lo": lo.tolist(), "proven_hi": hi.tolist(), "shown": [None if x is None else list(x) for x in s],
                    "unrounded": [list(map(float, interval(f, v[c], c + 1, low, lo[c], hi[c]))) if not cert[c] and .005 < v[c] < .995 else None for c in range(5)]})
    json.dump({"frozen sha256": hashlib.sha256(open(FROZEN, "rb").read()).hexdigest(), "note": "shown: null = two decimals. unrounded: interval() of each undecided value before the order of P_1..P_5 is applied", "vectors": out}, open(VECTORS, "w", newline="\n"), indent=1)
    print(len(out), "vectors;", out[-6:])


if __name__ == "__main__":
    {"fit": fit, "test": test, "vectors": vectors}[sys.argv[1]]()
