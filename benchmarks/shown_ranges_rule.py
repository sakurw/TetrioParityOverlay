"""The rule for undecided P_n (docs/SHOWN_RANGES_20261224.md): the range the app computes already (ContinuationReliability.Low, High), widened to steps of .05. No new numbers are fitted.
The app's ranges were fitted on older data, so all positions of v3 and v4 are a check. The attempt with new lines (shown_ranges.py) was not better and is not used. CPU only.
    shown_ranges_rule.py freeze     compares ways of rounding on 60% of the real games, writes the rule -> results/shown-ranges-rule-20261224.json
    shown_ranges_rule.py check      the rule on the other 40% and on all -> results/shown-ranges-check-20261224.json
    shown_ranges_rule.py vectors    test vectors for C# -> results/shown-ranges-rule-vectors-20261224.json"""
import hashlib
import json
import os
import sys

import numpy as np

import shown_ranges as S

RULE, CHECK, VECTORS = (os.path.join(S.R, f"shown-ranges-{x}-20261224.json") for x in ("rule", "check", "rule-vectors"))
STEP, LEAST, TEXT = .05, .02, {
    "undecided value": "the proof of the app does not certify P_n, and .005 < shown < .995",
    "positions": "ranges only in positions with at least one undecided value; everywhere else two decimals, as before",
    "1 range": "low = min(Low, shown), high = max(High, shown) of ContinuationReliability; inside the proven bounds already",
    "2 unproven 0.00": "in such a position a P_n that is not certified and shown <= .005 gets a range too, by the same Low and High; at least 0.00 - 0.05 after rounding",
    "3 two decimals": "certified values, and values shown >= .995",
    "4 order": "from P_4 down to P_1: low_n = max(low_n, min(low_(n+1), shown_n)), high_n = max(high_n, high_(n+1)); a value with two decimals counts as low = high = shown. Then from P_2 to P_5: high_n = max(min(high_n, high_(n-1)), shown_n)",
    "5 narrow": "if high - low < .02: two decimals (only for undecided values, not for an unproven 0.00)",
    "6 rounding": "low down, high up to a multiple of .05 (a value within 1e-9 of a multiple stays there)"}


def display(v, cert, low, high, up=np.ceil, down=np.floor):
    """5 values each; None = two decimals, else (low, high)."""
    mid = [not cert[c] and .005 < v[c] < .995 for c in range(5)]
    out = [None] * 5
    if not any(mid):
        return out
    raw = [(min(low[c], v[c]), max(high[c], v[c])) if mid[c] or not cert[c] and v[c] <= .005 else None for c in range(5)]
    e = lambda c: raw[c] or (v[c], v[c])      # noqa: E731
    for c in range(3, -1, -1):
        if raw[c]:
            raw[c] = (max(raw[c][0], min(e(c + 1)[0], v[c])), max(raw[c][1], e(c + 1)[1]))
    for c in range(1, 5):
        if raw[c]:
            raw[c] = (raw[c][0], max(min(raw[c][1], e(c - 1)[1]), v[c]))
    for c in range(5):
        if raw[c] and (raw[c][1] - raw[c][0] >= LEAST or not mid[c]):
            a, b = down(raw[c][0] / STEP + 1e-9) * STEP, up(raw[c][1] / STEP - 1e-9) * STEP
            if b - a < STEP / 2:
                a, b = np.floor(raw[c][0] / STEP + 1e-9) * STEP, np.floor(raw[c][0] / STEP + 1e-9) * STEP + STEP
            out[c] = (round(float(max(a, 0)), 2), round(float(min(b, 1)), 2))
    return out


def score(z, sel, **k):
    out = []
    for i in np.nonzero(sel & z["mid"].any(1) & z["player"])[0]:
        s = display(z["v"][i], z["cert"][i], z["low"][i], z["high"][i], **k)
        for c in range(5):
            if z["mid"][i, c] or s[c]:
                a, b = s[c] or (z["v"][i, c] - .01, z["v"][i, c] + .01)
                out.append((i, c, a, b, z["ref"][i, c], z["se"][i, c], z["mid"][i, c], s[c] is not None))
    return np.array(out, float)


def freeze():
    z, T = S.prepare(), {}
    for n, k in (("outward", {}), ("nearest", dict(up=lambda x: np.floor(x + .5), down=lambda x: np.floor(x + .5)))):
        T[n] = S.table(score(z, z["fit"], **k), z)["all"]
        print(n, T[n])
    model = os.path.join(S.R, "m2", "candidates", "next", "final-W5", "reliability.json")
    json.dump({"rule": TEXT, "step": STEP, "least width": LEAST, "source of Low and High": "reliability.json of W5", "sha256 of it": hashlib.sha256(open(model, "rb").read()).hexdigest(), "rounding compared on 60% of the real games": T, "taken": "outward: the promise is 9 of 10, nearest may cut below it"},
              open(RULE, "w", newline="\n"), indent=1)
    print("sha256", hashlib.sha256(open(RULE, "rb").read()).hexdigest())


def check():
    z = S.prepare()
    out = {"rule sha256": hashlib.sha256(open(RULE, "rb").read()).hexdigest(), "other 40% of the real games": S.table(score(z, ~z["fit"]), z), "all of v3 and v4": S.table(score(z, z["fit"] | True), z)}
    v, ref, u = z["v"], z["ref"], z["mid"].any(1) & z["player"]
    d = np.floor(v * 100 + .5) / 100
    r = lambda q: None if not q.any() else {"values": int(q.sum()), "reference rounds to the shown 2 decimals %": round(100 * float((np.abs(ref - d) <= .0050001)[q].mean()), 1), "off by more than .02 %": round(100 * float((np.abs(ref - d) > .02)[q].mean()), 1)}      # noqa: E731
    k = u[:, None] & ~z["mid"]
    out["decided values inside undecided positions"] = {"certified": r(k & z["cert"]), **{f"not certified, shown >= .995, {n}": r(q) for n, q in [("all", k & ~z["cert"] & (v >= .995))] + [(f"P_{c + 1}", k & ~z["cert"] & (v >= .995) & (np.arange(5) == c)) for c in range(5)]}, "not certified, shown <= .005": r(k & ~z["cert"] & (v <= .005))}
    json.dump(out, open(CHECK, "w", newline="\n"), indent=1)
    for n, t in out.items():
        print("##", n)
        [print("  ", a, b) for a, b in (t.items() if isinstance(t, dict) else [("", t)])]


def vectors():
    z, V = S.prepare(), []
    for i in np.random.default_rng(1).permutation(np.nonzero(z["mid"].any(1))[0])[:50]:
        V.append((z["v"][i], z["cert"][i], z["low"][i], z["high"][i]))
    for x in (((1, 1, .9, .5, .2), (1, 1, 0, 0, 0), (1, 1, .7, .31, .1), (1, 1, .97, .7, .45)), ((.996, .5, .004, .003, 0), (0, 0, 0, 0, 1), (.9, .3, 0, 0, 0), (1, .8, .03, .06, 0)), ((.0051, .0051, .005, .004, .001), (0,) * 5, (0,) * 5, (.011, .012, .013, .014, .015)),
              ((1, 1, 1, .9949, .9949), (0,) * 5, (.99, .99, .99, .985, .98), (1,) * 5), ((.5,) * 5, (0,) * 5, (.45, .4, .35, .3, .25), (.55, .6, .65, .7, .75)), ((1,) * 5, (0,) * 5, (.9,) * 5, (1,) * 5), ((.6, .5, .4, .3, .2), (0,) * 5, (.55, .45, .4, .25, .15), (.65, .55, .45, .35, .25))):
        V.append(tuple(np.array(y, float) for y in x))
    out = [{"shown": [float(y) for y in v], "certified": [bool(y) for y in c], "Low": [float(y) for y in a], "High": [float(y) for y in b], "display": [None if y is None else list(y) for y in display(v, c > 0, a, b)]} for v, c, a, b in V]
    for x in out:                                             # what every range must fulfil
        q = [y or [v, v] for y, v in zip(x["display"], x["shown"])]
        assert all(0 <= a <= v + 1e-9 and v - 1e-9 <= b <= 1 for (a, b), v in zip(q, x["shown"]))
        assert all(q[i][0] >= q[i + 1][0] - .05 - 1e-9 and q[i][1] >= q[i + 1][1] - .05 - 1e-9 for i in range(4))
    json.dump({"rule sha256": hashlib.sha256(open(RULE, "rb").read()).hexdigest(), "note": "display: null = two decimals", "vectors": out}, open(VECTORS, "w", newline="\n"), indent=1)
    print(len(out), "vectors", *[x["display"] for x in out[-7:]], sep="\n")


if __name__ == "__main__":
    {"freeze": freeze, "check": check, "vectors": vectors}[sys.argv[1]]()
