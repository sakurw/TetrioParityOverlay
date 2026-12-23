"""Judges refined values on v3's tall positions by results/refined-v3-rule-20261224.json (development data), and counts what the app's prover certifies with more time.
CPU, numpy. Verdicts by the frozen functions of acceptance_v3.py (limits, judge); nothing of v3 is changed.
    refined_v3_judge.py [stronger.npz]   -> results/refined-v3-20261224.json      (stronger.npz: wins [1600, 5], games [1600] of player B, as acceptance_v3_extra.stronger reads it)
Inputs: results/m2/refined-v3/v3_P<n>.npz (m6_refine_b2.py on the L4), prove-<ms>.tsv (AcceptanceApp prove, one thread per state, P_1..P_3)."""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

strong = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = sys.argv[:1]
import acceptance_v3 as V
import refine_b2_score as B2
import refine_b_score as S
import refit_w5 as W

D, R3 = V.D, "results/m2/refined-v3/"
rule = json.load(open("results/refined-v3-rule-20261224.json", encoding="utf-8"))
z = json.load(open(V.FROZEN))
s = dict(np.load(os.path.join(D, "states.npz")))
N, w, game, band, minh, hold = len(s["w"]), s["w"], s["game"], s["band"], s["minh"], s["after_hold"]
lo, hi, _, _ = V.R.bounds(N, True)
play = {p["name"]: dict(np.load(os.path.join(D, f"play-{p['name']}.npz"))) for p in z["players"]}
head = [p["name"] for p in z["players"] if p["table"] == "headline"]
X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D, "shown-candidate.tsv"))]
v, cert = (np.array([[float(y) for y in x[c:c + 5]] for x in X]) for c in (3, 18))
L0 = V.limits([play[n] for n in head], lo, hi, .05)
k0 = V.judge(v, L0, lo, hi)
off = json.load(open("results/acceptance-v3.json"))["tables"]["headline: one assigned player per state"]["all"]
assert all(np.bincount(k0[:, n], minlength=6).tolist() == off[f"P{n + 1}"]["counts"] for n in range(5)), "the verdicts differ from the official report"
rate, G = np.full((N, 5), np.nan), np.zeros(N, int)
for n in head:
    i = play[n]["games"] > 0
    rate[i], G[i] = (play[n]["wins"] / np.maximum(play[n]["games"], 1)[:, None])[i], play[n]["games"][i]
top = np.array([[1 - V.R.lower(g - round(x * g), g, .05) if g else 1 for x in r] for r, g in zip(rate, G)])
tall = band >= 1
ix = np.nonzero(tall)[0]
fit = json.load(open(W.O + "fit.json"))
a4 = json.load(open("results/refiner-b2-20261224.json"))["P"]["P4"]["coefficients (a, b) per structure"]


def raw(n):
    R = S.Raw(f"{R3}v3_P{n}.npz")
    q = R.z
    for k_, fill in {"valid": False, "spin": False, "fin": False, "v128": np.nan, "P1": np.nan, "N1": -9, "A1": False}.items():
        q[k_] = np.concatenate([q[k_], np.full((q[k_].shape[0], 1, *q[k_].shape[2:]), fill, q[k_].dtype)], 1)
    for k_, fill in (("PL", np.nan), ("NL", -9)):
        x = np.concatenate([q[k_], np.full((1, q[k_].shape[1], 1, *q[k_].shape[3:]), fill, q[k_].dtype)], 2)
        q[k_] = np.concatenate([x, x], 0)
    assert R.N == len(ix)
    return R, {m: R.answer(1, "split", False, None, 16, m)[0] for m in (1, 2, 4)}


RAW = {n: raw(n) for n in (2, 3, 4, 5)}
J = {"rule sha256": __import__("hashlib").sha256(open("results/refined-v3-rule-20261224.json", "rb").read()).hexdigest(), "positions at 6+": int(tall.sum()),
     "root value of the L4 against the shown search value is not compared here (the shown value has the mix and the proof); mean abs difference of the L4 root value to the shown P_5 where no layer is certified":
         round(float(np.abs(RAW[5][0].z["p0"] - v[ix, 4])[(cert[ix] == 0).all(1)].mean()), 4)}
# ---------------- the three values ----------------
f5 = W.w5((v.copy(), np.where(cert > 0, v, 1.0), minh), {n: fit[f"P{n}"]["used"] for n in (4, 5)})


def product(depth, shifts=True, base=None):
    """Refined product: depth = {n: m}. shifts: the adopted corrections (P_4 own shift for its depth, P_5 the W5 shift)."""
    r = (f5 if shifts else v).copy() if base is None else base.copy()
    for n, m in depth.items():
        x = RAW[n][1][m].copy()
        if shifts and n == 4:
            x = B2.apply(x, (a4[f"m{m}"][0], 1.0))
        if shifts and n == 5:
            x = np.maximum(x, W.move(x, fit["P5"]["used"], minh[ix]))
        use = (cert[ix, n - 1] == 0) & (v[ix, n - 1] < .95)
        r[ix[use], n - 1] = x[use]
    return np.minimum.accumulate(r, 1)


VAL = {"first W45": v, "first W5": f5, "refined (rule: P_2 m1, P_3 - P_5 m4, adopted shifts)": product({2: 1, 3: 4, 4: 4, 5: 4}),
       "refined m1 for all, adopted shifts": product({2: 1, 3: 1, 4: 1, 5: 1}), "refined m2 for P_3 - P_5, adopted shifts": product({2: 1, 3: 2, 4: 2, 5: 2}),
       "refined, no shift at all (on first W45)": product({2: 1, 3: 4, 4: 4, 5: 4}, shifts=False), "refined P_3 - P_5 only (P_2 stays the first value)": product({3: 4, 4: 4, 5: 4}), "refined P_2 only": product({2: 1})}
ng = game.max() + 1
mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]


def share(x, sel):
    ww = w * sel
    b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
    return [round(100 * float((ww * x).sum() / max(ww.sum(), 1e-12)), 2), round(100 * float(b.std()), 2)]


GROUPS = {"6+": tall, "6-9": band == 1, "10+": band == 2, "6+, start of a piece": tall & (hold == 0), "6+, after HOLD": tall & (hold == 1), "all positions": band >= 0}


def table(L, label):
    T = {}
    K = {nm: V.judge(x, L, lo, hi) for nm, x in VAL.items()}
    mid = (v > .005) & (v < .995) & tall[:, None]
    for nm, x in VAL.items():
        k = K[nm]
        o = V.left_out(k, x, hi)
        good = ((k != 1) & (k != 5)).all(1)
        d2 = np.floor(x * 100 + .5) / 100
        over = (d2 - .005) > hi + 1e-6
        t = {g: {"some value wrong": share((k == 1).any(1), sel), "goal: all five right to 2 decimals": share(((k == 0) | (k == 2)).all(1), sel), "1a": share(good, sel & ~o), "1b": share(good, sel), "some value not testable": share((k == 5).any(1), sel)} for g, sel in GROUPS.items()}
        t["wrong values at 6+ by P_n"] = [int((tall & (k[:, n] == 1)).sum()) for n in range(5)]
        t["not testable at 6+ by P_n"] = [int((tall & (k[:, n] == 5)).sum()) for n in range(5)]
        t["mid values at 6+ (first value .005 - .995): mean of value - player's rate, rmse (noise removed), by P_n"] = [[round(float((x - rate)[mid[:, n], n].mean()), 4), round(float(np.sqrt(max((((x - rate) ** 2 - rate * (1 - rate) / np.maximum(G - 1, 1)[:, None])[mid[:, n], n]).mean(), 0))), 4)] for n in range(1, 5)]
        t["too high against a proven upper bound at 6+: values by P_n, largest excess"] = [[int((tall & over[:, n]).sum()) for n in range(5)], round(float(np.where(over & tall[:, None], d2 - hi, 0).max()), 3)]
        t["more than .02 above the player's 95% upper limit, no proof, at 6+ by P_n"] = [int((tall & (x[:, n] > top[:, n] + .02) & (x[:, n] <= hi[:, n] + .005) & (hi[:, n] - lo[:, n] > 1e-4)).sum()) for n in range(5)]
        T[nm] = t
    a_, b_ = (K["refined (rule: P_2 m1, P_3 - P_5 m4, adopted shifts)"] == 1).any(1), (K["first W5"] == 1).any(1)
    ww = w * tall
    d = (mult * ww * (a_ * 1.0 - b_)).sum(1) / (mult * ww).sum(1)
    c_ = (K["first W45"] == 1).any(1)
    d45 = (mult * ww * (a_ * 1.0 - c_)).sum(1) / (mult * ww).sum(1)
    T["refined minus first W5, some value wrong at 6+ (points, se)"] = [round(100 * float((ww * (a_ * 1.0 - b_)).sum() / ww.sum()), 2), round(100 * float(d.std()), 2)]
    T["refined minus first W45 (points, se)"] = [round(100 * float((ww * (a_ * 1.0 - c_)).sum() / ww.sum()), 2), round(100 * float(d45.std()), 2)]
    T["lever dropped (less than 1.0 point below first W5)"] = bool(T["refined minus first W5, some value wrong at 6+ (points, se)"][0] > -1.0)
    kr, kf = K["refined (rule: P_2 m1, P_3 - P_5 m4, adopted shifts)"], K["first W5"]
    T["values at 6+ by P_n: wrong before and fixed / newly wrong (refined against first W5)"] = [[int((tall & (kf[:, n] == 1) & (kr[:, n] != 1)).sum()), int((tall & (kf[:, n] != 1) & (kr[:, n] == 1)).sum())] for n in range(5)]
    print("\n" + label)
    for nm in VAL:
        t = T[nm]
        print(f"  {nm:58s} wrong 6+ {t['6+']['some value wrong']} | 6-9 {t['6-9']['some value wrong'][0]} | 10+ {t['10+']['some value wrong'][0]} | goal all {t['all positions']['goal: all five right to 2 decimals'][0]} | wrong by P {t['wrong values at 6+ by P_n']} | too high {t['too high against a proven upper bound at 6+: values by P_n, largest excess']}")
    print("  refined - first W5:", T["refined minus first W5, some value wrong at 6+ (points, se)"], " refined - first W45:", T["refined minus first W45 (points, se)"], " dropped:", T["lever dropped (less than 1.0 point below first W5)"])
    return T, K


J["with the limits of v3 (run15's games)"], K0 = table(L0, "limits of v3")
if strong and os.path.exists(strong):
    q = np.load(strong)
    L1 = np.maximum(L0, V.limits([{"wins": q["wins"], "games": q["games"]}], lo, hi, .01))
    J["with L raised by player B's supplement"], _ = table(L1, "L raised by B")
    J["supplement: positions with games of B"] = int((q["games"] > 0).sum())

# ---------------- the prover with more time (P_1 .. P_3) ----------------
P = {}
for ms in (250, 1000, 4000):
    f = f"{R3}prove-{ms}.tsv"
    if not os.path.exists(f):
        continue
    l, h, ok = np.zeros((N, 5)), np.ones((N, 5)), np.zeros(N, bool)
    for line in open(f):
        x = line.split("\t")
        if len(x) >= 11:
            l[int(x[0])], h[int(x[0])], ok[int(x[0])] = [float(y) for y in x[1:6]], [float(y) for y in x[6:11]], True
    ex = (h - l <= 1e-4) & ok[:, None] & tall[:, None]
    assert ((l <= hi + 1e-6) & (h >= lo - 1e-6))[ok].all(), "a short proof contradicts the long ones"
    r = {"positions proved": int((ok & tall).sum()), "certified exactly by P_n (1-3)": [int(ex[:, n].sum()) for n in range(3)], "certified by the display (60 ms) by P_n": [int((tall & (cert[:, n] > 0)).sum()) for n in range(3)],
         "new against the display by P_n": [int((ex[:, n] & (cert[:, n] == 0)).sum()) for n in range(3)], "upper bound below 1 without an exact value, by P_n": [int((ok & tall & ~ex[:, n] & (h[:, n] < .995)).sum()) for n in range(3)],
         "mid values of the display (.005 - .995, not certified) settled exactly, by P_n": [int((ex[:, n] & (cert[:, n] == 0) & (v[:, n] > .005) & (v[:, n] < .995)).sum()) for n in range(3)],
         "of all such mid values": [int((tall & (cert[:, n] == 0) & (v[:, n] > .005) & (v[:, n] < .995)).sum()) for n in range(3)]}
    for nm in ("first W5", "refined (rule: P_2 m1, P_3 - P_5 m4, adopted shifts)"):
        x = VAL[nm].copy()
        x[ok] = np.minimum.accumulate(np.clip(x[ok], l[ok], np.maximum(l[ok], h[ok])), 1)
        k = V.judge(x, L0, lo, hi)
        kb = K0[nm]
        r[f"{nm}, clipped into these bounds: some value wrong at 6+, before -> after"] = [share((kb == 1).any(1), tall)[0], share((k == 1).any(1), tall)[0]]
        r[f"{nm}: wrong values fixed by P_n, values moved by more than .005 by P_n, largest move"] = [[int((tall & (kb[:, n] == 1) & (k[:, n] != 1)).sum()) for n in range(5)], [int((tall & (np.abs(x - VAL[nm])[:, n] > .005)).sum()) for n in range(5)], round(float(np.abs(x - VAL[nm])[tall].max()), 3)]
        r[f"{nm}: goal at 6+ before -> after"] = [share(((kb == 0) | (kb == 2)).all(1), tall)[0], share(((k == 0) | (k == 2)).all(1), tall)[0]]
    P[f"{ms} ms"] = r
    print(f"prover {ms} ms:", {a: b for a, b in r.items()})
J["prover with more time (one thread per position, P_1 - P_3)"] = P
json.dump(J, open("results/refined-v3-20261224.json", "w", newline="\n"), indent=1, default=float)
print("written")
