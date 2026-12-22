"""Reliability of every shown P_n (docs/patches/README_RELIABILITY_20261223.md): fit, held-out check, install.
    reliability_fit.py states <folder>                    the 1,500 tall states of the error anatomy as 49-byte records -> <folder>/anat49.bin
    reliability_fit.py fit <folder> <weights>             reads <folder>/R-<weights>-acc.tsv and -anat.tsv (ContinuationRuntime.Bench reliability-dump of
                                                          acceptance/states49.bin and anat49.bin); writes <folder>/reliability-<weights>.json
    reliability_fit.py fixture <folder> <weights> <tools/ContinuationRuntime.Tests/Fixtures/reliability>
    reliability_fit.py refit <model folder> [--work <folder>] [--top <reliability-test.json>]     all of it for one model folder: build, values of
                                                          every state, fit, install. Needed after every change of the weights or of "shownValue"
                                                          (the runtime refuses the old file then). About 5 minutes on 4 to 6 threads. A for an unproven 1.00
                                                          stays off until --top names a reliability_test.py result for exactly this kind of value
    reliability_fit.py install <reliability.json> <model folder>     copies it and adds its SHA-256 to model.json ("reliability")
Error = shown value - best player. The best of the players is chosen on one half of the games and measured on the other half, so luck does
not count. A player's rate is a LOWER BOUND of the optimum: "too high" can be tested, "too low" only as far as the players are good.

Classes (rules fixed here, numbers fitted):
  A  2 decimals: the proof leaves at most .005 to either side; or shown 1.00 without a proof: P_2..P_5, search not cut, raw value >= 1 - TOP.
     top_allowed[n - 1][band] (min height 0-5, 6-9, 10+) can switch the second part off (reliability_test.py).
     Nothing else: P_1 without a proof, 0.00 without a proof and everything between are never A.
     A 1.00 below such a value is A too, because P_n >= P_(n + 1) (added after the test of the other rules, by logic, not fitted).
  B  the 90% range lies within .05 of the shown value.      C  the rest.
90% range: value + s * [q05, q95] inside the proven bounds; s = exp(c . x), x = FEATURES, one set of numbers per finished step of the search.
s is fitted as the spread that is left when the known noise of the games is taken away; q05 / q95 (P_1, P_2 | P_3..P_5) are held-out quantiles, split by game, of
the values whose noise is below s / 2: with more noise a range that is too narrow would not be noticed."""
import glob
import hashlib
import json
import os
import shutil
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOP, HALF_B, FOLDS, LARGEST, LOW_N = 1e-3, .05, 5, float(np.log(.3)), .1
FEATURES = ["n=1", "n=2", "n=3", "n=4", "n=5", "ln(v(1-v)+.001)", "its square", "v", "ln(|v - step before|+.003)", "ln(|v - children of the root|+.003)", "free cells / 100"]
# steps: 0 children of the root, 1 beam 8 with 3 NEXT, 2 the full beam


def anatomy():
    import error_anatomy as E
    return E


def shapes(rows):
    occ = (rows[:, :, None].astype(int) >> np.arange(10)) & 1
    h = (occ * np.arange(1, 21)[None, :, None]).max(1)
    return h.min(1), (20 - h).sum(1)


def features(step, V, n, free):
    """V: raw values by step [3][N, 5]; n: 0..4."""
    v = V[step][:, n]
    a = np.log(v * (1 - v) + 1e-3)
    d = [np.log(np.abs(v - V[k][:, n]) + .003) if step > 0 else np.full(len(v), np.log(.003)) for k in (max(step - 1, 0), 0)]
    return np.stack([np.full(len(v), float(k == n)) for k in range(5)] + [a, a * a, v, *d, free / 100], 1)


def fit_scale(F, r2, nv, lam=2.0):
    """ln s = F w: maximum likelihood of residuals with variance s^2 + nv (Fisher scoring), ridge around a common intercept."""
    mu, sd = F[:, 5:].mean(0), F[:, 5:].std(0) + 1e-6
    X = np.concatenate([np.ones((len(F), 1)), F[:, :5], (F[:, 5:] - mu) / sd], 1)
    R = lam * np.eye(X.shape[1])
    R[0, 0] = 1e-6
    w = np.zeros(X.shape[1])
    w[0] = -2.5
    var = lambda w: np.exp(np.clip(2 * (X @ w), -18, 0))      # noqa: E731
    cost = lambda w: (lambda t: (np.log(t) + r2 / t).sum() / 2 + w @ R @ w / 2)(var(w) + nv)      # noqa: E731
    c = cost(w)
    for _ in range(200):
        s = var(w)
        t = s + nv
        a = s / t
        d = np.linalg.solve((X * (2 * a ** 2)[:, None]).T @ X + R, X.T @ (a * (1 - r2 / t)) + R @ w)
        k = 1.0
        while k > 1e-4 and cost(w - k * d) > c:
            k /= 2
        if k <= 1e-4:
            break
        w = w - k * d
        n = cost(w)
        if c - n < 1e-7:
            break
        c = n
    b = w[6:] / sd
    return np.r_[w[1:6] + w[0] - b @ mu, b]


def scale(F, w):
    """At least LOW_N for P_1 and P_2: without a proof they are often right or wrong by a half, and there are few of them."""
    return np.maximum(np.exp(np.clip(F @ w, -9, LARGEST)), np.where(F[:, 0] + F[:, 1] > 0, LOW_N, 0))


def labels():
    """Two sets of states: value of the best player and its noise variance [N, 5] (0 = exact), game number, which cells may be used."""
    import acceptance as A
    import acceptance_report as R
    E = anatomy()
    P = "ijlostz"
    ids, key = {}, {}
    for line in open(os.path.join(HERE, "results", "m2", "boards_full.jsonl"), encoding="utf-8"):      # ids stay in memory
        e = json.loads(line)
        g = ids.setdefault(e["id"], len(ids))
        if len(e["next"]) >= 5:
            r = (list(e["rows"]) + [0] * 20)[:20]
            key.setdefault((tuple(r), 7 if e["hold"] is None else P.index(e["hold"]), P.index(e["cur"]), *[P.index(c) for c in e["next"][:5]]), g)
    z = A.load()
    N, rec = len(z["rec"]), z["rec"]
    r = R.reference(N)
    ex = r["hi"] - r["lo"] <= 1e-4
    acc = dict(rows=rec["rows"], w=z["w"], band=z["band"], m=np.where(ex, (r["lo"] + r["hi"]) / 2, np.clip(r["m"], r["lo"], r["hi"])), nv=np.where(ex, 0, r["se"] ** 2), exact=ex, first=True,
               game=np.array([key[(tuple(x["rows"].tolist()), int(x["hold"]), *x["w"].tolist())] for x in rec]))
    T = E.test_states()
    G = []
    for tags in (("test", "more"), ("p10",), ("pavg",), ("p9wide",)):
        g = [[] for _ in range(1500)]
        for t in tags:
            for f in sorted(glob.glob(os.path.join(E.D, f"{t}-?-*.npz"))):
                if "tmp" not in f:
                    q = np.load(f)
                    for s, y in zip(q["state"], q["y"]):
                        g[s].append(y)
        G.append([np.array(x) if len(x) >= 8 else None for x in g])
    m, nv = np.zeros((1500, 5)), np.zeros((1500, 5))
    for i in range(1500):
        h = [(x[::2], x[1::2]) for x in (g[i] for g in G) if x is not None]
        for n in range(5):
            for u in (0, 1):
                y = h[int(np.argmax([x[u][:, n].mean() for x in h]))][1 - u][:, n]
                m[i, n] += y.mean() / 2
                nv[i, n] += (y.var(ddof=1) * (len(y) - 1) + .02) / (len(y) + 3) / len(y) / 4      # .02: a few games without a loss are not exact
    ana = dict(rows=T["rows"].astype(np.uint16), w=np.ones(1500), band=None, m=m, nv=nv, exact=np.zeros((1500, 5), bool), first=False,
               game=np.array([key[(tuple(T["rows"][i].tolist()), int(T["hold"][i]), *T["win"][i].tolist())] for i in range(1500)]))
    return acc, ana


def read(path):
    d = np.loadtxt(path)
    d = d[np.argsort(d[:, 0])]
    return [d[:, 1 + 5 * k:6 + 5 * k] for k in range(3)], d[:, 16:21], d[:, 21:26]


def quantile(x, q, w=None):
    o = np.argsort(x)
    c = np.cumsum(np.ones(len(x)) if w is None else w[o])
    return float(x[o][min(np.searchsorted(c, q * c[-1]), len(x) - 1)])


def ranges(v, s, q, lo, hi):
    return np.clip(v + q[0] * s, lo, np.maximum(hi, lo)), np.clip(v + q[1] * s, lo, np.maximum(hi, lo))


def classes(step, raw, shown, n, low, high, lo, hi):
    a = (shown - lo <= .005 + 1e-9) & (hi - shown <= .005 + 1e-9)
    if n >= 1 and step == 2:
        a |= (raw >= 1 - TOP) & (hi >= 1 - 1e-9)
    b = np.maximum(shown - low, high - shown) <= HALF_B
    return np.where(a, 0, np.where(b, 1, 2)), a & ((shown - lo > .005 + 1e-9) | (hi - shown > .005 + 1e-9))


def trainer_states():
    """The trainer's validation and mix-fitting states (m6_fit.py): they must not take part in a refit."""
    import torch
    out = set()
    for f in ("fit-val-vote.pt", "fit-cal.pt"):
        d = torch.load(os.path.join(HERE, "results", "m2", "m6", "exact", f), map_location="cpu", weights_only=False)
        out |= {r.astype(np.int32).tobytes() + bytes([int(h)]) + bytes(w.tolist()) for r, h, w in zip(d["rows"].numpy(), d["hold"], d["win"].numpy().astype(np.uint8))}
    return out


def fit(folder, name, without=()):
    acc, ana = labels()
    if without:
        T = anatomy().test_states()
        drop = np.array([r.astype(np.int32).tobytes() + bytes([int(h)]) + bytes(w.tolist()) in without for r, h, w in zip(T["rows"], T["hold"], T["win"].astype(np.uint8))])
        ana["m"][drop] = np.nan
        print("anatomy states left out because the trainer uses them:", int(drop.sum()))
    for d, s in ((acc, "acc"), (ana, "anat")):
        d["V"], d["lo"], d["hi"] = read(os.path.join(folder, f"R-{name}-{s}.tsv"))
        d["minh"], d["free"] = shapes(d["rows"])
        d["band"] = np.digitize(d["minh"], [6, 10])
    games = np.unique(np.r_[acc["game"], ana["game"]])
    fold = dict(zip(games.tolist(), (np.random.default_rng(20261223).permutation(len(games)) % FOLDS).tolist()))
    out = {"features": FEATURES, "top": TOP, "top_allowed": [[n > 0] * 3 for n in range(5)], "half_b": HALF_B, "largest_s": .3, "least_s_n12": LOW_N, "steps": []}
    print("states", len(acc["m"]), len(ana["m"]), "games", len(games), "in both sets", len(np.intersect1d(acc["game"], ana["game"])))
    for step in (0, 1, 2):
        # every cell without a proof; the aim-5 games of the anatomy give up lower P_n when P_5 is small, so P_3 / P_4 count there only when the player still makes 5
        C = []
        for d in (acc, ana):
            for n in range(5):
                raw = d["V"][step][:, n]
                v = np.clip(raw, d["lo"][:, n], np.maximum(d["hi"][:, n], d["lo"][:, n]))
                use = ~np.isnan(d["m"][:, n]) & (np.maximum(v - d["lo"][:, n], d["hi"][:, n] - v) > .005)
                if not d["first"]:
                    use &= (n == 4) | (n >= 2) & (d["m"][:, 4] > .5)
                i = np.nonzero(use)[0]
                C.append(dict(F=features(step, d["V"], n, d["free"])[i], raw=raw[i], v=v[i], m=d["m"][i, n], nv=np.nan_to_num(d["nv"][i, n]), lo=d["lo"][i, n], hi=d["hi"][i, n], n=np.full(len(i), n), w=d["w"][i],
                              acc=np.full(len(i), d["first"]), band=d["band"][i], exact=d["exact"][i, n], fold=np.array([fold[g] for g in d["game"][i].tolist()]), game=d["game"][i]))
        c = {k: np.concatenate([x[k] for x in C]) for k in C[0]}
        e = c["m"] - c["v"]
        mid = c["raw"] < 1 - TOP                                       # the values that get a range; above it the class rests on lost games
        s = np.empty(len(e))
        for f in range(FOLDS):
            t = mid & (c["fold"] != f)
            s[c["fold"] == f] = scale(c["F"][c["fold"] == f], fit_scale(c["F"][t], e[t] ** 2, c["nv"][t]))
        z = e / np.sqrt(s ** 2 + c["nv"])
        clear = np.sqrt(c["nv"]) < s / 2
        q = np.empty((len(e), 2))
        groups = [mid & clear & (c["n"] <= 1), mid & clear & (c["n"] >= 2)]      # P_1, P_2 | P_3..P_5
        for g, few in zip(groups, (True, False)):
            for f in range(FOLDS):                                      # the quantiles come from the other folds too
                t = g & (c["fold"] != f)
                q[(c["fold"] == f) & ((c["n"] <= 1) == few)] = quantile(z[t], .05), quantile(z[t], .95)
        w = fit_scale(c["F"][mid], e[mid] ** 2, c["nv"][mid])
        out["steps"].append({"weights": [float(f"{x:.6g}") for x in w], "q05": [round(quantile(z[g], .05), 4) for g in groups], "q95": [round(quantile(z[g], .95), 4) for g in groups]})
        low, high = ranges(c["v"], s, (q[:, 0], q[:, 1]), c["lo"], c["hi"])
        noise = 1.645 * np.sqrt(c["nv"])
        side = lambda a, b: np.sqrt((a - c["v"]) ** 2 + b ** 2)      # noqa: E731
        ec = np.clip(c["m"], c["lo"], np.maximum(c["hi"], c["lo"])) - c["v"]      # the truth is in the proven bounds: a mean of games above 1 is noise
        inside = (ec >= -side(low, noise) - 1e-9) & (ec <= side(high, noise) + 1e-9)
        k = np.empty(len(e), int)
        for n in range(5):
            i = c["n"] == n
            k[i] = classes(step, c["raw"][i], c["v"][i], n, low[i], high[i], c["lo"][i], c["hi"][i])[0]
        print(f"\nstep {step}: cells {mid.sum()}, q {out['steps'][-1]['q05']} {out['steps'][-1]['q95']}")
        for g, sel in (("all", mid), *((f"P{n + 1}", mid & (c["n"] == n)) for n in range(5)), *((f"min height {'0-5 6-9 10+'.split()[b]}", mid & (c["band"] == b)) for b in range(3)), ("acceptance", mid & c["acc"]), ("anatomy", mid & ~c["acc"]),
                       ("little noise", mid & clear), ("  6-9", mid & clear & (c["band"] == 1)), ("  10+", mid & clear & (c["band"] == 2)), *((f"  P{n + 1}", mid & clear & (c["n"] == n)) for n in range(5)), ("class B", mid & (k == 1)), ("class C", mid & (k == 2)), ("class C, clear", mid & clear & (k == 2))):
            if sel.sum() < 5:
                continue
            j = np.argsort(s[sel])
            half = [np.sqrt(max((e[sel][x] ** 2 - c["nv"][sel][x]).mean(), 0)) for x in np.array_split(j, 4)]
            print(f"  {g:16s} n {sel.sum():4d} inside the 90% range {inside[sel].mean():.3f}  below {(ec < -side(low, noise) - 1e-9)[sel].mean():.3f} above {(ec > side(high, noise) + 1e-9)[sel].mean():.3f}  rmse {np.sqrt(max((e[sel] ** 2 - c['nv'][sel]).mean(), 0)):.3f} predicted {np.sqrt((s[sel] ** 2).mean()):.3f}"
                  f"  by quarter of s: real " + " ".join(f"{x:.3f}" for x in half) + " predicted " + " ".join(f"{np.sqrt((s[sel][x] ** 2).mean()):.3f}" for x in np.array_split(j, 4)) + f"  |error| > .05 (noise in) {(np.abs(ec[sel]) > .05 + noise[sel]).mean():.3f}")
        if step < 2:
            continue
        # share of the classes in real play, from the acceptance states
        print("\nshare of real positions (weights of the replay population), full search:  A proven / A shown 1.00 (where top_allowed permits it) / B / C")
        for g, sel in (("all", acc["band"] >= 0), ("0-5", acc["band"] == 0), ("6-9", acc["band"] == 1), ("10+", acc["band"] == 2)):
            row = []
            for n in range(5):
                raw, lo, hi = acc["V"][2][:, n], acc["lo"][:, n], np.maximum(acc["hi"][:, n], acc["lo"][:, n])
                v = np.clip(raw, lo, hi)
                a, b = ranges(v, scale(features(2, acc["V"], n, acc["free"]), w), (out["steps"][2]["q05"][n >= 2], out["steps"][2]["q95"][n >= 2]), lo, hi)
                cl, top = classes(2, raw, v, n, a, b, lo, hi)
                row.append(" / ".join(f"{100 * (acc['w'] * sel * x).sum() / (acc['w'] * sel).sum():.1f}" for x in ((cl == 0) & ~top, top, cl == 1, cl == 2)))
            print(f"  {g:4s} " + "  |  ".join(f"P{n + 1} {x}" for n, x in enumerate(row)))
        i = np.nonzero(~mid & (c["n"] >= 1) & (c["hi"] > 1 - 1e-9))[0]
        print("\nA by a raw value of", 1 - TOP, "or more: cells", len(i), " error of the exactly solved ones: n", int(c["exact"][i].sum()), "largest", float(np.abs(e[i][c["exact"][i]]).max()), " P_1 there without a proof:", int((~mid & (c["n"] == 0)).sum()))
    path = os.path.join(folder, f"reliability-{name}.json")
    json.dump({"formatVersion": 1, "weights": name, **out}, open(path, "w", newline="\n"), indent=1)
    print("wrote", path)


def fixture(folder, name, path):
    """Cases for ContinuationRuntime.Tests: board, values of the steps, bounds -> class and range by this file."""
    J, (V, lo, hi) = json.load(open(os.path.join(folder, f"reliability-{name}.json"))), read(os.path.join(folder, f"R-{name}-acc.tsv"))
    import acceptance as A
    rows = A.load()["rec"]["rows"]
    minh, free = shapes(rows)
    pick = np.random.default_rng(5).permutation(np.nonzero((V[2] < .999).any(1))[0])[:60].tolist() + np.random.default_rng(6).choice(len(rows), 40, replace=False).tolist()
    cases = []
    for i in pick:
        for step in (0, 1, 2):
            e = []
            for n in range(5):
                raw = V[step][i:i + 1, n]
                l, h = lo[i:i + 1, n], np.maximum(hi[i:i + 1, n], lo[i:i + 1, n])
                v, st = np.clip(raw, l, h), J["steps"][step]
                a, b = ranges(v, scale(features(step, [x[i:i + 1] for x in V], n, free[i:i + 1]), np.array(st["weights"])), (st["q05"][n >= 2], st["q95"][n >= 2]), l, h)
                k, top = classes(step, raw, v, n, a, b, l, h)
                e.append([float(v[0]), 0 if k[0] == 0 and not top[0] else 1 if k[0] == 0 else int(k[0]) + 1, round(float(a[0]), 9), round(float(b[0]), 9)])
            for n in (3, 2, 1, 0):                                      # P_n is at least P_(n + 1)
                if e[n + 1][1] == 1 and e[n][1] > 1 and e[n][0] >= .995:
                    e[n][1:3] = 1, min(max(e[n][2], e[n + 1][2]), e[n][0])
            cases.append({"rows": rows[i].tolist(), "steps": [[float(x) for x in V[k][i]] for k in range(step + 1)], "lo": lo[i].tolist(), "hi": hi[i].tolist(), "expected": e})
    os.makedirs(path, exist_ok=True)
    shutil.copyfile(os.path.join(folder, f"reliability-{name}.json"), os.path.join(path, "reliability.json"))
    json.dump({"reliability": {"file": "reliability.json", "sha256": hashlib.sha256(open(os.path.join(path, "reliability.json"), "rb").read()).hexdigest()}}, open(os.path.join(path, "model.json"), "w", newline="\n"))
    json.dump(cases, open(os.path.join(path, "cases.json"), "w", newline="\n"), separators=(",", ":"))
    print("cases", len(cases), np.bincount([x[1] for c in cases for x in c["expected"]]).tolist())


def refit(model, *options):
    import subprocess
    opt = dict(zip(options[::2], options[1::2]))
    assert set(opt) <= {"--work", "--top"} and len(options) % 2 == 0, options
    work = os.path.abspath(opt.get("--work", os.path.join(HERE, "results", "m2", "reliability")))
    os.makedirs(work, exist_ok=True)
    root, manifest = os.path.dirname(HERE), json.load(open(os.path.join(model, "model.json"), encoding="utf-8"))
    subprocess.run(["dotnet", "build", os.path.join(root, "tools", "ContinuationRuntime.Bench"), "-c", "Release", "--artifacts-path", os.path.join(work, "build"), "-v", "q", "-nologo", "-m:2"], check=True)
    exe = os.path.join(work, "build", "bin", "ContinuationRuntime.Bench", "release", "TetrioParity.ContinuationRuntime.Bench.exe")
    states(work)
    for s, f in (("acc", os.path.join(HERE, "results", "m2", "acceptance", "states49.bin")), ("anat", os.path.join(work, "anat49.bin"))):
        out = os.path.join(work, f"R-refit-{s}.tsv")
        if os.path.exists(out):                                         # values of other weights or another shownValue
            os.remove(out)
        subprocess.run([exe, "reliability-dump", model, f, out], check=True)
    fit(work, "refit", trainer_states())
    path = os.path.join(work, "reliability-refit.json")
    j = json.load(open(path))
    j["weights"] = manifest["modelId"]
    if "shownValue" in manifest:
        j["shownValue"] = manifest["shownValue"]
    if "--top" in opt:
        j["top_allowed"] = json.load(open(opt["--top"]))["top_allowed"]
    else:
        j["top_allowed"] = [[False] * 3 for _ in range(5)]
        print("A for an unproven 1.00 is OFF: it has not been tested for this kind of value")
    json.dump(j, open(path, "w", newline="\n"), indent=1)
    install(path, model)


def install(path, model):
    to = os.path.join(model, "reliability.json")
    shutil.copyfile(path, to)
    f = os.path.join(model, "model.json")
    j = json.load(open(f, encoding="utf-8"))
    j["reliability"] = {"file": "reliability.json", "sha256": hashlib.sha256(open(to, "rb").read()).hexdigest()}
    json.dump(j, open(f + ".tmp", "w", encoding="utf-8", newline="\n"), indent=1)
    os.replace(f + ".tmp", f)
    print("installed", to, j["reliability"]["sha256"])


def states(folder):
    T = anatomy().test_states()
    w, g = T["win"].astype(int), T["g0"].astype(int)
    left = g & ~(1 << w[:, 0])
    b = np.zeros((1500, 49), np.uint8)
    b[:, :40] = np.ascontiguousarray(T["rows"].astype(np.uint16)).view(np.uint8).reshape(1500, 40)
    b[:, 40], b[:, 41:47], b[:, 48] = T["hold"], w, np.where(left == 0, 127, left)
    b.tofile(os.path.join(folder, "anat49.bin"))


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.argv = sys.argv[:1]                                            # the imported scripts read it
    {"fit": fit, "install": install, "states": states, "fixture": fixture, "refit": refit}[a[0]](*a[1:])
