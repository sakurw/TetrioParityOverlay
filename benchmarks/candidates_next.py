"""D (installed) against run15, once with the ordinary display search and once with a wider last step for undecided positions. Same states, judging and timing as
candidates.py; everything lives in results/m2/candidates/next (git-ignored).
    candidates_next.py build               runtime of the working tree + acceptance_app -> next/build (hash of the sources in build.json)
    candidates_next.py freeze <names>      rule + hashes -> results/candidates-next-frozen.json, to be committed before "run"
    candidates_next.py run <names>         one scoring run of the frozen folders with the frozen program (refuses a second one)
    candidates_next.py compare             tables and decision -> results/candidates-next.json
Folders: D = final-D without its reliability file; C = run15-best-30min + mix fitted on the played games of vote:64; W = C + "wide" in shownValue (64 positions
for min height 6 and more while some P_n is between .05 and .95, within the same 80 ms); X, Y = the same two for a later net, when there is one. All have metrics/."""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

import candidates as K

HERE = K.HERE
ROOT = os.path.dirname(HERE)
BASE = K.C
K.C = os.path.join(BASE, "next")
FROZEN, TAG = os.path.join(HERE, "results", "candidates-next-frozen.json"), "next"
K.ORDER = "DCXWY"                                                       # simplest first
RULE = """Fixed before the first scoring of these folders on the 1,200 states of the FIRST acceptance sample.
error, judged wrong, beyond noise: as in candidates.py (population MAE against reference-first-set-20261223.npz; whole games resampled, 2,000 draws, 95%).
out: judged wrong higher than D beyond noise in a height band, or error at min height 0-5 higher than D beyond noise, or p95 above 100 ms, or more searches cut than
  D by more than 3 points (cut = the 24 wide search over 5 NEXT was not finished; a wider step without time left does not count, its share is reported).
winner: lowest error among the rest; a simpler one (order D, C, X, W, Y) wins when the interval of its difference to that one contains 0. So D stays unless another
  configuration is better beyond noise.
later net: run16 joins as X (24 wide) and Y (wider step), mixes fitted the same way on fit-cal-vote.pt, only if its own validation (m6_fit.py, best_J, lower is better) has gone
  below .0909, the best of run15, by 09:15 JST on 2026-12-23; this file is then frozen again before any scoring. Otherwise it is ignored. Nothing is scored before that is settled.
wider step: rule and numbers were set on the 8,949 fit states (undecided ones, 10 folds: Brier score .1684 -> .1639, difference -.0045 +- .0011) and timed on 375 tall
  states of the error anatomy, none of it on the 1,200.
Reported, not part of the decision: without the 14 states that also chose the averaged net; with the 64 wide run15 games (80 tall states, 32 games each) as one more player.
Known limits: these states chose among run9 - run11 and D before; the reference is a lower bound, its players are run9 - run11 and their mean (run10, the net of D, is
  one of them, run15 is not); no state of the mix fits is among the 1,200. The winner is a candidate for the next formal test, not accepted by this.""".strip()


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def tree(folder):
    return {os.path.relpath(os.path.join(d, f), folder).replace("\\", "/"): sha(os.path.join(d, f)) for d, _, fs in sorted(os.walk(folder)) for f in sorted(fs)}


def one(t):
    return hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()


def build():
    import shutil
    import tempfile
    t, src = tempfile.mkdtemp(), os.path.join(ROOT, "tools", "ContinuationRuntime")
    no = shutil.ignore_patterns("bin", "obj")
    shutil.copytree(src, os.path.join(t, "tools", "ContinuationRuntime"), ignore=no)
    app = os.path.join(t, "benchmarks", "acceptance_app")
    shutil.copytree(os.path.join(HERE, "acceptance_app"), app, ignore=no)
    f = os.path.join(app, "Program.cs")
    s, a = open(f, encoding="utf-8").read(), 'r.IsCut ? "1" : "0"'
    assert s.count(a) == 1
    open(f, "w", encoding="utf-8").write(s.replace(a, '$"{(r.IsCut ? 1 : 0) + (r.Beam > 24 ? 2 : 0)}"'))      # 2 = the wider step was finished
    subprocess.run(["dotnet", "build", os.path.join(app, "AcceptanceApp.csproj"), "-c", "Release", "--artifacts-path", os.path.join(K.C, "build"), "-v", "q", "-nologo", "-m:2"], check=True)
    head = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%h"], capture_output=True, text=True).stdout.strip()
    text = {k: hashlib.sha256(open(os.path.join(t, "tools", "ContinuationRuntime", k), "rb").read().replace(b"\r\n", b"\n")).hexdigest() for k in sorted(os.listdir(os.path.join(t, "tools", "ContinuationRuntime"))) if k.endswith(".cs")}
    json.dump({"head": head, "runtime_sources": one(text), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(K.C, "build.json"), "w"), indent=1)
    shutil.rmtree(t, ignore_errors=True)
    print(head, one(text))


def state(names):
    q = {"folders": {}, "program": one({k: v for k, v in tree(os.path.dirname(K.exe())).items()}), "build": json.load(open(os.path.join(K.C, "build.json"))), "reference": sha(K.REFERENCE),
         "run15_games": sha(os.path.join(HERE, "results", "m2", "acceptance", "play-probe-run15b30@64.5-top48.npz")), "sample": sha(os.path.join(HERE, "results", "m2", "acceptance", "states.npz")),
         "scripts": {f: sha(os.path.join(HERE, f)) for f in ("candidates_next.py", "candidates.py", "acceptance.py", "acceptance_report.py")}}
    for n in names:
        t = tree(os.path.join(K.C, n))
        m = json.load(open(os.path.join(K.C, n, "model.json"), encoding="utf-8"))
        assert any(k.startswith("metrics/") for k in t) and "proverOrder" in m and "shownValue" in m and "reliability" not in m, n
        q["folders"][n] = {"model": m["modelId"], "shownValue": m["shownValue"], "files": len(t), "sha256": one(t)}
    return q


def freeze(names):
    assert not os.path.exists(os.path.join(K.C, f"load-{TAG}.json")), "already scored"
    names = names.split(",")
    assert names[0] == "D"
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "names": names, "rule": RULE.split("\n"), **state(names)}, open(FROZEN, "w", newline="\n"), indent=1)
    print(FROZEN, sha(FROZEN))


def run():
    j = json.load(open(FROZEN))
    q = state(j["names"])
    bad = [k for k in q if q[k] != j[k]]
    assert not bad, f"changed since the freeze: {bad}"
    assert not os.path.exists(os.path.join(K.C, f"load-{TAG}.json")), "already run"
    K.run(TAG, ",".join(j["names"]))


def compare():
    import acceptance as A
    import acceptance_report as R
    j = json.load(open(FROZEN))
    names, wide = j["names"], {}
    for n in names:                                                     # the program writes 1 = cut, 2 = the wider step was finished; candidates.py wants the first only
        f, g = os.path.join(K.C, f"shown-{n}-{TAG}.tsv"), os.path.join(K.C, f"shown-{n}-{TAG}c.tsv")
        t = [x.split("\t") for x in open(f).read().splitlines()]
        wide[n] = np.array([int(x[-2]) >> 1 for x in t])
        for x in t:
            x[-2] = str(int(x[-2]) & 1)
        open(g, "w", newline="\n").write("\n".join("\t".join(x) for x in t) + "\n")
    os.replace(os.path.join(K.C, f"load-{TAG}.json"), os.path.join(K.C, f"load-{TAG}c.json")) if not os.path.exists(os.path.join(K.C, f"load-{TAG}c.json")) else None
    open(os.path.join(K.C, f"load-{TAG}.json"), "w").write(open(os.path.join(K.C, f"load-{TAG}c.json")).read())
    K.compare(TAG + "c", ",".join(names))
    path = os.path.join(HERE, "results", f"candidates-{TAG}c.json")
    J = json.load(open(path))
    os.remove(path)
    # rest of the rule: time and cuts
    d, c = J["decision"], J["candidates"]
    for n in names[1:]:
        why = (["p95 above 100 ms"] if c[n]["ms"]["p95"] > 100 else []) + (["cut more often"] if c[n]["cut"] > c["D"]["cut"] + .03 else [])
        if why:
            d["out"][n] = d["out"].get(n, []) + why
    z, r = A.load(), dict(np.load(K.REFERENCE))
    N, w, band, game = len(z["rec"]), z["w"], z["band"], z["game"]
    V = {n: np.array([[float(x) for x in l.split("\t")[3:8]] for l in open(os.path.join(K.C, f"shown-{n}-{TAG}c.tsv"))]) for n in names}
    ng = game.max() + 1
    M = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]

    def errors(ref):
        ok = ~np.isnan(ref)
        return {n: np.where(ok, np.abs(V[n] - ref), 0).mean(1) for n in names}

    def share(x, s):
        ww = w * s
        b = (M * ww * x).sum(1) / np.maximum((M * ww).sum(1), 1e-12)
        return [float((ww * x).sum() / ww.sum()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]
    e, every = errors(r["ref"]), band >= 0
    left = [n for n in names if n not in d["out"]]
    best = min(left, key=lambda n: c[n]["all"]["mae"][0])
    assert abs(share(e["D"], every)[0] - c["D"]["all"]["mae"][0]) < 1e-9
    ties = {n: share(e[n] - e[best], every) for n in left if n != best and K.ORDER.index(n) < K.ORDER.index(best)}
    winner = next((n for n in sorted(ties, key=K.ORDER.index) if ties[n][1] <= 0 <= ties[n][2]), best)
    J["decision"] = {"out": d["out"], "lowest error": best, "simpler candidates against it": ties, "winner": winner}
    # not part of the decision
    f = "run15b30@64.5-top48"
    P = [p for p in R.reference(N)["names"]]
    q = R.reference(N, P + ["probe-" + f])
    ex, played = q["hi"] - q["lo"] <= 1e-4, A.stats(dict(np.load(os.path.join(A.D, f"play-probe-{f}.npz"))))["n"] >= 12
    ref = np.where(played[:, None], np.where(ex, (q["lo"] + q["hi"]) / 2, np.clip(q["m"], q["lo"], q["hi"])), r["ref"])
    G = {"all": every, "6-9": band == 1, "10+": band == 2, "the 80 states": played, "10+ without the wide step": (band == 2) & (wide[names[-1]] == 0), "wide step finished in " + names[-1]: wide[names[-1]] > 0}
    E = {"frozen reference": e, "with run15 games": errors(ref)}
    J["with_run15_player"] = {"states": int(played.sum()), "mean change of the reference there": np.nanmean((ref - r["ref"])[played], 0).round(5).tolist()}
    print("\nwider step finished:", {n: [int(wide[n].sum()), round(float((w * (wide[n] > 0)).sum() / w.sum()), 4)] for n in names})
    J["wide_step_finished"] = {n: {"states": int(wide[n].sum()), "by band": [int(wide[n][band == b].sum()) for b in range(3)], "population share": float((w * (wide[n] > 0)).sum() / w.sum())} for n in names}
    for k, x in E.items():
        for g, s in G.items():
            if not s.any():
                continue
            J["with_run15_player"].setdefault(k, {})[g] = t = {"mae": {n: share(x[n], s)[0] for n in names}, "minus D": {n: share(x[n] - x["D"], s) for n in names[1:]}} | ({"W - C": share(x["W"] - x["C"], s)} if "W" in names else {})
            print(f"{k:17s} {g:28s} n {int(s.sum()):4d} MAE", {n: round(v, 5) for n, v in t["mae"].items()}, {n: [round(y, 5) for y in v] for n, v in t["minus D"].items()}, "W - C", [round(y, 5) for y in t.get("W - C", [])])
    print("\nFINAL: out", d["out"], "lowest", best, ties, "WINNER", winner)
    J["frozen"] = sha(FROZEN)
    json.dump(J, open(os.path.join(HERE, "results", f"candidates-{TAG}.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.argv = sys.argv[:1]
    {"build": build, "freeze": freeze, "run": run, "compare": compare}[a[0]](*a[1:])
