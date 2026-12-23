"""Side tables of the formal test v3, made AFTER its report (docs/ACCEPTANCE_V3_NOTES_20261223.md). Changes nothing of the test: the frozen report code runs on a filtered
copy in a temporary folder, outside results/m2/acceptance-v3. The verdict stays the one of results/acceptance-v3.json.

    acceptance_v3_extra.py tables                 1. self check: the frozen code on all states must give the official report again, else stop
                                                  2. the same tables without the states of other rule sets (weights of acceptance-v3-rulesets.npz)
                                                  3. result by day and by replay file, standard errors over files, largest effect of one file
                                                  -> results/acceptance-v3-extra.json   (TETRIO_REPLAYS = replay folder; without it step 3 is skipped)
    acceptance_v3_extra.py supplement             states for the stronger player and the GPU time -> results/m2/acceptance-v3-supplement/states.npz (needs no played result)
    acceptance_v3_extra.py stronger <play.npz>    supplement: wins [N, 5], games [N] of the stronger player; its 99% lower limits may only RAISE L -> results/acceptance-v3-stronger.json
    acceptance_v3_extra.py fill                   puts the numbers into docs/ACCEPTANCE_V3_20261224.md; what is still open is listed ({{..}} = number, 【..】 = sentence to write)
    ... --test                                    the same on results/m2/acceptance-v3-test; outputs stay there
CPU, 2 threads on logical CPUs 16-31, below normal priority."""
import contextlib
import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "2"
if sys.platform == "win32":
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes, k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p, ctypes.c_uint32]
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFFFF0000)
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)

import numpy as np

a = sys.argv[1:]
T = "--test" in a
a = [x for x in a if x != "--test"]
sys.argv = [sys.argv[0]] + (["test"] if T else [])            # acceptance_v3 chooses its folder from this
import acceptance as A
import acceptance_v3 as V

R, D = V.R, V.D
RES = D if T else os.path.join(V.HERE, "results")
SUP = os.path.join(D if T else A.M2, "acceptance-v3-supplement")
OFFICIAL = os.path.join(D, "report.json") if T else os.path.join(RES, "acceptance-v3.json")
STAGE_FILES = ("states.npz", "shown-candidate.tsv")


def ready():
    """Nothing here may run before the official report is complete; and its inputs must be the ones it used."""
    assert V.is_done("report") and os.path.exists(OFFICIAL), "the official report of v3 is not complete: nothing is read before that"
    z = V.frozen()[0]
    for s in ["draw", "shown", "proofs"] + ["games-" + p["name"] for p in z["players"]]:
        for f, h in json.load(open(V.marker(s)))["files"].items():
            assert V.sha(os.path.join(D, f)) == h, f"{f} changed after its stage"
    return z


def frozen_report(z, keep, w=None):
    """The report of acceptance_v3.py on the states `keep`, in a temporary folder. w: other weights (all states)."""
    t = tempfile.mkdtemp(prefix="v3x-")
    old = V.D, V.TEST, V.R.bounds
    N = len(keep)
    lo, hi, src, conflict = old[2](N, True)
    try:
        s = dict(np.load(os.path.join(D, "states.npz")))
        s = {k: x[keep] if len(x) == N else x for k, x in s.items()}
        if w is not None:
            s["w"] = w[keep]
        s["game"] = np.unique(s["game"], return_inverse=True)[1]
        np.savez(os.path.join(t, "states.npz"), **s)
        with open(os.path.join(D, "shown-candidate.tsv")) as f:
            L = f.readlines()
        open(os.path.join(t, "shown-candidate.tsv"), "w", newline="\n").writelines(x for x, k in zip(L, keep) if k)
        for p in z["players"]:
            q = np.load(os.path.join(D, f"play-{p['name']}.npz"))
            np.savez(os.path.join(t, f"play-{p['name']}.npz"), **{k: q[k][keep] if len(q[k]) == N else q[k] for k in q.files})
        for n in os.listdir(D):
            if n.endswith(".done.json") and not n.startswith("report"):
                m = json.load(open(os.path.join(D, n)))
                json.dump({**m, "files": {}}, open(os.path.join(t, n), "w"))
        V.D, V.TEST = t, True                                 # the report is written to t/report.json
        V.R.bounds = lambda n, repaired=False: (lo[keep], hi[keep], src, conflict)
        with contextlib.redirect_stdout(io.StringIO()):
            V.report(z)
        return json.load(open(os.path.join(t, "report.json")))
    finally:
        V.D, V.TEST, V.R.bounds = old
        shutil.rmtree(t, ignore_errors=True)


def judged(z):
    s = dict(np.load(os.path.join(D, "states.npz")))
    N = len(s["w"])
    lo, hi, _, _ = R.bounds(N, True)
    v = np.array([[float(y) for y in x.split("\t")[3:8]] for x in open(os.path.join(D, "shown-candidate.tsv"))])
    L = V.limits([np.load(os.path.join(D, f"play-{p['name']}.npz")) for p in z["players"] if p["table"] == "headline"], lo, hi)
    return s, v, lo, hi, L


def link(z, folder):
    """Replay file and day of every state: the draw is repeated from its seed. File names stay in memory; files are numbered in the order of their dates."""
    date = lambda n: (re.findall(r"20\d\d-\d\d-\d\d", n) or [""])[-1]      # noqa: E731
    names = sorted((n for n in os.listdir(folder) if n.endswith(".ttrm")), key=lambda n: (date(n), n))
    names = [n for n in sorted(names) if "2026" <= date(n) < V.CUT][:6] if T else [n for n in names if date(n) >= V.CUT]
    of = {}
    for fi, n in enumerate(sorted(names, key=lambda n: (date(n), n))):
        for ri, rd in enumerate(json.load(open(os.path.join(folder, n), encoding="utf-8"))["replay"]["rounds"]):
            for p in rd:
                o = (p.get("replay") or {}).get("options")
                if o:
                    of[hashlib.sha256(f"{n}#{ri}#{o['gameid']}".encode()).hexdigest()[:12]] = (fi, date(n))
    keep = set(json.load(open(os.path.join(D, "fresh.json"))))
    games = [(k, g) for k, g in sorted(V.positions(os.path.join(D, "boards.jsonl")).items()) if k in keep]
    S = []                                                    # (rows, game, turn), in the order of acceptance_v3.draw
    for gi, (_, g) in enumerate(games):
        g.sort(key=lambda x: x[0])
        for k, (i, nx, held, s) in enumerate(g):
            if s is None:
                continue
            S.append((s["rows"], gi, i))
            if held and (s["hold"] != 7 or k + 1 < len(g) and g[k + 1][1][:3] == nx[2:]):
                S.append((s["rows"], gi, i))
    h = np.concatenate([A.min_height(x) for x in np.array_split(np.array([s[0] for s in S], np.uint16), 40)])
    q = z["plan"]
    rng = np.random.default_rng(int(json.load(open(V.marker("draw")))["seed_from"][:15], 16))
    part = [rng.choice(len(S), min(q["uniform"], len(S)), replace=False)]
    for lo, hi, n in q["extra"]:
        c = np.setdiff1d(np.nonzero((h >= lo) & (h <= hi))[0], np.concatenate(part))
        part.append(rng.choice(c, min(n, len(c)), replace=False))
    i = rng.permutation(np.concatenate(part))
    s = np.load(os.path.join(D, "states.npz"))
    assert (s["minh"] == h[i]).all() and (s["turn"] == [S[k][2] for k in i]).all() and (s["game"] == np.unique([S[k][1] for k in i], return_inverse=True)[1]).all(), "the repeated draw differs"
    at = [of[games[S[k][1]][0]] for k in i]
    return np.array([x[0] for x in at]), np.array([x[1] for x in at])


def groups_of(z, folder):
    s, v, lo, hi, L = judged(z)
    k = V.judge(v, L, lo, hi)
    out = V.left_out(k, v, hi)
    fi, day = link(z, folder)
    lines = {"goal: all five right to 2 decimals": (((k == 0) | (k == 2)).all(1), None), "1a: right or within .02, testable upper side": (((k != 1) & (k != 5)).all(1), ~out),
             "1b: right or within .02, all positions": (((k != 1) & (k != 5)).all(1), None), "some value wrong": ((k == 1).any(1), None)}
    w, band = s["w"], s["band"]
    F = np.unique(fi, return_inverse=True)[1]
    n = F.max() + 1
    B = np.stack([np.bincount(x, minlength=n) for x in np.random.default_rng(1).integers(0, n, (2000, n))])[:, F]
    J = {"files_with_states": int(n), "note": "a day or a file holds other shares of heights, so its numbers also differ for that reason; the second number is the standard error over files", "lines": {}, "by day": {}}
    for m, (x, d) in lines.items():
        ww = w if d is None else w * d
        r = lambda q: float((ww * q * x).sum() / max((ww * q).sum(), 1e-12))      # noqa: E731,B023
        b = (B * ww * x).sum(1) / np.maximum((B * ww).sum(1), 1e-12)
        one = np.array([r(F != f) for f in range(n)]) - r(np.ones(len(w)))
        J["lines"][m] = {"all": round(100 * r(np.ones(len(w))), 2), "se over files": round(100 * float(b.std()), 2), "largest change when one file is left out": round(100 * float(one[np.abs(one).argmax()]), 2)}
        # expected in a day from its heights alone, with the rates of the whole test per height class
        rate = [float((ww * (band == g) * x).sum() / max((ww * (band == g)).sum(), 1e-12)) for g in range(3)]
        for t in sorted(set(day)):
            q = day == t
            J["by day"].setdefault(t, {"states": int(q.sum()), "files": int(len(np.unique(F[q])))})[m] = {
                "%": round(100 * r(q), 1), "expected from the heights %": round(100 * float(sum((ww * q * (band == g)).sum() * rate[g] for g in range(3)) / max((ww * q).sum(), 1e-12)), 1)}
    return J


def short(J):
    """The lines that go into the document."""
    t = J["tables"]["headline: one assigned player per state"]
    return {g: t[g]["all five"] for g in t if g != "players"} | {"criteria": J["criteria"]}


def tables():
    z = ready()
    N = len(np.load(os.path.join(D, "states.npz"))["w"])
    off = json.load(open(OFFICIAL))
    again = frozen_report(z, np.ones(N, bool))
    assert again == off, "the frozen code on all states does not give the official report: nothing is written"
    out = {"what": "side tables, made after the report; the verdict is the one of acceptance-v3.json", "self check": "the frozen code on all states gives the official report again", "official": short(off)}
    if T:                                                     # the old test games have one rule set: 3 made-up states
        ok, w = np.ones(N, bool), None
        ok[:3] = False
    else:
        q = np.load(os.path.join(A.M2, "acceptance-v3-rulesets.npz"))
        ok, w = q["target"], q["w"]
        assert len(ok) == N and (w[~ok] == 0).all() and (~ok).sum() == 21
    J = frozen_report(z, ok, w)
    out["without other rule sets"] = {"states left out": int((~ok).sum()), "criteria that change": [x["rule"] for x, y in zip(J["criteria"]["rules"], off["criteria"]["rules"]) if x["met"] != y["met"]], "report": J}
    folder = os.environ.get("TETRIO_REPLAYS", "")
    out["by day and file"] = groups_of(z, folder) if os.path.isdir(folder) else "skipped: TETRIO_REPLAYS is not set"
    V.write(os.path.join(RES, "acceptance-v3-extra.json"), out)
    for nm, x in (("official", off), ("without other rule sets", J)):
        c = short(x)
        print("\n" + nm)
        for g in list(c)[:4]:
            print(f"  {g:15s} " + " | ".join(f"{k} {y[0]}±{y[1]}" for k, y in c[g].items()))
        print("  " + "; ".join(f"{'met' if r['met'] else 'NOT met'}: {r['rule']} ({r['measured'][0]})" for r in x["criteria"]["rules"]))
    print("\ncriteria that change:", out["without other rule sets"]["criteria that change"] or "none")
    if isinstance(out["by day and file"], dict):
        print(json.dumps(out["by day and file"], indent=1))


RULE = {"states": "every state of v3 with min height 6 or more where the shown P_3, P_4 or P_5 is above .05 and below .95 and not proven; chosen from the shown values and the proofs, never from played results",
        "games": "600 per state, aiming at 5 T-spins, other random pieces than v3; the count is fixed before the first game",
        "limit": "exact 99% lower limit of its win rate per value; L of the supplement = the larger one of the frozen L and this limit, so L can only rise; coverage per value at least 94%",
        "use": "reported next to the verdict; never replaces it"}


def supplement():
    z = ready()
    s, v, lo, hi, _ = judged(z)
    u = (v > .05) & (v < .95) & (hi - lo > 1e-4)
    i = np.nonzero((s["band"] >= 1) & u[:, 2:].any(1))[0]
    os.makedirs(SUP, exist_ok=True)
    np.savez(os.path.join(SUP, "states.npz"), index=i)
    n = np.bincount(s["band"][i], minlength=3)
    J = {"rule": RULE, "states": len(i), "min height 6-9, 10+": n[1:].tolist(), "share of positions %": round(100 * float(s["w"][i].sum() / s["w"].sum()), 2), "after HOLD": int(s["after_hold"][i].sum()),
         "GPU hours": {f"{g} games, {ms} ms": round(len(i) * g * ms / 3.6e6, 1) for g in (300, 600) for ms in (128, 219)}}
    V.write(os.path.join(SUP, "plan.json"), J)
    print(json.dumps(J, indent=1))


def stronger(path):
    z = ready()
    s, v, lo, hi, L = judged(z)
    q, i = np.load(path), np.load(os.path.join(SUP, "states.npz"))["index"]
    wins, g = q["wins"], q["games"]
    assert wins.shape == v.shape and set(np.nonzero(g)[0]) == set(i) and len(set(g[i].tolist())) == 1, "the games must cover exactly the states of the supplement, the same number for each"
    X = np.maximum(L, V.limits([{"wins": wins, "games": g}], lo, hi, .01))
    assert (X >= L).all() and (X <= np.maximum(hi, lo) + 1e-12).all()
    k0, k1, w, band, game = V.judge(v, L, lo, hi), V.judge(v, X, lo, hi), s["w"], s["band"], s["game"]
    assert (k1[k0 == 1] == 1).all(), "a wrong value must stay wrong"
    n = game.max() + 1
    B = np.stack([np.bincount(x, minlength=n) for x in np.random.default_rng(0).integers(0, n, (2000, n))])[:, game]

    def share(x, sel):
        ww = w * sel
        return [round(100 * float((ww * x).sum() / max(ww.sum(), 1e-12)), 2), round(100 * float(((B * ww * x).sum(1) / np.maximum((B * ww).sum(1), 1e-12)).std()), 2)]
    J = {"what": "SUPPLEMENT: does not change the verdict of acceptance-v3.json", "rule": RULE, "states played": len(i), "games per state": int(g[i][0]), "tables": {}}
    for nm, k in (("frozen", k0), ("with the stronger player", k1)):
        o = V.left_out(k, v, hi)
        good = ((k != 1) & (k != 5)).all(1)
        J["tables"][nm] = {gn: {"goal": share(((k == 0) | (k == 2)).all(1), sel), "1a": share(good, sel & ~o), "1b": share(good, sel), "left out of 1a": share(o, sel), "some value wrong (a minimum)": share((k == 1).any(1), sel)}
                           for gn, sel in (("all", band >= 0), ("0-5", band == 0), ("6-9", band == 1), ("10+", band == 2))}
    J["values newly wrong, P1..P5"] = ((k1 == 1) & (k0 != 1)).sum(0).tolist()
    r15 = next(p["name"] for p in z["players"] if p["table"] == "headline" and 1 in p["bands"])
    y = np.load(os.path.join(D, f"play-{r15}.npz"))
    d = wins[i] / g[i][:, None] - y["wins"][i] / y["games"][i][:, None]
    J["win rate, stronger minus the player of v3, P1..P5: mean, se"] = [[round(float(d[:, c].mean()), 4), round(float(d[:, c].std(ddof=1) / len(d) ** .5), 4)] for c in range(5)]
    V.write(os.path.join(RES, "acceptance-v3-stronger.json"), J)
    print(json.dumps(J, indent=1))


DOC = os.path.join(V.ROOT, "docs", "ACCEPTANCE_V3_20261224.md")


def fill():
    ready()
    off, x = json.load(open(OFFICIAL)), json.load(open(os.path.join(RES, "acceptance-v3-extra.json")))
    f = lambda y: f"{y[0]:.1f} ± {y[1]:.1f}%"      # noqa: E731
    K, G = {}, {"all": "all", "b0": "min height 0-5", "b1": "min height 6-9", "b2": "min height 10+", "spawn": "spawn", "hold": "after hold"}
    five = {"goal": "GOAL", "proven": "all proven right", "1b": "all right or within .02 (1b", "1a": "all right or within .02 (1a", "out": "left out of 1a", "wrong": "some value wrong", "open": "some value not testable"}

    def table(pre, t):
        for g, gn in G.items():
            K[f"{pre}.{g}.n"] = str(t[gn]["states"])
            for m, start in five.items():
                K[f"{pre}.{g}.{m}"] = f(next(y for k, y in t[gn]["all five"].items() if k.startswith(start)))
            for n in range(1, 6):
                y = t[gn][f"P{n}"]
                K.update({f"{pre}.{g}.P{n}.right": f"{y[V.KIND[0]][0] + y[V.KIND[2]][0]:.1f}%", f"{pre}.{g}.P{n}.near": f"{y[V.KIND[3]][0] + y[V.KIND[4]][0]:.1f}%", f"{pre}.{g}.P{n}.wrong": f"{y['wrong'][0]:.1f}%", f"{pre}.{g}.P{n}.open": f"{y['not testable'][0]:.1f}%"})
    names = {"head": "headline", "joint": "joint", "m5f": "m5f"}
    for pre, start in names.items():
        table(pre, next(t for k, t in off["tables"].items() if k.startswith(start)))
    table("own", next(t for k, t in x["without other rule sets"]["report"]["tables"].items() if k.startswith("headline")))
    for i, m in enumerate(("1a", "2", "3")):
        for pre, J in (("crit", off), ("owncrit", x["without other rule sets"]["report"])):
            c = J["criteria"]["rules"][i]
            K[f"{pre}.{m}"], K[f"{pre}.{m}.met"] = f(c["measured"]), "満たす" if c["met"] else "**満たさない**"
    e = off["expected_by_chance"]
    K.update({"chance.values": str(e["wrong_values_if_every_mid_value_were_exact"]), "chance.share": f(e["share_of_positions"]), "states": str(off["states"]), "games": str(off["games_sampled"]), "conflicts": str(off["conflicts_between_proofs"]),
              "zero": str(off["wins_against_proven_zero"]), "cut": str(off["stages"]["shown"]["candidate"]["cut_by_time_limit"]), "ms95": str(off["stages"]["shown"]["candidate"]["ms_p95"]), "crash": str(sum(off["stages"]["proofs"]["plan_prover_failed"].values())),
              "suspects": " / ".join(f"{y[0]:.1f}" for y in off["high_side_suspects_not_counted_as_wrong"].values())})
    for n in "12345":
        for b, h in (("b0", "0-5"), ("b1", "6-9"), ("b2", "10-20")):
            u = next((u for u in off["secondary"]["unproven 1.00"] if str(u["P"]) == n and u["min_height"].split("-")[0] == h.split("-")[0]), None)
            K[f"one.P{n}.{b}"] = "—" if u is None else f"{u['states']} / {u['states_with_a_loss']} / {min(100, 100 * u['share_off_by_more_than_.005_at_most']):.1f}%"
    q = lambda y: "—" if not y else f"{y[0]:.1f}%（{y[1]} 個）"      # noqa: E731
    for m, c in off["secondary"]["classes"].items():
        k = m.split()[0]
        K.update({f"class.{k}.n": str(c["values"]), f"class.{k}.wrong": q(c["wrong"]), f"class.{k}.right": q(c["right to 2 decimals"]), f"class.{k}.near": q(c["within .05 of the reference"])})
    for k, y in off["secondary"]["ranges"].items():
        if k != "promise":
            K["range." + k.replace("min height ", "h")] = q(y)
    d = x["by day and file"]
    if isinstance(d, dict):
        for k, m in (("goal", "goal"), ("1a", "1a"), ("1b", "1b"), ("wrong", "some value wrong")):
            y = next(y for n, y in d["lines"].items() if n.startswith(m))
            K[f"file.{k}"], K[f"file.{k}.one"] = f"±{y['se over files']:.1f}", f"{y['largest change when one file is left out']:+.1f}"
        w = [next(y for n, y in t.items() if n.startswith("some value wrong")) for t in d["by day"].values()]
        g_ = [next(y for n, y in t.items() if n.startswith("goal")) for t in d["by day"].values()]
        K["days"] = "\n".join(f"| {t[5:]} | {b['files']} | {b['states']} | {g['%']}%（{g['expected from the heights %']}%） | {y['%']}%（{y['expected from the heights %']}%） |" for (t, b), g, y in zip(d["by day"].items(), g_, w))
    at = os.path.join(RES, "acceptance-v3-stronger.json")
    if os.path.exists(at):
        S = json.load(open(at))
        for pre, nm in (("s0", "frozen"), ("s1", "with the stronger player")):
            for g, gn in (("all", "all"), ("b1", "6-9"), ("b2", "10+")):
                for m, y in S["tables"][nm][gn].items():
                    K[f"{pre}.{g}.{m.split()[0] if m != 'some value wrong (a minimum)' else 'wrong'}"] = f(y)
        K["s.new"] = " / ".join(map(str, S["values newly wrong, P1..P5"]))
        K["s.states"], K["s.games"] = str(S["states played"]), str(S["games per state"])
        K["s.gain"] = f"{S['win rate, stronger minus the player of v3, P1..P5: mean, se'][4][0]:+.3f} ± {S['win rate, stronger minus the player of v3, P1..P5: mean, se'][4][1]:.3f}"
    text = open(DOC, encoding="utf-8").read()
    unknown = []

    def put(m):
        if m[1] not in K:
            unknown.append(m[1])
        return K.get(m[1], m[0])
    text = re.sub(r"\{\{([^{}]+)\}\}", put, text)
    out = os.path.join(D, "filled.md") if T else DOC
    open(out, "w", encoding="utf-8", newline="\n").write(text)
    print("filled; numbers still open:", len(unknown), sorted(set(u.split(".")[0] for u in unknown)), "| sentences to write:", len(re.findall("【", text)))


if __name__ == "__main__":
    {"fill": fill, "tables": tables, "supplement": supplement, "stronger": lambda: stronger(a[1])}[a[0]]()
