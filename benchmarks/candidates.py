"""Choice of the next shipping configuration among app-form model folders in results/m2/candidates (git-ignored).
    candidates.py build                          runtime + acceptance_app from git HEAD -> candidates/build (commit in build.json)
    candidates.py folder <name> <source folder> [a b c]      copy of a model folder, with "shownValue" (one a b c for all P_n) when given
    candidates.py run <pass> <names, e.g. A,B,C,D>           display path of the app (80 ms), candidates alternating over 8 slices -> candidates/shown-<name>-<pass>.tsv
    candidates.py compare <pass> <names>                     tables, paired differences to the first name, the decision -> results/candidates-<pass>.json
States: the FIRST acceptance sample (1,200 states). It has been used to choose among run9 - run11 before, so it is no independent test of the winner.
Reference: snapshot of acceptance_report.reference (proofs, else the best player without the bias of a maximum): a LOWER BOUND of the optimum. The players are
run9 - run11 and their mean, so a net of another line has no player of its own in it.

DECISION, fixed 2026-12-23 before the first run:
  error        mean over P_1..P_5 of |shown - reference|, replay weights (population MAE)
  judged wrong share of states with any of the five values proven wrong or too low by the verdicts of acceptance_report
  beyond noise the 95% interval of the paired difference (whole games resampled, 2,000 draws) lies above 0
  out          judged wrong higher than A beyond noise in a height band, or error at min height 0-5 higher than A beyond noise
  winner       lowest error among the rest; a simpler candidate (order A < B < D < C) wins when the interval of its difference to that one contains 0"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "results", "m2", "candidates")
REFERENCE = os.path.join(HERE, "results", "m2", "acceptance", "reference-first-set-20261223.npz")
ORDER = "ABDC"                                                          # simplest first


def exe():
    return os.path.join(C, "build", "bin", "AcceptanceApp", "release", "AcceptanceApp.exe")


def build():
    root = os.path.dirname(HERE)
    t = tempfile.mkdtemp()
    subprocess.run(["git", "-C", root, "archive", "--format=zip", "-o", os.path.join(t, "head.zip"), "HEAD", "tools/ContinuationRuntime"], check=True)
    shutil.unpack_archive(os.path.join(t, "head.zip"), t)
    shutil.copytree(os.path.join(HERE, "acceptance_app"), os.path.join(t, "benchmarks", "acceptance_app"), ignore=shutil.ignore_patterns("bin", "obj"))
    subprocess.run(["dotnet", "build", os.path.join(t, "benchmarks", "acceptance_app", "AcceptanceApp.csproj"), "-c", "Release", "--artifacts-path", os.path.join(C, "build"), "-v", "q", "-nologo", "-m:2"], check=True)
    head = subprocess.run(["git", "-C", root, "log", "-1", "--format=%h %s"], capture_output=True, text=True, encoding="utf-8").stdout.strip()
    json.dump({"commit": head, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(os.path.join(C, "build.json"), "w"), indent=1)
    shutil.rmtree(t, ignore_errors=True)
    print(head)


def folder(name, source, *mix):
    to = os.path.join(C, name)
    assert not os.path.exists(to), f"{to} exists"
    shutil.copytree(source, to)
    f = os.path.join(to, "model.json")
    j = json.load(open(f, encoding="utf-8"))
    j.pop("reliability", None)
    if os.path.exists(os.path.join(to, "reliability.json")):
        os.remove(os.path.join(to, "reliability.json"))
    assert "shownValue" not in j
    if mix:
        assert len(mix) == 3
        j["shownValue"] = {"formula": "logit-mix-1", "clip": 0.001, "beam": 24, "depth": 5, "coefficients": [[float(x) for x in mix]] * 5}
    json.dump(j, open(f, "w", encoding="utf-8", newline="\n"), indent=1)
    print(name, j["modelId"], j.get("shownValue"))


def load_of(a, b):
    return 100 * (1 - (b[0] - a[0]) / max(1, b[1] - a[1]))


def times():
    import ctypes
    x = [ctypes.c_ulonglong() for _ in range(3)]
    ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, x))
    return x[0].value, x[1].value + x[2].value


def run(tag, names):
    import acceptance as A
    z = A.load()
    N, names, S = len(z["rec"]), names.split(","), 8
    lines = []
    for i, r in enumerate(z["rec"]):
        h = int(r["hold"])
        lines.append("\t".join([str(i), ",".join(map(str, r["rows"])), str(r["w"][0]), str(h - 8 if h > 7 else h), str(int(h > 7)), ",".join(map(str, r["w"][1:])), str(z["before"][i]), "-"]))
    W = os.path.join(C, "work")
    os.makedirs(W, exist_ok=True)
    out, log = {n: [] for n in names}, {n: [] for n in names}
    for s in range(S):
        f = os.path.join(W, f"slice-{s}.tsv")
        open(f, "w", newline="\n").write("\n".join(lines[s::S]) + "\n")
        k = s % len(names)
        for n in names[k:] + names[:k]:                                 # every candidate takes every place in the order
            o = os.path.join(W, f"{n}-{tag}-{s}.tsv")
            t = times()
            subprocess.run([exe(), "display", os.path.join(C, n), f, o], check=True, stdout=subprocess.DEVNULL)
            log[n].append(round(load_of(t, times()), 1))
            out[n] += open(o).read().splitlines()
    for n in names:
        assert len(out[n]) == N
        open(os.path.join(C, f"shown-{n}-{tag}.tsv"), "w", newline="\n").write("\n".join(sorted(out[n], key=lambda x: int(x.split("\t")[0]))) + "\n")
    json.dump(log, open(os.path.join(C, f"load-{tag}.json"), "w"), indent=1)
    print("machine load", {n: [min(v), round(float(np.mean(v)), 1), max(v)] for n, v in log.items()})


def compare(tag, names):
    import acceptance as A
    import acceptance_report as R
    names, z = names.split(","), A.load()
    N, w, band, game = len(z["rec"]), z["w"], z["band"], z["game"]
    r = dict(np.load(REFERENCE))                                         # frozen: every candidate is scored with the same numbers
    assert (r["w"] == w).all() and (r["game"] == game).all()
    ref = r["ref"]
    r["m"] = ref
    ok = ~np.isnan(ref)
    ng = game.max() + 1
    mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]

    def share(x, s):
        ww = w * s
        b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
        return [float((ww * x).sum() / ww.sum()), float(np.quantile(b, .025)), float(np.quantile(b, .975))]

    D = {}
    for n in names:
        t = np.array([[float(x) for x in l.split("\t")] for l in open(os.path.join(C, f"shown-{n}-{tag}.tsv"))])
        v = t[:, 3:8]
        k = R.verdict(v, r)
        D[n] = dict(v=v, k=k, e=np.where(ok, v - ref, 0), wrong=np.isin(k, (1, 2)).any(1).astype(float), clean=np.isin(k, (0, 3)).all(1).astype(float), right=(k == 0).all(1).astype(float), cut=t[:, -2], ms=t[:, -1], proven=t[:, 18:23])
    G = {"all": band >= 0, "0-5": band == 0, "6-9": band == 1, "10+": band == 2}
    J = {"build": json.load(open(os.path.join(C, "build.json"))), "states": N, "reference": os.path.basename(REFERENCE), "candidates": {}, "against_" + names[0]: {}, "machine_load": json.load(open(os.path.join(C, f"load-{tag}.json")))}
    pc = lambda x: f"{100 * x[0]:5.1f}"      # noqa: E731
    for n in names:
        d, m = D[n], json.load(open(os.path.join(C, n, "model.json"), encoding="utf-8"))
        q = {"model": m["modelId"], "shownValue": m.get("shownValue", {}).get("coefficients", [None])[0], "ms": dict(zip(("p50", "p95", "p99", "max"), np.quantile(d["ms"], [.5, .95, .99, 1]).round(1).tolist())), "cut": round(float(d["cut"].mean()), 4)}
        print(f"\n{n}  {q['model']}  mix {q['shownValue']}  ms {q['ms']}  cut {q['cut']:.1%}")
        for g, s in G.items():
            row = {"all five proven right": share(d["right"], s), "judged wrong": share(d["wrong"], s), "no error found": share(d["clean"], s), "mae": share(np.abs(d["e"]).mean(1), s), "P": []}
            for c in range(5):
                k = d["k"][:, c]
                row["P"].append({"proven right": share(k == 0, s), "proven wrong": share(k == 1, s), "too low": share(k == 2, s), "above every player": share(k == 4, s), "bias": share(d["e"][:, c], s), "mae": share(np.abs(d["e"][:, c]), s)})
            q[g] = row
            print(f"  {g:4s} proven right {pc(row['all five proven right'])}% wrong {pc(row['judged wrong'])}% no error found {pc(row['no error found'])}%  MAE {row['mae'][0]:.5f} | " + " | ".join(
                f"P{c + 1} right {pc(p['proven right'])} wrong {100 * (p['proven wrong'][0] + p['too low'][0]):.1f} bias {p['bias'][0]:+.4f} mae {p['mae'][0]:.4f}" for c, p in enumerate(row["P"])))
        J["candidates"][n] = q
    iv = lambda x: f"{x[0]:+.5f} [{x[1]:+.5f}, {x[2]:+.5f}]"      # noqa: E731
    pair = lambda a, b, key, s: share(np.abs(D[a]["e"]).mean(1) - np.abs(D[b]["e"]).mean(1) if key == "mae" else D[a][key] - D[b][key], s)      # noqa: E731
    out = {}
    print()
    for n in names[1:]:
        t = J["against_" + names[0]][n] = {g: {"mae": pair(n, names[0], "mae", s), "judged wrong": pair(n, names[0], "wrong", s), "no error found": pair(n, names[0], "clean", s),
                                              "mae by n": [share(np.abs(D[n]["e"][:, c]) - np.abs(D[names[0]]["e"][:, c]), s) for c in range(5)]} for g, s in G.items()}
        for g in G:
            print(f"{n} - {names[0]} {g:4s} MAE {iv(t[g]['mae'])}  judged wrong {iv(t[g]['judged wrong'])}  no error {iv(t[g]['no error found'])} | " + " ".join(f"P{c + 1} {iv(x)}" for c, x in enumerate(t[g]["mae by n"])))
        why = [f"judged wrong higher at {g}" for g in ("0-5", "6-9", "10+") if t[g]["judged wrong"][1] > 0] + (["error higher at 0-5"] if t["0-5"]["mae"][1] > 0 else [])
        if why:
            out[n] = why
    left = [n for n in names if n not in out]
    best = min(left, key=lambda n: J["candidates"][n]["all"]["mae"][0])
    ties = {n: pair(n, best, "mae", G["all"]) for n in left if n != best and ORDER.index(n[0]) < ORDER.index(best[0])}
    winner = next((n for n in sorted(ties, key=lambda n: ORDER.index(n[0])) if ties[n][1] <= 0 <= ties[n][2]), best)
    # sensitivity, not part of the decision: without the states on which the averaged net (A, B, start of C) was once picked among four averages
    import torch
    d = torch.load(os.path.join(HERE, "results", "m2", "m6", "exact", "dev-truth.pt"), map_location="cpu", weights_only=False)
    key = lambda a, h, x: np.asarray(a, np.int32).tobytes() + bytes([int(h)]) + bytes(int(y) for y in x)      # noqa: E731
    used = {key(a, h, x) for a, h, x in zip(d["rows"].numpy(), d["hold"], d["win"])}
    free = np.array([key(x["rows"], x["hold"], x["w"]) not in used for x in z["rec"]])
    J["without_shared_states"] = {"left_out": int((~free).sum()), "mae": {n: share(np.abs(D[n]["e"]).mean(1), free)[0] for n in names}, "against_" + names[0]: {n: pair(n, names[0], "mae", free) for n in names[1:]}}
    print("\nwithout the", int((~free).sum()), "shared states: MAE", {n: round(x, 5) for n, x in J["without_shared_states"]["mae"].items()}, {n: iv(x) for n, x in J["without_shared_states"]["against_" + names[0]].items()})
    J["decision"] = {"out": out, "lowest error": best, "simpler candidates against it": ties, "winner": winner}
    print("\nout", out, "\nlowest error", best, "\nsimpler ones against it", {n: iv(x) for n, x in ties.items()}, "\nWINNER", winner)
    json.dump(J, open(os.path.join(HERE, "results", f"candidates-{tag}.json"), "w", newline="\n"), indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    sys.argv = sys.argv[:1]
    os.makedirs(C, exist_ok=True)
    {"build": build, "folder": folder, "run": run, "compare": compare}[a[0]](*a[1:])
