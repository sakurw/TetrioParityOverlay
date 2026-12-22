"""One confirmatory test of the configuration chosen by candidates.py (final-D: run10-final + mix) on the fresh states of acceptance_final.py. No
selection: one configuration, frozen before any of its values on these states exists, scored once.
    acceptance_confirm.py freeze      -> results/acceptance-confirm-D-frozen.json (hashes of the model folder, runtime tree, judging scripts, sample files)
    acceptance_confirm.py run         display path of the app (80 ms, default threads), then judging, reliability test, comparison -> results/acceptance-confirm-D.json
Judging: acceptance_final_report.main, unchanged, on a private copy of the sample folder in which only the shown values are those of D. The
copy leaves out what is not in the frozen plan of the sample (repaired plan proofs, repeat runs).
Caveats: second configuration on this sample (the first was avg-9-10-11 with the runtime of 2026-12-23 00:30; D also has a newer prover, so a
difference is that of the whole configuration, not of the net alone). run10 is D's net and one of the two reference players at min height 6 and more:
that can hide values of D that are too high there. Win rates are lower bounds.

FIXED BEFOREHAND
 headline     the same table as for avg-9-10-11 (right / wrong / within .02 / untested per P_n and band)
 worse        in a height band the 95% interval of the paired difference D - avg (whole games resampled) lies on the bad side of 0 for
              (a) share of states with any value judged wrong, or (b) share of the five values that are right or within .02
 install      only if D is not worse in any of the bands 0-5, 6-9, 10+
 reliability  reliability_test.py unchanged (T1 - T4) on the classes of the shipped code with D's file. A 1.00 that is sure only because a higher P_n
              is (carry-over) is tested apart: none may be proven wrong; in T2 it does not count. A group of T2 that fails is switched off for D;
              no group is switched on. T1, T3 or T4 failing: reported, and the ranges are not called 90%"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
C = os.path.join(HERE, "results", "m2", "candidates")
MODEL, SAMPLE, W = os.path.join(C, "final-D"), os.path.join(HERE, "results", "m2", "acceptance-final"), os.path.join(C, "confirm")
FROZEN = os.path.join(HERE, "results", "acceptance-confirm-D-frozen.json")
SCRIPTS = ["acceptance_confirm.py", "acceptance_final_report.py", "acceptance_final.py", "acceptance.py", "reliability_test.py", os.path.join("acceptance_app", "Program.cs")]


def sha(p, text=False):
    b = open(p, "rb").read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if text else b).hexdigest()


def files(folder):
    return sorted(os.path.relpath(os.path.join(d, f), folder).replace("\\", "/") for d, _, fs in os.walk(folder) for f in fs)


def git(*x):
    return subprocess.run(["git", "-C", ROOT, *x], capture_output=True, text=True, check=True, encoding="utf-8").stdout.strip()


def plan_files():
    keep = [f for f in files(SAMPLE) if f.startswith(("play-", "bag/")) and "-fix" not in f and ".tmp" not in f]
    return keep + ["states.npz", "states.tsv", "joined.tsv", "states48.bin", "states49.bin", "prove.tsv", "rust.tsv", "gpu.log", "cpu.log", "shown-states.tsv", "shown-joined.tsv", "frozen.json"]


def freeze():
    assert not os.path.exists(FROZEN) and not os.path.exists(W), "already frozen"
    log = lambda f: open(os.path.join(SAMPLE, f)).read()      # noqa: E731
    assert "GPUDONE" in log("gpu.log") and "BAGDONE" in log("cpu2.log")
    t = tempfile.mkdtemp()
    subprocess.run(["git", "-C", ROOT, "archive", "--format=zip", "-o", os.path.join(t, "head.zip"), "HEAD", "tools/ContinuationRuntime", "tools/ContinuationRuntime.Bench"], check=True)
    shutil.unpack_archive(os.path.join(t, "head.zip"), t)
    shutil.copytree(os.path.join(HERE, "acceptance_app"), os.path.join(t, "benchmarks", "acceptance_app"), ignore=shutil.ignore_patterns("bin", "obj"))
    for p in ("benchmarks/acceptance_app/AcceptanceApp.csproj", "tools/ContinuationRuntime.Bench/ContinuationRuntime.Bench.csproj"):
        subprocess.run(["dotnet", "build", os.path.join(t, p), "-c", "Release", "--artifacts-path", os.path.join(W, "build"), "-v", "q", "-nologo", "-m:2"], check=True, stdout=subprocess.DEVNULL)
    shutil.rmtree(t, ignore_errors=True)
    snap = os.path.join(W, "sample")
    for f in plan_files():
        os.makedirs(os.path.dirname(os.path.join(snap, f)), exist_ok=True)
        shutil.copy2(os.path.join(SAMPLE, f), os.path.join(snap, f))
    m = json.load(open(os.path.join(MODEL, "model.json"), encoding="utf-8"))
    j = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"), "runtime_tree": git("rev-parse", "HEAD:tools/ContinuationRuntime"), "model_id": m["modelId"], "shownValue": m["shownValue"],
         "model_files": {f: sha(os.path.join(MODEL, f)) for f in files(MODEL)}, "scripts": {f.replace("\\", "/"): sha(os.path.join(HERE, f), True) for f in SCRIPTS}, "sample_files": {f: sha(os.path.join(snap, f)) for f in plan_files()}}
    json.dump(j, open(FROZEN, "w", newline="\n"), indent=1)
    print("frozen", j["time"], "commit", j["commit"][:9], "files", len(j["model_files"]), len(j["sample_files"]), "\nsha256 of the freeze file", sha(FROZEN))


def run():
    fz, snap, out = json.load(open(FROZEN)), os.path.join(W, "sample"), os.path.join(W, "out")
    assert not os.path.exists(out), "scored once"
    assert all(sha(os.path.join(MODEL, f)) == h for f, h in fz["model_files"].items()) and files(MODEL) == sorted(fz["model_files"]), "the model folder changed"
    assert all(sha(os.path.join(HERE, f), True) == h for f, h in fz["scripts"].items()), "a script changed"
    assert all(sha(os.path.join(snap, f)) == h for f, h in fz["sample_files"].items()), "the snapshot changed"
    os.makedirs(os.path.join(out, "results"))
    from candidates import load_of, times
    exe = lambda *p: os.path.join(W, "build", "bin", *p)      # noqa: E731
    t = times()
    for f in ("states", "joined"):
        subprocess.run([exe("AcceptanceApp", "release", "AcceptanceApp.exe"), "display", MODEL, os.path.join(snap, f + ".tsv"), os.path.join(out, f"shown-{f}.tsv")], check=True)
    J = {"frozen_sha256": sha(FROZEN), "machine_load": round(load_of(t, times()), 1)}
    check = os.path.join(out, "check.tsv")
    subprocess.run([exe("ContinuationRuntime.Bench", "release", "TetrioParity.ContinuationRuntime.Bench.exe"), "reliability-check", MODEL, os.path.join(snap, "states49.bin"), check, "4"], check=True)

    import acceptance as A
    import acceptance_final as F
    import acceptance_final_report as R
    judged, here = {}, A.HERE
    for name in ("avg", "D"):                                             # the same code for both; avg must give its published table again
        d = os.path.join(out, name)
        shutil.copytree(snap, d)
        if name == "D":
            for f in ("states", "joined"):
                shutil.copyfile(os.path.join(out, f"shown-{f}.tsv"), os.path.join(d, f"shown-{f}.tsv"))
            json.dump({k: fz[k] for k in ("time", "commit", "runtime_tree", "model_id")}, open(os.path.join(d, "frozen.json"), "w"))
        os.makedirs(os.path.join(d, "results"))
        F.D, A.HERE = d, d
        with contextlib.redirect_stdout(io.StringIO()) as text:
            R.main()
        open(os.path.join(d, "report.txt"), "w", encoding="utf-8").write(text.getvalue())
        judged[name] = json.load(open(os.path.join(d, "results", "acceptance-final-20261223.json"))), dict(np.load(os.path.join(d, "judged.npz")))
    A.HERE = here
    published = json.load(open(os.path.join(HERE, "results", "acceptance-final-20261223.json")))
    J["avg_table_reproduced"] = published["tables"] == judged["avg"][0]["tables"]
    J["headline"] = {n: {k: judged[n][0][k] for k in ("tables", "pooled", "error_against_players", "worst", "joined", "time_ms", "cut_by_time_limit", "conflicts_between_proofs", "wins_against_proven_zero", "players")} for n in judged}
    z = dict(np.load(os.path.join(snap, "states.npz")))
    w, band, game = z["w"], z["band"], z["game"]
    ng = game.max() + 1
    mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]

    def diff(x, s):
        ww = w * s
        b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
        return [round(100 * float(v), 3) for v in ((ww * x).sum() / ww.sum(), np.quantile(b, .025), np.quantile(b, .975))]

    a, d = judged["avg"][1]["verdict"], judged["D"][1]["verdict"]
    J["paired"], worse = {}, []
    for g, s in (("all", band >= 0), ("0-5", band == 0), ("6-9", band == 1), ("10+", band == 2), ("after hold", z["after_hold"] == 1)):
        good = lambda k: ((k != 1) & (k != 5)).mean(1)      # noqa: E731
        q = {"any value judged wrong": diff((d == 1).any(1) * 1. - (a == 1).any(1), s), "values right or within .02": diff(good(d) - good(a), s), "wrong by n": [diff((d == 1)[:, n] * 1. - (a == 1)[:, n], s) for n in range(5)], "right by n": [diff((d == 0)[:, n] * 1. - (a == 0)[:, n], s) for n in range(5)]}
        J["paired"][g] = q
        if g in ("0-5", "6-9", "10+") and (q["any value judged wrong"][1] > 0 or q["values right or within .02"][2] < 0):
            worse.append(g)
    J["worse_in"], J["install"] = worse, not worse
    # reliability: the unchanged test script; the carry-over apart
    T = [l.rstrip("\n").split("\t") for l in open(check)]
    allowed = json.load(open(os.path.join(MODEL, "reliability.json")))["top_allowed"]
    lo, hi, _, _ = R.bounds(len(w))
    carried = []
    for r in T:
        i = int(r[0])
        for n in range(5):
            if r[2 + 4 * n] == "1" and not allowed[n][band[i]]:
                carried.append((i, n))
                r[2 + 4 * n] = "2"
    J["carried_over"] = {"values": len(carried), "proven right": sum(bool(lo[i, n] >= .995) for i, n in carried), "proven wrong": sum(bool(hi[i, n] < .995) for i, n in carried)}
    apart = os.path.join(out, "check-without-carry.tsv")
    open(apart, "w", newline="\n").write("\n".join("\t".join(r) for r in T) + "\n")
    import reliability_test as Q
    with contextlib.redirect_stdout(io.StringIO()) as text:
        Q.run(apart, os.path.join(out, "reliability.json"))
    q = J["reliability"] = json.load(open(os.path.join(out, "reliability.json")))
    J["top_allowed"] = [[bool(allowed[n][b] and q["top_allowed"][n][b]) for b in range(3)] for n in range(5)]
    json.dump(J, open(os.path.join(HERE, "results", "acceptance-confirm-D.json"), "w", newline="\n"), indent=1)
    for n in judged:
        print("\n" + n, judged[n][0]["time_ms"], "cut", judged[n][0]["cut_by_time_limit"])
        for g, t in judged[n][0]["tables"]["all players"].items():
            print(f"  {g:15s} " + " | ".join(f"P{c + 1} right {t[f'P{c + 1}']['right'][0]:5.1f} wrong {t[f'P{c + 1}']['wrong'][0]:4.1f} within .02 {t[f'P{c + 1}']['within 0.02'][0]:4.1f} untested {t[f'P{c + 1}']['untested'][0]:4.1f}" for c in range(5)), "| any wrong", t["all five"]["some_wrong"])
    print("\navg table reproduced:", J["avg_table_reproduced"], " machine load", J["machine_load"])
    for g, q_ in J["paired"].items():
        print(f"D - avg {g:10s}", q_)
    print("worse in", worse, " INSTALL", J["install"])
    print("carried", J["carried_over"], "\n" + text.getvalue())
    print("top_allowed for D", J["top_allowed"])


if __name__ == "__main__":
    {"freeze": freeze, "run": run}[sys.argv.pop(1)]()
