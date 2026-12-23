"""Builds one self-contained .tar.gz per GPU job for a rented Linux GPU (docs/COLAB_JOBS_20261224.md). CPU only; nothing is uploaded and no file outside the output folder is changed.
    build_bundle.py expert | metrics | supplement [--stand-in]       -> results/m2/colab/<job>.tar.gz, <job>-numbers.npz (stays here)
    build_bundle.py collect <folder of results> <out.npz>            supplement: result.npz with the numbers of this PC, as acceptance_v3_extra.py stronger wants it (wins [N, 5], games [N])
    build_bundle.py check <file.tar.gz>                              unpacks it into a temporary folder and tests what works without a GPU
Copies are patched, never the originals. In a bundle: code, nets, boards and pieces, and a running number per game drawn at random; no replay file, name, id, date or path. The table number -> game stays
on this PC (<job>-numbers.npz). supplement needs the finished report of v3 and takes only the positions of the supplement; --stand-in builds it from old positions for a test."""
import ast
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(HERE)
M2 = os.path.join(B, "results", "m2")
OUT = os.path.join(M2, "colab")
CODE = ["m6_common.py", "m6_fast.py", "m6_evals.py", "m6_fit.py", "m6_team.py", "m6_closed_loop.py", "m6_rollout_value.py", "m6_refine.py", "m6_refine_player.py", "m6_refine_player2.py", "m6_metrics2.py",
        "gpu_movegen/__init__.py", "gpu_movegen/movegen.py", "gpu_movegen/tables.py", "gpu_movegen/kernel.cu", "m6_kernels/__init__.py", "m6_kernels/m6_fast.cu", "m6_refine_kernels/refine.cu",
        "results/m2/m6/exact/run15-best-30min.pt", "results/m2/app-model/reliability.json"]
JOBS = {"expert": (["m6_expert.py", "remix_test.py", "results/expert-pilot-20261224.json", "results/m2/remix/dump-audit.tsv"], ["out"], "job_expert.py smoke      then: job_expert.py run      then once: job_expert.py confirm"),
        "metrics": (["results/metrics-retrain-frozen.json", "results/m2/m6/evals1/final.pt"], ["benchmarks/results/m2/m6/metrics2"], "job_metrics.py all --hours 3"),
        "supplement": ([], ["out"], "job_supplement.py")}
# one patch: where the compiler library is found
PATCH = {"gpu_movegen/movegen.py": [("def _library(pattern_win, pattern_linux):\n", "def _library(pattern_win, pattern_linux):\n    if os.name != \"nt\":\n        import prelude\n        return prelude.nvrtc_library()\n")]}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def numbering(*games):
    """Random running numbers for replay games: old numbers (their order is that of the files) -> new ones."""
    import numpy as np
    u = np.unique(np.concatenate([np.asarray(g).ravel() for g in games]))
    new = np.random.default_rng().permutation(len(u))
    return u, new, lambda g: new[np.searchsorted(u, g)].astype(np.int32)


def data_expert(d):
    import numpy as np
    import m6_expert as X
    import m6_refine as E_
    from m6_refine_player import bags, lowest
    c, T, held = X.starts()
    A, (_, b) = X.random_starts(held), X.bounds(held)
    bad = X.excluded_games() | set(held.tolist())
    assert not (set(T["game"].tolist()) | set(A["game"].tolist())) & bad and not set(c["game"].tolist()) & X.excluded_games()
    z, g = np.load(os.path.join(M2, "m6-netstudy", "real.npz")), X.game_rows()[1]                 # candidates of the confirmation, as m6_expert.confirmation before the search
    r, h, w = z["test_rows"].astype(np.int16), z["test_hold"].astype(np.int64), z["test_win"].astype(np.int64)
    used = {x[0] for x in E_.validation()[0]}
    for f in ("acceptance", "acceptance-final"):
        x = np.fromfile(os.path.join(M2, f, "states49.bin"), np.uint8).reshape(-1, 49)
        used |= {tuple(y) for y in np.ascontiguousarray(x[:, :40]).view("<u2").astype(int).tolist()}
    for f in (os.path.join(M2, "m6", "refine-player2", "positions.npz"), *(os.path.join(M2, "refit-w5", s + ".npz") for s in ("held", "heldplay", "heldhold"))):
        used |= {tuple(y) for y in np.load(f)["rows"].astype(int).tolist()}
    k = np.nonzero(lowest(r) >= 6)[0]
    k = k[[tuple(x) not in used for x in r[k].tolist()]]
    C = {"rows": r[k], "hold": h[k], "bag": bags(z["test_g0"].astype(np.int64), w[:, :1])[k, 0], "win": w[k], "game": g[k]}
    old, new, num = numbering(c["game"], T["game"], A["game"], C["game"], held)
    out = {"held": num(held)}
    for p, S in (("check", c), ("undecided", T), ("random", A), ("bounds", b), ("confirm", C)):
        out |= {f"{p}.{a}": num(v) if a == "game" else v for a, v in S.items()}
    np.savez_compressed(os.path.join(d, "data", "expert.npz"), **out)
    a = np.load(os.path.join(M2, "truth-audit", "audit.npz"))
    os.makedirs(os.path.join(d, "benchmarks", "results", "m2", "truth-audit"), exist_ok=True)
    np.savez_compressed(os.path.join(d, "benchmarks", "results", "m2", "truth-audit", "audit.npz"), **{k_: a[k_] for k_ in ("rows", "hold", "before", "bag", "win", "lo", "hi", "mid")})
    return old, new


def data_metrics(d):
    import numpy as np
    import torch
    import m6_metrics2 as Q
    tr, te = Q.replay_games()
    old, new, num = numbering(tr, te)
    S = Q.train_states()
    np.savez_compressed(os.path.join(d, "data", "metrics.npz"), train_game=num(tr), test_game=num(te), **{"train." + k: v.numpy().astype(np.int16 if k == "rows" else np.uint8) for k, v in S.items()})
    t = os.path.join(d, "benchmarks", "results", "m2")
    os.makedirs(os.path.join(t, "m6-netstudy"), exist_ok=True)
    z = np.load(os.path.join(M2, "m6-netstudy", "real.npz"))
    np.savez_compressed(os.path.join(t, "m6-netstudy", "real.npz"), **{k: z[k] for k in z.files if k.startswith("test_")})
    np.savez_compressed(os.path.join(t, "m6", "exact", "fit-split.npz"), val_rows=np.load(os.path.join(M2, "m6", "exact", "fit-split.npz"))["val_rows"])
    V = torch.load(os.path.join(M2, "m6", "exact", "fit-val-run15.pt"), map_location="cpu")
    torch.save({k: V[k] for k in ("rows", "hold", "g0", "win")}, os.path.join(t, "m6", "exact", "fit-val-run15.pt"))
    return old, new


def data_supplement(d, stand_in):
    import numpy as np
    if stand_in:                                                    # old positions, 30% after HOLD
        z = np.load(os.path.join(M2, "refit-w5", "play.npz"))
        i, src = np.load(os.path.join(M2, "refit-w5", "index-play-P5.npy"))[:20], None
        r, h, w, b, games = z["rows"][i], z["hold"][i], z["win"][i], z["bag"][i], 40
    else:
        D = os.path.join(M2, "acceptance-v3")
        assert os.path.exists(os.path.join(B, "results", "acceptance-v3.json")) and os.path.exists(os.path.join(D, "report.done.json")), "the report of v3 is not complete: none of its positions leaves this PC"
        src = np.load(os.path.join(M2, "acceptance-v3-supplement", "states.npz"))["index"]
        plan = json.load(open(os.path.join(M2, "acceptance-v3-supplement", "plan.json")))
        assert plan["states"] == len(src)
        games = int(re.match(r"(\d+) per state", plan["rule"]["games"])[1])
        x = np.fromfile(os.path.join(D, "states49.bin"), np.uint8).reshape(-1, 49)[src]
        r, h, w, b = np.ascontiguousarray(x[:, :40]).view("<u2"), x[:, 40], x[:, 41:47], x[:, 48]
        assert (np.load(os.path.join(D, "states.npz"))["before"][src] == b).all()
    n = len(r)
    p = np.random.default_rng().permutation(n)                      # the order says nothing about the test
    np.savez_compressed(os.path.join(d, "data", "states.npz"), rows=r[p].astype(np.int16), hold=h[p], win=w[p], bag=b[p], number=np.arange(n))
    json.dump({"games per state": games, "aim": 5, "player": "B"}, open(os.path.join(d, "data", "plan.json"), "w"))
    return (np.arange(n) if src is None else src)[p], np.arange(n)


def build(job, stand_in):
    os.makedirs(OUT, exist_ok=True)
    files, keep, how = JOBS[job]
    d = tempfile.mkdtemp(prefix="bundle-")
    try:
        os.makedirs(os.path.join(d, "data"))
        for f in [*CODE, *files]:
            q = os.path.join(d, "benchmarks", f)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            shutil.copyfile(os.path.join(B, f), q)
            for a, b in PATCH.get(f, []):
                s = open(q, encoding="utf-8").read()
                assert s.count(a) == 1, (f, a)
                open(q, "w", encoding="utf-8", newline="\n").write(s.replace(a, b))
        for f in ("prelude.py", "selfcheck.py", "start.py", f"job_{job}.py"):
            shutil.copyfile(os.path.join(HERE, f), os.path.join(d, f))
        ref = os.path.join(HERE, "reference.npz")
        if os.path.exists(ref):
            shutil.copyfile(ref, os.path.join(d, "reference.npz"))
        old, new = {"expert": lambda: data_expert(d), "metrics": lambda: data_metrics(d), "supplement": lambda: data_supplement(d, stand_in)}[job]()
        open(os.path.join(d, "KEEP.txt"), "w", newline="\n").write("\n".join(keep) + "\n")
        open(os.path.join(d, "README.txt"), "w", newline="\n").write(f"python start.py --safe <folder that survives the session> --hours 11.5 {how}\nNeeds: Linux, Python 3.12 or newer, torch 2.6 or newer with CUDA, numpy 2.\n")
        private(d)
        L = sorted(os.path.relpath(os.path.join(a, f), d).replace(os.sep, "/") for a, _, fs in os.walk(d) for f in fs)
        open(os.path.join(d, "SHA256.txt"), "w", newline="\n").writelines(f"{sha(os.path.join(d, f))}  {f}\n" for f in L)
        name = os.path.join(OUT, job + ("-stand-in" if stand_in else ""))

        def plain(t):                                               # no user name, no times of this PC
            t.uid = t.gid = 0
            t.uname = t.gname = ""
            t.mtime = 1_790_000_000
            return t
        with tarfile.open(name + ".tar.gz", "w:gz") as t:
            for f in [*L, "SHA256.txt"]:
                t.add(os.path.join(d, f), arcname=f"{job}/{f}", filter=plain)
        import numpy as np
        np.savez(name + "-numbers.npz", here=old, bundle=new)
        print(name + ".tar.gz", round(os.path.getsize(name + ".tar.gz") / 2 ** 20, 1), "MB,", len(L), "files", "" if os.path.exists(ref) else "| NO reference.npz: the self check cannot run yet")
        print("sha256", sha(name + ".tar.gz"))
    finally:
        shutil.rmtree(d, ignore_errors=True)


WORDS = re.compile(rb"sakur|[A-Za-z]:[\\/]+Users|/c/Users|\.ttrm|tetrio-plus|gameid|\b20\d\d-\d\d-\d\d[_T]\d\d", re.I)


def ids():
    """The replay ids of this PC (short hashes): none may be in a bundle."""
    s = set()
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        s.add(line[7:19].encode())
    return s


def private(d):
    """Stops when a file of the bundle has a user name, a path of this PC, a replay file name or a replay id; arrays may only have known names and numbers."""
    import numpy as np
    known, bad = ids(), []
    assert all(re.fullmatch(rb"[0-9a-f]{12}", x) for x in list(known)[:50])
    for a, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(a, f)
            raw = open(p, "rb").read()
            if f.endswith(".npz"):
                with np.load(p, allow_pickle=False) as z:
                    for k in z.files:
                        if z[k].dtype.kind not in "iufb":
                            bad.append((f, k, str(z[k].dtype)))
                raw = f.encode()
            for m in WORDS.finditer(raw):
                bad.append((os.path.relpath(p, d), m[0][:40]))
            if not f.endswith((".pt", ".f32")):
                bad += [(os.path.relpath(p, d), x) for x in set(re.findall(rb"(?<![0-9a-f])[0-9a-f]{12}(?![0-9a-f])", raw)) & known]
    if bad:
        sys.exit("private content, nothing is built:\n" + "\n".join(map(str, bad[:20])))


def check(path):
    """Unpacks and tests what works without a GPU: hashes, Python 3.12 syntax, loading of all data by the job itself, start.py with an interrupted job."""
    d = tempfile.mkdtemp(prefix="bundle-check-")
    try:
        with tarfile.open(path) as t:
            assert all(m.isfile() and not m.name.startswith(("/", "..")) and m.uname == "" for m in t.getmembers())
            t.extractall(d, filter="data")
        r = os.path.join(d, os.listdir(d)[0])
        job = os.path.basename(r)
        L = [x.rstrip("\n").split("  ", 1) for x in open(os.path.join(r, "SHA256.txt"))]
        assert all(sha(os.path.join(r, f)) == h for h, f in L) and len(L) == sum(len(fs) for _, _, fs in os.walk(r)) - 1
        for _, f in L:
            if f.endswith(".py"):
                ast.parse(open(os.path.join(r, f), encoding="utf-8").read(), f, feature_version=(3, 12))
        private(r)
        print("hashes, syntax and privacy: ok,", len(L), "files")
        # the job loads its data on the CPU: m6_cpu.py of this PC stands in for the GPU parts
        env = {**os.environ, "PYTHONPATH": B}
        code = f"import sys; sys.path.insert(0, {B!r}); import m6_cpu; sys.path.remove({B!r}); sys.argv = ['job_{job}.py', 'check']; import runpy; sys.path.insert(0, '.'); runpy.run_path('job_{job}.py', run_name='__main__')"
        env.pop("PYTHONPATH")
        x = subprocess.run([sys.executable, "-c", code], cwd=r, env=env, capture_output=True, text=True)
        print(x.stdout.strip()[-600:] or x.stderr[-1500:])
        assert x.returncode == 0
        # start.py: a job that writes a part per second is stopped, then goes on in a fresh copy of the bundle from the safe folder. The self check is replaced, it needs the GPU
        safe = os.path.join(d, "safe")
        os.makedirs(safe)
        toy = "import os,sys,time\nd=open('KEEP.txt').read().split()[0]\nfor i in range(6):\n    f=f'{d}/part-{i}.txt'\n    if os.path.exists(f):\n        print('kept',i);continue\n    if os.path.exists(d+'/STOP') or i==int(sys.argv[1]):\n        sys.exit(3)\n    open(f,'w').write(str(i))\nprint('complete')\n"
        got = []
        for n, stop in enumerate(("3", "9")):
            c = os.path.join(d, f"copy{n}")
            shutil.copytree(r, c)
            open(os.path.join(c, "toy.py"), "w").write(toy)
            open(os.path.join(c, "selfcheck.py"), "w").write("print('self check replaced')\n")
            h = [f"{sha(os.path.join(c, f))}  {f}\n" for _, f in L]
            open(os.path.join(c, "SHA256.txt"), "w", newline="\n").writelines(h)
            y = subprocess.run([sys.executable, "start.py", "--safe", safe, "toy.py", stop], cwd=c, capture_output=True, text=True)
            got.append((y.returncode, y.stdout.count("kept"), "complete" in y.stdout))
        assert got == [(3, 0, False), (0, 3, True)], (got, y.stdout, y.stderr)
        assert sum("part-" in x for x in open(os.path.join(safe, "RESULT-SHA256.txt"))) == 6
        open(os.path.join(c, "README.txt"), "a").write("x")
        y = subprocess.run([sys.executable, "start.py", "--safe", safe, "toy.py", "9"], cwd=c, capture_output=True, text=True)
        assert y.returncode and "damaged file: README.txt" in y.stderr
        print("start.py: interrupted, continued from the safe folder, damaged file refused: ok")
        print("CHECK OK", job)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def collect(folder, out):
    import numpy as np
    for line in open(os.path.join(folder, "RESULT-SHA256.txt")):
        h, f = line.rstrip("\n").split("  ", 1)
        assert sha(os.path.join(folder, f)) == h, "damaged result: " + f
    r, m = np.load(os.path.join(folder, "out", "result.npz")), np.load(os.path.join(OUT, "supplement-numbers.npz"))
    n = len(np.load(os.path.join(M2, "acceptance-v3", "states.npz"))["w"])
    assert len(m["here"]) == len(r["number"]) and (r["wins"] <= r["games"][:, None]).all() and (np.diff(r["wins"], axis=1) <= 0).all()
    w, g = np.zeros((n, 5), np.int64), np.zeros(n, np.int64)
    w[m["here"][r["number"]]], g[m["here"][r["number"]]] = r["wins"], r["games"]
    np.savez(out, wins=w, games=g)
    print("states", int((g > 0).sum()), "games per state", sorted(set(g[g > 0].tolist())))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--stand-in"]
    stand = "--stand-in" in sys.argv
    if not a or a[0] not in (*JOBS, "check", "collect"):
        sys.exit(__doc__)
    sys.argv = [sys.argv[0], "--cpu"]                               # the modules of this PC load without a GPU
    sys.path.insert(0, B)
    if a[0] == "check":
        check(os.path.abspath(a[1]))
    elif a[0] == "collect":
        collect(a[1], a[2])
    else:
        build(a[0], stand)
