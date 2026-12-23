"""Third formal acceptance test, one chain after a freeze commit. Protocol: docs/ACCEPTANCE_V3_PLAN_20261223.md.

    acceptance_v3.py freeze [--candidate <model folder, default the installed app-model>] [--player <net.pt, default run15-best-30min>]
                                 writes results/acceptance-v3-frozen.json. Commit it (with this script and the protocol) BEFORE "run".
    acceptance_v3.py run [--hours H]   everything: extract, overlap, draw, shown (once), proofs, games, report. With --hours it stops itself after H
                                 hours; the same command continues, so the run can be done in parts. Nothing but counts is printed before the end.
    acceptance_v3.py status      stages and counts only, never results
    acceptance_v3.py test        the same chain on a few OLD replays in its own folder (never the reserved ones)
Environment: TETRIO_REPLAYS = folder of the .ttrm files.
Data: only replays whose file name is dated 2026-12-15 or later. They are not opened before the frozen file is part of HEAD.
Stop: create results/m2/acceptance-v3/STOP (GPU processes end by themselves, CPU provers are ended and continue later; delete STOP to go on).
End markers: <stage>.done.json, written only after the counts of the stage were checked, with hashes of its files."""
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

import acceptance as A
import acceptance_final as F
import acceptance_final_report as R

ROOT, HERE = os.path.dirname(A.HERE), A.HERE
a = sys.argv[1:]
TEST = bool(a) and a[0] == "test"
D = os.path.join(A.M2, "acceptance-v3" + ("-test" if TEST else ""))
FROZEN = os.path.join(D, "frozen.json") if TEST else os.path.join(HERE, "results", "acceptance-v3-frozen.json")
STOP = os.path.join(D, "STOP")
CUT = "2026-12-15"
F.D = D                                                       # bounds() of acceptance_final_report reads the proofs from here
CODE = ["benchmarks/acceptance_v3.py", "benchmarks/acceptance_app/Program.cs", "benchmarks/acceptance_app/AcceptanceApp.csproj", "benchmarks/acceptance.py", "benchmarks/acceptance_final.py",
        "benchmarks/acceptance_final_report.py", "benchmarks/m6_common.py", "benchmarks/m6_fast.py", "benchmarks/replay_full_state.py",
        *("benchmarks/gpu_movegen/" + f for f in ("__init__.py", "movegen.py", "tables.py", "kernel.cu")), "benchmarks/m6_kernels/__init__.py", "benchmarks/m6_kernels/m6_fast.cu",
        "tools/replay-extract/extract.mjs", "tools/replay-extract/package-lock.json", "docs/ACCEPTANCE_V3_PLAN_20261223.md"]
P = {c: i for i, c in enumerate("ijlostz")}
KIND = ["proven right", "wrong", "right (95%)", "within .01", "within .02", "not testable"]


class Stopped(Exception):
    pass


def opt(n, d):
    return type(d)(a[a.index(n) + 1]) if n in a else d


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def folder_sha(d):
    return {os.path.relpath(f, d).replace("\\", "/"): sha(f) for f in sorted(glob.glob(os.path.join(d, "**"), recursive=True)) if os.path.isfile(f)}


def git(*x):
    return subprocess.run(["git", "-C", ROOT, *x], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def write(path, obj):
    with open(path + ".tmp", "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def marker(s):
    return os.path.join(D, s + ".done.json")


def finish(s, files=(), **info):
    write(marker(s), {"stage": s, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {os.path.relpath(f, D).replace("\\", "/"): sha(f) for f in files if f.startswith(D)}, **info})
    print(time.strftime("%H:%M"), "stage complete:", s, info, flush=True)


def is_done(s):
    return os.path.exists(marker(s))


# ------------------------------------------------ freeze ------------------------------------------------
def freeze(candidate, player):
    assert not os.path.exists(FROZEN), "already frozen"
    os.makedirs(D, exist_ok=True)
    if not TEST:
        # the extractor is a local, untracked tool: it is held by its hash in the frozen file, not by a commit
        assert not git("status", "--porcelain", "--", "tools/ContinuationRuntime", *[c for c in CODE if not c.startswith("tools/replay-extract/")]), "commit the runtime, these scripts and the protocol first"
    bin_ = os.path.join(D, "bin")
    os.makedirs(bin_, exist_ok=True)
    shutil.copy(os.path.join(A.M2, "acceptance-final", "build", "bagproof-fixed.exe"), os.path.join(bin_, "bagproof.exe"))
    shutil.copy(os.path.join(A.XF, "bin", "solver.exe"), bin_)
    shutil.copy(os.path.join(A.XF, "order2.f32"), bin_)
    v2, m5f = os.path.join(A.M2, "m5c2-models", "A_m5c2_final_seed0.pt"), os.path.join(A.M2, "m5f", "models", "control_final.pt")
    rel = lambda x: os.path.relpath(os.path.abspath(x), ROOT).replace("\\", "/")      # noqa: E731
    small = dict(uniform=40, extra=[[6, 9, 5], [10, 20, 10]], games={"v2-b16d5": 20, "run15-b64d5": 20, "m5f-b64d5": 10}, prove_ms=500, rust_secs=1, bag_secs=1, bag_n=[3, 4, 5])
    full = dict(uniform=1250, extra=[[6, 9, 150], [10, 20, 200]], games={"v2-b16d5": 600, "run15-b64d5": 600, "m5f-b64d5": 150}, prove_ms=8000, rust_secs=2, bag_secs=20, bag_n=[3, 4, 5])
    z = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"), "runtime_tree": git("rev-parse", "HEAD:tools/ContinuationRuntime"),
         "code": {c: sha(os.path.join(ROOT, c)) for c in CODE if TEST is False or os.path.exists(os.path.join(ROOT, c))},
         "data": f"file name dated {CUT} or later" if not TEST else "old replays (chain test)",
         "models": {k: {"folder": rel(v), "files": folder_sha(v)} for k, v in (("candidate", candidate),)},
         # bands: 0 = min height 0-5, 1 = 6-9, 2 = 10+. The headline player of a state follows from its min height alone, so every state has ONE
         # player and its 95% limits need no correction. m5f is a second, separate table (it shares no weights with the net under test).
         "players": [{"name": "v2-b16d5", "net": rel(v2), "kind": "old", "beam": 16, "depth": 5, "bands": [0], "table": "headline"},
                     {"name": "run15-b64d5", "net": rel(player), "kind": "m6", "beam": 64, "depth": 5, "bands": [1, 2], "table": "headline"},
                     {"name": "m5f-b64d5", "net": rel(m5f), "kind": "old", "beam": 64, "depth": 5, "bands": [1, 2], "table": "second"}],
         "criteria": {"author": "proposal of the coordinator, not confirmed by the user",
                      "rules": [["1a: all five right or within .02, positions with a testable upper side", ">=", 95.0], ["some value wrong, all positions", "<=", 2.0], ["some value wrong, min height 0-5", "<=", 0.5]],
                      "changed": "2026-12-23, before the freeze, from old data only: 1a replaces 'all positions >= 95%', which no model could reach (ceiling 94.1% on the last set)",
                      "denominator_1a": "a position is left out only if no value is judged wrong and at least one value is not testable with (proven upper bound - shown 2 decimals) > .02",
                      "reported_1b": "the same share over all positions, and the share left out by height; not a criterion",
                      "not_a_criterion": "the user's goal: all five values right to 2 decimals (own line in the report)"},
         "plan": small if TEST else full, "bin": folder_sha(bin_)}
    for p in z["players"]:
        p["sha256"] = sha(os.path.join(ROOT, p["net"]))
    write(FROZEN, z)
    print("frozen" if TEST else f"frozen: {rel(FROZEN)}\nCommit this file now. The draw uses the hash of that commit as its seed.")


def frozen():
    """The frozen plan; stops when anything differs from it, or when it is not committed."""
    z = json.load(open(FROZEN, encoding="utf-8"))
    if TEST:
        return z, "0123456789abcdef" * 2
    rel = os.path.relpath(FROZEN, ROOT).replace("\\", "/")
    assert json.loads(git("show", "HEAD:" + rel)) == z, "commit the frozen file first"
    for c, h in z["code"].items():
        assert sha(os.path.join(ROOT, c)) == h, f"{c} changed after the freeze"
    return z, git("log", "-1", "--format=%H", "--", rel)


def check_models(z):
    for k, m in z["models"].items():
        assert folder_sha(os.path.join(ROOT, m["folder"])) == m["files"], f"model {k} changed after the freeze"
    assert folder_sha(os.path.join(D, "bin")) == z["bin"], "programs changed after the freeze"
    for p in z["players"]:
        assert sha(os.path.join(ROOT, p["net"])) == p["sha256"], p["name"]


# ------------------------------------------------ data ------------------------------------------------
def extract(folder):
    """Only the chosen files are copied, to a folder outside the repository that is removed afterwards. No file or player name is printed or kept."""
    date = lambda n: (re.findall(r"20\d\d-\d\d-\d\d", n) or [""])[-1]      # noqa: E731
    names = sorted(n for n in os.listdir(folder) if n.endswith(".ttrm"))
    use = [n for n in names if "2026" <= date(n) < CUT][:6] if TEST else [n for n in names if date(n) >= CUT]
    assert use, "no replays"
    t = tempfile.mkdtemp(prefix="v3-")
    try:
        for n in use:
            shutil.copy(os.path.join(folder, n), t)
        q = dict(check=True, capture_output=True, text=True, encoding="utf-8")
        locks, summ, out = (os.path.join(D, x) for x in ("locks.jsonl", "locks-summary.json", "boards.jsonl"))
        try:
            subprocess.run(["node", os.path.join(ROOT, "tools", "replay-extract", "extract.mjs"), t, locks, summ, "anon"], **q)
            subprocess.run([sys.executable, "-I", os.path.join(HERE, "replay_full_state.py"), t, locks, summ, out], **q)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"extraction failed with exit code {e.returncode} (its text is not shown: it may hold names)") from None
        earlier = [n for n in names if date(n) < CUT and n not in use]
        copies = {sha(os.path.join(folder, n)) for n in earlier} & {sha(os.path.join(t, n)) for n in use}
    finally:
        shutil.rmtree(t, ignore_errors=True)
    s = json.load(open(summ, encoding="utf-8"))
    n = sum(1 for _ in open(out, encoding="utf-8"))
    assert n > 0, "empty result"
    assert not copies or TEST, "a reserved file is a copy of an older one"
    finish("extract", [locks, summ, out], files_used=len(use), rounds=s.get("rounds"), rounds_not_reproduced=len(s["mismatched"]) + len(s["errors"]), positions=n)


def positions(path):
    """game id -> [(piece number, next, hold pressed, state or None)]"""
    g = {}
    for line in open(path, encoding="utf-8"):
        e = json.loads(line)
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        s = None
        if len(r) <= 20 and all(0 <= v < 1023 for v in r) and len(e["next"]) == 5:
            s = dict(rows=r + [0] * (20 - len(r)), hold=7 if e["hold"] is None else P[e["hold"]], cur=P[e["cur"]], nx=[P[c] for c in e["next"]], bag=sum(1 << P[c] for c in e["bag_rem"]) or 127)
        g.setdefault(e["id"], []).append((e["i"], [P[c] for c in e["next"]], bool(e["hold_used"]), s))
    return g


def pkey(s):
    return bytes(np.array(s["rows"], np.uint16)) + bytes([s["hold"], s["cur"], *s["nx"]])


def overlap():
    """A game counts as known when its id is in the earlier data, or when it shares 3 or more positions with earlier games (board of at least 8
    cells, same hold, current piece and queue): the same round under another file name. Known games are left out."""
    new = positions(os.path.join(D, "boards.jsonl"))
    want = {}
    for k, g in new.items():
        for x in g:
            if x[3] and sum(bin(v).count("1") for v in x[3]["rows"]) >= 8:
                want.setdefault(pkey(x[3]), set()).add(k)
    ids, twin = set(), {}
    for k, g in positions(os.path.join(A.M2, "boards_full.jsonl")).items():
        ids.add(k)
        for x in g:
            if x[3]:
                for m in want.get(pkey(x[3]), ()):
                    twin[m] = twin.get(m, 0) + 1
    same_id, same_pos = set(new) & ids, {k for k, n in twin.items() if n >= 3}
    known = same_id | same_pos
    if TEST:
        assert known == set(new) and len(same_pos) > .9 * len(new), "old replays must all be recognised as known"
        known = set()                                         # the test goes on with them
    fresh = [k for k in new if k not in known]
    assert fresh, "no fresh game"
    f = os.path.join(D, "fresh.json")
    write(f, sorted(fresh))                                   # hashed ids only
    finish("overlap", [f], games=len(new), known_by_id=len(same_id), known_by_positions=len(same_pos), games_with_1_or_2_shared_positions=sum(n < 3 for n in twin.values()), fresh=len(fresh))


def draw(z, commit):
    q = z["plan"]
    keep = set(json.load(open(os.path.join(D, "fresh.json"))))
    games_ = [g for k, g in sorted(positions(os.path.join(D, "boards.jsonl")).items()) if k in keep]
    take = lambda g, p: (g & ~(1 << p)) or 127      # noqa: E731
    S = []
    for gi, g in enumerate(games_):
        g.sort(key=lambda x: x[0])
        for k, (i, nx, held, s) in enumerate(g):
            if s is None:
                continue
            S.append((s["rows"], s["hold"], [s["cur"]] + s["nx"], s["bag"], gi, i, 0))
            if held and s["hold"] != 7:
                S.append((s["rows"], 8 + s["cur"], [s["hold"]] + s["nx"], s["bag"], gi, i, 1))
            elif held and k + 1 < len(g) and g[k + 1][1][:3] == nx[2:]:          # first HOLD of the game: the next piece comes up, one more is revealed
                S.append((s["rows"], 8 + s["cur"], nx + [g[k + 1][1][3]], take(s["bag"], nx[0]), gi, i, 1))
    h = np.concatenate([A.min_height(x) for x in np.array_split(np.array([s[0] for s in S], np.uint16), 40)])
    band = np.digitize(h, [6, 10])
    share = np.bincount(band, minlength=3) / len(S)
    rng = np.random.default_rng(int(commit[:15], 16))         # nobody knows it before the freeze commit exists
    part = [rng.choice(len(S), min(q["uniform"], len(S)), replace=False)]
    for lo, hi, n in q["extra"]:
        c = np.setdiff1d(np.nonzero((h >= lo) & (h <= hi))[0], np.concatenate(part))
        part.append(rng.choice(c, min(n, len(c)), replace=False))
    i = rng.permutation(np.concatenate(part))
    w = (share / np.maximum(np.bincount(band[i], minlength=3), 1))[band[i]]
    rec, before, lines = np.zeros(len(i), A.REC), np.zeros(len(i), np.uint8), []
    for j, k in enumerate(i):
        rows, hold, pcs, bag, _, _, held = S[k]
        g = bag
        for p in pcs[1:]:
            assert g >> p & 1, "queue does not fit the bag"
            g = take(g, p)
        rec[j], before[j] = (tuple(rows), hold, tuple(pcs), g), bag
        lines.append(f"{j}\t{','.join(map(str, rows))}\t{pcs[0]}\t{hold - 8 if hold > 7 else hold}\t{held}\t{','.join(map(str, pcs[1:]))}\t{bag}\t-")
    f = [os.path.join(D, x) for x in ("states.tsv", "states48.bin", "states49.bin", "states.npz")]
    open(f[0], "w", newline="\n").write("\n".join(lines) + "\n")
    rec.tofile(f[1])
    np.concatenate([rec.view(np.uint8).reshape(-1, 48), before[:, None]], 1).tofile(f[2])
    _, game = np.unique([S[k][4] for k in i], return_inverse=True)
    np.savez(f[3], before=before, minh=h[i], band=band[i], w=w, game=game, after_hold=np.array([S[k][6] for k in i]), turn=np.array([S[k][5] for k in i]))
    finish("draw", f, seed_from=commit, positions=len(S), states=len(i), games=int(game.max() + 1), per_band=np.bincount(band[i], minlength=3).tolist(), population_share=share.round(4).tolist(), after_hold=int(sum(S[k][6] for k in i)))


# ------------------------------------------------ shown values ------------------------------------------------
def app():
    return os.path.join(D, "build", "bin", "AcceptanceApp", "release", "AcceptanceApp.exe")


def shown(z):
    """The app's display path with its default threads and time limit (metrics net included), runtime = the frozen tree, one run per configuration.
    A run that breaks off starts again; a complete one is never repeated."""
    assert git("rev-parse", "HEAD:tools/ContinuationRuntime") == z["runtime_tree"], "HEAD has another runtime"
    if not os.path.exists(app()):
        t = tempfile.mkdtemp()
        subprocess.run(["git", "-C", ROOT, "archive", "--format=zip", "-o", os.path.join(t, "h.zip"), z["commit"], "tools/ContinuationRuntime"], check=True)
        shutil.unpack_archive(os.path.join(t, "h.zip"), t)
        shutil.copytree(os.path.join(HERE, "acceptance_app"), os.path.join(t, "benchmarks", "acceptance_app"), ignore=shutil.ignore_patterns("bin", "obj"))
        subprocess.run(["dotnet", "build", os.path.join(t, "benchmarks", "acceptance_app", "AcceptanceApp.csproj"), "-c", "Release", "--artifacts-path", os.path.join(D, "build"), "-v", "q", "-nologo", "-m:2"], check=True, stdout=subprocess.DEVNULL)
        shutil.rmtree(t, ignore_errors=True)
    n, files, info = len(open(os.path.join(D, "states.tsv")).readlines()), [], {}
    load = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average"], capture_output=True, text=True).stdout.strip()
    for k in ("candidate",):
        out = os.path.join(D, f"shown-{k}.tsv")
        if not os.path.exists(out):
            subprocess.run([app(), "display", os.path.join(ROOT, z["models"][k]["folder"]), os.path.join(D, "states.tsv"), out + ".part"], check=True, stdout=subprocess.DEVNULL)
            os.replace(out + ".part", out)
        L = [x.rstrip("\n").split("\t") for x in open(out)]
        assert [int(x[0]) for x in L] == list(range(n)), out
        files.append(out)
        info[k] = {"cut_by_time_limit": sum(x[23] == "1" for x in L), "ms_p95": round(float(np.quantile([float(x[24]) for x in L], .95)), 1), "with_metrics": sum(x[25] == "1" for x in L), "with_reliability": sum(x[26] != "-1" for x in L)}
    finish("shown", files, cpu_load_percent_before=load, **info)


# ------------------------------------------------ proofs ------------------------------------------------
def cpu_run(cmd, env, check=True):
    """A CPU program that writes finished states line by line: ended when STOP appears, it continues with the missing states later."""
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    while p.poll() is None:
        if os.path.exists(STOP):
            p.terminate()
            p.wait()
            raise Stopped
        time.sleep(1)
    assert p.returncode == 0 or not check, f"{os.path.basename(cmd[0])} ended with {p.returncode}"
    return p.returncode


def whole_lines(path):
    """Drops a last line that was cut off by a stop."""
    if os.path.exists(path):
        b = open(path, "rb").read()
        if b and not b.endswith(b"\n"):
            with open(path, "wb") as f:
                f.write(b[:b.rfind(b"\n") + 1])


def proofs(z):
    q, W, B = z["plan"], opt("--workers", 4), os.path.join(D, "bin")
    rec = np.fromfile(os.path.join(D, "states48.bin"), A.REC)
    N, env = len(rec), {**os.environ, "ORDER_NET": os.path.join(B, "order2.f32"), "LAZY1": "50000", "LAZY2": "100000"}
    f1, f2 = os.path.join(D, "prove.tsv"), os.path.join(D, "rust.tsv")
    [whole_lines(f) for f in (f1, f2, *glob.glob(os.path.join(D, "bag", "*.tsv")))]
    cpu_run([app(), "prove", os.path.join(B, "order2.f32"), os.path.join(D, "states49.bin"), f1, str(W), str(q["prove_ms"])], env)
    T = A.table(f1)
    assert sorted(T) == list(range(N)) and all(len(v) == 11 for v in T.values()), "C# proofs incomplete"
    cpu_run([os.path.join(B, "solver.exe"), "solve", os.path.join(D, "states48.bin"), f2, str(W), "512", str(q["rust_secs"]), "5"], env)
    assert sum(x.rstrip().endswith("end") for x in open(f2)) == N, "Rust proofs incomplete"
    os.makedirs(os.path.join(D, "bag"), exist_ok=True)
    failed, files = {}, [f1, f2]
    for n in q["bag_n"]:
        i = np.array([k for k in range(N) if T[k][5 + n - 1] > .995 and T[k][n - 1] < .995], int)
        errors = []

        def worker(k, n=n, i=i):
            try:
                f, size = os.path.join(D, "bag", f"n{n}-{k}"), len(i[k::W])
                if not os.path.exists(f + ".txt"):
                    rec[i[k::W]].tofile(f + ".bin")
                    open(f + ".txt", "w").write(" ".join(map(str, i[k::W])))
                while size:
                    code = cpu_run([os.path.join(B, "bagproof.exe"), "bagrun", f + ".bin", f + ".tsv", str(q["bag_secs"]), str(n), "20", "0", "100000", str(n)], env, check=False)
                    have = {int(x.split("\t")[0]) for x in open(f + ".tsv")} if os.path.exists(f + ".tsv") else set()
                    if len(have) == size:
                        return
                    assert code != 0, "ended early without an error"
                    whole_lines(f + ".tsv")
                    bad = min(set(range(size)) - have)        # no bound from this prover; the state stays in the sample
                    open(f + ".tsv", "a", newline="\n").write("\t".join([str(bad), str(n), "0.000000", "crash", *["0"] * 8]) + "\n")
            except BaseException as e:
                errors.append(e)
        t = [threading.Thread(target=worker, args=(k,)) for k in range(W)]
        [x.start() for x in t]
        [x.join() for x in t]
        if any(isinstance(e, Stopped) for e in errors):
            raise Stopped
        assert not errors, errors
        done = sorted(glob.glob(os.path.join(D, "bag", f"n{n}-*.tsv")))
        lines = [x.split("\t") for f in done for x in open(f)]
        assert len(lines) == len(i), f"plan proofs of P_{n} incomplete"
        failed[f"P{n}"] = sum(x[3] == "crash" for x in lines)
        files += done + [f[:-4] + ".txt" for f in done]
    finish("proofs", files, states=N, plan_prover_failed=failed)


# ------------------------------------------------ games ------------------------------------------------
def games(z, name):
    """A fixed number of games per state; prints progress only, never a win rate."""
    import m6_common as C
    import m6_fast
    torch, dev = C.torch, C.dev
    C.move_feats = m6_fast.move_feats
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 1.4) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    p = next(x for x in z["players"] if x["name"] == name)
    path, inner = os.path.join(ROOT, p["net"]), None
    if p["kind"] == "old":
        net = C.OldNet(path)
    else:
        ck = torch.load(path, map_location=dev, weights_only=False)
        net, inner = C.load_net(path), C.Net(**ck["pcfg"]).to(dev).eval()
        inner.load_state_dict(ck["proxy"])
    s, rec = dict(np.load(os.path.join(D, "states.npz"))), np.fromfile(os.path.join(D, "states48.bin"), A.REC)
    goal = z["plan"]["games"][name] * np.isin(s["band"], p["bands"])      # by min height alone; the same number for every state, whatever happens
    out, block, per = os.path.join(D, f"play-{name}.npz"), max(8, 12000 // p["beam"]), 10
    assert (goal % per == 0).all()
    T = dict(np.load(out)) if os.path.exists(out) else dict(wins=np.zeros((len(rec), 5), int), games=np.zeros(len(rec), int), rounds=np.zeros(1, int))
    base, t0 = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) * 1000, time.time()
    while (T["games"] < goal).any():
        ix = np.repeat(np.nonzero(T["games"] < goal)[0], per)
        T["rounds"] += 1
        r, E, cap = rec[ix], len(ix), 300
        rows, hold = torch.from_numpy(r["rows"].astype(np.int16)).to(dev), torch.from_numpy(r["hold"].astype(np.int64)).to(dev)
        win, gen = torch.from_numpy(r["w"].astype(np.int64)).to(dev), torch.Generator(device=dev).manual_seed(base + int(T["rounds"][0]))
        seq, aft = (torch.empty(E, cap + 8, dtype=torch.uint8, device=dev) for _ in range(2))
        g = torch.from_numpy(s["before"][ix].astype(np.int64)).to(dev)
        seq[:, 0], aft[:, 0] = win[:, 0], g                   # the current piece may come from the hold: it does not touch the bag
        for t in range(1, cap + 8):
            c = win[:, t] if t < 6 else C.draw(g, gen)
            g = C.bag_after(g, c)
            seq[:, t], aft[:, t] = c, g
        assert (aft[:, 5].cpu().numpy() == r["bag"]).all()
        need, act = torch.full((E,), 5, device=dev), torch.arange(E, device=dev)
        for t in range(cap):
            if len(act) == 0:
                break
            nxt = []
            for x in act.split(block):
                if os.path.exists(STOP):
                    torch.cuda.synchronize()
                    sys.exit(3)
                w = t + torch.arange(6, device=dev)
                b, c, _ = C.pick_beam(net, rows[x], hold[x], need[x], seq[x][:, w].long(), aft[x][:, w].long(), p["depth"], p["beam"], inner=inner, top=48)
                x, b = x[b >= 0], b[b >= 0]
                if len(x):
                    rows[x], hold[x] = c[0][b], c[1][b]
                    need[x] -= (c[2][b] != 0).long()
                    nxt.append(x[need[x] > 0])
            act = torch.cat(nxt) if nxt else act[:0]
        won = ((5 - need).cpu().numpy()[:, None] > np.arange(5)).reshape(-1, per, 5).sum(1)
        T["wins"][ix[::per]] += won
        T["games"][ix[::per]] += per
        np.savez(out[:-4] + ".tmp.npz", **T)
        os.replace(out[:-4] + ".tmp.npz", out)
        print(f"{time.strftime('%H:%M')} {name}: {int(T['games'].sum())} of {int(goal.sum())} games, {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)
    assert (T["games"] == goal).all()
    finish("games-" + name, [out], games=int(goal.sum()), seconds_this_run=round(time.time() - t0))


# ------------------------------------------------ report ------------------------------------------------
def judge(v, L, lo, hi):
    """truth in [L, hi]: L = proven, or the 95% lower limit of the player's win rate; hi = proven only. See KIND.
    "right (95%)": every value of [L, hi] rounds to the shown 2 decimals; for a shown 1.00 that is L >= .995."""
    d, r2 = np.floor(v * 100 + .5).astype(int), lambda x: np.floor(x * 100 + .5).astype(int)
    k = np.full(v.shape, 5)
    for c, x in ((4, .02), (3, .01)):
        k[(d / 100 - L <= x + 1e-9) & (hi - d / 100 <= x + 1e-9)] = c
    k[(r2(L + 1e-9) == d) & (r2(hi) == d)] = 2
    k[((d - .5) / 100 > hi + 1e-6) | ((d + .5) / 100 <= L - 1e-6)] = 1
    k[((r2(lo) == d) & (r2(hi) == d)) | ((hi - lo <= 1e-4) & (np.abs(v - (lo + hi) / 2) <= 2e-4))] = 0
    return k


def left_out(k, v, hi):
    """Positions outside the denominator of criterion 1a: no value judged wrong, and at least one value that is not testable while its
    proven upper bound is more than .02 above the shown 2 decimals (no number of games can settle it)."""
    up = (k == 5) & (hi - np.floor(v * 100 + .5) / 100 > .02 + 1e-9)
    return up.any(1) & ~(k == 1).any(1)


def limits(plays, lo, hi, alpha=.05):
    """plays: at most one player per state."""
    L = lo.copy()
    for q in plays:
        for i in np.nonzero(q["games"])[0]:
            for c in range(5):
                L[i, c] = max(L[i, c], R.lower(q["wins"][i, c], q["games"][i], alpha))
    return np.minimum(L, np.maximum(hi, lo))


def report(z):
    need = ["extract", "overlap", "draw", "shown", "proofs"] + ["games-" + p["name"] for p in z["players"]]
    for s in need:                                            # no table before everything is there and unchanged
        assert is_done(s), f"{s} is not complete"
        for f, h in json.load(open(marker(s)))["files"].items():
            assert sha(os.path.join(D, f)) == h, f"{f} changed after its stage"
    s = dict(np.load(os.path.join(D, "states.npz")))
    N, w, game, band = len(s["w"]), s["w"], s["game"], s["band"]
    lo, hi, _, conflict = R.bounds(N, True)
    play = {p["name"]: dict(np.load(os.path.join(D, f"play-{p['name']}.npz"))) for p in z["players"]}
    X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D, "shown-candidate.tsv"))]
    v, cls, low, high = (np.array([[float(y) for y in x[c:c + 5]] for x in X]) for c in (3, 26, 31, 36))
    ng = game.max() + 1
    mult = np.stack([np.bincount(x, minlength=ng) for x in np.random.default_rng(0).integers(0, ng, (2000, ng))])[:, game]

    def share(x, sel):
        ww = w * sel
        b = (mult * ww * x).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
        return [round(100 * float((ww * x).sum() / max(ww.sum(), 1e-12)), 2), round(100 * float(b.std()), 2)]
    groups = {"all": band >= 0, "min height 0-5": band == 0, "min height 6-9": band == 1, "min height 10+": band == 2, "spawn": s["after_hold"] == 0, "after hold": s["after_hold"] == 1}
    J = {"frozen": {k: z[k] for k in ("time", "commit", "runtime_tree")}, "states": N, "games_sampled": int(ng), "conflicts_between_proofs": conflict, "wins_against_proven_zero": int(sum(((q["wins"] > 0) & (hi < 1e-9)).sum() for q in play.values())),
         "stages": {x: {k: y for k, y in json.load(open(marker(x))).items() if k != "files"} for x in need}, "note": "limits: 95% for each single value; lines about all five values are not 95% statements, except where marked joint", "tables": {}}
    head = [p["name"] for p in z["players"] if p["table"] == "headline"]
    second = ["v2-b16d5"] + [p["name"] for p in z["players"] if p["table"] == "second"]
    K = {}
    for title, names, alpha in (("headline: one assigned player per state", head, .05), ("joint: the same with 99% limits per value (all five together at least 95%)", head, .01), ("m5f instead of run15 at min height 6+ (shares no weights with the net under test)", second, .05)):
        L = limits([play[n] for n in names], lo, hi, alpha)
        k = K[title] = judge(v, L, lo, hi)
        out_1a = left_out(k, v, hi)
        t = J["tables"][title] = {"players": names}
        for g, sel in groups.items():
            t[g] = {"states": int(sel.sum())}
            for n in range(5):
                x = k[:, n]
                t[g][f"P{n + 1}"] = {**{m: share(x == c, sel) for c, m in enumerate(KIND)}, "counts": np.bincount(x[sel], minlength=6).tolist()}
            t[g]["all five"] = {"GOAL: all right to 2 decimals (proven or 95% per value)": share(((k == 0) | (k == 2)).all(1), sel), "all proven right": share((k == 0).all(1), sel),
                                "all right or within .02 (1b, all positions)": share(((k != 1) & (k != 5)).all(1), sel),
                                "all right or within .02 (1a, testable upper side)": share(((k != 1) & (k != 5)).all(1), sel & ~out_1a), "left out of 1a": share(out_1a, sel), "some value wrong (a minimum)": share((k == 1).any(1), sel), "some value not testable": share((k == 5).any(1), sel)}
        if title.startswith("headline"):
            Lh, kh = L, k
    t = J["tables"]["headline: one assigned player per state"]
    got = {"1a: all five right or within .02, positions with a testable upper side": t["all"]["all five"]["all right or within .02 (1a, testable upper side)"], "some value wrong, all positions": t["all"]["all five"]["some value wrong (a minimum)"], "some value wrong, min height 0-5": t["min height 0-5"]["all five"]["some value wrong (a minimum)"]}
    J["criteria"] = {"author": z["criteria"]["author"], "rules": [{"rule": f"{a_} {op} {x}%", "measured": got[a_], "met": bool(got[a_][0] >= x if op == ">=" else got[a_][0] <= x)} for a_, op, x in z["criteria"]["rules"]],
                     "1b (reported, not a criterion)": {"all five right or within .02, all positions": t["all"]["all five"]["all right or within .02 (1b, all positions)"],
                                                        "left out of 1a": {g: t[g]["all five"]["left out of 1a"] for g in list(groups)[:4]},
                                                        "states_left_out": {g: int((left_out(kh, v, hi) & groups[g]).sum()) for g in list(groups)[:4]},
                                                        "note": "ceiling of this share on the last set: 94.1%; the earlier version of criterion 1 (>= 95% of all positions) could not be met by any model"}}
    # high side: shown clearly above everything the player reached, without a proof against it -> suspicious, but not testable
    rate, G = np.full((N, 5), np.nan), np.zeros(N, int)
    for n in head:
        i = play[n]["games"] > 0
        rate[i], G[i] = (play[n]["wins"] / np.maximum(play[n]["games"], 1)[:, None])[i], play[n]["games"][i]
    top = np.array([[1 - R.lower(g - round(x * g), g, .05) if g else 1 for x in r] for r, g in zip(rate, G)])
    J["high_side_suspects_not_counted_as_wrong"] = {f"P{n + 1}": share((v[:, n] > top[:, n] + .02) & (v[:, n] <= hi[:, n] + .005) & (hi[:, n] - lo[:, n] > 1e-4), band >= 0) for n in range(5)}
    # expected verdicts by chance alone
    mid = (hi - lo > 1e-4) & (v > .005) & (v < .995)
    p = np.zeros((N, 5))
    for i, c in zip(*np.nonzero(mid)):
        g, d = int(G[i]), (np.floor(v[i, c] * 100 + .5) + .5) / 100
        k0 = next((x for x in range(g + 1) if R.lower(x, g, .05) >= d - 1e-6), g + 1)
        p[i, c] = R.tail(k0, g, float(np.clip(v[i, c], 1e-6, 1 - 1e-6))) if k0 <= g else 0
    J["expected_by_chance"] = {"wrong_values_if_every_mid_value_were_exact": round(float(p.sum()), 1), "share_of_positions": share(1 - (1 - p).prod(1), band >= 0)}
    # ---- secondary questions
    ex = hi - lo <= 1e-4
    ref, se = np.where(ex, (lo + hi) / 2, np.clip(rate, lo, np.maximum(hi, lo))), np.where(ex, 0, np.sqrt((rate * G[:, None] + 1) / (G[:, None] + 2) * (1 - (rate * G[:, None] + 1) / (G[:, None] + 2)) / np.maximum(G[:, None], 1)))
    S = J["secondary"] = {"unproven 1.00": [], "classes": {}, "ranges": {}}
    for c in range(5):
        for b in range(3):
            i = (band == b) & (v[:, c] >= .995) & (lo[:, c] < .995)
            if not i.any():
                continue
            m, W, bad, g = int(i.sum()), int(round((rate[i, c] * G[i]).sum())), int((rate[i, c] < 1).sum()), int(G[i].max())
            u = 1 - R.lower(W, m * g, .05)
            S["unproven 1.00"].append({"P": c + 1, "min_height": f"{A.BANDS[b][0]}-{A.BANDS[b][1]}", "states": m, "right_95": int((kh[i, c] == 2).sum()), "judged_wrong": int((kh[i, c] == 1).sum()), "states_with_a_loss": bad, "losses": m * g - W, "games": m * g,
                                       "mean_loss_upper95": round(u, 6), "share_off_by_more_than_.005_at_most": round(min(1, u / .005), 4)})
    if (cls >= 0).any():
        q = lambda x, i: None if not i.any() else [round(100 * float(x[i].mean()), 1), int(i.sum())]      # noqa: E731
        for c, m in ((0, "proven"), (1, "settled (1.00 without proof)"), (2, "approximate"), (3, "rough")):
            i = cls == c
            S["classes"][m] = {"values": int(i.sum()), "wrong": q(kh == 1, i), "right to 2 decimals": q((kh == 0) | (kh == 2), i), "within .05 of the reference": q(np.abs(ref - v) <= .05 + 1.645 * se, i)}
        clear = (cls >= 2) & (se < (high - low) / 3)
        inside = (ref - v >= -np.sqrt((low - v) ** 2 + (1.645 * se) ** 2) - 1e-6) & (ref - v <= np.sqrt((high - v) ** 2 + (1.645 * se) ** 2) + 1e-6)
        S["ranges"] = {"promise": "9 of 10 inside", "all": q(inside, clear), "approximate": q(inside, clear & (cls == 2)), "rough": q(inside, clear & (cls == 3)), **{f"min height {x}": q(inside, clear & (band == b)[:, None]) for b, x in enumerate(("0-5", "6-9", "10+"))}}
    out = os.path.join(D, "report.json") if TEST else os.path.join(HERE, "results", "acceptance-v3.json")
    write(out, J)
    finish("report", [out])
    for title, t in J["tables"].items():
        print("\n" + title)
        for g in groups:
            print(f" {g:15s} " + " | ".join(f"{k} {x[0]}±{x[1]}" for k, x in t[g]["all five"].items()))
    print("\ncriteria (" + J["criteria"]["author"] + "):", *[f"\n  {'met    ' if x['met'] else 'NOT met'} {x['rule']}: {x['measured'][0]}±{x['measured'][1]}" for x in J["criteria"]["rules"]])
    b = J["criteria"]["1b (reported, not a criterion)"]
    print("  1b, not a criterion: all five right or within .02, ALL positions: {}±{}".format(*b["all five right or within .02, all positions"]))
    print("     left out of 1a:", ", ".join(f"{g} {x[0]}±{x[1]}% ({b['states_left_out'][g]} states)" for g, x in b["left out of 1a"].items()))
    print("     " + b["note"])


# ------------------------------------------------ chain ------------------------------------------------
def run(folder):
    z, commit = frozen()
    assert os.path.isdir(folder), "set TETRIO_REPLAYS"
    assert not os.path.exists(STOP), "STOP file present: delete it to go on"
    if opt("--hours", 0.0):
        def end():
            open(STOP, "w").write("time")
        timer = threading.Timer(3600 * opt("--hours", 0.0), end)
        timer.daemon = True
        timer.start()
    if not is_done("shown"):
        check_models(z)
    for s, f in (("extract", lambda: extract(folder)), ("overlap", overlap), ("draw", lambda: draw(z, commit)), ("shown", lambda: shown(z))):
        if not is_done(s):
            f()
    err = []

    def cpu():
        try:
            if not is_done("proofs"):
                proofs(z)
        except BaseException as e:
            if not isinstance(e, Stopped):
                err.append(f"proofs: {type(e).__name__} {e}")
    t = threading.Thread(target=cpu)
    t.start()
    for p in z["players"]:
        for _ in range(6):
            if is_done("games-" + p["name"]) or os.path.exists(STOP):
                break
            r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), *(["test"] if TEST else []), "games", p["name"]], cwd=HERE, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            if r.returncode not in (0, 3):                    # another process broke the driver: finished rounds are kept
                time.sleep(20)
    t.join()
    assert not err, err
    if os.path.exists(STOP):
        if open(STOP).read() == "time":
            os.remove(STOP)                                   # own time limit: the next part can start with the same command
        sys.exit("stopped; the same command continues")
    if not is_done("report"):
        report(z)


if __name__ == "__main__":
    REPLAYS = os.environ.get("TETRIO_REPLAYS", "")
    PLAYER = os.path.join(A.M2, "m6", "exact", "run15-best-30min.pt")
    b = a[1:] if TEST else a
    if b and b[0] == "games":
        games(frozen()[0], b[1])
    elif TEST:
        if "--keep" not in a and os.path.exists(D):
            shutil.rmtree(D)
        if not os.path.exists(FROZEN):
            freeze(os.path.join(A.M2, "app-model"), PLAYER)
        run(REPLAYS)
    elif a and a[0] == "freeze":
        freeze(opt("--candidate", os.path.join(A.M2, "app-model")), opt("--player", PLAYER))
    elif a and a[0] == "run":
        run(REPLAYS)
    elif a and a[0] == "status":
        for f in sorted(glob.glob(os.path.join(D, "*.done.json"))):
            x = json.load(open(f))
            print(x["stage"], x["time"])
        for f in glob.glob(os.path.join(D, "play-*.npz")):
            if ".tmp." not in f:
                print(os.path.basename(f), int(np.load(f)["games"].sum()), "games")
    else:
        print(__doc__)
