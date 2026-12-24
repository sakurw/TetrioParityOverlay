"""Fourth formal acceptance test, one chain after a freeze commit. Protocol: docs/ACCEPTANCE_V4_PLAN_20261224.md. Judged by the functions of acceptance_v3.py, unchanged.

    acceptance_v4.py freeze      builds results/m2/acceptance-v4/pack (own copy of scripts, model, nets, program, provers, extractor) and writes results/acceptance-v4-frozen.json.
                                 Opens no replay; counts and fixes the names of the reserved files. Commit the frozen file BEFORE "run".
    acceptance_v4.py run [--hours H] [--workers 8] [--colab] [--busy-ok]
                                 everything: extract, rules, overlap, draw, shown (once), then proofs and games side by side, report. The same command continues after a stop.
                                 --colab: one rented L4 plays the games from the other end. --busy-ok: shown values also when the PC is not quiet
    acceptance_v4.py status      stages and counts only, never results
    acceptance_v4.py test [--colab] [--keep]     the same chain on replays of v3 in its own folder (never the reserved ones)
Environment: TETRIO_REPLAYS = folder of the .ttrm files.
Everything after the freeze runs from the pack: changes of tools/, src/, scripts or the installed model neither stop nor change the run. The repository is read once, at the first start (is the frozen
file committed). Reserved: files named <rank>_<yyyymmdd-hhmmss>_<hash>.ttrm and files whose name is dated 2026-12-24 or later.
Stop: file STOP in results/m2/acceptance-v4 (delete it to go on); never kill a GPU process."""
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
IN_PACK = os.path.basename(os.path.dirname(HERE)) == "pack"
a = sys.argv[1:]
if IN_PACK:
    D = os.path.dirname(os.path.dirname(HERE))
    TEST = D.endswith("-test")
else:
    TEST = a[:1] == ["test"]
    D = os.path.join(HERE, "results", "m2", "acceptance-v4" + ("-test" if TEST else ""))
REPO = os.path.abspath(os.path.join(D, "..", "..", "..", ".."))
PACK, STOP = os.path.join(D, "pack"), os.path.join(D, "STOP")
COMMITTED = os.path.join(REPO, "benchmarks", "results", "acceptance-v4-frozen.json")
sys.argv = [sys.argv[0], "x", *a]                             # acceptance_v3 must not take this command for its own; it still finds its options
import acceptance_v3 as V

A, R = V.A, V.R
V.D = V.F.D = D
V.STOP, V.TEST = STOP, TEST
V.app = lambda: os.path.join(PACK, "app", "bin", "AcceptanceApp", "release", "AcceptanceApp.exe")
sha, finish, is_done, marker, write, KIND = V.sha, V.finish, V.is_done, V.marker, V.write, V.KIND

MODEL = "8a2bba3874d6b0fcab433c4fff86ddb052cbcdc47216e1a811c7eccc30196b4e"            # model.json of W5 (it holds the hashes of the tensors)
RUNTIME = "28073b4"                                           # commit whose tools/ContinuationRuntime is tested
PLAYER_MIX = "d216e9c34ec2eee07999e86d93798dcfc44853966fb909964bde8e0d061604d8"       # the mix of the players' own shown value, as in all earlier games of player B; not a part of the candidate
NEW = re.compile(r"^(d|dplus|cminus|c|cplus|bminus|b|bplus|aminus|a|aplus|sminus|s|splus|ss|u|x|xplus|z)_20\d{6}-\d{6}_[0-9a-f]+\.ttrm$")
RANKS = ["the 2 files of 2026-12-24", "rank d to b+", "rank a- to a+", "rank s- to ss", "rank u", "rank x and x+"]
JOBFILES = ["prelude.py", "selfcheck.py", "start.py", "job_v4.py", "reference.npz"]
SCRIPTS = ["acceptance_v4.py", "acceptance_v3.py", "acceptance.py", "acceptance_final.py", "acceptance_final_report.py", "replay_real_games.py", "replay_full_state.py",
           *("colab/" + f for f in ("remote.py", "build_bundle.py", *JOBFILES))]
JOB = "v4test" if TEST else "v4"
HERE_JOB, THEIRS = os.path.join(D, "here", JOB), os.path.join(D, "colab", JOB, "out")


def opt(n, d):
    return type(d)(a[a.index(n) + 1]) if n in a else d


def git(*x):
    return subprocess.run(["git", "-C", REPO, *x], capture_output=True, text=True, encoding="utf-8", check=True).stdout.strip()


def tree_sha(d):
    """One hash for a folder: names and contents."""
    return hashlib.sha256("".join(f"{h} {f}\n" for f, h in V.folder_sha(d).items()).encode()).hexdigest()


def names_sha(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def rank_group(n):
    if TEST:
        return int(names_sha([n])[:4], 16) % len(RANKS)       # made-up groups: the old files have no rank in the name
    m = NEW.match(n)
    return 0 if not m else 1 if m[1][0] in "dcb" else 2 if m[1][0] == "a" else 3 if m[1][0] == "s" else 4 if m[1] == "u" else 5


def reserved(folder):
    """Looks at names only."""
    date = lambda n: (re.findall(r"20\d\d-\d\d-\d\d", n) or [""])[-1]      # noqa: E731
    names = sorted(n for n in os.listdir(folder) if n.endswith(".ttrm"))
    if TEST:
        return [n for n in names if not NEW.match(n) and "2026-12-17" <= date(n) <= "2026-12-23"][::10][:8]
    return [n for n in names if NEW.match(n) or date(n) >= "2026-12-24"]


def bundle_tools():
    sys.path.insert(0, os.path.join(HERE, "colab"))
    import build_bundle
    import remote
    remote.OUT = os.path.join(D, "colab")
    return build_bundle, remote


# ------------------------------------------------ freeze ------------------------------------------------
def freeze(folder):
    f = os.path.join(D, "frozen.json")
    assert not os.path.exists(f) and (TEST or not os.path.exists(COMMITTED)), "already frozen"
    use, BB = reserved(folder), bundle_tools()[0]
    assert use, "no replays"
    code = list(dict.fromkeys([*SCRIPTS, *BB.CODE]))
    if not TEST:
        x = git("status", "--porcelain", "--", *("benchmarks/" + s for s in code if not s.endswith((".pt", ".json"))), "docs/ACCEPTANCE_V4_PLAN_20261224.md")
        assert not x, "commit these first:\n" + x
        assert len(use) == 77, len(use)
    shutil.rmtree(PACK, ignore_errors=True)
    M2 = os.path.join(HERE, "results", "m2")

    def put(src, *dst):
        q = os.path.join(PACK, *dst)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copyfile(src, q)
    for s in code:
        put(os.path.join(HERE, s), "benchmarks", s)
    mix = os.path.join(M2, "colab", "here", "supplement", "benchmarks", "results", "m2", "app-model", "reliability.json")
    assert sha(mix) == PLAYER_MIX
    put(mix, "benchmarks", "results", "m2", "app-model", "reliability.json")
    put(os.path.join(M2, "boards_full.jsonl"), "old", "boards_full.jsonl")
    put(os.path.join(M2, "acceptance-v3", "boards.jsonl"), "old", "boards_v3.jsonl")
    m = os.path.join(M2, "candidates", "next", "final-W5")
    assert sha(os.path.join(m, "model.json")) == MODEL, "the model is not W5"
    shutil.copytree(m, os.path.join(PACK, "candidate"))
    for t in json.load(open(os.path.join(PACK, "candidate", "model.json"), encoding="utf-8"))["tensors"]:
        assert sha(os.path.join(PACK, "candidate", t["file"])) == t["sha256"], t["file"]
    top = os.path.join(REPO, "tools", "replay-extract")
    shutil.copytree(top, os.path.join(PACK, "tools", "replay-extract"), ignore=lambda d, n: ["out"] if d == top else [])
    os.makedirs(os.path.join(D, "bin"), exist_ok=True)
    for s, q in ((os.path.join(M2, "acceptance-final", "build", "bagproof-fixed.exe"), "bagproof.exe"), (os.path.join(A.XF, "bin", "solver.exe"), "solver.exe"), (os.path.join(A.XF, "order2.f32"), "order2.f32")):
        shutil.copyfile(s, os.path.join(D, "bin", q))
    t = tempfile.mkdtemp()                                    # the program from the commit, not from files somebody is editing
    try:
        subprocess.run(["git", "-C", REPO, "archive", "--format=zip", "-o", os.path.join(t, "h.zip"), RUNTIME, "tools/ContinuationRuntime", "benchmarks/acceptance_app"], check=True)
        shutil.unpack_archive(os.path.join(t, "h.zip"), t)
        subprocess.run(["dotnet", "build", os.path.join(t, "benchmarks", "acceptance_app", "AcceptanceApp.csproj"), "-c", "Release", "--artifacts-path", os.path.join(t, "out"), "-v", "q", "-nologo", "-m:2"], check=True, stdout=subprocess.DEVNULL)
        shutil.copytree(os.path.join(t, "out", "bin"), os.path.join(PACK, "app", "bin"))
    finally:
        shutil.rmtree(t, ignore_errors=True)
    small = dict(uniform=40, extra=[[6, 9, 5], [10, 20, 15]], games={"run15": 20, "B": 20}, prove_ms=500, rust_secs=1, bag_secs=1, bag_n=[3, 4, 5])
    full = dict(uniform=1250, extra=[[6, 9, 150], [10, 20, 200]], games={"run15": 600, "B": 650}, prove_ms=8000, rust_secs=2, bag_secs=20, bag_n=[3, 4, 5])
    ver = lambda c: subprocess.run([c, "--version"], capture_output=True, text=True).stdout.strip()      # noqa: E731
    z = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"), "runtime_commit": git("rev-parse", RUNTIME), "runtime_tree": git("rev-parse", RUNTIME + ":tools/ContinuationRuntime"), "candidate": "W5, first shown value; refined values are off",
         "data": {"what": "replays of v3 (chain test)" if TEST else "the reserved files: 75 of other players (rank in the name) and 2 dated 2026-12-24", "files": len(use), "sha256 of the sorted names": names_sha(use),
                  "rules kept": {"spinbonuses": "all-mini+", "kickset": "SRS+"}, "missing option": "the default of the game, which is this rule (as the extractor and v3 took it); counted apart"},
         "code": {s: sha(os.path.join(PACK, "benchmarks", s)) for s in code},
         "folders": {k: tree_sha(os.path.join(D, k)) for k in ("pack/candidate", "pack/app", "pack/old", "pack/tools", "bin")},
         "players": [{"name": "run15", "what": "run15-best-30min at 64:5", "arm": None, "positions": "all"},
                     {"name": "B", "what": "the best of 3 first moves by refined values (m6_refine_player2.py)", "arm": "B", "positions": "every position where the shown P_3, P_4 or P_5 is above .05 and below .95 and the app had no proof for it; from the shown values alone"}],
         "limits": {"position with run15 only": {"run15": .05}, "position with both": {"run15": .01, "B": .04}, "why": "one-sided error of a value in all at most 5%; 600 wins of 600 at .05 and 650 of 650 at .04 both give a lower limit above .995"},
         "criteria": {"author": "the three criteria of v3, unchanged; proposal of the coordinator, not confirmed by the user",
                      "rules": [["1a: all five right or within .02, positions with a testable upper side", ">=", 95.0], ["some value wrong, all positions", "<=", 2.0], ["some value wrong, min height 0-5", "<=", 0.5]],
                      "denominator_1a": "as v3", "not_a_criterion": "the user's goal: all five values right to 2 decimals (own line in the report)"},
         "v3 height mix": [.6536, .2133, .1331], "plan": small if TEST else full, "programs": {"python": sys.version.split()[0], "numpy": np.__version__, "node": ver("node"), "dotnet": ver("dotnet")}}
    write(f, z)
    if not TEST:
        shutil.copyfile(f, COMMITTED)
        print("frozen:", os.path.relpath(COMMITTED, REPO), "\nCommit this file now. The draw uses the hash of that commit as its seed.")


def frozen():
    """The plan; stops when the pack differs from it. The repository is asked only at the first start."""
    z = json.load(open(os.path.join(D, "frozen.json"), encoding="utf-8"))
    for s, h in z["code"].items():
        assert sha(os.path.join(PACK, "benchmarks", s)) == h, f"{s} of the pack changed after the freeze"
    for k, h in z["folders"].items():
        assert tree_sha(os.path.join(D, k)) == h, f"{k} changed after the freeze"
    f = os.path.join(D, "commit.json")
    if not os.path.exists(f):
        c = "0123456789abcdef" * 2
        if not TEST:
            rel = os.path.relpath(COMMITTED, REPO).replace("\\", "/")
            assert json.loads(git("show", "HEAD:" + rel)) == z, "commit the frozen file first"
            c = git("log", "-1", "--format=%H", "--", rel)
        write(f, {"commit of the frozen file": c})
    return z, json.load(open(f))["commit of the frozen file"]


# ------------------------------------------------ data ------------------------------------------------
def extract(z, folder):
    """The fixed files are copied to a folder outside the repository that is removed afterwards. No file or player name is printed or kept; a file gets a random number."""
    use = reserved(folder)
    assert len(use) == z["data"]["files"] and names_sha(use) == z["data"]["sha256 of the sorted names"], "not the files of the freeze"
    t = tempfile.mkdtemp(prefix="v4-")
    locks, summ, out = (os.path.join(D, x) for x in ("locks.jsonl", "locks-summary.json", "boards.jsonl"))
    of, kinds, number, keep = {}, {}, np.random.default_rng().permutation(len(use)), z["data"]["rules kept"]
    try:
        for n in use:
            shutil.copy(os.path.join(folder, n), t)
        q = dict(check=True, capture_output=True, text=True, encoding="utf-8")
        try:
            subprocess.run(["node", os.path.join(PACK, "tools", "replay-extract", "extract.mjs"), t, locks, summ, "anon"], **q)
            subprocess.run([sys.executable, "-I", os.path.join(HERE, "replay_full_state.py"), t, locks, summ, out], **q)
        except subprocess.CalledProcessError as e:
            raise SystemExit(f"extraction failed with exit code {e.returncode} (its text is not shown: it may hold names)") from None
        for fi, n in enumerate(use):
            for ri, rd in enumerate(json.load(open(os.path.join(t, n), encoding="utf-8"))["replay"]["rounds"]):
                for p in rd:
                    o = (p.get("replay") or {}).get("options")
                    if o:
                        r = [str(o.get(k, "(missing)")) for k in keep]
                        kinds[" / ".join(r)] = kinds.get(" / ".join(r), 0) + 1
                        of[hashlib.sha256(f"{n}#{ri}#{o['gameid']}".encode()).hexdigest()[:12]] = [int(number[fi]), ri, rank_group(n), all(x in (y, "(missing)") for x, y in zip(r, keep.values()))]
    finally:
        shutil.rmtree(t, ignore_errors=True)
    s, n = json.load(open(summ, encoding="utf-8")), sum(1 for _ in open(out, encoding="utf-8"))
    assert n > 0, "empty result"
    if TEST:                                                  # other ids, and one game recorded twice: both must be found by the positions
        new, L = lambda k, x="t": hashlib.sha256((x + k).encode()).hexdigest()[:12], [json.loads(x) for x in open(out, encoding="utf-8")]      # noqa: E731
        twice = next(e["id"] for e in L if of[e["id"]][3])
        L = [{**e, "id": new(e["id"])} for e in L] + [{**e, "id": new(e["id"], "u")} for e in L if e["id"] == twice]
        of = {new(k): x for k, x in of.items()} | {new(twice, "u"): of[twice]}
        open(out, "w", encoding="utf-8", newline="\n").writelines(json.dumps(e, separators=(",", ":")) + "\n" for e in L)
    f = os.path.join(D, "games.json")                         # stays on this PC: hashed id -> number of the file, round, rank group, rules kept
    write(f, of)
    finish("extract", [locks, summ, out, f], files_used=len(use), player_rounds=len(of), rounds_not_reproduced=len(s["mismatched"]) + len(s["errors"]), positions=n, rules=dict(sorted(kinds.items())))


def rules():
    of, kept, seen = json.load(open(os.path.join(D, "games.json"))), set(), set()
    f = os.path.join(D, "boards-rules.jsonl")
    with open(f, "w", encoding="utf-8", newline="\n") as o:
        for line in open(os.path.join(D, "boards.jsonl"), encoding="utf-8"):
            k = json.loads(line)["id"]
            seen.add(k)
            if of[k][3]:
                kept.add(k)
                o.write(line)
    assert kept, "no game with the rules of the app"
    finish("rules", [f], player_rounds=len(of), with_the_rules=sum(x[3] for x in of.values()), other_rules=sum(not x[3] for x in of.values()), reproduced=len(seen), reproduced_with_the_rules=len(kept))


def overlap():
    """Known = the same real game, the same round, or 3 or more equal positions with an earlier game (all data before v3, and v3). Then one recording per real game. See replay_real_games.py."""
    import replay_real_games as G
    old, new = [os.path.join(PACK, "old", x) for x in ("boards_full.jsonl", "boards_v3.jsonl")], os.path.join(D, "boards-rules.jsonl")
    id_set = lambda *fs: list({json.loads(line)["id"] for x in fs for line in open(x, encoding="utf-8")})      # noqa: E731
    b = G.build([*old, new])
    ids, isold, isnew = b["ids"], np.isin(b["ids"], id_set(*old)), np.isin(b["ids"], id_set(new))
    same_id = isold & isnew
    real, rnd = (isnew & np.isin(b[k], b[k][isold & ~isnew]) for k in ("real", "round"))
    three = np.zeros(len(ids), bool)
    p = b["pair"][b["equal_positions"] >= 3]
    for x, y in np.concatenate([p, p[:, ::-1]]):
        three[x] |= isnew[x] and isold[y]
    known = same_id | real | rnd | three
    counts = dict(recordings=int(isnew.sum()), known_by_id=int(same_id.sum()), known_as_the_same_game=int(real.sum()), known_by_round=int(rnd.sum()), known_by_3_equal_positions=int(three.sum()), known=int(known.sum()))
    if TEST:
        assert known[isnew].all(), "replays of v3 must all be recognised as known"
        assert not same_id.any() and int(real.sum()) > .9 * isnew.sum()
        known[:] = False
    keep, seen = [], set()
    for n in sorted(np.nonzero(isnew & ~known)[0], key=lambda n: ids[n]):
        if b["real"][n] not in seen:
            seen.add(b["real"][n])
            keep.append(str(ids[n]))
    assert keep, "no fresh game"
    assert not TEST or len(keep) == isnew.sum() - 1, "the second recording must be found"
    f, h = os.path.join(D, "fresh.json"), os.path.join(D, "rounds.json")
    write(f, sorted(keep))                                    # hashed ids only
    write(h, {str(ids[n]): int(b["round"][n]) for n in np.nonzero(isnew)[0]})
    finish("overlap", [f, h], **counts, second_recordings=int((isnew & ~known).sum()) - len(keep), fresh_real_games=len(keep), rounds=len(set(b["round"][np.isin(ids, keep)].tolist())))


def draw(z, commit):
    """As acceptance_v3.draw; the file, round and rank group of every state are kept too."""
    q, of, rounds = z["plan"], json.load(open(os.path.join(D, "games.json"))), json.load(open(os.path.join(D, "rounds.json")))
    keep = set(json.load(open(os.path.join(D, "fresh.json"))))
    named = [(k, g) for k, g in sorted(V.positions(os.path.join(D, "boards-rules.jsonl")).items()) if k in keep]
    take = lambda g, p: (g & ~(1 << p)) or 127      # noqa: E731
    S = []
    for gi, (_, g) in enumerate(named):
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
    num = lambda x: np.unique(x, return_inverse=True)[1]      # noqa: E731
    ids = [named[S[k][4]][0] for k in i]
    rank, all_rank = np.array([of[k][2] for k in ids]), np.array([of[named[s[4]][0]][2] for s in S])
    np.savez(f[3], before=before, minh=h[i], band=band[i], w=w, game=num(ids), file_number=num([of[k][0] for k in ids]), round_number=num([rounds[k] for k in ids]), rank=rank, after_hold=np.array([S[k][6] for k in i]), turn=np.array([S[k][5] for k in i]))
    finish("draw", f, seed_from=commit, positions=len(S), states=len(i), real_games=len(set(ids)), per_band=np.bincount(band[i], minlength=3).tolist(), population_share=share.round(4).tolist(), after_hold=int(sum(S[k][6] for k in i)),
           states_per_rank_group={m: int((rank == r).sum()) for r, m in enumerate(RANKS)}, positions_per_rank_group={m: int((all_rank == r).sum()) for r, m in enumerate(RANKS)})


# ------------------------------------------------ shown values ------------------------------------------------
class Load(threading.Thread):
    """Share of all logical CPUs in use, one number per second."""
    def __init__(self):
        super().__init__(daemon=True)
        self.x, self.on = [], True

    def run(self):
        t, last = (ctypes.c_uint64 * 3)(), None
        while self.on:
            ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(t, 8 * k) for k in range(3)))
            now = (t[0], t[1] + t[2])                         # idle, all (the kernel time holds the idle time)
            if last and now[1] > last[1]:
                self.x.append(100 * (1 - (now[0] - last[0]) / (now[1] - last[1])))
            last = now
            time.sleep(1)


def shown(z):
    """The display path of the app with its default threads and time limit. A run that breaks off starts again; a complete one is never repeated."""
    n, out, note = len(open(os.path.join(D, "states.tsv")).readlines()), os.path.join(D, "shown-candidate.tsv"), os.path.join(D, "load.json")
    if not os.path.exists(out):
        load = Load()
        load.start()
        time.sleep(8)
        quiet, k = float(np.mean(load.x)), len(load.x)
        if quiet > 10 and "--busy-ok" not in a:
            raise SystemExit(f"CPU load {quiet:.0f}%: the shown values have a time limit. Ask for about 5 quiet minutes and start again (or --busy-ok)")
        subprocess.run([V.app(), "display", os.path.join(PACK, "candidate"), os.path.join(D, "states.tsv"), out + ".part"], check=True, stdout=subprocess.DEVNULL)
        load.on = False
        x = load.x[k:] or [0]
        write(note, {"before %": round(quiet, 1), "during %, the program itself included: mean, 90% point, largest": [round(float(y), 1) for y in (np.mean(x), np.quantile(x, .9), max(x))]})
        os.replace(out + ".part", out)
    L = [x.rstrip("\n").split("\t") for x in open(out)]
    assert [int(x[0]) for x in L] == list(range(n)), out
    finish("shown", [out, note], cpu_load=json.load(open(note)), cut_by_time_limit=sum(x[23] == "1" for x in L), ms_p95=round(float(np.quantile([float(x[24]) for x in L], .95)), 1),
           with_metrics=sum(x[25] == "1" for x in L), with_reliability=sum(x[26] != "-1" for x in L), positions_for_B=len(open_states()))


def open_states():
    """Positions player B plays: from the shown values and the proofs of the app alone."""
    X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D, "shown-candidate.tsv"))]
    v, p = np.array([[float(y) for y in x[3:8]] for x in X]), np.array([[x[18 + c] == "1" for c in range(5)] for x in X])
    return np.nonzero(((v > .05) & (v < .95) & ~p)[:, 2:].any(1))[0]


# ------------------------------------------------ games ------------------------------------------------
def bundle(z):
    """One folder for both machines: code, net, boards, pieces and a running number; no file, name, id, date, rank or height group."""
    BB, _ = bundle_tools()
    ids = {json.loads(x)["id"].encode() for f in (os.path.join(PACK, "old", "boards_full.jsonl"), os.path.join(PACK, "old", "boards_v3.jsonl"), os.path.join(D, "boards.jsonl")) for x in open(f, encoding="utf-8")}
    BB.ids = lambda: ids
    os.makedirs(os.path.join(D, "colab"), exist_ok=True)
    shutil.rmtree(HERE_JOB, ignore_errors=True)
    os.makedirs(os.path.join(HERE_JOB, "data"))
    for f in BB.CODE:
        q = os.path.join(HERE_JOB, "benchmarks", f)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        shutil.copyfile(os.path.join(HERE, f), q)
        for x, y in BB.PATCH.get(f, []):
            s = open(q, encoding="utf-8").read()
            assert s.count(x) == 1
            open(q, "w", encoding="utf-8", newline="\n").write(s.replace(x, y))
    for f in JOBFILES:
        shutil.copyfile(os.path.join(HERE, "colab", f), os.path.join(HERE_JOB, f))
    x = np.fromfile(os.path.join(D, "states49.bin"), np.uint8).reshape(-1, 49)
    np.savez_compressed(os.path.join(HERE_JOB, "data", "states.npz"), rows=np.ascontiguousarray(x[:, :40]).view("<u2").astype(np.int16), hold=x[:, 40], win=x[:, 41:47], bag=x[:, 48])
    P = [{"name": p["name"], "arm": p["arm"], "games": z["plan"]["games"][p["name"]], "index": list(range(len(x))) if p["positions"] == "all" else open_states().tolist()} for p in z["players"]]
    json.dump({"players": P[::-1]}, open(os.path.join(HERE_JOB, "data", "plan.json"), "w"))                 # B first: the rented GPU starts with it, this PC at the other end
    open(os.path.join(HERE_JOB, "KEEP.txt"), "w", newline="\n").write("out\n")
    BB.private(HERE_JOB)
    L = sorted(os.path.relpath(os.path.join(p, f), HERE_JOB).replace(os.sep, "/") for p, _, fs in os.walk(HERE_JOB) for f in fs)
    open(os.path.join(HERE_JOB, "SHA256.txt"), "w", newline="\n").writelines(f"{sha(os.path.join(HERE_JOB, f))}  {f}\n" for f in L)

    def plain(t):
        t.uid = t.gid = t.mtime = 0
        t.uname = t.gname = ""
        return t
    out = os.path.join(D, "colab", JOB + ".tar.gz")
    with tarfile.open(out, "w:gz") as t:
        for f in [*L, "SHA256.txt"]:
            t.add(os.path.join(HERE_JOB, f), arcname=f"{JOB}/{f}", filter=plain)
    finish("bundle", [out, os.path.join(HERE_JOB, "SHA256.txt")], bundle_files=len(L), positions={p["name"]: len(p["index"]) for p in P}, games={p["name"]: len(p["index"]) * p["games"] for p in P})


def job_parts():
    """[(file, player, positions)] as job_v4.parts."""
    out = []
    for p in json.load(open(os.path.join(HERE_JOB, "data", "plan.json")))["players"]:
        i = np.array(p["index"], int)
        out += [(f"part-{p['name']}-{k:03d}.npz", p, x) for k, x in enumerate(np.array_split(i, -(-len(i) // 8)) if len(i) else [])]
    return out


def found(f):
    return next((q for q in (os.path.join(HERE_JOB, "out", f), os.path.join(THEIRS, f)) if os.path.exists(q)), None)


def missing():
    return [f for f, _, _ in job_parts() if not found(f)]


def games_here():
    """This PC, from the last part backwards; ends when every part is here or was copied from the rented GPU."""
    for line in open(os.path.join(HERE_JOB, "SHA256.txt")):
        h, f = line.rstrip("\n").split("  ", 1)
        assert sha(os.path.join(HERE_JOB, f)) == h, f
    stop, env = os.path.join(HERE_JOB, "out", "STOP"), {**os.environ, "BUNDLE_GB": opt("--gpu-gb", "6")}
    os.makedirs(os.path.dirname(stop), exist_ok=True)
    for _ in range(6):
        if not missing() or os.path.exists(STOP):
            break
        if os.path.exists(stop):
            os.remove(stop)
        p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE_JOB, "job_v4.py"), "--back", "--theirs", THEIRS], cwd=HERE_JOB, env=env, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        while p.poll() is None:
            if os.path.exists(STOP) and not os.path.exists(stop):
                open(stop, "w").close()
            time.sleep(2)
        if p.returncode not in (0, 3):                        # finished parts are kept
            time.sleep(20)
    if os.path.exists(stop):
        os.remove(stop)


def merge(z):
    N, same, files, out = len(np.load(os.path.join(D, "states.npz"))["w"]), [], [], []
    T = {p["name"]: dict(wins=np.zeros((N, 5), int), games=np.zeros(N, int), here=np.zeros(N, bool)) for p in z["players"]}
    for f, p, i in job_parts():
        q, o = found(f), os.path.join(THEIRS, f)              # a part played on both machines counts once: the one of this PC
        x = np.load(q)
        assert (x["index"] == i).all() and x["reached"].shape == (len(i), p["games"]) == (len(i), z["plan"]["games"][p["name"]]), f
        t = T[p["name"]]
        t["wins"][i], t["games"][i], t["here"][i] = np.stack([(x["reached"] >= k).sum(1) for k in range(1, 6)], 1), p["games"], q != o
        files.append(q)
        if q != o and os.path.exists(o):
            same.append((np.load(o)["reached"] == x["reached"]).mean())
    assert (T["run15"]["games"] > 0).all() and set(np.nonzero(T["B"]["games"])[0]) == set(open_states())
    for n, t in T.items():
        out.append(os.path.join(D, f"play-{n}.npz"))
        np.savez(out[-1], **t)
    finish("games", out + files, games={n: int(t["games"].sum()) for n, t in T.items()}, parts=len(files), parts_of_this_pc=sum(f.startswith(HERE_JOB) for f in files), parts_on_both=len(same), equal_games_there=round(float(np.mean(same)), 4) if same else None)


def colab():
    """One rented L4: creates the session, starts the job, copies finished parts, and stops the session when all parts exist, on STOP, on a low balance or when the job has ended. Touches no other session."""
    _, M = bundle_tools()
    say = lambda *x: print(time.strftime("%H:%M"), *x, flush=True)      # noqa: E731
    LOST = (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError)

    def quiet(f, *x):
        try:
            return f(*x)
        except LOST as e:
            say("no contact:", str(e)[-160:].replace("\n", " "))

    def end(why):
        say("the session is stopped:", why)
        for _ in range(6):
            if quiet(M.cli, "stop", "-s", JOB) is not None or JOB not in (quiet(M.cli, "sessions") or JOB):
                return
            time.sleep(30)
        say("COULD NOT STOP THE SESSION", JOB)
    for _ in range(3):
        if not missing() or os.path.exists(STOP):
            return
        if (quiet(M.balance) or 0) < M.LEAST or quiet(M.cli, "new", "-s", JOB, "--gpu", "L4") is None:
            time.sleep(120)
            continue
        try:
            M.launch(JOB, JOB, "job_v4.py")
        except (SystemExit, *LOST) as e:
            say("start failed:", str(e)[-200:].replace("\n", " "))
            end("start failed")
            continue
        t0, bad = time.time(), 0
        time.sleep(75)
        while True:
            r = quiet(M.pull, JOB, JOB)
            if r is None:
                bad += 1
                if bad >= 4:
                    end("no contact")
                    break
                time.sleep(60)
                continue
            bad, (s, new), left, b = 0, r, missing(), quiet(M.balance)
            say("running", s["running"], "gpu", s["gpu"], "files there", len(s["files"]), "new", new, "parts missing", len(left), "units", b, "|", *[x for x in s["log"].splitlines() if x.strip()][-1:])
            if not s["running"]:
                say(s["log"][-800:])
                end("the job has ended")
                if left and time.time() - t0 < 600:
                    break                                     # it never got going: once more
                return
            if not left or os.path.exists(STOP) or (b or 1e9) < M.LEAST:
                quiet(M.there, JOB, f"open('/content/{JOB}/out/STOP','w').close()\nout('ok')")
                end("all parts exist" if not left else "STOP file" if os.path.exists(STOP) else "balance")
                return
            for _ in range(24 if time.time() - t0 > 240 else 6):
                time.sleep(10)
                if os.path.exists(STOP) or not missing():
                    break


# ------------------------------------------------ report ------------------------------------------------
def alphas(play, k=1.0):
    """Error of the lower limit per player and position: .05 where one player played, .01 + .04 where both did."""
    both = play["B"]["games"] > 0
    return {"run15": np.where(both, .01, .05) * k, "B": np.where(both, .04, 0) * k}


def limits(play, lo, hi, al):
    L = lo.copy()
    for n, q in play.items():
        for i in np.nonzero(q["games"])[0]:
            for c in range(5):
                L[i, c] = max(L[i, c], R.lower(q["wins"][i, c], q["games"][i], float(al[n][i])))
    return np.minimum(L, np.maximum(hi, lo))


def tables(mix_v3, s, v, lo, hi, play):
    """The tables from arrays: the forecast (acceptance_v4_forecast.py) uses the same code."""
    w0, band = s["w"], s["band"]

    def boot(c):
        n = c.max() + 1
        return np.stack([np.bincount(x, minlength=n) for x in np.random.default_rng(0).integers(0, n, (2000, n))])[:, c]
    mult = boot(s["game"])
    at_v3 = lambda sel: w0 * sel * (np.array(mix_v3) / np.maximum([w0[sel & (band == b)].sum() for b in range(3)], 1e-12))[band]      # noqa: E731

    def share(x, sel, w=w0, m=mult):
        ww = w * sel
        b = (m * ww * x).sum(1) / np.maximum((m * ww).sum(1), 1e-12)
        return [round(100 * float((ww * x).sum() / max(ww.sum(), 1e-12)), 2), round(100 * float(b.std()), 2)]
    groups = {"all": band >= 0, "min height 0-5": band == 0, "min height 6-9": band == 1, "min height 10+": band == 2, "spawn": s["after_hold"] == 0, "after hold": s["after_hold"] == 1}
    ranks = {m: s["rank"] == r for r, m in enumerate(RANKS)} if "rank" in s else {}

    def lines(k, o, sel, w=w0, m=mult):
        good = ((k != 1) & (k != 5)).all(1)
        return {"GOAL: all right to 2 decimals (proven or 95% per value)": share(((k == 0) | (k == 2)).all(1), sel, w, m), "all proven right": share((k == 0).all(1), sel, w, m), "all right or within .02 (1b, all positions)": share(good, sel, w, m),
                "all right or within .02 (1a, testable upper side)": share(good, sel & ~o, w, m), "left out of 1a": share(o, sel, w, m), "some value wrong (a minimum)": share((k == 1).any(1), sel, w, m), "some value not testable": share((k == 5).any(1), sel, w, m)}
    one = {n: ({**q, "games": q["games"] * 0} if n == "B" else q) for n, q in play.items()}
    J, head = {}, None
    for title, p, al, w in (("headline", play, alphas(play), w0), ("headline at the height mix of v3 (the user's own games)", play, alphas(play), at_v3(band >= 0)),
                            ("joint: a fifth of the error per value (all five together at least 95%)", play, alphas(play, .2), w0), ("run15 alone", one, alphas(one), w0)):
        L = limits(p, lo, hi, al)
        k = V.judge(v, L, lo, hi)
        o = V.left_out(k, v, hi)
        t = J[title] = {}
        for g, sel in groups.items():
            t[g] = {"states": int(sel.sum()), "all five": lines(k, o, sel, w)}
            for n in range(5):
                t[g][f"P{n + 1}"] = {**{m: share(k[:, n] == c, sel, w) for c, m in enumerate(KIND)}, "counts": np.bincount(k[sel, n], minlength=6).tolist()}
        if head is None:
            head = k, share, groups
            for g, sel in ranks.items():                      # ranks differ in heights: also at one height mix
                t[g] = {"states": int(sel.sum())}
                if sel.any():
                    t[g] |= {"share of positions %": round(100 * float(w0[sel].sum() / w0.sum()), 1), "states per height": np.bincount(band[sel], minlength=3).tolist(), "all five": lines(k, o, sel)}
                    if (np.bincount(band[sel], minlength=3) > 0).all():
                        t[g]["all five, at the height mix of v3"] = lines(k, o, sel, at_v3(sel))
            for m in ("round", "file"):
                if m + "_number" in s:
                    c = s[m + "_number"]
                    t[f"standard errors over {m}s"] = {"number": int(c.max() + 1), **{x: y[1] for x, y in lines(k, o, band >= 0, w0, boot(c)).items()}}
    return J, *head


def measured(T, z):
    t = T["headline"]
    got = {"1a: all five right or within .02, positions with a testable upper side": t["all"]["all five"]["all right or within .02 (1a, testable upper side)"], "some value wrong, all positions": t["all"]["all five"]["some value wrong (a minimum)"],
           "some value wrong, min height 0-5": t["min height 0-5"]["all five"]["some value wrong (a minimum)"]}
    return [{"rule": f"{n} {op} {x}%", "measured": got[n], "met": bool(got[n][0] >= x if op == ">=" else got[n][0] <= x)} for n, op, x in z["criteria"]["rules"]]


def report(z):
    need = ["extract", "rules", "overlap", "draw", "shown", "bundle", "proofs", "games"]
    for s in need:                                            # no table before everything is there and unchanged
        assert is_done(s), f"{s} is not complete"
        for f, h in json.load(open(marker(s)))["files"].items():
            assert sha(os.path.join(D, f)) == h, f"{f} changed after its stage"
    s = dict(np.load(os.path.join(D, "states.npz")))
    N, band = len(s["w"]), s["band"]
    lo, hi, _, conflict = R.bounds(N, True)
    play = {p["name"]: dict(np.load(os.path.join(D, f"play-{p['name']}.npz"))) for p in z["players"]}
    X = [x.rstrip("\n").split("\t") for x in open(os.path.join(D, "shown-candidate.tsv"))]
    v, cls, low, high = (np.array([[float(y) for y in x[c:c + 5]] for x in X]) for c in (3, 26, 31, 36))
    T, kh, share, _ = tables(z["v3 height mix"], s, v, lo, hi, play)
    J = {"frozen": {k: z[k] for k in ("time", "commit", "runtime_commit", "candidate")}, "states": N, "real games sampled": int(s["game"].max() + 1), "conflicts_between_proofs": conflict, "wins_against_proven_zero": int(sum(((q["wins"] > 0) & (hi < 1e-9)).sum() for q in play.values())),
         "stages": {x: {k: y for k, y in json.load(open(marker(x))).items() if k != "files"} for x in need}, "population": "headline: players of many ranks, in the proportion of the reserved files; v3 and all earlier data were the user's own games",
         "note": "limits: 95% for each single value; lines about all five values are not 95% statements, except where marked joint. Standard errors over real games", "tables": T, "criteria": {"author": z["criteria"]["author"], "rules": measured(T, z)}}
    # high side, chance, unproven 1.00, classes, ranges: as v3; reference = player B where it played, else run15
    al, b, every = alphas(play), play["B"]["games"] > 0, band >= 0
    G = np.where(b, play["B"]["games"], play["run15"]["games"])
    rate = np.where(b[:, None], play["B"]["wins"], play["run15"]["wins"]) / G[:, None]
    top = np.zeros((N, 5))
    for n, q in play.items():
        for i in np.nonzero(q["games"])[0]:
            top[i] = [max(top[i, c], 1 - R.lower(q["games"][i] - q["wins"][i, c], q["games"][i], float(al[n][i]))) for c in range(5)]
    x = (v > top + .02) & (v <= hi + .005) & (hi - lo > 1e-4)
    J["high_side_suspects_not_counted_as_wrong"] = {**{f"P{n + 1}": share(x[:, n], every) for n in range(5)}, "some value": share(x.any(1), every)}
    mid, right = (hi - lo > 1e-4) & (v > .005) & (v < .995), np.ones((N, 5))
    for n, q in play.items():
        for i, c in zip(*np.nonzero(mid & (q["games"] > 0)[:, None])):
            g, d, e = int(q["games"][i]), (np.floor(v[i, c] * 100 + .5) + .5) / 100, float(al[n][i])
            k0 = next((x for x in range(g + 1) if R.lower(x, g, e) >= d - 1e-6), g + 1)
            right[i, c] *= 1 - (R.tail(k0, g, float(np.clip(v[i, c], 1e-6, 1 - 1e-6))) if k0 <= g else 0)
    J["expected_by_chance"] = {"wrong_values_if_every_mid_value_were_exact": round(float((1 - right).sum()), 1), "share_of_positions": share(1 - right.prod(1), every)}
    ex, x, r = hi - lo <= 1e-4, (rate * G[:, None] + 1) / (G[:, None] + 2), play["run15"]
    ref, se = np.where(ex, (lo + hi) / 2, np.clip(rate, lo, np.maximum(hi, lo))), np.where(ex, 0, np.sqrt(x * (1 - x) / G[:, None]))
    S = J["secondary"] = {"unproven 1.00": [], "classes": {}, "ranges": {}, "B - run15 where both played, P1..P5": (rate - r["wins"] / r["games"][:, None])[b].mean(0).round(4).tolist() if b.any() else None}
    for c in range(5):
        for h in range(3):
            i = (band == h) & (v[:, c] >= .995) & (lo[:, c] < .995)
            if i.any():
                m, W, g = int(i.sum()), int(r["wins"][i, c].sum()), int(r["games"][i][0])
                S["unproven 1.00"].append({"P": c + 1, "min_height": f"{A.BANDS[h][0]}-{A.BANDS[h][1]}", "states": m, "right_95": int((kh[i, c] == 2).sum()), "judged_wrong": int((kh[i, c] == 1).sum()), "states_with_a_loss_of_run15": int((r["wins"][i, c] < g).sum()), "losses": m * g - W, "games": m * g})
    if (cls >= 0).any():
        q = lambda x, i: None if not i.any() else [round(100 * float(x[i].mean()), 1), int(i.sum())]      # noqa: E731
        for c, m in ((0, "proven"), (1, "settled (1.00 without proof)"), (2, "approximate"), (3, "rough")):
            i = cls == c
            S["classes"][m] = {"values": int(i.sum()), "wrong": q(kh == 1, i), "right to 2 decimals": q((kh == 0) | (kh == 2), i), "within .05 of the reference": q(np.abs(ref - v) <= .05 + 1.645 * se, i)}
        clear = (cls >= 2) & (se < (high - low) / 3)
        inside = (ref - v >= -np.sqrt((low - v) ** 2 + (1.645 * se) ** 2) - 1e-6) & (ref - v <= np.sqrt((high - v) ** 2 + (1.645 * se) ** 2) + 1e-6)
        S["ranges"] = {"promise": "9 of 10 inside", "all": q(inside, clear), "approximate": q(inside, clear & (cls == 2)), "rough": q(inside, clear & (cls == 3)), **{f"min height {x}": q(inside, clear & (band == h)[:, None]) for h, x in enumerate(("0-5", "6-9", "10+"))}}
    out = os.path.join(D, "report.json")
    write(out, J)
    if not TEST:
        shutil.copyfile(out, os.path.join(REPO, "benchmarks", "results", "acceptance-v4.json"))
    finish("report", [out])
    for title, t in T.items():
        print("\n" + title)
        for g, x in t.items():
            if "all five" in x:
                print(f" {g:26s} {x['states']:5d} " + " | ".join(f"{k} {y[0]}+-{y[1]}" for k, y in x["all five"].items()))
    print("\ncriteria (" + J["criteria"]["author"] + "):", *[f"\n  {'met    ' if x['met'] else 'NOT met'} {x['rule']}: {x['measured'][0]}+-{x['measured'][1]}" for x in J["criteria"]["rules"]], flush=True)


# ------------------------------------------------ chain ------------------------------------------------
def run(folder):
    z, commit = frozen()
    assert is_done("extract") or os.path.isdir(folder), "set TETRIO_REPLAYS"
    assert not os.path.exists(STOP), "STOP file present: delete it to go on"
    if opt("--hours", 0.0):
        timer = threading.Timer(3600 * opt("--hours", 0.0), lambda: open(STOP, "w").write("time"))
        timer.daemon = True
        timer.start()
    for s, f in (("extract", lambda: extract(z, folder)), ("rules", rules), ("overlap", overlap), ("draw", lambda: draw(z, commit)), ("shown", lambda: shown(z)), ("bundle", lambda: bundle(z))):
        if not is_done(s):
            f()
    if "--workers" not in V.a:
        V.a += ["--workers", "8"]
    err, other = [], None

    def cpu():
        try:
            if not is_done("proofs"):
                V.proofs(z)
        except BaseException as e:
            if not isinstance(e, V.Stopped):
                err.append(f"proofs: {type(e).__name__} {e}")
    t = threading.Thread(target=cpu)
    t.start()
    if not is_done("games"):
        if "--colab" in a and missing():
            log = open(os.path.join(D, "colab.log"), "a")
            other = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "colab"], cwd=HERE, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW)
        games_here()
        if other:
            other.wait()                                      # ends by itself: all parts exist, STOP, or no session
        if not missing():
            merge(z)
    t.join()
    assert not err, err
    if os.path.exists(STOP):
        if open(STOP).read() == "time":
            os.remove(STOP)                                   # own time limit: the next part can start with the same command
        sys.exit("stopped; the same command continues")
    assert is_done("games"), f"{len(missing())} parts of the games are missing"
    if not is_done("report"):
        report(z)


def status():
    for f in sorted(glob.glob(os.path.join(D, "*.done.json")), key=os.path.getmtime):
        x = json.load(open(f))
        print(x["stage"], x["time"])
    if is_done("bundle"):
        print("parts of the games:", len(job_parts()) - len(missing()), "of", len(job_parts()))
    for f in ("prove.tsv", "rust.tsv"):
        if os.path.exists(os.path.join(D, f)):
            print(f, len({x.split("\t")[0] for x in open(os.path.join(D, f))}), "of", len(np.fromfile(os.path.join(D, "states48.bin"), A.REC)))


if __name__ == "__main__":
    REPLAYS = os.environ.get("TETRIO_REPLAYS", "")
    if not IN_PACK and a and a[0] in ("run", "test", "status"):
        if TEST:
            if "--keep" not in a and os.path.exists(D):
                shutil.rmtree(D)
            if not os.path.exists(os.path.join(D, "frozen.json")):
                os.makedirs(D, exist_ok=True)
                freeze(REPLAYS)
        sys.exit(subprocess.run([sys.executable, "-u", os.path.join(PACK, "benchmarks", "acceptance_v4.py"), "run" if TEST else a[0], *a[1:]]).returncode)
    if a and a[0] == "freeze" and not IN_PACK:
        os.makedirs(D, exist_ok=True)
        freeze(REPLAYS)
    elif a and a[0] in ("run", "status", "colab"):
        {"run": lambda: run(REPLAYS), "status": status, "colab": colab}[a[0]]()
    else:
        print(__doc__)
