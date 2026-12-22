"""Checks of the shown P_1..P_5 along whole games (docs/VALUE_CONSISTENCY_20261223.md). CPU only, 6 threads.
    value_consistency.py build                      runtime sources of COMMIT, frozen in results/m2/value-consistency/build (--build <other folder>)
    value_consistency.py states | pairs             inputs from the identity-free states of the acceptance test and of the replays
    value_consistency.py play [aim] [hours] | human [hours] | frame [hours] | plan     each continues where it stopped; end early with the file STOP
Tables: value_consistency_report.py. Model: --model <folder>, default results/m2/acceptance/model-avg."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

import acceptance as A

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(A.M2, "value-consistency")
a = sys.argv[1:]
STATE = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("tail", "u1"), ("bag", "u1"), ("used", "u1")])
PAIR = np.dtype([("s", STATE), ("rows", "<u2", 20), ("hold", "u1"), ("used", "u1"), ("spin", "u1"), ("band", "u1")])
P = {c: i for i, c in enumerate("ijlostz")}


COMMIT = "164eb43"                                      # the runtime that was measured


def exe():
    return os.path.join(D, a[a.index("--build") + 1] if "--build" in a else "build", "bin", "ValueConsistencyApp", "release", "ValueConsistencyApp.exe")


def build():
    root = os.path.dirname(HERE)
    t = tempfile.mkdtemp()
    subprocess.run(["git", "-C", root, "archive", "--format=zip", "-o", os.path.join(t, "head.zip"), COMMIT, "tools/ContinuationRuntime"], check=True)
    shutil.unpack_archive(os.path.join(t, "head.zip"), t)
    subprocess.run(["dotnet", "build", os.path.join(HERE, "value_consistency_app", "ValueConsistencyApp.csproj"), "-c", "Release", "--artifacts-path", exe().split(os.sep + "bin" + os.sep)[0],
                    "-p:RuntimeDir=" + os.path.join(t, "tools", "ContinuationRuntime").replace("\\", "/"), "-v", "q", "-nologo", "-m:2"], check=True)
    print("built from", COMMIT)


def states():
    """The 1,200 acceptance states with the bag before NEXT 1 (they are in random order, so the first k are a sample too)."""
    raw = np.fromfile(os.path.join(A.D, "states49.bin"), np.uint8).reshape(-1, 49)
    np.concatenate([raw, np.zeros((len(raw), 1), np.uint8)], 1).tofile(os.path.join(D, "states50.bin"))
    print(len(raw), "states")


def pairs(seed=20261223, per_band=(6000, 6000, 6000)):
    """A replay position and the position after the human move, without garbage in between. HOLD into an empty hold is a move of its
    own in the model (same board, next piece must be placed), so such a turn is left out. Training games and boards are left out as in acceptance.py."""
    old = np.load(os.path.join(A.M2, "m6", "starts.npz"))
    skip = {r.astype(np.uint16).tobytes() for k in ("real_rows", "train_rows") for r in old[k]}
    T, train, last, gi = [], set(), None, -1
    seen = {}
    count = dict(turns=0, garbage=0, empty_hold=0, plain_clear=0, t_without_spin=0, too_tall=0, queue=0)
    for line in open(os.path.join(A.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        gi = seen.setdefault(e["id"], len(seen))                                                    # ids stay in memory
        if e["split"] == "train":
            train.add(gi)
        if last is not None and last[0] == gi and last[1]["i"] + 1 == e["i"]:
            b = last[1]
            count["turns"] += 1
            spin = b["placed"] == "t" and b["spin"] != "none" and b["lines"] > 0
            if b["gIn"]:
                count["garbage"] += 1
            elif b["hold"] is None and b["hold_used"]:
                count["empty_hold"] += 1
            elif b["lines"] and not spin:
                count["plain_clear"] += 1
            elif b["placed"] == "t" and not spin:
                count["t_without_spin"] += 1
            elif len(b["rows"]) > 20 or len(e["rows"]) > 20 or any(v >= 1023 for v in b["rows"] + e["rows"]):
                count["too_tall"] += 1
            else:
                bag = g = sum(1 << P[c] for c in b["bag_rem"]) or 127
                ok = len(b["next"]) == 5
                for c in b["next"]:
                    ok &= bool(g >> P[c] & 1)
                    g = g & ~(1 << P[c]) or 127
                if not ok:
                    count["queue"] += 1
                else:
                    pad = lambda r: tuple(r + [0] * (20 - len(r)))                                  # noqa: E731
                    h = lambda c: 7 if c is None else P[c]                                          # noqa: E731
                    T.append(((pad(b["rows"]), h(b["hold"]), (P[b["cur"]], *[P[c] for c in b["next"]]), g, bag, 0), pad(e["rows"]), h(b["hold_after"]), 0, int(spin), 0, gi))
        last = (gi, e)
    keep = [t for t in T if t[6] not in train and np.array(t[0][0], np.uint16).tobytes() not in skip]
    rows = np.array([t[0][0] for t in keep], np.uint16)
    h = np.concatenate([A.min_height(x) for x in np.array_split(rows, 40)])
    band = np.array([next(b for b, (lo, hi) in enumerate(A.BANDS) if lo <= x <= hi) for x in h])
    rng = np.random.default_rng(seed)
    part = [rng.permutation(np.nonzero(band == b)[0])[:n] for b, n in enumerate(per_band)]
    order = [x for t in zip(*[list(p) + [-1] * (max(map(len, part)) - len(p)) for p in part]) for x in t if x >= 0]    # bands take turns: a prefix is balanced
    rec = np.array([(*keep[k][:5], band[k]) for k in order], PAIR)
    rec.tofile(os.path.join(D, "pairs.bin"))
    _, g = np.unique(rng.permutation(len(seen))[[keep[k][6] for k in order]], return_inverse=True)
    np.savez(os.path.join(D, "pairs.npz"), game=g, band=band[order], minh=h[order], share=np.bincount(band, minlength=3) / len(band))
    print("turns", count, "| usable", len(T), "outside training", len(keep), "share by band", (np.bincount(band) / len(band)).round(3).tolist(), "| sampled", len(rec), "games", g.max() + 1)


def plan(count=300, seed=5):
    """Positions of the aim-5 self-play with min height 10 and more and a value of .02 to .98, one per start: is the leaf behind the value right?"""
    import value_consistency_report as R
    by = {}
    for e in R.lines("play-5.jsonl"):
        if "after" in e and .02 <= e["v"][e["need"] - 1] <= .98 and R.height(e["s"]) >= 10:
            by.setdefault(e["g"], []).append(e)
    rng = np.random.default_rng(seed)
    out = b""
    G = rng.permutation(sorted(by))[:count]
    for g in G:
        e = by[g][rng.integers(len(by[g]))]
        b = bytearray(bytes.fromhex(e["s"]))
        b[49] |= e["need"] << 1
        out += bytes(b)
    open(os.path.join(D, "plan.bin"), "wb").write(out)
    np.save(os.path.join(D, "plan-start.npy"), G)
    print(len(G), "positions")
    run("plan", "plan.bin", "plan.jsonl", 8)


def run(mode, data, out, *rest):
    model = a[a.index("--model") + 1] if "--model" in a else os.path.join(A.D, "model-avg")
    subprocess.run([exe(), mode, model, os.path.join(D, data), os.path.join(D, out), *map(str, rest)], check=True, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    num = [x for x in a[1:] if x.replace(".", "").isdigit()]
    if a[0] == "build":
        build()
    elif a[0] == "states":
        states()
    elif a[0] == "pairs":
        pairs()
    elif a[0] == "play":
        aim = int(num[0]) if num else 5
        run("play", "states50.bin", f"play-{aim}.jsonl", aim, num[1] if len(num) > 1 else 3, 20261223 + aim, *num[2:4])
    elif a[0] == "human":
        run("human", "pairs.bin", "human.jsonl", num[0] if num else 3)
    elif a[0] == "frame":
        run("frame", "states50.bin", "frame.jsonl", num[0] if num else 1)
    elif a[0] == "plan":
        plan()
    elif a[0] == "check":
        subprocess.run([exe(), "check", os.path.join(A.D, "model-avg"), os.path.join(D, "states50.bin"), num[0]], check=True)
