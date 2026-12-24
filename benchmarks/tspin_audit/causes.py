"""Why the present decision search misses T-spins of 3 placements: causes.py -> ../results/tspin-suggestion-causes-20261224.json
Needs in results/m2/tspin-audit: truth.jsonl, truth-k3.jsonl (truth with exact depth 3, no beam, one thread: the cost of the complete
enumeration), need.jsonl (truth tool "need"), the runs app (1.1 s), long (10 s), noweak / strict (3 s, option variants) and diag (3 s,
per-depth metrics) on the positions missed at 1 s (states-misses.tsv)."""
import collections, glob, json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "m2", "tspin-audit")
CLEAN = 0x11


def lines(name):
    return [json.loads(l) for l in open(os.path.join(D, name), encoding="utf-8") if l.strip()]


def load(name):
    return {r["i"]: r for f in sorted(glob.glob(os.path.join(D, f"{name}-[0-9].jsonl"))) for r in map(json.loads, open(f, encoding="utf-8"))}


T = {r["i"]: r for r in lines("truth.jsonl")}
T3 = {r["i"]: r for r in lines("truth-k3.jsonl")}
N = {r["i"]: r["s"] for r in lines("need.jsonl")}
A, L, NW, ST, DG = (load(x) for x in ("app", "long", "noweak", "strict", "diag"))
ROOT = {int(l.split("\t")[0]): [int(x) for x in l.split("\t")[1].split(",")] for l in open(os.path.join(D, "states.tsv")) if l.strip()}
TC = [[(1, 2), (0, 1), (1, 1), (2, 1)]]
for _ in range(3):
    TC.append([(y, 2 - x) for x, y in TC[-1]])


def fk(r, only=None):
    for k in range(1, 7):
        m = r["res"].get(str(k))
        if m and any(m[j] & CLEAN for j in range(6) if only is None or j in only):
            return k
    return 99


def shown(R, i, t, k):
    r = R.get(i)
    if r is None:
        return False
    pubs = [p for p in r["publications"] if p["t"] <= t]
    return bool(pubs) and any(r["plans"][x]["k"] <= k for x in pubs[-1]["shown"])


def band_ok(e):
    """Every row below the lowest cleared row has nine cells and the same hole column (FixedWellLowerBandValidator)."""
    b, s = e["before"], e["steps"][-1]
    cells = [(s[2] + dx, s[3] + dy) for dx, dy in TC[s[1]]]
    cleared = [y for y in sorted({c[1] for c in cells}) if b[y] | sum(1 << cx for cx, cy in cells if cy == y) == 1023]
    holes = set()
    for y in range(cleared[0]):
        if bin(b[y]).count("1") != 9:
            return False
        holes.add(1023 & ~b[y])
    return len(holes) <= 1


J = {}
K = {i: fk(T[i]) for i in T}
M = [i for i in T if K[i] == 3 and not shown(A, i, 1000, 3)]
J["positions with fewest = 3 (clean routes), not shown at 1 s"] = len(M)
J["of them shown in other runs"] = {"the app's settings, 10 s": sum(shown(L, i, 10000, 3) for i in M), "weak-geometry pruning off, 3 s": sum(shown(NW, i, 3000, 3) for i in M),
                                    "construction policy StrictRelevant, 3 s": sum(shown(ST, i, 3000, 3) for i in M)}
J["of them where the 10 s run ended by itself (scope exhausted)"] = sum(L[i]["completed"] for i in M if i in L)

c = collections.Counter()
for i in M:
    r = DG[i]
    p = r["publications"][-1]
    l3 = {x[0]: x for x in (p["layers"] or [])}.get(3)
    if any(q["k"] <= 3 for q in r["plans"].values()):
        c["found within 3 s"] += 1
    elif not l3 or l3[2] == 0:
        c["no goal generated for 3 pieces: search ended" if p["state"] == "Completed" else "no goal generated for 3 pieces: still running at 3 s"] += 1
    else:
        c["goals generated for 3 pieces: search ended without the plan" if p["state"] == "Completed" else "goals generated for 3 pieces: still running at 3 s"] += 1
J["what the search did on them (3 s, per-depth metrics)"] = dict(c.most_common())
ended = [DG[i]["publications"][-1] for i in M if DG[i]["publications"][-1]["state"] == "Completed"]
J["search ended: median ms, median final-rotation checks"] = [round(float(np.median([p["t"] for p in ended]))), round(float(np.median([int(re.search(r"RotationChecks = (\d+)", p["pruning"]).group(1)) for p in ended])))]

tab = collections.defaultdict(lambda: [0, 0])
for i in T:
    k = K[i]
    if k > 4:
        continue
    ok = any(band_ok(e) for key, e in T[i]["ex"].items() if int(key.split(":")[0]) == k)
    tab[(k, ok)][0] += 1
    tab[(k, ok)][1] += shown(A, i, 1000, k)
J["shown at 1 s by fewest k and whether an example route has a one-well stack below its cleared rows: positions, shown"] = {f"k = {k}, {'one-well stack' if ok else 'other board below'}": v for (k, ok), v in sorted(tab.items())}


def well_rows(v):
    h, hole = 0, None
    for y in range(20):
        if bin(v[y]).count("1") != 9 or hole not in (None, 1023 & ~v[y]):
            break
        hole, h = 1023 & ~v[y], h + 1
    return h


J["root boards: median rows from the bottom that form a one-well stack, median height of the highest cell"] = [float(np.median([well_rows(v) for v in ROOT.values()])),
                                                                                                            float(np.median([max([y + 1 for y in range(20) if v[y]] + [0]) for v in ROOT.values()]))]
tab = collections.defaultdict(lambda: [0, 0])
for i in T:
    k = K[i]
    if k > 3:
        continue
    s = min(N[i])
    tab[(k, (k - 1) - s if s < 9 else "T setup")][0] += 1
    tab[(k, (k - 1) - s if s < 9 else "T setup")][1] += shown(A, i, 1000, k)
J["shown at 1 s by fewest k and pieces that must be put somewhere (placements before the T minus setups the shape needs): positions, shown"] = {f"k = {k}, park {p}": v for (k, p), v in sorted(tab.items(), key=str)}
ms = np.array([T3[i]["ms"] for i in T if T[i]["firstT"] <= 3])
J["complete enumeration of k <= 3 with the audit's unoptimised tool, one thread, positions with a T within 3: n, ms median / 90% / max"] = [len(ms), float(np.median(ms)), float(np.quantile(ms, .9)), float(ms.max())]
J["same result as the depth-4 run for k <= 3"] = all(T[i]["res"].get(str(k)) == T3[i]["res"].get(str(k)) for i in T for k in (1, 2, 3))
first = [r["publications"][0]["t"] for r in A.values() if r["publications"]]
J["first publication, ms: 10% / median / 90%"] = [float(np.quantile(first, q)) for q in (.1, .5, .9)]
two = np.array([x for x in (next((p["t"] for p in r["publications"] if p["twoPiece"]), None) for r in A.values()) if x is not None])
J["two-piece layer complete (as seen at a publication), ms: median / 90%; share of positions within 1.1 s"] = [float(np.median(two)), float(np.quantile(two, .9)), round(len(two) / len(A), 3)]
json.dump(J, open(os.path.join(HERE, "..", "results", "tspin-suggestion-causes-20261224.json"), "w", newline="\n"), indent=1)
print(json.dumps(J, indent=1))
