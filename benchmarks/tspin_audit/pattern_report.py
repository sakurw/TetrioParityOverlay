"""The target-driven prototype (patterns = slot + essential placements, other pieces only parked) against the complete enumeration.
    pattern_report.py -> ../results/tspin-patterns-20261224.json
Inputs in results/m2/tspin-audit (fast/ commands "patterns" and "slots", see run_fast.ps1):
  pat-k<K>-m<M>.jsonl   the prototype, one thread: patterns that replay with full rules, as [rotation, x, y, lines, kind, k, essential]
  slots-k5.jsonl, slots-k6.jsonl   the slots of the complete enumeration within 5 / 6 placements (8 threads)
  units-e8.jsonl, t2-e1.jsonl      times of the complete enumeration (8 threads / 1 thread)
A slot = T rotation, origin, lines; "full" = a full T-spin there."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "m2", "tspin-audit")


def load(name):
    p = os.path.join(D, name)
    return {r["i"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else None


def q(v):
    v = np.asarray(v, float)
    return {"n": len(v), "median": round(float(np.median(v)), 1), "90%": round(float(np.quantile(v, .9)), 1), "99%": round(float(np.quantile(v, .99)), 1), "max": round(float(v.max()), 1)} if len(v) else None


J = {"note": "prototype: one thread on an efficiency core, below normal; complete enumeration: 8 threads on efficiency cores; other measurements ran beside it"}
truth = {5: load("slots-k5.jsonl"), 6: load("slots-k6.jsonl")}
for K in (5, 6):
    T = truth[K]
    if T is None:
        continue
    for M in (2, 3, 4):
        P = load(f"pat-k{K}-m{M}.jsonl")
        if P is None:
            continue
        ids = [i for i in T if T[i]["complete"] and i in P and P[i]["complete"]]
        tot = {"full": [0, 0], "any": [0, 0]}
        by_lines = {1: [0, 0], 2: [0, 0], 3: [0, 0]}
        extra = 0
        pos_all = 0
        for i in ids:
            full = {tuple(s[:4]) for s in T[i]["slots"] if s[4] > 0}
            anyk = {tuple(s[:4]) for s in T[i]["slots"]}
            pf = {tuple(s[:4]) for s in P[i]["real"] if s[4] == 2}
            pa = {tuple(s[:4]) for s in P[i]["real"]}
            tot["full"][0] += len(full); tot["full"][1] += len(full & pf)
            tot["any"][0] += len(anyk); tot["any"][1] += len(anyk & pa)
            for s in full:
                by_lines[s[3]][0] += 1
                by_lines[s[3]][1] += s in pf
            extra += len(pf - full)
            pos_all += full <= pf
        J[f"k <= {K}, at most {M} essential pieces"] = {
            "positions": len(ids),
            "slots of full T-spins: in the complete enumeration, found by the prototype, %": [tot["full"][0], tot["full"][1], round(100 * tot["full"][1] / max(tot["full"][0], 1), 1)],
            "by lines 1 / 2 / 3: found %": [round(100 * by_lines[l][1] / max(by_lines[l][0], 1), 1) for l in (1, 2, 3)], "by lines: slots": [by_lines[l][0] for l in (1, 2, 3)],
            "slots of any T-spin: all, found, %": [tot["any"][0], tot["any"][1], round(100 * tot["any"][1] / max(tot["any"][0], 1), 1)],
            "positions where every full slot is found, %": round(100 * pos_all / max(len(ids), 1), 1),
            "full slots of the prototype that the complete enumeration does not have (must be 0)": extra,
            "prototype ms (relaxed search + making real), one thread": q([sum(P[i]["ms"]) for i in ids]),
            "of that: making real, ms": q([P[i]["ms"][1] for i in ids]),
            "patterns that replay / minimal patterns found, %": round(100 * sum(len(P[i]["real"]) for i in ids) / max(sum(P[i]["minimal"] for i in ids), 1), 1),
            "boards of the relaxed search": q([P[i]["boards"] for i in ids]),
            "patterns with a full T-spin per position": q([sum(1 for s in P[i]["real"] if s[4] == 2) for i in ids]),
        }
for K, M in ((7, 2), (7, 3), (7, 4)):
    P = load(f"pat-k{K}-m{M}.jsonl")
    if P is None:
        continue
    ok = [i for i in P if P[i]["complete"]]
    J[f"k <= {K}, at most {M} essential pieces (no complete enumeration to compare with)"] = {
        "positions": len(P), "finished within 30 s": len(ok), "prototype ms, one thread": q([sum(P[i]["ms"]) for i in ok]), "boards of the relaxed search": q([P[i]["boards"] for i in ok]),
        "slots of full T-spins per position": q([len({tuple(s[:4]) for s in P[i]["real"] if s[4] == 2}) for i in ok]),
        "patterns with a full T-spin per position": q([sum(1 for s in P[i]["real"] if s[4] == 2) for i in ok])}
P = load("pat-k7-m4.jsonl") or load("pat-k7-m3.jsonl")
if P:
    # essential pieces of the full T-spins by the first k at which the slot is possible
    dist = {k: [0] * 6 for k in range(1, 8)}
    for r in P.values():
        if not r["complete"]:
            continue
        best = {}
        for s in r["real"]:
            if s[4] != 2:
                continue
            key = tuple(s[:4])
            if key not in best or (s[5], s[6]) < best[key]:
                best[key] = (s[5], s[6])
        for k, m in best.values():
            dist[k][m] += 1
    J["full slots by the first k at which they are possible: number with 0 / 1 / 2 / 3 / 4 essential pieces"] = {f"k = {k}": v[:5] for k, v in dist.items()}
# ---- per position: does the first stage show the T-spin that becomes possible at k?
S = {k: load(f"slots-k{k}.jsonl") for k in (3, 4, 5, 6)}
stage1, stage3 = load("pat-k7-m2.jsonl"), {5: load("pat-k5-m3.jsonl"), 6: load("pat-k6-m3.jsonl"), 7: load("pat-k7-m3.jsonl")}


def rank_truth(slot):  # [rotation, x, y, lines, full units, mini units]
    return 2 + slot[3] if slot[4] > 0 else slot[3]


def rank_pattern(p):   # [rotation, x, y, lines, kind, k, essential]
    return 2 + p[3] if p[4] == 2 else p[3]


def best(slots, test=lambda r: True):
    v = [rank_truth(s) for s in slots if test(rank_truth(s))]
    return max(v) if v else 0


per = {}
for K in (5, 6):
    lo, hi = S[K - 1], S[K]
    if not lo or not hi:
        continue
    ids = [i for i in hi if hi[i]["complete"] and i in lo and lo[i]["complete"] and i in stage1 and stage1[i]["complete"]]
    rows = {}
    for label, need in (("a full T-spin", 3), ("a double or triple", 4)):
        first = [i for i in ids if best(hi[i]["slots"]) >= need and best(lo[i]["slots"]) < need]
        def shows(P, i):
            return P is not None and i in P and P[i]["complete"] and any(rank_pattern(p) >= need and p[5] <= K for p in P[i]["real"])
        rows[f"positions where {label} is first possible at k = {K}"] = len(first)
        rows[f"{label}: at most 2 essential pieces shows one, %"] = round(100 * float(np.mean([shows(stage1, i) for i in first])), 1) if first else None
        m3 = [i for i in first if stage3[K] and i in stage3[K] and stage3[K][i]["complete"]]
        rows[f"{label}: at most 3 essential pieces shows one, % (of {len(m3)})"] = round(100 * float(np.mean([shows(stage3[K], i) for i in m3])), 1) if m3 else None
    better = [i for i in ids if best(hi[i]["slots"]) > best(lo[i]["slots"])]
    def shows_better(P, i):
        return P is not None and i in P and P[i]["complete"] and any(rank_pattern(p) > best(lo[i]["slots"]) and p[5] <= K for p in P[i]["real"])
    rows[f"positions where k = {K} brings a better kind than anything with fewer placements"] = len(better)
    rows["better kind: at most 2 essential pieces shows one, %"] = round(100 * float(np.mean([shows_better(stage1, i) for i in better])), 1) if better else None
    m3 = [i for i in better if stage3[K] and i in stage3[K] and stage3[K][i]["complete"]]
    rows[f"better kind: at most 3 essential pieces shows one, % (of {len(m3)})"] = round(100 * float(np.mean([shows_better(stage3[K], i) for i in m3])), 1) if m3 else None
    rows["positions compared"] = len(ids)
    per[f"k = {K} (against the complete enumeration)"] = rows
# k = 7: no complete enumeration; relative to what at most 3 essential pieces finds, on positions without that kind within 6 (complete)
if S[6] and stage3[7]:
    ids = [i for i in S[6] if S[6][i]["complete"] and i in stage3[7] and stage3[7][i]["complete"] and i in stage1]
    rows = {"positions compared": len(ids)}
    for label, need in (("a full T-spin", 3), ("a double or triple", 4)):
        first = [i for i in ids if best(S[6][i]["slots"]) < need and any(rank_pattern(p) >= need for p in stage3[7][i]["real"])]
        rows[f"positions where {label} is not possible within 6 and at most 3 essential pieces finds one at 7"] = len(first)
        rows[f"{label}: of these, at most 2 essential pieces shows one, %"] = round(100 * float(np.mean([any(rank_pattern(p) >= need for p in stage1[i]["real"]) for i in first])), 1) if first else None
    per["k = 7 (no complete enumeration: relative to what is known)"] = rows
J["per position: does the first stage show what becomes possible at k"] = per
U, E = load("units-e8.jsonl"), load("t2-e1.jsonl")
P5 = load("pat-k5-m3.jsonl")
if U and P5:
    ids = [i for i in U if i in P5 and len(U[i]["k"]) >= 5]
    J["k <= 5: units (slot x first placement, full) against patterns (slot + essential placements, full), per position"] = {
        "units": q([U[i]["k"][4][3] for i in ids]), "patterns": q([sum(1 for s in P5[i]["real"] if s[4] == 2) for i in ids])}
    J["k <= 5, complete enumeration ms: 8 threads (unit form)"] = q([U[i]["k"][4][0] for i in ids])
if E:
    J["k <= 5, complete enumeration ms: 1 thread"] = q([E[i]["k"][4][0] for i in E if len(E[i]["k"]) >= 5])
json.dump(J, open(os.path.join(HERE, "..", "results", "tspin-patterns-20261224.json"), "w", newline="\n"), indent=1)
print(json.dumps(J, indent=1))
