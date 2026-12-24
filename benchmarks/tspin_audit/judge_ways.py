"""The new T-spin ways against the audit's truth.
    judge_ways.py <ways.jsonl> [name = ways]   -> ../results/tspin-ways-judged-20261224.json
Input, one line per publication: {"i", "t" ms, "source", "first": way|search|none, "ways": [up to 3 in the order shown]}, a way =
{"pieces", "mini", "lines", "rest", "steps": [{"piece" 0-6, "rotation", "x", "y", "hold", "lines", "cells": [[x, y] x 4]}]} with
y = 0 the bottom of the board as it is at that step. At a time the last line with t <= time counts; no line = nothing shown.
Every way is replayed by the truth tool (reachability, HOLD order, kind of the T-spin); only ways that pass count as shown.
Number of placements k = number of steps (the way's own "pieces" also counts a piece stored into an empty HOLD)."""
import json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "m2", "tspin-audit")
SRC = sys.argv[1]
NAME = sys.argv[2] if len(sys.argv) > 2 else "ways"
TIMES = (100, 300, 1000)
ALL, CLEAN = 0xFF, 0x11
RANK = {0: 1, 1: 2, 3: 3, 4: 4, 5: 5}
KIND = {0: "mini single", 1: "mini double", 3: "single", 4: "double", 5: "triple"}


def lines(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


pos = {p["i"]: p for p in json.load(open(os.path.join(D, "positions.json")))}
truth = {r["i"]: r for r in lines(os.path.join(D, "truth.jsonl"))}
pubs = {}
for r in lines(SRC):
    pubs.setdefault(r["i"], []).append(r)
for v in pubs.values():
    v.sort(key=lambda r: r["t"])


def key(w):
    return json.dumps([[s["piece"], bool(s["hold"]), sorted(map(tuple, s["cells"]))] for s in w["steps"]] + [w["lines"], bool(w["mini"])])


# ---- replay every distinct way
plans = os.path.join(D, f"{NAME}-plans.jsonl")
order = {}
with open(plans, "w", newline="\n") as out:
    for i, v in pubs.items():
        seen = {}
        for r in v:
            for w in r["ways"]:
                seen.setdefault(key(w), w)
        if seen:
            order[i] = list(seen)
            out.write(json.dumps({"i": i, "plans": [{"steps": [{"p": s["piece"], "hold": bool(s["hold"]), "cells": s["cells"]} for s in w["steps"]], "lines": w["lines"], "mini": bool(w["mini"])}
                                                    for w in seen.values()]}) + "\n")
ver = os.path.join(D, f"{NAME}-verify.jsonl")
subprocess.run([os.path.join(D, "build", "bin", "TspinTruth", "release", "TspinTruth.exe"), "verify", os.path.join(D, "states.tsv"), plans, ver], check=True)
verdict = {}
for r in lines(ver):
    for k, v in zip(order[r["i"]], r["verdicts"]):
        verdict[(r["i"], k)] = v


def kinds(i, k, filt=ALL):
    return [j for j, m in enumerate(truth[i]["res"].get(str(k), [0] * 6)) if m & filt]


def first_k(i, filt=ALL, only=None):
    for k in range(1, 7):
        if [j for j in kinds(i, k, filt) if only is None or j in only]:
            return k
    return 99


def best_kind(i, upto, filt=ALL):
    ks = [j for k in range(1, min(upto, 6) + 1) for j in kinds(i, k, filt)]
    return max(ks, key=RANK.get) if ks else None


def kind_of(w):
    return (0 if w["mini"] else 3) + w["lines"] - 1


def at(i, t):
    """(legal ways in the order shown, all ways, the line) of the last publication up to t."""
    v = [r for r in pubs.get(i, []) if r["t"] <= t]
    if not v:
        return [], [], None
    ws = v[-1]["ways"]
    return [w for w in ws if verdict[(i, key(w))].startswith("ok") and "here" not in verdict[(i, key(w))]], ws, v[-1]


ids = [i for i in pos if i in truth]
I = np.array(ids)
minh = np.array([pos[i]["minh"] for i in ids])
play = np.array([pos[i]["group"] == "play" for i in ids])
hold = np.array([pos[i]["after_hold"] > 0 for i in ids])
G = {"as in play (500)": play, "0-5": minh < 6, "6-9": (minh >= 6) & (minh < 10), "10+": minh >= 10, "after HOLD": hold, "start of a piece": ~hold}
J = {"source": os.path.basename(SRC), "positions": len(ids), "positions with a publication": len(pubs), "times_ms": TIMES,
     "note": "k = placements; truth exact for k <= 4, beam (lower bound) for 5-6; only ways that pass the replay count as shown"}

c, beyond, wrong = {}, [], []
for (i, k), v in verdict.items():
    head = "ok" if v == "ok" else v if v.startswith("ok") else v.split(": ", 1)[-1] if v.startswith("step") else v
    c[head] = c.get(head, 0) + 1
    if not v.startswith("ok") or "here" in v:
        wrong.append([i, v])
ways_all = {(i, key(w)): w for i, v in pubs.items() for r in v for w in r["ways"]}
for (i, k), w in ways_all.items():
    v = verdict[(i, k)]
    n = len(w["steps"])
    if v.startswith("ok") and "here" not in v and n <= truth[i]["exact"] and kind_of(w) not in kinds(i, n):
        beyond.append([i, n, kind_of(w)])
J["1 every distinct way replayed with the audit's rules"] = dict(sorted(c.items(), key=lambda x: -x[1]))
J["1b ways that fail (illegal, no T-spin, other lines or kind)"] = {"count": len(wrong), "first": wrong[:20]}
J["1c legal ways within the exact depth that the truth does not have (must be empty)"] = beyond
J["1d the way's own piece count minus its placements"] = {str(k): int(v) for k, v in zip(*np.unique([w["pieces"] - len(w["steps"]) for w in ways_all.values()], return_counts=True))} if ways_all else {}


def recall(label, filt, only=None):
    kk = np.array([first_k(i, filt, only) for i in ids])
    out = {}
    for g, sel in G.items():
        rows = {}
        for k in (1, 2, 3, 4, "5-6", "<= 3"):
            s = sel & ((kk == k) if isinstance(k, int) else ((kk >= 5) & (kk <= 6)) if k == "5-6" else (kk <= 3))
            row = {"positions": int(s.sum())}
            for t in TIMES:
                a = [any(only is None or kind_of(w) in only for w in at(i, t)[0]) for i in I[s]]
                b = [any((only is None or kind_of(w) in only) and len(w["steps"]) <= ks for w in at(i, t)[0]) for i, ks in zip(I[s], kk[s])]
                f = [bool(at(i, t)[0]) and (only is None or kind_of(at(i, t)[0][0]) in only) and len(at(i, t)[0][0]["steps"]) <= ks for i, ks in zip(I[s], kk[s])]
                row[f"{t} ms: any shown / one with k <= truth / the first one has k <= truth, %"] = [round(100 * float(np.mean(x)), 1) if len(x) else None for x in (a, b, f)]
            rows[f"fewest {'= ' + str(k) if k != '<= 3' else k}"] = row
        out[g] = rows
    J[label] = out


recall("2a recall, truth = any route, any kind", ALL)
recall("2b recall, truth = clean routes (no setup clear, no T setup), any kind", CLEAN)
recall("2c recall of full T-spins (single / double / triple), any route", ALL, (3, 4, 5))
recall("2d recall of doubles and triples, any route", ALL, (4, 5))

tm = {}
kk = np.array([first_k(i) for i in ids])
for k in (1, 2, 3, 4):
    v = []
    for i in I[kk == k]:
        t = next((r["t"] for r in pubs.get(i, []) if any(verdict[(i, key(w))].startswith("ok") and len(w["steps"]) <= k for w in r["ways"])), None)
        v.append(t)
    w = np.array([x for x in v if x is not None])
    tm[f"fewest = {k}"] = {"positions": len(v), "found": len(w), "ms to the first publication with such a way: median, 90%, max": [float(np.median(w)), float(np.quantile(w, .9)), float(w.max())] if len(w) else None}
J["2e time to the first way at the truth's k"] = tm

od = {}
for t in TIMES:
    o = {"positions with a legal way shown": 0, "a decision-search candidate stands in front (first = search)": 0,
         "first way is below the best kind that exists with the same or fewer placements (truth, any route)": 0,
         "first way is a mini while a full T-spin exists with the same or fewer placements": 0,
         "first way has more placements than another shown way of the same or a better kind": 0,
         "first way has more placements than the truth's fewest for its kind or better": 0,
         "a better kind exists within 3 placements than the best kind shown (truth, any route)": 0,
         "ways shown per position, mean": 0.0}
    n = []
    kinds_first = {}
    for i in ids:
        ws, raw, line = at(i, t)
        if line is not None and line.get("first") == "search":
            o["a decision-search candidate stands in front (first = search)"] += 1
        if not ws:
            continue
        f = ws[0]
        n.append(len(ws))
        o["positions with a legal way shown"] += 1
        kf, nf = kind_of(f), len(f["steps"])
        bk = best_kind(i, nf)
        o["first way is below the best kind that exists with the same or fewer placements (truth, any route)"] += bool(bk is not None and RANK[bk] > RANK[kf])
        o["first way is a mini while a full T-spin exists with the same or fewer placements"] += bool(f["mini"] and bk is not None and bk >= 3)
        o["first way has more placements than another shown way of the same or a better kind"] += any(len(w["steps"]) < nf and RANK[kind_of(w)] >= RANK[kf] for w in ws[1:])
        o["first way has more placements than the truth's fewest for its kind or better"] += first_k(i, ALL, [j for j in RANK if RANK[j] >= RANK[kf]]) < nf
        b3 = best_kind(i, 3)
        o["a better kind exists within 3 placements than the best kind shown (truth, any route)"] += bool(b3 is not None and RANK[b3] > max(RANK[kind_of(w)] for w in ws))
        lab = f"{KIND[kf]}, {nf} placements"
        kinds_first[lab] = kinds_first.get(lab, 0) + 1
    o["ways shown per position, mean"] = round(float(np.mean(n)), 2) if n else None
    o["the first way: kind and placements"] = dict(sorted(kinds_first.items(), key=lambda x: -x[1])[:12])
    od[f"{t} ms"] = o
J["3 order of what is shown"] = od

miss = [dict(i=i, k=int(k), kinds=[KIND[j] for j in kinds(i, int(k))], shown=[[len(w["steps"]), KIND[kind_of(w)]] for w in at(i, 1000)[0]], minh=pos[i]["minh"])
        for i, k in zip(ids, kk) if k <= 3 and not any(len(w["steps"]) <= k for w in at(i, 1000)[0])]
J["4 misses at 1000 ms with truth k <= 3 (any route)"] = {"count": len(miss), "by k": {str(k): sum(m["k"] == k for m in miss) for k in (1, 2, 3)}, "first": miss[:30]}
json.dump(J, open(os.path.join(HERE, "..", "results", "tspin-ways-judged-20261224.json"), "w", newline="\n"), indent=1)
for k, v in J.items():
    if k.startswith("2") and not k.startswith("2e"):
        print(k, "| as in play (500)")
        for a, b in v["as in play (500)"].items():
            print("   ", a, b)
    else:
        print(k, json.dumps(v, ensure_ascii=False)[:1800])
