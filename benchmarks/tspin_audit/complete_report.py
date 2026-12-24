"""How big "all T-spins" is and how long completeness takes: complete_report.py -> ../results/tspin-completeness-20261224.json
Inputs in results/m2/tspin-audit (made by fast/ "count" and "time2", fast_cs/ "time"; see run_fast.ps1):
  count-k5.jsonl, count-k5-clean.jsonl   every counting set up to 5 placements (with / without setup clears and T setups)
  t2-e1 / t2-e4 / t2-e8.jsonl            time to be complete, 1 / 4 / 8 threads on efficiency cores, 300 positions as in play
  t2-e11-k6.jsonl                        the same up to 6 placements, 11 threads, 60 s limit
  t2-prof.jsonl, t2-parents.jsonl        one thread with the stage profile; boards before the last setup piece that lead to a T-spin
  cs-e1.jsonl, t2-e1-40.jsonl            C# port and native build on the same 40 positions, one pinned thread each
A file that is missing is left out."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "m2", "tspin-audit")


def load(name):
    p = os.path.join(D, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


pos = {p["i"]: p for p in json.load(open(os.path.join(D, "positions.json")))}
J = {}


def stats(v):
    v = np.asarray(v, float)
    return {"n": len(v), "mean": round(float(v.mean()), 1), "median": float(np.median(v)), "90%": float(np.quantile(v, .9)), "99%": float(np.quantile(v, .99)), "max": float(v.max())} if len(v) else None


NAMES = {"nodes": "boards (with hold / queue state) before placement k", "boards_t": "distinct boards on which the T is placement k",
         "pairs_full": "full T-spins of exactly k: distinct (board before the T, T placement)", "pairs_mini": "mini T-spins of exactly k: distinct pairs",
         "after_full": "distinct boards after a full T-spin of exactly k", "slots_full": "distinct slots (T cells + lines) of full T-spins of exactly k",
         "slot_first_full": "distinct (slot, first placement) of full T-spins of exactly k", "first_full": "distinct first placements with a full T-spin of exactly k",
         "cum_slots_full": "distinct slots of full T-spins within k", "cum_slots_all": "distinct slots of all T-spins (with minis) within k",
         "cum_first_full": "distinct first placements with a full T-spin within k", "cum_after_full": "distinct boards after a full T-spin within k",
         "ms": "ms of the counting run (one thread, with every counting set; several positions at once)"}
for name, label in (("count-k5.jsonl", "1 counts, setup clears and T as a setup piece allowed"), ("count-k5-clean.jsonl", "1b counts, no setup clear, no T as a setup piece")):
    R = load(name)
    if R is None:
        continue
    for grp, sel in (("as in play (500)", lambda r: pos[r["i"]]["group"] == "play"), ("lowest column 6+ (470)", lambda r: pos[r["i"]]["minh"] >= 6)):
        S = [r for r in R if sel(r)]
        t = {"positions": len(S), "complete up to k = 5 (cap 4 M boards per layer)": sum(r["k_done"] >= 5 for r in S)}
        for k in range(1, 6):
            Sk = [r for r in S if r["k_done"] >= k]
            t[f"k = {k}"] = {NAMES[n]: stats([r[n][k - 1] for r in Sk]) for n in NAMES}
            t[f"k = {k}"]["positions with a full T-spin within k, %"] = round(100 * float(np.mean([r["cum_slots_full"][k - 1] > 0 for r in Sk])), 1)
            t[f"k = {k}"]["full T-spins of exactly k by lines 1 / 2 / 3, mean"] = [round(float(np.mean([r["by_kind"][k - 1][j] for r in Sk])), 1) for j in (3, 4, 5)]
        J.setdefault(label, {})[grp] = t

C = {r["i"]: r for r in (load("count-k5.jsonl") or [])}


def timing(name):
    R = load(name)
    if R is None:
        return None
    out = {"positions": len(R)}
    same = n = 0
    for r in R:
        c = C.get(r["i"])
        for k, e in enumerate(r["k"], 1):
            if c and k <= c["k_done"]:
                n += 1
                same += (e[1], e[2]) == (c["pairs_full"][k - 1], c["pairs_mini"][k - 1])
    out["numbers of full and mini T-spins per k equal to the counting run: cases, equal"] = [n, same]
    for k in range(1, 8):
        v = [r["k"][k - 1][0] for r in R if len(r["k"]) >= k]
        if not v:
            continue
        ch = sum(r["k"][k - 1][5] for r in R if len(r["k"]) >= k)
        row = {"complete within the limit": len(v), "ms": stats(v), "children per second, million": round(ch / sum(v) / 1e3, 2),
               "share complete within 100 ms / 300 ms / 1 s / 3 s / 10 s (of all positions)": [round(float(np.mean([len(r["k"]) >= k and r["k"][k - 1][0] <= t for r in R])), 3) for t in (100, 300, 1000, 3000, 10000)]}
        out[f"k <= {k}"] = row
    return out


for name, label in (("t2-e1.jsonl", "1 thread"), ("t2-e4.jsonl", "4 threads"), ("t2-e8.jsonl", "8 threads"), ("t2-e11-k6.jsonl", "11 threads, up to k = 6, limit 60 s"),
                    ("t2-e8-pool.jsonl", "8 threads, after the changes of section 3"), ("t2-e1-pool.jsonl", "1 thread, after the changes of section 3")):
    t = timing(name)
    if t:
        J.setdefault("2 time to be complete up to k (efficiency cores 16-31, below normal priority; every k its own run)", {})[label] = t

R = load("t2-prof.jsonl")
if R:
    tot = np.zeros(8)
    for r in R:
        if len(r["k"]) >= 5:
            e = r["k"][4]
            tot += np.array([e[0], e[4], e[5], e[6], e[7], e[8], e[9], e[10]])
    ms, g, ch, tt, tg, ng, nr, nt = tot
    J["3 where the time goes (one thread, k = 5, with timers)"] = {
        "positions": len(R), "children": int(ch), "ms": round(ms),
        "setup-piece searches: number, share of time, microseconds each": [int(g), round(ng / ms, 3), round(ng / g * 1e3, 2)],
        "slot tests: number, share, nanoseconds each": [int(tt), round(nr / ms, 3), round(nr / tt * 1e6)],
        "T searches: number, share, microseconds each, share of slot tests that need one": [int(tg), round(nt / ms, 3), round(nt / tg * 1e3, 2), round(tg / tt, 3)],
        "the rest (child board, loop, result set): share, nanoseconds per child": [round((ms - ng - nr - nt) / ms, 3), round((ms - ng - nr - nt) / ch * 1e6)]}
R = load("t2-parents.jsonl")
if R:
    out = {}
    for k in (3, 4, 5):
        p = np.array([r["k"][k - 1][11:14] for r in R if len(r["k"]) >= k], float).sum(0)
        if p[0]:
            out[f"k = {k}"] = {"(board, last setup piece) pairs": int(p[0]), "with a T-spin among the children, %": round(100 * p[1] / p[0], 1), "with a full T-spin among the children, %": round(100 * p[2] / p[0], 1)}
    J["3b boards one setup piece before the last T: how many lead to a T-spin (the most a perfect look-ahead could cut)"] = out
a, b = load("cs-e1.jsonl"), load("t2-e1-40.jsonl")
if a and b:
    B = {r["i"]: r for r in b}
    out = {}
    for k in (4, 5):
        x = sum(r["k"][k - 1][0] for r in a if r["i"] in B and len(r["k"]) >= k and len(B[r["i"]]["k"]) >= k)
        y = sum(B[r["i"]]["k"][k - 1][0] for r in a if r["i"] in B and len(r["k"]) >= k and len(B[r["i"]]["k"]) >= k)
        out[f"k <= {k}: C# ms, native ms, factor"] = [round(x), round(y), round(x / y, 2)]
    same = sum((r["k"][k][1], r["k"][k][2]) == (B[r["i"]]["k"][k][1], B[r["i"]]["k"][k][2]) for r in a if r["i"] in B for k in range(min(len(r["k"]), len(B[r["i"]]["k"]))))
    out["same numbers of T-spins in both: cases"] = same
    J["4 C# port against the native build (one pinned thread, the same 40 positions)"] = out
json.dump(J, open(os.path.join(HERE, "..", "results", "tspin-completeness-20261224.json"), "w", newline="\n"), indent=1)
for k, v in J.items():
    if k.startswith("1"):
        t = v["as in play (500)"]
        print(k)
        for kk in ("k = 3", "k = 4", "k = 5"):
            print("  ", kk, {n[:40]: (s["mean"], s["median"], s["90%"], s["max"]) for n, s in t[kk].items() if isinstance(s, dict) and n != NAMES["ms"]})
    else:
        print(k, json.dumps(v)[:3000])
