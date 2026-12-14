"""Merge the D1 bag / hold-used measurements into benchmarks/results/d1-bag-hold-20261215.json.
Inputs (benchmarks/results/m2/d1bh/): bag-cs.json (tools/ContinuationRuntime.Bench bag), hold-mc.json
(benchmarks/d1_hold_used_mc.py), hold-cs.json (tools/ContinuationRuntime.Bench hold)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "results", "m2", "d1bh")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "d1-bag-hold-20261215.json")


def load(n):
    p = os.path.join(D, n)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


res = {
    "date": "2026-12-15",
    "spec": "docs/D1_INTEGRATION_SPEC_20261215.md 3.3 (HoldUsed root) and 4.4 (bag hypotheses averaged)",
    "tools": {
        "bag": "tools/ContinuationRuntime.Bench (bag) on tools/ContinuationRuntime ContinuationRootSearch + SevenBagRemainderTracker",
        "hold_mc": "benchmarks/d1_hold_used_mc.py (Python policy of e1_root_value_vs_mc.py, first decision restricted)",
        "hold_cs": "tools/ContinuationRuntime.Bench (hold): C# HoldUsed=true/false vs the Python values",
    },
    "model": "benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0 (.pt for Python, -f32 for C#), b8d1",
    "bag": load("bag-cs.json"),
    "hold_used": {"mc": load("hold-mc.json"), "cs_check": load("hold-cs.json")},
}


def hold_split():
    """Post-hoc split of the hold-used sample by current' == T (model rules: T may only be placed as a line-clearing
    T-spin, so a hold-used root with current' = T and no such spin is a dead root = 0). Unweighted over the sample."""
    import numpy as np
    p = os.path.join(D, "hold-played.npy")
    if not os.path.exists(p):
        return None
    rec = np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("rem", "<i2"), ("win", "i1", 5), ("cell", "u1"), ("ident", "u1")])
    st = np.frombuffer(open(os.path.join(D, "hold-states.bin"), "rb").read()[4:], rec)
    v = np.fromfile(os.path.join(D, "hold-py.f64")).reshape(-1, 2, 5)
    pl = np.load(p)
    isT = st["win"][:, 0] == 5
    out = {}
    for name, m in (("current_T", isT), ("current_not_T", ~isT)):
        if m.sum() == 0:
            continue
        vr, vf = v[m, 0], v[m, 1]
        out[name] = {"states": int(m.sum()),
                     "restricted_dead_share": round(float((vr.max(1) == 0).mean()), 4),
                     "root_restricted_mean": [round(float(x), 4) for x in vr.mean(0)],
                     "played_restricted_mean": [round(float(x), 4) for x in pl[m].mean(0)],
                     "gap_mean": [round(float(x), 4) for x in (vr - pl[m]).mean(0)],
                     "root_free_mean": [round(float(x), 4) for x in vf.mean(0)]}
    # population: share of decisions with a hold press, and of those, current' = T
    n = nh = nT = 0
    for line in open(os.path.join(HERE, "results", "m2", "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n += 1
        if e["hold_used"]:
            nh += 1
            nT += e.get("placed") == "t"
    out["population"] = {"decisions": n, "hold_pressed_share": round(nh / n, 4), "current_after_hold_is_T_share_of_hold_pressed": round(nT / nh, 4)}
    return out


res["hold_used"]["split_by_current_T"] = hold_split()
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", OUT)
