"""Collects fits.jsonl and search.jsonl into benchmarks/results/m6-netstudy-20261222.json and prints compact tables.
Usage: <python> m6_netstudy_report.py [--write]"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "m2", "m6-netstudy")


def rows(name):
    p = os.path.join(OUT, name)
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []


F, S = {r["name"]: r for r in rows("fits.jsonl")}, {r["model"]: r for r in rows("search.jsonl")}
print(f"{'fit':20}{'n_M':>7}{'smp_M':>6}{'MACs':>6}{'fit_s':>6} |{'train':>8}{'roll':>8} |{'real':>8}{'mir':>8}{'mid':>7}{'crit':>7}{'quiet':>8}{'q_mid':>7}{'q<=.005':>8}")
for n, r in F.items():
    if "error" in r:
        print(n, "ERROR"); continue
    a, m = r["real"], r["real_mir"]
    print(f"{n:20}{r.get('n', 0) / 1e6:7.2f}{r.get('samples', 0):6.0f}{r['macs_M']:6.1f}{r['fit_s']:6d} |{r['train']['all']:8.5f}{r['roll']['all']:8.5f} |{a['all']:8.5f}{m['all']:8.5f}{m['mid']:7.4f}{a['crit']['all']:7.4f}{a['quiet']['all']:8.5f}{a['quiet']['mid']:7.4f}{a['quiet']['in005']:8.3f}")


def power(names, key):
    """Least-squares slope of log error against log n."""
    p = [(math.log(F[n]["n"]), math.log(key(F[n]))) for n in names if n in F]
    if len(p) < 2:
        return None
    mx, my = sum(x for x, _ in p) / len(p), sum(y for _, y in p) / len(p)
    b = sum((x - mx) * (y - my) for x, y in p) / sum((x - mx) ** 2 for x, _ in p)
    return {"fits": [n for n in names if n in F], "exponent": round(b, 3), "at_1e8": round(math.exp(my + b * (math.log(1e8) - mx)), 5), "at_1e9": round(math.exp(my + b * (math.log(1e9) - mx)), 5)}


for n, r in S.items():
    print("\n" + n)
    for k, v in r.items():
        if isinstance(v, dict) and "all" in v:
            print(f"  {k:14} all {v['all']:.5f} mid {v['mid']:.4f} bias_mid {v['bias_mid']:+.4f} <=.005 {v['in005']:.3f} (mid {v['in005_mid']:.3f}) p95 {v['p95']:.3f} roots {v['roots']} leaves {v.get('leaves_mean_p50_p95_max')}")
CURVE = ["n16", "n18", "s90", "x4_mlp"]                 # MLP 1024x4, t + dl + look; 30 / 30 / 90 / 120 M samples
K = {"selfplay_all": lambda r: r["roll_mir"]["all"], "selfplay_mid": lambda r: r["roll_mir"]["mid"], "selfplay_noncritical": lambda r: r["roll"]["quiet"]["all"],
     "real_all": lambda r: r["real_mir"]["all"], "real_mid": lambda r: r["real_mir"]["mid"], "real_noncritical": lambda r: r["real"]["quiet"]["all"], "real_critical": lambda r: r["real"]["crit"]["all"]}
P = {k: {"values": [f(F[n]) for n in CURVE], **power(CURVE, f)} for k, f in K.items()}
for k, v in P.items():
    print(k, v)
Z = {r["model"]: r for r in rows("noise.jsonl")}
for n, r in Z.items():
    print("noise", n, {k: (v["share_states"], v["mae_y1"], v["mae_y2"], v["y2_y1"], v["slope"]) for k, v in r.items() if k != "model"})
if "--write" in sys.argv:
    extra = os.path.join(OUT, "notes.json")
    json.dump({"date": "2026-12-22", "code": "benchmarks/m6_netstudy_*.py", "doc": "docs/M6_NETSTUDY_20261222.md", **(json.load(open(extra, encoding="utf-8")) if os.path.exists(extra) else {}),
               "scaling": P, "label_noise": list(Z.values()), "fits": list(F.values()), "search": list(S.values())}, open(os.path.join(HERE, "results", "m6-netstudy-20261222.json"), "w", encoding="utf-8"), indent=1)
