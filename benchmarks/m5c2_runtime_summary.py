"""Assemble benchmarks/results/m5c2-runtime-20261214.json from the m5c2 runtime runs (research doc §10.10c, v2 net).

Usage: python m5c2_runtime_summary.py
Inputs (results/m2): m5c2-runtime-check.json (C# fp32 vs PyTorch), m5c2-rt-qcheck.json (int8 vs fp32),
m5c2-rt-bf16-context.json, m5c2-rt-*.json (EdgeVerify m5c-bench), m5c2-rt-rootnet.json, m5c2-rt-cpuload.log,
results/m5c2-mc-lookahead-20261214.json.
"""
import glob
import json
import os
import re

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
M2 = os.path.join(R, "m2")
ld = lambda p: json.load(open(p, encoding="utf-8"))

out = {"date": "2026-12-14", "model": "benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0.pt",
       "weights": "benchmarks/results/m2/m5c2-models/A_m5c2_final_seed0-f32 (dump_mlp_weights.py)",
       "code": "tools/EdgeVerify/M5cRuntime.cs (m5c-eval, m5c-search), tools/EdgeVerify/M5cFast.cs (m5c-qcheck, m5c-bench)"}

chk = ld(os.path.join(M2, "m5c2-runtime-check.json"))
out["fp32_csharp_vs_pytorch"] = {"states": chk["states"], "parts": chk["parts"], "max_abs_diff": chk["all"]["max_abs_diff_all"],
                                 "display_mismatch_values": chk["all"]["display_mismatch_values"],
                                 "display_mismatch_states": chk["all"]["display_mismatch_states"]}
q = os.path.join(M2, "m5c2-rt-qcheck.json")
if os.path.exists(q):
    out["int8_vs_fp32_net"] = ld(q)
out["bf16_vs_fp32_net_context"] = ld(os.path.join(M2, "m5c2-rt-bf16-context.json"))

# cpu load
loads = []
for line in open(os.path.join(M2, "m5c2-rt-cpuload.log"), encoding="utf-8"):
    m = re.search(r"load=(\d+)", line)
    if m:
        loads.append(int(m.group(1)))
if loads:
    s = sorted(loads)
    out["cpu_load_percent_during_runs"] = {"samples_30s": len(s), "median": s[len(s) // 2], "min": s[0], "max": s[-1],
                                           "note": "Win32_Processor.LoadPercentage incl. this benchmark (8 of 32 threads); other jobs (python trainings, other EdgeVerify runs, TETR.IO, OBS) were running"}

runs = {}
for p in sorted(glob.glob(os.path.join(M2, "m5c2-rt-*.json"))):
    tag = os.path.basename(p)[len("m5c2-rt-"):-5]
    if tag in ("qcheck", "bf16-context", "rootnet"):
        continue
    runs[tag] = ld(p)

lat = {}
for tag, r in runs.items():
    row = {}
    for name, v in r["latency"].items():
        if not isinstance(v, dict):
            continue
        row[name] = {"total_ms": [v["total_ms"]["median"], v["total_ms"]["p95"], v["total_ms"]["max"]],
                     "net_evals_median": v["net_evals"]["median"], "mlp_ms_median": v["mlp_ms"]["median"]}
        if "cache_hit_rate" in v:
            row[name]["cache_hit_rate"] = v["cache_hit_rate"]
    lat[tag] = {"net": r["net"], "mode": r["mode"], "roots": r["roots"], "beam_w": r["beam_w"], "chance_m": r["chance_m"],
                "chance_cap": r["chance_cap"], "per_k (total_ms = median, p95, max)": row}
    for name, v in r["latency"].items():
        if name.endswith("_max_abs_diff"):
            lat[tag]["per_k (total_ms = median, p95, max)"][name] = v
out["latency"] = lat

ref = runs.get("fp32-b64c3")
if ref:
    out["reference_config"] = "fp32, beam 64 per known level, top 3 per (parent, piece) on chance levels, no cap, 500 roots of m5c-search"
    out["reference_mean_values"] = ref["mean_values"]
    out["reference_display_change"] = ref["display_change"]

vs = {}
for tag, r in runs.items():
    if "vs_ref" not in r:
        continue
    vs[tag] = {}
    for k, v in r["vs_ref"].items():
        if k == "ref_file":
            continue
        vs[tag][k] = {"share_roots_any_P_changed": v["share_roots_any_P_changed"],
                      **{p: {"share_display_changed": v[p]["share_display_changed"], "mean_abs_diff_display": v[p]["mean_abs_diff_display"],
                             "mean_signed_diff_raw": v[p]["mean_signed_diff_raw"], "max_abs_diff_raw": v[p]["max_abs_diff_raw"]}
                         for p in [f"P{n}" for n in range(1, 6)]}}
out["display_vs_reference_same_k"] = vs

rn = os.path.join(M2, "m5c2-rt-rootnet.json")
if os.path.exists(rn):
    out["reference_vs_root_net"] = ld(rn).get("ref_vs_root_net")

mc = ld(os.path.join(R, "m5c2-mc-lookahead-20261214.json"))
mcs = {}
for g, gv in mc["summary"].items():
    mcs[g] = {}
    for n in range(1, 6):
        v = gv[f"P{n}"]
        mcs[g][f"P{n}"] = {"pred": v["pred"], **{f"played_d{d}_minus_pred": round(v[f"played_d{d}"] - v["pred"], 4) for d in range(4) if f"played_d{d}" in v},
                           **{f"played_d{d}_minus_d0": round(v[f"played_d{d}"] - v["played_d0"], 4) for d in range(1, 4) if f"played_d{d}" in v}}
out["mc_lookahead_reference"] = {"file": "benchmarks/results/m5c2-mc-lookahead-20261214.json", "summary": mcs}
json.dump(out, open(os.path.join(R, "m5c2-runtime-20261214.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", os.path.join(R, "m5c2-runtime-20261214.json"))
