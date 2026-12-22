"""Collects the M6 logs into benchmarks/results/m6-gpu-fvi-20261222.json (run again at any time while training goes on).
Usage: <venv python> m6_report.py"""
import glob
import json
import os

here = os.path.dirname(os.path.abspath(__file__))
M6 = os.path.join(here, "results", "m2", "m6")


def lines(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.startswith("{")]


runs = {}
for d in sorted(glob.glob(os.path.join(M6, "run*", ""))):
    tag = os.path.basename(os.path.dirname(d))
    log = lines(os.path.join(d, "log.jsonl"))
    if not log:
        continue
    ex = lines(os.path.join(d, "starts.jsonl"))
    keep = ("min", "samples_M", "updates", "samples_s", "miss", "adj", "deep_gain", "beam_loss", "probe_res", "probe_abs", "starts", "mono", "y_mono")
    runs[tag] = {"config": json.load(open(os.path.join(d, "config.json"))) if os.path.exists(os.path.join(d, "config.json")) else None,
                 "evals": [r for r in log if "eval" in r], "validation": [r for r in log if "val" in r], "progress": [{k: r[k] for k in keep if k in r} for r in log if "starts" in r],
                 "exits": ex, "crashes_logged_by_supervisor": sum(e["exit_code"] != 0 for e in ex)}

out = {
    "task": "G3 M6: GPU self-play value learning for W(board, hold, bag, 5 visible pieces), P_1..P_5",
    "rules": "corrected I kicks; after storing into an empty hold the next piece must be placed",
    "runs": runs,
    "architecture_fits": lines(os.path.join(M6, "arch.jsonl")),
    "monotonicity_violations_before": {
        "states": 400000, "note": "share of states with P_n < P_n+1; share above 0.005; largest",
        "exact_backup_targets": {"states": 0.114, "over_0.005": 0.0036, "max": 0.323},
        "m5e": {"states": 0.025, "over_0.005": 0.0033, "mean": 0.0033, "max": 0.323},
        "m6_run1": {"states": 0.179, "over_0.005": 0.0062, "mean": 0.0009, "max": 0.495},
        "v2_m5c2": {"states": 0.043, "over_0.005": 0.0078, "mean": 0.0026, "max": 0.082}},
    "monotonicity_violations_after": "0 (outputs are products of conditional probabilities)",
    "same_net_search_test_pool_high": {
        "net": "run9 at training minute 34", "columns": "pred, played, SE",
        "greedy": {"P3": [0.7473, 0.7475, 0.0057], "P5": [0.4157, 0.4113, 0.0065]},
        "deep8": {"P3": [0.7533, 0.8088, 0.0071], "P5": [0.4303, 0.5588, 0.0103]},
        "old_net_greedy": {"P3": [0.7915, 0.6588, 0.0055], "P5": [0.5211, 0.32, 0.007]},
        "old_net_b8d1": {"P3": [0.7921, 0.8213, 0.0045], "P5": [0.5174, 0.5188, 0.0065]}},
    "baseline_old_b16d5_16_games": {
        "columns": "played P1..P5", "real": [0.9897, 0.9829, 0.9741, 0.9558, 0.9307],
        "pool_high": [0.9731, 0.9, 0.8644, 0.7944, 0.6738], "pool_easy": [0.99, 0.9581, 0.9094, 0.85, 0.8069]},
    "prefilter_miss": {"columns": "k per layer: kept, mean miss, miss on middle values",
                       "384x3 without T inputs": {"4": [6.7, 0.0053, 0.0114], "8": [11.2, 0.0028, 0.0057], "12": [15.0, 0.0012, 0.0021]},
                       "512x3 with T inputs": {"4": [7.1, 0.0006, 0.0025], "8": [11.6, 0.0002, 0.0008], "12": [15.4, 0.0001, 0.0004]}},
    "cpu_latency_ms_4_threads_net_only": {"50": {"p50": 4.4, "p95": 6.1}, "200": {"p50": 12.1, "p95": 17.2}, "1000": {"p50": 56.9, "p95": 79.2},
                                          "2000": {"p50": 119.9, "p95": 163.0}, "not_included": "move generation for the T inputs"},
}
for p in sorted(glob.glob(os.path.join(M6, "eval", "table*.json"))):
    out.setdefault("eval_tables", {})[os.path.basename(p)[:-5]] = json.load(open(p))
for p in sorted(glob.glob(os.path.join(M6, "exact", "score*.json"))):
    # P_3..P_5 of the exact fixtures v1 / v2 contain false values below 1 (solver bug): only P_1 and P_2 are kept
    out.setdefault("exact_scores_P1_P2", {})[os.path.basename(p)[:-5]] = {
        k: {g: {n: q for n, q in r.items() if n in ("P1", "P2")} for g, r in v["value"].items()} for k, v in json.load(open(p)).items()}
path = os.path.join(here, "results", "m6-gpu-fvi-20261222.json")
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(os.path.basename(path), {k: len(v["evals"]) for k, v in runs.items()})
