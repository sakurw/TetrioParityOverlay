"""Summary of table queries: python table_report.py <states.bin> <query.tsv ...>"""
import sys

import numpy as np

import summ

top = summ.tops(sys.argv[1])
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
st = np.fromfile(sys.argv[1], D)
pc = np.array([bin(i).count("1") for i in range(128)])
start = pc[st["bag"]] == 1
out = {}
for f in sys.argv[2:]:
    r = np.array([[float(v) for v in l.split("\t")] for l in open(f)])
    res = {"states": int(len(r) / 5)}
    for n in range(1, 6):
        x = r[r[:, 1] == n]
        i = x[:, 0].astype(int)
        res[f"P{n}"] = {"table_hit": round(float((x[:, 4] > 0).mean()), 4), "lo_ge_0.995": round(float((x[:, 2] >= 0.995).mean()), 4),
                        "lo_ge_0.98": round(float((x[:, 2] >= 0.98).mean()), 4),
                        "lo_ge_0.995_top_0_5": round(float((x[:, 2] >= 0.995)[top[i] <= 5].mean()), 4), "lo_ge_0.995_top_6_9": round(float((x[:, 2] >= 0.995)[(top[i] >= 6) & (top[i] <= 9)].mean()), 4),
                        "lo_ge_0.995_top_10_plus": round(float((x[:, 2] >= 0.995)[top[i] >= 10].mean()), 4),
                        "lo_ge_0.995_at_bag_start": round(float((x[:, 2] >= 0.995)[start[i]].mean()), 4)}
    res["ms_mean"] = round(float(r[:, 3].mean()), 2)
    res["ms_p95"] = round(float(np.percentile(r[:, 3], 95)), 2)
    res["ms_max"] = round(float(r[:, 3].max()), 2)
    g = r[r[:, 5] > 0]
    one = g[g[:, 2] >= 1 - 1e-9]
    res["replay"] = {"values": int(len(g)), "games": int(g[:, 5].sum()), "wins": int(g[:, 6].sum()), "illegal": int(g[:, 8].sum()), "lost_proofs": int(g[:, 9].sum()),
                     "value_one_values": int(len(one)), "value_one_losses": int(one[:, 7].sum()),
                     "mean_lo": round(float(g[:, 2].mean()), 4) if len(g) else None, "mean_win_share": round(float((g[:, 6] / g[:, 5]).mean()), 4) if len(g) else None}
    out[f.replace("\\", "/").split("/")[-1]] = res
if __name__ == "__main__":
    import json
    print(json.dumps(out, indent=1))
