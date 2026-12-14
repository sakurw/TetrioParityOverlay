"""Contraction of the 1-ply backup: response to a uniform shift of the leaf values. 2026-12-14.
Usage: SPLIT=profile NO_REPLAY_CHECK=1 python fvi_diag2.py <layers dir> <out.json>"""
import json, os, sys
LAYERS, OUTJ = sys.argv[1], sys.argv[2]
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fvi_diag_common.py"), encoding="utf-8").read(), "fvi_diag_common.py", "exec"))
out = {}
for label, idx in (("train", TRAIN_U[:5000]), ("replay", TEST_R)):
    ex = EX[idx]
    row = {"exact_mean": [round(v, 5) for v in ex.mean(0).tolist()], "nonzero_display_pct": [round(v, 1) for v in (100 * (disp(ex) >= 1).float().mean(0)).tolist()]}
    for delta in (-0.003,):
        for depth in (1, 2, 3):
            v = search_value(idx, depth, lambda i: (EX[i] + delta).clamp(0, 1))
            row[f"gain_depth{depth}"] = [round(x, 4) for x in ((v - ex).mean(0) / delta).tolist()]
    # per layer only: shift one layer n, see response of the same layer (within-layer gain) at depth 1
    for n in range(MAXN):
        def leaf(i, n=n):
            e = EX[i]; e[:, n] = (e[:, n] - 0.003).clamp(0, 1); return e
        v = search_value(idx, 1, leaf)
        row.setdefault("gain_depth1_own_layer_only", []).append(round(((v - ex)[:, n].mean() / -0.003).item(), 4))
    out[label] = row
    print(label, json.dumps(row), flush=True)
json.dump(out, open(OUTJ, "w"), indent=1)
