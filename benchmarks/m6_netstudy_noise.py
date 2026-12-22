"""How much of the fit error is noise of the labels themselves? Uses the test states with both y1 (labels) and y2 (one step deeper).
share = slope of (student - y1) on (y2 - y1): > 0 means the student misses y1 in the direction of the better value, i.e. it averages out label error.
Usage: <venv python> m6_netstudy_noise.py <model>[+<model>] ...  -> noise.jsonl"""
import json
import os
import sys

import torch

names, sys.argv = sys.argv[1:], ["x", "none", "--gb", "1.0"]
import m6_netstudy_train as X  # noqa: E402

N = X.N
T = X.load_test()
for name in names:
    nets = [X.load_model(n) for n in name.split("+")]
    r = {"model": name}
    for g, t in T.items():
        n = len(t["y2"])
        d = {k: v[:n] for k, v in t["x"].items()}
        y1, y2 = X.lab(t["y1"])[:n], X.lab(t["y2"])
        ps = [X.predict(m, d)[1] for m in nets]
        p = sum(ps) / len(ps)
        x = X.to_dev(d)
        cr = N.critical(x[1], x[3], x[4])
        h = (((d["rows"].cuda().int()[:, :, None] >> X.C.BITS) & 1) * X.C.YS[None, :, None]).amax(1).amax(1)
        for k, v in (("all", cr | ~cr), ("crit", cr), ("quiet", ~cr), ("quiet_top0-9", ~cr & (h <= 9)), ("quiet_top10-15", ~cr & (h > 9) & (h <= 15)), ("quiet_top16-20", ~cr & (h > 15))):
            a, b, q = p[v], y1[v], y2[v]
            e, f = a - b, q - b
            r[f"{g}_{k}"] = {"share_states": round(v.float().mean().item(), 4), "mae_y1": round(e.abs().mean().item(), 5), "mae_y2": round((a - q).abs().mean().item(), 5), "y2_y1": round(f.abs().mean().item(), 5),
                             "mse_y1": round(e.square().mean().item() * 1e4, 3), "mse_y2": round((a - q).square().mean().item() * 1e4, 3), "mse_y2_y1": round(f.square().mean().item() * 1e4, 3),
                             "slope": round(((e * f).mean() / f.square().mean()).item(), 3), "bias_y2": round((a - q).mean().item(), 5)}
            if len(ps) > 1:
                r[f"{g}_{k}"]["between_models"] = round((ps[0] - ps[1])[v].abs().mean().item(), 5)
    print(json.dumps(r), flush=True)
    open(os.path.join(X.OUT, "noise.jsonl"), "a").write(json.dumps(r) + "\n")
