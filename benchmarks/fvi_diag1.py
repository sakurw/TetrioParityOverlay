"""FVI vs supervised diagnostics on existing models (no training). 2026-12-14.
Usage: SPLIT=profile NO_REPLAY_CHECK=1 python fvi_diag1.py <layers dir> <out.json>"""
import json, os, sys
LAYERS, OUTJ = sys.argv[1], sys.argv[2]
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fvi_diag_common.py"), encoding="utf-8").read(), "fvi_diag_common.py", "exec"))
N = 20000
sets = {"train": TRAIN_U[:N], "test": TEST_U[:N], "replay": TEST_R}
out = {}
def load(name):
    m = MLP(1024, 4).to(dev); m.load_state_dict(torch.load(os.path.join(LAYERS, MODELS_DIR, name))); m.eval(); return m
def r(x): return [round(v, 5) for v in x.tolist()]
for name in ("w1024_d4_s100000_seed0.pt", "fvi_s100000_sync2000_seed0.pt", "fvi_s100000_sync2000_seed1.pt"):
    m = load(name); leaf = lambda i: net_value([m], i)
    for label, idx in sets.items():
        ex = EX[idx]
        row = {"exact_mean": r(ex.mean(0))}
        prev = None
        for depth in (0, 1, 2, 3):
            v = search_value(idx, depth, leaf)
            e = v - ex
            row[f"d{depth}_bias"] = r(e.mean(0)); row[f"d{depth}_mae"] = r(e.abs().mean(0))
            if depth == 0:
                e0 = e
            if depth == 1:
                row["bellman_resid_mae"] = r((v - prev).abs().mean(0)); row["bellman_resid_bias"] = r((v - prev).mean(0))
            if depth == 3:  # how much of the depth-0 error survives 3 backups, and its correlation
                row["corr_e0_e3"] = r(torch.stack([torch.corrcoef(torch.stack([e0[:, n], e[:, n]]))[0, 1] for n in range(MAXN)]))
            prev = v
        if label != "replay":  # depth-0 error by height bucket and by share of test-shape children
            s_, H_, hold_ = split(idx)
            row["d0_P1_bias_mae_by_H"] = {f"{lo}-{hi}": [round(e0[(H_ >= lo) & (H_ <= hi), 0].mean().item(), 5), round(e0[(H_ >= lo) & (H_ <= hi), 0].abs().mean().item(), 5)] for lo, hi in ((0, 4), (5, 9), (10, 14), (15, 19))}
            rr, pp, cc, sp = expand(idx)
            cs = cc // (HT * NH)
            istest = TEST_SHAPE[cs].float()
            frac = torch.zeros(len(idx), device=dev).scatter_add_(0, rr, istest) / torch.zeros(len(idx), device=dev).scatter_add_(0, rr, torch.ones_like(istest)).clamp(min=1)
            row["child_test_frac_mean"] = round(frac.mean().item(), 4)
            # error of the net at children (what the FVI target reads): train-shape vs test-shape children
            sub = torch.randperm(len(cc), device=dev)[:200000]
            ce = net_value([m], cc[sub]) - EX[cc[sub]]
            t = istest[sub] > 0
            row["child_err_trainshape_bias_mae_P1"] = [round(ce[~t, 0].mean().item(), 5), round(ce[~t, 0].abs().mean().item(), 5)]
            row["child_err_testshape_bias_mae_P1"] = [round(ce[t, 0].mean().item(), 5), round(ce[t, 0].abs().mean().item(), 5)]
            row["child_exact_mean_P1"] = round(EX[cc[sub]][:, 0].mean().item(), 5)
        out[f"{name}/{label}"] = row
        print(name, label, json.dumps(row), flush=True)
        json.dump(out, open(OUTJ, "w"), indent=1)
print("peak GPU MiB", torch.cuda.max_memory_allocated() // 2**20)
