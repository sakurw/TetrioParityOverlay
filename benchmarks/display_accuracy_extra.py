"""Extra measurements of research doc §10.7 that were first run inline (kept here to reproduce them).

Usage: <venv python> display_accuracy_extra.py <layers dir (export-layers iid)> <out.json> [search_more] [few_shapes] [latency]
  search_more  depth 1..3 search with mlp_l, mlp_xl, mlp_l_ens4 (models cached by display_accuracy.py train)
  few_shapes   train 1024 x 4 on bump <= 4 shapes only (21,830) and compare with the all-B7 model
  latency      single-root search time (one state per call), depth 1..3
Results are merged into <out.json> under search_more / few_shapes_test / single_root_latency_ms.
"""
import json
import os
import sys
import time

LAYERS, OUTJ = sys.argv[1], sys.argv[2]
parts = sys.argv[3:] or ["search_more", "few_shapes", "latency"]
sys.argv = ["display_accuracy.py", LAYERS, OUTJ + ".unused", "none"]
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy.py"), encoding="utf-8").read(), "display_accuracy.py", "exec"))
result = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
result_models = result.get("models", {})

if "search_more" in parts:
    res = {}
    for name in ("mlp_l", "mlp_xl", "mlp_l_ens4"):
        nets = load_or_train(name)
        for label, idx in (("test_uniform", TEST_U[:20000]), ("test_replay", TEST_R)):
            for depth in ((1, 2, 3) if name == "mlp_l_ens4" else (1, 2)):
                torch.cuda.synchronize(); t = time.time()
                pred = search_value(idx, depth, lambda i: net_value(nets, i))
                torch.cuda.synchronize()
                sc = score(pred, EX[idx]); sc["us_per_state"] = round(1e6 * (time.time() - t) / len(idx), 1)
                res[f"{name}/{label}/depth{depth}"] = sc
                print(name, label, depth, sc["us_per_state"], json.dumps([sc["P1"], sc["P2"], sc["P3"]]), flush=True)
    result["search_more"] = res

if "few_shapes" in parts:
    small = BUMP <= 4
    tr4 = torch.nonzero(~TEST_SHAPE & small).squeeze(1)
    te4 = torch.nonzero(TEST_SHAPE & small).squeeze(1)
    all_train = train_shapes
    train_shapes = tr4  # train_one samples from this global
    path = os.path.join(LAYERS, MODELS_DIR, "b4only_w1024_d4_s100000_seed0.pt")
    if os.path.exists(path):
        m = MLP(1024, 4).to(dev); m.load_state_dict(torch.load(path)); m.eval()
    else:
        m = train_one(1024, 4, 100_000, 0); torch.save(m.state_dict(), path)
    train_shapes = all_train
    full = load_or_train("mlp_l")
    gq = torch.Generator(device=dev); gq.manual_seed(9)
    idx = sample_states(te4, 20000, gq)
    tr_idx = sample_states(tr4, 20000, gq)
    res = {"train_shapes_bump_le_4": int(len(tr4))}
    for label, nets in (("trained_on_bump_le_4_only", [m]), ("trained_on_all_B7", full)):
        r = {"train_shapes_depth0": score(net_value(nets, tr_idx), EX[tr_idx])}
        for depth in (0, 1, 2):
            r[f"test_bump_le_4/depth{depth}"] = score(search_value(idx, depth, lambda i: net_value(nets, i)), EX[idx])
            x = r[f"test_bump_le_4/depth{depth}"]["P1"]
            print(label, depth, x["display_mismatch_pct_true_ge_0.01"], x["mean_abs_err"], flush=True)
        res[label] = r
    result["few_shapes_test"] = res

if "latency" in parts:
    res = {}
    for name in ("mlp_l", "mlp_l_ens4"):
        nets = load_or_train(name)
        for depth in (1, 2, 3):
            roots = TEST_R[:40]
            search_value(roots[:1], depth, lambda i: net_value(nets, i))  # warm-up
            ts = []
            for k in range(len(roots)):
                torch.cuda.synchronize(); t = time.perf_counter()
                search_value(roots[k:k + 1], depth, lambda i: net_value(nets, i))
                torch.cuda.synchronize(); ts.append(1000 * (time.perf_counter() - t))
            ts.sort()
            res[f"{name}/depth{depth}"] = {"ms_median": round(ts[len(ts) // 2], 2), "ms_max": round(ts[-1], 2)}
            print(name, depth, res[f"{name}/depth{depth}"], flush=True)
    result["single_root_latency_ms"] = res

json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
print("done", flush=True)
