"""M5a on the 7-bag world (B4, bag 127 x hold 8): fitted value iteration without exact labels
(research doc §10.8). Same method as m5a_fvi.py, on the definitions of display_accuracy_bag.py.

Usage: <venv python> m5a_fvi_bag.py <layers dir (export-layers bag)> <out.json> [--steps N] [--sync K] [--seed S]
"""
import copy
import json
import math
import os
import sys
import time

args = sys.argv[1:]


def opt_arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


STEPS, SYNC, SEED = opt_arg("--steps", 200_000), opt_arg("--sync", 2000), opt_arg("--seed", 0)
TAG = f"fvi_s{STEPS}_sync{SYNC}_seed{SEED}"
LAYERS, OUTJ = args[0], args[1]
sys.argv = ["display_accuracy_bag.py", LAYERS, OUTJ + ".unused"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy_bag.py"), encoding="utf-8").read()
exec(compile(src[:src.index("for depth in (1, 2):")], "display_accuracy_bag.py", "exec"))

result = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
log = []


def probe(model, step, t0):
    idx = TEST_U[:20_000]
    pred = net_value([model], idx)
    sc = score(pred, EX(idx))
    backup = search_value(idx, 1, lambda i: net_value([model], i))
    row = {"step": step, "minutes": round((time.time() - t0) / 60, 1),
           "P1_mismatch_nz": sc["P1"]["display_mismatch_pct_true_ge_0.01"], "P1_mae": sc["P1"]["mean_abs_err"],
           "P2_mismatch_nz": sc["P2"]["display_mismatch_pct_true_ge_0.01"], "P2_mae": sc["P2"]["mean_abs_err"],
           "bellman_residual_P1": round((pred[:, 0] - backup[:, 0]).abs().mean().item(), 5)}
    log.append(row)
    print(json.dumps(row), flush=True)


path = os.path.join(LAYERS, "models", f"{TAG}.pt")
torch.manual_seed(SEED)
model = MLP(1024, 4).to(dev)
t0 = time.time()
if os.path.exists(path):
    model.load_state_dict(torch.load(path)); model.eval()
else:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    gt = torch.Generator(device=dev); gt.manual_seed(100 + SEED)
    target = copy.deepcopy(model).eval()
    for s in range(STEPS):
        if s % SYNC == 0:
            target.load_state_dict(model.state_dict())
        if s % 10_000 == 0:
            model.eval(); probe(model, s, t0); model.train()
        lr = 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / STEPS)) + 1e-6
        for pg in opt.param_groups:
            pg["lr"] = lr
        b = sample_states(train_shapes, 4096, gt)
        with torch.no_grad():
            y = search_value(b, 1, lambda i: net_value([target], i))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b).float()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    probe(model, STEPS, t0)
    torch.save(model.state_dict(), path)

final = {"train_shapes_depth0": score(net_value([model], TRAIN_U), EX(TRAIN_U))}
for label, idx in (("test_uniform", TEST_U[:20_000]), ("test_replay", TEST_R[:5000])):
    for depth in (0, 1, 2):
        pred = search_value(idx, depth, lambda i: net_value([model], i))
        final[f"{label}/depth{depth}"] = score(pred, EX(idx))
        x = final[f"{label}/depth{depth}"]
        print(label, depth, json.dumps([x["P1"], x["P2"]]), flush=True)
result[TAG] = {"steps": STEPS, "sync": SYNC, "seed": SEED, "train_minutes": round((time.time() - t0) / 60, 1), "log": log, "final": final}
json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
print("done", flush=True)
