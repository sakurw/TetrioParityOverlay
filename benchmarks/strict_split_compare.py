"""Strict-split re-measurement (research doc §10.11), after the review of §10.7–10.9.

Usage: SPLIT=profile <venv python> strict_split_compare.py <layers dir (export-layers iid)> <out.json>

Test shapes are split by height profile (a profile and its mirror on the same side), so a test shape
never shares its surface with a training shape. Supervised (exact labels) and fitted value iteration
(no labels) are trained with the same budget (100k steps, 1024 x 4) and 2 seeds each, and scored on the
same states: 20k uniform test states and the distinct replay-board test states; depth 0..3; all P_n.
"""
import copy
import json
import math
import os
import sys
import time

LAYERS, OUTJ = sys.argv[1], sys.argv[2]
assert os.environ.get("SPLIT") == "profile"
sys.argv = ["display_accuracy.py", LAYERS, OUTJ + ".unused", "none"]
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy.py"), encoding="utf-8").read(), "display_accuracy.py", "exec"))

STEPS = 100_000
os.makedirs(os.path.join(LAYERS, MODELS_DIR), exist_ok=True)


def train_fvi(seed):
    path = os.path.join(LAYERS, MODELS_DIR, f"fvi_s{STEPS}_sync2000_seed{seed}.pt")
    torch.manual_seed(seed)
    model = MLP(1024, 4).to(dev)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path)); model.eval(); return model
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    gt = torch.Generator(device=dev); gt.manual_seed(100 + seed)
    target = copy.deepcopy(model).eval()
    for s in range(STEPS):
        if s % 2000 == 0:
            target.load_state_dict(model.state_dict())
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
    torch.save(model.state_dict(), path)
    return model


def train_sup(seed):
    path = os.path.join(LAYERS, MODELS_DIR, f"w1024_d4_s{STEPS}_seed{seed}.pt")
    if os.path.exists(path):
        m = MLP(1024, 4).to(dev); m.load_state_dict(torch.load(path)); m.eval(); return m
    m = train_one(1024, 4, STEPS, seed)
    torch.save(m.state_dict(), path)
    return m


res = {"split": "profile", "test_shapes": int(test_shape_np.sum()), "replay_states": int(len(TEST_R)),
       "replay_shapes": int(REPLAY_BOARDS), "uniform_states": 20_000, "steps": STEPS, "runs": {}}
U = TEST_U[:20_000]
TR = TRAIN_U[:20_000]
for kind_, fn in (("supervised", train_sup), ("fvi", train_fvi)):
    for seed in (0, 1):
        t0 = time.time()
        m = fn(seed)
        row = {"minutes": round((time.time() - t0) / 60, 1), "train_shapes/depth0": score(net_value([m], TR), EX[TR])}
        for label, idx in (("uniform", U), ("replay", TEST_R)):
            for depth in (0, 1, 2, 3):
                row[f"{label}/depth{depth}"] = score(search_value(idx, depth, lambda i: net_value([m], i)), EX[idx])
        res["runs"][f"{kind_}_seed{seed}"] = row
        print(kind_, seed, json.dumps({k: [row[k]["P1"]["display_mismatch_pct_true_ge_0.01"], row[k]["P1"]["mean_abs_err"],
                                           row[k]["P2"]["display_mismatch_pct_true_ge_0.01"]] for k in row if k != "minutes"}), flush=True)
        json.dump(res, open(OUTJ, "w", encoding="utf-8"), indent=1)
print("done", flush=True)
