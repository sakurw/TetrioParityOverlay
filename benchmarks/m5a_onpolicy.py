"""M5a, state distribution: fitted value iteration on states collected by self-play walks from replay
boards, instead of uniform states (research doc §10.9). Pilot B7 iid world; exact values only evaluate.

Usage: <venv python> m5a_onpolicy.py <layers dir (export-layers iid)> <out.json> [--steps N] [--eps E]

Walkers start at replay-board states of train shapes. Each step every walker draws a random piece and
takes the move (placement / hold, as in the 1-ply backup) with the best P_1 of the frozen network, or a
random move with probability eps; a walker with no move (dead end) restarts at a replay state. Visited
states fill a ring buffer that training samples from; targets are the same 1-ply backup as m5a_fvi.py.
Reported: accuracy on test replay states and on uniform test states, and how many distinct shapes the
buffer holds (the diversity that §10.7 found decisive).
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


STEPS, EPS = opt_arg("--steps", 100_000), opt_arg("--eps", 0.2)
TAG = f"onpolicy_s{STEPS}_eps{EPS}"
LAYERS, OUTJ = args[0], args[1]
sys.argv = ["display_accuracy.py", LAYERS, OUTJ + ".unused", "none"]
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy.py"), encoding="utf-8").read(), "display_accuracy.py", "exec"))

# replay-board start states of train shapes (both hold values)
okt = (rs >= 0) & ~test_shape_np[np.maximum(rs, 0)]
START = torch.from_numpy((rs[okt] * HT + rep["H"][okt].astype(np.int64)) * NH + rep["hold"][okt].astype(np.int64)).to(dev)
print("start states", len(START), flush=True)
WALKERS, BUF = 8192, 4_000_000
gw = torch.Generator(device=dev); gw.manual_seed(11)
walk = START[torch.randint(0, len(START), (WALKERS,), device=dev, generator=gw)]
buf = walk.repeat(BUF // WALKERS + 1)[:BUF].clone()
ptr = 0


@torch.no_grad()
def advance(target, eps):
    global walk, ptr
    r, p, c, spin = expand(walk)
    drawn = torch.randint(0, 7, (len(walk),), device=dev, generator=gw)
    sel = p == drawn[r]
    r, c, spin = r[sel], c[sel], spin[sel]
    v = net_value([target], c)[:, 0]
    v = torch.where(spin, torch.ones_like(v), v)  # a T-spin completes P_1
    noise = torch.rand(len(v), device=dev, generator=gw)
    explore = torch.rand(len(walk), device=dev, generator=gw) < eps
    score_ = torch.where(explore[r], noise, v + 1e-6 * noise)
    best = torch.full((len(walk),), -1.0, device=dev).scatter_reduce(0, r, score_, "amax", include_self=True)
    is_best = score_ == best[r]
    pick = torch.full((len(walk),), -1, dtype=torch.long, device=dev)
    pick.scatter_reduce_(0, r[is_best], c[is_best], "amax", include_self=True)
    dead = pick < 0
    restart = START[torch.randint(0, len(START), (int(dead.sum()),), device=dev, generator=gw)]
    pick[dead] = restart
    walk = pick
    n = len(walk)
    end = ptr + n
    if end <= BUF:
        buf[ptr:end] = walk
    else:
        buf[ptr:] = walk[:BUF - ptr]; buf[:end - BUF] = walk[BUF - ptr:]
    ptr = end % BUF
    return dead.float().mean().item()


result = json.load(open(OUTJ)) if os.path.exists(OUTJ) else {}
log = []
torch.manual_seed(0)
model = MLP(1024, 4).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
gt = torch.Generator(device=dev); gt.manual_seed(100)
target = copy.deepcopy(model).eval()
t0 = time.time()
for _ in range(BUF // WALKERS):  # fill the buffer with walks of the initial network
    advance(target, 1.0)
for s in range(STEPS + 1):
    if s % 2000 == 0:
        target.load_state_dict(model.state_dict())
    dead_rate = advance(target, EPS)
    if s % 10_000 == 0:
        model.eval()
        row = {"step": s, "minutes": round((time.time() - t0) / 60, 1), "walker_dead_rate": round(dead_rate, 4),
               "buffer_distinct_shapes": int(torch.unique(buf // (HT * NH)).numel()),
               "buffer_test_shape_pct": round(100 * TEST_SHAPE[buf // (HT * NH)].float().mean().item(), 1)}
        for label, idx in (("replay", TEST_R), ("uniform", TEST_U[:50_000])):
            sc = score(net_value([model], idx), EX[idx])
            row[f"{label}_P1_mismatch_nz"] = sc["P1"]["display_mismatch_pct_true_ge_0.01"]
            row[f"{label}_P1_mae"] = sc["P1"]["mean_abs_err"]
        log.append(row); print(json.dumps(row), flush=True)
        model.train()
    if s == STEPS:
        break
    lr = 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / STEPS)) + 1e-6
    for pg in opt.param_groups:
        pg["lr"] = lr
    b = buf[torch.randint(0, BUF, (4096,), device=dev, generator=gt)]
    b = b[~TEST_SHAPE[b // (HT * NH)]]  # never train on test shapes
    with torch.no_grad():
        y = search_value(b, 1, lambda i: net_value([target], i))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(b).float()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
model.eval()
torch.save(model.state_dict(), os.path.join(LAYERS, "models", f"{TAG}.pt"))
final = {}
for label, idx in (("test_uniform", TEST_U[:20_000]), ("test_replay", TEST_R)):
    for depth in (0, 2, 3):
        final[f"{label}/depth{depth}"] = score(search_value(idx, depth, lambda i: net_value([model], i)), EX[idx])
        x = final[f"{label}/depth{depth}"]["P1"]
        print(label, depth, x["display_mismatch_pct_true_ge_0.01"], x["mean_abs_err"], flush=True)
result[TAG] = {"steps": STEPS, "eps": EPS, "walkers": WALKERS, "buffer": BUF, "log": log, "final": final,
               "minutes": round((time.time() - t0) / 60, 1)}
json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
print("done", flush=True)
