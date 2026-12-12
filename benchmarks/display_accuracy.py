"""Display accuracy of a learned value function, and what improves it (research doc §10.7).

Usage: <venv python> display_accuracy.py <layers dir (EdgeVerify export-layers, iid)> <out.json> [stage ...]

World: pilot B7, i.i.d. pieces, hold T-or-not; every state's exact P_1..P_5 and the transition graph
are loaded on the GPU. Shapes are split 80/20 with the same hash as learn_value_gpu.py; models train
on train shapes only (targets sampled straight from the exact layers) and are evaluated on test shapes.

Stages (default: all):
  noise     how display mismatch grows with an error of a given size (to set the accuracy target)
  train     trains the models below (cached under <layers dir>/models)
  errors    where the error of the best model sits (H, bump, true value, train vs test shapes)
  search    the model evaluated through 1 and 2 plies of exact expectimax over the graph
            (chance over the 7 pieces, max over placements, T-spins step n down), and through
            the same plies with exact leaves as a check (must equal the exact values)
Metric: share of values whose 2-decimal display differs from the exact value (all / exact >= 0.01),
mean and max absolute error, per n; on uniform test states and on replay-board states.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.backends.cuda.matmul.allow_tf32 = True
dev = torch.device("cuda")
D = sys.argv[1]
OUT = sys.argv[2]
stages = sys.argv[3:] or ["noise", "train", "errors", "search"]
meta = json.load(open(os.path.join(D, "meta.json")))
S, HT, NH, MAXN, TI, CEIL = meta["shapes"], meta["heights"], meta["nh"], meta["max_n"], meta["t_index"], meta["ceiling"]
SIZE = meta["size"]
assert meta["mode"] == "iid" and NH == 2

t0 = time.time()
layers = torch.from_numpy(np.fromfile(os.path.join(D, "layers.f32"), np.float32).reshape(MAXN, SIZE)).to(dev)
EX = layers.T.contiguous()  # SIZE x MAXN, exact P_1..P_5 per state
del layers
offsets = torch.from_numpy(np.fromfile(os.path.join(D, "offsets.i32"), np.int32).astype(np.int64)).to(dev)
nxt = torch.from_numpy(np.fromfile(os.path.join(D, "next.i32"), np.int32).astype(np.int64)).to(dev)
dh = torch.from_numpy(np.fromfile(os.path.join(D, "dh.i8"), np.int8).astype(np.int64)).to(dev)
maxy = torch.from_numpy(np.fromfile(os.path.join(D, "maxy.i8"), np.int8).astype(np.int64)).to(dev)
kind = torch.from_numpy(np.fromfile(os.path.join(D, "kind.u8"), np.uint8).astype(np.int64)).to(dev)
sdt = np.dtype([("h", "i1", 10), ("roof", "<i2"), ("bump", "i1")])
shp = np.fromfile(os.path.join(D, "shapes.bin"), sdt)
Hh = torch.from_numpy(shp["h"].astype(np.int64)).to(dev)
ROOF = torch.from_numpy(shp["roof"].astype(np.int64)).to(dev)
BUMP = torch.from_numpy(shp["bump"].astype(np.int64)).to(dev)
shape_key = (shp["h"].astype(np.int64) * (31 ** np.arange(10))).sum(1) + shp["roof"].astype(np.int64) * 7919
test_shape_np = (shape_key * 2654435761 % 1000) < 200
SPLIT = os.environ.get("SPLIT", "shape")
MODELS_DIR = "models" if SPLIT == "shape" else f"models_{SPLIT}"
if SPLIT == "profile":  # strict: split by the height profile, a profile and its mirror on the same side
    prof = shp["h"].astype(np.int64)
    canon = np.minimum((prof * (31 ** np.arange(10))).sum(1), (prof[:, ::-1] * (31 ** np.arange(10))).sum(1))
    test_shape_np = (canon * 2654435761 % 1000) < 200
TEST_SHAPE = torch.from_numpy(test_shape_np).to(dev)
print(f"loaded {time.time() - t0:.0f}s shapes={S} transitions={len(nxt)}", flush=True)

result = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save():
    json.dump(result, open(OUT, "w", encoding="utf-8"), indent=1)


def split(i):
    s = i // (HT * NH)
    r = i % (HT * NH)
    return s, r // NH, r % NH


def disp(a):
    return torch.floor(a * 100 + 0.5)


def score(pred, true):
    res = {"values": int(len(true))}
    err = (pred - true).abs()
    for n in range(MAXN):
        mis = disp(pred[:, n]) != disp(true[:, n])
        nz = disp(true[:, n]) >= 1
        res[f"P{n + 1}"] = {
            "display_mismatch_pct": round(100 * mis.float().mean().item(), 2),
            "display_mismatch_pct_true_ge_0.01": round(100 * mis[nz].float().mean().item(), 2) if nz.any() else None,
            "mean_abs_err": round(err[:, n].mean().item(), 5),
            "max_abs_err": round(err[:, n].max().item(), 4),
        }
    return res


# ---------- evaluation sets ----------
g = torch.Generator(device=dev); g.manual_seed(7)
test_shapes = torch.nonzero(TEST_SHAPE).squeeze(1)
train_shapes = torch.nonzero(~TEST_SHAPE).squeeze(1)


def sample_states(shapes, n, gen):
    s = shapes[torch.randint(0, len(shapes), (n,), device=dev, generator=gen)]
    h = torch.randint(0, HT, (n,), device=dev, generator=gen)
    hold = torch.randint(0, NH, (n,), device=dev, generator=gen)
    return (s * HT + h) * NH + hold


TEST_U = sample_states(test_shapes, 400_000, g)
TRAIN_U = sample_states(train_shapes, 400_000, g)
# replay-board states of test shapes (from the export-values file next to the layers dir)
rdt = np.dtype([("h", "i1", 10), ("roof", "<i2"), ("H", "i1"), ("hold", "i1"), ("bump", "i1"),
                ("bag", "<i2"), ("flag", "i1"), ("p", "<f4", 5)])
vals = np.fromfile(os.path.join(os.path.dirname(D.rstrip("\\/")), "values-iid-30m.bin"), rdt)
rep = vals[vals["flag"] == 1]

def exact_keys(h, roof):  # shape_key above has ~200 collisions; this one is exact
    return [a.tobytes() + int(b).to_bytes(2, "little") for a, b in zip(h.astype(np.int8), roof)]


key_to_s = {k: i for i, k in enumerate(exact_keys(shp["h"], shp["roof"]))}
rs = np.array([key_to_s.get(k, -1) for k in exact_keys(rep["h"], rep["roof"])])
ok = (rs >= 0) & test_shape_np[np.maximum(rs, 0)]
TEST_R = torch.unique(torch.from_numpy((rs[ok] * HT + rep["H"][ok].astype(np.int64)) * NH + rep["hold"][ok].astype(np.int64)).to(dev))  # distinct states
_ri = torch.from_numpy((rs[ok] * HT + rep["H"][ok].astype(np.int64)) * NH + rep["hold"][ok].astype(np.int64)).to(dev)
if not os.environ.get("NO_REPLAY_CHECK"):  # set for layers built from another graph (pilot5): replay values differ there
    assert torch.allclose(EX[_ri], torch.from_numpy(rep["p"][ok]).to(dev), atol=1e-4), "replay records do not match the layers"
REPLAY_BOARDS = len(np.unique(rs[ok]))
print(f"split={SPLIT} test shapes={int(test_shape_np.sum())} test uniform={len(TEST_U)} replay states={len(TEST_R)} replay shapes={REPLAY_BOARDS}", flush=True)


# ---------- noise -> display mismatch ----------
if "noise" in stages:
    true = EX[TEST_U]
    rows = []
    gn = torch.Generator(device=dev); gn.manual_seed(3)
    for sigma in (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02):
        pred = (true + sigma * torch.randn(true.shape, device=dev, generator=gn)).clamp(0, 1)
        sc = score(pred, true)
        rows.append({"sigma": sigma, "mean_abs_err_P1": sc["P1"]["mean_abs_err"],
                     "P1": [sc["P1"]["display_mismatch_pct"], sc["P1"]["display_mismatch_pct_true_ge_0.01"]],
                     "P2": [sc["P2"]["display_mismatch_pct"], sc["P2"]["display_mismatch_pct_true_ge_0.01"]]})
        print("noise", json.dumps(rows[-1]), flush=True)
    result["noise_to_display_mismatch"] = rows
    save()


# ---------- models ----------
def features(i):
    s, H, hold = split(i)
    h = Hh[s].float()
    rb = ((ROOF[s][:, None] >> torch.arange(10, device=dev)) & 1).float()
    return torch.cat([h / 10, (h[:, 1:] - h[:, :-1]) / 5, rb, nn.functional.one_hot(H, HT).float(),
                      BUMP[s].float()[:, None] / 10, nn.functional.one_hot(hold, NH).float()], 1)


NF = features(torch.arange(2, device=dev)).shape[1]


class MLP(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        layers_, d = [], NF
        for _ in range(depth):
            layers_ += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers_.append(nn.Linear(d, MAXN))
        self.net = nn.Sequential(*layers_)

    def forward(self, i):
        return self.net(features(i))


MODELS = {  # name: (width, depth, steps, seeds)
    "mlp_l": (1024, 4, 100_000, [0]),
    "mlp_l_long": (1024, 4, 400_000, [0]),
    "mlp_xl": (2048, 6, 100_000, [0]),
    "mlp_l_ens4": (1024, 4, 100_000, [0, 1, 2, 3]),
}


def train_one(width, depth, steps, seed, batch=4096):
    torch.manual_seed(seed)
    model = MLP(width, depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    gt = torch.Generator(device=dev); gt.manual_seed(100 + seed)
    for s in range(steps):
        lr = 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-6
        for pg in opt.param_groups:
            pg["lr"] = lr
        b = sample_states(train_shapes, batch, gt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b).float()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, EX[b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return model


def load_or_train(name):
    width, depth, steps, seeds = MODELS[name]
    os.makedirs(os.path.join(D, MODELS_DIR), exist_ok=True)
    nets = []
    for seed in seeds:
        path = os.path.join(D, MODELS_DIR, f"w{width}_d{depth}_s{steps}_seed{seed}.pt")
        if os.path.exists(path):
            m = MLP(width, depth).to(dev); m.load_state_dict(torch.load(path)); m.eval()
        else:
            t1 = time.time()
            m = train_one(width, depth, steps, seed)
            torch.save(m.state_dict(), path)
            print(f"trained {path} {time.time() - t1:.0f}s", flush=True)
        nets.append(m)
    return nets


@torch.no_grad()
def net_value(nets, idx):
    out = torch.zeros(len(idx), MAXN, device=dev)
    for k in range(0, len(idx), 65536):
        part = idx[k:k + 65536]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + 65536] = sum(torch.sigmoid(m(part).float()) for m in nets) / len(nets)
    return out


if "train" in stages:
    tr = result.setdefault("models", {})
    for name in MODELS:
        nets = load_or_train(name)
        tr[name] = {"width": MODELS[name][0], "depth": MODELS[name][1], "steps": MODELS[name][2], "seeds": len(MODELS[name][3]),
                    "params": sum(p.numel() for p in nets[0].parameters()),
                    "train_shapes": score(net_value(nets, TRAIN_U), EX[TRAIN_U]),
                    "test_uniform": score(net_value(nets, TEST_U), EX[TEST_U]),
                    "test_replay": score(net_value(nets, TEST_R), EX[TEST_R])}
        r = tr[name]
        print(name, json.dumps({k: [r[k]["P1"]["display_mismatch_pct_true_ge_0.01"], r[k]["P1"]["mean_abs_err"],
                                    r[k]["P2"]["display_mismatch_pct_true_ge_0.01"], r[k]["P2"]["mean_abs_err"]]
                                for k in ("train_shapes", "test_uniform", "test_replay")}), flush=True)
        save()


def best_model():
    tr = result["models"]
    name = min(tr, key=lambda k: tr[k]["test_uniform"]["P1"]["mean_abs_err"])
    return name, load_or_train(name)


# ---------- error analysis ----------
if "errors" in stages:
    name, nets = best_model()
    pred = net_value(nets, TEST_U)
    true = EX[TEST_U]
    s, H, hold = split(TEST_U)
    err = (pred[:, 0] - true[:, 0]).abs()
    mis = disp(pred[:, 0]) != disp(true[:, 0])
    an = {"model": name}

    def bucket(label, keys, groups):
        rows = []
        for lo, hi in groups:
            sel = (keys >= lo) & (keys <= hi)
            if sel.any():
                rows.append({label: f"{lo}-{hi}", "share_pct": round(100 * sel.float().mean().item(), 1),
                             "P1_mean_abs_err": round(err[sel].mean().item(), 5),
                             "P1_display_mismatch_pct": round(100 * mis[sel].float().mean().item(), 1)})
        an[f"by_{label}"] = rows

    bucket("H", H, [(0, 4), (5, 9), (10, 14), (15, 17), (18, 19)])
    bucket("bump", BUMP[s], [(0, 2), (3, 4), (5, 5), (6, 6), (7, 7)])
    tv = disp(true[:, 0]).long()
    bucket("true_P1_x100", tv, [(0, 0), (1, 5), (6, 20), (21, 50), (51, 99), (100, 100)])
    big = torch.nonzero(err > 0.2).squeeze(1)
    an["P1_err_gt_0.2_pct"] = round(100 * len(big) / len(err), 3)
    an["P1_err_gt_0.05_pct"] = round(100 * (err > 0.05).float().mean().item(), 3)
    ex = []
    for k in big[:12].tolist():
        si, hi, ho = int(s[k]), int(H[k]), int(hold[k])
        ex.append({"heights": shp["h"][si].tolist(), "roof": int(shp["roof"][si]), "H": hi, "holdT": ho,
                   "true_P1": round(true[k, 0].item(), 4), "pred_P1": round(pred[k, 0].item(), 4)})
    an["large_error_examples"] = ex
    # share of the mismatch that is a single display step
    d = (disp(pred[:, 0]) - disp(true[:, 0])).abs()
    an["P1_mismatch_by_steps_pct_of_values"] = {"1": round(100 * (d == 1).float().mean().item(), 2),
                                                "2-5": round(100 * ((d >= 2) & (d <= 5)).float().mean().item(), 2),
                                                ">5": round(100 * (d > 5).float().mean().item(), 2)}
    result["error_analysis"] = an
    print("errors", json.dumps(an)[:3000], flush=True)
    save()


# ---------- search over the graph ----------
ONE = torch.ones(1, 1, device=dev)


def expand(idx):
    """All successor candidates of root states idx. Returns (root, piece, child state, spin) for
    candidates whose value is taken by max per (root, piece); dead ends simply have no candidate."""
    s, h, hold = split(idx)
    roots, pieces, childs, spins = [], [], [], []
    ar = torch.arange(len(idx), device=dev)

    def add(sel, p, hold_after, spins_only, label):
        rs = ar[sel]
        ss, hs = s[sel], h[sel]
        lo = offsets[ss * 7 + p]
        cnt = offsets[ss * 7 + p + 1] - lo
        rep_ = torch.repeat_interleave(torch.arange(len(rs), device=dev), cnt)
        start = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt)
        t = start + torch.arange(len(rep_), device=dev)
        hh = hs[rep_]
        nh = hh + dh[t]
        ok_ = (hh + maxy[t] < CEIL) & (nxt[t] >= 0) & (nh < HT)
        if spins_only:
            ok_ &= kind[t] != 0
        t, rep_, nh = t[ok_], rep_[ok_], nh[ok_]
        ha = hold_after if torch.is_tensor(hold_after) is False else hold_after[sel][rep_]
        roots.append(rs[rep_]); pieces.append(torch.full_like(t, label))
        childs.append((nxt[t] * HT + nh) * NH + ha); spins.append(kind[t] != 0)

    for p in range(7):
        allsel = torch.ones(len(idx), dtype=torch.bool, device=dev)
        if p != TI:
            add(allsel, p, hold, False, p)
            add(hold == 1, TI, 0, True, p)  # swap: play the held T as a spin, the drawn piece goes to hold (= not T)
        else:
            add(allsel, TI, hold, True, TI)
            sel = hold == 0  # hold the T: same board, hold = 1
            rs = ar[sel]
            roots.append(rs); pieces.append(torch.full_like(rs, TI)); childs.append((s[sel] * HT + h[sel]) * NH + 1)
            spins.append(torch.zeros_like(rs, dtype=torch.bool))
    return torch.cat(roots), torch.cat(pieces), torch.cat(childs), torch.cat(spins)


def search_value(idx, depth, leaf):
    """Expectimax value vector P_1..P_5 of states idx with `depth` chance plies, `leaf` at the bottom."""
    if depth == 0:
        return leaf(idx)
    out = torch.empty(len(idx), MAXN, device=dev)
    chunk = max(1, 200_000 // (30 ** (depth - 1)))
    for k in range(0, len(idx), chunk):
        part = idx[k:k + chunk]
        r, p, c, spin = expand(part)
        v = search_value(c, depth - 1, leaf)
        full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)  # P_0 .. P_5
        cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])  # need n: P_{n-1} after a spin
        best = torch.zeros(len(part) * 7, MAXN, device=dev)
        best.scatter_reduce_(0, (r * 7 + p)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
        out[k:k + chunk] = best.view(len(part), 7, MAXN).mean(1)
    return out


if "search" in stages:
    name, nets = best_model()
    sr = {"model": name}
    sets = {"test_uniform": TEST_U[:100_000], "test_replay": TEST_R}
    for depth in (1, 2):
        check = search_value(TEST_U[:20_000], depth, lambda i: EX[i])
        sr[f"exact_leaves_depth{depth}_max_abs_diff"] = round((check - EX[TEST_U[:20_000]]).abs().max().item(), 6)
        print(f"check depth {depth}", sr[f"exact_leaves_depth{depth}_max_abs_diff"], flush=True)
    for label, idx in sets.items():
        rows = {}
        for depth in (0, 1, 2):
            t1 = time.time()
            pred = search_value(idx, depth, lambda i: net_value(nets, i))
            rows[f"depth{depth}"] = score(pred, EX[idx])
            rows[f"depth{depth}"]["seconds"] = round(time.time() - t1, 1)
            x = rows[f"depth{depth}"]
            print(label, depth, json.dumps([x["P1"], x["P2"]]), flush=True)
        sr[label] = rows
    result["search"] = sr
    save()
print("done", flush=True)
