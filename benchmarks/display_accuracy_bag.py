"""Display accuracy on the 7-bag world (B4, bag remainder 127 x full hold 8), with and without
expectimax plies over the exact graph (research doc §10.7). Same method as display_accuracy.py.

Usage: <venv python> display_accuracy_bag.py <layers dir (EdgeVerify export-layers bag)> <out.json>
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
D, OUT = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(D, "meta.json")))
S, HT, NH, NB, MAXN, TI, CEIL, SIZE = (meta[k] for k in ("shapes", "heights", "nh", "bag_count", "max_n", "t_index", "ceiling", "size"))
assert meta["mode"] == "bag" and NH == 8 and NB == 127
HOLD_EMPTY = 7

t0 = time.time()
L = torch.from_numpy(np.fromfile(os.path.join(D, "layers.f32"), np.float32).reshape(MAXN, SIZE)).to(dev)


def EX(i):
    return L[:, i].T


def load(name, dt):
    return torch.from_numpy(np.fromfile(os.path.join(D, name), dt).astype(np.int64)).to(dev)


offsets, nxt, dh, maxy, kind = load("offsets.i32", np.int32), load("next.i32", np.int32), load("dh.i8", np.int8), load("maxy.i8", np.int8), load("kind.u8", np.uint8)
shp = np.fromfile(os.path.join(D, "shapes.bin"), np.dtype([("h", "i1", 10), ("roof", "<i2"), ("bump", "i1")]))
Hh = torch.from_numpy(shp["h"].astype(np.int64)).to(dev)
ROOF = torch.from_numpy(shp["roof"].astype(np.int64)).to(dev)
BUMP = torch.from_numpy(shp["bump"].astype(np.int64)).to(dev)
shape_key = (shp["h"].astype(np.int64) * (31 ** np.arange(10))).sum(1) + shp["roof"].astype(np.int64) * 7919
test_shape_np = (shape_key * 2654435761 % 1000) < 200
TEST_SHAPE = torch.from_numpy(test_shape_np).to(dev)
# bag tables (full mode): state b = remaining set - 1
PROB = torch.zeros(NB, 7, device=dev)
BNEXT = torch.full((NB, 7), -1, dtype=torch.long, device=dev)
for st in range(1, 128):
    cnt = bin(st).count("1")
    for p in range(7):
        if st >> p & 1:
            PROB[st - 1, p] = 1 / cnt
            rest = st & ~(1 << p)
            BNEXT[st - 1, p] = (rest if rest else 127) - 1
print(f"loaded {time.time() - t0:.0f}s", flush=True)
result = json.load(open(OUT)) if os.path.exists(OUT) else {}


def save():
    json.dump(result, open(OUT, "w", encoding="utf-8"), indent=1)


def split(i):
    b = i % NB
    r = i // NB
    hold = r % NH
    r = r // NH
    return r // HT, r % HT, hold, b


def make_idx(s, h, hold, b):
    return ((s * HT + h) * NH + hold) * NB + b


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


test_shapes = torch.nonzero(TEST_SHAPE).squeeze(1)
train_shapes = torch.nonzero(~TEST_SHAPE).squeeze(1)


def sample_states(shapes, n, gen):
    r = lambda hi: torch.randint(0, hi, (n,), device=dev, generator=gen)
    return make_idx(shapes[r(len(shapes))], r(HT), r(NH), r(NB))


g = torch.Generator(device=dev); g.manual_seed(7)
TEST_U = sample_states(test_shapes, 200_000, g)
TRAIN_U = sample_states(train_shapes, 200_000, g)
rdt = np.dtype([("h", "i1", 10), ("roof", "<i2"), ("H", "i1"), ("hold", "i1"), ("bump", "i1"), ("bag", "<i2"), ("flag", "i1"), ("p", "<f4", 5)])
vals = np.fromfile(os.path.join(os.path.dirname(D.rstrip("\\/")), "values-bag-30m.bin"), rdt)
rep = vals[vals["flag"] == 1]
ek = lambda h, roof: [a.tobytes() + int(b_).to_bytes(2, "little") for a, b_ in zip(h.astype(np.int8), roof)]
key_to_s = {k: i for i, k in enumerate(ek(shp["h"], shp["roof"]))}
rs = np.array([key_to_s.get(k, -1) for k in ek(rep["h"], rep["roof"])])
ok = (rs >= 0) & test_shape_np[np.maximum(rs, 0)]
TEST_R = make_idx(torch.from_numpy(rs[ok]).to(dev), torch.from_numpy(rep["H"][ok].astype(np.int64)).to(dev),
                  torch.from_numpy(rep["hold"][ok].astype(np.int64)).to(dev), torch.from_numpy(rep["bag"][ok].astype(np.int64) - 1).to(dev))
assert torch.allclose(EX(TEST_R), torch.from_numpy(rep["p"][ok][:, :MAXN]).to(dev), atol=1e-4), "replay records do not match"
print(f"test uniform={len(TEST_U)} replay={len(TEST_R)}", flush=True)


def features(i):
    s, H, hold, b = split(i)
    h = Hh[s].float()
    rb = ((ROOF[s][:, None] >> torch.arange(10, device=dev)) & 1).float()
    bits = (((b + 1)[:, None] >> torch.arange(7, device=dev)) & 1).float()
    return torch.cat([h / 10, (h[:, 1:] - h[:, :-1]) / 5, rb, nn.functional.one_hot(H, HT).float(),
                      BUMP[s].float()[:, None] / 10, nn.functional.one_hot(hold, NH).float(), bits, bits.sum(1, keepdim=True) / 7], 1)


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


def load_or_train(seed, width=1024, depth=4, steps=100_000, batch=4096):
    os.makedirs(os.path.join(D, "models"), exist_ok=True)
    path = os.path.join(D, "models", f"w{width}_d{depth}_s{steps}_seed{seed}.pt")
    model = MLP(width, depth).to(dev)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path)); model.eval(); return model
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    gt = torch.Generator(device=dev); gt.manual_seed(100 + seed)
    t1 = time.time()
    for s in range(steps):
        lr = 1e-3 * min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-6
        for pg in opt.param_groups:
            pg["lr"] = lr
        b = sample_states(train_shapes, batch, gt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b).float()
        loss = nn.functional.binary_cross_entropy_with_logits(logits, EX(b))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    torch.save(model.state_dict(), path)
    print(f"trained {path} {time.time() - t1:.0f}s", flush=True)
    return model


@torch.no_grad()
def net_value(nets, idx):
    out = torch.zeros(len(idx), MAXN, device=dev)
    for k in range(0, len(idx), 65536):
        part = idx[k:k + 65536]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + 65536] = sum(torch.sigmoid(m(part).float()) for m in nets) / len(nets)
    return out


def expand(idx):
    """Successor candidates; a candidate's value is maxed per (root, drawn piece), then weighted by the
    bag probability of the drawn piece. Rules follow EdgeVerify BagValue (full hold)."""
    s, h, hold, b = split(idx)
    ar = torch.arange(len(idx), device=dev)
    out = [[], [], [], []]  # root, drawn piece, child, spin

    def add(sel, play, hold_after, bn, label):
        rs = ar[sel]
        ss, hs, pl = s[sel], h[sel], play[sel]
        lo = offsets[ss * 7 + pl]
        cnt = offsets[ss * 7 + pl + 1] - lo
        rep_ = torch.repeat_interleave(torch.arange(len(rs), device=dev), cnt)
        t = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(len(rep_), device=dev)
        nh = hs[rep_] + dh[t]
        ok_ = (hs[rep_] + maxy[t] < CEIL) & (nxt[t] >= 0) & (nh < HT)
        ok_ &= (pl[rep_] != TI) | (kind[t] != 0)  # a T is only placed as a T-spin
        t, rep_, nh = t[ok_], rep_[ok_], nh[ok_]
        out[0].append(rs[rep_]); out[1].append(torch.full_like(t, label))
        out[2].append(make_idx(nxt[t], nh, hold_after[sel][rep_], bn[sel][rep_])); out[3].append(kind[t] != 0)

    for p in range(7):
        bn = BNEXT[b, p]
        can = bn >= 0
        pv = torch.full_like(s, p)
        add(can, pv, hold, bn, p)  # play the drawn piece
        empty = can & (hold == HOLD_EMPTY)
        rs = ar[empty]  # hold the drawn piece into an empty hold
        out[0].append(rs); out[1].append(torch.full_like(rs, p))
        out[2].append(make_idx(s[empty], h[empty], pv[empty], bn[empty])); out[3].append(torch.zeros_like(rs, dtype=torch.bool))
        swap = can & (hold != HOLD_EMPTY) & (hold != p)
        add(swap, hold, pv, bn, p)  # play the held piece, the drawn piece goes to hold
    return [torch.cat(x) for x in out]


def search_value(idx, depth, leaf):
    if depth == 0:
        return leaf(idx)
    out = torch.empty(len(idx), MAXN, device=dev)
    chunk = max(1, 100_000 // (60 ** (depth - 1)))
    for k in range(0, len(idx), chunk):
        part = idx[k:k + chunk]
        r, p, c, spin = expand(part)
        v = search_value(c, depth - 1, leaf)
        full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
        cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
        best = torch.zeros(len(part) * 7, MAXN, device=dev)
        best.scatter_reduce_(0, (r * 7 + p)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
        prob = PROB[part % NB]  # len x 7
        out[k:k + chunk] = (best.view(len(part), 7, MAXN) * prob[:, :, None]).sum(1)
    return out


for depth in (1, 2):
    idx = TEST_U[:5000]
    d = (search_value(idx, depth, EX) - EX(idx)).abs().max().item()
    result[f"exact_leaves_depth{depth}_max_abs_diff"] = round(d, 6)
    print("check", depth, d, flush=True)
    assert d < 1e-3, "search does not reproduce the exact values"

nets = [load_or_train(seed) for seed in range(4)]
for label, nn_ in (("mlp_l", nets[:1]), ("mlp_l_ens4", nets)):
    rows = {"train_shapes_depth0": score(net_value(nn_, TRAIN_U), EX(TRAIN_U))}
    for set_label, idx, depths in (("test_uniform", TEST_U[:20000], (0, 1, 2, 3)), ("test_replay", TEST_R, (0, 1, 2, 3))):
        for depth in depths:
            if depth == 3:
                idx = idx[:2000]
            torch.cuda.synchronize(); t1 = time.time()
            pred = search_value(idx, depth, lambda i: net_value(nn_, i))
            torch.cuda.synchronize()
            sc = score(pred, EX(idx)); sc["us_per_state"] = round(1e6 * (time.time() - t1) / len(idx), 1)
            rows[f"{set_label}/depth{depth}"] = sc
            print(label, set_label, depth, sc["us_per_state"], json.dumps([sc["P1"], sc["P2"]]), flush=True)
    result[label] = rows
    save()
print("done", flush=True)
