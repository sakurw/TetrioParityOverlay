"""Impact of the SRS+ I-kick correction (docs/RULES_CHECK_20261214.md) on M5c v2 net values.

Usage: <venv python> ikick_fix_value_impact.py <EdgeVerify.exe> <out.json> [--pool N] [--real N] [--seed S] [--threads T]
                                              [--model PATH] [--chunk C]

States: N random m5b pool roots (benchmarks/results/m2/m5b-pool-1000000-root.npy) and N real boards from
boards_full.jsonl (rows only; legal for the rules: <= 20 rows, no full row; distinct), hold uniform 0..7 (7 = empty),
bag uniform 1..127 (as the m5c2 calibration). Each state is expanded twice with `EdgeVerify fullboard-expand`
(FastReach, BagValue full-hold rules): Core I table (default) and corrected I table (EDGEVERIFY_IKICK_FIX=1).
1-ply backup from the net (identical to m5c2 `backup`): for each drawn p in the bag (prob 1 / |bag|), max over the
children of p of P_n(child) (non-spin) or P_{n-1}(child) (T-spin child, P_0 = 1); no child -> 0.
Reports per group: states whose child set changed, mean/max |backup change| for P1..P5, 2-decimal display flips.
The net itself (P_n of the root) does not depend on the move generator, only the backup does.
Replay data contains usernames: only rows are read; nothing from the replay is saved except counts.
"""
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

args = sys.argv[1:]


def opt_arg(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


EXE, OUTJ = args[0], args[1]
NPOOL, NREAL, SEED, THREADS, CHUNK = opt_arg("--pool", 16000), opt_arg("--real", 4000), opt_arg("--seed", 20261214), opt_arg("--threads", 6), opt_arg("--chunk", 2000)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
MODEL = opt_arg("--model", os.path.join(M2, "m5c2-models", "A_m5c2_final_seed0.pt"))
TMPD = opt_arg("--tmp", os.path.join(M2, "ikick-tmp"))
os.makedirs(TMPD, exist_ok=True)
MAXN, HOLD_EMPTY = 5, 7
torch.set_num_threads(THREADS)
dev = torch.device("cuda")
t0 = time.time()


def log(*a):
    print(f"[{(time.time() - t0) / 60:6.1f}m]", *a, flush=True)


REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
assert REC.itemsize == 83 and CH.itemsize == 88


def run_expand(recs, fixed):
    tin, tout = os.path.join(TMPD, f"ik-in-{os.getpid()}.bin"), os.path.join(TMPD, f"ik-out-{os.getpid()}-{int(fixed)}.bin")
    recs.tofile(tin)
    env = dict(os.environ)
    env.pop("EDGEVERIFY_IKICK_FIX", None)
    if fixed:
        env["EDGEVERIFY_IKICK_FIX"] = "1"
    subprocess.run([EXE, "fullboard-expand", tin, tout, str(THREADS)], check=True, capture_output=True, env=env)
    data = np.fromfile(tout, np.uint8)
    head = np.frombuffer(data[:16].tobytes(), "<i4")
    assert data[:4].tobytes() == b"FBX1" and head[1] == 1 and head[2] == len(recs) and head[3] == 88
    cnt = np.zeros(len(recs), np.int64)
    hdr = np.zeros(len(recs), np.int64)
    pos = 16
    for k in range(len(recs)):
        i_, c_ = struct.unpack_from("<ii", data, pos)
        assert i_ == k
        cnt[k], hdr[k] = c_, pos
        pos += 8 + 88 * c_
    assert pos == len(data)
    keep = np.ones(len(data), bool)
    keep[:16] = False
    keep[hdr[:, None] + np.arange(8)] = False
    ch = data[keep].view(CH).reshape(-1)
    assert len(ch) == cnt.sum() and (ch["rows"][:, 20:] == 0).all()
    os.remove(tout)
    return np.repeat(np.arange(len(recs)), cnt), ch


# ---------------- encoding A + model (identical to m5c2_fullboard_fvi.py) ----------------
BITS = torch.arange(10, device=dev)
YS = torch.arange(1, 21, device=dev)


def hold_bag(hold, bag):
    bits = ((bag[:, None] >> torch.arange(7, device=dev)) & 1).float()
    return torch.cat([nn.functional.one_hot(hold.long(), 8).float(), bits, bits.sum(1, keepdim=True) / 7], 1)


def feat_a(rows, hold, bag):
    occ = ((rows.int()[:, :, None] >> BITS) & 1)
    h = (occ * YS[None, :, None]).amax(1)
    holes = h - occ.sum(1)
    mn = h.amin(1)
    ywin = mn[:, None] + torch.arange(-1, 8, device=dev)[None, :]
    win = torch.gather(occ, 1, ywin.clamp(0, 19)[:, :, None].expand(-1, -1, 10)).float()
    win = torch.where((ywin < 0)[:, :, None], torch.ones_like(win), torch.where((ywin > 19)[:, :, None], torch.zeros_like(win), win))
    hf = h.float()
    return torch.cat([hf / 20, (hf[:, 1:] - hf[:, :-1]) / 10, holes.float() / 20, win.flatten(1),
                      nn.functional.one_hot(mn.clamp(0, 19).long(), 20).float(), hold_bag(hold, bag)], 1)


class MLP(nn.Module):
    def __init__(self, d, width=1024, depth=4):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, MAXN))
        self.net = nn.Sequential(*layers)

    def forward(self, rows, hold, bag):
        return self.net(feat_a(rows, hold, bag))


@torch.no_grad()
def net_value(model, rows, hold, bag):
    out = torch.empty(len(rows), MAXN, device=dev)
    for k in range(0, len(rows), 65536):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out[k:k + 65536] = torch.sigmoid(model(rows[k:k + 65536], hold[k:k + 65536], bag[k:k + 65536]).float())
    return out


@torch.no_grad()
def backup_from_children(model, bag, owner, ch):
    """bag: [S] int64 numpy; owner/ch: expand output. Returns [S, MAXN] numpy (same formula as m5c2 backup)."""
    S = len(bag)
    rows = torch.from_numpy(ch["rows"][:, :20].astype(np.int16)).to(dev)
    v = net_value(model, rows, torch.from_numpy(ch["hold"].astype(np.int64)).to(dev), torch.from_numpy(ch["bag"].astype(np.int64)).to(dev))
    spin = torch.from_numpy(ch["kind"] != 0).to(dev)
    full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
    cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
    key = torch.from_numpy(owner * 7 + ch["drawn"].astype(np.int64)).to(dev)
    best = torch.zeros(S * 7, MAXN, device=dev)
    best.scatter_reduce_(0, key[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
    g = torch.from_numpy(bag).to(dev)
    pop = torch.zeros(S, device=dev)
    prob = torch.zeros(S, 7, device=dev)
    for q in range(7):
        pop += ((g >> q) & 1).float()
    for q in range(7):
        prob[:, q] = ((g >> q) & 1).float() / pop
    return (best.view(S, 7, MAXN) * prob[:, :, None]).sum(1).cpu().numpy()


def child_keys(owner, ch):
    """Per state: set of hashed child keys (drawn, action, placed, kind, maxy, hold, bag, rows)."""
    b = np.ascontiguousarray(ch).view(np.uint8).reshape(len(ch), 88)
    h = np.zeros(len(ch), np.uint64)
    w = b.view(np.uint64)  # 11 words
    with np.errstate(over="ignore"):
        for j in range(w.shape[1]):
            h = (h ^ w[:, j]) * np.uint64(0x9E3779B97F4A7C15)
            h ^= h >> np.uint64(31)
    return h


def real_boards(rng, n):
    seen, out = set(), []
    with open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8") as f:
        for line in f:
            rows = json.loads(line)["rows"]
            if len(rows) > 20 or any(r == 0x3FF for r in rows):
                continue
            t = tuple(rows)
            if t in seen:
                continue
            seen.add(t)
            out.append(t)
    pick = rng.choice(len(out), min(n, len(out)), replace=False)
    arr = np.zeros((len(pick), 20), np.uint16)
    for k, i in enumerate(pick):
        arr[k, :len(out[i])] = out[i]
    return arr, len(out)


def main():
    sd = torch.load(MODEL, map_location=dev)
    model = MLP(sd["net.0.weight"].shape[1]).to(dev)
    model.load_state_dict(sd)
    model.eval()
    rng = np.random.default_rng(SEED)
    root = np.load(os.path.join(M2, "m5b-pool-1000000-root.npy"))
    pool = root[np.sort(rng.choice(len(root), NPOOL, replace=False))].astype(np.uint16)
    real, nreal_all = real_boards(rng, NREAL)
    log(f"pool states={len(pool)} real states={len(real)} (distinct legal real boards={nreal_all})")
    result = {"config": {"model": os.path.relpath(MODEL, ROOT).replace("\\", "/"), "pool": NPOOL, "real": NREAL, "seed": SEED,
                         "hold": "uniform 0..7", "bag": "uniform 1..127", "generator": "fullboard-expand (FastReach), Core I table vs EDGEVERIFY_IKICK_FIX=1",
                         "backup": "m5c2 backup formula (max over children per drawn piece, bag-uniform expectation, dead end 0)",
                         "distinct_legal_real_boards": nreal_all}, "groups": {}}
    for name, boards in (("pool", pool), ("real", real)):
        S = len(boards)
        recs = np.zeros(S, REC)
        recs["rows"][:, :20] = boards
        recs["hold"] = rng.integers(0, 8, S)
        recs["bag"] = rng.integers(1, 128, S)
        bo_all, bn_all, changed_all, nch_o, nch_n, diffc = [], [], [], 0, 0, 0
        ichanged = 0
        for k in range(0, S, CHUNK):
            r = recs[k:k + CHUNK]
            oo, co = run_expand(r, False)
            on, cn = run_expand(r, True)
            nch_o += len(co); nch_n += len(cn)
            ho, hn = child_keys(oo, co), child_keys(on, cn)
            changed = np.zeros(len(r), bool)
            eo = np.concatenate([[0], np.cumsum(np.bincount(oo, minlength=len(r)))])
            en = np.concatenate([[0], np.cumsum(np.bincount(on, minlength=len(r)))])
            for s in range(len(r)):
                a, b = ho[eo[s]:eo[s + 1]], hn[en[s]:en[s + 1]]
                if len(a) != len(b) or not np.array_equal(np.sort(a), np.sort(b)):
                    changed[s] = True
                    diffc += len(np.setxor1d(a, b))
            # sanity: only children placing I (directly or from hold) may differ
            so, sn = set(ho[co["placed"] != 0].tolist()), set(hn[cn["placed"] != 0].tolist())
            assert so == sn, "non-I children differ"
            bo_all.append(backup_from_children(model, r["bag"].astype(np.int64), oo, co))
            bn_all.append(backup_from_children(model, r["bag"].astype(np.int64), on, cn))
            changed_all.append(changed)
            log(name, f"{min(k + CHUNK, S)}/{S}", "changed so far", int(np.concatenate(changed_all).sum()))
        bo, bn, changed = np.concatenate(bo_all), np.concatenate(bn_all), np.concatenate(changed_all)
        d = bn - bo
        disp_o = np.round(bo * 100).astype(int)  # 2-decimal display (half-to-even as numpy, same for both)
        disp_n = np.round(bn * 100).astype(int)
        flips = disp_o != disp_n
        g = {"states": S, "children_core": int(nch_o), "children_fixed": int(nch_n), "states_child_set_changed": int(changed.sum()),
             "child_records_in_symmetric_difference": int(diffc),
             "states_backup_changed_any_n": int((np.abs(d) > 0).any(1).sum()),
             "per_n": {}}
        for n in range(MAXN):
            g["per_n"][f"P{n + 1}"] = {"backup_core_mean": round(float(bo[:, n].mean()), 6), "backup_fixed_mean": round(float(bn[:, n].mean()), 6),
                                        "mean_change": float(d[:, n].mean()), "mean_abs_change": float(np.abs(d[:, n]).mean()),
                                        "max_abs_change": float(np.abs(d[:, n]).max()), "states_increased": int((d[:, n] > 0).sum()),
                                        "states_decreased": int((d[:, n] < 0).sum()), "display_2dp_flips": int(flips[:, n].sum()),
                                        "mean_abs_change_on_changed_states": float(np.abs(d[changed, n]).mean()) if changed.any() else 0.0}
        g["display_2dp_flips_any_n"] = int(flips.any(1).sum())
        result["groups"][name] = g
        log(name, json.dumps(g))
    result["seconds"] = round(time.time() - t0, 1)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
    log("wrote", OUTJ)


if __name__ == "__main__":
    main()
