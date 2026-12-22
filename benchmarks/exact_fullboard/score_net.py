"""Error of value nets and of the players they drive against the exact values.

    python score_net.py <truth.npz | fixture.json> <out.json> name=kind:path ... [--episodes N] [--no-play] [--policies d0,b8d1,g0] [--gb G]
kind: old   net without next pieces (m5c2 / m5f / b8d1 family): greedy root value (d0), b8d1 and b64d3 root values
      q     m5e plain net with next pieces                     m6   checkpoint of m6_gpu_fvi.py (any architecture)
            both: greedy root value (g0) and one full backup of the 8 best moves (g1)
Predicted value = value of the best move at the root for each layer n. Played = share of random games in which the player
reaches n T-spins (rule of the player: greedy for g0 / d0, the search for the others), minus the exact value = regret.
Only values with hi - lo <= 1e-4 count as exact. Groups: population = uniform sample of replay states with height >= 10,
tall = states with little room. For values that are only bounded, `below_lo` counts predictions under the proven lower bound.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import m6_common as C  # noqa: E402

args = sys.argv[1:]


def flag(k, d):
    if k in args:
        i = args.index(k)
        v = args[i + 1]
        del args[i:i + 2]
        return float(v)
    return d


ONLY = None
if "--policies" in args:                                # e.g. --policies d0,b8d1,g0
    i = args.index("--policies")
    ONLY = args[i + 1].split(",")
    del args[i:i + 2]
EPIS, GB = int(flag("--episodes", 64)), flag("--gb", 1.2)
PLAY = "--no-play" not in args
args = [a for a in args if a != "--no-play"]
dev = C.dev
C.CHUNK = 16384                                            # keeps every net inside the small GPU budget
torch.cuda.set_per_process_memory_fraction(GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)


def load(path):
    if path.endswith(".json"):
        d = json.load(open(path))["states"]
        return {k: np.array([s[k] for s in d]) for k in d[0]}
    return dict(np.load(path))


D = load(args[0])
rows = torch.from_numpy(D["rows"].astype(np.int16)).to(dev)
hold = torch.from_numpy(D["hold"].astype(np.int64)).to(dev)
win = torch.from_numpy(D["w"].astype(np.int64)).to(dev)
bagend = torch.from_numpy(D["bag"].astype(np.int64)).to(dev)
S = len(rows)
# bag set after each visible piece, backwards from the set after the 6th: a full set (127) means the bag was just emptied
af = torch.empty(S, 6, dtype=torch.long, device=dev)
af[:, 5] = bagend
for i in range(5, 0, -1):
    g = torch.where(af[:, i] == 127, 0, af[:, i])
    af[:, i - 1] = g | (1 << win[:, i])
g0 = torch.where(af[:, 0] == 127, 0, af[:, 0]) | (1 << win[:, 0])
chk = g0
for i in range(6):
    chk = C.bag_after(chk, win[:, i])
    assert bool((chk == af[:, i]).all())
lo, hi = D["lo"].astype(float), D["hi"].astype(float)
exact = hi - lo <= 1e-4
V = (lo + hi) / 2
GROUP = {"population": D["population"].astype(bool), "tall": D["tall"].astype(bool)}


def summarize(pred):
    out = {}
    for g, m in GROUP.items():
        r = {}
        for n in range(5):
            e = m & exact[:, n]
            if e.sum() == 0:
                continue
            d = pred[e, n] - V[e, n]
            v = V[e, n]
            q = {"exact": int(e.sum()), "V": round(v.mean(), 4), "pred": round(pred[e, n].mean(), 4), "bias": round(d.mean(), 4), "mae": round(np.abs(d).mean(), 4),
                 "off_by_0.005": round((np.abs(d) > 0.005).mean(), 4), "off_by_0.05": round((np.abs(d) > 0.05).mean(), 4), "max": round(np.abs(d).max(), 4)}
            for name, k in (("V=0", v < 1e-4), ("0<V<1", (v >= 1e-4) & (v <= 1 - 1e-4)), ("V=1", v > 1 - 1e-4)):
                if k.sum():
                    q[name] = {"count": int(k.sum()), "bias": round(d[k].mean(), 4), "mae": round(np.abs(d[k]).mean(), 4)}
            o = m & ~exact[:, n]
            q["open"] = int(o.sum())
            q["below_lo"] = int((pred[o, n] < lo[o, n] - 0.005).sum())
            q["above_hi"] = int((pred[o, n] > hi[o, n] + 0.005).sum())
            r[f"P{n + 1}"] = q
        out[g] = r
    return out


def evaluate(pick, block):
    pred, played = np.zeros((S, 5)), None
    for n in range(5):
        for a in torch.arange(S, device=dev).split(512):
            need = torch.full((len(a),), n + 1, device=dev)
            pred[a.cpu().numpy(), n] = pick(rows[a], hold[a], need, win[a], af[a])[2].float().cpu().numpy()
    res = {"value": summarize(pred)}
    if PLAY:
        played = np.full((S, 5), np.nan)
        for n in range(5):
            s = torch.nonzero(torch.from_numpy(exact[:, n]).to(dev)).squeeze(1)
            ep = s.repeat_interleave(EPIS)
            seq, aft = C.make_sequences(g0[ep], win[ep], 208, 77 + n)
            ok = C.play(pick, rows[ep], hold[ep], torch.full((len(ep),), n + 1, device=dev), seq, aft, 200, block)[0]
            played[s.cpu().numpy(), n] = ok.double().view(-1, EPIS).mean(1).cpu().numpy()
        res["play"] = {}
        for g, m in GROUP.items():
            r = {}
            for n in range(5):
                e = m & exact[:, n]
                if e.sum():
                    d = played[e, n] - V[e, n]
                    se = np.sqrt((played[e, n] * (1 - played[e, n]) / max(EPIS - 1, 1)).sum()) / e.sum()
                    r[f"P{n + 1}"] = {"V": round(V[e, n].mean(), 4), "played": round(played[e, n].mean(), 4), "regret": round(-d.mean(), 4), "se": round(float(se), 4),
                                      "pred_minus_played": round((pred[e, n] - played[e, n]).mean(), 4)}
            res["play"][g] = r
    return res


out = json.load(open(args[1])) if os.path.exists(args[1]) else {}
for a in args[2:]:
    name, spec = a.split("=", 1)
    kind, path = spec.split(":", 1)
    if kind == "old":
        net = C.OldNet(path)
        pol = {"d0": (0, 1), "b8d1": (1, 8), "b64d3": (3, 64)}
        pol = {k: (lambda r, h, n, s, f, d=d, b=b: C.pick_beam(net, r, h, n, s, f, d, b)) for k, (d, b) in pol.items()}
    else:
        if kind == "q":
            net = C.Net().to(dev)
            net.load_m5e(path)
            net.eval()
        else:
            net = C.load_net(path)
        pol = {f"g{int(k > 0)}": (lambda r, h, n, s, f, k=k: C.pick_greedy(net, r, h, n, s, f, k)) for k in (0, 8)}
    for k, p in pol.items():
        if ONLY and k not in ONLY:
            continue
        out[f"{name}/{k}"] = evaluate(p, 512 if k == "b64d3" else 1024)
        json.dump(out, open(args[1], "w"), indent=1, default=float)
        v = out[f"{name}/{k}"]["value"]
        print(f"{name}/{k}", {g: {n: (float(q["mae"]), float(q["bias"])) for n, q in r.items()} for g, r in v.items()}, flush=True)
        if PLAY:
            print("   played regret", {g: {n: float(q["regret"]) for n, q in r.items()} for g, r in out[f"{name}/{k}"]["play"].items()}, flush=True)
