"""Error of shown values (search over the visible queue) on fixed undecided states against many games of a strong fixed player, and a
guard that stops a training run when that error grows.
Usage: <venv python> m6_guard.py score <truth.pt> <net.pt> ...
       <venv python> m6_guard.py watch <tag> <truth.pt> <baseline net.pt> [--every 30] [--from 60] [--max-gap 0.02] [--slack 1.03]
         writes results/m2/m6/<tag>/guard.jsonl; creates <tag>/STOP when, from minute --from on, rmse P_5 or P_4 > slack x baseline or |gap| > max-gap.
truth.pt: dict rows, hold, g0, win (current + 5 next), wins {n: [states, games]}, player, seed."""
import json
import os
import shutil
import sys
import time

import torch

import m6_common as C
import m6_fast
import m6_evals as M

a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
torch.cuda.set_per_process_memory_fraction(1.4 / 16)
torch.set_num_threads(1)
T = torch.load(a[1] if a[0] == "score" else a[2], map_location=C.dev)
R, H, G, W = T["rows"], T["hold"], T["g0"], T["win"]
S = len(R)
PL = None


def values(path, n, spec="24:5"):
    global PL
    if PL is None:
        PL = M.Player(path)
    ck = torch.load(path, map_location=C.dev)
    net, prox = C.load_net(path), C.Net(**ck["pcfg"]).to(C.dev).eval()
    prox.load_state_dict(ck["proxy"])
    PL.fast = {id(m): m6_fast.Frozen(C, m) for m in (net, prox)}
    b, af = G, []
    for k in range(6):
        b = C.bag_after(b, W[:, k])
        af.append(b)
    af = torch.stack(af, 1)
    return torch.cat([C.pick_spec(net, R[i], H[i], torch.full((len(i),), n, device=C.dev), W[i], af[i], spec, inner=prox)[2]
                      for i in torch.arange(S, device=C.dev).split(256)]).float()


def score(path):
    out = {}
    low = M.lowest_column(R)
    for n in (4, 5):
        y = T["wins"][n].to(C.dev)
        m, nz, v = y.mean(1), y.var(1) / y.shape[1], values(path, n)
        e = v - m
        f = lambda q: round(max((e[q].square().mean() - nz[q].mean()).item(), 0) ** 0.5, 4)  # noqa: E731
        al = torch.ones_like(low, dtype=torch.bool)
        out[f"P{n}"] = {"gap": round(e.mean().item(), 4), "rmse": f(al), "mae": round(e.abs().mean().item(), 4), "rmse_10+": f(low >= 10), "rmse_6-9": f(low < 10)}
    return out


if a[0] == "score":
    for p in a[2:]:
        print("/".join(p.replace("\\", "/").split("/")[-2:]), json.dumps(score(p)), flush=True)
else:
    D = os.path.join(C.M6, a[1])
    base = score(a[3])

    def emit(r):
        with open(os.path.join(D, "guard.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    emit({"baseline": base})
    nxt = opt("--every", 30.0)
    while not os.path.exists(os.path.join(D, "STOP")) and not os.path.exists(os.path.join(D, "final.pt")):
        time.sleep(20)
        try:
            with open(os.path.join(D, "log.jsonl")) as f:
                m = json.loads(f.readlines()[-1])["min"]
        except (OSError, ValueError, IndexError):
            continue
        if m < nxt or not os.path.exists(os.path.join(D, "ckpt.pt")):
            continue
        nxt = m + opt("--every", 30.0)
        p = os.path.join(D, f"guard-m{int(m):04d}.pt")
        shutil.copy(os.path.join(D, "ckpt.pt"), p)
        r = score(p)
        bad = [k for k in r if r[k]["rmse"] > opt("--slack", 1.03) * base[k]["rmse"] or abs(r[k]["gap"]) > opt("--max-gap", 0.02)]
        emit({"min": m, **r, "failed": bad})
        if bad and m >= opt("--from", 60.0):
            open(os.path.join(D, "STOP"), "w").close()
            emit({"min": m, "stopped_by_guard": bad})
