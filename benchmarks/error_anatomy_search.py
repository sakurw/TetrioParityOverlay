"""Error anatomy: search values of several nets as inputs of a correction at the root (GPU, no games).
For all start positions of the training games and as many later undecided positions, and for the 1,500 test states (P_n, n = spins left):
24:5 of run9, run10 and avg (mean of the weights of run9, run10, run11), avg on the mirror image, avg 64:5, and avg 24:5 for every
possible next unseen piece after the best move (by7, nan = not in the bag).     error_anatomy_search.py -> search.npz"""
import os
import time

import numpy as np

import error_anatomy as E
import error_anatomy_fit as F

C, M, pl = E.setup()
torch, dev = C.torch, C.dev
NET = {"run9": ("run9/final.pt", None), "run10": ("run10/final.pt", None), "avg": ("exact/avgA-9-10-11.pt", "exact/avgA-proxy.pt")}


def use(name):
    big, small = NET[name]
    ck = torch.load(os.path.join(E.X, big), map_location=dev, weights_only=False)
    n = C.load_net(os.path.join(E.X, big))
    if small:
        cs = torch.load(os.path.join(E.X, small), map_location=dev, weights_only=False)
        cfg, sd = (cs["pcfg"], cs["proxy"]) if "proxy" in cs else (cs["cfg"], cs["ema"])
    else:
        cfg, sd = ck["pcfg"], ck["proxy"]
    x = C.Net(**cfg).to(dev).eval()
    x.load_state_dict(sd)
    pl.fast = {id(m): M.m6_fast.Frozen(C, m) for m in (n, x)}
    return n, x


@torch.no_grad()
def by7(net, small, r, h, g, w, need):
    out = torch.full((len(r), 7), float("nan"), device=dev)
    for i in torch.arange(len(r), device=dev).split(1024):
        E.stopped()
        af = E.bags(C, g[i], w[i])
        b, c, v = C.pick_spec(net, r[i], h[i], need[i], w[i], af, "24:5", inner=small, load=8000)
        can = ((af[:, 5][:, None] >> C.AR7) & 1).bool()
        nd = need[i] - (c[2][b.clamp(min=0)] != 0).long()
        z = torch.full((len(i), 7), float("nan"), device=dev)
        z[can] = 0.0                                              # dead end
        z[can & (nd <= 0)[:, None]] = 1.0
        s, p = torch.nonzero(can & ((b >= 0) & (nd > 0))[:, None], as_tuple=True)
        if len(s):
            j = b[s]
            z[s, p] = E.search(C, net, small, c[0][j], c[1][j], af[s, 0], torch.cat([w[i][s, 1:], p[:, None]], 1), "24:5", nd[s]).float()
        out[i] = z
    return out


def main():
    T = E.test_states()
    z = F.load("train-1", feat=False)
    first = np.nonzero(z["t"] == 0)[0]
    later = np.nonzero((z["t"] > 0) & (z["v"] > .02) & (z["v"] < .985))[0]
    i = np.concatenate([first, np.random.default_rng(3).choice(later, 25000, replace=False)])
    # g0: a bag set that gives g1 after the current piece
    cur = z["sq"][i, 0].astype(int)
    g1 = z["g1"][i].astype(int)
    g0 = np.where(g1 == 127, 1 << cur, g1 | (1 << cur))
    A = {"rows": np.concatenate([z["rows"][i], T["rows"]]), "hold": np.concatenate([z["hold"][i], T["hold"]]).astype(np.int64), "g0": np.concatenate([g0, T["g0"]]).astype(np.int64),
         "win": np.concatenate([z["sq"][i, :6].astype(np.int64), T["win"]]), "need": np.concatenate([z["need"][i], np.full(1500, 5)]).astype(np.int64)}
    r, h, g, w, need = (torch.from_numpy(A[k]).to(dev) for k in ("rows", "hold", "g0", "win", "need"))
    assert (C.bag_after(g, w[:, 0])[:len(i)].cpu().numpy() == g1).all()
    mr, mh, mg, mw = C.mirror(r, h, g, w[:, :5])
    mw = torch.cat([mw, C.MIRP[w[:, 5:]]], 1)
    path = os.path.join(E.D, "search.npz")
    out = dict(np.load(path)) if os.path.exists(path) else {"index": i}
    for name in ("run9", "run10", "avg"):
        net, small = use(name)
        for key, f in ((name, lambda: E.search(C, net, small, r, h, g, w, "24:5", need, 512)),) + (() if name != "avg" else (
                ("avg_mirror", lambda: E.search(C, net, small, mr, mh, mg, mw, "24:5", need, 512)), ("avg_64", lambda: E.search(C, net, small, r, h, g, w, "64:5", need, 256)),
                ("avg_by7", lambda: by7(net, small, r, h, g, w, need)))):
            if key in out:
                continue
            t = time.time()
            out[key] = f().float().cpu().numpy()
            np.savez(path[:-4] + ".tmp.npz", **out)
            os.replace(path[:-4] + ".tmp.npz", path)
            print(time.strftime("%H:%M"), key, len(r), f"{time.time() - t:.0f}s mean {np.nanmean(out[key]):.4f} peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
