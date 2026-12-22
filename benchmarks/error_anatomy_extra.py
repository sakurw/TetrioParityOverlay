"""Error anatomy: what the nets themselves say about the 1,500 test states (no games).
For run9 and run10, P_5: search value 24:5, its best move, W = the net's own value of the board after that move, TW = mean over
the 7th piece of the best next move (one exact backup), spread over the 7th piece, spread over the 6th visible piece (24:5 with every
other legal last piece), gap to the best move with another board. Output extra.npz."""
import os
import sys
import time

import numpy as np

import error_anatomy as E

C, M, pl = E.setup()
torch, dev = C.torch, C.dev
S = {k: torch.from_numpy(v.astype(np.int16 if k == "rows" else np.int64)).to(dev) for k, v in E.test_states().items()}
N, need, out = len(S["rows"]), 5, {}


@torch.no_grad()
def reveal(net, r, h, sq, af):
    """Mean and sd over the piece at place 6 of the best value for current = sq[:, 1]. need-layer values [n, 5] each."""
    b = af[:, 5]
    s, p = torch.nonzero((b[:, None] >> C.AR7) & 1, as_tuple=True)
    q = torch.cat([sq[s, 1:6], p[:, None]], 1)
    o, cr, ch, kd, ln = C.children(r[s], h[s], q[:, 0])
    v = C.shift(C.child_values(net, o, cr, ch, af[s, 1], q[:, 1:6])[:, :5], kd, ln)
    m, c = C.rowmax(o, v, len(s)), C.POP[b][:, None]
    mean = torch.zeros(len(r), 5, device=dev).index_add_(0, s, m) / c
    return mean, (torch.zeros(len(r), 5, device=dev).index_add_(0, s, m ** 2) / c - mean ** 2).clamp(min=0).sqrt()


for name in ("run9", "run10"):
    t = time.time()
    net, small = E.use(C, M, pl, os.path.join(E.X, name, "final.pt"))
    res = {k: [] for k in ("v", "W", "TW", "sd7", "U", "second", "spin_now")}
    for i in torch.arange(N, device=dev).split(256):
        E.stopped()
        r, h, g, w = S["rows"][i], S["hold"][i], S["g0"][i], S["win"][i]
        af, nd = E.bags(C, g, w), torch.full((len(i),), need, device=dev)
        b, (cr, ch, kd), v = C.pick_spec(net, r, h, nd, w, af, "24:5", inner=small)
        j = b.clamp(min=0)
        k = need - (kd[j] != 0).long()
        o, cr1, ch1, kd1, ln1 = C.children(r, h, w[:, 0])
        cv = C.shift(C.child_values(net, o, cr1, ch1, af[:, 0], w[:, 1:6])[:, :5], kd1, ln1)[:, need - 1]
        U = torch.zeros(len(i), device=dev).scatter_reduce_(0, o, cv, "amax")
        other = (cr1 != cr[j][o]).any(1)
        sec = torch.zeros(len(i), device=dev).scatter_reduce_(0, o[other], cv[other], "amax")
        W = C.child_values(net, torch.arange(len(i), device=dev), cr[j], ch[j], af[:, 0], w[:, 1:6])
        mean, sd = reveal(net, cr[j], ch[j], w, af)
        at = lambda x: x.gather(1, k[:, None] - 1).squeeze(1) * (b >= 0)  # noqa: E731
        for a, x in zip(res, (v, at(W), at(mean), at(sd), U, sec, (kd[j] != 0).float())):
            res[a].append(x.float().cpu())
    out |= {f"{name}_{a}": torch.cat(x).numpy() for a, x in res.items()}
    # the 7th piece shown one by one: best move of 24:5, then a full 24:5 search for every piece the bag allows (nan = not in the bag)
    J = {a: [] for a in ("r", "h", "k", "w", "g", "s", "p")}
    sv = torch.full((N, 7), float("nan"), device=dev)
    for i in torch.arange(N, device=dev).split(256):
        r, h, g, w = S["rows"][i], S["hold"][i], S["g0"][i], S["win"][i]
        af = E.bags(C, g, w)
        b, (cr, ch, kd), v = C.pick_spec(net, r, h, torch.full((len(i),), need, device=dev), w, af, "24:5", inner=small)
        s, p = torch.nonzero(((af[:, 5][:, None] >> C.AR7) & 1).bool() & (b >= 0)[:, None], as_tuple=True)
        j = b[s]
        for a, x in zip(J, (cr[j], ch[j], need - (kd[j] != 0).long(), torch.cat([w[s, 1:], p[:, None]], 1), af[s, 0], i[s], p)):
            J[a].append(x)
        sv[i[b < 0]] = torch.where(((af[b < 0, 5][:, None] >> C.AR7) & 1).bool(), 0.0, float("nan"))
    J = {a: torch.cat(x) for a, x in J.items()}
    sv[J["s"], J["p"]] = E.search(C, net, small, J["r"], J["h"], J["g"], J["w"], "24:5", J["k"]).float()
    out[f"{name}_by7"] = sv.cpu().numpy()
    out[f"{name}_mean7"] = torch.nanmean(sv, 1).cpu().numpy()
    # last visible piece replaced by every other piece the bag allows
    af = E.bags(C, S["g0"], S["win"])
    s, p = torch.nonzero((af[:, 4][:, None] >> C.AR7) & 1, as_tuple=True)
    w = torch.cat([S["win"][s, :5], p[:, None]], 1)
    x = E.search(C, net, small, S["rows"][s], S["hold"][s], S["g0"][s], w, "24:5", need)
    c = C.POP[af[:, 4]]
    m = torch.zeros(N, device=dev).index_add_(0, s, x) / c
    out[f"{name}_mean6"] = m.cpu().numpy()
    out[f"{name}_sd6"] = (torch.zeros(N, device=dev).index_add_(0, s, x ** 2) / c - m ** 2).clamp(min=0).sqrt().cpu().numpy()
    print(name, f"{time.time() - t:.0f}s", {k: round(float(v.mean()), 4) for k, v in out.items() if k.startswith(name) and v.ndim == 1}, flush=True)
np.savez(os.path.join(E.D, "extra.npz"), **out)
