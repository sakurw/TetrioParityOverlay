"""Error anatomy: room for waiting for the next T that is not visible yet (no net; GPU). For the positions of search.npz.
After the visible pieces, non-T pieces keep coming (4 sampled orders that obey the 7-bag). A small search (8 boards per order,
ranked by T-spins made, slot present, holes, height) places them. ok[k] = share of the orders where, after k unseen non-T
pieces and with every visible T used or held, a T slot is still there; alive[k] = share where the pieces could be placed at all.
p_next = sum over k of P(next unseen T is unseen piece k + 1) x ok[k]; wait_max = mean of the largest k with a slot.
    error_anatomy_wait.py -> wait.npz"""
import os
import time

import numpy as np

import error_anatomy as E
import error_anatomy_fit as F

C, M, pl = E.setup()
torch, dev = C.torch, C.dev
K, S, B = 13, 4, 8


def holes_top(r):
    above, h, top = torch.zeros(len(r), dtype=torch.int32, device=dev), torch.zeros(len(r), dtype=torch.long, device=dev), torch.zeros(len(r), dtype=torch.long, device=dev)
    r = r.int()
    for i in range(19, -1, -1):
        h += C.POP10[(above & ~r[:, i] & 1023).long()]
        top = torch.where((top == 0) & (r[:, i] > 0), i + 1, top)
        above |= r[:, i]
    return h, top


@torch.no_grad()
def wait(rows, hold, sq, bag, gen):
    """sq [n, 6] visible, bag = set after them. Returns ok, alive [n, K]."""
    n = len(rows)
    root = torch.arange(n, device=dev).repeat_interleave(S)
    N = len(root)
    # non-T order: what is left of this bag first, then a full bag without T, and again
    key = torch.rand(N, 21, device=dev, generator=gen) + torch.arange(3, device=dev).repeat_interleave(7)[None]
    p = torch.arange(7, device=dev).repeat(3)[None].expand(N, 21)
    can = p != 5
    can[:, :7] &= ((bag[root][:, None] >> C.AR7) & 1).bool()
    key[~can] = 99
    fut = p.gather(1, key.argsort(1))[:, :K]
    seq = torch.cat([sq[root], fut], 1)
    vis = (sq[root] == 5).sum(1) + (hold[root] == 5).long()                       # T pieces known
    r, h, own, sp = rows[root], hold[root], torch.arange(N, device=dev), torch.zeros(N, dtype=torch.long, device=dev)
    ok, alive = torch.zeros(N, K, device=dev), torch.zeros(N, K, device=dev)
    for t in range(6 + K):
        if t >= 6 - 0 and t - 6 < K:                                                 # t - 6 unseen pieces are down
            k = t - 6
            if len(r):
                slot = C.movegen().expand(r, torch.full((len(r),), 5, device=dev), with_rows=False).count > 0
                good = slot & (sp + (h == 5).long() >= vis[own])
                alive[own, k] = 1.0
                ok[own[good], k] = 1.0
        if t == 6 + K - 1 or len(r) == 0:
            break
        o, cr, ch, kd, _ = C.children(r, h, seq[own, t])
        if len(o) == 0:
            r = r[:0]; own = own[:0]; h = h[:0]; sp = sp[:0]
            continue
        w, s2 = own[o], sp[o] + (kd != 0).long()
        slot = torch.cat([C.movegen().expand(x, torch.full((len(x),), 5, device=dev), with_rows=False).count > 0 for x in cr.split(200000)])
        hl, top = holes_top(cr)
        sc = 30.0 * s2 + 12.0 * slot.float() - hl - .5 * top + 5.0 * (ch == 5).float() + 1e-3 * torch.rand(len(cr), device=dev, generator=gen)
        i = torch.argsort(sc, descending=True)
        i = i[torch.argsort(w[i], stable=True)]
        c = torch.bincount(w, minlength=N)
        i = i[(torch.arange(len(i), device=dev) - (torch.cumsum(c, 0) - c)[w[i]]) < B]
        r, h, own, sp = cr[i], ch[i], w[i], s2[i]
    return ok.view(n, S, K).mean(1), alive.view(n, S, K).mean(1), (ok * torch.arange(1, K + 1, device=dev)).amax(1).view(n, S).mean(1)


def main():
    T = E.test_states()
    z = F.load("train-1", feat=False)
    i = np.load(os.path.join(E.D, "search.npz"))["index"]
    to = lambda x, d=torch.long: torch.from_numpy(x).to(dev, d)  # noqa: E731
    rows = to(np.concatenate([z["rows"][i], T["rows"]]), torch.int16)
    hold, sq = to(np.concatenate([z["hold"][i], T["hold"]]).astype(np.int64)), to(np.concatenate([z["sq"][i, :6], T["win"]]).astype(np.int64))
    g1 = torch.cat([to(z["g1"][i].astype(np.int64)), C.bag_after(to(T["g0"]), to(T["win"])[:, 0])])
    bag = C.tail(g1, sq[:, 1:6])
    gen, out, t = torch.Generator(device=dev).manual_seed(11), [], time.time()
    for k in torch.arange(len(rows), device=dev).split(1024):
        E.stopped()
        out.append([x.cpu() for x in wait(rows[k], hold[k], sq[k], bag[k], gen)])
    ok, alive, wmax = (torch.cat([o[j] for o in out]).numpy() for j in range(3))
    b = bag.cpu().numpy()
    L, has = ((b[:, None] >> np.arange(7)) & 1).sum(1), (b >> 5) & 1
    k = np.arange(1, K + 1)[None]                                                    # the next unseen T is unseen piece k
    P = np.where(has[:, None] == 1, (k <= L[:, None]) / L[:, None], ((k > L[:, None]) & (k <= L[:, None] + 7)) / 7)
    p_next = (P * ok).sum(1)
    np.savez(os.path.join(E.D, "wait.npz"), ok=ok, alive=alive, wait_max=wmax, p_next=p_next, L=L, has=has, mean_wait=(P * k).sum(1))
    print(len(rows), f"{time.time() - t:.0f}s ok by k", ok.mean(0).round(3), "alive", alive.mean(0).round(3), "wait_max", wmax.mean(), "p_next", p_next.mean(), "sum P", P.sum(1).min())


if __name__ == "__main__":
    main()
