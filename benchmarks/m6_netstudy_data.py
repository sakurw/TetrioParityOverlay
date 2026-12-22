"""Fixed-label data for the M6 network study (docs/M6_NETSTUDY_20261222.md).

Label function (never changes during the study): T = the m6 run2 net averaged over the state and its mirror image (fp32 / TF32, running
minimum over the layers), so the labels are mirror symmetric like the true values.
  y1 = exact one-step Bellman backup of T (mean over every reveal, max over plays)          -> no label noise
  s1 = the same backup with ONE random reveal (what m6_gpu_fvi.py trains on)                -> unbiased, noisy
  y2 = two-step backup (second step only for the best 2 children per layer); train rows use one random first reveal with
       y1 as control variate (unbiased, small noise), test rows use every reveal.
States: games played by T (greedy + exploration) for 1..30 moves from replay states (their real hold / bag / next queue).
Test split: C.held_out (board or mirror has a test shape). Replay games are split too: test games are never a start.

Usage: <venv python> m6_netstudy_data.py real            -> real.npz (start states, test roots; no ids)
       <venv python> m6_netstudy_data.py gen <states>    -> shard-XXX.npz (524288 train rows each, append / resume)
       <venv python> m6_netstudy_data.py test            -> test.npz (roll + real test states, y1 and y2)
       <venv python> m6_netstudy_data.py look <shards>   -> look-XXX.npz, look-test.npz (T slot reachable within 1..3 known pieces)
       <venv python> m6_netstudy_data.py two <shards>    -> two-XXX.npz (y2 for the first shards)
Stop: file STOP-data in results/m2/m6-netstudy."""
import json
import os
import sys
import time

import numpy as np
import torch

import m6_common as C
from m6_common import AR7, NL, POP, dev

OUT = os.path.join(C.M2, "m6-netstudy")
GB = float(os.environ.get("NS_GB", "1.3"))
torch.cuda.set_per_process_memory_fraction(GB / 16)
torch.set_num_threads(2)
SHARD = 1 << 19
PIECES = "ijlostz"


REV = torch.tensor([int(f"{i:010b}"[::-1], 2) for i in range(1024)], dtype=torch.int16, device=dev)


class Teacher:
    def __init__(self):
        n = C.load_net(os.path.join(C.M6, "run2", "ckpt.pt"))
        assert n.arch == "mlp" and not n.tfeat
        self.b, self.q, self.mid, self.out = n.inb, n.inq, n.mid, n.out

    @torch.no_grad()
    def __call__(self, owner, rows, hold, g1, q, chunk=12288):
        """[C, 5] values of afterstates; g1, q per owner."""
        _, _, g2, q2 = C.mirror(torch.zeros(len(g1), 20, dtype=torch.int16, device=dev), torch.zeros_like(g1), g1, q)
        qe, qm = self.q(C.queue_feat(g1, q).float()), self.q(C.queue_feat(g2, q2).float())
        out = torch.empty(len(owner), NL, device=dev)
        for i in range(0, len(owner), chunk):
            s = slice(i, i + chunk)
            r, h, o = rows[s], hold[s], owner[s]
            x = torch.cat([self.b(C.board_feat(r, h, g1[o]).float()) + qe[o], self.b(C.board_feat(REV[r.long()], C.MIRP[h], g2[o]).float()) + qm[o]]).relu_()
            for m in self.mid:
                x = m(x).relu_()
            out[s] = torch.sigmoid(self.out(x)).view(2, -1, NL).mean(0)
        return torch.cummin(out, 1).values


def expand_pairs(T, rows, hold, g0, q):
    """All (state, reveal) pairs with their children. Returns s, p [pairs]; pair, rows, hold, value, need-shifted value per child."""
    o, cr, ch, kd, ln = C.children(rows, hold, q[:, 0])
    g1, b = C.bag_after(g0, q[:, 0]), C.tail(g0, q)
    s, p = torch.nonzero((b[:, None] >> AR7) & 1, as_tuple=True)
    first = torch.cumsum(POP[b], 0) - POP[b]
    cnt = POP[b][o]
    rep = torch.repeat_interleave(torch.arange(len(o), device=dev), cnt)
    pair = first[o[rep]] + torch.arange(len(rep), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
    pg, pq = g1[s], torch.cat([q[s, 1:], p[:, None]], 1)
    v = C.shift(T(pair, cr[rep], ch[rep], pg, pq), kd[rep], ln[rep])
    return dict(s=s, p=p, first=first, npop=POP[b], pg=pg, pq=pq, pair=pair, rep=rep, cr=cr, ch=ch, kd=kd, ln=ln, v=v, m=C.rowmax(pair, v, len(s)))


def one_step(T, rows, hold, g0, q):
    d = expand_pairs(T, rows, hold, g0, q)
    y = torch.zeros(len(rows), NL, device=dev).index_add_(0, d["s"], d["m"]) / d["npop"][:, None]
    return y, d


def one_step_big(T, x, chunk=2048):
    return torch.cat([one_step(T, *[u[i:i + chunk] for u in x])[0] for i in range(0, len(x[0]), chunk)]) if len(x[0]) else torch.zeros(0, NL, device=dev)


def refine(T, d, pairs_keep, k=2):
    """Second step: for the kept pairs, children with rank < k in any layer get an exact one-step backup. Returns m2 [pairs, 5] (only kept pairs valid)."""
    n = len(d["s"])
    ok = pairs_keep[d["pair"]]
    ix = torch.nonzero(ok).squeeze(1)
    pr = d["pair"][ix]
    keep = torch.zeros(len(ix), dtype=torch.bool, device=dev)
    cnt = torch.bincount(pr, minlength=n)
    st = torch.cumsum(cnt, 0) - cnt
    for l in range(NL):
        srt = torch.argsort(-d["v"][ix, l], stable=True)
        srt = srt[torch.argsort(pr[srt], stable=True)]
        rank = torch.arange(len(ix), device=dev) - st[pr[srt]]
        keep[srt[rank < k]] = True
    ix = ix[keep]
    pr, c = d["pair"][ix], d["rep"][ix]
    w = one_step_big(T, [d["cr"][c], d["ch"][c], d["pg"][pr], d["pq"][pr]])
    return C.rowmax(pr, C.shift(w, d["kd"][c], d["ln"][c]), n), len(ix)


def stop():
    return any(os.path.exists(os.path.join(OUT, f)) for f in ("STOP-all", "STOP-data"))


def pack(v):
    return (v.clamp(0, 1) * 65535 + .5).to(torch.int32).cpu().numpy().astype(np.uint16)


@torch.no_grad()
def move_feat(rows):
    """[N, 29] uint8. 0..20: per piece p (ijlostz): placements, placements that make no new hole, lowest landing top row + 1
    (0 = none); 21..24: T spins now by kind (mini, single, double, triple); 25..28: T spins by lowest-band of maxy (0-4, 5-9, ...)."""
    n = len(rows)
    job = torch.arange(n, device=dev).repeat(7)
    c = C.movegen().expand(rows, torch.arange(7, device=dev).repeat_interleave(n), job)
    o = c.owner.long()

    def holes(r):
        r = r.int()
        above, h = torch.zeros(len(r), dtype=torch.int32, device=dev), torch.zeros(len(r), dtype=torch.int32, device=dev)
        for y in range(19, -1, -1):
            x = above & ~r[:, y] & 1023
            x = x - ((x >> 1) & 0x155)
            x = (x & 0x333) + ((x >> 2) & 0x333)
            h += (x & 15) + ((x >> 4) & 15) + (x >> 8)
            above = above | r[:, y]
        return h

    h0 = holes(rows)
    clean = torch.cat([holes(c.rows[i:i + 400_000]) for i in range(0, max(len(o), 1), 400_000)]) <= h0[job[o]]
    z = lambda: torch.zeros(7 * n, device=dev)  # noqa: E731
    cnt = z().index_add_(0, o, torch.ones(len(o), device=dev))
    cl = z().index_add_(0, o, clean.float())
    lo = torch.full((7 * n,), 99., device=dev).scatter_reduce_(0, o, c.maxy.float() + 1, "amin")
    lo[lo == 99] = 0
    f = torch.stack([cnt, cl, lo], 1).view(7, n, 3).permute(1, 0, 2).reshape(n, 21)
    t = (c.kind != 0)
    ow = o[t] - 5 * n
    k = torch.zeros(n * 8, device=dev)
    k.index_add_(0, torch.cat([ow * 8 + c.kind[t].long() - 1, ow * 8 + 4 + c.maxy[t].long() // 5]), torch.ones(2 * len(ow), device=dev))
    return torch.cat([f, k.view(n, 8)], 1).clamp(max=255).byte()


def move_feat_big(rows, chunk=16384):
    return torch.cat([move_feat(r) for r in rows.split(chunk)])


def deadline(hold, q):
    """Index (hold = 0, q1 = 1, ...) of the second T among hold + known queue; 9 = none. At that piece a T must be placed, and a
    T can only be placed as a T spin: without a slot the game ends there."""
    a = torch.cat([(hold & 7)[:, None] == 5, q == 5], 1).long().cumsum(1) >= 2
    return torch.where(a.any(1), a.float().argmax(1), 9)


def slots(rows):
    """Number of T-spin placements available now."""
    if len(rows) == 0:
        return torch.zeros(0, device=dev, dtype=torch.long)
    return C.movegen().expand(rows, torch.full((len(rows),), 5, device=dev), with_rows=False).count.long()


def look(rows, hold, g0, q, chunk=4096, sub=48):
    """[N, 3] log2-binned counts (0 = none): lines of 1 / 2 / 3 known pieces after which a T slot exists. Column 0 for every state, column 1
    only when the deadline is >= 3 and <= 4 and there is no slot now, column 2 only for deadline 4 (from `sub` random 2-piece lines)."""
    out = []
    for i in range(0, len(rows), chunk):
        r, h, qq = rows[i:i + chunk], hold[i:i + chunk], q[i:i + chunk]
        n = len(r)
        f = torch.zeros(n, 3, device=dev)
        d, now = deadline(h, qq), slots(r) > 0
        root = torch.arange(n, device=dev)
        for k in range(3):
            if k:
                a = torch.nonzero((d[root] >= k + 2) & (d[root] <= 4) & ~now[root]).squeeze(1)
                if k == 2:                                                       # at most `sub` boards per root
                    a = a[torch.randperm(len(a), device=dev)]
                    a = a[torch.argsort(root[a], stable=True)]
                    c = torch.bincount(root[a], minlength=n)
                    a = a[torch.arange(len(a), device=dev) - (torch.cumsum(c, 0) - c)[root[a]] < sub]
                r, h, root = r[a], h[a], root[a]
                if len(r) == 0:
                    break
            o, r, h, _, _ = C.children(r, h, qq[root, k])
            root = root[o]
            f[:, k].index_add_(0, root, (slots(r) > 0).float())
        out.append((torch.log2(f + 1)).ceil().byte())
    return torch.cat(out)


# ------------------------------------------------ replay states ------------------------------------------------
def make_real():
    ids, rec = {}, []
    for line in open(os.path.join(C.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        g = ids.setdefault(e["id"], len(ids))
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
            continue
        rec.append([g] + r + [0] * (20 - len(r)) + [7 if e["hold"] is None else PIECES.index(e["hold"]), PIECES.index(e["cur"]),
                                                   sum(1 << PIECES.index(c) for c in e["bag_rem"])] + [PIECES.index(c) for c in e["next"][:5]])
    n = len(ids)
    del ids
    a = np.array(rec, np.int32)
    perm = np.random.default_rng(1).permutation(n)
    test = np.isin(a[:, 0], perm[:max(n // 8, 1)])
    g0 = a[:, 23] | (1 << a[:, 22])
    win = np.concatenate([a[:, 22:23], a[:, 24:29]], 1)
    ok, g = np.ones(len(a), bool), g0.copy()                       # queue must follow the 7-bag
    for t in range(6):
        ok &= (g >> win[:, t] & 1) == 1
        g &= ~(1 << win[:, t])
        g[g == 0] = 127
    print("games", n, "states", len(a), "consistent", ok.mean(), "test-game states", (test & ok).sum())
    np.savez(os.path.join(OUT, "real.npz"), **{f"{k}_{nm}": v[m & ok] for k, m in (("train", ~test), ("test", test))
                                              for nm, v in (("rows", a[:, 1:21].astype(np.int16)), ("hold", a[:, 21]), ("g0", g0), ("win", win))})


def starts():
    z = np.load(os.path.join(OUT, "real.npz"))
    return {k: torch.from_numpy(z[k]).to(dev) for k in z.files}


class Games:
    def __init__(self, T, n, seed):
        torch.manual_seed(seed)
        self.T, self.R = T, starts()
        self.base = torch.from_numpy(np.load(os.path.join(C.M2, "m5b-pool-1000000-root.npy"), mmap_mode="r")[:200_000].copy()).to(dev)
        self.x = self.fresh(n)
        self.left = torch.randint(1, 31, (n,), device=dev)

    def fresh(self, n):
        """75% replay state (its own hold / bag / queue), of these 20% lifted by 1..8 garbage rows; 15% base pool, 10% empty / low."""
        R = self.R
        i = torch.randint(len(R["train_rows"]), (n,), device=dev)
        rows, hold, g0, q = R["train_rows"][i].clone(), R["train_hold"][i].long(), R["train_g0"][i].long(), R["train_win"][i][:, :5].long()
        u = torch.rand(n, device=dev)
        rg = torch.randint(1, 128, (n,), device=dev)
        other = u > .75
        rows = torch.where((other & (u < .9))[:, None], self.base[torch.randint(len(self.base), (n,), device=dev)], rows)
        rows[u >= .9] = 0
        hold = torch.where(other, torch.where(torch.rand(n, device=dev) < .1, 7, torch.randint(0, 7, (n,), device=dev)), hold)
        g0 = torch.where(other, rg, g0)
        q = torch.where(other[:, None], C.draw_queue(rg), q)
        lift = torch.where(u < .15, torch.randint(1, 9, (n,), device=dev), 0)
        hole = torch.randint(0, 10, (n, 20), device=dev)
        for y in range(1, 20):
            hole[:, y] = torch.where(torch.rand(n, device=dev) < .6, hole[:, y - 1], hole[:, y])
        src = torch.arange(20, device=dev) - lift[:, None]
        rows = torch.where(src < 0, 1023 & ~(1 << hole), rows.long().gather(1, src.clamp(min=0))).short()
        return [rows, hold, g0, q, torch.randint(1, NL + 1, (n,), device=dev)]

    @torch.no_grad()
    def step(self, ix):
        """Labels of the states ix, then one move. Returns (states, y1, s1)."""
        rows, hold, g0, q, need = (u[ix] for u in self.x)
        n = len(ix)
        y, d = one_step(self.T, rows, hold, g0, q)
        j = d["first"] + (torch.rand(n, device=dev) * d["npop"]).long().minimum(d["npop"] - 1)      # the reveal that happens
        s1 = d["m"][j]
        mine = torch.nonzero(j[d["s"][d["pair"]]] == d["pair"]).squeeze(1)
        o, c = d["s"][d["pair"][mine]], d["rep"][mine]
        sc = torch.logit(d["v"][mine].gather(1, need[o][:, None] - 1).squeeze(1).clamp(1e-6, 1 - 1e-6))
        gum = -torch.log(-torch.log(torch.rand(len(o), device=dev).clamp(1e-12, 1 - 1e-7)))
        u = torch.rand(n, device=dev)[o]
        b = C.argbest(o, torch.where(u < .04, gum, torch.where(u < .24, sc + .6 * gum, sc)), n)
        bb = c[b.clamp(min=0)] if len(c) else b
        self.left[ix] -= 1
        if len(c):
            need2 = need - (d["kd"][bb] != 0).long()
            nx = [d["cr"][bb], d["ch"][bb], d["pg"][j], d["pq"][j], need2]
        else:
            nx, need2 = [rows, hold, g0, q, need], need
        re = torch.nonzero((b < 0) | (need2 <= 0) | (self.left[ix] <= 0)).squeeze(1)
        if len(re):
            nx = [a.index_copy(0, re, f) for a, f in zip(nx, self.fresh(len(re)))]
            self.left[ix[re]] = torch.randint(1, 31, (len(re),), device=dev)
        for a, v in zip(self.x, nx):
            a[ix] = v
        return [rows, hold, g0, q], y, s1


def run(T, n_envs, seed, want, keep, group=1024):
    """Yields dicts of about `want` rows with keep(rows) true."""
    G = Games(T, n_envs, seed)
    buf, have, seen, t0 = [], 0, 0, time.time()
    while True:
        for ix in torch.randperm(n_envs, device=dev).split(group):
            if stop():
                return
            x, y, s1 = G.step(ix)
            k = torch.nonzero(keep(x[0])).squeeze(1)
            seen += len(ix)
            if len(k):
                buf.append([u[k] for u in x] + [y[k], s1[k]])
                have += len(k)
            if have >= want:
                b = [torch.cat(z)[:want] for z in zip(*buf)]
                print(f"{have} rows, {seen / (time.time() - t0):.0f} states/s", flush=True)
                buf, have, seen, t0 = [], 0, 0, time.time()
                yield b


def to_np(b):
    rows, hold, g0, q, y, s1 = b
    return dict(rows=rows.cpu().numpy(), hold=hold.byte().cpu().numpy(), g0=g0.byte().cpu().numpy(), q=q.byte().cpu().numpy(), y1=pack(y), s1=pack(s1),
                mf=move_feat_big(rows).cpu().numpy())


def save(name, d):
    p = os.path.join(OUT, name)
    np.savez(p + ".tmp.npz", **d)
    os.replace(p + ".tmp.npz", p)


@torch.no_grad()
def two_step(T, x, exact, chunk=256):
    """y2 for the states x (rows, hold, g0, q)."""
    out, sel = [], 0
    for i in range(0, len(x[0]), chunk):
        s = [u[i:i + chunk] for u in x]
        n = len(s[0])
        y, d = one_step(T, *s)
        if exact:
            m2, k = refine(T, d, torch.ones(len(d["s"]), dtype=torch.bool, device=dev))
            y = torch.zeros(n, NL, device=dev).index_add_(0, d["s"], m2) / d["npop"][:, None]
        else:
            j = d["first"] + (torch.rand(n, device=dev) * d["npop"]).long().minimum(d["npop"] - 1)
            pk = torch.zeros(len(d["s"]), dtype=torch.bool, device=dev)
            pk[j] = True
            m2, k = refine(T, d, pk)
            y = y + m2[j] - d["m"][j]
        sel += k
        out.append(y)
    return torch.cat(out)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    a = sys.argv[1:]
    if a[0] == "real":
        make_real()
    elif a[0] == "gen":
        T, k = Teacher(), 0
        while os.path.exists(os.path.join(OUT, f"shard-{k:03d}.npz")):
            k += 1
        if k * SHARD >= int(float(a[1])):
            sys.exit()
        for b in run(T, 32768, int(time.time()) % 1_000_000, SHARD, lambda r: ~C.held_out(r)):
            save(f"shard-{k:03d}.npz", to_np(b))
            k += 1
            if k * SHARD >= int(float(a[1])):
                break
    elif a[0] == "test":
        T = Teacher()
        b = next(run(T, 32768, 7, 60_000, C.held_out))
        d = {f"roll_{k}": v for k, v in to_np(b).items()}
        R = starts()
        h = torch.nonzero(C.held_out(R["test_rows"])).squeeze(1)
        torch.manual_seed(3)
        h = h[torch.randperm(len(h), device=dev)[:30_000]]
        x = [R["test_rows"][h], R["test_hold"][h].long(), R["test_g0"][h].long(), R["test_win"][h][:, :5].long()]
        y = one_step_big(T, x)
        d |= {f"real_{k}": v for k, v in to_np(x + [y, y]).items()}
        save("test.npz", d)
        print("real test states", len(h), flush=True)
        t = time.time()
        d["real_y2"] = pack(two_step(T, [u[:15_000] for u in x], True))
        d["roll_y2"] = pack(two_step(T, [u[:15_000] for u in b[:4]], True))
        save("test.npz", d)
        print("two-step test labels", round(time.time() - t), "s")
    elif a[0] == "look":                                             # look-XXX.npz for every finished shard, test.npz included
        z = dict(np.load(os.path.join(OUT, "test.npz")))
        f = lambda z, g="": look(torch.from_numpy(z[g + "rows"]).to(dev), *[torch.from_numpy(z[g + k].astype(np.int64)).to(dev) for k in ("hold", "g0", "q")]).cpu().numpy()  # noqa: E731
        torch.manual_seed(9)
        if not os.path.exists(os.path.join(OUT, "look-test.npz")):
            save("look-test.npz", {g + "look": f(z, g + "_") for g in ("roll", "real")})
        for k in range(int(a[1])):
            if stop() or not os.path.exists(os.path.join(OUT, f"shard-{k:03d}.npz")):
                break
            if not os.path.exists(os.path.join(OUT, f"look-{k:03d}.npz")):
                t = time.time()
                save(f"look-{k:03d}.npz", dict(look=f(np.load(os.path.join(OUT, f"shard-{k:03d}.npz")))))
                print("look", k, round(time.time() - t), "s", flush=True)
    elif a[0] == "two":
        T = Teacher()
        for k in range(int(a[1])):
            f = os.path.join(OUT, f"two-{k:03d}.npz")
            if os.path.exists(f):
                continue
            z = np.load(os.path.join(OUT, f"shard-{k:03d}.npz"))
            x = [torch.from_numpy(z[u].astype(np.int64) if u != "rows" else z[u]).to(dev) for u in ("rows", "hold", "g0", "q")]
            torch.manual_seed(1000 + k)
            t = time.time()
            save(f"two-{k:03d}.npz", dict(y2=pack(two_step(T, x, False, 1024))))
            print(k, round(time.time() - t), "s", flush=True)
