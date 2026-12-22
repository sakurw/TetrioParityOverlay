"""Information-relaxation (dual) bound on full boards: what can be measured (docs/DUAL_BOUND_20261222.md, G5).

Player: hold + current + 5 next pieces (rules and hold lock of m6_common.children). W = m6 queue net (afterstate value:
board, hold, 5 visible pieces, bag). All pieces w of an episode are revealed; penalty of the reveal p_t after the play at
time t (afterstate y_t, next piece to play q1, bag b_t of the reveal):
    G(y, p) = max over plays c of q1 of W(c, queue + p)[need]   (T-spin child: layer need - 1, layer 0 = 1; no play: 0)
    z_t     = G(y_t, p_t) - mean over p in b_t of G(y_t, p)       zero mean for every W, every past, every policy
    value of a line of play = [need reached] - sum of its z_t;   dual bound = E_w max over ALL lines of play.

  beam    the maximum over lines of play is replaced by a beam of width B (ranked by -sum z + W). This is a LOWER estimate
          of the dual value, so it is NOT an upper bound of P_n. It answers one question soundly: the dual bound made
          from this net cannot be below it. B = 1 is the greedy player of W; there the mean value must equal its win
          rate (check of the penalties: E z = 0).
  reach   number of distinct (board, hold, need) per time step that an exact maximisation would have to visit
          (all plays, no net), until a cap.
Starts and piece sequences: the 104 hard starts and episodes of strong_play.py (same seeds).

Usage (benchmarks folder, venv python):
  dual_bound_real.py beam  --n 5 --beam 64 [--eps 0:4] [--every 4] [--net results/m2/m6/run9/final.pt] [--minutes 20] [--gpu-gb 0.7]
                           [--group 104] roots per pass (13 for --beam 512 inside 0.7 GB)   [--tag x] suffix of the output file
  dual_bound_real.py reach --n 5 [--eps 0:2] [--every 4] [--cap 200000] [--minutes 20]
Stop: create results/m2/dual-bound/STOP (never kill a CUDA process). One file per (command, n, width, episode)."""
import os
import sys
import time

import numpy as np

import strong_play as S

C = S.C
torch, dev = C.torch, C.dev
OUT = os.path.join(C.M2, "dual-bound", "real")
STOP = os.path.join(C.M2, "dual-bound", "STOP")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
opt = S.opt
C.CHUNK = 16384


def stop_now():
    return os.path.exists(STOP) or time.time() - T0 > 60 * opt("--minutes", 20.0)


def leave(msg):
    torch.cuda.synchronize()
    print(msg, flush=True)
    sys.exit(0)


@torch.no_grad()
def node_step(net, rows, hold, need, root, t, seq, aft):
    """Afterstates after the play at time t. Returns z [N], mean over the reveal of the best child value [N], child owner,
    rows, hold, need left, value under the actual reveal."""
    n = len(rows)
    q = seq[root][:, t + 1:t + 6].long()
    o, cr, ch, kd, ln = C.children(rows, hold, q[:, 0])
    z = torch.zeros(n, device=dev)
    crem = need[o] - (kd != 0).long()
    if len(o) == 0:
        return z, z, o, cr, ch, crem, z[:0]
    b = aft[root, t + 5].long()
    act = seq[root, t + 6].long()
    g1 = aft[root, t + 1].long()
    s, p = torch.nonzero((b[:, None] >> C.AR7) & 1, as_tuple=True)
    first = torch.cumsum(C.POP[b], 0) - C.POP[b]
    cnt = C.POP[b][o]
    rep = torch.repeat_interleave(torch.arange(len(o), device=dev), cnt)
    j = torch.arange(len(rep), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
    pair = first[o[rep]] + j
    v = C.child_values(net, pair, cr[rep], ch[rep], g1[s], torch.cat([q[s, 1:], p[:, None]], 1))[:, :C.NL]
    val = C.shift(v, kd[rep], ln[rep]).gather(1, need[o[rep]][:, None] - 1).squeeze(1)
    m = torch.zeros(len(s), device=dev).scatter_reduce_(0, pair, val, "amax")
    eg = torch.zeros(n, device=dev).index_add_(0, s, m) / C.POP[b]
    isact = p == act[s]
    gact = torch.zeros(n, device=dev).index_add_(0, s[isact], m[isact])
    z = gact - eg
    ca = isact[pair]
    vact = torch.zeros(len(o), device=dev)
    vact[rep[ca]] = val[ca]
    return z, eg, o, cr, ch, crem, vact


def keep_best(root, rows, hold, need, cum, wv, score, width):
    """One entry per (root, state) with the highest score, then the `width` best per root. wv = net value of the state."""
    i = torch.argsort(score, descending=True, stable=True)
    i = i[S.uniq(S.state_key(root[i], rows[i], hold[i], need[i]))]
    i = i[S.top(root[i], score[i], width)]
    return root[i], rows[i], hold[i], need[i], cum[i], wv[i]


@torch.no_grad()
def beam(net, rows0, hold0, seq, aft, n, width, chunk):
    R = len(rows0)
    best = torch.full((R,), -1e9, device=dev)
    won = torch.zeros(R, dtype=torch.bool, device=dev)
    ar = torch.arange(R, device=dev)
    o, cr, ch, kd, ln = C.children(rows0, hold0, seq[:, 0].long())
    has = torch.zeros(R, dtype=torch.bool, device=dev)
    has[o] = True
    best[~has] = 0.0                                              # no play at all: reward 0, no reveal is penalised
    crem = n - (kd != 0).long()
    w = crem <= 0
    best[o[w]] = 1.0
    won[o[w]] = True
    k = torch.nonzero(~w).squeeze(1)
    v = C.child_values(net, o[k], cr[k], ch[k], aft[:, 0].long(), seq[:, 1:6].long())[:, :C.NL].gather(1, crem[k][:, None] - 1).squeeze(1)
    root, rows, hold, need, cum, wv = keep_best(o[k], cr[k], ch[k], crem[k], torch.zeros(len(k), device=dev), v, v, width)
    res = torch.zeros(5, dtype=torch.float64, device=dev)       # Bellman residual of W at the visited afterstates that have a play
    levels = torch.zeros(R, dtype=torch.long, device=dev)
    expanded = 0
    for t in range(S.CAP - 8):
        if len(root) == 0:
            break
        if stop_now():
            return None
        levels[torch.unique(root)] = t + 1
        expanded += len(root)
        parts = []
        for a in torch.arange(len(root), device=dev).split(chunk):
            z, eg, o, r2, h2, n2, va = node_step(net, rows[a], hold[a], need[a], root[a], t, seq, aft)
            none = torch.ones(len(a), dtype=torch.bool, device=dev)
            none[o] = False
            d = (eg - wv[a])[~none].double()
            res += torch.stack([torch.tensor(float(len(d)), dtype=torch.float64, device=dev), d.sum(), (d * d).sum(), d.abs().sum(), (d.abs() > 0.05).double().sum()])
            best.scatter_reduce_(0, root[a][none], cum[a][none], "amax")          # dead end: reward 0 (z = 0 there)
            c2 = (cum[a] - z)[o]
            rt = root[a][o]
            w = n2 <= 0
            best.scatter_reduce_(0, rt[w], c2[w] + 1.0, "amax")
            won[rt[w]] = True
            parts.append((rt[~w], r2[~w], h2[~w], n2[~w], c2[~w], va[~w], (c2 + va)[~w]))
        cat = [torch.cat([p[i] for p in parts]) for i in range(7)]
        root, rows, hold, need, cum, wv = keep_best(*cat, width)
    return best.cpu().numpy(), won.cpu().numpy(), levels.cpu().numpy(), expanded, res.cpu().numpy()


def pick_starts():
    st = S.load_set("eval")
    idx = np.arange(len(st["rows"]))[::opt("--every", 4)]
    return st, idx


def main_beam():
    n, width = opt("--n", 5), opt("--beam", 64)
    st, idx = pick_starts()
    net = C.load_net(os.path.join(C.HERE, opt("--net", "results/m2/m6/run9/final.pt")))
    lo, hi = (int(v) for v in opt("--eps", "0:4").split(":"))
    ix = torch.from_numpy(idx).to(dev)
    rows0 = torch.from_numpy(st["rows"]).to(dev).short()[ix]
    hold0 = torch.from_numpy(st["hold"]).to(dev).long()[ix]
    for e in range(lo, hi):
        out = os.path.join(OUT, f"beam__n{n}__B{width}__every{opt('--every', 4)}__e{e}{opt('--tag', '')}.npz")
        if os.path.exists(out):
            continue
        t0, e0 = time.time(), C.EVALS
        seq, aft = S.sequences(st, e)
        sq, af, rs = seq[ix], aft[ix], []
        for a in torch.arange(len(ix), device=dev).split(opt("--group", 104)):     # roots per pass (memory)
            r = beam(net, rows0[a], hold0[a], sq[a], af[a], n, width, opt("--chunk", 256))
            if r is None:
                leave("stopped")
            rs.append(r)
        best, won, levels = (np.concatenate([r[i] for r in rs]) for i in range(3))
        expanded, res = sum(r[3] for r in rs), sum(r[4] for r in rs)
        np.savez(out[:-4] + ".tmp.npz", start=idx, value=best, won=won, levels=levels, expanded=expanded, resid=res, evals=C.EVALS - e0, seconds=time.time() - t0)
        os.replace(out[:-4] + ".tmp.npz", out)
        print(time.strftime("%H:%M"), f"n={n} B={width} e={e} starts={len(idx)} mean value {best.mean():.4f} won {won.mean():.4f} max {best.max():.3f} "
              f"expanded {expanded} evals {(C.EVALS - e0) / 1e6:.1f}M {time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)
    leave("done")


@torch.no_grad()
def main_reach():
    n, cap = opt("--n", 5), opt("--cap", 200000)
    st, idx = pick_starts()
    lo, hi = (int(v) for v in opt("--eps", "0:2").split(":"))
    for e in range(lo, hi):
        out = os.path.join(OUT, f"reach__n{n}__cap{cap}__every{opt('--every', 4)}__e{e}.npz")
        if os.path.exists(out):
            continue
        seq, _ = S.sequences(st, e)
        sizes = np.zeros((len(idx), 80), np.int64)
        over = np.full(len(idx), -1, np.int64)                  # time step at which the cap was passed (-1: never, the search would finish)
        won = np.zeros(len(idx), bool)
        total = np.zeros(len(idx), np.int64)
        for k, si in enumerate(idx):
            fr = torch.from_numpy(st["rows"][si:si + 1]).to(dev).short()
            fh = torch.from_numpy(st["hold"][si:si + 1]).to(dev).long()
            fn = torch.full((1,), n, device=dev)
            for t in range(80):
                if len(fr) == 0:
                    break
                if stop_now():
                    leave("stopped")
                sizes[k, t] = len(fr)
                total[k] += len(fr)
                piece = int(seq[si, t])
                keys, data = [], []
                for a in torch.arange(len(fr), device=dev).split(8192):
                    o, cr, ch, kd, _ = C.children(fr[a], fh[a], torch.full((len(a),), piece, device=dev))
                    cn = fn[a][o] - (kd != 0).long()
                    won[k] |= bool((cn <= 0).any())
                    m = cn > 0
                    cr, ch, cn = cr[m], ch[m], cn[m]
                    u = S.uniq(S.state_key(torch.zeros(len(cr), dtype=torch.long, device=dev), cr, ch, cn))
                    keys.append(S.state_key(torch.zeros(len(u), dtype=torch.long, device=dev), cr[u], ch[u], cn[u]).cpu().numpy())
                    data.append((cr[u].cpu().numpy(), ch[u].cpu().numpy(), cn[u].cpu().numpy()))
                if not keys:
                    break
                _, first = np.unique(np.concatenate(keys), return_index=True)
                if len(first) > cap:
                    over[k] = t + 1
                    sizes[k, t + 1] = len(first)
                    break
                fr = torch.from_numpy(np.concatenate([d[0] for d in data])[first]).to(dev)
                fh = torch.from_numpy(np.concatenate([d[1] for d in data])[first]).to(dev).long()
                fn = torch.from_numpy(np.concatenate([d[2] for d in data])[first]).to(dev)
        np.savez(out[:-4] + ".tmp.npz", start=idx, sizes=sizes, over=over, won=won, total=total)
        os.replace(out[:-4] + ".tmp.npz", out)
        print(time.strftime("%H:%M"), f"reach n={n} e={e}: finished below cap {int((over < 0).sum())}/{len(idx)}, cap passed at step (median) "
              f"{np.median(over[over >= 0]) if (over >= 0).any() else -1}, {time.time() - T0:.0f}s", flush=True)
    leave("done")


if __name__ == "__main__":
    if os.path.exists(STOP):
        sys.exit("STOP file present")
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 0.7) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    {"beam": main_beam, "reach": main_reach}[sys.argv[1]]()
