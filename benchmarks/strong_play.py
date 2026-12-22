"""Strongest feasible offline player on tall boards (experiment E of docs/STRATEGY_20261222.md, docs/STRONG_PLAY_20261222.md).

Search: beam over the current piece + 5 visible pieces (duplicates are removed BEFORE the net call), leaf = mean of several
value nets (optionally over the mirror image too); then the E best final boards get exact expectations over the next unseen
piece(s) ("r1" = every 7th piece, "r2" = every 7th and 8th piece with the M best plays of the 7th kept). A line that reaches the
target inside the visible pieces is taken at once. Unseen pieces are never looked at, so the played rate is a lower bound of P_n.
Hold rule of m6_common.children (no swap back right after storing in an empty hold).

One episode aims at 5 T-spins; P_1..P_5 are read from the same episode. Episode e of start s has the same pieces for every
configuration. One file per (configuration, episode index): a stopped run continues with the same command.

Usage (benchmarks folder):
  strong_play.py play <set> <config> [--eps 0:16] [--group 4] [--gpu-gb 2.3] [--states 16384] [--rest 0.25]
      set = eval (evaluation starts with min height >= 6 that b16d5 did not win 16/16) | train (tall boards that are not test shapes)
      config = <net>-b<B>d<D>[-r<plies>e<E>[m<M>]][-t<T>]   (T = T-spins the game aims at, default 5)   net = v2 | m5f | ens | ens2 (ens + mirror) | m6s<S>@<ckpt name in results/m2/strong-play/nets>
  strong_play.py clair <set> <config> [--beam 512] [--eps 0:16]     beam that knows all pieces, on the episodes the config lost
Stop: create results/m2/strong-play/STOP (never kill a CUDA process)."""
import json
import os
import re
import sys
import time

import numpy as np

import m6_common as C
import m6_fast

torch, dev = C.torch, C.dev
C.move_feats = m6_fast.move_feats
OUT = os.path.join(C.M2, "strong-play")
os.makedirs(os.path.join(OUT, "episodes"), exist_ok=True)
STOP = os.path.join(OUT, "STOP")
CAP = 300
STAT = {"evals": 0, "expanded": 0}


class Ensemble:
    """Mean probability of plain no-preview nets (m5c2 / m5f, 1024 x 4); the board features are computed once."""

    def __init__(self, paths, sym=False):
        self.sym, self.w = sym, []
        for p in paths:
            sd = torch.load(p, map_location=dev)
            self.w.append([(sd[f"net.{i}.weight"], sd[f"net.{i}.bias"]) for i in range(0, 10, 2)])

    @torch.no_grad()
    def __call__(self, rows, hold, g, root=None, k=None, hidden=None):
        STAT["evals"] += len(rows) * len(self.w) * (1 + self.sym)
        out = torch.empty(len(rows), 5, device=dev)
        for i in range(0, len(rows), C.CHUNK):
            r, h, b = rows[i:i + C.CHUNK], hold[i:i + C.CHUNK], g[i:i + C.CHUNK]
            v = self.one(r, h, b)
            if self.sym:
                r, h, b, _ = C.mirror(r, h, b, torch.zeros_like(b))
                v = (v + self.one(r, h, b)) / 2
            out[i:i + C.CHUNK] = v
        return out

    def one(self, r, h, b):
        x0, v = C.board_feat(r, h, b)[:, :C.NB], 0
        for w in self.w:
            x = x0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for a, c in w[:-1]:
                    x = torch.relu(torch.nn.functional.linear(x, a, c))
            # last layer in 32 bits: 16-bit outputs are so coarse that many different boards tie
            v = v + torch.sigmoid(torch.nn.functional.linear(x.float(), *w[-1]))
        return v / len(self.w)


class QueueNet:
    """m6 net (sees 5 next pieces): the unseen part of the queue is sampled S times per root (same samples for all leaves
    of a root, so the noise of the comparison is small) and the values are averaged."""

    def __init__(self, path, samples):
        self.net, self.S = C.load_net(path), samples

    @torch.no_grad()
    def __call__(self, rows, hold, g, root=None, k=None, hidden=None):
        """hidden [R, S, 5 + 5]: visible pieces 1..5 followed by 5 sampled ones; after level k the queue is k .. k + 4."""
        S = self.S if k == 5 else max(1, self.S // 2)
        v = 0
        for s in range(S):
            v = v + C.child_values(self.net, root, rows, hold, g, hidden[:, s, k:k + 5])[:, :5]
        STAT["evals"] += S * len(rows)
        return v / S


def make_net(name):
    m5 = [os.path.join(C.M2, "m5c2-models", f"A_m5c2_final_seed{i}.pt") for i in (0, 1)]
    m5f = [os.path.join(C.M2, "m5f", "models", f"{x}_final.pt") for x in ("control", "anchor")]
    if m := re.fullmatch(r"m6s(\d+)@(.+)", name):
        return QueueNet(os.path.join(OUT, "nets", m[2] + ".pt"), int(m[1]))
    return Ensemble({"v2": m5[:1], "m5f": m5f[:1], "ens": m5 + m5f, "ens2": m5 + m5f}[name], sym=name == "ens2")


def uniq(key):
    """Index of one element per distinct key."""
    i = torch.argsort(key, stable=True)
    k = key[i]
    return i[torch.cat([torch.ones(min(1, len(k)), dtype=torch.bool, device=dev), k[1:] != k[:-1]])]


def state_key(root, rows, hold, need):
    key = (rows.long() * C._HW[:20]).sum(1) + hold * C._HW[20] + need * C._HW[21]
    return (key ^ (key >> 31)) * 0x9E3779B97F4A7C1 ^ (root * 0x5851F42D4C957F2D)


def top(group, score, k):
    """Indices of the k best per group (group order, best first)."""
    i = torch.argsort(score, descending=True, stable=True)
    i = i[torch.argsort(group[i], stable=True)]
    g = group[i]
    c = torch.bincount(g, minlength=1)
    return i[(torch.arange(len(g), device=dev) - (torch.cumsum(c, 0) - c)[g]) < k]


def expand(rows, hold, need, piece):
    """children + remaining spins; STAT."""
    STAT["expanded"] += len(rows)
    o, cr, ch, kd, _ = C.children(rows, hold, piece)
    return o, cr, ch, kd, need[o] - (kd != 0).long()


@torch.no_grad()
def reveal(net, rows, hold, need, bag, plies, keep, states):
    """Exact expectation over the next unseen piece (plies = 1), or over the next two with the `keep` best plays of the first
    one. [N]. For Ensemble nets."""
    out = torch.empty(len(rows), device=dev)
    for i in range(0, len(rows), states):
        r, h, nd, b = rows[i:i + states], hold[i:i + states], need[i:i + states], bag[i:i + states]
        s, p = torch.nonzero((b[:, None] >> C.AR7) & 1, as_tuple=True)
        o, cr, ch, kd, cn = expand(r[s], h[s], nd[s], p)
        g = C.bag_after(b[s], p)
        best = torch.zeros(len(s), device=dev)
        if len(o):
            # copies of a board under the same pair have the same value: evaluate once, no need to map back (max)
            u = uniq(state_key(o, cr, ch, cn))
            o, cr, ch, cn = o[u], cr[u], ch[u], cn[u]
            v = torch.where(cn <= 0, 1.0, net(cr, ch, g[o]).gather(1, (cn - 1).clamp(min=0)[:, None]).squeeze(1))
            if plies > 1:
                won = torch.zeros(len(s), device=dev).scatter_reduce_(0, o, v * (cn <= 0), "amax")
                j = torch.nonzero(won[o] < 1).squeeze(1)
                j = j[top(o[j], v[j], keep)]
                best = won
                if len(j):
                    w = reveal(net, cr[j], ch[j], cn[j], g[o[j]], plies - 1, keep, states)
                    best = best.scatter_reduce(0, o[j], w, "amax")
            else:
                best.scatter_reduce_(0, o, v, "amax")
        n = torch.zeros(len(r), device=dev).index_add_(0, s, best)
        out[i:i + states] = n / C.POP[b]
    return out


@torch.no_grad()
def search(net, rows, hold, need, sq, af, beam, depth, plies=0, etop=0, keep=4, states=16384):
    """One decision per root. sq / af [R, 6]: visible pieces and the bag set after each. Returns choice, level-0 children, value."""
    R = len(rows)
    fr, fh, froot, frem, ffirst = rows, hold, torch.arange(R, device=dev), need, None
    choice = torch.full((R,), -1, dtype=torch.long, device=dev)
    val = torch.zeros(R, device=dev)
    done = torch.zeros(R, dtype=torch.bool, device=dev)
    c0, hidden = None, None
    if isinstance(net, QueueNet):
        g = af[:, 5].repeat_interleave(net.S)
        hidden = torch.cat([sq[:, None, 1:6].expand(-1, net.S, -1), C.draw_queue(g).view(R, net.S, 5)], 2)
    for k in range(depth + 1):
        if len(froot) == 0:
            break
        o, cr, ch, kd, crem = expand(fr, fh, frem, sq[froot, k])
        if len(o) == 0:
            break
        root = froot[o]
        if k == 0:
            c0, first = (cr, ch, kd), torch.arange(len(o), device=dev)
        else:
            first = ffirst[o]
        hit = crem <= 0
        if hit.any():                                             # target reached with visible pieces: value 1
            i = C.argbest(root, hit.float(), R)
            win = torch.zeros(R, dtype=torch.bool, device=dev)
            win[root[hit]] = True
            choice = torch.where(win, first[i.clamp(min=0)], choice)
            val = torch.where(win, 1.0, val)
            done |= win
        j = torch.nonzero(~done[root]).squeeze(1)
        if len(j) == 0:
            break
        j = j[uniq(state_key(root[j], cr[j], ch[j], crem[j]))]
        root, cr, ch, crem, first = root[j], cr[j], ch[j], crem[j], first[j]
        args = (af[:, k], root, k, hidden) if hidden is not None else (af[root, k],)
        v = net(cr, ch, *args).gather(1, crem[:, None] - 1).squeeze(1)
        last = k == depth
        if last and plies:
            i = top(root, v, etop)
            root, cr, ch, crem, first = root[i], cr[i], ch[i], crem[i], first[i]
            v = reveal(net, cr, ch, crem, af[root, k], plies, keep, states // 8) + 1e-6 * v[i]
        b = C.argbest(root, v, R)
        up = b >= 0
        choice[up], val[up] = first[b[up]], v[b[up]]
        if last:
            break
        i = top(root, v, beam)
        fr, fh, froot, frem, ffirst = cr[i], ch[i], root[i], crem[i], first[i]
    return choice, c0, val.clamp(0, 1)


# ------------------------------------------------ starts and sequences ------------------------------------------------
def min_height(rows):
    r = rows.astype(int)
    occ = (r[:, :, None] >> np.arange(10)) & 1
    return (occ * np.arange(1, 21)[None, :, None]).max(1).min(1)


def load_set(name):
    s = C.load_starts()
    if name == "eval":
        z = np.load(os.path.join(C.M6, "eval", "old-b16d5-r1.npz"))
        parts = []
        for gi, g in enumerate(("real", "pool_high")):
            i = np.nonzero((min_height(s[f"{g}_rows"]) >= 6) & (z[f"{g}_P5_played"] < 1))[0]
            parts.append(dict(rows=s[f"{g}_rows"][i], hold=s[f"{g}_hold"][i], bag0=s[f"{g}_bag0"][i], win=s[f"{g}_win"][i], w=s[f"{g}_w"][i],
                              group=np.full(len(i), gi), index=i))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # training starts: tall boards that are not test shapes (nor mirror images of them): replay boards of the train split and pool boards
    pool = np.load(os.path.join(C.M2, "m5b-pool-1000000-root.npy"))
    rng = np.random.default_rng(20261222)
    a = s["train_rows"][min_height(s["train_rows"]) >= 6]
    p = pool[rng.permutation(len(pool))[:60000]]
    p = p[min_height(p) >= 8][:3 * len(a)]
    rows = np.concatenate([a, p]).astype(np.int64)
    rows = rows[~C.held_out(torch.from_numpy(rows).to(dev).short()).cpu().numpy()]
    rows = rows[rng.permutation(len(rows))]
    n = len(rows)
    return dict(rows=rows, hold=np.full(n, 7), bag0=np.full(n, 127), win=np.zeros((n, 0), np.int64), w=np.ones(n), group=np.full(n, 2), index=np.arange(n))


def sequences(S, e, sel=None):
    d = {k: torch.from_numpy(np.asarray(S[k])).to(dev) for k in ("bag0", "win")}
    return C.make_sequences(d["bag0"], d["win"], CAP + 8, 7_000_000 + e)


def parse(cfg):
    m = re.fullmatch(r"(.+)-b(\d+)d(\d+)(?:-r(\d+)e(\d+)(?:m(\d+))?)?(?:-t(\d))?", cfg)
    return m[1], dict(beam=int(m[2]), depth=int(m[3]), plies=int(m[4] or 0), etop=int(m[5] or 0), keep=int(m[6] or 4)), int(m[7] or 5)


def path(st, cfg, e):
    return os.path.join(OUT, "episodes", f"{st}__{cfg.replace('@', '_')}__e{e}.npz")


def pieces(seq, aft, act, t):
    ix = t + torch.arange(6, device=dev)
    return seq[act][:, ix].long(), aft[act][:, ix].long()


def play(net, kw, S, eps, states, rest, target=5):
    """Plays episodes eps of all starts. Returns per-episode arrays and the decisions."""
    n = len(S["rows"])
    sa = [sequences(S, e) for e in eps]
    seq, aft = torch.cat([x[0] for x in sa]), torch.cat([x[1] for x in sa])
    E = n * len(eps)
    rows = torch.from_numpy(S["rows"]).to(dev).short().repeat(len(eps), 1)
    hold = torch.from_numpy(S["hold"]).to(dev).long().repeat(len(eps))
    need = torch.full((E,), target, device=dev)
    act, rec = torch.arange(E, device=dev), []
    # an r-stage costs about etop * 9^plies expansions
    block = max(4, states // max(kw["beam"], kw["etop"] * 9 * (kw["keep"] * 8) ** max(0, kw["plies"] - 1) // 4))
    for t in range(CAP):
        if len(act) == 0:
            break
        nxt = []
        for a in act.split(block):
            guard()
            if os.path.exists(STOP):
                torch.cuda.synchronize()
                print("stopped", flush=True)
                sys.exit()
            t0 = time.time()
            sq, af = pieces(seq, aft, a, t)
            b, c, val = search(net, rows[a], hold[a], need[a], sq, af, states=states, **kw)
            ok = b >= 0
            a, b, sq, af, val = a[ok], b[ok], sq[ok], af[ok], val[ok]
            if len(a):
                nr, nh, kd = c[0][b], c[1][b], c[2][b]
                rec.append([x.cpu().numpy() for x in (a, rows[a], hold[a].byte(), sq.byte(), af[:, 5].byte(), need[a].byte(), nr, nh.byte(), kd, val)] + [t])
                rows[a], hold[a] = nr, nh
                need[a] -= (kd != 0).long()
                nxt.append(a[need[a] > 0])
            time.sleep(rest * (time.time() - t0))
        act = torch.cat(nxt) if nxt else act[:0]
    names = ("episode", "rows", "hold", "pieces", "bag", "need", "child_rows", "child_hold", "kind", "value")
    d = {k: np.concatenate([r[i] for r in rec]) for i, k in enumerate(names)}
    d["t"] = np.concatenate([np.full(len(r[0]), r[-1], np.int16) for r in rec])
    d["rows"], d["child_rows"] = d["rows"].astype(np.uint16), d["child_rows"].astype(np.uint16)
    d["value"] = d["value"].astype(np.float32)
    return target - need.cpu().numpy(), d


OVER = [0.0]


def guard():
    """Pauses the whole queue (STOP file) when the shared card has been above --card-gb for 20 seconds."""
    free, total = torch.cuda.mem_get_info()
    if total - free < opt("--card-gb", 14.5) * 2 ** 30:
        OVER[0] = 0.0
    elif OVER[0] == 0:
        OVER[0] = time.time()
    elif time.time() - OVER[0] > 20:
        open(STOP, "w").write(f"card memory {(total - free) / 2 ** 30:.1f} GB at {time.strftime('%H:%M')}")
        print("card is full, pausing", flush=True)


def opt(name, default):
    a = sys.argv
    return type(default)(a[a.index(name) + 1]) if name in a else default


def eps_range():
    lo, hi = (int(v) for v in opt("--eps", "0:16").split(":"))
    return range(lo, hi)


def main_play(st, cfg):
    S = load_set(st)
    n = opt("--starts", 0)
    off = opt("--first", 0)
    if n:
        S = {k: v[off:off + n] for k, v in S.items()}
    tag = f"{st}{off}n{n}" if n else st
    name, kw, target = parse(cfg)
    net = make_net(name)
    todo = [e for e in eps_range() if not os.path.exists(path(tag, cfg, e))]
    G = opt("--group", 4)
    for i in range(0, len(todo), G):
        eps = todo[i:i + G]
        t0, e0, x0 = time.time(), STAT["evals"], STAT["expanded"]
        torch.cuda.reset_peak_memory_stats()
        spins, d = play(net, kw, S, eps, opt("--states", 16384), opt("--rest", 0.25), target)
        N = len(S["rows"])
        dt = time.time() - t0
        for j, e in enumerate(eps):
            m = d["episode"] // N == j
            order = np.lexsort((d["t"][m], d["episode"][m]))
            z = {k: v[m][order] for k, v in d.items()}
            z["start"] = (z.pop("episode") % N).astype(np.int32)
            tmp = path(tag, cfg, e)[:-4] + ".tmp.npz"
            np.savez_compressed(tmp, spins=spins[j * N:(j + 1) * N].astype(np.int8), group=S["group"], index=S["index"], seconds=dt / len(eps),
                                evals=(STAT["evals"] - e0) / len(eps), **{"m_" + k: v for k, v in z.items()})
            os.replace(tmp, path(tag, cfg, e))
        moves = len(d["t"])
        print(time.strftime("%H:%M"), tag, cfg, "e", eps[0], "..", eps[-1], "P1-5", [round(float((spins >= k).mean()), 3) for k in range(1, 6)], f"{dt:.0f}s moves {moves}",
              f"evals/move {(STAT['evals'] - e0) / moves:.0f} Mevals/s {(STAT['evals'] - e0) / dt / 1e6:.2f} peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)


@torch.no_grad()
def main_clair(st, cfg):
    """Forward beam with every piece known. best spins = a proof that the sequence was possible for a player who sees everything."""
    S = load_set(st)
    B, states = opt("--beam", 512), opt("--states", 16384)
    net = make_net(opt("--net", "v2"))
    for e in eps_range():
        out = path(st, f"clair{B}{'q' if isinstance(net, QueueNet) else ''}-of-{cfg}", e)
        if os.path.exists(out) or not os.path.exists(path(st, cfg, e)):
            continue
        t0 = time.time()
        sp = np.load(path(st, cfg, e))["spins"]
        lost = np.nonzero(sp < 5)[0]
        seq, aft = sequences(S, e)
        best = np.full(len(sp), -1, np.int8)
        for part in np.array_split(lost, max(1, -(-len(lost) * B // states))):
            if os.path.exists(STOP):
                torch.cuda.synchronize()
                sys.exit()
            ix = torch.from_numpy(part).to(dev)
            r, h = torch.from_numpy(S["rows"]).to(dev).short()[ix], torch.from_numpy(S["hold"]).to(dev).long()[ix]
            root, need = torch.arange(len(ix), device=dev), torch.full((len(ix),), 5, device=dev)
            low = need.clone()
            for t in range(120):
                o, cr, ch, kd, cn = expand(r, h, need, seq[ix[root], t].long())
                if len(o) == 0:
                    break
                rt = root[o]
                low.scatter_reduce_(0, rt, cn, "amin")
                j = torch.nonzero(low[rt] > 0).squeeze(1)
                if len(j) == 0:
                    break
                j = j[uniq(state_key(rt[j], cr[j], ch[j], cn[j]))]
                if isinstance(net, QueueNet):                      # the net gets the true next 5 pieces
                    v = C.child_values(net.net, rt[j], cr[j], ch[j], aft[ix, t].long(), seq[ix][:, t + 1:t + 6].long())[:, :5]
                else:
                    v = net(cr[j], ch[j], aft[ix[rt[j]], t].long())
                v = v.gather(1, cn[j][:, None] - 1).squeeze(1)
                j = j[top(rt[j], v, B)]
                r, h, root, need = cr[j], ch[j], rt[j], cn[j]
            best[part] = 5 - low.cpu().numpy()
        np.savez(out[:-4] + ".tmp.npz", best=best)
        os.replace(out[:-4] + ".tmp.npz", out)
        print(time.strftime("%H:%M"), "clair", cfg, "e", e, "lost", len(lost), "possible P1-5 among lost", [int((best[lost] >= k).sum()) for k in range(1, 6)], f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if os.path.exists(STOP):
        sys.exit("STOP file present")
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 2.3) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    {"play": main_play, "clair": main_clair}[sys.argv[1]](sys.argv[2], sys.argv[3])
