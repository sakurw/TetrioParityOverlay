"""Shared parts of the M6 value learning (docs/M6_GPU_FVI_20261222.md): rules on the GPU, features, networks, players.

State value W(board, hold, g0, q1..q5) = P_1..P_5 of a player who always sees the current piece + 5 next pieces, stored
before the next reveal: q1 is played next, g0 = 7-bag set that q1 was drawn from, b = bag set left after q5 (follows
from g0 and q). Same quantity and same inputs as m5e_next_aware.py ("plan b").
  W(x, h, g0, q) = mean over p in b of max over plays of q1 of W(child, h', g1, q2..q5 p);  T-spin child: layer n-1.
  Shown value of a real state (current c, next n1..n5) = max over plays of c of W(child, h', n1..n5).
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(HERE, "results", "m2")
M6 = os.path.join(M2, "m6")
sys.path.insert(0, HERE)
from gpu_movegen import GpuMoveGen  # noqa: E402

dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
NL, EMPTY, QLEN = 5, 7, 5
AR7 = torch.arange(7, device=dev)
BITS = torch.arange(10, device=dev)
YS = torch.arange(1, 21, device=dev)
POP = torch.tensor([bin(i).count("1") for i in range(128)], device=dev)
_nth = np.zeros((128, 7), np.int64)
for _g in range(128):
    _m = [p for p in range(7) if _g >> p & 1]
    _nth[_g, :len(_m)] = _m
NTH = torch.from_numpy(_nth).to(dev)

# Output heads: (name, layers, predicate on (kind, lines) for "this move counts"). Every head has its own optimal player:
# its Bellman backup takes the max over its own layers. New T-spin evaluations are added here (kind 1 mini, 2/3/4 = TSS/TSD/TST).
HEAD_DEFS = {"any": (5, lambda kind, lines: kind != 0), "tsd": (3, lambda kind, lines: kind >= 3)}


# ------------------------------------------------ bag / rules ------------------------------------------------
def bag_after(g, p):
    rest = g & ~(1 << p)
    return torch.where(rest == 0, 127, rest)


def tail(g0, q):
    for i in range(q.shape[1]):
        g0 = bag_after(g0, q[:, i])
    return g0


def draw(g, gen=None):
    j = (torch.rand(len(g), device=dev, generator=gen) * POP[g]).long()
    return NTH[g, torch.minimum(j, POP[g] - 1)]


def draw_queue(g0, gen=None):
    g, qs = g0, []
    for _ in range(QLEN):
        qs.append(draw(g, gen))
        g = bag_after(g, qs[-1])
    return torch.stack(qs, 1)


_gen = None


def movegen():
    global _gen
    if _gen is None:
        _gen = GpuMoveGen()
    return _gen


def children(rows, hold, cur):
    """All moves of the piece `cur` (place / swap with hold / store in an empty hold). hold: 0..6 piece, 7 empty,
    8 + piece = just stored from an empty hold: the game allows one hold per piece, so the next piece must be placed
    (no swap back); placing it unlocks the hold. (The older scripts allowed the swap back.)
    Returns owner, rows, hold, kind, lines (children of one owner are not contiguous)."""
    n = len(rows)
    ar = torch.arange(n, device=dev)
    sw = torch.nonzero((hold < EMPTY) & (hold != cur)).squeeze(1)
    st = torch.nonzero(hold == EMPTY).squeeze(1)
    job = torch.cat([ar, sw])
    c = movegen().expand(rows, torch.cat([cur, hold[sw]]), job)
    o = c.owner.long()
    z = torch.zeros(len(st), dtype=torch.uint8, device=dev)
    after = torch.cat([torch.where(hold > EMPTY, hold - 8, hold), cur[sw]])
    return (torch.cat([job[o], st]), torch.cat([c.rows, rows[st]]), torch.cat([after[o], cur[st] + 8]),
            torch.cat([c.kind, z]), torch.cat([c.lines, z]))


# ------------------------------------------------ features ------------------------------------------------
ROWBITS = ((torch.arange(1024, device=dev)[:, None] >> BITS) & 1).to(torch.bfloat16)      # row pattern -> 10 cells
YB = YS.to(torch.bfloat16)
EYE8 = torch.eye(8, device=dev, dtype=torch.bfloat16)
EYE20 = torch.eye(20, device=dev, dtype=torch.bfloat16)
BAGF = torch.cat([((torch.arange(128, device=dev)[:, None] >> AR7) & 1).float(), POP[:, None] / 7], 1).to(torch.bfloat16)
REL = torch.arange(-1, 8, device=dev)


def board_feat(rows, hold, g0):
    """m5c2 / m5e features (175 values in the same order), then the full 200-cell board and the hold lock. bfloat16."""
    r = rows.long()
    occ = ROWBITS[r]
    h = (occ * YB[None, :, None]).amax(1)
    holes = h - occ.sum(1)
    mn = h.amin(1).long()
    yw = mn[:, None] + REL
    win = ROWBITS[torch.where(yw < 0, 1023, torch.where(yw > 19, 0, r.gather(1, yw.clamp(0, 19))))]
    return torch.cat([h / 20, (h[:, 1:] - h[:, :-1]) / 10, holes / 20, win.flatten(1), EYE20[mn.clamp(max=19)], EYE8[hold & 7], BAGF[g0],
                      occ.flatten(1), (hold > EMPTY).to(torch.bfloat16)[:, None]], 1)


def queue_feat(g0, q):
    """q = 7: this piece is not visible (yet); the bag input is then the set left after the last visible piece."""
    return torch.cat([EYE8[q][:, :, :7].flatten(1), BAGF[tail(g0, q)]], 1)


NB = 10 + 9 + 10 + 90 + 20 + 16
NBF, NQF = NB + 201, 43


NTF = 24


@torch.no_grad()
def t_feat(rows):
    """What a T could do on this board right now (one move generation per board): for mini / single / double / triple the
    flags count >= 1, >= 2, count / 4, then the same three for each lowest-row band of the spins (0-4, 5-9, 10-14, 15-19)."""
    n = len(rows)
    c = movegen().expand(rows, torch.full((n,), 5, device=dev), with_rows=False)
    o = c.owner.long()
    k = torch.zeros(n * 8, device=dev).index_add_(0, torch.cat([o * 8 + c.kind.long() - 1, o * 8 + 4 + c.maxy.long() // 5]),
                                                  torch.ones(2 * len(o), device=dev)).view(n, 8)
    return torch.cat([(k >= 1).float(), (k >= 2).float(), k.clamp(max=8) / 4], 1).to(torch.bfloat16)


NLK = 27


@torch.no_grad()
def look_feat(rows, hold, q, now, sub=48):
    """Deadline inputs (idea and measurements: docs of the network study, m6_netstudy_*.py). d = index of the SECOND T in
    (hold, q1..q5): there a T must be placed, and a T can only be placed as a T-spin, so without a slot the game ends.
    [N, 27]: one-hot d (1..5, none); the same while no slot exists (now = slot exists); for d = 2..4 without a slot: after how
    many known pieces (1, 2, 3, never) a slot can exist, crossed with d, and the log2 count of such lines. The search stops
    at the first depth with a slot and follows at most `sub` boards per state from depth 2 on."""
    n = len(rows)
    a = torch.cat([(hold & 7)[:, None] == 5, q == 5], 1).long().cumsum(1) >= 2
    d = torch.where(a.any(1), a.byte().argmax(1), 6)
    f = torch.zeros(n, NLK, device=dev)
    ar = torch.arange(n, device=dev)
    f[ar, d - 1] = 1
    f[ar, 5 + d] = (~now).float()
    crit = torch.nonzero((d >= 2) & (d <= 4) & ~now).squeeze(1)
    if len(crit) == 0:
        return f.to(torch.bfloat16)
    dc, qc = d[crit], q[crit]
    first = torch.full((len(crit),), 3, device=dev)
    r, h, root = rows[crit], hold[crit], torch.arange(len(crit), device=dev)
    for k in range(3):
        if k:
            m = torch.nonzero((dc[root] >= k + 2) & (first[root] == 3)).squeeze(1)
            m = m[torch.argsort(root[m], stable=True)]                                           # children() is not grouped by state
            c = torch.bincount(root[m], minlength=len(crit))
            j = torch.arange(len(m), device=dev) - (torch.cumsum(c, 0) - c)[root[m]]
            c = c[root[m]]
            m = m[(c <= sub) | ((j * sub) // c != ((j - 1) * sub) // c)]                       # evenly spaced, no randomness
            r, h, root = r[m], h[m], root[m]
        if len(r) == 0:
            break
        o, r, h, _, _ = children(r, h, qc[root, k])
        root = root[o]
        if len(r) == 0:
            break
        cnt = torch.zeros(len(crit), device=dev).index_add_(
            0, root, (movegen().expand(r, torch.full((len(r),), 5, device=dev), with_rows=False).count > 0).float())
        first = torch.where((first == 3) & (cnt > 0), k, first)
        f[crit, 24 + k] = torch.log2(cnt + 1) / 6
    f[crit, 12 + (dc - 2) * 4 + first] = 1
    return f.to(torch.bfloat16)


@torch.no_grad()
def move_feats(rows, hold, q, look):
    """Inputs that need move generation: t_feat, then look_feat. They do not depend on the net: compute once, share."""
    t = t_feat(rows)
    return torch.cat([t, look_feat(rows, hold, q, t[:, :4].sum(1) > 0)], 1) if look else t


def monotone(z, heads, mode):
    """Logits with P_1 >= P_2 >= ... inside every head. min: running minimum; prod: P_n = product of conditional
    probabilities sigmoid(z_1..z_n) (returned as logits, so losses and callers do not change)."""
    if mode == "none":
        return z
    out = []
    for x in z.split([HEAD_DEFS[h][0] for h in heads], 1):
        if mode == "min":
            out.append(torch.cummin(x, 1).values)
        else:
            lp = torch.cumsum(F.logsigmoid(x), 1).clamp(max=-1e-7)
            out.append(lp - torch.log(-torch.expm1(lp)))
    return torch.cat(out, 1)


def violations(v):
    """Share of adjacent pairs (and of states) with P_{n+1} > P_n, and the size of the violations."""
    d = v[:, 1:NL] - v[:, :NL - 1]
    bad = d > 1e-6
    return {"pair_rate": bad.float().mean().item(), "state_rate": bad.any(1).float().mean().item(), "over_0.005": (d > .005).any(1).float().mean().item(),
            "mean_size": d[bad].mean().item() if bad.any() else 0.0, "max_size": d.max().clamp(min=0).item()}


# ------------------------------------------------ networks ------------------------------------------------
class Net(nn.Module):
    """arch: mlp    plain ReLU MLP; m5e weights load exactly (occ inputs start at 0)
             res    pre-norm residual MLP blocks (width -> width)
             row    row-pattern embeddings (absolute rows + rows relative to the lowest column) + res trunk
             conv   small 2-D convolution encoder over the board + res trunk"""

    def __init__(self, arch="mlp", width=1024, depth=4, heads=("any",), emb=192, chan=24, mono="none", tfeat=0, look=0):
        super().__init__()
        self.cfg = dict(arch=arch, width=width, depth=depth, heads=list(heads), emb=emb, chan=chan, mono=mono, tfeat=tfeat, look=look)
        self.arch = arch
        self.heads = list(heads)
        self.mono, self.tfeat, self.look = mono, tfeat, look
        nb = NBF + (NTF if tfeat else 0)
        if arch == "row":
            self.abs = nn.Embedding(20 * 1024, emb)
            self.rel = nn.Embedding(10 * 1024, emb)
            nn.init.normal_(self.abs.weight, std=0.1); nn.init.normal_(self.rel.weight, std=0.1)
            nb += 2 * emb
        if arch == "conv":
            self.cv = nn.ModuleList([nn.Conv2d(2, chan, 3, padding=1), nn.Conv2d(chan, chan, 3, padding=1), nn.Conv2d(chan, chan, 3, padding=1)])
            nb += chan * 200
        nb += NLK if look else 0
        self.inb = nn.Linear(nb, width)
        self.inq = nn.Linear(NQF, width, bias=False)
        self.mid = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
        if arch != "mlp":
            self.norm = nn.ModuleList(nn.LayerNorm(width) for _ in range(depth))
            for m in self.mid:
                m.weight.data.mul_(0.5)
        self.out = nn.Linear(width, sum(HEAD_DEFS[h][0] for h in heads))

    def board_in(self, rows, hold, g0, q, mf):
        x = board_feat(rows, hold, g0)
        if self.arch == "row":
            r = rows.long()
            y = torch.arange(20, device=dev)
            occh = (x[:, :10].float() * 20).round().amin(1).long()            # lowest column
            a = F.embedding_bag(r + y * 1024, self.abs.weight, mode="sum")      # no [N, 20, emb] tensor
            yy = occh[:, None] - 1 + torch.arange(10, device=dev)
            rr = torch.where(yy < 0, 1023, torch.where(yy > 19, 0, r.gather(1, yy.clamp(0, 19))))
            x = torch.cat([x, a, F.embedding_bag(rr + torch.arange(10, device=dev) * 1024, self.rel.weight, mode="sum")], 1)
        elif self.arch == "conv":
            occ = x[:, NB:NB + 200].reshape(-1, 1, 20, 10)
            hi = ((x[:, None, None, :10].float() * 20).round() >= torch.arange(1, 21, device=dev)[None, None, :, None]).float()   # below the surface
            c = torch.cat([occ, hi], 1)
            for i, m in enumerate(self.cv):
                y = F.relu(m(c))
                c = y if i == 0 else c + y
            x = torch.cat([x, c.flatten(1)], 1)
        if self.tfeat:
            x = torch.cat([x, move_feats(rows, hold, q, self.look) if mf is None else mf], 1)
        return self.inb(x)

    def forward(self, rows, hold, g0, q=None, qe=None, mf=None):
        """qe = self.inq(queue_feat) and mf = move_feats when already known."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = self.board_in(rows, hold, g0, q, mf) + (self.inq(queue_feat(g0, q)) if qe is None else qe)
            if self.arch == "mlp":
                x = F.relu(x)
                for m in self.mid:
                    x = F.relu(m(x))
            else:
                for m, n in zip(self.mid, self.norm):
                    x = x + m(F.relu(n(x)))
                x = F.relu(self.norm[-1](x))
        with torch.autocast("cuda", enabled=False):
            return monotone(self.out(x.float()), self.heads, self.mono)

    def load_m5e(self, path):
        """Exact warm start from the m5e / m5c2 plain MLP (1024 x 4)."""
        sd = torch.load(path, map_location=dev)
        w = sd["net.0.weight"]
        with torch.no_grad():
            self.inb.weight.zero_(); self.inq.weight.zero_()
            self.inb.weight[:, :NB] = w[:, :NB]
            if w.shape[1] > NB:
                self.inq.weight.copy_(w[:, NB:])
            self.inb.bias.copy_(sd["net.0.bias"])
            for i, m in enumerate(self.mid):
                m.weight.copy_(sd[f"net.{2 * i + 2}.weight"]); m.bias.copy_(sd[f"net.{2 * i + 2}.bias"])
            k = 2 * len(self.mid) + 2
            self.out.weight[:NL] = sd[f"net.{k}.weight"]; self.out.bias[:NL] = sd[f"net.{k}.bias"]


def load_net(path, which="ema"):
    ck = torch.load(path, map_location=dev)
    net = Net(**ck["cfg"]).to(dev)
    sd = ck[which]
    if sd["inb.weight"].shape[1] == net.inb.in_features - 1:                  # nets from before the hold lock input
        w = sd["inb.weight"]
        sd["inb.weight"] = torch.cat([w[:, :NBF - 1], torch.zeros_like(w[:, :1]), w[:, NBF - 1:]], 1)
    net.load_state_dict(sd)
    return net.eval()


def add_look(sd):
    """Weights of a net without the deadline inputs -> the same function with them (new columns 0)."""
    w = sd["inb.weight"]
    return {**sd, "inb.weight": torch.cat([w, torch.zeros(len(w), NLK, device=w.device)], 1)}


CHUNK = 65536
EVALS = 0


@torch.no_grad()
def child_values(net, owner, rows, hold, g1, q, sym=False, mf=None):
    """Net values [C, outputs] of children; g1 [N], q [N, 5] are per owner (the queue part is computed once per owner).
    sym: mean over the board and its mirror image (same true value, partly independent net error; twice the cost)."""
    global EVALS
    if sym:
        z = torch.zeros(len(rows), dtype=torch.long, device=dev)
        mr, mh = mirror(rows, hold, z, z)[:2]
        _, _, mg, mq = mirror(rows[:0], hold[:0], g1, q)
        return (child_values(net, owner, rows, hold, g1, q) + child_values(net, owner, mr, mh, mg, mq)) / 2
    EVALS += len(owner)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        qe = net.inq(queue_feat(g1, q))
    out = torch.empty(len(owner), net.out.out_features, device=dev)
    for i in range(0, len(owner), CHUNK):
        o = owner[i:i + CHUNK]
        out[i:i + CHUNK] = torch.sigmoid(net(rows[i:i + CHUNK], hold[i:i + CHUNK], g1[o], q[o], qe[o], None if mf is None else mf[i:i + CHUNK]))
    return out


def shift(v, kind, lines, heads=("any",)):
    """Child values -> value for the parent: a counting move reads layer n-1 (layer 0 = 1), per head."""
    parts, at = [], 0
    one = torch.ones(len(v), 1, device=dev)
    for h in heads:
        n, pred = HEAD_DEFS[h]
        x = v[:, at:at + n]
        parts.append(torch.where(pred(kind, lines)[:, None], torch.cat([one, x[:, :-1]], 1), x))
        at += n
    return parts[0] if len(parts) == 1 else torch.cat(parts, 1)


def prefilter(proxy, owner, rows, hold, kind, lines, g1, q, n, k, heads=("any",), mf=None):
    """Indices of the children worth a full evaluation: for EVERY layer the k best per owner by the small proxy net (union),
    plus one uniformly random child per owner. Second result: that random child per owner (-1 = none)."""
    global EVALS
    e = EVALS
    s = shift(child_values(proxy, owner, rows, hold, g1, q, mf=mf), kind, lines, heads)
    EVALS = e
    cnt = torch.bincount(owner, minlength=n)
    st = torch.cumsum(cnt, 0) - cnt
    keep = torch.zeros(len(owner), dtype=torch.bool, device=dev)
    ar = torch.arange(len(owner), device=dev)
    for i in range(s.shape[1]):
        srt = torch.argsort((owner << 30) + ((1 - s[:, i].double()) * (1 << 29)).long())
        keep[srt[ar - st[owner[srt]] < k]] = True
    has = cnt > 0
    rnd = srt[(st + (torch.rand(n, device=dev) * cnt).long().minimum(cnt - 1)).clamp(0, len(owner) - 1)]
    keep[rnd[has]] = True
    kept = torch.nonzero(keep).squeeze(1)
    where = torch.cumsum(keep, 0) - 1
    return kept, torch.where(has, where[rnd], -1)


def rowmax(owner, v, n):
    return torch.zeros(n, v.shape[1], device=dev).scatter_reduce_(0, owner[:, None].expand(-1, v.shape[1]), v, "amax")


def argbest(owner, score, n):
    """Index of the best child per owner (first one among ties), -1 without children. score must be > -inf."""
    m = torch.full((n,), -float("inf"), device=dev).scatter_reduce_(0, owner, score, "amax")
    hit = torch.nonzero(score == m[owner]).squeeze(1)
    best = torch.full((n,), len(owner), dtype=torch.long, device=dev).scatter_reduce_(0, owner[hit], hit, "amin")
    return torch.where(best == len(owner), -1, best)


@torch.no_grad()
def backup_full(net, rows, hold, g0, q, heads=("any",), chunk=8192, sym=False):
    """Exact one-step Bellman backup (mean over every reveal). [N, outputs]"""
    out = []
    for i in range(0, len(rows), chunk):
        r_, h_, g_, q_ = rows[i:i + chunk], hold[i:i + chunk], g0[i:i + chunk], q[i:i + chunk]
        n = len(r_)
        o, cr, ch, kd, ln = children(r_, h_, q_[:, 0])
        g1, b = bag_after(g_, q_[:, 0]), tail(g_, q_)
        s, p = torch.nonzero((b[:, None] >> AR7) & 1, as_tuple=True)          # (state, reveal) pairs
        first = torch.cumsum(POP[b], 0) - POP[b]
        cnt = POP[b][o]
        rep = torch.repeat_interleave(torch.arange(len(o), device=dev), cnt)
        j = torch.arange(len(rep), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rep]
        pair = first[o[rep]] + j
        v = shift(child_values(net, pair, cr[rep], ch[rep], g1[s], torch.cat([q_[s, 1:], p[:, None]], 1), sym), kd[rep], ln[rep], heads)
        m = rowmax(pair, v, len(s))
        out.append(torch.zeros(n, m.shape[1], device=dev).index_add_(0, s, m) / POP[b][:, None])
    return torch.cat(out)


MIRP = torch.tensor([0, 2, 1, 3, 6, 5, 4, 7, 8, 10, 9, 11, 14, 13, 12, 15], device=dev)


def mirror(rows, hold, g0, q):
    """Left-right mirror image: the move sets are exactly symmetric (J<->L, S<->Z)."""
    b, o = rows.int(), torch.zeros_like(rows, dtype=torch.int32)
    for x in range(10):
        o |= ((b >> x) & 1) << (9 - x)
    g = (g0 & 0b0101001) | (g0 >> 1 & 1) << 2 | (g0 >> 2 & 1) << 1 | (g0 >> 4 & 1) << 6 | (g0 >> 6 & 1) << 4
    return o.short(), MIRP[hold], g, MIRP[q]


# ------------------------------------------------ test-shape split (same as m5b/m5c2 is_test) ------------------------------------------------
def _lsr(k, s):
    return (k >> s) & ((1 << (64 - s)) - 1)


def is_test(rows):
    occ = (rows.int()[:, :, None] >> BITS) & 1
    h = (occ * YS[None, :, None]).amax(1).long()
    mn = h.amin(1)
    below = occ.gather(1, (h - 2).clamp(min=0)[:, None, :]).squeeze(1)
    roof = (((h >= 2) & (below == 0)).long() << BITS).sum(1)
    k = torch.zeros(len(rows), dtype=torch.long, device=dev)
    for x in range(10):
        k = k * 1000003 + (h[:, x] - mn)
    k = k * 1000003 + roof
    k = k ^ _lsr(k, 29)
    k = k * (0xBF58476D1CE4E5B9 - (1 << 64))
    k = k ^ _lsr(k, 32)
    return ((_lsr(k, 1) % 500) * 2 + (k & 1)) < 100


def held_out(rows):
    """Mirror-closed test split: the board or its mirror image has a test shape. Training must skip all of these, because
    is_test alone is not mirror invariant (about 10% of the train shapes have a test-shape mirror)."""
    z = torch.zeros(len(rows), dtype=torch.long, device=dev)
    return is_test(rows) | is_test(mirror(rows, z, z, z)[0])


# ------------------------------------------------ players for evaluation ------------------------------------------------
def make_sequences(bag0, forced, length, seed):
    """Piece per draw and bag set after it; the first forced.shape[1] draws are given. Same seed = same pieces."""
    gen = torch.Generator(device=dev).manual_seed(seed)
    seq = torch.empty(len(bag0), length, dtype=torch.uint8, device=dev)
    aft = torch.empty(len(bag0), length, dtype=torch.uint8, device=dev)
    g = bag0
    for t in range(length):
        p = draw(g, gen)
        if t < forced.shape[1]:
            p = forced[:, t]
        g = bag_after(g, p)
        seq[:, t], aft[:, t] = p, g
    return seq, aft


@torch.no_grad()
def pick_greedy(net, rows, hold, need, sq, af, deeper=0, margin=0.03, sym=False):
    """One decision. sq/af [N, >=6]: current + 5 next pieces and bag sets. deeper = K > 0: the K best children within
    `margin` of the best are valued by one full backup (the 7th piece is averaged, never looked at)."""
    n = len(rows)
    o, cr, ch, kd, ln = children(rows, hold, sq[:, 0])
    if len(o) == 0:
        return torch.full((n,), -1, device=dev), None, torch.zeros(n, device=dev)
    q = sq[:, 1:6]
    v = shift(child_values(net, o, cr, ch, af[:, 0], q, sym)[:, :NL], kd, ln)
    sc = v.gather(1, need[o][:, None] - 1).squeeze(1)
    if deeper:
        best = torch.zeros(n, device=dev).scatter_reduce_(0, o, sc, "amax")
        cand = torch.nonzero((sc >= best[o] - margin) & (best[o] < 1)).squeeze(1)
        cand = cand[torch.argsort(sc[cand], descending=True, stable=True)]
        cand = cand[torch.argsort(o[cand], stable=True)]
        oc = o[cand]
        cnt = torch.bincount(oc, minlength=n)
        rank = torch.arange(len(oc), device=dev) - (torch.cumsum(cnt, 0) - cnt)[oc]
        keep = cand[(rank < deeper) & (cnt[oc] > 1)]
        single = cand[cnt[oc] == 1]
        sc2 = torch.full_like(sc, -1.0)
        sc2[sc >= 1] = 1.0
        sc2[single] = sc[single]
        if len(keep):
            ok = o[keep]
            w = torch.cat([backup_full(net, cr[k], ch[k], af[o[k], 0], q[o[k]], net.heads, 4096, sym)[:, :NL] for k in keep.split(16384)])
            sc2[keep] = shift(w, kd[keep], ln[keep]).gather(1, need[ok][:, None] - 1).squeeze(1)
        sc = torch.where(sc2 >= 0, sc2 + 1e-6 * sc, sc2)
    b = argbest(o, sc, n)
    val = torch.where(b >= 0, sc[b.clamp(min=0)], 0.0).clamp(0, 1)
    return b, (cr, ch, kd), val


class OldNet(nn.Module):
    """m5c2 net (no queue input), used by the old beam policies."""

    def __init__(self, path):
        super().__init__()
        self.n = Net().to(dev)
        self.n.load_m5e(path)
        self.eval()

    @torch.no_grad()
    def value(self, rows, hold, g):
        global EVALS
        EVALS += len(rows)
        z = torch.zeros((), device=dev)
        return torch.cat([torch.sigmoid(self.n(rows[i:i + CHUNK], hold[i:i + CHUNK], g[i:i + CHUNK], qe=z)) for i in range(0, len(rows), CHUNK)])


_HW = torch.from_numpy(np.random.default_rng(7).integers(1, 2 ** 62, 22, dtype=np.int64) | 1).to(dev)


@torch.no_grad()
def pick_beam(net, rows, hold, need, sq, af, depth, beam, sym=False, inner=None, top=32, leaves=None):
    """Beam search over the visible pieces: bBdD of m5c_mc_lookahead_deep.decide. OldNet: the old policy (leaf value of a
    player without preview). Net: leaves see the part of the queue that is still visible, later pieces are masked, so
    unrevealed pieces are never looked at; the leaf value is the expectation over them.
    leaves: a dict that receives the positions after the last ply valued by `net` (searches decided earlier have none).
    inner: a small net that ranks every ply; `net` then values only the `top` best leaves of the last ply per state."""
    n = len(rows)
    fr, fh, froot, frem, ffirst = rows, hold, torch.arange(n, device=dev), need, None
    choice = torch.full((n,), -1, dtype=torch.long, device=dev)
    val = torch.zeros(n, device=dev)
    done = torch.zeros(n, dtype=torch.bool, device=dev)
    c0 = None
    for k in range(depth + 1):
        if len(froot) == 0:
            break
        o, cr, ch, kd, _ = children(fr, fh, sq[froot, k])
        if len(o) == 0:
            break
        root = froot[o]
        crem = frem[o] - (kd != 0).long()
        if isinstance(net, OldNet):
            v = net.value(cr, ch, af[root, k])
        else:
            q = torch.cat([sq[:, k + 1:6], torch.full((n, k), 7, dtype=torch.long, device=dev)], 1)
            mf = move_feats(cr, ch, q[root], net.look) if inner is not None else None
            v = child_values(net if inner is None else inner, root, cr, ch, af[:, k], q, sym, mf)[:, :NL]
        sc = torch.where(crem <= 0, 1.0, v.gather(1, (crem - 1).clamp(min=0)[:, None]).squeeze(1))
        if inner is not None and k == depth:
            z = torch.argsort(sc, descending=True, stable=True)
            z = z[torch.argsort(root[z], stable=True)]
            c = torch.bincount(root, minlength=n)
            z = z[torch.arange(len(z), device=dev) - (torch.cumsum(c, 0) - c)[root[z]] < top]
            w = child_values(net, root[z], cr[z], ch[z], af[:, k], q, sym, mf[z])[:, :NL]
            w = torch.where(crem[z] <= 0, 1.0, w.gather(1, (crem[z] - 1).clamp(min=0)[:, None]).squeeze(1))
            sc = torch.full_like(sc, -1.0)
            sc[z] = w
            if leaves is not None:                                 # the leaves of the last ply that `net` valued, best first per state
                y = torch.argsort(w, descending=True, stable=True)
                y = y[torch.argsort(root[z[y]], stable=True)]
                y = y[~done[root[z[y]]]]
                leaves.update(root=root[z[y]], rows=cr[z[y]], hold=ch[z[y]], need=crem[z[y]], value=w[y])
        if k == 0:
            c0, first = (cr, ch, kd), torch.arange(len(o), device=dev)
        else:
            first = ffirst[o]
        b = argbest(root, sc, n)
        upd = (b >= 0) & ~done
        choice[upd] = first[b[upd]]
        val[upd] = sc[b[upd]]
        hit = torch.zeros(n, dtype=torch.bool, device=dev)
        hit[root[crem <= 0]] = True
        done |= hit
        if k == depth:
            break
        sub = torch.nonzero(~done[root]).squeeze(1)
        if len(sub) == 0:
            break
        key = (cr[sub].long() * _HW[:20]).sum(1) + ch[sub] * _HW[20] + crem[sub] * _HW[21]
        key = key ^ (root[sub] * 0x9E3779B97F4A7C1)
        i = torch.argsort(key)                                    # distinct (root, state): keep one
        kk = key[i]
        sub = sub[i[torch.cat([torch.ones(1, dtype=torch.bool, device=dev), kk[1:] != kk[:-1]])]]
        sub = sub[torch.argsort(sc[sub], descending=True, stable=True)]
        sub = sub[torch.argsort(root[sub], stable=True)]
        rs = root[sub]
        cnt = torch.bincount(rs, minlength=n)
        sub = sub[(torch.arange(len(rs), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rs]) < beam]
        fr, fh, froot, frem, ffirst = cr[sub], ch[sub], root[sub], crem[sub], first[sub]
    return choice, c0, val


@torch.no_grad()
def pick_spec(net, rows, hold, need, sq, af, spec, inner=None, top=32, lo=-1.0, hi=0.99, load=16000, stat=None):
    """Beam search with a width that follows the need: spec "4:3>16:5" (or 4:3+16:5: cmd.exe eats the >) = width 4, depth 3 for every state, then width 16, depth 5
    for the states whose value is still between lo and hi (default: everything that is not almost sure; a state that looks lost
    to the narrow search is often not: measured -0.067 at P_2 on tall boards with lo = 0.02). One stage = pick_beam. Same result as pick_beam (move, children, value).
    load: states x width per call of pick_beam (memory). stat: list that receives the number of states of every stage."""
    st = [tuple(map(int, x.split(":"))) for x in spec.replace("+", ">").split(">")]
    if len(st) == 1:
        return pick_beam(net, rows, hold, need, sq, af, st[0][1], st[0][0], inner=inner, top=top)
    n = len(rows)
    o, cr, ch, kd, _ = children(rows, hold, sq[:, 0])
    by = torch.argsort(o, stable=True)                            # k-th child of a state -> index
    cnt = torch.bincount(o, minlength=n)
    first = torch.cumsum(cnt, 0) - cnt
    b, v = torch.full((n,), -1, dtype=torch.long, device=dev), torch.zeros(n, device=dev)
    idx = torch.arange(n, device=dev)
    for w, d in st:
        if stat is not None:
            stat.append(len(idx))
        for k in idx.split(max(load // w, 1)):
            j, c, x = pick_beam(net, rows[k], hold[k], need[k], sq[k], af[k], d, w, inner=inner, top=top)
            v[k] = x
            if c is None:
                continue
            o2 = children(rows[k], hold[k], sq[k, 0])[0]
            pos = torch.empty_like(o2)                            # rank of every child inside its state
            by2 = torch.argsort(o2, stable=True)
            c2 = cnt[k]
            pos[by2] = torch.arange(len(o2), device=dev) - (torch.cumsum(c2, 0) - c2)[o2[by2]]
            ok = j >= 0
            b[k[ok]] = by[first[k[ok]] + pos[j[ok]]]
        idx = torch.nonzero((v > lo) & (v < hi)).squeeze(1)
        if len(idx) == 0:
            break
    return b, (cr, ch, kd), v


@torch.no_grad()
def play(pick, rows, hold, need, seq, aft, cap=300, block=32768):
    """Plays every episode to `need` T-spins (1), a dead end or `cap` moves (0). pick(rows, hold, need, sq, af).
    Returns success [E], value of the first decision [E], moves [E], cap share."""
    E = len(rows)
    rows, hold, need = rows.clone(), hold.clone(), need.clone()
    pos = torch.zeros(E, dtype=torch.long, device=dev)
    win = torch.zeros(E, dtype=torch.bool, device=dev)
    first = torch.zeros(E, device=dev)
    act = torch.arange(E, device=dev)
    k6 = torch.arange(6, device=dev)
    for t in range(cap):
        if len(act) == 0:
            break
        nxt = []
        for a in act.split(block):
            ix = t + k6
            b, c, val = pick(rows[a], hold[a], need[a], seq[a][:, ix].long(), aft[a][:, ix].long())
            if t == 0:
                first[a] = val
            ok = b >= 0
            a, b = a[ok], b[ok]
            if len(a) == 0:
                continue
            rows[a], hold[a] = c[0][b], c[1][b]
            need[a] -= (c[2][b] != 0).long()
            pos[a] = t + 1
            w = need[a] <= 0
            win[a[w]] = True
            nxt.append(a[~w])
        act = torch.cat(nxt) if nxt else act[:0]
    return win, first, pos, len(act) / E


def evaluate(pick, starts, episodes, seed=1, groups=("real", "pool_high", "pool_easy"), cap=300, block=32768, targets=(1, 2, 3, 4, 5), detail=False):
    """Played rate and first value per group; every policy sees the same pieces for the same seed.
    SE = Monte Carlo error for the fixed start set."""
    res, per = {}, {}
    for gi, g in enumerate(groups):
        d = {k: torch.from_numpy(starts[f"{g}_{k}"]).to(dev) for k in ("rows", "hold", "bag0", "win", "w")}
        S = len(d["rows"])
        w = d["w"].double() / d["w"].sum()
        ep = torch.arange(S, device=dev).repeat_interleave(episodes)
        out = {}
        for n in targets:
            seq, aft = make_sequences(d["bag0"][ep], d["win"][ep], cap + 8, seed * 1000 + gi * 10 + n)
            ok, first, pos, capped = play(pick, d["rows"][ep].short(), d["hold"][ep], torch.full((len(ep),), n, device=dev), seq, aft, cap, block)
            pl = ok.double().view(S, episodes).mean(1)
            pv = first.double().view(S, episodes).mean(1)
            se = ((w ** 2 * pl * (1 - pl) / max(episodes - 1, 1)).sum()).sqrt()
            out[f"P{n}"] = {"pred": round((w * pv).sum().item(), 4), "played": round((w * pl).sum().item(), 4), "se": round(se.item(), 4),
                            "gap": round((w * (pv - pl)).sum().item(), 4), "moves": round(pos.double().mean().item(), 1), "cap": round(capped, 4)}
            per[f"{g}_P{n}"] = (pl.cpu().numpy(), pv.cpu().numpy())
        res[g] = out
    return (res, per) if detail else res


def load_starts():
    return dict(np.load(os.path.join(M6, "starts.npz")))
