"""Fast versions of the hot parts of the M6 loop (kernels: m6_kernels/m6_fast.cu). Same quantities as m6_common.py.

Why: the original loop spends its time in thousands of small torch calls and ~1000 host syncs per segment, not in
the nets or the move generator. Here one kernel replaces each chain, children of a state are contiguous (same order inside a
state), and a move needs 3 syncs: number of children, of critical states, of kept children.

In m6_gpu_fvi.py, right before the main loop:   import m6_fast; m6_fast.install(globals())
This replaces segment, store, train_step, C.move_feats, C.child_values and C.children. Only C.move_feats:   C.move_feats = m6_fast.move_feats
"""
import ctypes
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m6_kernels import Kernels  # noqa: E402

dev = torch.device("cuda")
NAMES = ["tfeatK", "lookStartK", "lookLocksK", "lookRestK", "lookReachK", "lookNextK", "lookMoveK",
         "childCountK", "childEmitK", "inputK", "filterK", "keptK", "chooseK", "embedK", "normK", "headK", "queueK", "endK", "nextK", "lambdaK", "lossK",
         "normFwdK", "normBackK", "embedBackK",
         "deepPickK", "deepListK", "deepPutK", "revealCountK", "revealK", "backupK"]
_k = None
ERR = None                                                # error bits of all kernels since the last check()


def kernels():
    global _k, ERR, LOG, H20, D10, BAG, MIR
    if _k is None:
        _k = Kernels(NAMES)
        ERR = torch.zeros(1, dtype=torch.int32, device=dev)
        bf = torch.bfloat16
        H20 = torch.arange(21, device=dev).to(bf) / 20
        D10 = torch.arange(-20, 21, device=dev).to(bf) / 10
        i7 = torch.arange(128, device=dev)[:, None] >> torch.arange(7, device=dev) & 1
        BAG = torch.cat([i7.float(), i7.sum(1, keepdim=True) / 7], 1).to(bf)
        r = torch.arange(1024, device=dev)
        MIR = sum((r >> x & 1) << (9 - x) for x in range(10)).short()
        LOG = (torch.log2(torch.arange(8193, device=dev).float() + 1) / 6).to(torch.bfloat16)
    return _k


def check():
    """One host sync: raises if a kernel met a board with more than 40 T-spins or rows with bits above column 9."""
    if ERR is not None and ERR.item():
        raise RuntimeError(f"m6_fast kernels: error bits {ERR.item()}")


ROOTS = 4096                                              # states per look-ahead chunk
CAP = ROOTS * 48 * 40                                     # children of one level of a chunk (30 bits of the code are used)


@torch.no_grad()
def look_ahead(rows, hold, q, crit, out, sub=48, workers=1 << 16):
    """Fills the look-ahead columns of `out` for the states `crit`."""
    K = kernels()
    child, some = (torch.empty(CAP, dtype=torch.int32, device=dev) for _ in range(2))
    for root in crit.split(ROOTS):
        R = len(root)
        mem = torch.empty(R * (4 + 72 + 48 + 2 * 48 * 11), dtype=torch.int32, device=dev)
        K("lookStartK", R, rows, hold, root, R, mem)
        for k in range(3):
            c = torch.zeros(4, dtype=torch.int32, device=dev)
            K("lookLocksK", R * 2 * (48 if k else 1), q, R, k, mem, child, CAP, c[:1], ERR)
            K("lookRestK", workers, q, R, k, mem, child, CAP, c[:1], c[1:2], some, c[2:3], workers)
            K("lookReachK", workers, q, R, k, mem, some, c[2:3], c[3:], workers)
            K("lookNextK", R, q, hold, 51, sub, LOG, len(LOG), R, k, mem, out)
            if k < 2:
                K("lookMoveK", R * 48, q, R, k, mem)


@torch.no_grad()
def move_feats(rows, hold, q, look, sub=48, chunk=1 << 18):
    """m6_common.move_feats: [N, 24] or [N, 51] bfloat16. One host sync per chunk (number of critical states)."""
    K = kernels()
    n, width = len(rows), 51 if look else 24
    out = torch.empty(n, width, dtype=torch.bfloat16, device=dev)
    rows, hold8, q8 = rows.contiguous(), hold.to(torch.uint8), q.to(torch.uint8).contiguous()
    for i in range(0, n, chunk):
        r, h, p, o = rows[i:i + chunk], hold8[i:i + chunk], q8[i:i + chunk], out[i:i + chunk]
        m = len(r)
        crit, nc = torch.empty(m, dtype=torch.int32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev)
        slots = torch.empty(40, m, dtype=torch.int32, device=dev)
        K("tfeatK", m, r, h, p, m, width, slots, o, crit, nc, ERR)
        if look:
            look_ahead(r, h, p, crit[:nc.item()], o, sub)
    return out


# ------------------------------------------------ pieces of a self-play move ------------------------------------------------
@torch.no_grad()
def children(rows, hold, cur):
    """m6_common.children with the children of a state contiguous. hold, cur uint8 [N].
    Returns start [N] int64, cnt [N], owner int32, rows, hold uint8, kind, lines."""
    K, n = kernels(), len(rows)
    slots = torch.empty(40, 2 * n, dtype=torch.int32, device=dev)
    num = torch.empty(3 * n, dtype=torch.int32, device=dev)
    K("childCountK", 3 * n, rows, hold, cur, n, slots, num, ERR)
    end = torch.cumsum(num, 0)
    at, C = end - num, end[-1].item()
    new = lambda t, *s: torch.empty((C, *s), dtype=t, device=dev)  # noqa: E731
    owner, out, kind, lines, h = new(torch.int32), new(torch.int16, 20), new(torch.uint8), new(torch.uint8), new(torch.uint8)
    if C:
        K("childEmitK", 3 * n, rows, hold, cur, n, slots, num, at, owner, out, kind, new(torch.int8), lines, new(torch.int16), h, ERR)
    return at[::3].contiguous(), num.view(-1, 3).sum(1, dtype=torch.int32), owner, out, h, kind, lines


def net_input(rows, hold, g, owner, mf, idx=None, gap=0, emb=False, twin=0, q=None):
    n = (2 * twin or len(rows)) if idx is None else len(idx)
    nmf = mf.shape[1] if mf is not None else 0
    x = torch.empty(n, 356 + gap + nmf, dtype=torch.bfloat16, device=dev)
    e = torch.empty(n, 30, dtype=torch.int32, device=dev) if emb else None
    kernels()("inputK", n, rows, hold, g, owner, mf, nmf, idx, n, gap, H20, D10, BAG, twin, q, x, e)
    return x, e


def counts_table(C, heads):
    """counts[kind * 8 + lines][layer] for the shift in headK / lambdaK, and the first-layer flags of the heads."""
    kd, ln = torch.arange(40, device=dev) // 8, torch.arange(40, device=dev) % 8
    size = [C.HEAD_DEFS[h][0] for h in heads]
    t = torch.cat([C.HEAD_DEFS[h][1](kd, ln)[:, None].expand(-1, k) for h, k in zip(heads, size)], 1).to(torch.uint8).contiguous()
    return t, torch.tensor([int(i == 0) for k in size for i in range(k)], dtype=torch.int32, device=dev)


def queue_step(g0, q, u=None):
    """u [n] uniform: draws the unknown 6th piece. Returns g1, q2 (uint8) and queue_feat(g1, q2) (bfloat16)."""
    n = len(g0)
    g1, q2 = (torch.empty_like(g0), torch.empty_like(q)) if u is not None else (g0, q)
    f = torch.empty(n, 43, dtype=torch.bfloat16, device=dev)
    kernels()("queueK", n, g0, q, u, n, BAG, g1, q2, f)
    return g1, q2, f


class Frozen:
    """Inference copy of a Net (arch mlp or row): weights cast to bfloat16 once, dense input from net_input, and the
    element-wise layers fused (normK, headK). Layer norms are summed in another order than torch's: values differ from
    Net.forward by bfloat16 rounding only."""

    def __init__(self, C, net):
        assert net.arch in ("mlp", "row") and net.inb.out_features % 128 == 0 and net.inb.out_features <= 2048
        bf = lambda p: p.detach().to(torch.bfloat16)  # noqa: E731
        self.net, self.gap = net, 2 * net.abs.weight.shape[1] if net.arch == "row" else 0
        self.inb, self.inq = (bf(net.inb.weight), bf(net.inb.bias)), bf(net.inq.weight)
        self.mid = [(bf(m.weight), bf(m.bias)) for m in net.mid]
        self.norm = [(n.weight.detach(), n.bias.detach()) for n in net.norm] if net.arch == "row" else None
        self.counts, self.first = counts_table(C, net.heads)
        self.mode = ("none", "min", "prod").index(net.mono)

    @torch.no_grad()
    def __call__(self, rows, hold, g, qf, owner, mf, kind, lines, idx=None, chunk=65536, own=None, twin=0, q=None, share=False):
        """rows, hold, owner, mf, kind, lines per child (idx selects some), g and qf = queue_feat per state.
        C.shift(sigmoid values, kind, lines) [n, outputs].
        own [n]: row of qf for every row of idx (default: the owner of the child). twin, q: see inputK. share: the first
        layer is computed once per child (mlp only) because many rows of idx use the same child."""
        net, K = self.net, kernels()
        w, nout = net.inb.out_features, net.out.out_features
        qe = F.linear(qf, self.inq)
        n = len(rows) if idx is None else len(idx)
        out = torch.empty(n, nout, device=dev)
        if idx is None and n > chunk:
            idx = torch.arange(n, dtype=torch.int32, device=dev)
        if share:
            assert net.arch == "mlp"
            y0 = F.linear(net_input(rows, hold, g, owner, mf, None, 0, False, twin, q)[0], *self.inb)
            for i in range(0, n, chunk):
                ix = idx[i:i + chunk]
                m = len(ix)
                buf = torch.empty(m, w, dtype=torch.bfloat16, device=dev)
                K("normK", m * 128, y0, ix, qe, own[i:i + chunk], m, w, None, None, buf)
                for a in self.mid:
                    buf = F.relu_(F.linear(buf, *a))
                K("headK", m * 128, buf, None, m, w, None, None, net.out.weight, net.out.bias, nout, self.first, self.mode, kind, lines, ix, self.counts, out[i:i + chunk])
            return out
        for i in range(0, n, chunk):
            ix = None if idx is None else idx[i:i + chunk]
            x, e = net_input(rows, hold, g, owner, mf, ix, self.gap, self.gap > 0, twin, q)
            m = len(x)
            if self.gap:
                K("embedK", m * self.gap, e, m, self.gap // 2, net.abs.weight, net.rel.weight, x, x.shape[1])
            y = F.linear(x, *self.inb)
            h, buf = qe, torch.empty_like(y)
            hi = own[i:i + chunk] if own is not None else owner if ix is None else owner.index_select(0, ix)
            if net.arch == "mlp":
                K("normK", m * 128, y, None, h, hi, m, w, None, None, buf)
                for a in self.mid:
                    buf = F.relu_(F.linear(buf, *a))
                last, h, gb = buf, None, (None, None)
            else:
                for a, (ga, be) in zip(self.mid, self.norm):
                    K("normK", m * 128, y, None, h, hi, m, w, ga, be, buf)
                    h, hi = F.linear(buf, *a), None
                last, gb = y, self.norm[-1]
            K("headK", m * 128, last, h, m, w, *gb, net.out.weight, net.out.bias, nout, self.first, self.mode, kind, lines, ix, self.counts, out[i:i + chunk])
        return out


def prefilter(s, start, cnt, k):
    assert k <= 32
    """Indices of the kept children (int32), their start and count per state, and the random child's position in them."""
    K, n = kernels(), len(cnt)
    keep = torch.empty(len(s), dtype=torch.uint8, device=dev)
    kc, rnd = torch.empty(n, dtype=torch.int32, device=dev), torch.empty(n, dtype=torch.int32, device=dev)
    K("filterK", n, s, s.shape[1], start, cnt, n, k, torch.rand(n, device=dev), keep, kc, rnd)
    end = torch.cumsum(kc, 0)
    idx = torch.empty(end[-1].item(), dtype=torch.int32, device=dev)
    K("keptK", n, keep, start, cnt, n, end - kc, rnd, idx)
    return idx, end - kc, kc, rnd


@torch.no_grad()
def deep_values(ema, prox, rows, hold, g0, q, topk, look, nout, chunk=4096):
    """m6_gpu_fvi.deep_values: mean over every reveal of the max over the moves of q1 (filtered by the proxy). Move features
    and the proxy's first layer are computed once per child: a reveal changes only the queue input and, when the revealed
    piece is the second T, the deadline flag."""
    K, out = kernels(), torch.empty(len(rows), nout, device=dev)
    for i in range(0, len(rows), chunk):
        r, h, g, p = rows[i:i + chunk], hold[i:i + chunk], g0[i:i + chunk], q[i:i + chunk]
        n = len(r)
        start, cnt, o, cr, ch, kd, ln = children(r, h, p[:, 0].contiguous())
        C = len(o)
        if not C:
            out[i:i + chunk] = 0
            continue
        known = torch.cat([p[:, 1:], torch.full((n, 1), 7, dtype=torch.uint8, device=dev)], 1)
        mf = move_feats(cr, ch, known.index_select(0, o), look)
        rev, pc = (torch.empty(n, dtype=torch.int32, device=dev) for _ in range(2))
        K("revealCountK", n, g, p, cnt, n, rev, pc)
        re, pe = torch.cumsum(rev, 0), torch.cumsum(pc, 0)
        s, np = torch.stack([re[-1], pe[-1]]).tolist()
        first = re - rev
        og, oq = torch.empty(s, dtype=torch.uint8, device=dev), torch.empty(s, 5, dtype=torch.uint8, device=dev)
        ostart, ocnt = torch.empty(s, dtype=torch.long, device=dev), torch.empty(s, dtype=torch.int32, device=dev)
        src, own = (torch.empty(np, dtype=torch.int32, device=dev) for _ in range(2))
        K("revealK", n, g, p, start, cnt, first, pe - pc, n, C, og, oq, ostart, ocnt, src, own)
        qf = queue_step(og, oq)[2]
        g1 = torch.empty(n, dtype=torch.uint8, device=dev)
        g1[:] = og[first]
        kd2, ln2 = torch.cat([kd, kd]), torch.cat([ln, ln])
        v = prox(cr, ch, g1, qf, o, mf, kd2, ln2, src, own=own, twin=C, q=p, share=True)
        kp, kstart, kcnt, _ = prefilter(v, ostart, ocnt, topk)
        v = ema(cr, ch, g1, qf, o, mf, kd2, ln2, src.index_select(0, kp), own=own.index_select(0, kp), twin=C, q=p)
        deep_values.evals += len(v)
        K("backupK", n, v, nout, kstart, kcnt, first, rev, n, out[i:i + chunk])
    return out


deep_values.evals = 0


def mirror(rows, hold, g0, q, C):
    """m6_common.mirror with a row table instead of ten shifts."""
    g = (g0 & 0b0101001) | (g0 >> 1 & 1) << 2 | (g0 >> 2 & 1) << 1 | (g0 >> 4 & 1) << 6 | (g0 >> 6 & 1) << 4
    return MIR[rows.long()], C.MIRP[hold], g, C.MIRP[q]


def grad_forward(C, net, x, e, qf):
    """Net.forward on a dense input [356 + move features] with gradients (same operations and types as the original)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if net.arch == "row":
            x = torch.cat([x[:, :356], F.embedding_bag(e[:, :20], net.abs.weight, mode="sum"),
                           F.embedding_bag(e[:, 20:], net.rel.weight, mode="sum"), x[:, 356:]], 1)
        x = net.inb(x) + net.inq(qf)
        if net.arch == "mlp":
            x = F.relu(x)
            for m in net.mid:
                x = F.relu(m(x))
        else:
            for m, n in zip(net.mid, net.norm):
                x = x + m(F.relu(n(x)))
            x = F.relu(net.norm[-1](x))
    return C.monotone(net.out(x.float()), net.heads, net.mono)


@torch.no_grad()
def set_grads(net, x, e, qf, y, first):
    """Sets .grad of every parameter for loss = mean BCE(monotone(net), y) (mono = prod) and returns the loss: what
    autograd does under bfloat16 autocast, with the element-wise layers fused. x: net_input with the gap filled."""
    K, bf, n, w, nout = kernels(), torch.bfloat16, len(x), net.inb.out_features, net.out.out_features
    row = net.arch == "row"
    lin = lambda a, m: F.linear(a, m.weight.to(bf), m.bias.to(bf) if m.bias is not None else None)  # noqa: E731

    def grads(m, d, a):                                       # d [n, out], a = input of the linear layer
        m.weight.grad = (d.T @ a).float()
        if m.bias is not None:
            m.bias.grad = d.sum(0, dtype=torch.float32)

    y0, saved = lin(x, net.inb).add_(lin(qf, net.inq)), []
    if row:
        h, cur = None, y0
        for l, nm in enumerate(net.norm):
            end = l == len(net.norm) - 1
            s, st = torch.empty_like(y0), torch.empty(n, 2, device=dev)
            u = torch.empty(n, w, dtype=torch.float32 if end else bf, device=dev)
            K("normFwdK", n * 128, cur, h, n, w, nm.weight, nm.bias, s, None if end else u, u if end else None, st)
            saved.append((s, st, u))
            cur, h = s, None if end else lin(u, net.mid[l])
        z = u
    else:
        u = F.relu_(y0)
        saved.append(u)
        for m in net.mid:
            u = F.relu_(lin(u, m))
            saved.append(u)
        z = u.float()
    o = F.linear(z, net.out.weight, net.out.bias)
    do, ls = torch.empty_like(o), torch.empty(n, device=dev)
    K("lossK", n, o, y, n, nout, first, do, ls)
    grads(net.out, do, z)
    d = do @ net.out.weight
    if row:
        acc = torch.empty(n, w, device=dev)
        for l in range(len(net.norm) - 1, -1, -1):
            nm, (s, st, u) = net.norm[l], saved[l]
            end = l == len(net.norm) - 1
            if not end:
                dh = acc.to(bf)
                grads(net.mid[l], dh, u)
                d = dh @ net.mid[l].weight.to(bf)
            nm.weight.grad, nm.bias.grad = torch.zeros(w, device=dev), torch.zeros(w, device=dev)
            K("normBackK", n * 128, s, st, None if end else d, d if end else None, n, w, nm.weight, nm.bias, int(end), acc, nm.weight.grad, nm.bias.grad)
        d = acc.to(bf)
    else:
        d = d.to(bf)
        for m, u, a in zip(reversed(net.mid), reversed(saved), reversed(saved[:-1])):
            d = d * (u > 0)
            grads(m, d, a)
            d = d @ m.weight.to(bf)
        d = d * (saved[0] > 0)
    grads(net.inb, d, x)
    grads(net.inq, d, qf)
    if row:
        ew = net.abs.weight.shape[1]
        net.abs.weight.grad, net.rel.weight.grad = torch.zeros_like(net.abs.weight), torch.zeros_like(net.rel.weight)
        dx = d @ net.inb.weight[:, 356:356 + 2 * ew].to(bf)
        K("embedBackK", n * 2 * ew, e, dx, n, ew, net.abs.weight.grad, net.rel.weight.grad)
    return ls.mean()


# ------------------------------------------------ the trainer's functions ------------------------------------------------
KNOWN = set("""tag hours wall init init_ckpt arch width depth heads deep deep_k deep_margin deep_topk beam beam_net beam_spec beam_top need5 hard off_layer actor fast look init_proxy topk sym mask
max_moves proxy mono tfeat mirror envs group seg lam tol eps_soft eps_uni tau reset ring reuse batch lr lr_end wd ema save_min log_min eval_min eval_eps
snap_min gpu_gb seed""".split())


def install(g):
    """Replaces segment, store and train_step in the globals `g` of m6_gpu_fvi.py (same arguments and results)."""
    C, A, E, R, S, HEADS, NL = g["C"], g["A"], g["E"], g["R"], g["S"], g["HEADS"], g["NL"]
    assert A.tfeat and not A.sym, "m6_fast covers --tfeat 1 --sym 0"
    kernels()
    C.move_feats = move_feats
    u8 = torch.uint8

    counts, first = counts_table(C, HEADS)
    NOUT = len(first)
    deep, beam = getattr(A, "deep", 0), getattr(A, "beam", 0)
    new = set(vars(A)) - KNOWN
    assert not new, f"m6_fast.install does not know the trainer options {sorted(new)}: check that segment / train_step do not need them, then add them to KNOWN"
    reference = C.child_values
    cache = {}

    def child_values(net, owner, rows, hold, g1, q, sym=False, mf=None):
        """C.child_values by the fused layers. The weights are cast again whenever the net has been updated."""
        if sym or not net.tfeat or net.arch not in ("mlp", "row") or not len(owner):
            return reference(net, owner, rows, hold, g1, q, sym, mf)
        C.EVALS += len(owner)
        if cache.get("updates") != g["updates"]:
            cache.clear()
            cache["updates"] = g["updates"]
        if id(net) not in cache:
            cache[id(net)] = Frozen(C, net), net                  # net: keeps the id valid
        o, h, q8 = owner.to(torch.int32), hold.to(u8), q.to(u8).contiguous()
        out = []
        for i in range(0, max(len(o), 1), 1 << 16):
            p = slice(i, i + (1 << 16))
            f = move_feats(rows[p], h[p], q8.index_select(0, o[p]), net.look) if mf is None else mf[p]
            out.append(cache[id(net)][0](rows[p].contiguous(), h[p], g1.to(u8), queue_step(g1.to(u8), q8)[2], o[p], f, None, None))
        return torch.cat(out)

    def grouped(rows, hold, cur):
        """C.children with the children of a state contiguous (the order inside a state is the same)."""
        _, _, o, r, h, k, l = children(rows.contiguous(), hold.to(u8), cur.to(u8))
        return o.long(), r, h.long(), k, l

    C.child_values, C.children = child_values, grouped
    if g.get("BEAM") is not None:                                # the old net without queue input
        old, zero = Frozen(C, g["BEAM"].n), torch.zeros(1, 43, dtype=torch.bfloat16, device=dev)

        def value(rows, hold, bag):
            C.EVALS += len(rows)
            return old(rows.contiguous(), hold.to(u8), bag.to(u8), zero, None, None, None, None, own=torch.zeros(len(rows), dtype=torch.int32, device=dev))

        g["BEAM"].value = value
    assert A.max_moves < 256

    @torch.no_grad()
    def segment(ix):
        K, n, seg = kernels(), len(ix), A.seg
        rows, hold, g0, q, need, done, age = (x[ix] if j == 0 else x[ix].to(u8) for j, x in enumerate(E))
        filt = A.topk and (g["updates"] > 1500 or A.init_proxy)
        ema, prox = Frozen(C, g["ema"]), Frozen(C, g["prox"]) if filt else None
        spare = g["fresh"](max(n * seg // 4, 256))                       # restarts of this segment, used in order
        spare = [spare[0].contiguous()] + [x.to(u8) for x in spare[1:5]]
        used = torch.zeros(1, dtype=torch.long, device=dev)
        M, W, CC = (torch.empty(seg, n, NOUT, device=dev) for _ in range(3))
        KB, LB = (torch.empty(seg, n, dtype=u8, device=dev) for _ in range(2))
        stat, st, aims = torch.zeros(4, dtype=torch.int32, device=dev), [], []
        for t in range(seg):
            st.append((rows, hold, g0, q))
            aims.append(need.clone())
            q1 = q[:, 0].contiguous()
            g1, q2, qf = queue_step(g0, q, torch.rand(n, device=dev))
            start, cnt, o, cr, ch, kd, ln = children(rows, hold, q1)
            mf, rnd, kp = move_feats(cr, ch, q2.index_select(0, o), A.look), None, None
            if beam:                                                     # index of the beam's move in the children
                bi = torch.nonzero(ix >= A.envs * (1 - beam)).squeeze(1)
                sq, a, af = torch.cat([q[bi], q2[bi, 4:]], 1).long(), g0[bi].long(), []
                for k in range(6):
                    a = C.bag_after(a, sq[:, k])
                    af.append(a)
                pick = C.pick_spec(g["ACTOR"][0] if g.get("ACTOR") else g["BEAM"] or g["ema"], rows[bi], hold[bi].long(), need[bi].long(), sq, torch.stack(af, 1), A.beam_spec, inner=g["ACTOR"][1] if g.get("ACTOR") else None if g["BEAM"] else g["prox"], top=A.beam_top)[0]
                sub = cnt[bi].long()                                     # pick counts through the children of all beam states
                bz = start[bi] + pick - (torch.cumsum(sub, 0) - sub)
                bi, bz = bi[pick >= 0], bz[pick >= 0]
                S["beam_bad"] += (o[bz] != bi).sum()
            if filt:
                kp, kstart, kcnt, rnd = prefilter(prox(cr, ch, g1, qf, o, mf, kd, ln), start, cnt, A.topk)
                start, cnt = kstart, kcnt
                g["kept"][0] += len(kp); g["kept"][1] += n
            force = None
            if beam:                                                     # the beam's move always gets a full evaluation
                if len(bz) and kp is not None:
                    old, kp = kp, torch.unique(torch.cat([kp, bz.int()]))
                    rnd = torch.where(rnd >= 0, torch.searchsorted(kp, old[rnd.clamp(min=0).long()]), -1).int()
                    bz = torch.searchsorted(kp, bz.int())
                    cnt = torch.bincount(o[kp], minlength=n).int()
                    start = torch.cumsum(cnt, 0) - cnt
            v = ema(cr, ch, g1, qf, o, mf, kd, ln, kp)
            C.EVALS += len(v)
            if filt:
                if t == 0 and g["iters"] % 50 == 0:                      # what the filter loses, on a sample
                    f = ema(cr, ch, g1, qf, o, mf, kd, ln)
                    C.EVALS += len(f)
                    S["miss_n"] += 1
                    S["miss"] += (C.rowmax(o.long(), f, n) - C.rowmax(o[kp].long(), v, n))[:, :NL].mean()
            if deep:
                pick, picked = torch.empty(n, A.deep_k, dtype=torch.int32, device=dev), torch.empty(n, dtype=torch.int32, device=dev)
                K("deepPickK", n, v, NOUT, start, cnt, ix, ctypes.c_longlong(math.ceil(A.envs * deep)), need, n, A.deep_k, float(A.deep_margin), pick, picked)
                end = torch.cumsum(picked, 0)
                nz = end[-1].item()
                if nz:
                    z, zc, zs = (torch.empty(nz, dtype=torch.int32, device=dev) for _ in range(3))
                    K("deepListK", n, pick, picked, end - picked, n, A.deep_k, kp, z, zc, zs)
                    before = deep_values.evals
                    w = deep_values(ema, prox or Frozen(C, g["prox"]), cr[zc], ch[zc], g1[zs], q2[zs], A.deep_topk, A.look, NOUT)
                    C.EVALS += deep_values.evals - before
                    w = C.shift(w, kd[zc], ln[zc], HEADS)
                    gain = torch.empty(n, device=dev)
                    K("deepPutK", n, v, NOUT, start, cnt, picked, end - picked, z, w, need, n, gain)
                    S["deep_n"] += nz; S["deep_gain"] += gain.sum()
            if beam and len(bz):                                         # layer `need`: only the beam's move counts
                ko = (o if kp is None else o.index_select(0, kp)).long()
                only = torch.zeros(n, dtype=torch.bool, device=dev)
                only[bi] = True
                only = only[ko]
                only[bz] = False
                nl = (need.long() - 1)[ko]
                sc = v.gather(1, nl[:, None])
                S["beam_loss"] += (C.rowmax(ko, sc, n)[bi, 0] - sc[bz, 0]).sum(); S["beam_n"] += len(bi)
                v.scatter_(1, nl[:, None], torch.where(only[:, None], 0.0, sc))
                force = torch.full((n,), -1, dtype=torch.int32, device=dev)
                force[bi] = bz.int()
            b, bb, re = (torch.empty(n, dtype=torch.int32, device=dev) for _ in range(3))
            K("chooseK", n, v, NOUT, start, cnt, n, need, torch.rand(n, device=dev), torch.rand(len(v), device=dev), rnd, force,
              float(A.eps_uni), float(A.eps_soft), float(A.tau), float(A.tol), b, M[t], W[t], CC[t])
            K("endK", n, b, kp, kd, ln, n, NOUT, float(A.reset), A.max_moves, NL, torch.rand(2 * n, device=dev), need, done, age, CC[t], bb, KB[t], LB[t], re, stat)
            rank = torch.cumsum(re, 0)
            rows, hold, g0, q = torch.empty_like(rows), torch.empty_like(hold), torch.empty_like(g0), torch.empty_like(q)
            K("nextK", n, bb, re, rank, used, n, ctypes.c_longlong(len(spare[0])), cr, ch, g1, q2, *spare, rows, hold, g0, q, need, done, age)
            used = used + rank[-1:]
        for x, y in zip(E, (rows, hold, g0, q, need, done, age)):
            x[ix] = y.to(x.dtype)
        Y = torch.empty(seg, n, NOUT, device=dev)
        K("lambdaK", n, M, CC, W, KB, LB, counts, first, seg, n, NOUT, float(A.lam), Y)
        S["n"] += seg * n
        for k, x in zip(("dead", "won", "reset", "cut"), stat.unbind()):
            S[k] += x
        ys, ms = Y.view(-1, NOUT), M.view(-1, NOUT)
        g["AIMS"] = torch.cat(aims)                                      # layer the player aimed at, per returned state
        S["adj"] += (ys - ms)[:, :NL].mean().double() * len(ys)
        S["mean1"] += ys[:, 0].sum(); S["mean5"] += ys[:, NL - 1].sum()
        return [torch.cat([s[i] for s in st]) for i in range(4)] + [ys]

    @torch.no_grad()
    def store(rows, hold, g0, q, y):
        k = torch.nonzero(~(C.is_test(rows) | C.is_test(MIR[rows.long()])) | (rows == 0).all(1)).squeeze(1)
        i = (g["rp"] + torch.arange(len(k), device=dev)) % A.ring
        for name, x in (("rows", rows), ("hold", hold), ("g0", g0), ("q", q), ("y", y)):
            R[name][i] = x[k].to(R[name].dtype)
        g["rp"], g["rn"] = (g["rp"] + len(k)) % A.ring, min(A.ring, g["rn"] + len(k))
        return len(k)

    ready = []                                               # prepared batches (inputs, targets)

    @torch.no_grad()
    def prepare(k):
        """k batches at once: the inputs do not depend on the net, and one large call costs about as much as one small one."""
        n, net = k * A.batch, g["net"]
        i = torch.randint(g["rn"], (n,), device=dev)
        x = [R["rows"][i], R["hold"][i], R["g0"][i], R["q"][i]]
        if A.mask:
            vis = torch.where(torch.rand(n, device=dev) < A.mask, torch.randint(0, 5, (n,), device=dev), 5)
            x[3] = torch.where(torch.arange(5, device=dev) < vis[:, None], x[3], 7).to(u8)
        if A.mirror:                                            # the second half of every batch
            m = torch.arange(n, device=dev) % A.batch >= A.batch // 2
            y = mirror(x[0], *(v.long() for v in x[1:]), C)
            x = [torch.where(m.view(-1, *[1] * (u.ndim - 1)), v.to(u.dtype), u) for u, v in zip(x, y)]
        mf = move_feats(x[0], x[1], x[3], A.look)
        gap = 2 * net.abs.weight.shape[1] if net.arch == "row" else 0
        d, e = net_input(x[0], x[1], x[2], None, mf, emb=gap > 0)
        qf = queue_step(x[2], x[3])[2]
        ready.extend(zip(d.split(A.batch), e.split(A.batch) if gap else [None] * k, qf.split(A.batch), R["y"][i].split(A.batch)))

    def train_step(lr):
        net, prox, ema, opt, popt = (g[k] for k in ("net", "prox", "ema", "opt", "popt"))
        if not ready:
            prepare(max(1, min(8, int(g["debt"]))))
        d, e, qf, y = ready.pop()
        if net.mono == "prod" and prox.arch == "mlp" and net.arch in ("mlp", "row"):
            ploss = set_grads(prox, d, None, qf, y, first)
            if net.arch == "row":
                with torch.no_grad():
                    w = net.abs.weight.shape[1]
                    x = torch.empty(len(d), d.shape[1] + 2 * w, dtype=d.dtype, device=dev)
                    x[:, :356], x[:, 356 + 2 * w:] = d[:, :356], d[:, 356:]
                    kernels()("embedK", len(d) * 2 * w, e, len(d), w, net.abs.weight, net.rel.weight, x, x.shape[1])
            else:
                x = d
            loss = set_grads(net, x, e, qf, y, first)
        else:
            opt.zero_grad(set_to_none=True); popt.zero_grad(set_to_none=True)
            ploss = F.binary_cross_entropy_with_logits(grad_forward(C, prox, d, None, qf), y)
            loss = F.binary_cross_entropy_with_logits(grad_forward(C, net, d, e, qf), y)
            (ploss + loss).backward()
        S["ploss"] += ploss.detach()
        for pg in opt.param_groups:
            pg["lr"] = lr
        popt.step()
        opt.step()
        w = min(A.ema, (g["updates"] + 1) / (g["updates"] + 20))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - w)
        return loss.detach()

    g.update(segment=segment, store=store, train_step=train_step)
