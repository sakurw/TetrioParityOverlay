"""Fast engine for the value from short games of the strong player (docs/ROLLOUT_VALUE_20261223.md, used by m6_refiner.py) for ONE position:
root play by the 64:5 search, then m - 1 further plays, new pieces by enumeration of the bag; value = mean of the shown value at the end.

Same search as m6_common.pick_beam (width 64, 5 plies after the first move, small net ranks, 32 best leaves by the large net), but
  - one search serves all aims P_1..P_5 of a node: boards that several aims keep are expanded and valued once (a value net call gives all five layers),
  - sizes stay on the GPU; the host reads one line per ply (number of children) and one at the end,
  - "bag" is always the set left AFTER the current piece came into play, just before the first NEXT piece is drawn (byte 48 of the state records). It is never rebuilt from the current
    piece: after a HOLD swap that piece comes from an older bag and its kind may still be in the set,
  - nodes (board, hold, bag, six pieces) that several aims or reveals share are searched once, and results are kept for the next position.
Levels: m = 0 the position itself, m = 1 after the root play and every possible next piece (at most 7), m = 2 after the next play and every piece (at most 42 with the bag), ...
fan[k] limits the pieces per node of level k + 1 (drawn without repetition, equal weights): fan (7, 7) is exact.

    m6_refine.py compare [--positions 200]     values and moves against the reference (m6_rollout_value.Searcher, plain 64:5)
    m6_refine.py speed [--reps 30]             ms per position
    m6_refine.py accuracy                      1,000 validation positions, P_4 and P_5, exact enumeration and limited fans
Never kill a process that uses CUDA."""
import ctypes
import json
import os
import struct
import sys
import time
import zlib
from collections import OrderedDict

import numpy as np
import torch

import m6_common as C
import m6_fast
from m6_common import dev

HERE = os.path.dirname(os.path.abspath(__file__))
u8 = torch.uint8
NN, W, TOP, PLIES = 5, 64, 32, 6
NAMES = ["rCountK", "rEmitK", "rFeatK", "rBestK", "rTakeK", "rHashK", "rDupK", "rKeyK", "rTopK", "rNextK", "rListK", "rChosenK"]


class Cancelled(Exception):
    pass


class Full(Exception):
    """More children than there is room for: the batch is searched in two halves."""


class Launcher:
    """Same calls as m6_kernels.Kernels with less work per launch: one argument buffer that is filled again (CUDA copies it during the launch)."""

    def __init__(self, fn, gen):
        self.fn, self.gen, self.launch = fn, gen, gen.cuda.cuLaunchKernel
        self.val = (ctypes.c_uint64 * 32)()
        at = ctypes.addressof(self.val)
        self.ptr = (ctypes.c_void_p * 32)(*[at + 8 * i for i in range(32)])
        self.stream = ctypes.c_void_p(torch.cuda.current_stream(gen.device).cuda_stream)
        self.launch.argtypes = None
        self.none = ctypes.c_void_p(None)

    def __call__(self, name, threads, *args):
        if threads <= 0:
            return
        v = self.val
        for i, a in enumerate(args):
            t = type(a)
            if t is int:
                v[i] = a & 0xFFFFFFFF
            elif t is torch.Tensor or isinstance(a, torch.Tensor):
                v[i] = a.data_ptr() if a.numel() else 0
            elif a is None:
                v[i] = 0
            elif t is float:
                v[i] = struct.unpack("<I", struct.pack("<f", a))[0]
            else:
                v[i] = a.value & 0xFFFFFFFFFFFFFFFF                # c_longlong
        e = self.launch(self.fn[name], (threads + 127) // 128, 1, 1, 128, 1, 1, 0, self.stream, self.ptr, None)
        if e:
            raise RuntimeError(f"{name}: CUDA error {e}")


def compile_kernels():
    """Kernels of refine.cu together with the two files it builds on; same compiler path and cache as m6_kernels."""
    from gpu_movegen import movegen as mg
    base = m6_fast.kernels()                                        # its __call__ and CUDA handles are reused
    src = "#define H 20\n" + mg._table_source()
    for f in (os.path.join(os.path.dirname(mg.__file__), "kernel.cu"), os.path.join(HERE, "m6_kernels", "m6_fast.cu"), os.path.join(HERE, "m6_refine_kernels", "refine.cu")):
        with open(f, encoding="utf-8") as h:
            src += "\n" + h.read()
    cap = torch.cuda.get_device_capability(base.gen.index)
    image, lowered = mg._cached_compile(src, NAMES, f"sm_{cap[0]}{cap[1]}")
    gen, module, fns = base.gen, ctypes.c_void_p(), {}
    gen._ok(gen.cuda.cuModuleLoadData(ctypes.byref(module), image), "cuModuleLoadData")
    for n, low in zip(NAMES, lowered):
        fn = ctypes.c_void_p()
        gen._ok(gen.cuda.cuModuleGetFunction(ctypes.byref(fn), module, low), "cuModuleGetFunction")
        fns[n] = fn
    if not isinstance(base, Launcher):
        m6_fast._k = Launcher(base.fn, gen)                         # this process only: nets and look-ahead use it too
    return Launcher(fns, gen)


def bag_after(g, p):
    r = g & ~(1 << p)
    return r or 127


class Engine:
    def __init__(self, net, shown, groups=96, per=44):
        """groups: (node, aim) pairs searched together; per: room for children per board of the beam."""
        ck = torch.load(net, map_location=dev)
        self.net, self.prox = C.load_net(net), C.Net(**ck["pcfg"]).to(dev).eval()
        self.prox.load_state_dict(ck["proxy"])
        self.big, self.small = m6_fast.Frozen(C, self.net), m6_fast.Frozen(C, self.prox)
        J = json.load(open(shown, encoding="utf-8"))["shownValue"]
        self.clip, self.co = J["clip"], np.array(J["wide"]["coefficients"])
        self.K, self.G, self.FC, self.CC = compile_kernels(), groups, groups * W, groups * W * per
        z = lambda t, *s: torch.zeros(s, dtype=t, device=dev)  # noqa: E731
        i16, i32, i64, FC, CC = torch.int16, torch.int32, torch.int64, self.FC, self.CC
        self.front = [[z(i16, FC, 20), z(u8, FC), z(i32, FC), z(u8, FC), z(u8, FC), z(i32, FC, NN), z(u8, FC, NN)] for _ in range(2)]        # rows, hold, node, spins, aims, first move, rank for the aim
        self.slots, self.num = z(i32, 40, 2 * FC), z(i32, 3 * FC)
        self.kid = [[z(i16, CC, 20), z(u8, CC), z(u8, CC)] for _ in range(2)]        # rows, hold, kind; [0] is kept for the first moves
        self.own, self.croot, self.cs, self.cq = z(i32, CC), z(i32, CC), z(u8, CC), z(u8, CC, 5)
        self.x = [z(torch.int8, CC), z(u8, CC), z(i16, CC)]                          # maxy, lines, pose: not used
        self.tslots, self.mf, self.crit = z(i32, 40, CC), z(torch.bfloat16, CC, 51), z(i32, CC)
        self.ctr, self.rk, self.topf = z(i32, 8), z(u8, CC, NN), z(i32, FC * NN)
        self.sel, self.list = z(u8, CC + 4), z(i32, groups * 128)
        self.tops = (TOP, TOP)                                       # leaves valued by the large net: root search, later searches (at most 128)
        self.top, self.width = TOP, W                               # width: at most W
        self.cache, self.reads, self.searches, self.stop = OrderedDict(), 0, 0, lambda: False

    # ---------------------------------------------------------------- one batch of searches
    @torch.no_grad()
    def batch(self, nodes):
        """nodes: (rows tuple 20, hold, bag, six pieces, aims bit mask). Returns shown values [S, 5], first moves (rows, hold, spin), exists, search value, net value."""
        return self.arrays(np.array([n[0] for n in nodes], np.int16), np.array([n[1] for n in nodes], np.uint8), np.array([n[2] for n in nodes], np.int64), np.array([n[3] for n in nodes], np.uint8),
                           np.array([n[4] for n in nodes], np.uint8))

    @torch.no_grad()
    def arrays(self, rows, hold, bag, sq_, aims_np, second=False, firsts=False):
        """The same for arrays; at most `groups` (node, aim) pairs. second: also the best OTHER first move among the leaves that the large net valued:
        rows [S, 5, 20], hold, spin, its search value (-1: there is none).
        firsts: instead every first move among those leaves, best first: node, aim - 1, search value, rows, hold, spin (searches that end early have none)."""
        K, S, FC, CC, ctr = self.K, len(rows), self.FC, self.CC, self.ctr
        self.searches += S
        af_, g = np.zeros((S, PLIES), np.uint8), bag.astype(np.int64)        # set after every piece: the first one is out already
        af_[:, 0] = g
        for k in range(1, PLIES):
            g = g & ~(1 << sq_[:, k].astype(np.int64))
            g = np.where(g == 0, 127, g)
            af_[:, k] = g
        seen = np.full((S, PLIES, 5), 7, np.uint8)
        for k in range(PLIES):
            seen[:, k, :5 - k] = sq_[:, k + 1:]
        up = lambda a: torch.from_numpy(a).to(dev, non_blocking=True)  # noqa: E731
        f = self.front[0]
        f[0][:S], f[1][:S] = up(rows), up(hold)
        f[2][:S], f[3][:S], f[6][:S] = torch.arange(S, dtype=torch.int32, device=dev), 0, 0
        f[4][:S] = up(aims_np)
        sq, af, seen = up(sq_), up(af_), up(seen)
        aims = [a for a in range(NN) if (aims_np >> a & 1).any()]
        A = torch.tensor(aims, dtype=torch.int32, device=dev)
        GR = S * NN
        val, choice, done = torch.zeros(GR, device=dev), torch.full((GR,), -1, dtype=torch.int32, device=dev), torch.zeros(GR, dtype=u8, device=dev)
        best, hit = torch.zeros(GR, dtype=torch.int64, device=dev), torch.zeros(GR, dtype=u8, device=dev)
        groups = torch.arange(GR, device=dev) << 32
        ctr.zero_()
        ctr[0] = S
        leaf = None
        for k in range(PLIES):
            if self.stop():
                raise Cancelled
            f, nx = self.front[k & 1], self.front[~k & 1]
            cr, ch, ck = self.kid[k > 0]
            qv = seen[:, k].contiguous()
            bound = S if k == 0 else FC
            K("rCountK", 3 * FC, f[0], f[1], f[2], ctr, sq, k, FC, self.slots, self.num, ctr[3:4])
            end = torch.cumsum(self.num, 0)
            K("rEmitK", 3 * FC, f[0], f[1], f[2], f[3], sq, qv, k, FC, self.slots, self.num, end, CC, self.own, cr, ck, self.x[0], self.x[1], self.x[2], ch, self.croot, self.cs, self.cq, ctr)
            K("rFeatK", min(CC, bound * 2 * 100), cr, ch, self.cq, CC, self.tslots, self.mf, self.crit, ctr)
            _, n, nc, err, _ = ctr[:5].tolist()
            self.reads += 1
            if err == 64 and S > 1:
                raise Full
            if err:
                raise RuntimeError(f"kernel error bits {err}")
            if n > min(CC, bound * 2 * 100):
                raise RuntimeError("more children than threads")
            if n == 0:
                break
            if nc:
                m6_fast.look_ahead(cr, ch, self.cq, self.crit[:nc], self.mf)
            own, croot, cs = self.own[:n], self.croot[:n], self.cs[:n]
            g1 = af[:, k].contiguous()
            qf = m6_fast.queue_step(g1, qv)[2]
            v = self.small(cr[:n], ch[:n], g1, qf, croot, self.mf[:n], None, None)
            last = k == PLIES - 1
            if not last:
                K("rBestK", n, v, None, n, own, croot, cs, f[4], 0, f[6], end, best, hit)
                K("rTakeK", GR, best, hit, GR, f[5], self.topf, end, W, k, val, choice, done)
                key = torch.empty(n, dtype=torch.int64, device=dev)
                K("rHashK", n, cr, ch, croot, cs, n, key)
                key, order = torch.sort(key, stable=True)
                dup = torch.empty(n, dtype=u8, device=dev)
                K("rDupK", n, key, order, own, f[4], f[6], end, n, dup)
            key = torch.empty(n * len(aims), dtype=torch.int64, device=dev)
            K("rKeyK", n * len(aims), v, own, croot, cs, f[4], 0, None if last else dup, done, n, A, len(aims), key)
            key, order = torch.sort(key, stable=True)
            start = torch.searchsorted(key, groups)
            top = self.top if last else self.width
            sel = self.sel[:(n + 3) // 4 * 4 + 4]
            sel.zero_()
            K("rTopK", GR * top, key, order, start, GR, top, ctypes.c_longlong(len(key)), len(aims), sel, self.rk)
            at = torch.cumsum(sel[:n] != 0, 0, dtype=torch.int32)
            if not last:
                K("rNextK", n, sel, at, n, FC, k, own, cr, ch, croot, cs, f[5], self.rk, W, nx[0], nx[1], nx[2], nx[3], nx[4], nx[5], nx[6], self.topf, ctr)
                continue
            K("rListK", n, sel, at, n, self.list, ctr)
            m = ctr[4].item()
            self.reads += 1
            if m:
                ix = self.list[:m]
                v = self.big(cr[:n], ch[:n], g1, qf, croot, self.mf[:n], None, None, idx=ix)
                if second or firsts:
                    leaf = (v, ix.long(), f[5], own)
                K("rBestK", m, v, ix, m, own, croot, cs, sel, 1, f[6], end, best, hit)        # here the aims of a child are those that chose it
                K("rTakeK", GR, best, hit, GR, f[5], self.topf, end, W, k, val, choice, done)
        # value of the first move with all five NEXT pieces
        cr, ch, ck = self.kid[0]
        mr, mh, ms = torch.empty(GR, 20, dtype=torch.int16, device=dev), torch.empty(GR, dtype=u8, device=dev), torch.empty(GR, dtype=u8, device=dev)
        K("rChosenK", GR, choice, GR, cr, ch, ck, mr, mh, ms)
        qv, g1 = seen[:, 0].contiguous(), af[:, 0].contiguous()
        node = torch.arange(GR, dtype=torch.int32, device=dev) // NN
        w = self.big(mr, mh, g1, m6_fast.queue_step(g1, qv)[2], node, m6_fast.move_feats(mr, mh, qv.index_select(0, node), 1), None, None)
        out = torch.cat([val[:, None], choice[:, None].float(), w, ms[:, None].float(), mh[:, None].float(), mr.float()], 1).cpu().numpy().reshape(S, NN, -1)
        self.reads += 1
        v, ok, spin = out[..., 0].astype(np.float64), out[..., 1] >= 0, out[..., 7] > 0
        q = np.zeros((S, NN))
        for a in range(NN):
            q[:, a] = np.where(spin[:, a], out[:, a, 2 + a - 1] if a else 1.0, out[:, a, 2 + a])
        lg = lambda x: (lambda c: np.log(c / (1 - c)))(np.clip(x.astype(np.float64), self.clip, 1 - self.clip))  # noqa: E731
        p = 1 / (1 + np.exp(-(self.co[:, 0] + self.co[:, 1] * lg(v) + self.co[:, 2] * lg(q))))
        res = np.where(ok & (v > self.clip), p, 0.0), out[..., 9:].astype(np.int16), out[..., 8].astype(int), spin, ok, v, q
        if firsts:
            if leaf is None:
                return (*res, tuple(np.zeros((0, *k)) for k in ((), (), (), (20,), (), ())))
            v, ix, ff, own = leaf
            a = torch.arange(NN, device=dev)[None]
            at = a - self.cs[ix].long()[:, None]
            grp, fst = self.croot[ix].long()[:, None] * NN + a, ff[own[ix].long()].long()
            use = (self.sel[ix].long()[:, None] >> a & 1 > 0) & (at >= 0) & (done[grp] == 0)
            x, key = v.gather(1, at.clamp(min=0))[use], (grp * CC + fst)[use]
            key, inv = torch.unique(key, return_inverse=True)
            x = torch.zeros(len(key), device=dev).scatter_reduce_(0, inv, x, "amax", include_self=False)
            grp, fst = key // CC, key % CC
            o = torch.argsort(grp.double() * 4 - x.double())         # by node and aim, best first
            grp, fst, x = grp[o], fst[o], x[o]
            self.reads += 1
            return (*res, tuple(z.cpu().numpy() for z in (grp // NN, grp % NN, x, cr[fst], ch[fst].long(), ck[fst] > 0)))
        if not second:
            return res
        v2, c2 = torch.full((GR,), -1.0, device=dev), torch.full((GR,), -1, dtype=torch.int32, device=dev)
        if leaf is not None:
            v, ix, ff, own = leaf
            a = torch.arange(NN, device=dev)[None]
            at = a - self.cs[ix].long()[:, None]                    # layer of the leaf for every aim; an aim that is complete belongs to a finished search
            x = torch.where((self.sel[ix].long()[:, None] >> a & 1 > 0) & (at >= 0), v.gather(1, at.clamp(min=0)), -1.0)
            grp, fst = self.croot[ix].long()[:, None] * NN + a, ff[own[ix].long()]
            x = torch.where(fst == choice[grp], -1.0, x)             # leaves of the chosen first move
            v2.scatter_reduce_(0, grp.flatten(), x.flatten(), "amax")
            hit2 = torch.nonzero((x == v2[grp]) & (x >= 0))
            c2[grp[hit2[:, 0], hit2[:, 1]]] = fst[hit2[:, 0], hit2[:, 1]]
            v2 = torch.where((done > 0) | (c2 < 0), -1.0, v2)
        K("rChosenK", GR, c2, GR, cr, ch, ck, mr, mh, ms)
        out = torch.cat([v2[:, None], ms[:, None].float(), mh[:, None].float(), mr.float()], 1).cpu().numpy().reshape(S, NN, -1)
        self.reads += 1
        return (*res, (out[..., 3:].astype(np.int16), out[..., 2].astype(int), out[..., 1] > 0, out[..., 0].astype(np.float64)))

    @torch.no_grad()
    def child_net(self, rows, hold, bag, q5, left):
        """Large net value of boards after a move [N]: P_left (1 where left is 0). bag: set before q5[0]."""
        up = lambda z, t: torch.from_numpy(np.ascontiguousarray(z)).to(dev, t)  # noqa: E731
        r, h, g, q, own = up(rows, torch.int16), up(hold, u8), up(bag, u8), up(q5, u8), torch.arange(len(rows), dtype=torch.int32, device=dev)
        w = self.big(r, h, g, m6_fast.queue_step(g, q)[2], own, m6_fast.move_feats(r, h, q, 1), None, None).cpu().numpy()
        return np.where(left > 0, w[np.arange(len(rows)), np.maximum(left, 1) - 1], 1.0)

    # ---------------------------------------------------------------- nodes and levels
    def store(self, part):
        try:
            p, mr, mh, ms, ok, v, q = self.batch(part)[:7]
        except Full:
            self.store(part[:len(part) // 2])
            self.store(part[len(part) // 2:])
            return
        for s, x in enumerate(part):
            d = self.cache.setdefault(x[:4], {})
            for a in range(NN):
                if x[4] >> a & 1:
                    d[a] = (float(p[s, a]), tuple(mr[s, a].tolist()), int(mh[s, a]), bool(ms[s, a]), bool(ok[s, a]), float(v[s, a]), float(q[s, a]))

    def search(self, want):
        """want: {(rows, hold, bag, pieces): aims mask}. Returns {key: {aim: (p, rows, hold, spin, ok)}}, from the cache where possible."""
        todo = []
        for key, mask in want.items():
            have = self.cache.get(key)
            if have is not None:
                self.cache.move_to_end(key)
                mask &= ~sum(1 << a for a in have)
            if mask:
                todo.append((*key, mask))
        part, size = [], 0
        for t in [*todo, None]:
            n = 0 if t is None else bin(t[4]).count("1")
            if part and (t is None or size + n > self.G):
                self.store(part)
                part, size = [], 0
            if t is not None:
                part.append(t)
                size += n
        while len(self.cache) > 4000:
            self.cache.popitem(last=False)
        return {k: self.cache[k] for k in want}

    def refine(self, rows, hold, bag, pieces, need=(1, 2, 3, 4, 5), max_m=2, fan=(7, 7, 7), seed=0, after=None):
        """Yields (m, P[5] or None per aim, first moves). hold: 0-6, 7 empty, 8 + p = piece p that may not be used now. bag: set just before pieces[1] is drawn."""
        root = (tuple(int(x) for x in rows), int(hold), int(bag), tuple(int(x) for x in pieces))
        want, share = {root: sum(1 << (n - 1) for n in need)}, {(root, n - 1): {n - 1: 1.0} for n in need}        # (node, aim) -> {asked aim: weight}
        base = np.zeros(NN)
        for m in range(max_m + 1):
            if m == 0 and after is not None:                         # the caller's own first moves: no search of the position, no value for m = 0
                R = {root: {n - 1: (0.0, (0,) * 20, 7, False, False) if after[n - 1] is None else
                            (0.0, tuple(after[n - 1]["rows"]), after[n - 1]["hold"] + 8 * after[n - 1].get("stored", False), after[n - 1]["spin"], True) for n in need}}
            else:
                R = self.search(want)
            P, nxt, nshare = base.copy(), {}, {}
            for (key, a), w in share.items():
                p, r, h, spin, ok = R[key][a][:5]
                for n, x in w.items():
                    P[n] += x * p
            moves = None
            if m == 0:
                moves = [None if n + 1 not in need or not R[root][n][4] else {"rows": list(R[root][n][1]), "hold": R[root][n][2] - 8 if R[root][n][2] > 7 else R[root][n][2], "stored": R[root][n][2] > 7, "spin": R[root][n][3]} for n in range(NN)]
            yield m, [float(P[n]) if n + 1 in need else None for n in range(NN)], moves
            if m == max_m:
                return
            for (key, a), w in share.items():
                p, r, h, spin, ok = R[key][a][:5]
                if not ok:
                    continue
                left = a - spin
                if left < 0:
                    for n, x in w.items():
                        base[n] += x
                    continue
                g1, q = key[2], key[3][1:]
                t = g1
                for x in q:
                    t = bag_after(t, x)
                new = [c for c in range(7) if t >> c & 1]
                if len(new) > fan[m]:
                    k0 = (r, h, g1, q)                              # the same pieces for all aims of a node
                    if k0 not in nshare:
                        nshare[k0] = sorted(np.random.default_rng(zlib.crc32(repr((seed, k0)).encode())).choice(new, fan[m], replace=False).tolist())        # depends on the node only: same position, same value
                    new = nshare[k0]
                for c in new:
                    k = (r, h, bag_after(g1, q[0]), (*q, c))
                    nxt[k] = nxt.get(k, 0) | 1 << left
                    d = nshare.setdefault((k, left), {})
                    for n, x in w.items():
                        d[n] = d.get(n, 0.0) + x / len(new)
            want, share = nxt, {k: v for k, v in nshare.items() if len(k) == 2}

    # ---------------------------------------------------------------- depth instead of reveals
    def lines(self, rows, hold, bag, pieces, need=(1, 2, 3, 4, 5), max_m=6, lines=8, room=0, skip=.95, settled=.02, after=None, seed=0):
        """Yields (m, P, P with control, info) for m = 0 (the search value), 1 (every possible next piece), 2 .. max_m (`lines` games carried on, the same pieces for all aims).
        The pieces of the lines are a Sobol net with a shift that depends on the position only, so every step is spread evenly; lines with the same first piece share its search.
        P with control = exact mean for m = 1 + mean change of the lines since then.
        room: at most this many (line, aim) pairs per step, by fewer lines (never under 3); 0 = no limit. skip: an aim whose value is at least this keeps the search value.
        settled: a line whose value is below this or above 1 - this stops there. after: first moves of the caller (the search is made all the same: its value decides about `skip`)."""
        root = (tuple(int(x) for x in rows), int(hold), int(bag), tuple(int(x) for x in pieces))
        self.top = self.tops[0]
        R = self.search({root: sum(1 << (n - 1) for n in need)})[root]
        self.top = self.tops[1]
        P0 = [R[n][0] if n + 1 in need else None for n in range(NN)]
        moves = {}
        for n in need:
            p, r, h, spin, ok = R[n - 1][:5]
            if after is not None and after[n - 1] is not None:
                x = after[n - 1]
                r, h, spin, ok = tuple(x["rows"]), x["hold"] + 8 * x.get("stored", False), x["spin"], True
            moves[n - 1] = (r, h, spin, ok)
        yield 0, P0, P0, {"moves": moves, "raw": {n - 1: [(R[n - 1][5], R[n - 1][6], n - 1)] for n in need}}
        act = [n - 1 for n in need if P0[n - 1] < skip and moves[n - 1][3] and n - 1 - moves[n - 1][2] >= 0]
        P1, Pc = list(P0), list(P0)
        for n in need:                                              # the chosen move completes the aim / there is none
            if n - 1 not in act and P0[n - 1] < skip:
                P1[n - 1] = Pc[n - 1] = float(moves[n - 1][3])
        g1, q = root[2], root[3][1:]
        t = g1
        for x in q:
            t = bag_after(t, x)
        new = [c for c in range(7) if t >> c & 1]
        key = lambda n, c: ((moves[n][0], moves[n][1], bag_after(g1, q[0]), (*q, c)), n - moves[n][2])  # noqa: E731
        want = {}
        for n in act:
            for c in new:
                k, a = key(n, c)
                want[k] = want.get(k, 0) | 1 << a
        R = self.search(want) if want else {}
        V1 = {(n, c): R[key(n, c)[0]][key(n, c)[1]] for n in act for c in new}
        for n in act:
            P1[n] = Pc[n] = sum(V1[n, c][0] for c in new) / len(new)
        base = list(P1)
        yield 1, list(P1), list(Pc), {"nodes": len(want), "raw": {n: [(V1[n, c][5], V1[n, c][6], key(n, c)[1]) for c in new] for n in act}}
        L = lines if not room or not act else max(3, min(lines, room // len(act)))
        rng = np.random.default_rng(zlib.crc32(repr((seed, root)).encode()))
        u = ((SOBOL[:L] ^ rng.integers(0, 64, SOBOL.shape[1])[None]) + rng.random((L, SOBOL.shape[1]))) / 64
        first = [new[min(int(u[j, 0] * len(new)), len(new) - 1)] for j in range(L)]
        state = {(n, j): (*key(n, first[j]), V1[n, first[j]], V1[n, first[j]][0]) for n in act for j in range(L)}        # node, aim there, result there, value of the line
        for m in range(2, max_m + 1):
            want, nxt = {}, {}
            for (n, j), (k, a, res, v) in state.items():
                p, r, h, spin, ok = res[:5]
                if a < 0:
                    continue
                if not ok or p <= settled or p >= 1 - settled:
                    continue
                if a - spin < 0:
                    state[n, j] = (k, -1, res, 1.0)
                    continue
                g, qq = k[2], k[3][1:]
                t = g
                for x in qq:
                    t = bag_after(t, x)
                b = [c for c in range(7) if t >> c & 1]
                c = b[min(int(u[j, m - 1] * len(b)), len(b) - 1)]
                k2 = (r, h, bag_after(g, qq[0]), (*qq, c))
                nxt[n, j] = (k2, a - spin)
                want[k2] = want.get(k2, 0) | 1 << (a - spin)
            R = self.search(want) if want else {}
            for at, (k2, a) in nxt.items():
                state[at] = (k2, a, R[k2][a], R[k2][a][0])
            for n in act:
                P1[n] = sum(state[n, j][3] for j in range(L)) / L
                Pc[n] = min(1.0, max(0.0, base[n] + sum(state[n, j][3] - V1[n, first[j]][0] for j in range(L)) / L))
            yield m, list(P1), list(Pc), {"nodes": len(want), "lines": L, "raw": {n: [1.0 if state[n, j][1] < 0 else (state[n, j][2][5], state[n, j][2][6], state[n, j][1]) for j in range(L)] for n in act}}


SOBOL = (torch.quasirandom.SobolEngine(10).draw(64) * 64).floor().long().numpy()


# ------------------------------------------------ checks ------------------------------------------------
def opt(name, d):
    return type(d)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else d


SHOWN, NET = os.path.join(C.M2, "app-model", "reliability.json"), os.path.join(C.M6, "exact", "run15-best-30min.pt")


def validation():
    V = torch.load(os.path.join(C.M6, "exact", "fit-val-run15.pt"), map_location="cpu")
    # (these positions are those right after a piece was drawn, so the set after it follows from the set before it)
    return [(tuple(r), int(h), bag_after(int(g), int(w[0])), tuple(w)) for r, h, g, w in zip(V["rows"].tolist(), V["hold"].tolist(), V["g0"].tolist(), V["win"].tolist())], V["wins"]


def compare():
    import m6_rollout_value as R
    ref = R.Searcher()
    E, (X, _) = Engine(NET, SHOWN), validation()
    N = opt("--positions", 200)
    nodes = [(*x, 31) for x in X[:N]]                               # the positions themselves, and what follows after their first move with the first possible piece
    one = E.search({x[:4]: 31 for x in nodes[:N // 2]})
    for key, d in list(one.items()):
        for a in (3, 4):
            p, r, h, spin, ok = d[a][:5]
            if ok and a >= spin:
                g, q = key[2], key[3][1:]
                t = g
                for c in q:
                    t = bag_after(t, c)
                nodes.append((r, h, bag_after(g, q[0]), (*q, next(c for c in range(7) if t >> c & 1)), 31))
    E.cache.clear()
    out = E.search({x[:4]: x[4] for x in nodes})
    keys = list(out)
    t = lambda f, d=torch.long: torch.tensor([f(k) for k in keys], dtype=d, device=dev)  # noqa: E731
    r, h, g, w = t(lambda k: k[0], torch.int16), t(lambda k: k[1]), t(lambda k: (0 if k[2] == 127 else k[2]) | 1 << k[3][0]), t(lambda k: k[3])        # the reference wants the set before (all pieces here were drawn)
    res = {}
    for a in range(5):
        full = [torch.cat(z) for z in zip(*[ref.search("64:5", r[i], h[i], g[i], w[i], torch.full((len(i),), a + 1, device=dev)) for i in torch.arange(len(keys), device=dev).split(100)])]
        again = [torch.cat(z) for z in zip(*[ref.search("64:5", r[i], h[i], g[i], w[i], torch.full((len(i),), a + 1, device=dev)) for i in torch.arange(len(keys), device=dev).split(7)])]
        p = torch.tensor([out[k][a][0] for k in keys], device=dev)
        mv = torch.tensor([out[k][a][1] + (out[k][a][2],) for k in keys], device=dev)
        m = lambda f: torch.cat([f[1].long(), f[2][:, None].long()], 1)  # noqa: E731
        both = full[4]
        f = lambda x, y, same: {"mean abs": round((x - y).abs().mean().item(), 5), "largest": round((x - y).abs().max().item(), 4), "> .01": int(((x - y).abs() > .01).sum()), "other move": int((~same & both).sum())}  # noqa: E731
        res[f"P{a + 1}"] = {"engine - reference": f(p, full[0], (mv == m(full)).all(1)), "reference in groups of 7 - of 100": f(again[0], full[0], (m(again) == m(full)).all(1)), "dead end differs": int((torch.tensor([out[k][a][4] for k in keys], device=dev) != both).sum())}
    print(len(keys), "nodes", json.dumps(res, indent=1), "gpu GB", round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
    return res


def speed():
    E, (X, wins) = Engine(NET, SHOWN), validation()
    hard = [x for x, y in zip(X, wins[5].mean(1).tolist()) if .2 < y < .9]
    np.random.default_rng(5).shuffle(hard)
    res = {}
    for need in ((4, 5), (1, 2, 3, 4, 5)):
        for fan in ((7, 7, 7), (7, 3, 2), (7, 2, 1)):
            T = {}
            for i, x in enumerate(hard[:opt("--reps", 30) + 2]):
                E.cache.clear()
                t = time.perf_counter()
                for m, p, _ in E.refine(*x, need=need, max_m=opt("--m", 3), fan=fan, seed=i):
                    if i > 1:
                        T.setdefault(m, []).append((1000 * (time.perf_counter() - t), E.searches, E.reads))
                E.searches = E.reads = 0
            r = {f"m {m}": {"median": round(float(np.median([a[0] for a in v])), 1), "p95": round(float(np.percentile([a[0] for a in v], 95)), 1), "least": round(min(a[0] for a in v), 1), "searches": round(float(np.mean([a[1] for a in v])), 1), "host reads": round(float(np.mean([a[2] for a in v])), 1)} for m, v in T.items()}
            res[f"P {need[0]}-5, fan {fan}"] = r
            print(need, fan, json.dumps(r), flush=True)
    return res


def accuracy():
    """Error against 16 games of run15 with other pieces (P_4, P_5; 1,000 positions, bootstrap over 158 replay games) and against exact P_2, P_3 (truth audit); change against the value W45 shows now.
    Several first moves often have the same search value (the same boards in another order). The reference games began with the one the reference search takes, so the engine gets it here."""
    import m6_closed_loop
    import m6_metrics2 as Q
    import m6_rollout_value as R
    E, (X, wins), D = Engine(NET, SHOWN), validation(), os.path.join(C.M6, "rollout")
    P, S = R.positions(), R.Searcher()
    game = torch.from_numpy(m6_closed_loop.games_of_val())
    NG, gen = int(game.max()) + 1, torch.Generator().manual_seed(11)
    B = torch.stack([torch.bincount(torch.randint(NG, (NG,), generator=gen), minlength=NG)[game].double() for _ in range(2000)])
    B /= B.sum(1, keepdim=True)
    y = torch.stack([wins[n].double() for n in (4, 5)])
    err = lambda p: ((p - y.mean(2)).square() - y.var(2) / y.shape[2])  # noqa: E731
    a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    ex = {n: (a["lo"][:, n - 1].astype(float), (a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1]) for n in (2, 3)}
    AU = [(tuple(r), h, int(b), tuple(w)) for (r, h, _, w), b in zip(zip(*(z.tolist() for z in P["audit"][0])), a["before"])]
    old = {k: Q.shown_p(S.pl, dict(zip(("rows", "hold", "g0", "win"), P[k][0]))).cpu().double() for k in P}
    base = err(old["validation"][:, 3:].T)
    out = {"W45 now": {"P4, P5 rmse": [round(z.mean().item() ** .5, 4) for z in base], **{f"exact P{n}: signed, abs": [round(float((old["audit"][:, n - 1].numpy() - ex[n][0])[ex[n][1]].mean()), 4), round(float(np.abs(old["audit"][:, n - 1].numpy() - ex[n][0])[ex[n][1]].mean()), 4)] for n in (2, 3)}}}
    print(out["W45 now"], flush=True)
    r_, h_, g_, w_ = P["validation"][0]
    first = [[None] * 5 for _ in X]
    for n in (4, 5):
        for i in torch.arange(len(X), device=dev).split(125):
            z = S.search("8:3+64:5", r_[i], h_[i], g_[i], w_[i], torch.full((len(i),), n, device=dev))
            for k, rr, hh, kd, ok in zip(i.tolist(), *(q.tolist() for q in z[1:])):
                first[k][n - 1] = {"rows": rr, "hold": hh - 8 if hh > 7 else hh, "stored": hh > 7, "spin": kd > 0} if ok else None
    for fan, M in (((7, 7, 1), 3), ((7, 3, 2), 3), ((7, 2, 1), 3), ((7, 7, 2), 3)):
        V, T, A = np.zeros((M + 1, 2, len(X))), [], np.zeros((M + 1, 2, len(AU)))
        for i, x in enumerate(X):
            if os.path.exists(os.path.join(D, "STOP")):
                sys.exit("stop file")
            E.cache.clear()
            t = time.perf_counter()
            for m, p, _ in E.refine(*x, need=(4, 5), max_m=M, fan=fan, seed=i, after=first[i]):
                V[m, :, i] = p[3:]
            T.append(1000 * (time.perf_counter() - t))
        for i, x in enumerate(AU):
            E.cache.clear()
            for m, p, _ in E.refine(*x, need=(2, 3), max_m=M, fan=fan, seed=i):
                A[m, :, i] = p[1:3]
        r = out[f"fan {fan}"] = {"ms at the last m, mean": round(float(np.mean(T)), 1)}
        for m in range(1, M + 1):
            e = err(torch.from_numpy(V[m]))
            q = (e.mean(0) @ B.T) / (base.mean(0) @ B.T) - 1
            r[f"m {m}"] = {"P4, P5 rmse": [round(max(z.mean().item(), 0) ** .5, 4) for z in e], "squared error change": round((e.mean() / base.mean() - 1).item(), 4), "se": round(q.std().item(), 4),
                           **{f"exact P{n}: signed, abs": [round(float((A[m, n - 2] - ex[n][0])[ex[n][1]].mean()), 4), round(float(np.abs(A[m, n - 2] - ex[n][0])[ex[n][1]].mean()), 4)] for n in (2, 3)}}
            print(fan, m, r[f"m {m}"], flush=True)
        np.savez(os.path.join(D, f"enumeration-{'-'.join(map(str, fan))}.npz"), V=V, A=A, ms=np.array(T))
        json.dump(out, open(os.path.join(D, "enumeration.json"), "w"), indent=1)
    return out


def depth():
    """Schedules of `lines`: accuracy (as in `accuracy`) and time of the same calls."""
    import m6_closed_loop
    import m6_metrics2 as Q
    import m6_rollout_value as R
    E, (X, wins), D = Engine(NET, SHOWN), validation(), os.path.join(C.M6, "rollout")
    P, S = R.positions(), R.Searcher()
    game = torch.from_numpy(m6_closed_loop.games_of_val())
    NG, gen = int(game.max()) + 1, torch.Generator().manual_seed(11)
    B = torch.stack([torch.bincount(torch.randint(NG, (NG,), generator=gen), minlength=NG)[game].double() for _ in range(2000)])
    B /= B.sum(1, keepdim=True)
    y = torch.stack([wins[n].double() for n in (4, 5)])
    err = lambda p: ((p - y.mean(2)).square() - y.var(2) / y.shape[2])  # noqa: E731
    a = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    ex = {n: (a["lo"][:, n - 1].astype(float), (a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1]) for n in (2, 3)}
    AU = [(tuple(r), h, int(b), tuple(w)) for (r, h, _, w), b in zip(zip(*(z.tolist() for z in P["audit"][0])), a["before"])]
    old = Q.shown_p(S.pl, dict(zip(("rows", "hold", "g0", "win"), P["validation"][0]))).cpu().double()[:, 3:].T
    base = err(old)
    r_, h_, g_, w_ = P["validation"][0]
    first = [[None] * 5 for _ in X]
    for n in (4, 5):
        for i in torch.arange(len(X), device=dev).split(125):
            z = S.search("8:3+64:5", r_[i], h_[i], g_[i], w_[i], torch.full((len(i),), n, device=dev))
            for k, rr, hh, kd, ok in zip(i.tolist(), *(q.tolist() for q in z[1:])):
                first[k][n - 1] = {"rows": rr, "hold": hh - 8 if hh > 7 else hh, "stored": hh > 7, "spin": kd > 0} if ok else None
    out = {}
    for L in map(int, opt("--lines", "4,6,8").split(",")):
        V, A, T, T5 = np.zeros((7, 2, 2, len(X))), np.zeros((7, 2, 2, len(AU))), np.full((7, len(X)), np.nan), np.full((7, len(X)), np.nan)

        def go(x, need, lo, v, i, tm, **kw):
            if os.path.exists(os.path.join(D, "STOP")):
                sys.exit("stop file")
            E.cache.clear()
            t, s = time.perf_counter(), E.searches
            for m, p, pc, _ in E.lines(*x, need=need, lines=L, settled=opt("--settled", .02), **kw):      # noqa: B023
                if v is not None:
                    v[m, 0, :, i], v[m, 1, :, i] = p[lo:lo + 2], pc[lo:lo + 2]
                if tm is not None and (m < 2 or E.searches - s > 1):
                    tm[m, i] = 1000 * (time.perf_counter() - t)
        for i, x in enumerate(X):
            go(x, (4, 5), 3, V, i, T if old[:, i].min() < .95 else None, after=first[i])
        for i, x in enumerate(AU):
            go(x, (2, 3), 1, A, i, None)
        for i in np.nonzero(old.min(0).values.numpy() < .95)[0][::3]:
            go(X[i], (1, 2, 3, 4, 5), 0, None, i, T5)
        for m in range(1, 7):
            r = out[f"lines {L}, m {m}"] = {}
            for c, nm in enumerate(("plain", "with control")):
                e = err(torch.from_numpy(V[m, c]))
                q = (e.mean(0) @ B.T) / (base.mean(0) @ B.T) - 1
                r[nm] = {"P4, P5 rmse": [round(max(z.mean().item(), 0) ** .5, 4) for z in e], "change": round((e.mean() / base.mean() - 1).item(), 4), "se": round(q.std().item(), 4),
                         **{f"exact P{n}": [round(float((A[m, c, n - 2] - ex[n][0])[ex[n][1]].mean()), 4), round(float(np.abs(A[m, c, n - 2] - ex[n][0])[ex[n][1]].mean()), 4)] for n in (2, 3)}}
            for nm, t in (("ms P4, P5: median, p95", T), ("ms all five: median, p95", T5)):
                z = t[m][~np.isnan(t[m])]
                r[nm] = [round(float(np.median(z)), 1), round(float(np.percentile(z, 95)), 1), len(z)]
            print(L, m, json.dumps(r), flush=True)
        np.savez(os.path.join(D, f"lines-{L}{opt("--suffix", "")}.npz"), V=V, A=A, T=T, T5=T5)
        json.dump(out, open(os.path.join(D, f"lines-{opt("--lines", "4,6,8")}{opt("--suffix", "")}.json"), "w"), indent=1)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 2.8) / 16)
    torch.set_num_threads(1)
    {"compare": compare, "speed": speed, "accuracy": accuracy, "depth": depth}[sys.argv[1]]()
