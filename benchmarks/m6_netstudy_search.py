"""Error of the shown value after a small search, in the fixed-label world of m6_netstudy_data.py (docs/M6_NETSTUDY_20261222.md).

Truth stand-in: L = one-step backup of the teacher. A root = replay state of a test game (piece c + 5 visible). Shown value of a leaf function V:
  d0     max over plays of c of V(child, n1..n5)
  d1     as d0, but every child is first backed up once (n1 is placed, mean over the unknown 6th piece after the max)
  d1kK   d1 only for the K best children per layer by d0 (leaves counted)
  q0/q1  d0 / d1 with the critical-leaf extension (class Quiet)
  openD  sequences of D further known pieces without using the reveals; beam B; the leaf value is the mean over the unknown pieces, done by a net
         trained with masked queue pieces (one evaluation per leaf); compared with q1 of L (the bound differs a little by definition)
Error = value with the student as V minus value with L as V, for the same search, so only the leaf error is measured.

Usage: <venv python> m6_netstudy_search.py ref <roots for depth 1>     -> search-ref-*.npz (4000 roots at depth 0)
       <venv python> m6_netstudy_search.py run <model>[+<model>..] ... -> search.jsonl"""
import json
import os
import sys
import time

import numpy as np
import torch

os.environ.setdefault("NS_GB", "1.3")
import m6_common as C  # noqa: E402
import m6_netstudy_data as D  # noqa: E402
import m6_netstudy_nets as N  # noqa: E402
from m6_common import NL, dev  # noqa: E402

OUT = D.OUT
torch.set_grad_enabled(False)


def label_values(T):
    def f(rows, hold, g, q):
        return D.one_step_big(T, [rows, hold, g, q], 1024)
    return f


def student_values(names):
    nets = []
    for n in names.split("+"):
        c = torch.load(os.path.join(OUT, "models", n + ".pt"), map_location=dev)
        m = N.SNet(**c["spec"]).to(dev).eval()
        m.load_state_dict(c["sd"])
        nets.append(m)
    lk = any(e.startswith('look') for m in nets for e in m.spec['extra'])

    def f(rows, hold, g, q, mir=True):
        out = []
        for i in range(0, len(rows), 8192):
            s = slice(i, i + 8192)
            x = [rows[s], hold[s], g[s], q[s], torch.cat([D.move_feat_big(rows[s]), D.look(rows[s], hold[s], g[s], q[s]) if lk else torch.zeros(len(rows[s]), 3, dtype=torch.uint8, device=dev)], 1)]
            v = [torch.sigmoid(m(*x)) for m in nets]
            if mir:
                y = N.mirror(x)
                v += [torch.sigmoid(m(*y)) for m in nets]
            out.append(sum(v) / len(v))
        return torch.cat(out) if out else torch.zeros(0, NL, device=dev)
    return f


class Quiet:
    """V that never reads the net at an urgent state (a T must be placed at known piece 2 or 3 and no slot exists yet): the known pieces up to
    the T are searched instead. Each step needs one unknown piece at the end of the queue; it is fixed by a hash of the state (the same for the
    student and for L; at run time a net trained with masked queue pieces gives the mean instead). Lines that reach the deadline without a
    slot are 0 without a net call. leaves: net evaluations per input state of the last call."""

    def __init__(self, V, dmax=3):
        self.V, self.dmax = V, dmax

    def __call__(self, rows, hold, g, q):
        n = len(rows)
        out, self.leaves = torch.zeros(n, NL, device=dev), torch.ones(n, dtype=torch.long, device=dev)
        if n == 0:
            return out
        d = D.deadline(hold, q)
        near = torch.nonzero(d <= self.dmax).squeeze(1)
        no = torch.zeros(n, dtype=torch.bool, device=dev)
        no[near] = D.slots(rows[near]) == 0
        dead, crit = no & (d == 1), torch.nonzero(no & (d >= 2)).squeeze(1)
        self.leaves[dead] = 0
        ok = ~dead
        ok[crit] = False
        ok = torch.nonzero(ok).squeeze(1)
        if len(ok):
            out[ok] = self.V(rows[ok], hold[ok], g[ok], q[ok])
        for c in crit.split(256) if len(crit) else ():
            o, cr, ch, kd, ln = C.children(rows[c], hold[c], q[c, 0])
            b = C.tail(g[c], q[c])
            j = ((rows[c].long() * C._HW[:20]).sum(1) ^ (rows[c].long() * C._HW[:20]).sum(1) >> 31) & 0x7FFFFFFF
            p = C.NTH[b, j % C.POP[b]]
            q1, g1 = torch.cat([q[c, 1:], p[:, None]], 1), C.bag_after(g[c], q[c, 0])
            sub = Quiet(self.V, self.dmax)
            v = C.shift(sub(cr, ch, g1[o], q1[o]), kd, ln)
            out[c] = C.rowmax(o, v, len(c))
            self.leaves[c] = torch.zeros(len(c), dtype=torch.long, device=dev).index_add_(0, o, sub.leaves)
        return out


def topk(owner, v, n, k):
    keep = torch.zeros(len(owner), dtype=torch.bool, device=dev)
    cnt = torch.bincount(owner, minlength=n)
    st = torch.cumsum(cnt, 0) - cnt
    for l in range(NL):
        o = torch.argsort(-v[:, l], stable=True)
        o = o[torch.argsort(owner[o], stable=True)]
        keep[o[torch.arange(len(owner), device=dev) - st[owner[o]] < k]] = True
    return torch.nonzero(keep).squeeze(1)


def backup(V, rows, hold, g0, q):
    """Exact one-step backup with V as leaf; also the number of leaves per state."""
    d = D.expand_pairs(lambda owner, r, h, g1, q1: V(r, h, g1[owner], q1[owner]), rows, hold, g0, q)
    y = torch.zeros(len(rows), NL, device=dev).index_add_(0, d["s"], d["m"]) / d["npop"][:, None]
    w = V.leaves if isinstance(V, Quiet) else torch.ones(len(d["pair"]), dtype=torch.long, device=dev)
    return y, torch.zeros(len(rows), dtype=torch.long, device=dev).index_add_(0, d["s"][d["pair"]], w)


def roots(n):
    z = np.load(os.path.join(OUT, "real.npz"))
    i = np.random.default_rng(5).permutation(len(z["test_rows"]))[:n]
    r = [torch.from_numpy(z["test_" + k][i]).to(dev) for k in ("rows", "hold", "g0", "win")]
    return r[0], r[1].long(), r[2].long(), r[3].long()


def level0(rows, hold, g0, win):
    o, cr, ch, kd, ln = C.children(rows, hold, win[:, 0])
    i = torch.argsort(o, stable=True)
    o, cr, ch, kd, ln = o[i], cr[i], ch[i], kd[i], ln[i]
    return o, cr, ch, kd, ln, C.bag_after(g0, win[:, 0])[o], win[o, 1:6]


def shown(V, R, ks, chunk):
    """d0, d1 for every k in ks (0 = all children); leaves per root."""
    out, lv = {}, {}
    for i in range(0, len(R[0]), chunk):
        r = [u[i:i + chunk] for u in R]
        n = len(r[0])
        o, cr, ch, kd, ln, g, q = level0(*r)
        v0 = C.shift(V(cr, ch, g, q), kd, ln)
        w0 = V.leaves if isinstance(V, Quiet) else torch.ones(len(o), dtype=torch.long, device=dev)
        l0 = torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, o, w0)
        out.setdefault("d0", []).append(C.rowmax(o, v0, n)); lv.setdefault("d0", []).append(l0)
        if not ks:
            continue
        big = topk(o, v0, n, max(ks)) if 0 not in ks else torch.arange(len(o), device=dev)
        w = torch.zeros_like(v0)
        c = torch.zeros(len(o), dtype=torch.long, device=dev)
        b, cnt = backup(V, cr[big], ch[big], g[big], q[big])
        w[big], c[big] = C.shift(b, kd[big], ln[big]), cnt
        for k in ks:
            j = topk(o, v0, n, k) if k else torch.arange(len(o), device=dev)
            out.setdefault(f"d1k{k}", []).append(C.rowmax(o[j], w[j], n))
            lv.setdefault(f"d1k{k}", []).append(l0 + torch.zeros(n, dtype=torch.long, device=dev).index_add_(0, o[j], c[j]))
    return {k: torch.cat(v) for k, v in out.items()}, {k: torch.cat(v).float() for k, v in lv.items()}


def open_loop(V, R, depth, beam, chunk=64):
    """Open-loop beam over the known queue with a masked net as leaf (unknown pieces = 7). Beam per layer: beam best by the current leaf value."""
    out, lv = [], []
    for i in range(0, len(R[0]), chunk):
        rows, hold, g, win = [u[i:i + chunk] for u in R]
        n = len(rows)
        root = torch.arange(n, device=dev)
        used = torch.zeros(n, NL, dtype=torch.long, device=dev)
        spins = torch.zeros(n, dtype=torch.long, device=dev)
        leaves, hit = torch.zeros(n, device=dev), torch.zeros(n, NL, device=dev)                  # hit: the target was already reached on some line
        m = hit
        for d in range(depth + 1):
            if len(rows) == 0:
                m = hit
                break
            cur = win[root, d]
            o, cr, ch, kd, _ = C.children(rows, hold, cur)
            g = C.bag_after(g, cur)
            q = torch.full((len(o), 5), 7, device=dev)
            q[:, :5 - d] = win[root[o], d + 1:6]
            root, spins, g = root[o], spins[o] + (kd != 0).long(), g[o]
            v = V(cr, ch, g, q)
            leaves += torch.bincount(root, minlength=n)
            full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)                          # P_m from here with spins already made: layer m - spins
            idx = (torch.arange(1, NL + 1, device=dev)[None] - spins[:, None]).clamp(min=0)
            v = full.gather(1, idx)
            rows, hold = cr, ch
            hit = torch.maximum(hit, C.rowmax(root, (idx == 0).float(), n))
            m = torch.maximum(hit, C.rowmax(root, v, n))
            if d < depth:
                srt = torch.argsort(root, stable=True)
                rows, hold, g, root, spins, v = (u[srt] for u in (rows, hold, g, root, spins, v))
                key = (rows.long() * C._HW[:20]).sum(1) + hold * C._HW[20] + spins * C._HW[21] ^ (root * 0x9E3779B97F4A7C1)
                kk, p = torch.sort(key, stable=True)
                p = torch.sort(p[torch.cat([torch.ones(1, dtype=torch.bool, device=dev), kk[1:] != kk[:-1]])]).values
                rows, hold, g, root, spins, v = (u[p] for u in (rows, hold, g, root, spins, v))
                j = topk(root, v, n, beam)
                rows, hold, g, root, spins = (u[j] for u in (rows, hold, g, root, spins))
        out.append(m); lv.append(leaves)
    return torch.cat(out), torch.cat(lv)


def stats(p, r):
    e = (p - r).abs()
    mid = (r > .05) & (r < .95)
    return {"mae": [round(x, 5) for x in e.mean(0).tolist()], "bias": [round(x, 5) for x in (p - r).mean(0).tolist()], "all": round(e.mean().item(), 5), "mid": round(e[mid].mean().item(), 5),
            "bias_mid": round((p - r)[mid].mean().item(), 5), "in005": round((e <= .005).float().mean().item(), 4), "in005_mid": round((e[mid] <= .005).float().mean().item(), 4), "in01_mid": round((e[mid] <= .01).float().mean().item(), 4),
            "p95": round(e.flatten().kthvalue(int(.95 * e.numel())).values.item(), 4), "mid_share": round(mid.float().mean().item(), 4)}


def ref(n, name, V, ks, step):
    """Reference values of the first n roots with the label function; saved after every block, finished ones are skipped."""
    if load_ref(name, "d0") is not None and len(load_ref(name, "d0")) >= n:
        return
    F, R, t, part = os.path.join(OUT, f"search-ref-{name}.npz"), roots(n), time.time(), []
    for i in range(0, n, step):
        if D.stop():
            sys.exit()
        part.append(shown(V, [u[i:i + step] for u in R], ks, step)[0])
        if (i // step) % 10 == 9 or i + step >= n:
            np.savez(F, **{k: torch.cat([p[k] for p in part]).cpu().numpy() for k in part[0]})
            print(name, i + step, round(time.time() - t), "s", flush=True)


def load_ref(name, k):
    F = os.path.join(OUT, f"search-ref-{name}.npz")
    return torch.from_numpy(np.load(F)[k]).to(dev) if os.path.exists(F) else None


def run(name):
    V, t = student_values(name), time.time()
    r = {"model": name}
    big = {"d0": load_ref("plain0", "d0"), "q0": load_ref("quiet0", "d0"), "d1": load_ref("plain1", "d1k6"), "q1": load_ref("quiet1", "d1k6")}

    def put(tag, v, rf, lv=None):
        if rf is not None:
            m = min(len(rf), len(v))
            r[tag] = stats(v[:m], rf[:m]) | {"roots": m}
        if lv is not None:
            r[tag] = r.get(tag, {}) | {"leaves_mean_p50_p95_max": [round(lv.mean().item()), *[round(lv.quantile(x).item()) for x in (.5, .95, 1.)]]}
    n0, n1 = len(big["d0"]), len(big["d1"])
    o, l = shown(V, [u[:n0] for u in roots(n0)], [], 64)
    put("d0", o["d0"], big["d0"], l["d0"]); put("d0_vs_q1ref", o["d0"], big["q1"])
    put("d0_nomir", shown(lambda *x: V(*x, mir=False), [u[:n0] for u in roots(n0)], [], 64)[0]["d0"], big["d0"])
    o, l = shown(Quiet(V), [u[:n0] for u in roots(n0)], [], 64)
    put("q0", o["d0"], big["q0"], l["d0"]); put("q0_vs_q1ref", o["d0"], big["q1"])
    R1 = roots(n1)
    for tag, W, rf in (("d1", V, "d1"), ("q1", Quiet(V), "q1")):
        o, l = shown(W, R1, [1, 2, 4], 16)
        for k in (1, 2, 4):
            put(f"{tag}k{k}", o[f"d1k{k}"], big[rf], l[f"d1k{k}"])
    if all("mask" in p for p in name.split("+")):
        for d, b in ((1, 4), (1, 8), (2, 4), (2, 8), (3, 4)):
            v, l = open_loop(V, R1, d, b)
            put(f"open{d}b{b}", v, big["q1"], l)
    r["sec"] = round(time.time() - t)
    print(json.dumps(r), flush=True)
    open(os.path.join(OUT, "search.jsonl"), "a").write(json.dumps(r) + "\n")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "ref":
        L = label_values(D.Teacher())
        ref(4000, "plain0", L, [], 40); ref(2000, "quiet0", Quiet(L), [], 40)
        ref(int(a[1]), "plain1", L, [6], 8); ref(int(a[1]), "quiet1", Quiet(L), [6], 8)
    else:
        for name in a[1:]:
            run(name)
