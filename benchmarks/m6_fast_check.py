"""Checks and timings of m6_fast.py against the reference code of m6_gpu_fvi.py / m6_common.py, in one process.

Usage: <venv python> m6_fast_check.py <work folder> <ckpt.pt> logic|nets|time [--out file.json] [trainer arguments ...]
  logic  whole segments, reference vs fast, with both nets replaced by an integer hash and every random number fixed: must be
         bit-for-bit the same states and the same targets; then exploration, store and one training step on equal random draws
  nets   dense inputs, net values and gradients, with float32 as the yardstick
  time   reference (as is), reference + fast move features, m6_fast.install(): alternating rounds of 65,536 states
The checkpoint is copied into the work folder; nothing else is written there or anywhere else."""
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK, CKPT, MODE = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
REST = sys.argv[4:]
OUT = REST.pop(REST.index("--out") + 1) if "--out" in REST else None
REST = [a for a in REST if a != "--out"]
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import m6_fast as X  # noqa: E402
import m6_common as C  # noqa: E402

os.makedirs(os.path.join(WORK, "check"), exist_ok=True)
shutil.copy(CKPT, os.path.join(WORK, "check", "ckpt.pt"))
os.chdir(os.path.dirname(os.path.abspath(C.__file__)))
src = open(os.path.join(os.path.dirname(os.path.abspath(C.__file__)), "m6_gpu_fvi.py"), encoding="utf-8").read()
src = src[:src.index("last = {k: time.time()")].replace("os.path.join(C.M6, A.tag)", "os.path.join(%r, A.tag)" % WORK)
sys.argv = ["m6_gpu_fvi.py", "check", "--hours", "9", "--arch", "row", "--width", "1024", "--depth", "4", "--init-proxy", "x", "--ring", "262144",
            "--ema", "0.995", "--lam", "0.95", "--gpu-gb", "1.5", "--fast", "0", *REST]
g = {"__name__": "trainer"}
exec(compile(src, "m6_gpu_fvi.py", "exec"), g)
A, S, E, u8, dev = g["A"], g["S"], g["E"], torch.uint8, "cuda"
ref_children, ref_values = C.children, C.child_values
ref_feats, REF = C.move_feats, {k: g[k] for k in ("segment", "store", "train_step")}
X.kernels()
X.install(g)
NEW = {k: g[k] for k in REF}
assert NEW["segment"] is not REF["segment"]


def same(name, ok):
    print(("same      " if ok else "DIFFERENT ") + name, flush=True)
    return ok


def states():
    rows, hold, g0, q = (E[j][g["order"][0][:2048]] for j in range(4))
    g1, q2, qf = X.queue_step(g0.to(u8), q.to(u8), torch.rand(len(rows), device=dev))
    return rows, hold, g0, q, g1, q2, qf


def logic():
    real, ptr, pool = torch.rand, [0], g["fresh"](200000)
    child_values, call = ref_values, X.Frozen.__call__
    prefilter = C.prefilter

    def fixed(*a, **k):
        return torch.full(list(a[0]) if isinstance(a[0], (tuple, list, torch.Size)) else list(a), .5, device=dev)

    def fresh(k):
        i, ptr[0] = ptr[0], ptr[0] + k
        return tuple(x[i:i + k].clone() for x in pool)

    # the reference takes the random child by its rank in the last layer, the fast filter by position: same law, made equal here
    def by_position(proxy, owner, rows, hold, kind, lines, g1, q, n, k, heads=("any",), mf=None):
        s = C.shift(C.child_values(proxy, owner, rows, hold, g1, q, mf=mf), kind, lines, heads)
        cnt = torch.bincount(owner, minlength=n)
        st, ar, keep = torch.cumsum(cnt, 0) - cnt, torch.arange(len(owner), device=dev), torch.zeros(len(owner), dtype=torch.bool, device=dev)
        for i in range(s.shape[1]):
            srt = torch.argsort((owner << 30) + ((1 - s[:, i].double()) * (1 << 29)).long(), stable=True)
            keep[srt[ar - st[owner[srt]] < k]] = True
        has, rnd = cnt > 0, torch.argsort(owner, stable=True)[(st + (cnt * .5).long().minimum(cnt - 1)).clamp(0, len(owner) - 1)]
        keep[rnd[has]] = True
        return torch.nonzero(keep).squeeze(1), torch.where(has, (torch.cumsum(keep, 0) - 1)[rnd], -1)

    W = torch.randint(1, 2 ** 61, (28,), generator=torch.Generator().manual_seed(3)).to(dev) | 1

    def hashed(net, rows, hold, g1, q):
        k = (rows.long() * W[:20]).sum(1) + hold.long() * W[20] + g1.long() * W[21] + (q.long() * W[22:27]).sum(1) + (net is g["ema"]) * W[27]
        x, out = torch.ones(len(k), device=dev), []
        for _ in range(C.NL):
            k = (k ^ ((k >> 29) & (2 ** 35 - 1))) * (0xBF58476D1CE4E5B9 - (1 << 64))
            u = ((k >> 40) & 1023).float() / 1024
            x = x * (1 - u * u * .5)
            out.append(x)
        return torch.stack(out, 1)

    def fast_hashed(self, rows, hold, g1, qf, owner, mf, kind, lines, idx=None, chunk=0, own=None, twin=0, q=None, share=False):
        ix = torch.arange(len(rows), device=dev) if idx is None else idx.long()
        base = ix % twin if twin else ix
        f = qf.float()[:, :35].view(-1, 5, 7)
        qq = torch.where(f.sum(2) > 0, f.argmax(2), 7)
        return C.shift(hashed(self.net, rows[base], hold[base], g1[owner[base].long()], qq[(owner[base] if own is None else own).long()]), kind[base], lines[base])

    g["fresh"], C.prefilter = fresh, by_position
    C.child_values = lambda net, owner, rows, hold, g1, q, sym=False, mf=None: hashed(net, rows, hold, g1[owner], q[owner])
    X.Frozen.__call__ = fast_hashed                              # both sides use the grouped order of C.children, so that ties fall alike
    if g.get("BEAM") is not None:
        g["BEAM"].value = lambda rows, hold, bag: hashed(g["BEAM"], rows, hold, bag, torch.zeros(len(rows), 5, dtype=torch.long, device=dev))
    ok, worst, n = True, 0.0, 0
    for r in range(4):
        ix, before, res = g["order"][r][:512], [x.clone() for x in E], []
        for f in (REF, NEW):
            for x, y in zip(E, before):
                x.copy_(y)
            for v in S.values():
                v.zero_()
            ptr[0], g["iters"], torch.rand, C.move_feats = 0, 1, fixed, ref_feats
            out = f["segment"](ix)
            torch.rand = real
            res.append((out, [x[ix].clone() for x in E], [S[k].item() for k in ("n", "dead", "won", "reset", "cut")]))
        a, b = res
        ok &= all((x.long() == y.long()).all().item() for x, y in zip(a[0][:4] + a[1], b[0][:4] + b[1])) and a[2] == b[2]
        worst, n = max(worst, (a[0][4] - b[0][4]).abs().max().item()), n + len(a[0][4])
    ok = same(f"segment, --deep {getattr(A, 'deep', 0)} --beam {getattr(A, 'beam', 0)}: {n} states, games after it, counters; largest target difference {worst:.1e}", ok and worst < 1e-6)
    C.child_values, X.Frozen.__call__, C.prefilter = child_values, call, prefilter

    # exploration
    rows, hold, g0, q, g1, q2, qf = states()
    st, cnt, o, cr, ch, kd, ln = X.children(rows, hold.to(u8), q[:, 0].to(u8))
    o, n = o.long(), len(rows)
    v = hashed(g["ema"], cr, ch, g1[o], q2[o])
    u, z, need = torch.rand(n, device=dev), torch.rand(len(v), device=dev), torch.randint(1, 6, (n,), device=dev)
    rnd = torch.where(cnt > 0, st, -1).int()
    b, (m, vc, c) = torch.empty(n, dtype=torch.int32, device=dev), (torch.empty(n, C.NL, device=dev) for _ in range(3))
    X.kernels()("chooseK", n, v, C.NL, st, cnt, n, need.to(u8), u, z, rnd, None, .2, .4, .5, .001, b, m, vc, c)
    lg = torch.logit(v.gather(1, need[o][:, None] - 1).squeeze(1).clamp(1e-6, 1 - 1e-6))
    gum = -torch.log(-torch.log(z.clamp(1e-12, 1 - 1e-7)))
    w = torch.where(u < .2, rnd, C.argbest(o, torch.where((u > .6)[o], lg + .5 * gum, lg), n))
    mm = C.rowmax(o, v, n)
    ok &= same(f"choice with 20% uniform and 40% Gumbel moves, {n} states", (b == w).all().item() and torch.equal(m, mm)
               and torch.equal(c > 0, (v[w.clamp(min=0).long()] >= mm - .001) & (w >= 0)[:, None]))
    # store (test shapes out, empty board in)
    rows = torch.cat([g["base"][:20000], torch.zeros(5, 20, dtype=torch.int16, device=dev), torch.from_numpy(g["starts"]["real_rows"]).to(dev).short()])
    n, res = len(rows), []
    y = torch.rand(n, g["NOUT"], device=dev)
    for f in (REF, NEW):
        g["rp"] = g["rn"] = 0
        for x in g["R"].values():
            x.zero_()
        k = f["store"](rows, torch.arange(n, device=dev) % 15, torch.arange(n, device=dev) % 127 + 1, (torch.arange(5 * n, device=dev) % 7).view(n, 5), y)
        res.append([k, g["rp"], g["rn"]] + [x.clone() for x in g["R"].values()])
    ok &= same(f"store: {res[0][0]} of {n} states kept", res[0][:3] == res[1][:3] and all(torch.equal(x, y) for x, y in zip(res[0][3:], res[1][3:])))
    # one training step from the same weights and the same sample
    opts = [g[k] for k in ("net", "prox", "ema", "opt", "popt")]
    import copy
    start, res = [copy.deepcopy(x.state_dict()) for x in opts], []
    old = {k: p.clone() for k, p in g["net"].named_parameters()}
    for f in (REF, NEW):
        for x, sd in zip(opts, start):
            x.load_state_dict(copy.deepcopy(sd))
        g["debt"], C.move_feats = 1, ref_feats
        torch.manual_seed(5)
        loss = f["train_step"](3e-4).item()
        res.append((loss, {k: p.detach().clone() for k, p in g["net"].named_parameters()}, {k: p.detach().clone() for k, p in g["ema"].named_parameters()},
                    {k: p.detach().clone() for k, p in g["prox"].named_parameters()}))
    a, b = res
    step = max(((a[1][k] - b[1][k]).norm() / (a[1][k] - old[k]).norm()).item() for k in old)
    print(f"train step: loss {a[0]:.6f} / {b[0]:.6f}, worst difference of an update relative to the update {step:.4f} (bfloat16 rounding)")
    ok &= same("train step: loss within 1e-4, updates within 5%", abs(a[0] - b[0]) < 1e-4 and step < .05)
    X.check()
    sys.exit(0 if ok else 1)


def full(net, *a, mf):
    """The reference net without bfloat16 matrix products."""
    r, bf, qf = torch.autocast, C.board_feat, C.queue_feat
    torch.autocast = lambda d, dtype=None, enabled=True: r(d, enabled=False)
    C.board_feat, C.queue_feat = (lambda *z: bf(*z).float()), (lambda *z: qf(*z).float())
    try:
        n = C.Net(**net.cfg).to(dev)
        n.load_state_dict(net.state_dict())
        return n, n(*a, mf=mf.float())
    finally:
        torch.autocast, C.board_feat, C.queue_feat = r, bf, qf


def nets():
    fast_values = C.child_values
    C.move_feats, C.child_values, C.children = ref_feats, ref_values, ref_children
    rows, hold, g0, q, g1, q2, qf = states()
    ok = same("queue features", torch.equal(qf, C.queue_feat(g1.long(), q2.long())))
    st, cnt, o, cr, ch, kd, ln = X.children(rows, hold.to(u8), q[:, 0].to(u8))
    a = C.children(rows, hold, q[:, 0])
    i, o, ch64, n = torch.argsort(a[0], stable=True), o.long(), ch.long(), len(o)
    ok &= same(f"children, {n}", all(torch.equal(x[i].long(), y.long()) for x, y in zip(a, (o, cr, ch, kd, ln))))
    mf = ref_feats(cr, ch64, q2.long()[o], 1)
    ok &= same("move features", torch.equal(mf, X.move_feats(cr, ch, q2[o], 1)))
    ok &= same("dense input", torch.equal(X.net_input(cr, ch, g1, o.int(), mf)[0], torch.cat([C.board_feat(cr, ch64, g1.long()[o]), mf], 1)))
    known = torch.cat([torch.zeros_like(q2[:, :1]), q2[:, :4]], 1)
    m0 = X.move_feats(cr, ch, torch.cat([q2[:, :4], torch.full_like(q2[:, :1], 7)], 1)[o], 1)
    for p, t in ((0, 0), (5, n)):
        ref = ref_feats(cr, ch64, torch.cat([q2[:, :4], torch.full_like(q2[:, :1], p)], 1).long()[o], 1)
        y = X.net_input(cr, ch, g1, o.int(), m0, torch.arange(n, device=dev, dtype=torch.int32) + t, twin=n, q=known)[0]
        ok &= same(f"move features shared by all reveals, revealed piece {p}", torch.equal(y[:, 356:], ref))
    for name in ("ema", "prox"):
        net = g[name]
        v = C.shift(C.child_values(net, o, cr, ch64, g1.long(), q2.long(), mf=mf), kd, ln)
        w = X.Frozen(C, net)(cr, ch, g1, qf, o.int(), mf, kd, ln)
        with torch.no_grad():
            t = C.shift(torch.cat([torch.sigmoid(full(net, cr[j], ch64[j], g1.long()[o[j]], q2.long()[o[j]], mf=mf[j])[1])
                                   for j in torch.arange(n, device=dev).split(8192)]), kd, ln)
        for z in (net.look,):                                    # the general replacement, hidden queue pieces included
            q3 = torch.where(torch.arange(5, device=dev) < 3, q2.long(), 7)
            j = slice(0, 20000)
            d = fast_values(net, o[j], cr[j], ch64[j], g1.long(), q3) - ref_values(net, o[j], cr[j], ch64[j], g1.long(), q3)
            print(f"{name:5s} child_values with 2 hidden pieces: mean {d.mean():.1e}  abs {d.abs().mean():.1e}  max {d.abs().max():.4f}")
        for k, d in (("fast - reference", w - v), ("reference - float32", v - t), ("fast - float32", w - t)):
            print(f"{name:5s} {k:20s} mean {d.mean():.1e}  abs {d.abs().mean():.1e}  max {d.abs().max():.4f}")
    if g.get("BEAM") is not None:
        d = g["BEAM"].value(cr, ch64, g1.long()[o]) - type(g["BEAM"]).value(g["BEAM"], cr, ch64, g1.long()[o])
        print(f"beam net: mean {d.mean():.1e}  abs {d.abs().mean():.1e}  max {d.abs().max():.4f}")
    X.check()
    sys.exit(0 if ok else 1)


def timing():
    ROUNDS = 3 if getattr(A, "deep", 0) or getattr(A, "beam", 0) else 5
    def sync():
        torch.cuda.synchronize()
        return time.perf_counter()

    if getattr(A, "deep", 0) or getattr(A, "beam", 0):
        C.CHUNK = 16384                                      # the reference does not fit into 1.5 GB with 65536 (4 times fewer net rows per call)
    order, new = g["order"].flatten(), (C.child_values, C.children)
    old = (ref_values, ref_children)
    beam_net = g.get("BEAM")
    fast_value = beam_net.value if beam_net is not None else None
    V = {"reference": (REF, ref_feats, old), "reference+move_feats": (REF, X.move_feats, old), "install": (NEW, X.move_feats, new)}
    res = {k: [] for k in V}
    for r in range(-1, ROUNDS):
        for k, (f, mf, (C.child_values, C.children)) in V.items():
            if beam_net is not None:
                beam_net.value = fast_value if f is NEW else type(beam_net).value.__get__(beam_net)
            torch.cuda.empty_cache()
            C.move_feats, e0, a, n = mf, C.EVALS, sync(), 0
            for ix in order[(r + 1) * 4096:][:4096].split(A.group):
                n += f["store"](*f["segment"](ix))
                g["iters"] += 1
            b = sync()
            g["debt"] = n * A.reuse / A.batch
            for _ in range(int(g["debt"])):
                f["train_step"](1e-6)
                g["updates"] += 1; g["debt"] -= 1
            if r >= 0:
                res[k].append((n, b - a, sync() - b, C.EVALS - e0))
    X.check()
    out = {"deep": getattr(A, "deep", 0), "beam": getattr(A, "beam", 0), "group": A.group, "reference_net_chunk": C.CHUNK, "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}
    for k, v in res.items():
        n, a, b, e = map(sum, zip(*v))
        out[k] = {"samples_s": round(n / (a + b)), "net_evals_M_s": round(e / (a + b) / 1e6, 3), "selfplay_s_per_65536": round(a / len(v), 3),
                  "train_s_per_65536": round(b / len(v), 3), "round_s": [round(x[1] + x[2], 2) for x in v]}
    out["speedup"] = round(out["install"]["samples_s"] / out["reference"]["samples_s"], 2)
    out["speedup_over_move_feats_only"] = round(out["install"]["samples_s"] / out["reference+move_feats"]["samples_s"], 2)
    print(json.dumps(out, indent=1))
    if OUT:
        json.dump(out, open(OUT, "w"), indent=1)


{"logic": logic, "nets": nets, "time": timing}[MODE]()
