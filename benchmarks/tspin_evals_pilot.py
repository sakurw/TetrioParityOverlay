"""G6: exact tables of other T-spin evaluations in the pilot worlds, checked by Monte Carlo (docs/TSPIN_EVALS_20261222.md).

Usage: <venv python> tspin_evals_pilot.py <bag|iid> <out.json> [--starts 2000] [--games 100] [--concrete-games 20]
                                          [--exe EdgeVerify.exe] [--threads 4] [--gpu-gb 3.4]

Worlds (graph arrays written by `EdgeVerify export-layers`, edges carry kind 1 TSM / 2 TSS / 3 TSD / 4 TST):
  bag  results/m2/layers-bag5: shapes with bump <= 4, 7-bag remainder (127) x full HOLD (8). Few spins are not TSM.
  iid  results/m2/layers-iid5: shapes with bump <= 7, i.i.d. pieces, HOLD = "T or not". Has TSS and TSD edges, no TST edges.
One turn = one drawn piece (storing into an empty HOLD is a turn without placement). A T is placed only as a T-spin.

Every evaluation is one instance of  X(s) = E_p [ max_a  rew[kind] + (cnt[kind] ? Y : X)(child) ]  (0 if no move):
  P_n   cnt = spins, Y = P_{n-1}                 V    rew = 1 per spin            A   rew = 0/2/4/6 (TSM/TSS/TSD/TST)
  Q_n   cnt = TSD or better, Y = Q_{n-1}         S1   cnt = TST, Y = 1            F_k cnt = spins, Y = 1, X = F_{k-1}
  D_m   on a T draw: the T must be spun at once, Y = D_{m-1}, no storing; otherwise like X with no reward
  C_k   -E[min(turns to the next spin, k)] maximised (dead end counts as k)
"own" = its own optimum. pi3 = the policy that maximises P_3 afresh every turn (near-ties: P_2, P_1, edge order),
piV = the V-optimal policy; for both V, A and the kind of the next spin (K1..K4) are evaluated.
MC: (graph) play on the graph with the solved table as policy; (concrete) play on real rows through
`EdgeVerify fullboard-expand`, keeping only moves whose result is exactly a state of the world.
"""
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import torch

A_ = sys.argv[1:]


def o_(n, d):
    return type(d)(A_[A_.index(n) + 1]) if n in A_ else d


MODE, OUTJ = A_[0], A_[1]
PONLY = "--policy-only" in A_  # only the policy evaluation (adds to an existing OUTJ of the same world)
NST, GAMES, CGAMES = o_("--starts", 2000), o_("--games", 100), o_("--concrete-games", 20)
THREADS = o_("--threads", 4)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
EXE = os.path.abspath(o_("--exe", os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")))
D = os.path.join(M2, "layers-bag5" if MODE == "bag" else "layers-iid5")
BAG = MODE == "bag"
torch.set_num_threads(THREADS)
CPU = "--cpu" in A_
dev = torch.device("cpu" if CPU else "cuda")
SD = torch.device("cpu") if BAG else dev  # where whole tables live
if not CPU:
    torch.cuda.set_per_process_memory_fraction(o_("--gpu-gb", 3.4) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
t0_ = time.time()


def log(*a):
    print(f"[{(time.time() - t0_) / 60:6.1f}m]", *a, flush=True)


T = 5
ATT = [0., 0., 2., 4., 6.]  # by kind; every kind-1 edge clears one line (TSM single = 0 attack)
LIN = [0., 1., 1., 2., 3.]
ONE = [0., 1., 1., 1., 1.]
SPINS, NONE = [0, 1, 1, 1, 1], [0, 0, 0, 0, 0]
TSDP, TSTO = [0, 0, 0, 1, 1], [0, 0, 0, 0, 1]
NEG = -1e30

meta = json.load(open(os.path.join(D, "meta.json")))
S = meta["shapes"]
N = S * 20
NH, NB = (8, 127) if BAG else (2, 1)
off = np.fromfile(os.path.join(D, "offsets.i32"), "<i4").astype(np.int64)
nx = np.fromfile(os.path.join(D, "next.i32"), "<i4")
dh = np.fromfile(os.path.join(D, "dh.i8"), "i1").astype(np.int32)
my = np.fromfile(os.path.join(D, "maxy.i8"), "i1").astype(np.int32)
kd = np.fromfile(os.path.join(D, "kind.u8"), "u1")
shp = np.fromfile(os.path.join(D, "shapes.bin"), np.dtype([("h", "i1", 10), ("roof", "<i2"), ("b", "i1")]))
own = np.repeat(np.arange(S * 7), np.diff(off))
keep = nx >= 0
own, nx, dh, my, kd = own[keep], nx[keep], dh[keep], my[keep], kd[keep]
G = []  # edges per piece, sorted by shape
for p in range(7):
    e = np.nonzero(own % 7 == p)[0]
    s_ = own[e] // 7
    G.append({"s": torch.from_numpy(s_).to(dev), "nx": torch.from_numpy(nx[e].astype(np.int64)).to(dev),
              "dh": torch.from_numpy(dh[e]).to(dev), "my": torch.from_numpy(my[e]).to(dev), "k": torch.from_numpy(kd[e].astype(np.int64)).to(dev),
              "off": torch.from_numpy(np.searchsorted(s_, np.arange(S + 1))).to(dev)})
    assert ((kd[e] > 0) == (p == T)).all()
KINDS = np.bincount(kd, minlength=5).tolist()
log(MODE, "shapes", S, "edges in range", len(nx), "kinds", KINDS)
R = {"world": MODE, "shapes": S, "states": N * NH * NB, "edges_in_range": int(len(nx)), "edge_kinds": KINDS,
     "tables": {}, "mc_graph": {}, "mc_concrete": {}}
if PONLY:
    R = json.load(open(OUTJ, encoding="utf-8"))
    assert R["world"] == MODE and R["shapes"] == S
BN = [[(127 if (b & ~(1 << p)) == 0 else b & ~(1 << p)) if b >> p & 1 else -1 for p in range(7)] for b in range(128)]
ORDER = sorted(range(1, 127), key=lambda b: bin(b).count("1")) + [127]


class Spec:
    def __init__(s, rew=NONE, cnt=NONE, Y=None, X=None, dmode=False, dead=0.0, add=0.0, tol=1e-5):
        s.rew = torch.tensor(rew, dtype=torch.float32, device=dev)
        s.cnt = torch.tensor(cnt, dtype=torch.bool, device=dev)
        s.Y, s.X, s.dmode, s.dead, s.add, s.tol = Y, X, dmode, dead, add, tol


def new_table():
    return torch.zeros((NB, N + 1, NH), device=SD)


def sl(tab, bi):
    return None if tab is None else tab[bi].to(dev).float()


HS = [torch.arange(20, device=dev)] if BAG else [torch.arange(h, h + 1, device=dev) for h in range(19, -1, -1)]
ATOM = {}


def atoms(q, hi):
    """(segment, target, kind) of every edge of piece q x heights of block hi; invalid moves point to row N."""
    if (q, hi) in ATOM:
        return ATOM[(q, hi)]
    g, hs = G[q], HS[hi]
    H = len(hs)
    h = hs[None, :]
    ok = ((h + g["my"][:, None]) < 20) & ((h + g["dh"][:, None]) < 20)
    tgt = torch.where(ok, g["nx"][:, None] * 20 + h + g["dh"][:, None], N).reshape(-1)
    seg = (g["s"][:, None] * H + torch.arange(H, device=dev)).reshape(-1)
    k = g["k"][:, None].expand(-1, H).reshape(-1)
    if BAG:
        m = tgt < N
        ATOM[(q, hi)] = (seg[m], tgt[m], k[m])
        return ATOM[(q, hi)]
    return seg, tgt, k


def cand(sp, Xs, Ys, tgt, k, count):
    v = Xs[tgt]
    if count:
        y = Ys[tgt] if Ys is not None else torch.zeros((), device=dev)
        v = torch.where(sp.cnt[k][:, None], y, v) + sp.rew[k][:, None]
    return v.masked_fill((tgt == N)[:, None], NEG)


def segmax(v, seg, n):
    return torch.full((n, v.shape[1]), NEG, device=dev).scatter_reduce_(0, seg[:, None].expand(-1, v.shape[1]), v, "amax")


def best_block(sp, bi, hi, Xcur):
    """E_p max_a for all states (bag set bi, height block hi, all holds). Xcur(b) = GPU slice of the continuation."""
    hs = HS[hi]
    n = S * len(hs)
    rows = (torch.arange(S, device=dev)[:, None] * 20 + hs).reshape(-1)
    tot = torch.zeros(n, NH, device=dev)
    if not BAG:
        Xs, Ys = Xcur(0), sl(sp.Y, 0)
        a = atoms(T, hi)
        spinc = segmax(cand(sp, Xs, Ys, a[1], a[2], True), a[0], n)
        held = segmax(cand(sp, Xs, None, a[1], a[2], False), a[0], n) if sp.dmode else spinc
        for p in range(7):
            if p == T:
                b = spinc.clone()
                if not sp.dmode:
                    b[:, 0] = torch.maximum(b[:, 0], Xs[rows, 1])
            else:
                a = atoms(p, hi)
                b = segmax(cand(sp, Xs, None, a[1], a[2], False), a[0], n)
                b[:, 1] = torch.maximum(b[:, 1], held[:, 0])
            tot += torch.where(b < -1e29, sp.dead, b) / 7
        return tot
    mem = [p for p in range(7) if bi >> p & 1]
    for p in mem:
        bn = BN[bi][p] - 1
        Xs, Ys = Xcur(bn), sl(sp.Y, bn)
        a = atoms(p, hi)
        b = segmax(cand(sp, Xs, Ys, a[1], a[2], p == T), a[0], n)
        if not (sp.dmode and p == T):  # D_m on a T draw: the drawn T must be spun now
            b[:, 7] = torch.maximum(b[:, 7], Xs[rows, p])
            for q in range(7):
                if q != p:
                    a = atoms(q, hi)
                    y = None if Ys is None else Ys[:, p:p + 1]
                    b[:, q] = torch.maximum(b[:, q], segmax(cand(sp, Xs[:, p:p + 1], y, a[1], a[2], q == T and not sp.dmode), a[0], n)[:, 0])
        tot += torch.where(b < -1e29, sp.dead, b) / len(mem)
    return tot


def mean64(m):
    return sum(float(c.double().sum()) for c in m.reshape(-1).split(1 << 24)) / m.numel()


def solve(sp, layered=False, name=""):
    """Fixed point (Gauss-Seidel by bag order / height), or one sweep from sp.X when layered."""
    t0 = time.time()
    X = new_table()
    src = sp.X.to(SD) if layered else X
    for it in range(1 if layered else 400):
        d = 0.0
        for b in (ORDER if BAG else [1]):
            for hi in range(len(HS)):
                v = best_block(sp, b, hi, lambda bn: sl(src, bn)) + sp.add
                if BAG:
                    v = v.cpu()
                    if b == 127:
                        d = float((v - X[126, :N]).abs().max())
                    X[b - 1, :N] = v
                else:
                    r = torch.arange(S, device=dev) * 20 + int(HS[hi][0])
                    d = max(d, float((v - X[0, r]).abs().max()))
                    X[0, r] = v
        if d < sp.tol:
            break
    m = X[:, :N]
    R["tables"][name] = {"sweeps": it + 1, "seconds": round(time.time() - t0, 1), "max": round(float(m.max()), 4), "min": round(float(m.min()), 4),
                         "mean_all_states": round(mean64(m), 5), "share_abs_ge_0.005": round(sum(int((c.abs() >= 0.005).sum()) for c in m.flatten().split(1 << 24)) / m.numel(), 4)}
    log("table", name, json.dumps(R["tables"][name]))
    return X


# ---------------- graph play ----------------
def moves_of(s, h, hold, p):
    """All legal choices: owner, next row index (shape*20+h), hold after, kind. Order per owner: drawn piece, held piece, store."""
    O, TG, HA, K = [], [], [], []
    ar = torch.arange(len(s), device=dev)
    for held in (False, True):
        for q in range(7):
            if BAG:
                m = (hold == q) & (p != q) if held else p == q
            else:
                if held and q != T:
                    continue
                m = (hold == 1) & (p != T) if held else p == q
            i = ar[m]
            if not len(i):
                continue
            g = G[q]
            lo = g["off"][s[i]]
            c = g["off"][s[i] + 1] - lo
            rep = torch.repeat_interleave(torch.arange(len(i), device=dev), c)
            e = torch.repeat_interleave(lo - torch.cumsum(c, 0) + c, c) + torch.arange(len(rep), device=dev)
            hh = h[i][rep]
            ok = (hh + g["my"][e] < 20) & (hh + g["dh"][e] < 20)
            rep, e, hh = rep[ok], e[ok], hh[ok]
            O.append(i[rep]); TG.append(g["nx"][e] * 20 + hh + g["dh"][e]); K.append(g["k"][e])
            HA.append((p[i][rep] if BAG else torch.zeros_like(rep)) if held else hold[i][rep])
    i = ar[(hold == 7) if BAG else (hold == 0) & (p == T)]
    O.append(i); TG.append(s[i] * 20 + h[i]); K.append(torch.zeros_like(i)); HA.append(p[i] if BAG else torch.ones_like(i))
    return torch.cat(O), torch.cat(TG), torch.cat(HA), torch.cat(K)


def look(tab, bn, tg, ha):
    if tab is None:
        return torch.zeros(len(tg), device=dev)
    ix = (bn * (N + 1) + tg) * NH + ha
    return tab.view(-1)[ix.to(tab.device)].to(dev).float()


def pick(owner, score, n):
    """argmax per owner, first in order on ties; -1 without a candidate"""
    m = torch.full((n,), NEG, device=dev).scatter_reduce_(0, owner, score, "amax")
    idx = torch.where((score == m[owner]) & (score > -1e29), torch.arange(len(owner), device=dev), len(owner))
    c = torch.full((n,), len(owner), device=dev).scatter_reduce_(0, owner, idx, "amin")
    return torch.where(c == len(owner), -1, c)


KEYS = ("spins", "att", "lines", "tsd", "tst", "first_kind", "first_turn", "tdraws", "tok")
ATT_T, LIN_T = torch.tensor(ATT, device=dev), torch.tensor(LIN, device=dev)


def record(rec, al, a, t, isT, isTa, kk):
    """al = alive games, a = games with a move, kk = kind of their move"""
    rec["tdraws"][al] += isT.float()
    sp = kk > 0
    rec["tok"][a] += (sp & isTa).float()
    first = sp & (rec["spins"][a] == 0)
    rec["first_kind"][a] = torch.where(first, kk.float(), rec["first_kind"][a])
    rec["first_turn"][a] = torch.where(first, t + 1.0, rec["first_turn"][a])
    rec["spins"][a] += sp.float()
    rec["att"][a] += ATT_T[kk]
    rec["lines"][a] += LIN_T[kk]
    rec["tsd"][a] += (kk >= 3).float()
    rec["tst"][a] += (kk == 4).float()


def play_graph(st, scorer, stop, cap=600, seed=1):
    """st = (shape, h, hold, bag) per game; scorer(rec, alive, t, bag idx, target row, hold after, kind, drawn, owner)."""
    s, h, hold, bag = (x.clone() for x in st)
    n = len(s)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    rec = {k: torch.zeros(n, device=dev) for k in KEYS}
    alive = torch.arange(n, device=dev)
    for t in range(cap):
        if not len(alive):
            break
        if BAG:
            mem = ((bag[alive][:, None] >> torch.arange(7, device=dev)) & 1).float()
            p = torch.multinomial(mem, 1, generator=gen).squeeze(1)
            rest = bag[alive] & ~(1 << p)
            bn = torch.where(rest == 0, 127, rest)
        else:
            p = torch.randint(0, 7, (len(alive),), device=dev, generator=gen)
            bn = torch.ones(len(alive), dtype=torch.long, device=dev)
        o, tg, ha, k = moves_of(s[alive], h[alive], hold[alive], p)
        c = pick(o, scorer(rec, alive, t, bn[o] - 1, tg, ha, k, p[o], o), len(alive))
        ok = c >= 0
        a, c = alive[ok], c[ok]
        record(rec, alive, a, t, p == T, p[ok] == T, k[c])
        s[a], h[a], hold[a], bag[a] = tg[c] // 20, tg[c] % 20, ha[c], bn[ok]
        alive = a[~stop(rec, a, t + 1)]
    assert not len(alive), "turn cap reached"
    return rec


def summarize(name, pred, val, per, where):
    v = val.double().view(-1, per).cpu().numpy()
    e = v.mean(1)
    d = e - pred
    se = v.std(1, ddof=1) / np.sqrt(per)
    row = {"starts": len(pred), "games_per_start": per, "table_mean": round(float(pred.mean()), 4), "mc_mean": round(float(e.mean()), 4),
           "mc_minus_table": round(float(d.mean()), 4), "ci95_half": round(float(1.96 * d.std(ddof=1) / np.sqrt(len(d))), 4),
           "mean_abs_diff": round(float(np.abs(d).mean()), 4), "noise_only_mean_abs": round(float((se * np.sqrt(2 / np.pi)).mean()), 4),
           "corr": round(float(np.corrcoef(pred, e)[0, 1]), 4) if e.std() > 0 and pred.std() > 0 else None}
    R[where][name] = row
    log(where, name, json.dumps(row))
    json.dump(R, open(OUTJ, "w", encoding="utf-8"), indent=1)


# ---------------- concrete play ----------------
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
TMP = os.path.join(M2, f"g6-pilot-{os.getpid()}")


def expand(rows, hold, p):
    r = np.zeros(len(rows), REC)
    r["rows"], r["hold"], r["bag"] = rows, hold, 1 << p
    r.tofile(TMP + "-in.bin")
    subprocess.run([EXE, "fullboard-expand", TMP + "-in.bin", TMP + "-out.bin", str(THREADS)], check=True, capture_output=True, timeout=600)
    data = np.fromfile(TMP + "-out.bin", np.uint8)
    cnt, hdr, pos = np.zeros(len(r), np.int64), np.zeros(len(r), np.int64), 16
    for i in range(len(r)):
        cnt[i], hdr[i] = struct.unpack_from("<i", data, pos + 4)[0], pos
        pos += 8 + 88 * int(cnt[i])
    k = np.ones(len(data), bool)
    k[:16] = False
    k[hdr[:, None] + np.arange(8)] = False
    return np.repeat(np.arange(len(r)), cnt), data[k].view(CH).reshape(-1)


def skey(rel, roof):
    k = roof.astype(np.uint64)
    for x in range(10):
        k = k * np.uint64(21) + rel[:, x].astype(np.uint64)
    return k


SK = skey(shp["h"].astype(np.int64), shp["roof"].astype(np.int64))
SO = np.argsort(SK)
SKS = SK[SO]


def abstract(rows):
    """rows [K,40] -> shape index (-1 = not exactly a state of the world), min height"""
    occ = (rows[:, :24, None].astype(np.int32) >> np.arange(10)) & 1
    hgt = (occ * np.arange(1, 25)[None, :, None]).max(1)
    mn = hgt.min(1)
    rel = hgt - mn[:, None]
    y = np.arange(24)[None, :, None]
    under = occ[np.arange(len(rows))[:, None], np.maximum(hgt - 2, 0), np.arange(10)[None]]
    roofb = (rel >= 2) & (under == 0)  # AbstractFull (pilot5): holes below the lowest column are not part of the state
    want = (y < hgt[:, None, :]) & ~(roofb[:, None, :] & (y == hgt[:, None, :] - 2))
    exact = ((occ.astype(bool) == want) | (y < mn[:, None, None])).all((1, 2)) & (rel.max(1) <= 20)
    key = skey(np.minimum(rel, 20), (roofb.astype(np.int64) << np.arange(10)).sum(1))
    i = np.minimum(np.searchsorted(SKS, key), S - 1)
    return np.where(exact & (SKS[i] == key) & (mn < 20), SO[i], -1), mn


def lift(s, h):
    rel, roof = shp["h"][s].astype(int), int(shp["roof"][s])
    rows = np.zeros(40, np.uint16)
    rows[:h] = 0x3FF & ~(1 << int(np.argmax(rel)))
    for x in range(10):
        for y in range(rel[x]):
            if not (roof >> x & 1 and y == rel[x] - 2):
                rows[y + h] |= 1 << x
    return rows


def play_concrete(st_rows, st, scorer, stop, cap=600, seed=5):
    rng = np.random.default_rng(seed)
    n = len(st_rows)
    rows, hold, bag = st_rows.copy(), st[2].copy(), st[3].copy()
    rec = {k: torch.zeros(n, device=dev) for k in KEYS}
    alive = np.arange(n)
    for t in range(cap):
        if not len(alive):
            break
        if BAG:
            mem = ((bag[alive, None] >> np.arange(7)) & 1).astype(float)
            p = (np.cumsum(mem, 1) <= rng.random(len(alive))[:, None] * mem.sum(1, keepdims=True)).sum(1)
            rest = bag[alive] & ~(1 << p)
            bn, hx = np.where(rest == 0, 127, rest), hold[alive]
        else:
            p, bn = rng.integers(0, 7, len(alive)), np.ones(len(alive), np.int64)
            hx = np.where(hold[alive] == 1, T, 7)
        o, ch = expand(rows[alive], hx, p)
        ha = ch["hold"].astype(np.int64)
        if not BAG:
            k_ = ~((ch["action"] == 1) & (ch["drawn"] != T))
            o, ch, ha = o[k_], ch[k_], (ha[k_] == T).astype(np.int64)
        si, mn = abstract(ch["rows"])
        assert not ((si == -1) & (ch["action"] == 1)).any()
        k_ = si >= 0
        o, ch, ha, si, mn = o[k_], ch[k_], ha[k_], si[k_], mn[k_]
        to, kt, al, pt = (torch.from_numpy(np.asarray(x, np.int64)).to(dev) for x in (o, ch["kind"], alive, p))
        g_ = [torch.from_numpy(np.asarray(x, np.int64)).to(dev) for x in (bn[o] - 1, si * 20 + mn, ha)]
        c = pick(to, scorer(rec, al, t, *g_, kt, pt[to], to), len(alive))
        ok = c >= 0
        okn, cn = ok.cpu().numpy(), c[ok].cpu().numpy()
        a, an = al[ok], alive[okn]
        record(rec, al, a, t, pt == T, pt[ok] == T, kt[c[ok]])
        rows[an], hold[an], bag[an] = ch["rows"][cn], ha[cn], bn[okn]
        alive = an[~stop(rec, a, t + 1).cpu().numpy()]
    return rec


# ---------------- starts ----------------
rng0 = np.random.default_rng(20261222)
REF = np.memmap(os.path.join(D, "layers.f32"), "<f4", "r", shape=(meta["max_n"], S, 20, NH, NB))
st_list, st_rows = [], []
while len(st_list) < NST:
    s_, h_, ho_, b_ = int(rng0.integers(S)), int(rng0.integers(20)), int(rng0.integers(NH)), int(rng0.integers(NB))
    if REF[0, s_, h_, ho_, b_] < 0.02:
        continue
    r_ = lift(s_, h_)
    si_, mn_ = abstract(r_[None])
    if si_[0] != s_ or mn_[0] != h_:
        continue
    st_list.append((s_, h_, ho_, b_ + 1))
    st_rows.append(r_)
ST, SR = np.array(st_list, np.int64), np.array(st_rows)
STG = [torch.from_numpy(np.repeat(ST[:, j], GAMES)).to(dev) for j in range(4)]
STC = [np.repeat(ST[:, j], CGAMES) for j in range(4)]
SRC = np.repeat(SR, CGAMES, 0)
R["starts"] = {"count": NST, "rule": "uniform random states with exact P_1 >= 0.02 whose lifted board is exactly the state"}


def at(tab):
    ix = (torch.from_numpy(ST[:, 3] - 1), torch.from_numpy(ST[:, 0] * 20 + ST[:, 1]), torch.from_numpy(ST[:, 2]))
    return tab[tuple(i.to(tab.device) for i in ix)].double().cpu().numpy()


def scorer_of(sp, X):
    def f(rec, alive, t, bn, tg, ha, k, p, o):
        v = look(X, bn, tg, ha)
        w = look(sp.Y, bn, tg, ha) + sp.rew[k]
        if sp.dmode:
            return torch.where(p == T, torch.where(k > 0, w, NEG), v)
        return torch.where(sp.cnt[k], w, v + sp.rew[k])
    return f


def never(r, a, t):
    return torch.zeros(len(a), dtype=torch.bool, device=dev)


def full(a, x):
    return torch.full((len(a),), x, dtype=torch.bool, device=dev)


def mc(name, pred, scorer, stop, val, concrete=False):
    summarize(name, pred, val(play_graph(STG, scorer, stop, seed=len(name) * 7 + 1)), GAMES, "mc_graph")
    if concrete:
        summarize(name, pred, val(play_concrete(SRC, STC, scorer, stop)), CGAMES, "mc_concrete")


def switch(cond, f1, f2):
    """scorer f1 where cond(rec)[game] else f2"""
    return lambda rec, al, t, bn, tg, ha, k, p, o: torch.where(cond(rec)[al][o], f1(rec, al, t, bn, tg, ha, k, p, o), f2(rec, al, t, bn, tg, ha, k, p, o))


# ---------------- own optima ----------------
P = [None]
for n in range(1, 4):
    P.append(solve(Spec(rew=ONE if n == 1 else NONE, cnt=SPINS, Y=P[n - 1]), name=f"P{n}"))
    ref = torch.from_numpy(np.array(REF[n - 1]).reshape(N, NH, NB)).permute(2, 0, 1)
    dmax = max(float((ref[b] - P[n][b, :N].cpu()).abs().max()) for b in range(NB))
    R["tables"][f"P{n}"]["max_abs_diff_vs_csharp"] = round(dmax, 7)
    log("max diff vs C# table", dmax)
    del ref
sp = Spec(rew=ONE, tol=1e-4)
V = solve(sp, name="V")
R["tables"]["V"]["max_of_P1+P2+P3_minus_V"] = round(max(float((P[1][b] + P[2][b] + P[3][b] - V[b]).max()) for b in range(NB)), 5)
if not PONLY:
    mc("V", at(V), scorer_of(sp, V), never, lambda r: r["spins"], concrete=True)
sp = Spec(rew=LIN, tol=1e-4)
L = solve(sp, name="L")
if not PONLY:
    mc("L", at(L), scorer_of(sp, L), never, lambda r: r["lines"])
R["tables"]["L"]["mean_L_minus_V"] = round(float(np.mean([float((L[b] - V[b]).mean()) for b in range(NB)])), 5)
del L
sp = Spec(rew=ATT, tol=1e-4)
AT = solve(sp, name="A")
if not PONLY:
    mc("A", at(AT), scorer_of(sp, AT), never, lambda r: r["att"], concrete=True)
if not PONLY:
    sq1 = Spec(rew=[0., 0., 0., 1., 1.], cnt=TSDP)
    Q1 = solve(sq1, name="Q1")
    mc("Q1", at(Q1), scorer_of(sq1, Q1), lambda r, a, t: r["tsd"][a] > 0, lambda r: (r["tsd"] > 0).float(), concrete=True)
    sq2 = Spec(cnt=TSDP, Y=Q1)
    Q2 = solve(sq2, name="Q2")
    mc("Q2", at(Q2), switch(lambda r: r["tsd"] > 0, scorer_of(sq1, Q1), scorer_of(sq2, Q2)), lambda r, a, t: r["tsd"][a] > 1, lambda r: (r["tsd"] > 1).float())
    del Q2, Q1, sq2
    sp = Spec(rew=[0., 0., 0., 0., 1.], cnt=TSTO)
    S1 = solve(sp, name="S1")
    if at(S1).max() > 0:
        mc("S1", at(S1), scorer_of(sp, S1), lambda r, a, t: r["tst"][a] > 0, lambda r: (r["tst"] > 0).float())
    del S1
    # F_k: a spin within the next k turns (layers kept for the policy: k <= 7 in the bag world, all in the iid world)
    V, AT = V.cpu(), AT.cpu()  # not needed on the GPU until the policy evaluation
    F, x = [new_table()], None
    for k in range(1, 15):
        x = solve(Spec(rew=ONE, cnt=SPINS, X=F[0] if k == 1 else x), layered=True, name=f"F{k}")
        if k == 7 or (k == 14 and not BAG):
            fs = lambda rec, al, t, bn, tg, ha, kk, p, o, K0=k: torch.where(kk > 0, 1.0, look(F[K0 - t - 1], bn, tg, ha))
            mc(f"F{k}", at(x), fs, lambda r, a, t, K0=k: (r["spins"][a] > 0) | full(a, t >= K0), lambda r: (r["spins"] > 0).float(), concrete=k == 7)
        if BAG and k == 7:
            F = []
        elif not BAG or k < 7:
            F.append(x.cpu())
    R["tables"]["F14"]["mean_P1_minus_F14"] = round(float(np.mean([float((P[1][b] - x[b]).mean()) for b in range(NB)])), 5)
    del F, x
    # D_m: the next m drawn Ts are all spun the moment they are drawn
    sd1 = Spec(rew=ONE, cnt=SPINS, dmode=True)
    D1 = solve(sd1, name="D1")
    sd2 = Spec(cnt=SPINS, Y=D1, dmode=True)
    D2 = solve(sd2, name="D2")
    mc("D1", at(D1), scorer_of(sd1, D1), lambda r, a, t: r["tdraws"][a] >= 1, lambda r: (r["tok"] >= 1).float(), concrete=True)
    # in play the scorer sees rec before the current draw is recorded, so "one T already spun" is tok > 0
    mc("D2", at(D2), switch(lambda r: r["tok"] > 0, scorer_of(sd1, D1), scorer_of(sd2, D2)),
       lambda r, a, t: (r["tdraws"][a] >= 2) | (r["tok"][a] < r["tdraws"][a]), lambda r: (r["tok"] >= 2).float())
    del D1, D2, sd2
    if not BAG:  # C_k: expected min(turns to the next spin, k), minimised
        C = [new_table()]
        for k in range(1, 15):
            C.append(solve(Spec(cnt=SPINS, X=C[-1], dead=-(k - 1.0), add=-1.0), layered=True, name=f"C{k}").cpu())
        mc("C14", -at(C[14]), lambda rec, al, t, bn, tg, ha, k, p, o: torch.where(k > 0, 0.0, look(C[13 - t], bn, tg, ha)),
           lambda r, a, t: (r["spins"][a] > 0) | full(a, t >= 14), lambda r: torch.where(r["first_turn"] > 0, r["first_turn"], 14.0))
        del C
    # M: least number of non-T placements before a T-spin is available (best piece order, a T at hand)
    Mm = torch.full((N + 1,), 99.0, device=dev)
    for h in range(20):
        ok = (h + G[T]["my"] < 20) & (h + G[T]["dh"] < 20)
        Mm[G[T]["s"][ok] * 20 + h] = 0
    for it in range(80):
        new = Mm.clone()
        for q in range(7):
            for h in range(20):
                if q != T:
                    ok = (h + G[q]["my"] < 20) & (h + G[q]["dh"] < 20)
                    new.scatter_reduce_(0, G[q]["s"][ok] * 20 + h, Mm[G[q]["nx"][ok] * 20 + h + G[q]["dh"][ok]] + 1, "amin")
        if (new == Mm).all():
            break
        Mm = new
    Mm = torch.where(Mm > 90, 99.0, Mm)
    imp = (Mm[:N] == 99).to(SD)
    R["tables"]["M"] = {"sweeps": it, "definition": "least non-T placements before a T-spin is available, best piece order; 99 = impossible",
                        "hist_shape_height": {int(a): int(b) for a, b in zip(*np.unique(Mm[:N].cpu().numpy(), return_counts=True))},
                        "max_P1_where_impossible": round(max(float(P[1][b, :N][imp].max()) for b in range(NB)), 6),
                        "min_over_bag_hold_max_P1_where_possible": round(float(torch.stack([P[1][b, :N].amax(1) for b in range(NB)]).amax(0)[~imp].min()), 6)}
    log("M", json.dumps(R["tables"]["M"]))


# ---------------- policy evaluation: pi3 and piV ----------------
def eval_policy(sps, SX, evs, names, sweeps=400, tol=1e-4):
    """Values of evs under argmax of sps (same candidate order and tie rule as play_graph)."""
    XE = [new_table() for _ in evs]
    t0 = time.time()
    for it in range(sweeps):
        d = 0.0
        for bi in (ORDER if BAG else [1]):
            mem = [p for p in range(7) if bi >> p & 1] if BAG else list(range(7))
            for hi in range(len(HS)):
                hs = HS[hi]
                n = S * len(hs)
                rows = (torch.arange(S, device=dev)[:, None] * 20 + hs).reshape(-1)
                tot = [torch.zeros(n, NH, device=dev) for _ in evs]
                for p in mem:
                    bn = BN[bi][p] - 1 if BAG else 0
                    Zs, Zy = sl(SX, bn), sl(sps.Y, bn)
                    Es = [sl(x, bn) for x in XE]
                    for hold in range(NH):
                        cs = [(atoms(p, hi), hold)]
                        if BAG and hold not in (7, p):
                            cs.append((atoms(hold, hi), p))
                        if not BAG and hold == 1 and p != T:
                            cs.append((atoms(T, hi), 0))
                        if (BAG and hold == 7) or (not BAG and hold == 0 and p == T):
                            cs.append(((torch.arange(n, device=dev), rows, torch.zeros(n, dtype=torch.long, device=dev)), p if BAG else 1))
                        seg, tgt, k = (torch.cat([c[0][j] for c in cs]) for j in range(3))
                        col = torch.cat([torch.full((len(c[0][0]),), c[1], device=dev) for c in cs])
                        y = Zy[tgt, col] if Zy is not None else torch.zeros((), device=dev)
                        sc = (torch.where(sps.cnt[k], y, Zs[tgt, col]) + sps.rew[k]).masked_fill(tgt == N, NEG)
                        c = pick(seg, sc, n)
                        ok = c >= 0
                        c = c.clamp(min=0)
                        tt, kk, cc = tgt[c], k[c], col[c]
                        for j, e in enumerate(evs):
                            v = torch.where(e.cnt[kk], 0.0, Es[j][tt, cc]) + e.rew[kk]
                            tot[j][:, hold] += torch.where(ok, v, 0.0) / len(mem)
                rc = rows.to(SD)
                for j in range(len(evs)):
                    v = tot[j].to(SD)
                    if not BAG or bi == 127:
                        d = max(d, float((v - XE[j][bi - 1, rc]).abs().max()))
                    XE[j][bi - 1, rc] = v
        if d < tol:
            break
    log("policy evaluation", names, "sweeps", it + 1, f"{time.time() - t0:.0f}s")
    return XE


EV = [Spec(rew=ONE), Spec(rew=ATT)] + [Spec(rew=[float(i == j) for i in range(5)], cnt=SPINS) for j in range(1, 5)]
NM = ["V", "A", "K1", "K2", "K3", "K4"]
Z3 = P[3] + 1e-4 * P[2] + 1e-8 * P[1]
Z2 = P[2] + 1e-4 * P[1] + 1e-8
del P
V, AT = V.to(SD), AT.to(SD)
own_at = {"V": at(V), "A": at(AT)}
for pol, spec, SX in (("piV", Spec(rew=ONE), V),) if "--piV-only" in A_ else (("pi3", Spec(cnt=SPINS, Y=Z2), Z3), ("piV", Spec(rew=ONE), V)):
    pv = []
    for grp in ([0, 1], [2, 3], [4, 5]):
        xs = eval_policy(spec, SX, [EV[j] for j in grp], [pol + ":" + NM[j] for j in grp])
        for j, x in zip(grp, xs):
            pv.append(at(x))
            row = {"mean_all_states": round(mean64(x[:, :N]), 5), "max": round(float(x[:, :N].max()), 4)}
            if j < 2:
                own_t = (V, AT)[j]
                row["own_minus_policy_mean"] = round(float(np.mean([float((own_t[b] - x[b])[:N].mean()) for b in range(NB)])), 5)
                row["own_minus_policy_max"] = round(max(float((own_t[b] - x[b])[:N].max()) for b in range(NB)), 4)
                row["own_minus_policy_min"] = round(min(float((own_t[b] - x[b])[:N].min()) for b in range(NB)), 5)
            R["tables"][f"{pol}:{NM[j]}"] = row
            log("table", f"{pol}:{NM[j]}", json.dumps(row))
        del xs, x
    rec = play_graph(STG, scorer_of(spec, SX), never, seed=77)
    vals = [rec["spins"], rec["att"]] + [(rec["first_kind"] == j).float() for j in range(1, 5)]
    for j in range(6):
        summarize(f"{pol}:{NM[j]}", pv[j], vals[j], GAMES, "mc_graph")
    R["mc_graph"][f"{pol}:mean_turns_to_next_spin_given_spin"] = round(float(rec["first_turn"][rec["first_turn"] > 0].mean()), 3)
R["own_at_starts"] = {k: round(float(v.mean()), 4) for k, v in own_at.items()}
R["minutes"] = round((time.time() - t0_) / 60, 1)
R["gpu_max_alloc_GB"] = 0.0 if CPU else round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
json.dump(R, open(OUTJ, "w", encoding="utf-8"), indent=1)
for x in ("-in.bin", "-out.bin"):
    if os.path.exists(TMP + x):
        os.remove(TMP + x)
log("done", R["minutes"], "min, gpu max", R["gpu_max_alloc_GB"], "GB")
