"""Error anatomy of the P_5 value (docs/ERROR_ANATOMY_20261222.md): data.
Plays games of the strong player (run9 final, beam 8:3 then 64:5 for values below .99, small net ranks) from undecided replay states
and keeps every position of every game with
  U = value of the best next move by the large net alone, for the six visible pieces            [5 layers]
  M = mean of U over every piece that can be revealed after the played move (0 after a dead end, 1 after the last T-spin)
  v = value of the search at the root.
result - sum over moves of (U of the next position - M) has the same mean as the result and about a tenth of its variance
(control sum of acceptance.py). It equals U_0 + sum of (M_t - U_t): the error of a value is the sum of the one-step errors on the way.
    error_anatomy.py select                 states of training games, chosen like the 1,500 test states -> train-states.npz
    error_anatomy.py play <set> <games per state> [--seed 1] [--from 0 --to 1500] [--ids file.npy] [--tag x] [--net x --small y] [--spec 8:3+64:5]       set = test | train
Output: results/m2/error-anatomy/<tag or set>-<seed>-<chunk>.npz. Stop with the file STOP in that folder, never by killing it."""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "results", "m2", "error-anatomy")
X = os.path.join(HERE, "results", "m2", "m6")
STOP = os.path.join(D, "STOP")
a = sys.argv[1:]


def opt(n, d):
    return type(d)(a[a.index(n) + 1]) if n in a else d


def setup(net="run9", gb=1.2):
    """GPU modules and a Player with the fused layers for nets run9 / run10 (large net, small net)."""
    import m6_common as C
    import m6_evals as M
    C.torch.cuda.set_per_process_memory_fraction(gb / (C.torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    C.torch.set_num_threads(2)
    return C, M, M.Player(os.path.join(X, net, "final.pt"))


def use(C, M, pl, path):
    """Switch a Player to another checkpoint file."""
    ck = C.torch.load(path, map_location=C.dev, weights_only=False)
    n, x = C.load_net(path), C.Net(**ck["pcfg"]).to(C.dev).eval()
    x.load_state_dict(ck["proxy"])
    pl.net, pl.prox = n, x
    pl.fast.update({id(m): M.m6_fast.Frozen(C, m) for m in (n, x)})
    return n, x


def test_states():
    import torch
    r, h, g, w, _ = torch.load(os.path.join(X, "exact", "ab-truth.pt"), map_location="cpu", weights_only=False)
    return {"rows": r.numpy(), "hold": h.numpy(), "g0": g.numpy(), "win": w.numpy()}


def train_states():
    return dict(np.load(os.path.join(D, "train-states.npz")))


def bags(C, g, w):
    s, af = g, []
    for k in range(w.shape[1]):
        s = C.bag_after(s, w[:, k])
        af.append(s)
    return C.torch.stack(af, 1)


def stopped():
    if os.path.exists(STOP):
        import torch
        torch.cuda.synchronize()
        sys.exit("stopped")


def search(C, n, x, r, h, g, w, spec, need, block=256, top=32):
    """Root value of a search; need: int or tensor."""
    torch, out = C.torch, []
    need = torch.full((len(r),), need, device=C.dev) if isinstance(need, int) else need
    af = bags(C, g, w)
    for i in torch.arange(len(r), device=C.dev).split(block):
        stopped()
        out.append(C.pick_spec(n, r[i], h[i], need[i], w[i], af[i], spec, inner=x, top=top, load=8000)[2])
    return torch.cat(out)


def onestep(C, net, rows, hold, sq, af, k, reveal):
    """U of positions whose current piece is sq[:, k]; reveal: also the mean over every piece at place k + 5. [N, 5], [N, 5]"""
    torch, dev, n = C.torch, C.dev, len(rows)
    if n == 0:
        return torch.zeros(0, 5, device=dev), torch.zeros(0, 5, device=dev)
    o, cr, ch, kd, ln = C.children(rows, hold, sq[:, k])
    if not reveal:
        v = C.shift(C.child_values(net, o, cr, ch, af[:, k], sq[:, k + 1:k + 6])[:, :5], kd, ln)
        return C.rowmax(o, v, n), None
    b = af[:, k + 4]
    s, p = torch.nonzero((b[:, None] >> C.AR7) & 1, as_tuple=True)
    cnt = C.POP[b]
    first = torch.cumsum(cnt, 0) - cnt
    kk = cnt[o]
    rep = torch.repeat_interleave(torch.arange(len(o), device=dev), kk)
    pair = first[o[rep]] + torch.arange(len(rep), device=dev) - (torch.cumsum(kk, 0) - kk)[rep]
    v = C.shift(C.child_values(net, pair, cr[rep], ch[rep], af[s, k], torch.cat([sq[s, k + 1:k + 5], p[:, None]], 1))[:, :5], kd[rep], ln[rep])
    m = C.rowmax(pair, v, len(s))
    return m[torch.nonzero(p == sq[s, k + 5]).squeeze(1)], torch.zeros(n, 5, device=dev).index_add_(0, s, m) / cnt[:, None]


def games(C, pl, st, seed, spec, need0=5, cap=300, keep=True):
    """One game per state in st (tensors). Returns dict of per-game and per-position arrays."""
    torch, dev = C.torch, C.dev
    E = len(st["rows"])
    seq, aft = C.make_sequences(st["g0"], st["win"], cap + 8, seed)
    rows, hold, need = st["rows"].clone(), st["hold"].clone(), torch.full((E,), need0, device=dev)
    ctl, act, rec = torch.zeros(E, 5, device=dev), torch.arange(E, device=dev), []
    U = torch.cat([onestep(C, pl.net, rows[x], hold[x], seq[x][:, :7].long(), aft[x][:, :7].long(), 0, False)[0] for x in act.split(1024)])
    U0 = U.clone()
    j5 = torch.arange(5, device=dev)[None]
    for t in range(cap):
        if len(act) == 0:
            break
        nxt = []
        for x in act.split(1024):
            stopped()
            sq, af = seq[x][:, t:t + 7].long(), aft[x][:, t:t + 7].long()
            b, c, v = C.pick_spec(pl.net, rows[x], hold[x], need[x], sq[:, :6], af[:, :6], spec, inner=pl.prox, load=8000)
            ok = b >= 0
            M, nd = torch.zeros(len(x), 5, device=dev), need[x].clone()
            R = [x, torch.full_like(x, t), rows[x].clone(), hold[x].clone(), nd, sq, af[:, 0], v, U[x].clone()]
            y = x[ok]
            if len(y):
                rows[y], hold[y] = c[0][b[ok]], c[1][b[ok]]
                spin = c[2][b[ok]] != 0
                need[y] -= spin.long()
                al = need[y] > 0
                M[torch.nonzero(ok).squeeze(1)[~al]] = 1.0
                z, zi = y[al], torch.nonzero(ok).squeeze(1)[al]
                for q in torch.arange(len(z), device=dev).split(512):
                    u, m = onestep(C, pl.net, rows[z[q]], hold[z[q]], sq[zi[q]], af[zi[q]], 1, True)
                    d = need0 - need[z[q]]
                    j = j5 - d[:, None]
                    ctl[z[q]] += torch.where(j >= 0, (u - m).gather(1, j.clamp(min=0)), 0.0)
                    U[z[q]] = u
                    M[zi[q]] = m                              # layers by spins left after the move
                nxt.append(z)
            R += [M, need[x].clone()]
            rec.append(R)
        act = torch.cat(nxt) if nxt else act[:0]
    spins = need0 - need
    won = (spins[:, None] > j5).float()
    out = {"spins": spins.byte(), "y": won - ctl, "U0": U0, "capped": torch.tensor(len(act))}
    if keep:
        f = [torch.cat([r[i] for r in rec]) for i in range(11)]
        out |= {"p_game": f[0].int(), "p_t": f[1].short(), "p_rows": f[2].short(), "p_hold": f[3].byte(), "p_need": f[4].byte(), "p_sq": f[5].byte(), "p_g1": f[6].byte(),
                "p_v": f[7].half(), "p_U": f[8].half(), "p_M": f[9].half(), "p_need2": f[10].byte()}
    return {k: v.cpu().numpy() for k, v in out.items()}


def play(which):
    C, M, pl = setup()
    torch = C.torch
    if "--net" in a:                                              # another player: --net exact/avgA-9-10-11.pt [--small exact/avgA-proxy.pt]
        n = C.load_net(os.path.join(X, opt("--net", "")))
        ck = torch.load(os.path.join(X, opt("--small", opt("--net", ""))), map_location=C.dev, weights_only=False)
        cfg, sd = (ck["pcfg"], ck["proxy"]) if "proxy" in ck else (ck["cfg"], ck["ema"])
        x = C.Net(**cfg).to(C.dev).eval()
        x.load_state_dict(sd)
        pl.net, pl.prox, pl.fast = n, x, {id(m): M.m6_fast.Frozen(C, m) for m in (n, x)}
    S = test_states() if which == "test" else train_states()
    K, seed, tag = int(a[2]), opt("--seed", 1), opt("--tag", which)
    ids = np.load(opt("--ids", "")) if "--ids" in a else np.arange(opt("--from", 0), min(opt("--to", 10 ** 9), len(S["rows"])))
    ep, per = np.repeat(ids, K), opt("--chunk", 1024)
    for c in range(0, len(ep), per):
        f = os.path.join(D, f"{tag}-{seed}-{c // per:03d}.npz")
        if os.path.exists(f):
            continue
        t, i = time.time(), ep[c:c + per]
        st = {k: torch.from_numpy(S[k][i].astype(np.int16 if k == "rows" else np.int64)).to(C.dev) for k in ("rows", "hold", "g0", "win")}
        r = games(C, pl, st, 1_000_000 * seed + c, opt("--spec", "8:3+64:5"))
        np.savez(f[:-4] + ".tmp.npz", state=i, **r)
        os.replace(f[:-4] + ".tmp.npz", f)
        won = r["spins"] >= 5
        print(time.strftime("%H:%M"), os.path.basename(f), f"P5 {won.mean():.3f} cv {r['y'][:, 4].mean():.3f} net {r['U0'][:, 4].mean():.3f} variance left {r['y'][:, 4].var() / won.var():.3f}",
              f"positions {len(r['p_t'])} capped {r['capped']} {time.time() - t:.0f}s peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)


def select(n=30000):
    """Same rule as the test states: lowest column >= 6, P_5 of the early net (4:3 search) in (.03, .97); no board shape of the trainer's test split."""
    C, M, pl = setup()
    torch = C.torch
    net, small = use(C, M, pl, os.path.join(X, "exact", "ab-start.pt"))
    R = M.real_states("train")
    i = torch.nonzero(M.lowest_column(R["rows"]) >= 6).squeeze(1)
    torch.manual_seed(5)
    i = i[torch.randperm(len(i), device=C.dev)[:opt("--pool", 160000)]]
    T = test_states()
    seen = {x.tobytes() for x in T["rows"]}
    v = torch.cat([search(C, net, small, *[R[k][j] for k in ("rows", "hold", "g0", "win")], "4:3", 5, 1024) for j in i.split(8192)])
    i = i[(v > .03) & (v < .97)]
    out = {k: R[k][i].cpu().numpy() for k in ("rows", "hold", "g0", "win")}
    ok = np.array([x.tobytes() not in seen for x in out["rows"]])
    out = {k: x[ok][:n] for k, x in out.items()}
    np.savez(os.path.join(D, "train-states.npz"), **out)
    print("pool", len(v), "undecided", len(i), "boards also in the test set", int((~ok).sum()), "kept", len(out["rows"]))


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    {"select": select}[a[0]]() if a[0] == "select" else play(a[1])
