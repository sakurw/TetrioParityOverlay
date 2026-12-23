"""Played win rates on the truth-audit states: games of a strong player aiming at n T-spins, with the luck of the revealed pieces
subtracted (the control sum of acceptance.py play; the code of its two inner functions is copied because they are not importable).

    <venv python> truth_audit_play.py <net name in results/m2/acceptance/nets>@<spec, e.g. 64:5> [--games 200] [--gpu-gb 1.8] [--batch 192] [--per 8]
Output: results/m2/truth-audit/play-<player>.npz with n, raw, s1, s2 [N,3] (games, wins, sum and sum of squares of result - control,
per state and aim 1..3; only the layers whose exact value is in .02-.98 are played). Saved after every batch; resumes; stops when
results/m2/truth-audit/STOP exists.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
M2 = os.path.join(BENCH, "results", "m2")
OUT, NETS = os.path.join(M2, "truth-audit"), os.path.join(M2, "acceptance", "nets")
STOP = os.path.join(OUT, "STOP")
a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731


def main(player):
    import m6_common as C
    import m6_fast
    torch, dev = C.torch, C.dev
    C.move_feats = m6_fast.move_feats
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 1.8) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    f = player.split("@")
    ck = torch.load(os.path.join(NETS, f[0] + ".pt"), map_location=dev, weights_only=False)
    net = C.load_net(os.path.join(NETS, f[0] + ".pt"))
    inner = C.Net(**ck["pcfg"]).to(dev).eval()
    inner.load_state_dict(ck["proxy"])
    spec, top, gate = f[1], opt("--top", 48), opt("--gate", 0.0005)
    states = opt("--states", 12000)
    width = max(int(x.split(":")[0]) for x in spec.split("+"))
    block = max(8, states // width) if "+" not in spec else 2048
    z = dict(np.load(os.path.join(OUT, "audit.npz")))
    N = len(z["rows"])

    @torch.no_grad()
    def control(rows, hold, need, sq, af):
        n = len(rows)
        o, cr, ch, kd, ln = C.children(rows, hold, sq[:, 1])
        g, b = af[:, 1], af[:, 5]
        s, p = torch.nonzero((b[:, None] >> C.AR7) & 1, as_tuple=True)
        cnt = C.POP[b]
        first = torch.cumsum(cnt, 0) - cnt
        k = cnt[o]
        rep = torch.repeat_interleave(torch.arange(len(o), device=dev), k)
        pair = first[o[rep]] + torch.arange(len(rep), device=dev) - (torch.cumsum(k, 0) - k)[rep]
        v = C.shift(C.child_values(net, pair, cr[rep], ch[rep], g[s], torch.cat([sq[s, 2:6], p[:, None]], 1))[:, :5], kd[rep], ln[rep])
        m = C.rowmax(pair, v, len(s))
        mean = torch.zeros(n, 5, device=dev).index_add_(0, s, m) / cnt[:, None]
        hit = torch.nonzero(p == sq[s, 6]).squeeze(1)
        return m[hit] - mean

    @torch.no_grad()
    def games(idx, aim, seed):
        E, cap = len(idx), 300
        rows = torch.from_numpy(z["rows"][idx].astype(np.int16)).to(dev)
        hold = torch.from_numpy(z["hold"][idx].astype(np.int64)).to(dev)
        win = torch.from_numpy(z["win"][idx].astype(np.int64)).to(dev)
        cur = win[:, 0]
        b0 = torch.from_numpy(z["before"][idx].astype(np.int64)).to(dev)
        bag0 = torch.where(b0 == 127, 1 << cur, b0 | (1 << cur))
        seq, aft = C.make_sequences(bag0, win, cap + 8, seed)
        assert (aft[:, 5].cpu().numpy() == z["bag"][idx]).all()
        need = torch.full((E,), aim, device=dev)
        ctl = torch.zeros(E, 5, device=dev)
        act = torch.arange(E, device=dev)
        for t in range(cap):
            if len(act) == 0:
                break
            nxt = []
            for x in act.split(block):
                if os.path.exists(STOP):
                    torch.cuda.synchronize()
                    print("stopped", flush=True)
                    sys.exit()
                t0 = time.time()
                ix = t + torch.arange(7, device=dev)
                sq, af = seq[x][:, ix].long(), aft[x][:, ix].long()
                b, c, _ = C.pick_spec(net, rows[x], hold[x], need[x], sq[:, :6], af[:, :6], spec, inner=inner, top=top, load=states, lo=gate, hi=1 - gate)
                ok = b >= 0
                x, b, sq, af = x[ok], b[ok], sq[ok], af[ok]
                if len(x):
                    rows[x], hold[x] = c[0][b], c[1][b]
                    need[x] -= (c[2][b] != 0).long()
                    alive = need[x] > 0
                    x, sq, af = x[alive], sq[alive], af[alive]
                    nxt.append(x)
                    for q in torch.arange(len(x), device=dev).split(1024):
                        u = control(rows[x[q]], hold[x[q]], need[x[q]], sq[q], af[q])
                        done = aim - need[x[q]]
                        j = torch.arange(5, device=dev)[None] - done[:, None]
                        ctl[x[q]] += torch.where(j >= 0, u.gather(1, j.clamp(min=0)), 0.0)
                time.sleep(opt("--rest", 0.1) * (time.time() - t0))
            act = torch.cat(nxt) if nxt else act[:0]
        won = ((aim - need) >= aim).float()
        return won.cpu().numpy(), (won - ctl[:, aim - 1]).double().cpu().numpy()

    path = os.path.join(OUT, f"play-{player.replace(':', '.')}.npz")
    T = dict(np.load(path)) if os.path.exists(path) else {k: np.zeros((N, 3)) for k in ("n", "raw", "s1", "s2")} | {"round": np.zeros(1, int)}
    G, per, batch = opt("--games", 200), opt("--per", 8), opt("--batch", 192)
    t0 = time.time()
    while True:
        todo = [(i, n) for n in range(3) for i in np.nonzero(z["mid"][:, n] & (T["n"][:, n] < G))[0]]
        if not todo:
            print("done", flush=True)
            break
        todo.sort(key=lambda x: (T["n"][x[0], x[1]], x[1]))
        n = todo[0][1]
        i = np.array([x[0] for x in todo if x[1] == n][:batch])
        i = np.repeat(i, per)
        T["round"] += 1
        won, y = games(i, n + 1, 7_000_000 + 100_000 * (n + 1) + int(T["round"][0]))
        for k, v in (("n", np.ones_like(y)), ("raw", won), ("s1", y), ("s2", y ** 2)):
            np.add.at(T[k][:, n], i, v)
        np.savez(path + ".tmp.npz", **T)
        os.replace(path + ".tmp.npz", path)
        print(f"round {int(T['round'][0])} aim {n + 1} games {int(T['n'].sum())} raw {T['raw'].sum() / max(T['n'].sum(), 1):.4f} {time.time() - t0:.0f}s", flush=True)


main(a[0])
