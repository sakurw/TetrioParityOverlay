"""Acceptance test of the user goal "the displayed P_1..P_5 are the optimal values to 2 decimals" (docs/ACCEPTANCE_20261222.md).

States: random replay states of all heights (population weighted) plus an oversample of min height >= 6; hold, current, 5 next and
the 7-bag set as in the game. No identities are stored. Games of the training split, the E1 starts and the training boards are left out.
Shown value: what the app computes (acceptance_app, C#, model folder with the prover). Reference: proven bounds (C# prover for
seconds instead of 60 ms, and the Rust solver exact_fullboard), and where they leave room the played rate of the strongest
affordable player. THE PLAYED RATE IS A LOWER BOUND OF THE OPTIMUM, NOT THE OPTIMUM.

A new checkpoint: export it (export_queue_net.py) and run
    acceptance.py shown <name> <model folder>      about 5 minutes, CPU
        (--build <folder>: runtime made by "acceptance.py build-head <folder>" from git HEAD; run it on an idle PC, the search has a time limit)
    acceptance.py report <name>                    tables and benchmarks/results/acceptance-<name>.json
The reference is kept and shared by all checkpoints. It is built once (every step continues where it stopped):
player aims at --aim n T-spins (default 5). Games that aim at 5 give up P_1..P_4 on boards where P_5 is nearly 0, so P_2..P_4 get
games of their own (--aim 2, 3, 4) wherever the first games leave P_5 below 0.95.
    acceptance.py sample | prove [--workers 4 --ms 8000] | prove-open <2 or 3> [--workers 4 --ms 120000] | rust [--threads 4 --secs 4] | bag [--workers 5 --secs 20] (after play) | play <player> [--hours 3] [--se 0.01] [--gpu-gb 1.4]
player = <ckpt name in results/m2/acceptance/nets>@<spec>[@m<S>], spec as m6_common.pick_spec, e.g. run9n@4:3+64:5
Stop the GPU step with the file results/m2/acceptance/STOP, never by killing it."""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(HERE, "results", "m2")
D = os.path.join(M2, "acceptance")
XF = os.path.join(M2, "exact-fullboard")
STOP = os.path.join(D, "STOP")
REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])           # the Rust solver's record
BANDS = [(0, 5), (6, 9), (10, 20)]
a = sys.argv[1:]


def opt(n, d):
    return type(d)(a[a.index(n) + 1]) if n in a else d


def min_height(rows):
    occ = (rows.astype(int)[:, :, None] >> np.arange(10)) & 1
    return (occ * np.arange(1, 21)[None, :, None]).max(1).min(1)


# ------------------------------------------------ states ------------------------------------------------
def sample(seed=20261223, uniform=800, extra=((6, 9, 150), (10, 20, 250))):
    P = {c: i for i, c in enumerate("ijlostz")}
    old = np.load(os.path.join(M2, "m6", "starts.npz"))
    skip = {r.astype(np.uint16).tobytes() for k in ("real_rows", "train_rows") for r in old[k]}
    game, train, S = {}, set(), []
    dropped = {"over 20 rows or full row": 0, "queue does not fit the bag": 0}
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        gi = game.setdefault(e["id"], len(game))                                                  # ids stay in memory
        if e["split"] == "train":
            train.add(gi)
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v >= 1023 for v in r):
            dropped["over 20 rows or full row"] += 1
            continue
        g = before = sum(1 << P[c] for c in e["bag_rem"]) or 127
        ok = len(e["next"]) == 5
        for c in e["next"]:
            ok &= bool(g >> P[c] & 1)
            g = g & ~(1 << P[c]) or 127
        if not ok:
            dropped["queue does not fit the bag"] += 1
            continue
        S.append((tuple(r + [0] * (20 - len(r))), 7 if e["hold"] is None else P[e["hold"]], (P[e["cur"]], *[P[c] for c in e["next"]]), g, before, gi))
    keep = [s for s in S if s[5] not in train and np.array(s[0], np.uint16).tobytes() not in skip]
    rows = np.array([s[0] for s in keep], np.uint16)
    h = np.concatenate([min_height(x) for x in np.array_split(rows, 40)])
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(keep), uniform, replace=False)
    part = [pick]
    for lo, hi, n in extra:
        c = np.setdiff1d(np.nonzero((h >= lo) & (h <= hi))[0], np.concatenate(part))
        part.append(rng.choice(c, n, replace=False))
    i = np.concatenate(part)
    band = np.array([next(b for b, (lo, hi) in enumerate(BANDS) if lo <= x <= hi) for x in h])
    share = np.bincount(band, minlength=3) / len(band)
    w = share[band[i]] / np.bincount(band[i], minlength=3)[band[i]]
    order = rng.permutation(len(i))
    i, w = i[order], w[order]
    rec = np.array([(keep[k][0], keep[k][1], keep[k][2], keep[k][3]) for k in i], REC)
    before = np.array([keep[k][4] for k in i], np.uint8)
    _, g = np.unique(rng.permutation(len(game))[[keep[k][5] for k in i]], return_inverse=True)      # only "same game or not" is kept
    rec.tofile(os.path.join(D, "states48.bin"))
    np.concatenate([rec.view(np.uint8).reshape(-1, 48), before[:, None]], 1).tofile(os.path.join(D, "states49.bin"))
    np.savez(os.path.join(D, "states.npz"), before=before, minh=h[i], band=band[i], w=w, game=g, maxh=20 - (rec["rows"][:, ::-1] != 0).argmax(1) * (rec["rows"].any(1)))
    print("states", len(rec), "of", len(keep), "eligible;", len(S), "legal; dropped", dropped, "| bands", np.bincount(band[i]).tolist(), "population share", share.round(4).tolist(),
          "| games", g.max() + 1, "| empty hold", int((rec["hold"] == 7).sum()))


def load():
    z = dict(np.load(os.path.join(D, "states.npz")))
    z["rec"] = np.fromfile(os.path.join(D, "states48.bin"), REC)
    return z


# ------------------------------------------------ CPU steps ------------------------------------------------
def exe():
    """--build <folder name>: another build of the runtime (made from git HEAD by "build-head"); default = the frozen one of 2026-12-22 18:02."""
    return os.path.join(D, opt("--build", "build"), "bin", "AcceptanceApp", "release", "AcceptanceApp.exe")


def build():
    subprocess.run(["dotnet", "build", os.path.join(HERE, "acceptance_app", "AcceptanceApp.csproj"), "-c", "Release", "--artifacts-path", os.path.join(D, "build"), "-v", "q", "-nologo", "-m:2"], check=True)


def table(path):
    out = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        out[int(f[0])] = [float(x) for x in f[1:]]
    return out


def bounds(n):
    """Best proven bounds per state from every source; the sources must not contradict each other."""
    lo, hi = np.zeros((n, 5)), np.ones((n, 5))
    src = {}
    for name, p in (("C# prover", "prove.tsv"), ("C# prover, open P_1 / P_2, long", "prove-open2.tsv"), ("C# prover, open P_3, long", "prove-open3.tsv")):
        p = os.path.join(D, p)
        if os.path.exists(p):
            l, h = np.zeros((n, 5)), np.ones((n, 5))
            for i, v in table(p).items():
                l[i], h[i] = v[:5], v[5:10]
            src[name] = (l, h)
    p = os.path.join(D, "rust.tsv")
    if os.path.exists(p):
        l, h = np.zeros((n, 5)), np.ones((n, 5))
        for line in open(p):
            f = line.split("\t")
            if len(f) > 3:
                l[int(f[0]), int(f[1]) - 1], h[int(f[0]), int(f[1]) - 1] = float(f[2]), float(f[3])
        src["Rust solver"] = (l, h)
    import glob
    l, h, seen = np.zeros((n, 5)), np.ones((n, 5)), 0
    for p in glob.glob(os.path.join(D, "bag", "*.tsv")):                                        # exact_fullboard2 bagrun: lower bounds; states by the .txt file next to it
        ids = [int(x) for x in open(p[:-4] + ".txt").read().split()]
        for line in open(p):
            f = line.split("\t")
            if len(f) == 12:
                assert f[8] == "0" and f[9] == "0", ("the proof player broke its own proof", p, line)
                l[ids[int(f[0])], int(f[1]) - 1], seen = max(l[ids[int(f[0])], int(f[1]) - 1], float(f[2])), seen + 1
    if seen:
        src["plan certificates (exact_fullboard2)"] = (l, h)
    for l, h in src.values():
        lo, hi = np.maximum(lo, l), np.minimum(hi, h)
    lo, hi = np.maximum.accumulate(lo[:, ::-1], 1)[:, ::-1], np.minimum.accumulate(hi, 1)
    conflict = int((lo > hi + 2e-4).sum())
    return lo, np.maximum(hi, lo), src, conflict


# ------------------------------------------------ play ------------------------------------------------
def play(player):
    import m6_common as C
    import m6_fast
    torch, dev = C.torch, C.dev
    C.move_feats = m6_fast.move_feats
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 1.4) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    f = player.split("@")
    ck = torch.load(os.path.join(D, "nets", f[0] + ".pt"), map_location=dev, weights_only=False)
    net = C.load_net(os.path.join(D, "nets", f[0] + ".pt"))
    inner = C.Net(**ck["pcfg"]).to(dev).eval()
    inner.load_state_dict(ck["proxy"])
    spec, top, gate = f[1], opt("--top", 48), opt("--gate", 0.0005)
    states = opt("--states", 12000)
    width = max(int(x.split(":")[0]) for x in spec.split("+"))
    block = max(8, states // width) if "+" not in spec else 2048

    @torch.no_grad()
    def control(rows, hold, need, sq, af):
        """U(next position with the revealed piece) - its mean over all pieces that could be revealed, [N, 5] by spins left.
        U = value of the best next move by the net. Mean 0 for any net, so subtracting it from the result keeps the mean."""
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
    def games(idx, seed):
        """One game per entry of idx, aiming at AIM T-spins (columns above AIM mean nothing). Returns spins and the result minus the control sum, [E, 5]."""
        r = z["rec"][idx]
        E, cap = len(idx), 300
        rows = torch.from_numpy(r["rows"].astype(np.int16)).to(dev)
        hold = torch.from_numpy(r["hold"].astype(np.int64)).to(dev)
        win = torch.from_numpy(r["w"].astype(np.int64)).to(dev)
        cur = win[:, 0]
        # bag set before the current piece: only its state after each draw matters
        b0 = torch.from_numpy(z["before"][idx].astype(np.int64)).to(dev)
        bag0 = torch.where(b0 == 127, 1 << cur, b0 | (1 << cur))
        seq, aft = C.make_sequences(bag0, win, cap + 8, seed)
        assert (aft[:, 5].cpu().numpy() == r["bag"]).all()
        need = torch.full((E,), AIM, device=dev)
        ctl = torch.zeros(E, 5, device=dev)
        act = torch.arange(E, device=dev)
        moves = 0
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
                moves += len(x)
                if len(x):
                    rows[x], hold[x] = c[0][b], c[1][b]
                    need[x] -= (c[2][b] != 0).long()
                    alive = need[x] > 0
                    x, sq, af = x[alive], sq[alive], af[alive]
                    nxt.append(x)
                    for q in torch.arange(len(x), device=dev).split(1024):
                        u = control(rows[x[q]], hold[x[q]], need[x[q]], sq[q], af[q])
                        done = AIM - need[x[q]]                                                      # P_n with n > done reads layer n - done
                        j = torch.arange(5, device=dev)[None] - done[:, None]
                        ctl[x[q]] += torch.where(j >= 0, u.gather(1, j.clamp(min=0)), 0.0)
                time.sleep(opt("--rest", 0.1) * (time.time() - t0))
            act = torch.cat(nxt) if nxt else act[:0]
        spins = AIM - need
        won = (spins[:, None] > torch.arange(5, device=dev)[None]).float()
        return spins.cpu().numpy(), (won - ctl).double().cpu().numpy(), moves

    z = load()
    N = len(z["rec"])
    lo, hi, _, _ = bounds(N)
    AIM = opt("--aim", 5)
    only = np.ones(N, bool)
    col = np.ones((N, 5), bool)                            # the P_n these games are for
    main = os.path.join(D, f"play-{player.replace(':', '.')}.npz")
    if AIM < 5:
        q = stats(dict(np.load(main)))
        q["cv"][:, 4] = np.where((AIM == 1) & (q["n"] > 0), 0, q["cv"][:, 4])                      # P_1 is open in a few states only: always
        only = (q["n"] >= 12) & (q["cv"][:, 4] < .95) & (hi[:, AIM - 1] - lo[:, AIM - 1] > 1e-4)
        col[:] = np.arange(5) == AIM - 1
    if "--mid-of" in a:                                    # second, wider player only where the first one leaves the value in the middle
        q = stats(np.load(os.path.join(D, f"play-{opt('--mid-of', '').replace(':', '.')}.npz")))
        only = ((q["cv"] > .02) & (q["cv"] < .98) & (hi - lo > .005)).any(1)
    if "--undecided-of" in a:                              # every further player: all states where the first player leaves P_5 below .98 (also those it nearly always loses)
        q = stats(dict(np.load(os.path.join(D, f"play-{opt('--undecided-of', '').replace(':', '.')}.npz"))))
        only = (q["n"] >= 12) & (q["cv"][:, 4] < .98) & (hi[:, 4] - lo[:, 4] > 1e-4)
        print("undecided states", only.sum(), flush=True)
    if "--probe" in a:                                     # comparison of players: the same few tall states for each
        only = np.isin(np.arange(N), np.nonzero(z["band"] == 2)[0][:opt("--probe", 80)])
        player = "probe-" + player + f"-top{top}" + (f"-gate{gate}" if "+" in spec else "")
    fixed = opt("--fixed", 0)                              # every state of a frozen list gets exactly this many NEW games, no stop rule (for pooled loss rates)
    if fixed:
        f = os.path.join(D, "fixed-states.txt")
        if not os.path.exists(f):
            open(f, "w").write(" ".join(map(str, np.nonzero(hi[:, 4] - lo[:, 4] > 1e-4)[0])))
        only = np.isin(np.arange(N), [int(x) for x in open(f).read().split()])
        player += "-fixed"
    path = os.path.join(D, f"play-{player.replace(':', '.')}{'' if AIM == 5 else f'-aim{AIM}'}.npz")
    T = dict(np.load(path)) if os.path.exists(path) else {k: np.zeros((N, 5)) for k in ("n", "raw", "s1", "s2")} | {"round": np.zeros(1, int)}
    t0, SE, per, cap = time.time(), opt("--se", 0.01), opt("--per", 8), opt("--max", 512)
    while (time.time() - t0) / 3600 < opt("--hours", 3.0):
        q = stats(T)
        n = T["n"][:, 0]
        if AIM == 5:                                       # P_1..P_4 get their own games where P_5 is below 0.95
            col[:, :4] = (q["cv"][:, 4] >= .95)[:, None]
        want = np.where((hi - lo <= 1e-4) | ~col, 0, q["se"]).max(1)                                      # what is proven needs no games
        todo = only & (n < cap) & ((n < opt("--first", 12)) | (want > SE)) & (((hi - lo) > 1e-4).any(1) | ("--probe" in a))
        if fixed:
            todo = only & (n < fixed)
        if not todo.any():
            print("target reached", flush=True)
            break
        i = np.nonzero(todo)[0]
        i = i[np.lexsort((-want[i], n[i] >= opt("--first", 12)))]                                  # new states first, then the widest
        i = np.repeat(i[:opt("--batch", 256)], per)
        T["round"] += 1
        s, y, mv = games(i, 9_000_000 + 100_000 * (9 if fixed else AIM) + int(T["round"][0]))
        won = s[:, None] > np.arange(5)
        for k, v in (("n", np.ones_like(y)), ("raw", won), ("s1", y), ("s2", y ** 2)):
            np.add.at(T[k], i, v)
        np.savez(path + ".tmp.npz", **T)
        os.replace(path + ".tmp.npz", path)
        q = stats(T)
        rv = np.array([won[:, j].var() for j in range(5)])
        print(f"{time.strftime('%H:%M')} round {T['round'][0]} games {int(T['n'][:, 0].sum())} open {int(todo.sum())} moves {mv} mean {won.mean(0).round(3).tolist()} variance left"
              f" {(np.array([(y[:, j] - q['cv'][i, j]).var() for j in range(5)]) / np.maximum(rv, 1e-9)).round(2).tolist()} max se {np.where(T['n'] > 0, np.where(hi - lo > 1e-4, q['se'], 0), 0).max():.3f}"
              f" evals {C.EVALS / 1e6:.0f}M peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB {time.time() - t0:.0f}s", flush=True)


def stats(T):
    """Mean of the plain results, mean and standard error with the control sum. The spread is mixed with a prior of 8 games: residual
    variance 0.15 p (1 - p) with p = (wins + 1) / (games + 2), so a state that won all of its few games does not look exact."""
    n = np.maximum(T["n"], 1)
    cv = T["s1"] / n
    ss = np.maximum(T["s2"] - n * cv ** 2, 0)
    p = (T["raw"] + 1) / (n + 2)
    var = (ss + 8 * 0.15 * p * (1 - p)) / (n + 7)
    return {"n": T["n"][:, 0], "raw": T["raw"] / n, "cv": cv, "se": np.sqrt(var / n)}


if __name__ == "__main__":
    os.makedirs(os.path.join(D, "nets"), exist_ok=True)
    if a[0] == "sample":
        sample()
    elif a[0] == "build":
        build()
    elif a[0] == "build-head":                             # runtime as committed, not the files somebody is editing
        import shutil
        import tempfile
        root = os.path.dirname(HERE)
        t = tempfile.mkdtemp()
        subprocess.run(["git", "-C", root, "archive", "--format=zip", "-o", os.path.join(t, "head.zip"), "HEAD", "tools/ContinuationRuntime"], check=True)
        shutil.unpack_archive(os.path.join(t, "head.zip"), t)
        shutil.copytree(os.path.join(HERE, "acceptance_app"), os.path.join(t, "benchmarks", "acceptance_app"), ignore=shutil.ignore_patterns("bin", "obj"))
        subprocess.run(["dotnet", "build", os.path.join(t, "benchmarks", "acceptance_app", "AcceptanceApp.csproj"), "-c", "Release", "--artifacts-path", os.path.join(D, a[1]), "-v", "q", "-nologo", "-m:2"], check=True)
        print("built", a[1], subprocess.run(["git", "-C", root, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip())
    elif a[0] == "shown":
        if not os.path.exists(exe()):
            build()
        subprocess.run([exe(), "shown", a[2], os.path.join(D, "states49.bin"), os.path.join(D, f"shown-{a[1]}.tsv"), str(opt("--search-threads", 3))], check=True)
    elif a[0] == "prove":
        subprocess.run([exe(), "prove", os.path.join(XF, "order2.f32"), os.path.join(D, "states49.bin"), os.path.join(D, "prove.tsv"), str(opt("--workers", 4)), str(opt("--ms", 8000))], check=True)
    elif a[0] == "prove-open":                             # long proofs where P_n (n = a[1]) is still open; n = 3: tall boards first in the list only
        n = int(a[1])
        lo, hi, _, _ = bounds(len(load()["rec"]))
        band = load()["band"]
        i = np.nonzero(((hi - lo)[:, :n] > 1e-4).any(1) & ((n < 3) | (band == 2)))[0]
        f = os.path.join(D, f"open{n}.txt")
        if not os.path.exists(f):
            open(f, "w").write(" ".join(map(str, i)))
        subprocess.run([exe(), "prove", os.path.join(XF, "order2.f32"), os.path.join(D, "states49.bin"), os.path.join(D, f"prove-open{n}.tsv"), str(opt("--workers", 4)), str(opt("--ms", 120000)), "1024", str(n), f], check=True)
    elif a[0] == "bag":                                    # plan certificates for P_3 and P_4 where the played reference is near 1
        import acceptance_report
        z = load()
        R = acceptance_report.reference(len(z["rec"]))
        W, B = opt("--workers", 5), os.path.join(D, "bag")
        os.makedirs(B, exist_ok=True)
        for n in (3, 4):
            if not os.path.exists(os.path.join(B, f"n{n}-0.txt")):
                i = np.nonzero((R["hi"][:, n - 1] > .995) & (R["lo"][:, n - 1] < .995) & (R["m"][:, n - 1] >= .98))[0]
                for k in range(W):
                    open(os.path.join(B, f"n{n}-{k}.txt"), "w").write(" ".join(map(str, i[k::W])))
                    z["rec"][i[k::W]].tofile(os.path.join(B, f"n{n}-{k}.bin"))
            jobs = [subprocess.Popen([os.path.join(D, "build", "bagproof.exe"), "bagrun", os.path.join(B, f"n{n}-{k}.bin"), os.path.join(B, f"n{n}-{k}.tsv"), str(opt("--secs", 20)), str(n), "20", "0", "100000", str(n)],
                                     env={**os.environ, "ORDER_NET": os.path.join(XF, "order2.f32"), "LAZY1": "50000", "LAZY2": "100000"}, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS) for k in range(W)]
            for j in jobs:
                j.wait()
    elif a[0] == "rust":
        subprocess.run([os.path.join(XF, "bin", "solver.exe"), "solve", os.path.join(D, "states48.bin"), os.path.join(D, "rust.tsv"), str(opt("--threads", 4)), "512", str(opt("--secs", 4)), "5"],
                       check=True, env={**os.environ, "ORDER_NET": os.path.join(XF, "order2.f32")})
    elif a[0] == "play":
        play(a[1])
    elif a[0] == "report":
        import acceptance_report
        acceptance_report.main(a[1:])
