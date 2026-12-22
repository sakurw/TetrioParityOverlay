"""One-shot acceptance test on fresh positions (docs/ACCEPTANCE_20261222.md, rules of docs/AUDIT_ACCEPTANCE_20261223.md).
Nothing may be selected on these states: the configuration is frozen before they are drawn and scored once.

States: replay positions the app would show, from games that were in neither the first acceptance sample, nor the trainer's selection
set, nor the training split. Two kinds, in the proportion of real play: "spawn" (a piece appears) and "after hold" (HOLD was pressed: other
current piece, no swap back). Separate group outside the headline: the same positions as if the app had joined a few turns earlier.
Reference: proofs, and players with a FIXED number of games per state (no stop rule). Limits: exact binomial, 95% per state, Bonferroni
over the players. Verdicts per value (shown 2 decimals d, truth in [L, U], L = proven or 95% limit of a player's win rate, U = proven only):
  right        L and U proven and both round to d
  wrong        no value of [L, U] rounds to d
  within x     |truth - d| <= x follows from [L, U]           (cumulative, without "right")
  untested     none of these at x = 0.02
Usage: acceptance_final.py freeze | sample | shown | prove | play <player> [--bands 0,1,2] [--games 150] | report
players: v2@b16d5 (old net, other training line), <net in acceptance/nets>@<beam>:<depth>. Stop: results/m2/acceptance-final/STOP"""
import json
import os
import subprocess
import sys
import time

import numpy as np

import acceptance as A

ROOT = os.path.dirname(A.HERE)
D = os.path.join(A.M2, "acceptance-final")
STOP = os.path.join(D, "STOP")
MODEL = os.path.join(A.M2, "app-model")
a = sys.argv[1:]
opt = A.opt


def exe():
    return os.path.join(D, "build", "bin", "AcceptanceApp", "release", "AcceptanceApp.exe")


def freeze():
    import hashlib
    git = lambda *x: subprocess.run(["git", "-C", ROOT, *x], capture_output=True, text=True, check=True).stdout.strip()      # noqa: E731
    f = os.path.join(D, "frozen.json")
    assert not os.path.exists(f), "already frozen"
    subprocess.run([sys.executable, os.path.join(A.HERE, "acceptance.py"), "build-head", os.path.join("..", "acceptance-final", "build")], check=True)
    m = open(os.path.join(MODEL, "model.json"), "rb").read()
    json.dump({"commit": git("rev-parse", "HEAD"), "runtime_tree": git("rev-parse", "HEAD:tools/ContinuationRuntime"), "model_id": json.loads(m)["modelId"], "model_json_sha256": hashlib.sha256(m).hexdigest(),
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f, "w"), indent=1)
    print(open(f).read())


def sample(seed=20261224, uniform=1000, extra=((6, 9, 100), (10, 20, 150)), joined=200):
    import torch
    assert os.path.exists(os.path.join(D, "frozen.json")) and not os.path.exists(os.path.join(D, "states.npz")), "freeze first; sample once"
    P = {c: i for i, c in enumerate("ijlostz")}
    pop = lambda rows, h, w: np.asarray(rows, np.uint16).tobytes() + bytes([int(h)]) + bytes(int(x) for x in w)      # noqa: E731
    used = {pop(r["rows"], r["hold"], r["w"]) for r in A.load()["rec"]}
    dev = torch.load(os.path.join(A.M2, "m6", "exact", "dev-truth.pt"), map_location="cpu", weights_only=False)
    used |= {pop(r, h, w) for r, h, w in zip(dev["rows"].numpy().astype(np.uint16), dev["hold"], dev["win"])}
    old = np.load(os.path.join(A.M2, "m6", "starts.npz"))
    used |= {pop(r, h, w) for r, h, w in zip(old["real_rows"], old["real_hold"], old["real_win"])}
    games, bad = {}, set()
    for line in open(os.path.join(A.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        s = None
        if len(r) <= 20 and all(v < 1023 for v in r) and len(e["next"]) == 5:
            s = dict(rows=r + [0] * (20 - len(r)), hold=7 if e["hold"] is None else P[e["hold"]], cur=P[e["cur"]], nx=[P[c] for c in e["next"]], bag=sum(1 << P[c] for c in e["bag_rem"]) or 127)
            if pop(s["rows"], s["hold"], [s["cur"]] + s["nx"]) in used:
                bad.add(e["id"])
        if e["split"] == "train":
            bad.add(e["id"])
        games.setdefault(e["id"], []).append((e["i"], [P[c] for c in e["next"]], bool(e["hold_used"]), s))
    fresh = [g for k, g in games.items() if k not in bad]                                         # ids are dropped here
    take = lambda g, p: (g & ~(1 << p)) or 127      # noqa: E731
    S = []
    for gi, g in enumerate(fresh):
        g.sort(key=lambda x: x[0])
        for k, (_, nx, held, s) in enumerate(g):
            if s is None:
                continue
            S.append((s["rows"], s["hold"], [s["cur"]] + s["nx"], s["bag"], gi, k, 0))
            if not held:
                continue
            if s["hold"] != 7:
                S.append((s["rows"], 8 + s["cur"], [s["hold"]] + s["nx"], s["bag"], gi, k, 1))
            elif k + 1 < len(g) and g[k + 1][1][:3] == s["nx"][2:]:                                  # first hold of the game: the next piece comes up and a new one is revealed
                S.append((s["rows"], 8 + s["cur"], s["nx"] + [g[k + 1][1][3]], take(s["bag"], s["nx"][0]), gi, k, 1))
    h = np.concatenate([A.min_height(x) for x in np.array_split(np.array([s[0] for s in S], np.uint16), 40)])
    band = np.digitize(h, [6, 10])
    share = np.bincount(band, minlength=3) / len(S)
    rng = np.random.default_rng(seed)
    part = [rng.choice(len(S), uniform, replace=False)]
    for lo, hi, n in extra:
        part.append(rng.choice(np.setdiff1d(np.nonzero((h >= lo) & (h <= hi))[0], np.concatenate(part)), n, replace=False))
    i = rng.permutation(np.concatenate(part))
    w = (share / np.bincount(band[i], minlength=3))[band[i]]
    rec = np.zeros(len(i), A.REC)
    before = np.zeros(len(i), np.uint8)
    lines = []
    for j, k in enumerate(i):
        rows, hold, pcs, bag, gi, t, used_ = S[k]
        g = bag
        for p in pcs[1:]:
            assert g >> p & 1, "queue does not fit the bag"
            g = take(g, p)
        rec[j] = (tuple(rows), hold, tuple(pcs), g)
        before[j] = bag
        lines.append(f"{j}\t{','.join(map(str, rows))}\t{pcs[0]}\t{hold - 8 if hold > 7 else hold}\t{used_}\t{','.join(map(str, pcs[1:]))}\t{bag}\t-")
    # joined m turns before (m = 0..9): the tracker saw the NEXT windows of the last m + 1 turns only
    jl = []
    for j in rng.choice(uniform + sum(x[2] for x in extra), joined, replace=False):
        rows, hold, pcs, bag, gi, t, used_ = S[i[j]]
        m = int(rng.integers(0, 10))
        win = [fresh[gi][x][1] for x in range(max(0, t - m), t + 1)]
        if win[-1] != pcs[1:]:
            win.append(pcs[1:])
        jl.append((lines[j].rsplit("\t", 1)[0] + "\t" + ";".join(",".join(map(str, x)) for x in win), m))
    open(os.path.join(D, "states.tsv"), "w", newline="\n").write("\n".join(lines) + "\n")
    open(os.path.join(D, "joined.tsv"), "w", newline="\n").write("\n".join(x for x, _ in jl) + "\n")
    rec.tofile(os.path.join(D, "states48.bin"))
    np.concatenate([rec.view(np.uint8).reshape(-1, 48), before[:, None]], 1).tofile(os.path.join(D, "states49.bin"))
    _, game = np.unique([S[k][4] for k in i], return_inverse=True)
    np.savez(os.path.join(D, "states.npz"), before=before, minh=h[i], band=band[i], w=w, game=game, after_hold=np.array([S[k][6] for k in i]), turn=np.array([S[k][5] for k in i]), joined_turns=np.array([m for _, m in jl]))
    print("games", len(games), "fresh", len(fresh), "positions", len(S), "after hold", round(np.mean([s[6] for s in S]), 4), "| sample", len(i), "from", game.max() + 1, "games, bands", np.bincount(band[i]).tolist(), "population share", share.round(4).tolist(),
          "after hold", int(sum(S[k][6] for k in i)), "empty hold", int((rec["hold"] == 7).sum()))


def play(player):
    import m6_common as C
    import m6_fast
    torch, dev = C.torch, C.dev
    C.move_feats = m6_fast.move_feats
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 1.4) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    z = dict(np.load(os.path.join(D, "states.npz")))
    rec = np.fromfile(os.path.join(D, "states48.bin"), A.REC)
    G, bands = opt("--games", 150), [int(x) for x in opt("--bands", "0,1,2").split(",")]
    n, spec = player.split("@")
    if n == "v2":
        net, inner = C.OldNet(os.path.join(A.M2, "m5c2-models", "A_m5c2_final_seed0.pt")), None
        beam, depth = (int(x) for x in spec[1:].split("d"))
    else:
        path = os.path.join(A.D, "nets", n + ".pt")
        ck = torch.load(path, map_location=dev, weights_only=False)
        net, inner = C.load_net(path), C.Net(**ck["pcfg"]).to(dev).eval()
        inner.load_state_dict(ck["proxy"])
        beam, depth = (int(x) for x in spec.split(":"))
    block = max(8, opt("--states", 12000) // beam)
    idx = np.nonzero(np.isin(z["band"], bands))[0]
    # exact-zero boards need no games: P_1 proven 0
    path = os.path.join(D, f"play-{player.replace(':', '.')}-bands{''.join(map(str, bands))}-g{G}.npz")
    T = dict(np.load(path)) if os.path.exists(path) else dict(wins=np.zeros((len(rec), 5), int), games=np.zeros(len(rec), int), rounds=np.zeros(1, int))
    per = opt("--per", 10)
    assert G % per == 0

    @torch.no_grad()
    def games(ix, seed):
        r = rec[ix]
        E, cap = len(ix), 300
        rows, hold = torch.from_numpy(r["rows"].astype(np.int16)).to(dev), torch.from_numpy(r["hold"].astype(np.int64)).to(dev)
        win = torch.from_numpy(r["w"].astype(np.int64)).to(dev)
        gen = torch.Generator(device=dev).manual_seed(seed)
        seq = torch.empty(E, cap + 8, dtype=torch.uint8, device=dev)
        aft = torch.empty(E, cap + 8, dtype=torch.uint8, device=dev)
        g = torch.from_numpy(z["before"][ix].astype(np.int64)).to(dev)
        seq[:, 0], aft[:, 0] = win[:, 0], g                                                       # the current piece may come from the hold: it does not touch the bag
        for t in range(1, cap + 8):
            p = win[:, t] if t < 6 else C.draw(g, gen)
            g = C.bag_after(g, p)
            seq[:, t], aft[:, t] = p, g
        assert (aft[:, 5].cpu().numpy() == r["bag"]).all()
        need, act, moves = torch.full((E,), 5, device=dev), torch.arange(E, device=dev), 0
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
                w = t + torch.arange(6, device=dev)
                b, c, _ = C.pick_beam(net, rows[x], hold[x], need[x], seq[x][:, w].long(), aft[x][:, w].long(), depth, beam, inner=inner, top=48)
                ok = b >= 0
                x, b = x[ok], b[ok]
                moves += len(x)
                if len(x):
                    rows[x], hold[x] = c[0][b], c[1][b]
                    need[x] -= (c[2][b] != 0).long()
                    nxt.append(x[need[x] > 0])
                time.sleep(opt("--rest", 0.05) * (time.time() - t0))
            act = torch.cat(nxt) if nxt else act[:0]
        return (5 - need).cpu().numpy(), moves

    t0 = time.time()
    while T["games"][idx].min() < G:
        T["rounds"] += 1
        spins, moves = games(np.repeat(idx, per), 77_000_000 + 1000 * sum(player.encode()) + int(T["rounds"][0]))      # every state, the same number of games
        won = (spins[:, None] > np.arange(5)).reshape(len(idx), per, 5).sum(1)
        T["wins"][idx] += won
        T["games"][idx] += per
        np.savez(path + ".tmp.npz", **T)
        os.replace(path + ".tmp.npz", path)
        print(f"{time.strftime('%H:%M')} {player} round {T['rounds'][0]} games/state {T['games'][idx][0]} mean {(won.mean(0) / per).round(4).tolist()} moves {moves} {time.time() - t0:.0f}s peak {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GB", flush=True)
    print("complete", player, flush=True)


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    if a[0] == "freeze":
        freeze()
    elif a[0] == "sample":
        sample()
    elif a[0] == "shown":
        for f in ("states", "joined"):
            out = os.path.join(D, f"shown-{f}.tsv")
            assert not os.path.exists(out), "scored once"
            subprocess.run([exe(), "display", MODEL, os.path.join(D, f + ".tsv"), out], check=True)
    elif a[0] == "prove":
        subprocess.run([exe(), "prove", os.path.join(A.XF, "order2.f32"), os.path.join(D, "states49.bin"), os.path.join(D, "prove.tsv"), str(opt("--workers", 4)), str(opt("--ms", 8000))], check=True)
        subprocess.run([os.path.join(A.XF, "bin", "solver.exe"), "solve", os.path.join(D, "states48.bin"), os.path.join(D, "rust.tsv"), str(opt("--workers", 4)), "512", "2", "5"], check=True, env={**os.environ, "ORDER_NET": os.path.join(A.XF, "order2.f32")})
    elif a[0] == "bag":                                    # plan certificates (lower bounds) for P_3, P_4 and P_5 of every state that is not settled
        W, p = opt("--workers", 4), A.table(os.path.join(D, "prove.tsv"))
        rec = np.fromfile(os.path.join(D, "states48.bin"), A.REC)
        B = os.path.join(D, "bag")
        os.makedirs(B, exist_ok=True)
        for n in (int(x) for x in opt("--n", "3,4,5").split(",")):
            i = np.array([k for k in range(len(rec)) if p[k][5 + n - 1] > .995 and p[k][n - 1] < .995])
            from concurrent.futures import ThreadPoolExecutor

            def worker(k):
                f = os.path.join(B, f"n{n}-{k}")
                if not os.path.exists(f + ".txt"):
                    open(f + ".txt", "w").write(" ".join(map(str, i[k::W])))
                    rec[i[k::W]].tofile(f + ".bin")
                size = len(open(f + ".txt").read().split())
                while True:
                    r = subprocess.run([os.path.join(A.D, "build", "bagproof.exe"), "bagrun", f + ".bin", f + ".tsv", str(opt("--secs", 20)), str(n), "20", "0", "100000", str(n)],
                                       env={**os.environ, "ORDER_NET": os.path.join(A.XF, "order2.f32"), "LAZY1": "50000", "LAZY2": "100000"}, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                    if r.returncode == 0:
                        return
                    done = {int(x.split("\t")[0]) for x in open(f + ".tsv")} if os.path.exists(f + ".tsv") else set()      # the program stopped in its check games: no bound for that state
                    k0 = min(set(range(size)) - done)
                    print(f"n{n}-{k}: state {k0} dropped, exit {r.returncode}", flush=True)
                    open(f + ".tsv", "a", newline="\n").write("\t".join([str(k0), str(n), "0.000000", "crash", "0", "0", "0", "0", "0", "0", "0", "0"]) + "\n")

            with ThreadPoolExecutor(W) as ex:
                list(ex.map(worker, range(W)))
    elif a[0] == "bag-fix":                                # the states the first program could not handle, with the repaired one: bag-fix <exe>
        import glob
        rec, B = np.fromfile(os.path.join(D, "states48.bin"), A.REC), os.path.join(D, "bag")
        for n in (int(x) for x in opt("--n", "3,4,5").split(",")):
            i = []
            for q in glob.glob(os.path.join(B, f"n{n}-[0-9].tsv")):
                ids = [int(x) for x in open(q[:-4] + ".txt").read().split()]
                i += [ids[int(x.split("\t")[0])] for x in open(q) if x.split("\t")[3] == "crash"]
            f = os.path.join(B, f"n{n}-fix")
            open(f + ".txt", "w").write(" ".join(map(str, sorted(i))))
            rec[sorted(i)].tofile(f + ".bin")
            subprocess.run([os.path.abspath(a[1]), "bagrun", f + ".bin", f + ".tsv", str(opt("--secs", 20)), str(n), "20", "0", "100000", str(n)], check=True,
                           env={**os.environ, "ORDER_NET": os.path.join(A.XF, "order2.f32"), "LAZY1": "50000", "LAZY2": "100000"})
            print("n", n, "repaired states", len(i), flush=True)
    elif a[0] == "play":
        play(a[1])
    elif a[0] == "report":
        import acceptance_final_report
        acceptance_final_report.main()
