"""Pilot for docs/ACCEPTANCE_V3_PLAN_20261223.md: can a state shown 1.00 be confirmed with fewer games by listing the next one or two pieces,
proving the children and playing only from what stays unproven? Old data only (final 1,250 states). Docs: docs/RESIDUAL_PILOT_20261223.md.

    residual_pilot.py cells | expand 1 | prove 1 | expand 2 | prove 2 | games | report
Bound: P(fail of P_n) <= sum over proven children mass (1 - lo) + rho * (95% limit of the loss rate in games drawn from the unproven rest).
It is valid because the first moves are those of one fixed policy that sees only visible pieces, and a proof of a child is a lower bound of its best play."""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

import acceptance as A
import acceptance_final as F

D = os.path.join(A.M2, "residual-pilot")
EXE = os.path.join(F.D, "build", "bagproof-fixed.exe")
APP = os.path.join(F.D, "build", "bin", "AcceptanceApp", "release", "AcceptanceApp.exe")
NET, BEAM, DEPTH = "run10f", 64, 5
LIM = 0.9995                                                  # a child counts as proven from here; its missing part is added as possible failure
a = sys.argv[1:]
opt = A.opt


def load(k):
    return dict(np.load(os.path.join(D, k + ".npz")))


def cells():
    os.makedirs(D, exist_ok=True)
    z, J = dict(np.load(os.path.join(F.D, "states.npz"))), dict(np.load(os.path.join(F.D, "judged.npz")))
    rec = np.fromfile(os.path.join(F.D, "states48.bin"), A.REC)
    lo, hi, v = J["lo"], J["hi"], J["shown"]
    P = [dict(np.load(os.path.join(F.D, f))) for f in ("play-v2@b16d5-bands12-g190.npz", "play-v2@b16d5-bands0-g150.npz", "play-run10f@64.5-bands12-g190.npz")]
    rng, S = np.random.default_rng(20261225), []
    for n in (3, 4, 5):
        for b in range(3):
            c = np.nonzero((z["band"] == b) & (v[:, n - 1] >= .995) & (lo[:, n - 1] < .995) & (hi[:, n - 1] > .995))[0]
            S += [(i, n, 0) for i in rng.choice(c, min(11, len(c)), replace=False)]
    # states with known losses of a player: only to compare the split estimate with plain play
    loss = [(P[2]["games"][i] - P[2]["wins"][i, n - 1], i, n) for n in (3, 4, 5) for i in range(len(rec)) if P[2]["games"][i] and 5 <= P[2]["games"][i] - P[2]["wins"][i, n - 1] <= 120]
    S += [(loss[k][1], loss[k][2], 1) for k in rng.choice(len(loss), 12, replace=False)]
    s = np.array(S)
    np.savez(os.path.join(D, "L0.npz"), rec=rec[s[:, 0]], before=z["before"][s[:, 0]], need=s[:, 1], mass=np.ones(len(s)), cell=np.arange(len(s)), n=s[:, 1], state=s[:, 0], band=z["band"][s[:, 0]], loss=s[:, 2],
             run10_wins=np.array([P[2]["wins"][i, n - 1] for i, n, _ in S]), run10_games=P[2]["games"][s[:, 0]])
    print("cells", len(s), "with losses", int(s[:, 2].sum()), {(n, b): int(((s[:, 1] == n) & (z["band"][s[:, 0]] == b) & (s[:, 2] == 0)).sum()) for n in (3, 4, 5) for b in range(3)})


def gpu():
    import m6_common as C
    import m6_fast
    torch, dev = C.torch, C.dev
    C.move_feats = m6_fast.move_feats
    torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 1.4) / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
    torch.set_num_threads(1)
    path = os.path.join(A.D, "nets", NET + ".pt")
    ck = torch.load(path, map_location=dev, weights_only=False)
    net, inner = C.load_net(path), C.Net(**ck["pcfg"]).to(dev).eval()
    inner.load_state_dict(ck["proxy"])
    pick = lambda *x: C.pick_beam(net, *x, DEPTH, BEAM, inner=inner, top=48)      # noqa: E731
    return C, torch, dev, pick


def bags(before, w, C):
    """Bag set after each of the six visible pieces; the current piece does not touch the bag."""
    g, out = before, [before]
    for k in range(1, 6):
        g = C.bag_after(g, w[:, k])
        out.append(g)
    return C.torch.stack(out, 1)


def expand(k):
    """One move of the policy, then every possible next piece with its exact probability."""
    C, torch, dev, pick = gpu()
    p = load(f"L{k - 1}")
    i = np.arange(len(p["rec"])) if k == 1 else np.nonzero(p["lo"] < LIM)[0]
    r = p["rec"][i]
    t = lambda x: torch.from_numpy(np.asarray(x).astype(np.int64)).to(dev)      # noqa: E731
    rows, hold, w, need, before = torch.from_numpy(r["rows"].astype(np.int16)).to(dev), t(r["hold"]), t(r["w"]), t(p["need"][i]), t(p["before"][i])
    out, dead = [], []
    for x in torch.arange(len(i), device=dev).split(128):
        af = bags(before[x], w[x], C)
        b, c, _ = pick(rows[x], hold[x], need[x], w[x], af)
        for j, q in enumerate(x.tolist()):
            m, cell, bag = p["mass"][i[q]], p["cell"][i[q]], int(af[j, 5])
            if b[j] < 0:
                dead.append((cell, m))
                continue
            nr, nh, nn = c[0][b[j]].cpu().numpy().astype(np.uint16), int(c[1][b[j]]), int(need[q]) - int(c[2][b[j]] != 0)
            ps = [q_ for q_ in range(7) if bag >> q_ & 1]
            for p7 in ps:
                left = (bag & ~(1 << p7)) or 127
                out.append((nr, nh, [*w[q, 1:].tolist(), p7], left, int(af[j, 1]), nn, m / len(ps), cell))
    R = np.zeros(len(out), A.REC)
    for j, o in enumerate(out):
        R[j] = (tuple(o[0]), o[1], tuple(o[2]), o[3])
    f = lambda c: np.array([o[c] for o in out])      # noqa: E731
    np.savez(os.path.join(D, f"L{k}.npz"), rec=R, before=f(4).astype(np.uint8), need=f(5), mass=f(6), cell=f(7), dead_cell=np.array([x[0] for x in dead], int), dead_mass=np.array([x[1] for x in dead]))
    print("level", k, "from", len(i), "states:", len(out), "children, dead", len(dead), "need", np.bincount(f(5)).tolist())


def prove(k):
    """C# prover 5 s, then plan certificates with up to 20 s (n = 3; 30 s for n = 4, 40 s for n = 5), one thread each. Time per child is kept."""
    W = opt("--workers", 5)
    p = load(f"L{k}")
    N, need = len(p["rec"]), p["need"]
    lo, sec, at = np.where(need <= 0, 1.0, 0.0), np.zeros(N), np.where(need <= 0, 0.0, np.inf)      # at: seconds until proven
    env = {**os.environ, "ORDER_NET": os.path.join(A.XF, "order2.f32"), "LAZY1": "50000", "LAZY2": "100000"}
    q = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    for n in range(1, 6):
        i = np.nonzero(need == n)[0]
        if not len(i):
            continue
        b = os.path.join(D, f"L{k}n{n}")
        np.concatenate([p["rec"][i].view(np.uint8).reshape(-1, 48), p["before"][i][:, None]], 1).tofile(b + ".bin")
        subprocess.run([APP, "prove", os.path.join(A.XF, "order2.f32"), b + ".bin", b + "-c.tsv", str(W), "5000", "256", str(n)], check=True, **q)
        for j, v in A.table(b + "-c.tsv").items():
            lo[i[j]], sec[i[j]] = v[n - 1], v[10] / 1000
            if v[n - 1] >= LIM:
                at[i[j]] = v[10] / 1000
        u = i[lo[i] < LIM]
        if n < 2 or not len(u):
            continue

        def work(t, u=u, n=n, b=b):
            f = f"{b}-p{t}"
            p["rec"][u[t::W]].tofile(f + ".bin")
            size = len(u[t::W])
            while size:
                r = subprocess.run([EXE, "bagrun", f + ".bin", f + ".tsv", "20", str(n), "5", "0", "100000", str(n)], **q)
                have = {int(x.split("\t")[0]) for x in open(f + ".tsv")} if os.path.exists(f + ".tsv") else set()
                if len(have) == size:
                    break
                assert r.returncode
                open(f + ".tsv", "a", newline="\n").write("\t".join([str(min(set(range(size)) - have)), str(n), "0.000000", "crash", *["0"] * 8]) + "\n")
            for x in open(f + ".tsv") if size else []:
                x = x.split("\t")
                j = u[t::W][int(x[0])]
                assert x[8] == "0" and x[9] == "0"
                lo[j] = max(lo[j], float(x[2]))
                if float(x[2]) >= LIM:
                    at[j] = sec[j] + float(x[4])
                sec[j] += float(x[4])
        T = [threading.Thread(target=work, args=(t,)) for t in range(W)]
        [x.start() for x in T]
        [x.join() for x in T]
        print(time.strftime("%H:%M"), "level", k, "n", n, "children", len(i), "proven", int((lo[i] >= LIM).sum()), "mean seconds", sec[i].mean().round(1), flush=True)
    np.savez(os.path.join(D, f"L{k}.npz"), **{**p, "lo": lo, "sec": sec, "at": at})


def simulate(g_, rec, before, need, seed):
    """One game per entry with the policy of the expansion. True = the wanted number of T-spins was reached."""
    C, torch, dev, pick = g_
    t = lambda x: torch.from_numpy(np.asarray(x).astype(np.int64)).to(dev)      # noqa: E731
    rows, hold, w, nd, g = torch.from_numpy(rec["rows"].astype(np.int16)).to(dev), t(rec["hold"]), t(rec["w"]), t(need), t(before)
    E, gen = len(rec), torch.Generator(device=dev).manual_seed(seed)
    seq, aft = (torch.empty(E, 308, dtype=torch.uint8, device=dev) for _ in range(2))
    seq[:, 0], aft[:, 0] = w[:, 0], g
    for k in range(1, 308):
        c = w[:, k] if k < 6 else C.draw(g, gen)
        g = C.bag_after(g, c)
        seq[:, k], aft[:, k] = c, g
    assert (aft[:, 5].cpu().numpy() == rec["bag"]).all()
    act = torch.nonzero(nd > 0).squeeze(1)
    for k in range(300):
        if len(act) == 0:
            break
        nxt = []
        for x in act.split(187):
            ix = k + torch.arange(6, device=dev)
            b, c, _ = pick(rows[x], hold[x], nd[x], seq[x][:, ix].long(), aft[x][:, ix].long())
            x, b = x[b >= 0], b[b >= 0]
            if len(x):
                rows[x], hold[x] = c[0][b], c[1][b]
                nd[x] -= (c[2][b] != 0).long()
                nxt.append(x[nd[x] > 0])
        act = torch.cat(nxt) if nxt else act[:0]
    return (nd <= 0).cpu().numpy()


def wanted(rho, known, eps, alpha=.05):
    """Loss-free games from the rest that push the bound under eps (0 = the proofs do it, inf = the proven part alone is too large)."""
    r = eps - known
    return np.where(rho <= r, 0, np.where(r <= 0, np.inf, np.ceil(np.log(alpha) / np.log(1 - np.minimum(np.maximum(r, 1e-9) / np.maximum(rho, 1e-12), 1 - 1e-9)))))


def split(L0, L1, L2=None, T=1e9):                           # not inf: unproven children have at = inf
    """Per cell: unproven mass rho and the failure the proofs leave open, when a child counts as proven only if that took at most T seconds."""
    n = len(L0["rec"])
    ok1 = L1["at"] <= T
    known = np.bincount(L1["cell"][ok1], (L1["mass"] * (1 - L1["lo"]))[ok1], n)
    if L2 is None:
        return np.bincount(L1["cell"][~ok1], L1["mass"][~ok1], n) + np.bincount(L1["dead_cell"], L1["dead_mass"], n), known
    ok2 = L2["at"] <= T
    known += np.bincount(L2["cell"][ok2], (L2["mass"] * (1 - L2["lo"]))[ok2], n)
    late = ~ok1 & (L1["lo"] >= LIM)                           # proven, but only after more than T seconds: never expanded, counted as unproven
    rho = np.bincount(L1["cell"][late], L1["mass"][late], n) + np.bincount(L2["cell"][~ok2], L2["mass"][~ok2], n) + np.bincount(L1["dead_cell"], L1["dead_mass"], n) + np.bincount(L2["dead_cell"], L2["dead_mass"], n)
    return rho, known


def games():
    L0, L1, L2 = load("L0"), load("L1"), load("L2")
    g_, rng = gpu(), np.random.default_rng(5)
    rho, known = split(L0, L1, L2)
    need = wanted(rho, known, .005)
    leaf = L2["lo"] < LIM
    out = {}
    # 1. from the rest only: the number of games the bound asks for (at most 600)
    n = np.where(L0["loss"] == 1, 400, 0 if "--short" in a else np.where(np.isfinite(need), np.minimum(need, 600), 600)).astype(int) * (rho > 0)
    pick_ = np.concatenate([rng.choice(np.nonzero(leaf & (L2["cell"] == c))[0], n[c], p=L2["mass"][leaf & (L2["cell"] == c)] / L2["mass"][leaf & (L2["cell"] == c)].sum()) for c in range(len(n)) if n[c]])
    t0 = time.time()
    win = np.concatenate([simulate(g_, L2["rec"][x], L2["before"][x], L2["need"][x], 100 + k) for k, x in enumerate(np.array_split(pick_, max(1, len(pick_) // 4000)))])
    out.update(rest_games=n, rest_wins=np.bincount(L2["cell"][pick_], win, len(n)).astype(int), rest_seconds=time.time() - t0)
    print("rest: games", len(pick_), f"{out['rest_seconds']:.0f}s", flush=True)
    # 2. states with losses: every leaf (proven ones too) played by the policy, against plain games from the root
    c = np.nonzero(L0["loss"] == 1)[0]
    A1, A2 = L1["lo"] >= LIM, np.ones(len(L2["rec"]), bool)
    rec, bef, nd, m, cell = (np.concatenate([L1[k][A1], L2[k][A2]]) for k in ("rec", "before", "need", "mass", "cell"))
    G = 400
    x = np.concatenate([rng.choice(np.nonzero(cell == q)[0], G, p=m[cell == q] / m[cell == q].sum()) for q in c])
    all_ = np.concatenate([simulate(g_, rec[y], bef[y], nd[y], 500 + k) for k, y in enumerate(np.array_split(x, 2))])
    t0 = time.time()
    y = np.repeat(c, G)
    root = np.concatenate([simulate(g_, L0["rec"][q], L0["before"][q], L0["need"][q], 900 + k) for k, q in enumerate(np.array_split(y, 2))])
    out.update(loss_cells=c, split_wins=np.bincount(cell[x], all_, len(n))[c].astype(int), root_wins=np.bincount(y, root, len(n))[c].astype(int), G=G, root_seconds=time.time() - t0)
    # 3. price of plain games: 20 per cell without losses
    y = np.repeat(np.nonzero(L0["loss"] == 0)[0], 10)
    t0 = time.time()
    r = simulate(g_, L0["rec"][y], L0["before"][y], L0["need"][y], 1300)
    out.update(plain_seconds_per_game=(time.time() - t0) / len(y), plain_losses=int((~r).sum()), plain_games=len(y))
    np.savez(os.path.join(D, "games.npz"), **out)
    print("done", {k: v for k, v in out.items() if np.ndim(v) == 0})


def report():
    import acceptance_final_report as R
    L0, L1, L2 = load("L0"), load("L1"), load("L2")
    n, b, clean = L0["n"], L0["band"], L0["loss"] == 0
    J = {"cells": int(clean.sum()), "policy": f"{NET} beam {BEAM} depth {DEPTH}", "rho": {}, "price": {}}
    q = lambda x: dict(mean=round(float(x.mean()), 3), median=round(float(np.median(x)), 3), zero=round(float((x < 1e-9).mean()), 3), one=round(float((x > .999).mean()), 3), over_half=round(float((x > .5).mean()), 3))      # noqa: E731
    for T in (1, 5, 20, 1e9):
        for name, l2 in (("after 1 reveal", None), ("after 2 reveals", L2)):
            r, _ = split(L0, L1, l2, T)
            J["rho"][f"{name}, {'full budget' if T > 1e6 else f'{T:g} s per child'}"] = {"all": q(r[clean]), **{f"P{x}": q(r[clean & (n == x)]) for x in (3, 4, 5)}, **{f"band {x}": q(r[clean & (b == x)]) for x in range(3)}}
    g = load("games") if os.path.exists(os.path.join(D, "games.npz")) else None
    for T in (1, 5, 20, 1e9):
        r1, k1 = split(L0, L1, None, T)
        r2, k2 = split(L0, L1, L2, T)
        cap = np.minimum
        c1 = np.bincount(L1["cell"], cap(L1["sec"], T), len(n))
        c2 = c1 + np.bincount(L2["cell"], cap(L2["sec"], T), len(n))
        for name, r, k, c in (("after 1 reveal", r1, k1, c1), ("after 2 reveals", r2, k2, c2)):
            w5, w2 = wanted(r, k, .005), wanted(r, k, .02)
            J["price"][f"{name}, {'full budget' if T > 1e6 else f'{T:g} s'}"] = {"cpu_seconds_per_cell": round(float(c[clean].mean()), 1), "games_for_.005": round(float(cap(w5, 600)[clean].mean()), 1), "games_for_.02": round(float(cap(w2, 150)[clean].mean()), 1),
                                                                            "no_games_.005": round(float((w5 == 0)[clean].mean()), 3), "proofs_leave_too_much": round(float(np.isinf(w5)[clean].mean()), 3)}
    if g is not None:
        r, k = split(L0, L1, L2)
        up = np.array([r[c] * (1 - R.lower(g["rest_wins"][c], g["rest_games"][c], .05)) if g["rest_games"][c] else r[c] for c in range(len(n))]) + k
        if g["rest_games"][clean].sum():
          J["bound_reached"] = {"share_of_cells_with_P_fail_at_most_.005": round(float((up[clean] <= .005 + 1e-9).mean()), 3), "cells_with_a_loss_in_the_rest": int(((g["rest_games"] - g["rest_wins"])[clean] > 0).sum()), "games": int(g["rest_games"][clean].sum())}
        J["seconds_per_game"] = {"plain": round(float(g["plain_seconds_per_game"]), 4), "rest": round(float(g["rest_seconds"] / max(1, g["rest_games"].sum())), 4)}
        c = g["loss_cells"]
        G = int(g["G"])
        s, p = g["split_wins"] / G, g["root_wins"] / G
        zz = (s - p) / np.sqrt(np.maximum((s * (1 - s) + p * (1 - p)) / G, 1e-9))
        rest = np.where(g["rest_games"][c] > 0, g["rest_wins"][c] / np.maximum(g["rest_games"][c], 1), 1)
        J["agreement"] = [dict(P=int(n[x]), band=int(b[x]), plain=round(float(p[j]), 4), split_all_leaves=round(float(s[j]), 4), z=round(float(zz[j]), 2), with_proofs=round(float(1 - k[x] - r[x] * (1 - rest[j])), 4), rho=round(float(r[x]), 3)) for j, x in enumerate(c)]
        J["agreement_chi2"] = [round(float((zz ** 2).sum()), 1), len(c)]
    json.dump(J, open(os.path.join(A.HERE, "results", "residual-pilot-20261223.json"), "w"), indent=1)
    print(json.dumps(J, indent=0).replace("\n", " ").replace("}, ", "},\n "))


if __name__ == "__main__":
    {"cells": cells, "expand": lambda: expand(int(a[1])), "prove": lambda: prove(int(a[1])), "games": games, "report": report}[a[0]]()
