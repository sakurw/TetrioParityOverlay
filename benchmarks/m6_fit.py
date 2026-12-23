"""M6 fine-tuning for the error of single states: value learning of one FIXED strong player with low-variance labels.

Player: frozen net(s), staged search (8:3, then for every value < .99 the strong stage: beam 64:5 of one net, or a team of m6_team.py,
e.g. vote:64 of two nets), counts down from n T-spins; only the layer it aims at is trained.
Label of W(s) (state before the reveal) at the aimed layer (idea and measurement: error_anatomy.py, "control sum"):
    L_t = M_t + lam (Y_t - U_t),  M_t = mean over EVERY reveal of the best next move by the net, U_t = the same value for the piece that
    came, Y_t = L_(t+1) of the state after the player's move (1 after the last T-spin, 0 after a dead end).
E[U_t] = M_t, so for lam = 1 the label is unbiased for the player's true rate; the luck of the pieces is subtracted move by move.
Leaves (--leaf): the search shows the net value of the leaf it picks, and the net overrates exactly such positions (m6_leaf_test.py: +.076
at P_5, against -.037 on positions the player really reaches). So a share of the games starts from the leaves of the display search
(24:5 of the net being trained: the picked leaf and two of the next seven) with new pieces, or from the position after its chosen
move; these games stop after --leaf-moves moves. Their first positions have their own memory and --leaf-batch of every batch.
Proofs (--proof): certified bounds of P_1..P_3 (exact-labels/labels.tsv): every move of a proven state must not exceed hi, the best move
must reach lo; violations of the present net get their own memory and 10% of every batch.
Shown value: sigmoid(a + b logit(search maximum) + c logit(net value of the chosen move)), fitted on games from training states only.
Held-out check in the process: every --val-min minutes the shown value (24:5 search) is scored on validation states from games that are
never used as starts; best.pt = lowest error; two bad checks in a row -> back to best.pt with half the learning rate; 3 times -> end.

Usage: <venv python> m6_fit.py val <player.pt> [--states 1000] [--games 16]     -> m6/exact/fit-val.pt, fit-split.npz (row numbers only)
       <venv python> m6_fit.py wins <out.pt> <player.pt>[,...] [--team vote:64] [--games 16]     the same states and pieces played by another player
       <venv python> m6_fit.py train <tag> --init <net.pt> --actor <net.pt>[,<net.pt>] [--team vote:64] [--hours 8] ...   (STOP file ends it, same command resumes)"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import m6_common as C
import m6_evals as M
import m6_fast
import m6_team
from m6_common import NL, dev

X = os.path.join(C.M6, "exact")
VAL, SPLIT = os.path.join(X, "fit-val.pt"), os.path.join(X, "fit-split.npz")
SPEC = "8:3+64:5"
u8 = torch.uint8


def bags(g, w):
    out = []
    for k in range(6):
        g = C.bag_after(g, w[:, k])
        out.append(g)
    return torch.stack(out, 1)


def search(pl, net, prox, r, h, g, w, n, spec, chunk=256):
    pl.fast[id(net)], pl.fast[id(prox)] = m6_fast.Frozen(C, net), m6_fast.Frozen(C, prox)
    af = bags(g, w)
    return torch.cat([C.pick_spec(net, r[i], h[i], torch.full((len(i),), n, device=dev), w[i], af[i], spec, inner=prox)[2]
                      for i in torch.arange(len(r), device=dev).split(chunk)]).float()


def shown_parts(pl, net, prox, r, h, g, w, n, chunk=256, width=24):
    """(maximum of the <width>:5 search, net value of the chosen move) for P_n."""
    pl.fast[id(net)], pl.fast[id(prox)] = m6_fast.Frozen(C, net), m6_fast.Frozen(C, prox)
    af, V, W = bags(g, w), [], []
    for i in torch.arange(len(r), device=dev).split(chunk):
        b, (cr, ch, kd), v = C.pick_spec(net, r[i], h[i], torch.full((len(i),), n, device=dev), w[i], af[i], f"{width}:5", inner=prox)
        j = b.clamp(min=0)
        q = C.child_values(net, torch.arange(len(i), device=dev), cr[j], ch[j], af[i][:, 0], w[i][:, 1:6])
        V.append(v); W.append(torch.where(kd[j] != 0, q[:, n - 2] if n > 1 else torch.ones_like(v), q[:, n - 1]) * (b >= 0))
    return torch.cat(V).float(), torch.cat(W).float()


def combine(co, v, w):
    lg = lambda x: torch.logit(x.clamp(1e-3, 1 - 1e-3))  # noqa: E731
    p = torch.sigmoid(co[0] + co[1] * lg(v) + co[2] * lg(w))
    return torch.where(v <= 1e-3, 0.0, p)


def fit_shown(K, pl, net, prox, width=24):
    """a, b, c by Newton steps on labels in [0, 1]-ish (luck-removed results of single games)."""
    v, w = shown_parts(pl, net, prox, K["rows"], K["hold"], K["g0"], K["win"], 5, width=width)
    lg = lambda x: torch.logit(x.clamp(1e-3, 1 - 1e-3)).double()  # noqa: E731
    A, y = torch.stack([torch.ones_like(v).double(), lg(v), lg(w)], 1), K["label"].double()
    co, pr = torch.tensor([0., .5, .5], device=dev).double(), torch.tensor([0., .5, .5], device=dev).double()
    for _ in range(25):
        p = torch.sigmoid(A @ co)
        co = co + torch.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + 3 * torch.eye(3, device=dev).double(), A.T @ (y - p) - 3 * (co - pr))
    return co.float()


def make_cal():
    """m6/exact/fit-cal.pt: undecided training states (no reserved game) with the luck-removed result of one game of run9 (error_anatomy.py)."""
    E, z, sp = os.path.join(C.M2, "error-anatomy"), np.load(os.path.join(C.M2, "m6-netstudy", "real.npz")), np.load(SPLIT)
    keep = np.ones(len(z["train_rows"]), bool)
    keep[sp["held_games_rows"]] = False
    keep[np.load(os.path.join(C.M2, "acceptance-final", "final-games-real-npz-train-rows.npz"))["rows"]] = False
    key = lambda f, p: np.concatenate([f[p + "rows"].astype(np.int32), f[p + "hold"][:, None].astype(np.int32), f[p + "win"].astype(np.int32)], 1)  # noqa: E731
    bad = {x.tobytes() for x in key(z, "train_")[~keep]}
    t = np.load(os.path.join(E, "train-states.npz"))
    ok = np.array([x.tobytes() not in bad for x in key(t, "")])
    ids, lab = [], []
    for f in sorted(os.listdir(E)):
        if f.startswith("train-1-") and f.endswith(".npz") and "tmp" not in f:
            q = np.load(f_ := os.path.join(E, f))
            n, n2, gm = q["p_need"].astype(int), q["p_need2"].astype(int), q["p_game"]
            ar = np.arange(len(n))
            m = np.where(n2 <= 0, 1.0, q["p_M"][ar, np.maximum(n2, 1) - 1])
            # result - sum of (U of the next position - M after the move); the last position of a game has no next one
            order = np.lexsort((q["p_t"], gm))
            g, u, m = gm[order], q["p_U"][ar, n - 1][order].astype(float), m[order].astype(float)
            nxt = np.r_[g[1:] == g[:-1], False]
            luck = np.where(nxt, np.r_[u[1:], 0] - m, 0.0)
            ids.append(q["state"]); lab.append(q["y"][:, 4] - np.bincount(g, luck, minlength=len(q["y"])) - 0.0)
    ids, lab = np.concatenate(ids), np.concatenate(lab)
    k = ok[ids]
    ids, lab = ids[k], lab[k]
    torch.save({**{q: torch.from_numpy(t[q][ids].astype(np.int64 if q != "rows" else np.int16)) for q in ("rows", "hold", "g0", "win")}, "label": torch.from_numpy(lab).float()}, os.path.join(X, "fit-cal.pt"))
    print("states", len(ids), "mean label", lab.mean(), "sd", lab.std())


def make_cal_team():
    """calteam <out.pt> <player.pt>[,...] [--team vote:64]: the states of fit-cal.pt with the result of one game (P_5) of another player."""
    a = sys.argv[2:]
    kind, w = (a[a.index("--team") + 1] if "--team" in a else "vote:64").split(":")
    torch.cuda.set_per_process_memory_fraction(4 / 16)
    team, K = m6_team.Team(a[1].split(","), kind, int(w)), torch.load(os.path.join(X, "fit-cal.pt"), map_location=dev)
    n, t = len(K["rows"]), time.time()
    sq, at = C.make_sequences(K["g0"], K["win"], 308, 5150)
    x = C.play(team.pick, K["rows"], K["hold"], torch.full((n,), 5, device=dev), sq, at, 300, 1024)[0].float()
    old = K["label"].mean().item()
    K["label"], K["player"] = x, f"{kind}:{w} of {a[1]}"
    torch.save({k: v.cpu() if torch.is_tensor(v) else v for k, v in K.items()}, a[0])
    print("states", n, "won", x.mean().item(), "run9 labels", old, round(time.time() - t), "s")


def score(T, pl, net, prox, K=None, width=24, keep=None):
    """Errors of the plain search maximum; with K also of the fitted shown value ("shown", the criterion J)."""
    out = _score(T, pl, net, prox)
    if K is not None:
        co, low, Js = fit_shown(K, pl, net, prox, width), M.lowest_column(T["rows"]), []
        for n in (4, 5):
            y = T["wins"][n].to(dev)
            e = combine(co, *shown_parts(pl, net, prox, T["rows"], T["hold"], T["g0"], T["win"], n, width=width)) - y.mean(1)
            if keep is not None:
                keep[n] = (e.square() - y.var(1) / y.shape[1]).cpu()
            nz = y.var(1) / y.shape[1]
            f = lambda q: round(max((e[q].square().mean() - nz[q].mean()).item(), 0) ** 0.5, 4)  # noqa: E731
            out[f"shown P{n}"] = {"gap": round(e.mean().item(), 4), "rmse": f(low >= 0), "mae": round(e.abs().mean().item(), 4), "rmse_10+": f(low >= 10), "rmse_6-9": f(low < 10)}
            Js.append(out[f"shown P{n}"]["rmse"])
        out["coef"], out["J_max"], out["J"] = [round(x, 3) for x in co.tolist()], out["J"], round(sum(Js) / 2, 5)
    return out


def audit(pl, net, prox, co, width):
    """Shown value (search + mix, no proof bounds) against the exact P_1..P_3 of the truth audit (m2/truth-audit/audit.npz, never trained on
    from m6_fit --audit 1 on; run15 had seen the states marked in_v10)."""
    q = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
    r, h, g, w = (torch.from_numpy(q[k].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "before", "win"))
    g = torch.where(g == 127, 0, g) | (1 << w[:, 0])               # "before" is the set after the current piece was drawn
    assert bool((C.tail(g, w) == torch.from_numpy(q["bag"].astype(np.int64)).to(dev)).all())
    out = {}
    for n in (1, 2, 3):
        v = combine(co, *shown_parts(pl, net, prox, r, h, g, w, n, width=width)).cpu().numpy()
        ex = q["hi"][:, n - 1] - q["lo"][:, n - 1] <= 1e-4
        d, new = v - q["lo"][:, n - 1], ~q["in_v10"]
        f = lambda m: {"n": int(m.sum()), "signed": round(float(d[m].mean()), 4), "mae": round(float(np.abs(d[m]).mean()), 4)} if m.any() else None  # noqa: E731
        out[f"P{n}"] = {"middle": f(ex & q["mid"][:, n - 1]), "middle, unseen": f(ex & q["mid"][:, n - 1] & new), "all exact": f(ex)}
    return out


def _score(T, pl, net, prox):
    low, out = M.lowest_column(T["rows"]), {}
    for n in (4, 5):
        y = T["wins"][n].to(dev)
        m, nz, v = y.mean(1), y.var(1) / y.shape[1], search(pl, net, prox, T["rows"], T["hold"], T["g0"], T["win"], n, "24:5")
        e = v - m
        f = lambda q: round(max((e[q].square().mean() - nz[q].mean()).item(), 0) ** 0.5, 4)  # noqa: E731
        out[f"P{n}"] = {"gap": round(e.mean().item(), 4), "rmse": f(low >= 0), "mae": round(e.abs().mean().item(), 4), "rmse_10+": f(low >= 10), "rmse_6-9": f(low < 10)}
    out["J"] = round((out["P4"]["rmse"] + out["P5"]["rmse"]) / 2, 5)
    return out


# ------------------------------------------------ validation states ------------------------------------------------
def make_val():
    a = sys.argv[2:]
    opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
    torch.cuda.set_per_process_memory_fraction(1.8 / 16)
    # the rows of real.npz with their game number, exactly as m6_netstudy_data.make_real builds them (numbers stay in memory)
    P, ids, rec = {c: i for i, c in enumerate("ijlostz")}, {}, []
    up = lambda c: P[c]  # noqa: E731
    for line in open(os.path.join(C.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        g = ids.setdefault(e["id"], len(ids))
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
            continue
        rec.append([g] + r + [0] * (20 - len(r)) + [7 if e["hold"] is None else up(e["hold"]), up(e["cur"]), sum(1 << up(c) for c in e["bag_rem"])] + [up(c) for c in e["next"][:5]])
    n = len(ids)
    del ids
    t = np.array(rec, np.int32)
    test = np.isin(t[:, 0], np.random.default_rng(1).permutation(n)[:max(n // 8, 1)])
    g0 = t[:, 23] | (1 << t[:, 22])
    win = np.concatenate([t[:, 22:23], t[:, 24:29]], 1)
    ok, g = np.ones(len(t), bool), g0.copy()
    for k in range(6):
        ok &= (g >> win[:, k] & 1) == 1
        g &= ~(1 << win[:, k])
        g[g == 0] = 127
    z = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))
    k = ~test & ok
    assert (t[k, 1:21] == z["train_rows"]).all() and (win[k] == z["train_win"]).all(), "the rebuilt rows differ from real.npz"
    game = t[k, 0]
    games = np.unique(game)
    # games with a state of the acceptance test (acceptance.py): never a start, never a validation state
    acc = np.fromfile(os.path.join(C.M2, "acceptance", "states48.bin"), np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")]))
    key = lambda r, h, w: np.concatenate([r.astype(np.int32), h[:, None].astype(np.int32), w.astype(np.int32)], 1)  # noqa: E731
    want = {x.tobytes() for x in key(acc["rows"], acc["hold"], acc["w"])}
    hit = np.array([x.tobytes() in want for x in key(t[:, 1:21], t[:, 21], win)])
    print("acceptance states", len(want), "found in the replay rows", int(hit.sum()), flush=True)
    accept = np.isin(game, np.unique(t[hit, 0]))
    held = np.isin(game, np.random.default_rng(77).permutation(games)[:len(games) // 12]) & ~accept
    pl = M.Player(a[0], SPEC)
    R = {q: torch.from_numpy(z[f"train_{q}"].astype(np.int16 if q == "rows" else np.int64)) for q in ("rows", "hold", "g0", "win")}
    low = M.lowest_column(R["rows"].to(dev)).cpu()
    i = torch.nonzero(torch.from_numpy(held) & (low >= 6)).squeeze(1)
    i = i[torch.randperm(len(i), generator=torch.Generator().manual_seed(9))[:16000]]
    r, h, g, w = (R[q][i].to(dev) for q in ("rows", "hold", "g0", "win"))
    v = search(pl, pl.net, pl.prox, r, h, g, w, 5, "4:3", 2048)
    u = torch.nonzero((v > .03) & (v < .97)).squeeze(1)[:opt("--states", 1000)]
    np.savez(SPLIT, held_games_rows=np.nonzero(held | accept)[0], val_rows=i[u.cpu()].numpy())
    r, h, g, w = r[u], h[u], g[u], w[u]
    print("games", len(games), "held-out rows", int(held.sum()), "acceptance-game rows", int(accept.sum()), "undecided", len(u), "of", len(i), flush=True)
    K = opt("--games", 16)
    ep = torch.arange(len(u), device=dev).repeat_interleave(K)
    T = {"rows": r, "hold": h, "g0": g, "win": w, "wins": {}, "player": SPEC, "seed": "8800 + n"}
    for n in (5, 4):
        s, t0 = time.time(), None
        sq, at = C.make_sequences(g[ep], w[ep], 308, 8800 + n)
        res = C.play(lambda *q: C.pick_spec(pl.net, *q, SPEC, inner=pl.prox), r[ep], h[ep], torch.full((len(ep),), n, device=dev), sq, at, 300, 1024)[0]
        T["wins"][n] = res.float().view(-1, K).cpu()
        torch.save(T, VAL)
        print("P", n, "played", T["wins"][n].mean().item(), round(time.time() - s), "s", flush=True)


def make_wins():
    """fit-val.pt with the games of another player; same pieces, so the difference is paired."""
    a = sys.argv[2:]
    opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
    torch.cuda.set_per_process_memory_fraction(4 / 16)
    kind, w = opt("--team", "vote:64").split(":")
    team = m6_team.Team(a[1].split(","), kind, int(w))
    V = torch.load(VAL, map_location=dev)
    K, low = opt("--games", 16), M.lowest_column(V["rows"]).cpu()
    ep = torch.arange(len(V["rows"]), device=dev).repeat_interleave(K)
    old, V["wins"], V["player"] = V["wins"], {}, f"{kind}:{w} of {a[1]}"
    for n in (5, 4):
        t = time.time()
        sq, at = C.make_sequences(V["g0"][ep], V["win"][ep], 308, 8800 + n)
        x = C.play(team.pick, V["rows"][ep], V["hold"][ep], torch.full((len(ep),), n, device=dev), sq, at, 300, 1024)[0].float().view(-1, K).cpu()
        V["wins"][n] = x
        torch.save(V, a[0])
        d = x.mean(1) - old[n].cpu().mean(1)
        f = lambda q: f"{d[q].mean().item():+.4f} +- {(d[q].std() / q.sum() ** .5).item():.4f}"  # noqa: E731
        print(f"P{n} played {x.mean():.4f}, minus the player of fit-val.pt: all {f(low >= 0)} | lowest 10+ {f(low >= 10)} | 6-9 {f(low < 10)}", round(time.time() - t), "s", flush=True)


# ------------------------------------------------ training ------------------------------------------------
RULE = ("candidate only if (1) J at 64:5 with the refitted mix is >= 3% below run15-best-30min at 64:5 (.0831-.0835, fit-val-vote.pt) by more than 2 paired SE "
        "(change + 2 SE <= -3%, bootstrap over games), (2) mean abs error of P_2 and of P_3 on the truth audit (middle states) is not above the start net's, "
        "(3) |signed error of P_2| <= .02; at most 3 rollbacks; ends after 120 min without a new best and at 13:00")


def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag"); ap.add_argument("--init", required=True); ap.add_argument("--actor", required=True)
    ap.add_argument("--team", default="one:64"); ap.add_argument("--val", default=VAL)
    ap.add_argument("--hours", type=float, default=8.0); ap.add_argument("--wall", type=float, default=9.9)
    ap.add_argument("--envs", type=int, default=16384); ap.add_argument("--group", type=int, default=2048); ap.add_argument("--seg", type=int, default=24)
    ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--topk", type=int, default=3); ap.add_argument("--max-moves", type=int, default=90)
    ap.add_argument("--ring", type=int, default=1 << 21); ap.add_argument("--batch", type=int, default=16384); ap.add_argument("--reuse", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1.5e-4); ap.add_argument("--lr-end", type=float, default=0.01); ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--hard", type=float, default=0.3); ap.add_argument("--anchor", type=float, default=0.1, help="weight of the start net's values on the layers without a label")
    ap.add_argument("--leaf", type=float, default=0.0, help="share of the restarts that begin at a leaf of the display search or after its chosen move")
    ap.add_argument("--leaf-moves", type=int, default=5); ap.add_argument("--leaf-batch", type=float, default=0.2); ap.add_argument("--leaf-roots", type=int, default=192); ap.add_argument("--proof", type=int, default=0)
    ap.add_argument("--wproof", type=int, default=0, help="also the certified W-form bounds (w-labels-v*.npz)"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rest", type=float, default=0.0, help="idle time after every segment, as a multiple of its duration: leaves the GPU to another run")
    ap.add_argument("--width", type=int, default=24, help="display search whose leaves are trained and whose value is scored"); ap.add_argument("--load", type=int, default=16000)
    ap.add_argument("--cal", default="fit-cal.pt"); ap.add_argument("--val2", default="", help="second reference player, reported only"); ap.add_argument("--audit", type=int, default=0)
    ap.add_argument("--until", default="", help="HH:MM: ends by itself then"); ap.add_argument("--no-best-min", type=float, default=0.0, help="ends after this many minutes without a new best")
    ap.add_argument("--val-min", type=float, default=30.0); ap.add_argument("--save-min", type=float, default=3.0); ap.add_argument("--gpu-gb", type=float, default=6.0)
    A = ap.parse_args(sys.argv[2:])
    torch.cuda.set_per_process_memory_fraction(A.gpu_gb / 16)
    torch.set_num_threads(1)
    D = os.path.join(C.M6, A.tag)
    os.makedirs(D, exist_ok=True)
    CK, STOP, BEST = (os.path.join(D, x) for x in ("ckpt.pt", "STOP", "best.pt"))
    open(os.path.join(D, "pid"), "w").write(str(os.getpid()))
    old = torch.load(CK, map_location=dev) if os.path.exists(CK) else None
    torch.manual_seed(A.seed * 1_000_003 + (old["iters"] if old else 0))
    kind, width = A.team.split(":")
    team = m6_team.Team(A.actor.split(","), kind, int(width), load=A.load)
    pl = team.pl
    ini = torch.load(A.init, map_location=dev)

    def fresh_nets(ck):
        n, e = C.Net(**ini["cfg"]).to(dev), C.Net(**ini["cfg"]).to(dev).eval().requires_grad_(False)
        p, pe = C.Net(**ini["pcfg"]).to(dev), C.Net(**ini["pcfg"]).to(dev).eval().requires_grad_(False)
        n.load_state_dict(ck.get("net", ck["ema"])); e.load_state_dict(ck["ema"])
        p.load_state_dict(ck.get("prox", ck["proxy"])); pe.load_state_dict(ck["proxy"])
        return n, e, p, pe

    net, ema, prox, pema = fresh_nets(old or ini)
    start = C.Net(**ini["cfg"]).to(dev).eval().requires_grad_(False)       # anchor for the layers without a label
    start.load_state_dict(ini["ema"])
    make_opt = lambda: torch.optim.AdamW([*net.parameters(), *prox.parameters()], lr=A.lr, weight_decay=1e-5, fused=True)  # noqa: E731
    opt = make_opt()
    if old:
        opt.load_state_dict(old["opt"])
    s0 = dict(base_err=None, best_min=0.0, spent=0.0, iters=0, updates=0, samples=0, scale=1.0, best=None, bad=0, rollbacks=0, val_at=0.0)
    s = {k: old.get(k, s0[k]) for k in s0} if old else s0
    json.dump({**vars(A), "init": os.path.basename(A.init), "actor": A.actor.replace("\\", "/").split("results/m2/m6/")[-1], "val": os.path.basename(A.val), **({"rule (fixed before the start)": RULE} if A.audit else {})}, open(os.path.join(D, "config.json"), "w"), indent=1)
    T0, spent0 = time.time(), s["spent"]
    V = torch.load(A.val, map_location=dev)
    KAL = torch.load(os.path.join(X, A.cal), map_location=dev)
    if A.audit:
        import m6_closed_loop
        GV = torch.from_numpy(m6_closed_loop.games_of_val())
        gen_ = torch.Generator().manual_seed(5)
        GW = torch.stack([torch.bincount(torch.randint(int(GV.max()) + 1, (int(GV.max()) + 1,), generator=gen_), minlength=int(GV.max()) + 1)[GV].double() for _ in range(2000)])
        assert len(GV) == len(V["rows"])

    def emit(r):
        r = {"min": round((spent0 + time.time() - T0) / 60, 1), **r}
        with open(os.path.join(D, "log.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def save(path, full=True):
        c = {"cfg": ini["cfg"], "pcfg": ini["pcfg"], "ema": ema.state_dict(), "proxy": pema.state_dict(), **s, "spent": spent0 + time.time() - T0}
        if full:
            c |= {"net": net.state_dict(), "prox": prox.state_dict(), "opt": opt.state_dict()}
        torch.save(c, path + ".tmp")
        os.replace(path + ".tmp", path)

    # starts: replay states of training games without the validation games; undecided ones (error_anatomy.py select) are oversampled
    z, sp = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz")), np.load(SPLIT)
    keep = np.ones(len(z["train_rows"]), bool)
    keep[sp["held_games_rows"]] = False
    fin = os.path.join(C.M2, "acceptance-final", "final-games-real-npz-train-rows.npz")        # games of the frozen final sample
    keep[np.load(fin)["rows"]] = False                             # (stops with an error when the list is missing, on purpose)
    AUD = None
    if A.audit:                                                    # every replay game of an audited state leaves starts, labels and mix states
        aq = np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))
        keep[np.load(os.path.join(X, "audit-games-rows.npz"))["rows"]] = False
        AUD = {x.tobytes() for x in aq["rows"].astype(np.int32)}
    clean = lambda rows: np.array([x.tobytes() not in AUD for x in rows.astype(np.int32)]) if AUD else np.ones(len(rows), bool)  # noqa: E731
    pack = lambda f, k: [torch.from_numpy(f[p + q][k].astype(np.int16 if q == "rows" else np.uint8)).to(dev) for p, q in ((k_, q_) for k_ in [pre] for q_ in ("rows", "hold", "g0", "win"))]  # noqa: E731
    pre = "train_"
    R = pack(z, keep)
    tz = np.load(os.path.join(C.M2, "error-anatomy", "train-states.npz"))
    key = lambda f, p: np.concatenate([f[p + "rows"].astype(np.int32), f[p + "hold"][:, None].astype(np.int32), f[p + "win"].astype(np.int32)], 1)  # noqa: E731
    bad = {x.tobytes() for x in key(z, "train_")[~keep]}
    ku = np.array([x.tobytes() not in bad for x in key(tz, "")]) & clean(tz["rows"])
    kc = np.array([x.tobytes() not in bad for x in key({k: KAL[k].cpu().numpy() for k in ("rows", "hold", "win")}, "")])
    KAL = {k: v[torch.from_numpy(kc).to(dev)] if torch.is_tensor(v) else v for k, v in KAL.items()}
    emit({"mix states": int(kc.sum())})
    pre = ""
    U_ = pack(tz, ku)
    weight = torch.ones(len(U_[0]), device=dev)
    if len(team.nets) > 1:                                         # states on which the members disagree are the best starts
        x = [U_[0], U_[1].long(), U_[2].long(), U_[3].long()]
        v = [search(pl, *m, *x, 5, "24:5", 512) for m in team.nets[:2]]
        weight = 0.03 + (v[0] - v[1]).abs()
        emit({"mean difference of the members on the undecided starts": round((v[0] - v[1]).abs().mean().item(), 4), "share above .1": round(((v[0] - v[1]).abs() > .1).float().mean().item(), 3)})
    emit({"starts": len(R[0]), "undecided starts": len(U_[0]), "undecided dropped (validation games)": int((~ku).sum())})
    HM = 1 << 16
    H, hn, hp = [torch.zeros(HM, 20, dtype=torch.int16, device=dev), torch.zeros(HM, dtype=u8, device=dev), torch.zeros(HM, dtype=u8, device=dev), torch.zeros(HM, 5, dtype=u8, device=dev)], 0, 0

    LP = [torch.zeros(HM, 20, dtype=torch.int16, device=dev), torch.zeros(HM, dtype=u8, device=dev), torch.zeros(HM, dtype=u8, device=dev), torch.zeros(HM, 5, dtype=u8, device=dev),
          torch.zeros(HM, dtype=torch.long, device=dev), torch.zeros(HM, dtype=torch.bool, device=dev)]        # rows, hold, bag, queue, aim, queue still unknown
    ln = lp_ = 0

    def note_leaves(r, h, g, q, x6, need, und):
        """Display search from some undecided positions: the picked leaf, two of the next seven, and the position after the chosen move."""
        nonlocal ln, lp_
        k = torch.nonzero(und).squeeze(1)
        k = k[torch.randperm(len(k), device=dev)[:A.leaf_roots]]
        if not len(k):
            return
        r, h, g, need, sq = r[k], h[k].long(), g[k].long(), need[k], torch.cat([q[k], x6[k, None]], 1).long()
        pl.fast[id(ema)], pl.fast[id(pema)] = m6_fast.Frozen(C, ema), m6_fast.Frozen(C, pema)
        af, lv = bags(g, sq), {}
        b, (cr, ch, kd), _v = C.pick_beam(ema, r, h, need, sq, af, 5, A.width, inner=pema, leaves=lv)
        j = b.clamp(min=0)
        n2 = need - (kd[j] != 0).long()
        z = torch.nonzero((b >= 0) & (n2 > 0)).squeeze(1)
        new = [[cr[j[z]], ch[j[z]], af[z, 0], sq[z, 1:], n2[z], torch.zeros(len(z), dtype=torch.bool, device=dev)]]
        if lv and len(lv["root"]):
            c = torch.bincount(lv["root"], minlength=len(k))
            first = torch.cumsum(c, 0) - c
            t = torch.nonzero(c > 0).squeeze(1)
            for o in (0, 1, 1):
                at = first[t] + (torch.zeros(len(t), device=dev) if o == 0 else 1 + torch.rand(len(t), device=dev) * (c[t] - 1).clamp(max=7)).long().minimum(c[t] - 1)
                m = lv["need"][at] > 0
                at, u = at[m], t[m]
                new.append([lv["rows"][at], lv["hold"][at], af[u, 5], torch.full((len(u), 5), 7, dtype=torch.long, device=dev), lv["need"][at], torch.ones(len(u), dtype=torch.bool, device=dev)])
        new = [torch.cat([x[i] for x in new])[:HM] for i in range(6)]
        at = (lp_ + torch.arange(len(new[4]), device=dev)) % HM
        for a, b in zip(LP, new):
            a[at] = b.to(a.dtype)
        lp_, ln = (lp_ + len(at)) % HM, min(HM, ln + len(at))

    def fresh(n):
        """50% undecided replay states, 50% any replay state (own hold and queue, new pieces after it); --hard of all: earlier undecided states of the games."""
        x = []
        i, j, k = torch.randint(len(R[0]), (n,), device=dev), torch.multinomial(weight, n, replacement=True), torch.rand(n, device=dev) < 0.5
        for a, b in zip(R, U_):
            a, b = a[i], b[j]
            x.append(torch.where(k.view(-1, *[1] * (a.ndim - 1)), b, a))
        x[3] = x[3][:, :5].contiguous()
        if hn:
            m = torch.nonzero(torch.rand(n, device=dev) < A.hard).squeeze(1)
            c = torch.randint(hn, (len(m),), device=dev)
            for a, b in zip(x, H):
                a[m] = b[c]
        need = torch.where(torch.rand(n, device=dev) < 0.6, NL, torch.randint(1, NL + 1, (n,), device=dev))
        age, first = torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=u8, device=dev)
        if A.leaf and ln:
            m = torch.nonzero(torch.rand(n, device=dev) < A.leaf).squeeze(1)
            c = torch.randint(ln, (len(m),), device=dev)
            x[0][m], x[1][m], x[2][m] = LP[0][c], LP[1][c], LP[2][c]
            x[3][m] = torch.where(LP[5][c][:, None], C.draw_queue(LP[2][c].long()).to(u8), LP[3][c])
            need[m], age[m] = LP[4][c], A.max_moves - A.leaf_moves
            first[m] = 1 + LP[5][c].to(u8)                         # 1 after the chosen move (queue known), 2 leaf
        return [*x, need, age, first]

    E = fresh(A.envs)
    ring = [torch.zeros(A.ring, 20, dtype=torch.int16, device=dev), torch.zeros(A.ring, dtype=u8, device=dev), torch.zeros(A.ring, dtype=u8, device=dev),
            torch.zeros(A.ring, 5, dtype=u8, device=dev), torch.zeros(A.ring, dtype=u8, device=dev), torch.zeros(A.ring, device=dev)]
    rp = rn = 0
    lring = [torch.zeros(1 << 19, *a.shape[1:], dtype=a.dtype, device=dev) for a in ring] + [torch.zeros(1 << 19, dtype=u8, device=dev)]        # first positions of the leaf games
    lrp = lrn = 0
    PF, PG, PV = None, 0, ""

    def load_proofs():
        """Newest exact-labels/labels-v*.npz: certified bounds of P_1..P_3 for replay states (before the move); reserved games dropped again here."""
        nonlocal PF, PV
        d = os.path.join(C.M2, "exact-labels")
        f = sorted((x for x in os.listdir(d) if x.startswith("labels-v") and x.endswith(".npz")), key=lambda x: int(x[8:-4]))
        if not f or f[-1] == PV:
            return
        q = np.load(os.path.join(d, f[-1]))
        u = (q["row"] >= 0) & ~np.isin(q["row"], np.nonzero(~keep)[0]) & clean(q["rows"])
        PV = f[-1]
        PF = {k: torch.from_numpy(q[k][u].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "win", "g0")} | {k: torch.from_numpy(q[k][u]).to(dev) for k in ("lo", "hi")}
        emit({"proofs": PV, "states": int(u.sum()), "dropped": int((~u).sum()), "upper bounds < .999": int((q["hi"][u] < .999).sum()), "proven 1": int((q["lo"][u] > .99999).sum())})

    WF, WV = None, ""

    def load_wproofs():
        """Newest exact-labels/w-labels-v*.npz: certified bounds of the net's own quantity W_1..W_3 (state before the reveal)."""
        nonlocal WF, WV
        d = os.path.join(C.M2, "exact-labels")
        f = sorted((x for x in os.listdir(d) if x.startswith("w-labels-v") and x.endswith(".npz")), key=lambda x: int(x[10:-4]))
        if not f or f[-1] == WV:
            return
        q = np.load(os.path.join(d, f[-1]))
        u = (q["row"] >= 0) & ~np.isin(q["row"], np.nonzero(~keep)[0]) & clean(q["rows"]) & np.isfinite(q["lo"]).all(1) & np.isfinite(q["hi"]).all(1)
        t = {k: torch.from_numpy(q[k][u].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "q", "bag")}
        g = t["bag"]
        for k in range(4, -1, -1):                                 # bag set before q1 from the set after q5 (a full set = just refilled)
            g = torch.where(g == 127, 0, g) | (1 << t["q"][:, k])
        assert bool((C.tail(g, t["q"]) == t["bag"]).all()), "bag of a W-form label"
        WV, WF = f[-1], {**t, "g0": g, "lo": torch.from_numpy(q["lo"][u].astype(np.float32)).to(dev), "hi": torch.from_numpy(q["hi"][u].astype(np.float32)).to(dev)}
        emit({"W proofs": WV, "states": int(u.sum()), "upper bounds < .999": int((q["hi"][u] < .999).sum()), "proven 1": int((q["lo"][u] > .99999).sum())})

    if A.wproof:
        load_wproofs()
    if A.proof:
        load_proofs()
    PR = None

    @torch.no_grad()
    def proofs():
        """Moves of the proven states on which the present net breaks a bound: [rows, hold, bag, queue, layer, target]."""
        out, broken = [], 0
        f = m6_fast.Frozen(C, ema)
        for i in torch.arange(len(PF["rows"]), device=dev).split(1024):
            r, h, w, g = PF["rows"][i], PF["hold"][i], PF["win"][i], PF["g0"][i]
            o, cr, ch, kd, ln_ = C.children(r, h, w[:, 0])
            g1 = C.bag_after(g, w[:, 0])
            v = C.child_values(ema, o, cr, ch, g1, w[:, 1:6])
            for n in range(1, 4):
                nn_ = n - (kd != 0).long()
                x = torch.where(nn_ > 0, v[torch.arange(len(o), device=dev), (nn_ - 1).clamp(min=0)], 1.0)
                hi_, lo_ = PF["hi"][i, n - 1], PF["lo"][i, n - 1]
                top = C.argbest(o, x, len(i))
                q = [torch.nonzero((x > hi_[o] + .01) & (nn_ > 0)).squeeze(1)]
                t = [hi_[o[q[0]]]]
                z = torch.nonzero((top >= 0) & (lo_ > 0)).squeeze(1)
                z = z[(x[top[z]] < lo_[z] - .01) & (nn_[top[z]] > 0)]
                q.append(top[z]); t.append(lo_[z])
                q, t = torch.cat(q), torch.cat(t)
                broken += len(q)
                out.append([cr[q], ch[q].to(u8), g1[o[q]].to(u8), w[o[q], 1:6].to(u8), nn_[q].to(u8), t])
        if WF is not None and len(WF["rows"]):
            ar_ = torch.arange(len(WF["rows"]), device=dev)
            v = C.child_values(ema, ar_, WF["rows"], WF["hold"], WF["g0"], WF["q"])
            for n in range(3):
                x, lo_, hi_ = v[:, n], WF["lo"][:, n], WF["hi"][:, n]
                q = torch.nonzero((x > hi_ + .01) | (x < lo_ - .01)).squeeze(1)
                broken += len(q)
                out.append([WF["rows"][q], WF["hold"][q].to(u8), WF["g0"][q].to(u8), WF["q"][q].to(u8), torch.full((len(q),), n + 1, dtype=u8, device=dev), torch.minimum(torch.maximum(x[q], lo_[q]), hi_[q])])
        return [torch.cat([x[i] for x in out]) for i in range(6)], broken

    st = torch.zeros(12, dtype=torch.float64, device=dev)

    def w_values(f, r, h, g, q):
        n = len(r)
        return f(r, h, g, m6_fast.queue_step(g, q)[2], torch.arange(n, dtype=torch.int32, device=dev), m6_fast.move_feats(r, h, q, 1), None, None)

    def root_values(f, p, r, h, g, q, x6):
        """Best move by the net for the six known pieces: the quantity whose mean over the reveal is m6_fast.deep_values."""
        start_, cnt, o, cr, ch, kd, ln = m6_fast.children(r, h, q[:, 0].contiguous())
        if not len(o):
            return torch.zeros(len(r), NL, device=dev)
        g1, q2 = C.bag_after(g.long(), q[:, 0].long()).to(u8), torch.cat([q[:, 1:], x6[:, None]], 1).contiguous()
        qf, mf = m6_fast.queue_step(g1, q2)[2], m6_fast.move_feats(cr, ch, q2.index_select(0, o), 1)
        kp = m6_fast.prefilter(p(cr, ch, g1, qf, o, mf, kd, ln), start_, cnt, A.topk)[0]
        return C.rowmax(o.index_select(0, kp).long(), f(cr, ch, g1, qf, o, mf, kd, ln, kp), len(r))

    @torch.no_grad()
    def segment(ix):
        nonlocal hn, hp
        r, h, g, q, need, age, fl = (x[ix].contiguous() for x in E)
        n, f, p = len(ix), m6_fast.Frozen(C, ema), m6_fast.Frozen(C, pema)
        ar, S_, tr = torch.arange(n, device=dev), [], []
        for _ in range(A.seg):
            S_.append((r, h, g, q, need, fl))
            nl = need - 1
            Mt = m6_fast.deep_values(f, p, r, h, g, q, A.topk, 1, NL)
            x6 = C.draw(C.tail(g.long(), q.long())).to(u8)
            Ut = root_values(f, p, r, h, g, q, x6)
            sq = torch.cat([q, x6[:, None]], 1).long()
            af = bags(g.long(), sq)
            r2, h2, kd, ok = torch.empty_like(r), torch.empty_like(h), torch.zeros(n, dtype=u8, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
            for i in ar.split(4096):
                b, c, _v = team.pick(r[i], h[i].long(), need[i], sq[i], af[i])
                j = b.clamp(min=0)
                ok[i] = b >= 0
                if c is not None and len(c[0]):
                    r2[i], h2[i], kd[i] = c[0][j], c[1][j].to(u8), torch.where(b >= 0, c[2][j], 0).to(u8)
            r2, h2 = torch.where(ok[:, None], r2, r), torch.where(ok, h2, h)
            g2, q2 = af[:, 0].to(u8), sq[:, 1:].to(u8).contiguous()
            n2 = need - (kd != 0).long()
            won = ok & (n2 <= 0)
            v2 = w_values(f, r2, h2, g2, q2)[ar, (n2 - 1).clamp(min=0)]
            age = age + 1
            end, cut = ~ok | won, age >= A.max_moves
            tr.append((Mt[ar, nl], Ut[ar, nl], ok, won, v2, end | cut))
            m = torch.nonzero((Mt[:, NL - 1] > .05) & (Mt[:, NL - 1] < .95)).squeeze(1)[:HM]
            at = (hp + torch.arange(len(m), device=dev)) % HM
            for a, b in zip(H, (r, h, g, q)):
                a[at] = b[m]
            hp, hn = (hp + len(m)) % HM, min(HM, hn + len(m))
            if A.leaf and _ % 4 == 0:
                note_leaves(r, h, g, q, x6, need, (Mt[ar, nl] > .03) & (Mt[ar, nl] < .97) & (fl == 0))
            st[0] += n; st[1] += len(m); st[2] += (Ut[ar, nl] - Mt[ar, nl]).sum(); st[3] += (Ut[ar, nl] - Mt[ar, nl]).square().sum(); st[4] += (~ok).sum()
            r, h, g, q, need, fl = r2, h2, g2, q2, n2, torch.zeros_like(fl)
            k = torch.nonzero(end | cut).squeeze(1)
            if len(k):
                r, h, g, q, need, age, fl = (a.index_copy(0, k, b.to(a.dtype)) for a, b in zip((r, h, g, q, need, age, fl), fresh(len(k))))
        for a, b in zip(E, (r, h, g, q, need, age, fl)):
            a[ix] = b
        L, nxt = [None] * A.seg, None
        for t in range(A.seg - 1, -1, -1):
            Mt, Ut, ok, won, v2, stop = tr[t]
            y = v2 if nxt is None else torch.where(stop, v2, nxt)
            y = torch.where(won, 1.0, torch.where(ok, y, 0.0))
            nxt = L[t] = Mt + A.lam * (y - Ut)
        L = torch.cat(L)
        st[5] += (L - torch.cat([x[0] for x in tr])).square().sum()
        fl_ = torch.cat([x[5] for x in S_])
        d_ = L - torch.cat([x[0] for x in tr])
        for w_ in (1, 2):
            z_ = fl_ == w_
            st[4 + 2 * w_] += z_.sum(); st[5 + 2 * w_] += d_[z_].sum()
        return [torch.cat([x[i] for x in S_]) for i in range(5)] + [L.clamp(-.5, 1.5), fl_]

    def validate():
        now_ = {}
        r = score(V, pl, ema, pema, KAL, A.width, now_)
        co = torch.tensor(r["coef"], device=dev)
        if A.audit:
            r["audit"] = audit(pl, ema, pema, co, A.width)
        if A.val2 and os.path.exists(A.val2):
            V2 = torch.load(A.val2, map_location=dev)
            r["second reference"] = {k: v for k, v in score(V2, pl, ema, pema, KAL, A.width).items() if k in ("shown P4", "shown P5", "J")}
        if A.audit:
            x_ = torch.stack([now_[4], now_[5]]).double().cpu()
            if s["base_err"] is None:
                s["base_err"] = x_
            jj = lambda z: ((z @ GW.T) / GW.sum(1)).clamp(min=0).sqrt().mean(0)  # noqa: E731
            j0 = s["base_err"].cpu()
            r["J change against the start"] = {"change": round((x_.mean(1).clamp(min=0).sqrt().mean() / j0.mean(1).clamp(min=0).sqrt().mean()).item() - 1, 4), "paired se": round((jj(x_) / jj(j0)).std().item(), 4)}
        b = s["best"]
        good = b is None or r["J"] < b
        act = "best" if good else ""
        if good:
            s["best"], s["bad"], s["best_min"] = r["J"], 0, (spent0 + time.time() - T0) / 60
            save(BEST, False)
        elif r["J"] > 1.02 * b:
            s["bad"] += 1
            if s["bad"] >= 2:
                c = torch.load(BEST, map_location=dev)
                for a, w in ((net, "ema"), (ema, "ema"), (prox, "proxy"), (pema, "proxy")):
                    a.load_state_dict(c[w])
                opt.__init__([*net.parameters(), *prox.parameters()], lr=A.lr, weight_decay=1e-5, fused=True)
                s["bad"], s["scale"], s["rollbacks"] = 0, s["scale"] / 2, s["rollbacks"] + 1
                act = "rollback"
        else:
            s["bad"] = 0
        emit({"val": r, "best_J": s["best"], "act": act, "rollbacks": s["rollbacks"]})

    order, debt, tl, ts, ls, mark = None, 0.0, time.time(), time.time(), torch.zeros(2, device=dev), (s["samples"], s["updates"], time.time())
    emit({"start": "resume" if old else "new", "pid": os.getpid()})
    while True:
        now = spent0 + time.time() - T0
        prog = now / 3600 / A.hours
        if prog >= 1 or time.time() - T0 > A.wall * 3600 or os.path.exists(STOP) or s["rollbacks"] >= 3 or (A.until and time.strftime("%H:%M") >= A.until):
            break
        if now / 60 >= s["val_at"]:
            validate()
            if A.no_best_min and now / 60 - s["best_min"] > A.no_best_min:
                emit({"early stop": "no new best for", "min": A.no_best_min})
                break
            s["val_at"] = now / 60 + A.val_min
            save(CK)
        if order is None or s["iters"] % len(order) == 0:
            order = torch.randperm(A.envs, device=dev).view(-1, A.group)
        t_seg = time.time()
        *x, L, fl = segment(order[s["iters"] % len(order)])
        if A.rest:
            torch.cuda.synchronize()
            time.sleep(A.rest * (time.time() - t_seg))
        s["iters"] += 1
        k = ~C.held_out(x[0]) | (x[0] == 0).all(1)
        i = (rp + torch.arange(int(k.sum()), device=dev)) % A.ring
        for a, b in zip(ring, [*x, L]):
            a[i] = b[k].to(a.dtype)
        z = torch.nonzero(k & (fl > 0)).squeeze(1)
        at = (lrp + torch.arange(len(z), device=dev)) % len(lring[0])
        for a, b in zip(lring, [*x, L, fl]):
            a[at] = b[z].to(a.dtype)
        lrp, lrn = (lrp + len(z)) % len(lring[0]), min(len(lring[0]), lrn + len(z))
        if PF is not None and (PR is None or s["iters"] % max(1, 60 * 2048 // A.group) == 0):
            load_proofs()
            if A.wproof:
                load_wproofs()
            PR, PG = proofs()
        rp, rn = (rp + len(i)) % A.ring, min(A.ring, rn + len(i))
        s["samples"] += len(i)
        debt = min(debt + len(i) * A.reuse / A.batch, 60.0)
        if rn >= min(400_000, A.ring):
            lr = A.lr * s["scale"] * min(1.0, (s["updates"] + 1) / 200) * (A.lr_end + (1 - A.lr_end) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0))))
            while debt >= 1:
                i = torch.randint(rn, (A.batch,), device=dev)
                parts, hide = [[a[i] for a in ring]], torch.rand(A.batch, device=dev) < 0.4
                n1 = int(A.leaf_batch * A.batch) if lrn > 5000 else 0
                n2 = int(.1 * A.batch) if PR is not None and len(PR[5]) > 50 else 0
                if n1:
                    c1 = torch.randint(lrn, (n1,), device=dev)
                    parts.append([a[c1] for a in lring[:6]])
                if n2:
                    c = torch.randint(len(PR[5]), (n2,), device=dev)
                    parts.append([a[c] for a in PR])
                parts[0] = [a[:A.batch - n1 - n2] for a in parts[0]]
                b, h, g, q, nl, y = (torch.cat([z[j] for z in parts]) for j in range(6))
                kind_ = torch.zeros(A.batch, dtype=torch.long, device=dev)
                if n1:
                    at = slice(A.batch - n1 - n2, A.batch - n2)
                    kind_[at] = lring[6][c1].long()
                if n2:
                    kind_[A.batch - n2:] = 3
                mix = torch.randperm(A.batch, device=dev)
                b, h, g, q, nl, y, kind_ = (a[mix] for a in (b, h, g, q, nl, y, kind_))
                h, g, q, nl = h.long(), g.long(), q.long(), nl.long() - 1
                # leaves are read with no visible piece: hide everything for most of them; proofs and chosen moves keep their queue
                vis = torch.where(hide, torch.randint(0, 5, (A.batch,), device=dev), 5)
                vis = torch.where(kind_ == 2, torch.where(torch.rand(A.batch, device=dev) < .8, 0, vis), torch.where((kind_ == 1) | (kind_ == 3), 5, vis))
                q = torch.where(torch.arange(5, device=dev) < vis[:, None], q, 7)
                j = A.batch // 2
                b, h, g, q = (torch.cat([u[:j], w]) for u, w in zip((b, h, g, q), C.mirror(b[j:], h[j:], g[j:], q[j:])))
                mf = m6_fast.move_feats(b, h, q, 1)
                with torch.no_grad():
                    t = torch.sigmoid(start(b, h, g, q, mf=mf))
                w = torch.where(kind_ > 0, .1 * A.anchor, A.anchor)[:, None].expand_as(t)     # the start net is wrong on leaves: almost no anchor
                hit = torch.arange(NL, device=dev)[None] == nl[:, None]
                t, w = torch.where(hit, y[:, None], t), torch.where(hit, 1.0, w)
                loss = [(w * F.binary_cross_entropy_with_logits(m(b, h, g, q, mf=mf), t, reduction="none")).sum(1).mean() for m in (net, prox)]
                for pg in opt.param_groups:
                    pg["lr"] = lr
                opt.zero_grad(set_to_none=True)
                (loss[0] + loss[1]).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                ls += torch.stack(loss).detach()
                s["updates"] += 1
                debt -= 1
                w = min(A.ema, (s["updates"] + 1) / (s["updates"] + 20))
                with torch.no_grad():
                    torch._foreach_lerp_([*ema.parameters(), *pema.parameters()], [*net.parameters(), *prox.parameters()], 1 - w)
        if time.time() - tl > 180:
            dt, du, v = time.time() - mark[2], max(s["updates"] - mark[1], 1), st.tolist()
            m6_fast.check()
            emit({"samples_M": round(s["samples"] / 1e6, 2), "updates": s["updates"], "samples_s": round((s["samples"] - mark[0]) / dt), "loss": [round(z / du, 4) for z in ls.tolist()],
                  "undecided": round(v[1] / v[0], 3), "luck_mean": round(v[2] / v[0], 5), "luck_sd": round((v[3] / v[0]) ** .5, 4), "label_minus_net_sd": round((v[5] / v[0]) ** .5, 4),
                  "dead": round(v[4] / v[0], 4), "leaf games": int(v[8]), "leaf label - net": round(v[9] / max(v[8], 1), 4), "chosen-move games": int(v[6]), "chosen label - net": round(v[7] / max(v[6], 1), 4), "leaf memory": lrn, "net outside proven bounds": PG, "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)})
            st.zero_(); ls.zero_()
            mark, tl = (s["samples"], s["updates"], time.time()), time.time()
        if time.time() - ts > A.save_min * 60:
            save(CK)
            ts = time.time()
    validate()
    save(CK)
    save(os.path.join(D, "final.pt"), False)
    emit({"end": "stop file" if os.path.exists(STOP) else "rollbacks" if s["rollbacks"] >= 3 else "time", "best_J": s["best"]})


def score_nets():
    """score <net.pt> ...   with fit-val-vote.pt"""
    torch.cuda.set_per_process_memory_fraction(2 / 16)
    T, K = (torch.load(os.path.join(X, f), map_location=dev) for f in ("fit-val-vote.pt", "fit-cal.pt"))
    for p in sys.argv[2:]:
        pl, ck = M.Player(p, SPEC), torch.load(p, map_location=dev)
        r = score(T, pl, pl.net, pl.prox, K)
        print("/".join(p.replace("\\", "/").split("/")[-2:]), json.dumps(r), flush=True)


if __name__ == "__main__":
    {"train": train, "val": make_val, "wins": make_wins, "cal": make_cal, "calteam": make_cal_team, "score": score_nets}[sys.argv[1]]()
