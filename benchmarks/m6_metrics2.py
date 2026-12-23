"""Retraining of the T-spin metrics net (m6_evals.py: count, attack, F_k, K, Q_1, Q_2, D_1) on the play of the net that is on screen now (run15 at 64:5, aiming at P_5;
at P_3, then P_1, where that is below .02). Design and fixed rule: docs/METRICS_RETRAIN_20261223.md, results/metrics-retrain-frozen.json. The net has the same inputs,
size and 41 outputs as before ("evals41"), so the C# net code and its speed do not change.

    m6_metrics2.py all <tag> [--hours 3]     gate, play, fit, test, judge; every finished step is kept, the same command goes on after a stop
    m6_metrics2.py gate | play | fit | test | judge <tag>     one step         m6_metrics2.py selftest <tag> --cpu      tiny run of all steps without a GPU
    m6_metrics2.py freeze                    writes the rule with the hashes of the scripts (before any game is played)
Stop: file STOP in results/m2/m6/<tag> (never kill a CUDA process).

gate   which cheap first look is as strong as the full search: games from the same positions with the same pieces.
play   frozen player only. A game gives its first T0 positions as labels and is then played on until all 41 values of the last one are settled (10 T-spins, 2 TSD/TST,
       a T drawn, 14 turns) or it is dead. So every label is the outcome of a played game: no value of a net is in it and no game is cut.
fit    BCE on the stored outcomes from two start nets (run15 with constant new outputs; the old metrics net); the one with the lower error on held-out training games is kept.
test   positions of games never used for training, 300 per height band x 32 games, and 1,000 undecided ones x 16 games, new net / old net / same games.
tie    the count shares its source with the shown P_m (m = the aim of the player: 5, 3 or 1). N = number of T-spins of this play, so P(N >= m) IS the shown P_m, and the net only
       says how N is spread below and above m:  S_n = P_m + (1 - P_m) (s_n - s_m) / (1 - s_m) for n < m,  P_m s_n / s_m for n > m   (law of total probability).
       Then S_n >= P_m for n <= m, so count >= m P_m always. Attack: every T-spin keeps its mean attack; F, K, Q move with S_1."""
import argparse
import hashlib
import json
import math
import os
import sys
import time

if "--cpu" in sys.argv:
    import m6_cpu  # noqa: F401
import numpy as np
import torch

import m6_common as C
import m6_evals as M
import m6_fast
from m6_common import dev
from m6_evals import A_, ASCALE, D_, F_, K_, NAMES, NOUT, NS, Q_

CPU = "--cpu" in sys.argv
X = os.path.join(C.M6, "exact")
RUN15, OLD = os.path.join(X, "run15-best-30min.pt"), os.path.join(C.M6, "evals1", "final.pt")
RULE_FILE = os.path.join(C.HERE, "results", "metrics-retrain-frozen.json")
u8 = torch.uint8
BANDS = ["lowest column 0-2", "3-5", "6-9", "10+"]
HOPELESS, HALF = M.HOPELESS, .005 + 1e-9

RULE = [
    "Candidate = new net (the start net with the lower error on held-out training games) with the tie to the shown P_m. Compared with the old net as on screen (clamped by P_n), both against the same fresh "
    "games of run15 at 64:5 on positions of games never used for training (dates before 2026-12-15): 4 height bands x 300 positions x 32 games, and 1,000 undecided positions x 16 games.",
    "All differences are paired by position, standard errors over games (bootstrap by replay game); squared errors have the noise of the finite number of games removed (it cancels in differences).",
    "1 COUNT better: squared error of the count lower than the old one by more than 2 SE on the undecided positions and on the bands 6-9 and 10+ together; not higher by more than 2 SE in 0-2 or 3-5; "
    "|mean error| <= .15 in every band.",
    "2 OTHERS not worse: F_7, F_14, Q_1, Q_2 and attack: squared error in the mix of real play not higher than the old one by more than 2 SE, in no band by more than 3 SE; |mean error| of the four "
    "probabilities <= .03 in every band. K and D_1 are reported only.",
    "3 NO CONTRADICTION: in the mix of real play less than .1% of positions with count < m P_m - .005, count > P_1+..+P_5 + 5 P_5 + .005, F_7, F_14 or Q_1 > P_1 + .005, Q_2 > P_2 + .005.",
    "4 SPEED: same net size and outputs; in the app the p95 of a decision may not rise by more than 1 ms (measured by whoever installs it).",
    "Without the tie only if 1 or 2 fail with it and all of 1-3 hold without it. Otherwise the old net and the hidden count stay. No second attempt on the same test games.",
    "GATE (before the training games, other positions than the test): the cheap first look 8:3 decides alone where its value is >= hi. hi = .95 or .99, the cheapest one for which on lowest columns 0-5 the 95% "
    "interval of the paired difference to the full search lies within +-.10 (count) and +-.01 (chance of 5 T-spins) in both bands; none: full search. On higher boards hi is .99 or none, by the same limits x 2.",
]


def opts():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("tag", nargs="?", default="metrics2"); ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--policy", default=RUN15); ap.add_argument("--strong", default="64:5"); ap.add_argument("--narrow", default="8:3")
    ap.add_argument("--hours", type=float, default=3.0, help="limit of the training games"); ap.add_argument("--labels", type=float, default=10.0, help="million positions, then play ends")
    ap.add_argument("--envs", type=int, default=16384); ap.add_argument("--first", type=int, default=64, help="T0: labelled positions per game"); ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--block", type=int, default=4096); ap.add_argument("--load", type=int, default=64000)
    ap.add_argument("--batch", type=int, default=4096); ap.add_argument("--reuse", type=float, default=5.0); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--ema", type=float, default=.998)
    ap.add_argument("--starts", type=int, default=300); ap.add_argument("--games", type=int, default=32); ap.add_argument("--hard", type=int, default=1000); ap.add_argument("--hard-games", type=int, default=16)
    ap.add_argument("--gate-games", type=int, default=8); ap.add_argument("--gpu-gb", type=float, default=8.0)
    return ap.parse_args()


# ------------------------------------------------ player and games ------------------------------------------------
class Player(M.Player):
    """m6_evals.Player with a gate per height: lowest column <= 5 / higher. gate = value of the narrow look from which it decides alone (None: always the full search)."""

    def __init__(self, path, A, gates):
        if CPU:                                                     # plain functions, no fused kernels
            ck = torch.load(path, map_location=dev)
            self.net, self.prox = C.load_net(path), C.Net(**ck["pcfg"]).to(dev).eval()
            self.prox.load_state_dict(ck["proxy"])
            self.top, self.fast = 32, {}
        else:
            super().__init__(path, block=A.block)
        self.narrow, self.strong, self.load, self.gates, self.full = A.narrow, A.strong, A.load, gates, A.block

    @torch.no_grad()
    def move(self, rows, hold, g0, sq):
        high, out = M.lowest_column(rows) >= 6, None
        for part, hi in zip((~high, high), self.gates):
            k = torch.nonzero(part).squeeze(1)
            if not len(k):
                continue
            if hi is None:                                          # one stage: pick_spec does not split by load, so the block does
                self.spec, self.gate, self.block = self.strong, {}, max(self.load // int(self.strong.split(":")[0]), 1)
            else:
                self.spec, self.gate, self.block = f"{self.narrow}+{self.strong}", dict(lo=-1.0, hi=hi, load=self.load), self.full
            x = super().move(rows[k], hold[k], g0[k], sq[k])
            if out is None:
                out = [torch.zeros(len(rows), *a.shape[1:], dtype=a.dtype, device=dev) for a in x]
            for a, b in zip(out, x):
                a[k] = b.to(a.dtype)
        return out


@torch.no_grad()
def play(player, rows, hold, g0, win, first, cap, seed, stop=lambda: False):
    """Plays every game until all values of its first `first` positions are settled. win [E, 5 or 6]: known pieces. Returns states [E, first], events [E, T] and the unsettled share."""
    E, T = len(rows), first + cap
    seq = C.make_sequences(g0.long(), win.long(), T + 6, seed)[0]
    st = [torch.zeros(E, first, 20, dtype=torch.int16, device=dev), torch.zeros(E, first, dtype=u8, device=dev), torch.zeros(E, first, dtype=u8, device=dev), torch.zeros(E, first, 5, dtype=u8, device=dev)]
    live = torch.zeros(E, first, dtype=torch.bool, device=dev)
    ev = {k: torch.zeros(E, T, dtype=u8, device=dev) for k in ("ok", "kind", "lines")}
    rows, hold, g = rows.clone(), hold.clone().long(), g0.clone().long()
    spins, big, seen = (torch.zeros(E, dtype=torch.long, device=dev) for _ in range(3))
    act, moves = torch.arange(E, device=dev), 0
    for t in range(T):
        if not len(act):
            break
        if stop():
            return None
        sq = seq[act, t:t + 6].long()
        if t < first:
            for a, b in zip(st, (rows[act], hold[act], g[act], sq[:, :5])):
                a[act, t] = b.to(a.dtype)
            live[act, t] = True
        ok, r2, h2, kd, ln = player.move(rows[act], hold[act], g[act], sq)
        moves += len(act)
        g[act] = C.bag_after(g[act], sq[:, 0])
        rows[act], hold[act] = r2, h2.long()
        kd = torch.where(ok, kd, 0)
        for k, x in (("ok", ok), ("kind", kd), ("lines", torch.where(ok, ln, 0))):
            ev[k][act, t] = x.to(u8)
        if t >= first - 1:                                          # outcomes from the last labelled position on
            spins[act] += kd != 0
            big[act] += kd >= 3
            seen[act] |= (sq[:, 0] == 5).long()
        done = (spins[act] >= NS) & (big[act] >= 2) & (seen[act] > 0) & (t - (first - 1) >= 13)
        act = act[ok & ~done]
    n = max(t + 1, first)
    return {"states": st, "live": live, "events": {k: v[:, :n].clone() for k, v in ev.items()}, "t": seq[:, :n] == 5, "unsettled": len(act) / E, "moves": moves}


@torch.no_grad()
def labels(G):
    """[E, first, 41] outcomes (attack divided by 6 n): m6_evals.after_move applied to the played moves from the end of the game back to every position."""
    ev, first = G["events"], G["live"].shape[1]
    E, T = ev["ok"].shape
    y, out = torch.zeros(E, NOUT, device=dev), torch.zeros(E, first, NOUT, device=dev)
    for t in range(T - 1, -1, -1):
        y = M.after_move(y, ev["kind"][:, t], ev["lines"][:, t], G["t"][:, t]) * ev["ok"][:, t, None]
        if t < first:
            out[:, t] = y
    return out


def label_by_definition(ok, kind, lines, is_t):
    """Outcome of one position written out from the definitions, as a check of labels(); lists from that position on."""
    y, n, big, seen = np.zeros(NOUT), 0, 0, False
    for t in range(len(ok)):
        if not ok[t]:
            break
        k = int(kind[t])
        if is_t[t] and not seen:
            seen = True
            y[D_] = k != 0
        if k:
            if n == 0:
                y[K_ + k - 1] = 1
                y[F_ + t:F_ + 14] = 1
            if n < 10:
                y[n] = 1
                y[A_ + n:A_ + 10] += {1: float(lines[t] == 2), 2: 2., 3: 4., 4: 6.}[k]
            if k >= 3 and big < 2:
                y[Q_ + big] = 1
                big += 1
            n += 1
    y[A_:A_ + 10] /= 6.0 * np.arange(1, 11)
    return y


# ------------------------------------------------ positions ------------------------------------------------
def replay_games():
    """Replay game number of every row of real.npz, train and test (rebuilt in memory; the numbers are not stored)."""
    P, ids, g, ok_rows = {c: i for i, c in enumerate("ijlostz")}, {}, [], []
    for line in open(os.path.join(C.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n = ids.setdefault(e["id"], len(ids))
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(v < 0 or v >= 1023 for v in r) or len(e["next"]) < 5:
            continue
        b, ok = sum(1 << P[c] for c in e["bag_rem"]) | (1 << P[e["cur"]]), True
        for c in [e["cur"], *e["next"][:5]]:
            ok &= bool(b >> P[c] & 1)
            b = (b & ~(1 << P[c])) or 127
        g.append(n)
        ok_rows.append(ok)
    g, ok = np.array(g), np.array(ok_rows)
    test = np.isin(g, np.random.default_rng(1).permutation(len(ids))[:max(len(ids) // 8, 1)])
    return g[~test & ok], g[test & ok]


def train_states():
    """Training rows without the games of the validation and acceptance samples and of the truth audit."""
    R = M.real_states("train")
    keep = np.ones(len(R["rows"]), bool)
    for f, k in ((os.path.join(X, "fit-split.npz"), "held_games_rows"), (os.path.join(C.M2, "acceptance-final", "final-games-real-npz-train-rows.npz"), "rows"), (os.path.join(X, "audit-games-rows.npz"), "rows")):
        keep[np.load(f)[k]] = False                                 # (stops with an error when a list is missing, on purpose)
    k = torch.from_numpy(keep).to(dev)
    return {a: b[k] for a, b in R.items()}


def test_states(n, part):
    """n positions per height band from the games of the test split. part 0: test, part 1: gate (other positions)."""
    R = M.real_states("test")
    game = replay_games()[1]
    assert len(game) == len(R["rows"])
    band = torch.bucketize(M.lowest_column(R["rows"]), torch.tensor([3, 6, 10], device=dev), right=True)
    gen = torch.Generator(device=dev).manual_seed(2612)
    s = []
    for b in range(4):
        i = torch.nonzero(band == b).squeeze(1)
        s.append(i[torch.randperm(len(i), device=dev, generator=gen)[part * n:(part + 1) * n]])
    s = torch.cat(s)
    return {k: v[s] for k, v in R.items()} | {"band": band[s], "game": torch.from_numpy(game).to(dev)[s]}, [(band == b).float().mean().item() for b in range(4)]


class Run:
    def __init__(self, A):
        self.A, self.D, self.t0 = A, os.path.join(C.M6, A.tag), time.time()
        os.makedirs(self.D, exist_ok=True)

    def p(self, *x):
        return os.path.join(self.D, *x)

    def emit(self, r):
        r = {"min": round((time.time() - self.t0) / 60, 1), **r}
        with open(self.p("log.jsonl"), "a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)

    def stop(self):
        return os.path.exists(self.p("STOP"))

    def save(self, x, name):
        torch.save(x, self.p(name + ".tmp"))
        os.replace(self.p(name + ".tmp"), self.p(name))

    def gates(self):
        return tuple(json.load(open(self.p("gate.json")))["use"])


# ------------------------------------------------ steps ------------------------------------------------
def gate(R):
    A = R.A
    S, _ = test_states(A.starts, 1)
    G = A.gate_games
    ep = torch.arange(len(S["rows"]), device=dev).repeat_interleave(G)
    out, res = {}, {"games": len(ep), "limits": "95% interval of the paired difference: lowest column 0-5 count .10, S5 .01; higher x 2", "variants": {}}
    for name, g in (("full", (None, None)), ("0.99", (.99, .99)), ("0.95", (.95, .95))):
        t, pl = time.time(), Player(A.policy, A, g)
        x = play(pl, S["rows"][ep], S["hold"][ep], S["g0"][ep], S["win"][ep], 1, A.cap, 777, R.stop)
        if x is None:
            return False
        y = labels(x)[:, 0].view(len(S["rows"]), G, NOUT)
        out[name] = torch.stack([y[..., :10].sum(2).mean(1), y[..., 4].mean(1)], 1)
        res["variants"][name] = {"moves": x["moves"], "seconds": round(time.time() - t, 1), "moves_per_s": round(x["moves"] / (time.time() - t)),
                                 "count, S5 by band": [[round(v, 4) for v in out[name][S["band"] == b].mean(0).tolist()] for b in range(4)]}
    ok = {}
    for name in ("0.99", "0.95"):
        d, ok[name], rows = out[name] - out["full"], [], []
        for b in range(4):
            z = d[S["band"] == b]
            m, se = z.mean(0), z.std(0) / max(len(z), 1) ** .5
            lim = torch.tensor([.10, .01], device=dev) * (1 if b < 2 else 2)
            ok[name].append(bool(((m.abs() + 1.96 * se) <= lim).all()))
            rows.append([[round(v, 4) for v in m.tolist()], [round(v, 4) for v in se.tolist()], ok[name][-1]])
        res["variants"][name]["minus full by band: (count, S5), se, within the limits"] = rows
    low = .95 if all(ok["0.95"][:2]) else .99 if all(ok["0.99"][:2]) else None
    res["use"] = [low, .99 if all(ok["0.99"][2:]) else None]
    json.dump(res, open(R.p("gate.json"), "w"), indent=1)
    R.emit({"gate": res["use"], **{k: v["moves_per_s"] for k, v in res["variants"].items()}})
    return True


def make_starts(Z, height, n, gen):
    """As in m6_evals: replay positions with their own hold and queue, 40% drawn from lowest column >= 6; 15% of all lifted by garbage."""
    ri = lambda hi, *s: torch.randint(0, hi, s, device=dev, generator=gen)  # noqa: E731
    high = torch.nonzero(height >= 6).squeeze(1)
    i = torch.where(torch.rand(n, device=dev, generator=gen) < .4, high[ri(len(high), n)], ri(len(height), n))
    b = Z["rows"][i].int()
    lift = torch.where(torch.rand(n, device=dev, generator=gen) < .15, 1 + ri(8, n), 0)
    hole = ri(10, n, 1).expand(-1, 20)
    src = torch.arange(20, device=dev) - lift[:, None]
    b = torch.where(src < 0, 1023 & ~(1 << hole), b.gather(1, src.clamp(min=0)))
    return b.short(), Z["hold"][i], Z["g0"][i], Z["win"][i, :5]


def games(R):
    A = R.A
    Z = train_states()
    height, pl = M.lowest_column(Z["rows"]), Player(A.policy, A, R.gates())
    meta = json.load(open(R.p("play.json"))) if os.path.exists(R.p("play.json")) else {"labels": 0, "moves": 0, "seconds": 0.0, "shards": []}
    host = lambda v: v.cpu() if torch.is_tensor(v) else [a.cpu() for a in v] if isinstance(v, list) else {a: b.cpu() for a, b in v.items()} if isinstance(v, dict) else v  # noqa: E731
    while meta["labels"] < A.labels * 1e6 and meta["seconds"] < A.hours * 3600:
        t, n = time.time(), len(meta["shards"])
        gen = torch.Generator(device=dev).manual_seed(31_000 + n)
        x = play(pl, *make_starts(Z, height, A.envs, gen), A.first, A.cap, 52_000 + n, R.stop)
        if x is None:
            return False
        if not CPU:
            m6_fast.check()
        R.save({k: host(v) for k, v in x.items()} | {"game": n * A.envs + torch.arange(A.envs)}, f"games-{n:03d}.pt")
        k = int(x["live"].sum())
        meta = {"labels": meta["labels"] + k, "moves": meta["moves"] + x["moves"], "seconds": meta["seconds"] + time.time() - t, "shards": meta["shards"] + [k]}
        json.dump(meta, open(R.p("play.json"), "w"))
        y = labels(x)[x["live"]].mean(0)
        R.emit({"shard": n, "labels_M": round(meta["labels"] / 1e6, 3), "moves_per_s": round(x["moves"] / (time.time() - t)), "labels_per_s": round(k / (time.time() - t)), "unsettled": round(x["unsettled"], 5),
                "mean": {a: round(b, 3) for a, b in zip(NAMES, y.tolist()) if a in ("S1", "S5", "S10", "A10", "F7", "Q1", "D1")}, "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)})
    return True


def start_net(kind):
    ck = torch.load(RUN15 if kind == "run15" else OLD, map_location=dev)
    net = M.EvalNet(ck["cfg"]).to(dev)
    if kind == "run15":
        net.warm(ck["ema"])
    else:
        net.load_state_dict(ck["ema"])
    return net, ck["cfg"]


def fit(R):
    A = R.A
    if not CPU:
        Player(A.policy, A, (None, None))                           # installs the fused move features
    X_, Y, val = [[], [], [], []], [], []
    for n in range(len(json.load(open(R.p("play.json")))["shards"])):
        x = torch.load(R.p(f"games-{n:03d}.pt"), map_location=dev)
        k = x["live"]
        b0 = x["states"][0][k]
        tr = ~C.held_out(b0) | (b0 == 0).all(1)
        v = (x["game"] % 20 == 0)[:, None].expand_as(k)[k]           # 5% of the games: choice of the start net and of the best moment
        for a, b in zip(X_, x["states"]):
            a.append(b[k][tr | v])
        Y.append(labels(x)[k][tr | v].half())
        val.append(v[tr | v])
    X_, Y, val = [torch.cat(a) for a in X_], torch.cat(Y), torch.cat(val)
    ti, vi = torch.nonzero(~val).squeeze(1), torch.nonzero(val).squeeze(1)
    vi = vi[torch.randperm(len(vi), device=dev, generator=torch.Generator(device=dev).manual_seed(1))[:200_000]]
    total = max(int(len(ti) * A.reuse / A.batch), 10)
    marks = {round(total * j / 10) for j in range(11)}

    def loss_of(net, i):
        lp, lq = M.decode_log(net(X_[0][i], X_[1][i].long(), X_[2][i].long(), X_[3][i].long()))
        t = Y[i].float()
        return -(t * lp + (1 - t) * lq).mean(0)

    res = {}
    for kind in ("run15", "old"):
        f = f"net-{kind}.pt"
        if os.path.exists(R.p(f)):
            res[kind] = torch.load(R.p(f), map_location="cpu")["val"]
            continue
        torch.manual_seed(7)
        net, cfg = start_net(kind)
        ema = M.EvalNet(cfg).to(dev).eval().requires_grad_(False)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=1e-5)
        best, run, seen, t = None, 0.0, 0, time.time()
        for u in range(total + 1):
            if u in marks:
                with torch.no_grad():
                    v = sum(loss_of(ema, j) * len(j) for j in vi.split(8192)) / len(vi)
                v0 = v.sum().item()
                good = u > 0 and (best is None or v0 < best)
                if good:
                    best = v0
                    R.save({"kind": "evals41", "cfg": cfg, "outputs": NAMES, "ema": ema.state_dict(), "policy": os.path.basename(A.policy), "spec": f"{A.narrow}+{A.strong}", "gates": R.gates(), "start": kind,
                            "updates": u, "samples": len(ti), "val": v0}, f + ".part")
                R.emit({"fit": kind, "update": u, "of": total, "train_loss": round(float(run) / max(seen, 1), 4), "val_loss": round(v0, 5), "best": good, "updates_per_s": round(u / (time.time() - t), 1)})
                run, seen = 0.0, 0
            if R.stop():
                return False
            if u == total:
                break
            i = ti[torch.randint(len(ti), (A.batch,), device=dev)]
            j = A.batch // 2
            b, h, g, q = X_[0][i], X_[1][i].long(), X_[2][i].long(), X_[3][i].long()
            b, h, g, q = (torch.cat([a[:j], c]) for a, c in zip((b, h, g, q), C.mirror(b[j:], h[j:], g[j:], q[j:])))
            lp, lq = M.decode_log(net(b, h, g, q))
            y = Y[i].float()
            ls = -(y * lp + (1 - y) * lq).mean(0).sum()
            for pg in opt.param_groups:
                pg["lr"] = A.lr * min(1.0, (u + 1) / 300) * (.03 + .97 * .5 * (1 + math.cos(math.pi * u / total)))
            opt.zero_grad(set_to_none=True)
            ls.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            run, seen = run + ls.detach(), seen + 1
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - min(A.ema, (u + 1) / (u + 20)))
        os.replace(R.p(f + ".part"), R.p(f))
        res[kind] = best
    use = min(res, key=res.get)
    R.save(torch.load(R.p(f"net-{use}.pt"), map_location="cpu"), "final.pt")
    R.emit({"start nets, error on held-out training games": {k: round(v, 5) for k, v in res.items()}, "use": use})
    return True


# ------------------------------------------------ shown values ------------------------------------------------
def aim(P):
    """Index m - 1 of the aim of the player: 5, 3 or 1."""
    return torch.where(P[:, 4] >= HOPELESS, 4, torch.where(P[:, 2] >= HOPELESS, 2, 0))


def tie(v, P):
    """v [N, 41] move values (attack in lines), P [N, 5] shown P_1..P_5 (not rising). See the head of the file."""
    v, P = v.double(), P.double()
    s, m = v[:, :NS], aim(P)[:, None]
    p, sm = P.gather(1, m), s.gather(1, m)
    n = torch.arange(NS, device=v.device)[None]
    below = p + (1 - p) * ((s - sm) / (1 - sm).clamp(min=1e-12)).clamp(0, 1)
    above = p * (s / sm.clamp(min=1e-12)).clamp(0, 1)
    t = torch.where(n < m, below, torch.where(n == m, p, above))
    t = torch.cat([torch.minimum(t[:, :5], P), torch.minimum(t[:, 5:], P[:, 4:])], 1)
    each = (torch.diff(v[:, A_:A_ + 10], dim=1, prepend=torch.zeros(len(v), 1, dtype=v.dtype, device=v.device)) / s.clamp(min=1e-12)).clamp(0, 6)      # mean attack of the n-th T-spin
    out = v.clone()
    out[:, :NS], out[:, A_:A_ + 10] = t, torch.cumsum(t * each, 1)
    out[:, K_:D_] = v[:, K_:D_] * (t[:, :1] / s[:, :1].clamp(min=1e-12))
    return out


def clamp(v, P):
    """ContinuationMetrics.Fit: consistent with the shown P_n and with itself (without the clamps on D_1)."""
    v, P = v.double().clone(), P.double()
    s = torch.minimum(v[:, :NS], P[:, [0, 1, 2, 3, 4, 4, 4, 4, 4, 4]])
    one, two = s[:, 0], s[:, 1]
    kinds = v[:, K_:K_ + 4] * (one / v[:, K_:K_ + 4].sum(1).clamp(min=1e-300)).clamp(max=1)[:, None]
    full = kinds[:, 2] + kinds[:, 3]
    big = torch.minimum(torch.maximum(v[:, Q_], full), torch.minimum(one, full + two))
    most = torch.cat([(kinds * torch.tensor([1., 2., 4., 6.], dtype=v.dtype, device=v.device)).sum(1, keepdim=True), 6 * s[:, 1:]], 1).cumsum(1)
    v[:, F_:F_ + 14] = torch.minimum(v[:, F_:F_ + 14], one[:, None])
    v[:, Q_ + 1] = torch.minimum(v[:, Q_ + 1], torch.minimum(two, big))
    v[:, :NS], v[:, K_:K_ + 4], v[:, Q_], v[:, A_:A_ + 10] = s, kinds, big, torch.minimum(v[:, A_:A_ + 10], most)
    return v


def contradictions(v, P):
    """[N] bool per kind, on the numbers before rounding (tolerance .005)."""
    v, P = v.double(), P.double()
    c, m = v[:, :NS].sum(1), aim(P)
    return {"count < m P_m": c < (m + 1) * P.gather(1, m[:, None]).squeeze(1) - HALF, "count > sum P + 5 P_5": c > P.sum(1) + 5 * P[:, 4] + HALF, "F_7 > P_1": v[:, F_ + 6] > P[:, 0] + HALF,
            "F_14 > P_1": v[:, F_ + 13] > P[:, 0] + HALF, "Q_1 > P_1": v[:, Q_] > P[:, 0] + HALF, "Q_2 > P_2": v[:, Q_ + 1] > P[:, 1] + HALF}


@torch.no_grad()
def shown_p(pl, S):
    """P_1..P_5 as the app shows them (search + mix of app-model/reliability.json, wider last step where it is used), without the proof bounds."""
    J = json.load(open(os.path.join(C.M2, "app-model", "reliability.json")))["shownValue"]
    clip, W, depth = J["clip"], J["wide"], 1 if CPU else J["depth"]
    lg = lambda x: torch.logit(x.double().clamp(clip, 1 - clip))  # noqa: E731
    r, h, g, w = S["rows"], S["hold"].long(), S["g0"].long(), S["win"].long()
    af, a = [], g
    for k in range(6):
        a = C.bag_after(a, w[:, k])
        af.append(a)
    af = torch.stack(af, 1)

    def values(width, coef, idx):
        out = torch.zeros(len(idx), 5, dtype=torch.float64, device=dev)
        for n in range(1, 6):
            for c in torch.arange(len(idx), device=dev).split(256):
                i = idx[c]
                b, ch, v = C.pick_spec(pl.net, r[i], h[i], torch.full((len(i),), n, device=dev), w[i], af[i], f"{width}:{depth}", inner=pl.prox)
                if ch is None or not len(ch[0]):
                    continue
                j = b.clamp(min=0)
                q = C.child_values(pl.net, torch.arange(len(i), device=dev), ch[0][j], ch[1][j].long(), af[i][:, 0], w[i][:, 1:6])
                q = torch.where(ch[2][j] != 0, q[:, n - 2] if n > 1 else torch.ones(len(i), device=dev), q[:, n - 1]) * (b >= 0)
                k = coef[n - 1]
                out[c, n - 1] = torch.where(v > clip, torch.sigmoid(k[0] + k[1] * lg(v) + k[2] * lg(q)), 0.0)
        return out

    P = values(1 if CPU else J["beam"], J["coefficients"], torch.arange(len(r), device=dev))
    k = torch.nonzero((M.lowest_column(r) >= W["least_height"]) & ((P > W["low"]) & (P < W["high"])).any(1)).squeeze(1)
    if len(k):
        P[k] = values(2 if CPU else W["beam"], W["coefficients"], k)
    return torch.cummin(P, 1).values


def test(R):
    A = R.A
    pl = Player(A.policy, A, R.gates())
    S, share = test_states(A.starts, 0)
    V = torch.load(os.path.join(X, "fit-val-run15.pt"), map_location=dev)
    hard = {k: V[k][:A.hard] for k in ("rows", "hold", "g0", "win")}
    hard |= {"band": torch.bucketize(M.lowest_column(hard["rows"]), torch.tensor([3, 6, 10], device=dev), right=True),
             "game": torch.from_numpy(replay_games()[0][np.load(os.path.join(X, "fit-split.npz"))["val_rows"]][:A.hard]).to(dev)}
    out = {"share": share}
    for name, S_, G, seed in (("bands", S, A.games, 90_101), ("undecided", hard, A.hard_games, 90_102)):
        ep = torch.arange(len(S_["rows"]), device=dev).repeat_interleave(G)
        ys, uns, mv, t = [], 0.0, 0, time.time()
        for j, i in enumerate(ep.split(A.envs)):
            x = play(pl, S_["rows"][i], S_["hold"][i], S_["g0"][i], S_["win"][i], 1, A.cap, seed + 100 * j, R.stop)
            if x is None:
                return False
            ys.append(labels(x)[:, 0])
            uns += x["unsettled"] * len(i)
            mv += x["moves"]
        y = torch.cat(ys).view(len(S_["rows"]), G, NOUT)
        y[..., A_:A_ + 10] *= ASCALE
        seconds = time.time() - t
        r, h, g, w = S_["rows"], S_["hold"].long(), S_["g0"].long(), S_["win"].long()
        ok, r2, h2, kd, ln = pl.move(r, h, g, w)
        d = {"y": y.cpu(), "P": shown_p(pl, S_).cpu(), "band": S_["band"].cpu(), "game": S_["game"].cpu(), "unsettled": uns / len(ep)}
        for k, f in (("new", R.p("final.pt")), ("old", OLD)):
            ck = torch.load(f, map_location=dev)
            net = M.EvalNet(ck["cfg"]).to(dev).eval()
            net.load_state_dict(ck["ema"])
            v = M.after_move(net.values(r2, h2.long(), C.bag_after(g, w[:, 0]), w[:, 1:]), kd, ln, w[:, 0] == 5) * ok[:, None]
            v[:, A_:A_ + 10] *= ASCALE
            d[k] = v.cpu()
        out[name] = d
        R.emit({"test": name, "positions": len(y), "games": len(ep), "moves_per_s": round(mv / seconds), "unsettled": round(d["unsettled"], 5)})
    R.save(out, "test.pt")
    return True


COLS = {"count": lambda v: v[..., :NS].sum(-1), "attack": lambda v: v[..., A_ + 9], "F_7": lambda v: v[..., F_ + 6], "F_14": lambda v: v[..., F_ + 13], "Q_1": lambda v: v[..., Q_], "Q_2": lambda v: v[..., Q_ + 1],
        "D_1": lambda v: v[..., D_], "K mini": lambda v: v[..., K_], "K single": lambda v: v[..., K_ + 1], "K double": lambda v: v[..., K_ + 2], "K triple": lambda v: v[..., K_ + 3], "S_5": lambda v: v[..., 4]}


def judge(R):
    T = torch.load(R.p("test.pt"), map_location="cpu")
    share = T["share"]
    res = {"rule": RULE, "band share in real play": share, "variants": {}}
    stat, contra = {}, {}
    for name in ("bands", "undecided"):
        d = T[name]
        game = torch.unique(d["game"], return_inverse=True)[1]
        NG, gen = int(game.max()) + 1, torch.Generator().manual_seed(9)
        B = torch.stack([torch.bincount(torch.randint(NG, (NG,), generator=gen), minlength=NG)[game].double() for _ in range(2000)])
        y = d["y"].double()
        val = {"new, tied": clamp(tie(d["new"], d["P"]), d["P"]), "new, not tied": clamp(d["new"], d["P"]), "old": clamp(d["old"], d["P"]), "old, tied": clamp(tie(d["old"], d["P"]), d["P"])}

        def mean(e, w):                                             # weighted mean and its bootstrap SE over games
            b = (B * w) @ e / (B @ w).clamp(min=1e-12)
            return (e * w).sum().item() / max(w.sum().item(), 1e-12), b.std().item()

        if name == "bands":
            real = torch.zeros(len(y), dtype=torch.float64)
            for i in range(4):
                k = d["band"] == i
                real[k] = share[i] / max(int(k.sum()), 1)
            weights = {b: (d["band"] == i).double() for i, b in enumerate(BANDS)} | {"6 and higher": (d["band"] >= 2).double(), "real play": real}
        else:
            weights = {"undecided": torch.ones(len(y), dtype=torch.float64)}
        whole = list(weights)[-1]
        for v, x in val.items():
            q = res["variants"].setdefault(v, {})
            for c, f in COLS.items():
                m, noise = f(y).mean(1), f(y).var(1) / y.shape[1]
                e, e0 = f(x) - m, f(val["old"]) - m
                for g, w in weights.items():
                    me, se = mean(e, w)
                    dm, ds = mean(e.square() - e0.square(), w)
                    stat[v, c, g] = (me, dm, ds)
                    q.setdefault(c, {})[g] = {"shown": round(mean(f(x), w)[0], 4), "played": round(mean(m, w)[0], 4), "mean error": round(me, 4), "se": round(se, 4),
                                              "rmse without game noise": round(max(mean(e.square() - noise, w)[0], 0) ** .5, 4), "squared error minus old": round(dm, 5), "paired se": round(ds, 5)}
            z = contradictions(x, d["P"])
            q[f"contradictions %, {whole}"] = {k: round(100 * mean(a.double(), weights[whole])[0], 3) for k, a in z.items()}
            contra[v, whole] = mean(torch.stack(list(z.values())).any(0).double(), weights[whole])[0]

    def verdict(v):
        four = ("F_7", "F_14", "Q_1", "Q_2")
        better = lambda c, g: stat[v, c, g][1] < -2 * stat[v, c, g][2]  # noqa: E731
        fine = lambda c, g, k: stat[v, c, g][1] <= k * stat[v, c, g][2]  # noqa: E731
        return {"1a count better on undecided": better("count", "undecided"), "1b count better on 6 and higher": better("count", "6 and higher"),
                "1c count not worse on 0-5": all(fine("count", b, 2) for b in BANDS[:2]), "1d mean error of the count <= .15": all(abs(stat[v, "count", b][0]) <= .15 for b in BANDS),
                "2a others not worse in real play": all(fine(c, "real play", 2) for c in (*four, "attack")), "2b others not worse in any band (3 SE)": all(fine(c, b, 3) for c in (*four, "attack") for b in BANDS),
                "2c mean error of the probabilities <= .03": all(abs(stat[v, c, b][0]) <= .03 for c in four for b in BANDS), "3 contradictions < .1%": contra[v, "real play"] < .001}

    res["checks"] = {v: verdict(v) for v in ("new, tied", "new, not tied")}
    res["any contradiction, share"] = {f"{v} | {g}": round(x, 5) for (v, g), x in contra.items()}
    res["adopt"] = next((v for v in ("new, tied", "new, not tied") if all(res["checks"][v].values())), "none: old net, count hidden")
    res["not checked here"] = "4 SPEED in the app; proof bounds on P_n"
    json.dump(res, open(R.p("result.json"), "w"), indent=1)
    R.emit({"adopt": res["adopt"], "failed": {v: [k for k, x in c.items() if not x] for v, c in res["checks"].items()}})
    return True


# ------------------------------------------------ rule, self test, start ------------------------------------------------
def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


FILES = ["m6_metrics2.py", "m6_evals.py", "m6_common.py", "m6_fast.py"]
STEPS = {"gate": (gate, "gate.json"), "play": (games, None), "fit": (fit, "final.pt"), "test": (test, "test.pt"), "judge": (judge, "result.json")}


def freeze():
    if os.path.exists(RULE_FILE) and "--again" not in sys.argv:
        sys.exit("the rule is frozen already")
    json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE,
               "sha256": {f: sha(os.path.join(C.HERE, f)) for f in FILES} | {"run15-best-30min.pt": sha(RUN15), "evals1/final.pt": sha(OLD)}}, open(RULE_FILE, "w", newline="\n"), indent=1)
    print("written", os.path.relpath(RULE_FILE, C.ROOT))


def selftest(A):
    """Tiny run of every step with the true rules and nets, plus checks of the labels and of the tie."""
    g = np.random.default_rng(0)                                    # random event lists with many T-spins, so every branch of the labels is used
    E, T = 400, 40
    kind = np.where(g.random((E, T)) < .4, g.integers(1, 5, (E, T)), 0)
    ok = np.cumprod(g.random((E, T)) < .97, 1)
    lines = np.where(kind == 1, g.integers(1, 3, (E, T)), kind - 1).clip(0)
    G = {"live": torch.ones(E, 5, dtype=torch.bool), "t": torch.from_numpy(g.random((E, T)) < .2), "events": {k: torch.from_numpy(v * ok).to(u8) for k, v in (("ok", ok), ("kind", kind), ("lines", lines))}}
    slow = lambda G, e, t: label_by_definition(*(G["events"][k][e, t:].tolist() for k in ("ok", "kind", "lines")), G["t"][e, t:].tolist())  # noqa: E731
    y = labels(G)
    d = max(np.abs(slow(G, e, t) - y[e, t].numpy()).max() for e in range(E) for t in range(5))
    print("labels against the definitions, random games, 2,000 positions: largest difference", d)
    assert d < 1e-6
    N = 200_000                                                     # tie: random net outputs and random shown P
    torch.manual_seed(0)
    v = M.decode_log(3 * torch.randn(N, NOUT))[0].exp()
    v[:, A_:A_ + 10] *= ASCALE
    P = torch.rand(N, 5).double().pow(torch.tensor([.2, .5, 1., 2., 4.])[torch.randint(5, (N, 1))]).sort(1, descending=True).values
    P[: N // 10], P[N // 10: N // 5, 3:], P[N // 5: N // 4] = 0, 0, 1
    for nm, x in (("tied", clamp(tie(v, P), P)), ("not tied", clamp(v, P))):
        c, s = contradictions(x, P), x[:, :NS]
        print(nm, {k: int(z.sum()) for k, z in c.items()}, "| S rises:", int((s.diff(dim=1) > 1e-9).any(1).sum()), "| not finite:", int((~x.isfinite()).any(1).sum()))
        if nm == "tied":
            assert not any(z.any() for z in c.values()) and not (s.diff(dim=1) > 1e-9).any() and x.isfinite().all()
    Q = v[:, :5].double()                                           # when the shown P is the net's own S, the tie must change nothing
    same = (tie(v, Q) - v.double())[:, :NS].abs().max().item()
    print("tie with the net's own S as P: largest change of S", same)
    assert same < 1e-5

    A.strong, A.narrow, A.envs, A.first, A.cap, A.labels, A.batch, A.reuse, A.starts, A.games, A.hard, A.hard_games, A.gate_games = "2:1", "1:1", 24, 2, 4, 6e-5, 16, 2.0, 2, 2, 3, 2, 1
    R = Run(A)
    for k, (f, _) in STEPS.items():
        t = time.time()
        assert f(R), k
        print("STEP", k, "ok", round(time.time() - t, 1), "s", flush=True)
    n = bad = spins = 0
    for s in range(len(json.load(open(R.p("play.json")))["shards"])):
        G = torch.load(R.p(f"games-{s:03d}.pt"))
        y = labels(G)
        spins += int((G["events"]["kind"] != 0).sum())
        for e, t in torch.nonzero(G["live"]).tolist():
            bad += bool(np.abs(slow(G, e, t) - y[e, t].numpy()).max() > 1e-6)
            n += 1
    print("labels against the definitions, played games:", n, "positions,", spins, "T-spins, different:", bad)
    assert not bad
    print("SELFTEST OK")


def main():
    if "--again" in sys.argv or sys.argv[1:2] == ["freeze"]:
        return freeze()
    A = opts()
    torch.cuda.set_per_process_memory_fraction(A.gpu_gb / 16)
    if not CPU:
        torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    if A.mode == "selftest":
        return selftest(A)
    if CPU:
        sys.exit("--cpu is for selftest only")
    fz = json.load(open(RULE_FILE))["sha256"]                        # the rule must exist before the first game, and the scripts and nets must be the frozen ones
    if any(fz[f] != sha(os.path.join(C.HERE, f)) for f in FILES) or fz["run15-best-30min.pt"] != sha(A.policy) or fz["evals1/final.pt"] != sha(OLD):
        sys.exit("a script or net differs from results/metrics-retrain-frozen.json")
    R = Run(A)
    if R.stop():
        sys.exit("STOP file is there: remove it first")
    json.dump({k: (os.path.basename(v) if k == "policy" else v) for k, v in vars(A).items()}, open(R.p("config.json"), "w"), indent=1)
    for k in (STEPS if A.mode == "all" else [A.mode]):
        f, done = STEPS[k]
        if A.mode == "all" and (os.path.exists(R.p(done)) if done else os.path.exists(R.p("final.pt"))):
            continue
        R.emit({"step": k})
        if not f(R):
            R.emit({"end": "stop file", "step": k})
            return
    R.emit({"end": "done"})


if __name__ == "__main__":
    main()
