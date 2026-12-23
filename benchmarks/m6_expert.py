"""Training pilot: can plain 64:5 search learn what player B (m6_refine_player2.py) finds by playing on? Design: docs/EXPERT_ITERATION_20261224.md, docs/EXPERT_PILOT_20261224.md.

    m6_expert.py rule                     writes the rule (results/expert-pilot-20261224.json); committed before any start
    m6_expert.py smoke                    GPU, a few minutes, first step of a start: one small round with checks of the data, nothing is kept
    m6_expert.py run [--gpu-gb 2.8]       rounds of: games of B by the FROZEN run15 net -> updates -> strength check; goes on after a stop
    m6_expert.py confirm                  once, after run has ended: best checkpoint against run15 on the confirmation positions and the exact values
    m6_expert.py cputest --cpu            losses, labels and training steps with the real nets without a GPU
STOP file in results/m2/m6/expert. Never kill it.

Why the runs before stalled, and what is different here
  run15-17 learned the results of a player that was no stronger than their own search, from a few thousand positions again and again, and were judged by the error of the shown value, which is mostly
  missing depth. Here the player is stronger where it matters, positions are used REUSE times on average, and the judge is the strength of the plain search.
Where a lesson about two sibling moves has to land
  The 64:5 search does not compare the boards after the two moves. It compares the best LEAVES five plies later: boards whose NEXT pieces are all unknown to the net. A loss on the boards after the
  moves (all five NEXT visible) reaches the choice only by luck. So for every candidate of a decision the best TOPL leaves that run15's search found behind it are stored, and the loss acts on
      s_k = max over these leaves of the net's value            (what the search would say about candidate k)
      loss = Huber((logit s_i - logit s_j) - (logit m_i - logit m_j))        for all pairs of candidates, m = refined mean
  This is a loss on DIFFERENCES: it says nothing about the level. Two separate value losses mostly teach the common part, which is large, and may leave the order as it is. The small net gets the same
  loss, because it decides which leaves the large net sees at all. The same difference loss is applied to the boards after the moves (they feed the shown value).
  Known weakness: other leaves than the stored ones can take the maximum once these are lowered. The order measured on NEW decisions, before they are trained on, cannot show that; the strength can.
Targets
  1 results of finished games of B, luck of the pieces subtracted (unbiased for B's rate), only the layer the player aims at
  2 refined means on the boards after the candidate moves, weight SIB. They are values of play that goes on by plain search, so lower than B's: shifted by one number (logit) fitted on the played
    candidates against target 1 of the same round, so that both targets do not pull the level in two directions
  3 the difference losses above; their gradient is scaled to DIFF x the length of the gradient of all value losses, separately for each net. (With a fixed weight of .25 they changed nothing in the
    test without a GPU: the value losses took the whole step.)     4 certified bounds of P_1..P_3 (20% of a batch)     other layers: the start net's values, weight ANCHOR
Everything that makes targets - B, its refined means, the luck terms, the leaves - uses run15-best-30min.pt, never the net in training."""
import collections
import copy
import functools
import itertools
import json
import os
import sys
import time

CPU = "--cpu" in sys.argv
if CPU:
    import m6_cpu  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

import m6_common as C
import m6_fast
from m6_common import NL, dev

HERE = os.path.dirname(os.path.abspath(__file__))
D, OUT = os.path.join(C.M6, "expert"), os.path.join(HERE, "results", "expert-pilot-20261224.json")
RUN15, W5 = os.path.join(C.M6, "exact", "run15-best-30min.pt"), os.path.join(C.M2, "refit-w5")
TOPL, K = 4, 3
SIB, DIFF, ANCHOR, REUSE, LR, EMA, BATCH, PAIRS = .5, 1.0, .1, 3.0, 1e-4, .98, 8192, 384
ROUND = 4096                                                        # games of B per round; as many games from random positions, which are mostly decided and cheap
HOURS, CHECK_N, GAMES = 3.0, 256, 16
u8 = torch.uint8
RULE = {
    "start": "from run15-best-30min.pt; after the W5 games, the v3 supplement and the metrics retraining; the smoke test on the GPU must pass first",
    "data": "games of B (run15 frozen; refined where the shown value is .05 - .95, plain 64:5 elsewhere). Per round 4,096 games from undecided positions of training games and, from round 2 on for half of them, from "
            "positions of B's own earlier decisions, always with new pieces; and 4,096 games of the same player from random positions of training games. No game of the 1,000 validation positions, of an acceptance "
            "set, of the truth audit or of the test part of the replays; the games of the checkpoint positions are left out too",
    "batch": "50% positions of the first kind of games, 30% of the second kind, 20% certified bounds; on top 384 decisions with their candidates and leaves. A position is used 3 times on average",
    "checkpoint positions": "256 undecided positions of the W5 fit set cal, all from games that are kept out of training; 16 games each, P_5, plain 64:5 of the new net against run15, same pieces, after every round. "
                            "They choose the checkpoint and stop the run, nothing else",
    "stop": "at the first check after 60 minutes if the best check is below +.01; after two checks in a row that are worse than the one before; when another round would pass 3 hours",
    "confirmation": "ONE evaluation of the best checkpoint: all undecided positions of the test part of the replays whose board is not among the 766 positions of the player test, in no W5 test set, in no acceptance set "
                    "and not among the 1,000 (1,388 - 766 = 622 before the W5 test sets are taken out), 16 games each, P_5, plain 64:5, same pieces for both nets",
    "pass": "confirmation: new net - run15 >= +.02 and more than 2 standard errors (paired, over replay games), AND on the truth audit |mean of (shown P_2 - exact)| <= .02 and the same for P_3 (first value of "
            "the search with the present mix, inside the proof bounds of the app)",
    "reported only": "order of siblings on new decisions before they are trained on, for the start net and the net in training. B on top of the new net is not measured here",
    "known limits": "the confirmation positions come from the same 279 games as the 766 (none of these games is used for training or for the choice of the checkpoint); run15 has seen the games of the "
                    "checkpoint positions as training starts, the new net does not see them again",
    "settings": {"SIB": SIB, "DIFF": DIFF, "ANCHOR": ANCHOR, "REUSE": REUSE, "LR": LR, "EMA": EMA, "BATCH": BATCH, "decisions per batch": PAIRS, "leaves per candidate": TOPL, "hours": HOURS},
}


# ------------------------------------------------ pure parts (tested without a GPU) ------------------------------------------------
def lgt(p, e=.02):
    return torch.logit(p.clamp(e, 1 - e))


def scale(p):
    """Scale of the difference losses: a logit that stays finite and has a gradient everywhere (a clamped logit has none for a sibling that the net reads at .01 and that is worth .5)."""
    return torch.logit(.01 + .98 * p)


def luck_labels(n_steps, won, mean, came):
    """Targets of the positions of finished games. mean, came [N, T]: value over all pieces and value for the piece that came, for the position before every reveal; n_steps [N] positions per game.
    L_t = result + sum over u >= t of (mean_u - came_u): the luck of the later pieces is taken off."""
    use = np.arange(mean.shape[1])[None] < n_steps[:, None]
    d = np.where(use, mean - came, 0.0)
    return np.where(use, won[:, None] + np.cumsum(d[:, ::-1], 1)[:, ::-1], np.nan)


def level_shift(m, y):
    """One number a with mean(sigmoid(logit m + a)) = mean y (bisection)."""
    m = np.clip(m, .02, .98)
    x, lo, hi = np.log(m / (1 - m)), -3.0, 3.0
    for _ in range(50):
        a = (lo + hi) / 2
        lo, hi = (a, hi) if (1 / (1 + np.exp(-(x + a)))).mean() < y.mean() else (lo, a)
    return a


def difference_loss(value, target, valid):
    """value, target [D, K] probabilities, valid [D, K]. Huber loss of the DIFFERENCE of the logits of every pair; a common shift of all siblings changes nothing."""
    half = torch.full_like(value, .5)                               # candidates that do not count must not reach the logit: 0 x nan is nan
    z, t = scale(torch.where(valid, value, half)), scale(torch.where(valid, target.to(value.dtype), half))
    loss, n = z.new_zeros(()), z.new_zeros(())
    for i in range(value.shape[1]):
        for j in range(i):
            w = (valid[:, i] & valid[:, j]).float()
            loss = loss + (w * F.huber_loss(z[:, i] - z[:, j], t[:, i] - t[:, j], reduction="none", delta=1.0)).sum()
            n = n + w.sum()
    return loss / n.clamp(min=1)


def order(value, target, valid):
    """Share of the pairs with clearly different refined means (> .04) that the values put in the same order, and their number."""
    good = n = 0
    for i in range(value.shape[1]):
        for j in range(i):
            k = valid[:, i] & valid[:, j] & (np.abs(target[:, i] - target[:, j]) > .04)
            good += (((value[:, i] - value[:, j]) * (target[:, i] - target[:, j]))[k] > 0).sum()
            n += k.sum()
    return round(float(good / max(n, 1)), 4), int(n)


def layer_value(net, b, h, g, q, layer):
    """P of one layer (0..4) per row; layer -1: the aim is complete, value 1."""
    v = torch.sigmoid(net(b, h, g, q)).gather(1, layer.clamp(min=0)[:, None]).squeeze(1)
    return torch.where(layer < 0, torch.ones_like(v), v)


def flip(on, b, h, g, q):
    m = C.mirror(b, h, g, q)
    return [torch.where(on.view(-1, *[1] * (x.ndim - 1)), y.to(x.dtype), x) for x, y in zip((b, h, g, q), m)]


def decision_losses(net, S, mirror):
    """S: decisions on the device (DKEYS and level). mirror [D] bool: all boards of a decision are mirrored together. Returns value loss on the boards after the moves, difference loss there, difference
    loss of the search values, and both values [D, K] with the mask of the second."""
    N = len(S["mean"])
    left, valid = S["left"].long(), S["valid"]
    d = torch.arange(N, device=dev)[:, None].expand(-1, K).reshape(-1)
    b, h, g, q = flip(mirror[d], S["rows"].reshape(-1, 20), S["hold"].reshape(-1).long(), S["bag"][d].long(), S["q5"][d].long())
    v = layer_value(net, b, h, g, q, left.reshape(-1) - 1).view(N, K)
    own = valid & (left > 0)
    bce = -(S["level"] * torch.log(v.clamp(1e-6, 1)) + (1 - S["level"]) * torch.log((1 - v).clamp(1e-6, 1)))
    value = (bce * own).sum() / own.sum().clamp(min=1)
    after = difference_loss(v, S["mean"], valid)
    need = S["lleft"].long()                                        # T-spins still needed at the leaf; -9: no leaf
    k = torch.nonzero(need.reshape(-1) > -9).squeeze(1)
    s = torch.full((N * K * TOPL,), -1.0, device=dev)
    if len(k):
        d = k // (K * TOPL)
        b, h, g, q = flip(mirror[d], S["lrows"].reshape(-1, 20)[k], S["lhold"].reshape(-1)[k].long(), S["bag6"][d].long(), torch.full((len(k), 5), 7, dtype=torch.long, device=dev))
        s = s.index_put((k,), layer_value(net, b, h, g, q, need.reshape(-1)[k] - 1).float())
    s = s.view(N, K, TOPL).amax(2)
    s = torch.where(valid & (left == 0), torch.ones_like(s), s)     # the move itself completes the aim
    has = valid & (s >= 0)
    return value, after, difference_loss(s, S["mean"], has), v, s, has


def value_loss(net, start, b, h, g, q, layer, y, full=None):
    """BCE on the layer with a label, the start net's values with weight ANCHOR on the others. full [N, 5]: labels of all layers (nan = none), used by the certified bounds."""
    mf = C.move_feats(b, h, q, net.look)
    z = net(b, h, g, q, mf=mf)
    with torch.no_grad():
        t = torch.sigmoid(start(b, h, g, q, mf=mf))
    hit = torch.arange(NL, device=dev)[None] == layer[:, None] if full is None else ~full.isnan()
    t = torch.where(hit, y[:, None] if full is None else full, t)
    w = torch.where(hit, torch.ones_like(t), torch.full_like(t, ANCHOR))
    return (w * F.binary_cross_entropy_with_logits(z, t, reduction="none")).sum(1).mean()


class Trainer:
    def __init__(self, ck):
        def make(cfg, sd):
            x = C.Net(**cfg).to(dev)
            x.load_state_dict(sd)
            return x.eval().requires_grad_(False)
        self.cfg, self.pcfg = ck["cfg"], ck["pcfg"]
        self.start = [make(ck["cfg"], ck["ema"]), make(ck["pcfg"], ck["proxy"])]
        self.nets, self.emas = [copy.deepcopy(x).requires_grad_(True) for x in self.start], [copy.deepcopy(x) for x in self.start]
        self.opt = torch.optim.AdamW([p for m in self.nets for p in m.parameters()], lr=LR, weight_decay=1e-5)
        self.updates = 0

    def step(self, V, P, S):
        """V: [rows, hold, bag, q, layer, label], P: [rows, hold, bag, q, lo [N, 3], hi [N, 3]] certified bounds, S: decisions. Returns the losses of both nets."""
        log = []
        self.opt.zero_grad(set_to_none=True)
        on = lambda n, p=.5: torch.rand(n, device=dev) < p  # noqa: E731
        n = len(V[0])
        b, h, g, q = flip(on(n), V[0], V[1].long(), V[2].long(), V[3].long())
        seen = torch.where(on(n, .25), torch.randint(0, 5, (n,), device=dev), 5)       # a quarter of the positions with hidden NEXT pieces: the search asks such things at every ply
        q = torch.where(torch.arange(5, device=dev) < seen[:, None], q, 7)
        pb = flip(on(len(P[0])), P[0], P[1].long(), P[2].long(), P[3].long())
        fd = on(len(S["mean"]))
        for net in self.nets:                                       # the small net keeps to the LARGE start net where there is no label
            lv = value_loss(net, self.start[0], b, h, g, q, V[4].long(), V[5])
            with torch.no_grad():                                   # the bound where the present value breaks it, else no label
                x = torch.sigmoid(net(*pb))[:, :3].float()
                f = torch.full((len(x), NL), float("nan"), device=dev)
                f[:, :3] = torch.where((x < P[4] - .003) | (x > P[5] + .003), torch.minimum(torch.maximum(x, P[4]), P[5]), torch.full_like(x, float("nan")))
            lp = value_loss(net, self.start[0], *pb, None, None, f)
            ls, la, ll, *_ = decision_losses(net, S, fd)
            par = [p for p in net.parameters() if p.requires_grad]
            gv = torch.autograd.grad(lv + len(P[0]) / n * lp + SIB * ls, par, retain_graph=True, allow_unused=True)
            gd = torch.autograd.grad(la + ll, par, allow_unused=True)
            a, b_ = (torch.nn.utils.get_total_norm([x for x in y if x is not None]) for y in (gv, gd))
            k = DIFF * a / b_.clamp(min=1e-6)                       # the differences get a fixed share of the step, whatever the size of the value losses is
            for p, x, y in zip(par, gv, gd):
                p.grad = None if x is None and y is None else (0 if x is None else x) + (0 if y is None else k * y)
            log.append([float(x.detach()) for x in (lv, lp, ls, la, ll, a, k)])
        for m in self.nets:
            torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
        for pg in self.opt.param_groups:
            pg["lr"] = LR * min(1.0, (self.updates + 1) / 50)
        self.opt.step()
        self.updates += 1
        with torch.no_grad():
            for e, m in zip(self.emas, self.nets):
                torch._foreach_lerp_(list(e.parameters()), list(m.parameters()), 1 - min(EMA, (self.updates + 1) / (self.updates + 20)))
        return log

    def state(self):
        return {"cfg": self.cfg, "pcfg": self.pcfg, "ema": self.emas[0].state_dict(), "proxy": self.emas[1].state_dict(), "net": self.nets[0].state_dict(), "prox": self.nets[1].state_dict(),
                "opt": self.opt.state_dict(), "updates": self.updates}

    def load(self, c):
        for m, k in zip((*self.emas, *self.nets), ("ema", "proxy", "net", "prox")):
            m.load_state_dict(c[k])
        self.opt.load_state_dict(c["opt"])
        self.updates = c["updates"]


# ------------------------------------------------ games of B (GPU) ------------------------------------------------
DKEYS = ("rows", "hold", "left", "valid", "mean", "bag", "q5", "bag6", "lrows", "lhold", "lleft")


def recorder():
    """Player B of the pinned file with its own searches; what choose() looks at is copied on the way, nothing in it is changed."""
    import m6_refine_player2 as P2

    class Recorder(P2.Player):
        cands = leaf = None
        base = 0

        def part(self, rows, hold, bag, sq, need, firsts):
            watch, at = firsts and self.E.top == 128 and self.leaf is not None, self.base
            out = super().part(rows, hold, bag, sq, need, firsts)
            if watch and self.base == at:                           # (else the batch was too large and its halves have reported already)
                if len(out[1][0]):
                    self.leaf.append((at, *self.leaves(len(rows), bag, sq, need)))
                self.base += len(rows)
            return out

        def leaves(self, n, bag, sq, need):
            """Leaves that the large net valued in the search just made: position, first move (rows, hold), value, leaf (rows, hold), T-spins still needed there."""
            E = self.E
            m = int(E.ctr[4])
            ix = E.list[:m].long()
            front, own, r = E.front[1], E.own[ix].long(), E.croot[ix].long()
            t = lambda x: torch.from_numpy(np.ascontiguousarray(x).astype(np.uint8)).to(dev)  # noqa: E731
            g6, q = t(P2.bags(bag, sq[:, 1:])[:, -1]), torch.full((n, 5), 7, dtype=u8, device=dev)
            v = E.big(E.kid[1][0], E.kid[1][1], g6, m6_fast.queue_step(g6, q)[2], E.croot, E.mf, None, None, idx=E.list[:m])
            a = torch.from_numpy(need.astype(np.int64) - 1).to(dev)[r]
            left = a - E.cs[ix].long() + 1
            use = ((E.sel[ix].long() >> a) & 1 > 0) & (left > 0)
            r, own, ix, v, a, left = (x[use] for x in (r, own, ix, v, a, left))
            first = front[5][own, a].long()
            x = v.gather(1, (left - 1)[:, None]).squeeze(1)
            return [z.cpu().numpy() for z in (r, E.kid[0][0][first], E.kid[0][1][first].long(), x, E.kid[1][0][ix], E.kid[1][1][ix].long(), left)]

        def lines(self, rows, hold, left, valid, bag, q5, u):
            val = super().lines(rows, hold, left, valid, bag, q5, u)
            self.cands = [rows.copy(), hold.copy(), left.copy(), valid.copy(), bag.copy(), q5.copy(), np.where(valid, val.mean(2), np.nan)]
            return val

        def decide(self, cfg, rows, hold, g, sq, left, base, first):
            """choose() of B, plus the decisions with more than one candidate as training data."""
            self.cands, self.leaf, self.base = None, [], 0
            r, h, s, many, _ = self.choose(cfg, rows, hold, g, sq, left, base, first)
            leaf, self.leaf = self.leaf, None
            if not len(many):
                return r, h, s, many, None
            cr, ch, cl, cv, cb, cq, cm = self.cands
            M = len(many)
            o = dict(rows=cr, hold=ch, left=np.where(cv, cl, 0), valid=cv, mean=np.where(cv, cm, 0), bag=cb, q5=cq, bag6=P2.bags(cb, cq)[:, -1], lrows=np.zeros((M, K, TOPL, 20), np.int16),
                     lhold=np.zeros((M, K, TOPL), np.int64), lleft=np.full((M, K, TOPL), -9))
            at = {(int(p), cr[i, k].astype(np.int16).tobytes(), int(ch[i, k])): (i, k) for i, p in enumerate(many) for k in range(K) if cv[i, k]}
            fill, seen = {}, set()
            for start, p, fr, fh, v, lr, lh, ll in leaf:
                for j in np.argsort(-v, kind="stable"):
                    i = at.get((int(p[j]) + start, fr[j].astype(np.int16).tobytes(), int(fh[j])))
                    if i is None or fill.get(i, 0) == TOPL:
                        continue
                    key = (*i, lr[j].tobytes(), int(lh[j]), int(ll[j]))
                    if key in seen:                                 # the same leaf by another order of the moves
                        continue
                    seen.add(key)
                    c = fill.get(i, 0)
                    o["lrows"][i[0], i[1], c], o["lhold"][i[0], i[1], c], o["lleft"][i[0], i[1], c] = lr[j], lh[j], ll[j]
                    fill[i] = c + 1
            return r, h, s, many, o

    P2.D = D                                                        # STOP file
    return Recorder(), P2


def play(P, P2, luck, S, n, seq, stop=lambda: False):
    """Games of B from S (rows, hold, bag set before next[0]) aiming at n [N] T-spins, seq [N, T] pieces from the current one on. Returns the positions before every reveal with their targets, the
    decisions, the results and the positions per game."""
    N, cfg = len(n), P2.ARMS["B"]
    rows, hold, g, left = S["rows"].astype(np.int16).copy(), S["hold"].astype(np.int64).copy(), S["bag"].astype(np.int64).copy(), n.astype(np.int64).copy()
    won, act, steps, before = np.zeros(N, bool), np.arange(N), np.zeros(N, np.int64), np.zeros(N, np.int64)
    W, mean, came, dec = [], np.zeros((N, P2.CAP), np.float32), np.zeros((N, P2.CAP), np.float32), []
    for t in range(P2.CAP):
        if not len(act):
            break
        if stop():
            return None
        sq = seq[act, t:t + 6].astype(np.int64)
        if t:                                                       # position before the reveal of the sixth piece. Not for the first one: after HOLD the set before its current piece is not known
            k = steps[act]
            mean[act, k], came[act, k] = luck(rows[act], hold[act], before[act], sq[:, :5], sq[:, 5], left[act])
            W.append((act.copy(), k.copy(), rows[act].copy(), hold[act].copy(), before[act].copy(), sq[:, :5].astype(np.uint8), left[act].copy()))
            steps[act] += 1
        b, first = P.search(rows[act], hold[act], g[act], sq, left[act], True)
        nr, nh, spin, ok = b[1].copy(), b[2].copy(), b[3].copy(), b[4]
        k = np.nonzero(ok & (b[0] > P2.LOW) & (b[0] < P2.HIGH))[0]
        if len(k):
            back = np.full(len(act), -1)
            back[k] = np.arange(len(k))
            f, a = back[first[0]] >= 0, act[k]
            r, h, s, many, o = P.decide(cfg, rows[a], hold[a], g[a], sq[k], left[a], [x[k] for x in b], [back[first[0][f]], *(x[f] for x in first[1:])])
            nr[k], nh[k], spin[k] = r, h, s
            if o is not None:
                i, e = k[many], act[k[many]]
                same = np.stack([(o["rows"][:, c] == nr[i]).all(1) & (o["hold"][:, c] == nh[i]) & o["valid"][:, c] for c in range(K)], 1)
                dec.append(o | {"game": e, "step": steps[e], "choice": same.argmax(1), "chosen": same.any(1), "wrows": rows[e].copy(), "whold": hold[e].copy(), "wbag": before[e].copy(), "need": left[e].copy()})
        before[act] = g[act]
        g[act] = P2.bags(g[act], sq[:, 1:2])[:, 0]
        rows[act], hold[act] = np.where(ok[:, None], nr, rows[act]), np.where(ok, nh, hold[act])
        left[act] -= spin & ok
        won[act[ok & (left[act] <= 0)]] = True
        act = act[ok & (left[act] > 0)]
    L = luck_labels(steps, won.astype(float), mean, came)
    gi, si = (np.concatenate([w[i] for w in W]) for i in (0, 1))
    V = {k: np.concatenate([w[i] for w in W]) for i, k in ((2, "rows"), (3, "hold"), (4, "bag"), (5, "q5"), (6, "left"))} | {"label": L[gi, si], "game": gi, "net": mean[gi, si]}
    Q = {k: np.concatenate([o[k] for o in dec]) for k in dec[0]} if dec else None
    if Q is not None:                                               # target 1 of the position after the decision: the next one of the same game, or the result
        s, e = Q["step"], Q["game"]
        Q["after"] = np.where(s < steps[e], L[e, np.minimum(s, P2.CAP - 1)], won[e])
    return V, Q, won, steps


def to_dev(x, idx=None):
    return torch.from_numpy(np.ascontiguousarray(x if idx is None else x[idx])).to(dev)


# ------------------------------------------------ positions ------------------------------------------------
@functools.lru_cache(None)
def game_rows():
    import m6_metrics2 as Q
    return Q.replay_games()


@functools.lru_cache(None)
def twins():
    """Some replays were recorded under two ids. {game: name of its group}, numbers as in replay_games(); one game = 5 or more equal tall positions (as refit_w5_overlap.replays)."""
    ids, at, same, one = {}, collections.defaultdict(set), collections.Counter(), {}
    for line in open(os.path.join(C.M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        n, r = ids.setdefault(e["id"], len(ids)), list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if 6 <= len(r) <= 20 and all(0 <= v < 1023 for v in r) and len(e["next"]) >= 5:
            at[tuple(r), e["hold"], e["cur"], e["next"][:5]].add(n)
    for v in at.values():
        same.update(itertools.combinations(sorted(v), 2))

    def root(x):
        while one.get(x, x) != x:
            x = one[x]
        return x
    for (a, b), k in same.items():
        if k >= 5:
            one[root(a)] = root(b)
    return {x: root(x) for x in one} | {root(x): root(x) for x in one}


def with_twins(games):
    """The games and every other recording of them."""
    t = twins()
    r = {t[x] for x in games if x in t}
    return set(games) | {x for x, y in t.items() if y in r}


@functools.lru_cache(None)
def excluded_games():
    """Replay games that never enter the pilot, also under a second id: all of the test part, and those of the validation, acceptance and audit positions."""
    train_game, test_game = game_rows()
    bad = set(test_game.tolist())
    for f, k in ((os.path.join(C.M6, "exact", "fit-split.npz"), "held_games_rows"), (os.path.join(C.M2, "acceptance-final", "final-games-real-npz-train-rows.npz"), "rows"),
                 (os.path.join(C.M6, "exact", "audit-games-rows.npz"), "rows")):
        bad |= set(train_game[np.load(f)[k]].tolist())
    return with_twins(bad)


def starts():
    """Undecided positions of the W5 fit sets (displays of old replays, also after HOLD), split by replay game: checkpoint positions, training starts, games of the checkpoint positions."""
    z = {s: dict(np.load(os.path.join(W5, s + ".npz"))) for s in ("cal", "play", "playhold")}
    ix = {s: np.load(os.path.join(W5, f"index-{s}-P5.npy")) for s in z}
    g, held, n, bad = z["cal"]["game"][ix["cal"]], [], 0, excluded_games()
    for x in np.random.default_rng(77).permutation(np.unique(g)):
        if n >= CHECK_N:
            break
        if int(x) in bad:
            continue
        held.append(x)
        n += int((g == x).sum())
    held, chosen = np.array(sorted(with_twins({int(x) for x in held}))), held      # a second recording of a checkpoint game stays out of the training as well
    take = lambda s, k: {a: z[s][a][k].astype(np.int16 if a == "rows" else np.int64) for a in ("rows", "hold", "bag", "win", "game")}  # noqa: E731
    T = [take(s, ix[s][~np.isin(z[s]["game"][ix[s]], list(bad | set(held.tolist())))]) for s in z]
    return take("cal", ix["cal"][np.isin(g, chosen)][:CHECK_N]), {k: np.concatenate([t[k] for t in T]) for k in T[0]}, held


def random_starts(held):
    """All positions of the allowed training games; tall: lowest column 6 or more."""
    from m6_refine_player import bags, lowest
    z, g = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz")), game_rows()[0]
    keep = ~np.isin(g, list(excluded_games() | set(held.tolist())))
    r, w = z["train_rows"][keep].astype(np.int16), z["train_win"][keep].astype(np.int64)
    return {"rows": r, "hold": z["train_hold"][keep].astype(np.int64), "bag": bags(z["train_g0"][keep].astype(np.int64), w[:, :1])[:, 0], "win": w, "game": g[keep],
            "tall": np.concatenate([lowest(x) for x in np.array_split(r, 40)]) >= 6}


def bounds(held):
    """Certified bounds of P_1..P_3 for positions before a reveal (w-labels), without excluded games and audit boards."""
    d = os.path.join(C.M2, "exact-labels")
    f = sorted((x for x in os.listdir(d) if x.startswith("w-labels-v") and x.endswith(".npz")), key=lambda x: int(x[10:-4]))[-1]
    q, g = np.load(os.path.join(d, f)), game_rows()[0]
    aud = {x.tobytes() for x in np.load(os.path.join(C.M2, "truth-audit", "audit.npz"))["rows"].astype(np.int32)}
    u = (q["row"] >= 0) & np.isfinite(q["lo"]).all(1) & np.isfinite(q["hi"]).all(1)
    u &= ~np.isin(g[np.maximum(q["row"], 0)], list(excluded_games() | set(held.tolist()))) & np.array([x.tobytes() not in aud for x in q["rows"].astype(np.int32)])
    b, p = q["bag"][u].astype(np.int64), q["q"][u].astype(np.int64)
    for k in range(4, -1, -1):                                      # set before q1 from the set after q5: these five are all drawn one after the other, none comes from HOLD
        b = np.where(b == 127, 0, b) | 1 << p[:, k]
    return f, {"rows": q["rows"][u].astype(np.int16), "hold": q["hold"][u].astype(np.int64), "bag": b, "q5": p.astype(np.uint8), "lo": q["lo"][u].astype(np.float32), "hi": q["hi"][u].astype(np.float32)}


def confirmation(P2):
    """All undecided positions of the test part that nothing has used (see RULE)."""
    import m6_refine as E_
    from m6_refine_player import bags, lowest
    z = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz"))
    r, h, w = z["test_rows"].astype(np.int16), z["test_hold"].astype(np.int64), z["test_win"].astype(np.int64)
    b, g = bags(z["test_g0"].astype(np.int64), w[:, :1])[:, 0], game_rows()[1]
    used = {x[0] for x in E_.validation()[0]}
    for f in ("acceptance", "acceptance-final"):
        x = np.fromfile(os.path.join(C.M2, f, "states49.bin"), np.uint8).reshape(-1, 49)
        used |= {tuple(y) for y in np.ascontiguousarray(x[:, :40]).view("<u2").astype(int).tolist()}
    for f in (P2.START, *(os.path.join(W5, s + ".npz") for s in ("held", "heldplay", "heldhold"))):
        used |= {tuple(y) for y in np.load(f)["rows"].astype(int).tolist()}
    k = np.nonzero(lowest(r) >= 6)[0]
    k = k[[tuple(x) not in used for x in r[k].tolist()]]
    P = P2.Player()                                                 # run15: "undecided" is defined by the old net
    p = P.search(r[k], h[k], b[k], w[k], np.full(len(k), 5))[0][0]
    k = k[(p > P2.LOW) & (p < P2.HIGH)]
    return {"rows": r[k], "hold": h[k], "bag": b[k], "win": w[k], "game": g[k]}


def sequences(S, i, seed, length):
    """Pieces from the current one on: the known six, then drawn from the bag."""
    t = lambda x: torch.from_numpy(x[i].astype(np.int64)).to(dev)  # noqa: E731
    return np.concatenate([S["win"][i][:, :1], C.make_sequences(t(S["bag"]), t(S["win"])[:, 1:], length, seed)[0].cpu().numpy()], 1)


def strength(path, S, seed, n=5):
    """[positions, GAMES] results of the plain 64:5 search of a net; same seed = same pieces."""
    import m6_refine as E_
    import m6_refine_player2 as P2
    old, P2.D = E_.NET, D
    E_.NET = path                                                   # Player() reads the net from here
    try:
        P = P2.Player()
    finally:
        E_.NET = old
    i = np.repeat(np.arange(len(S["rows"])), GAMES)
    w = P.play(S["rows"][i], S["hold"][i], S["bag"][i], n, sequences(S, i, seed, P2.CAP + 8), None)
    del P
    torch.cuda.empty_cache()
    return None if w is None else w.reshape(-1, GAMES)


def paired(x, y, g):
    d, k = x.mean(1) - y.mean(1), np.unique(g, return_inverse=True)[1]
    rng = np.random.default_rng(1)
    W = np.stack([np.bincount(rng.integers(0, k.max() + 1, k.max() + 1), minlength=k.max() + 1)[k] for _ in range(4000)])
    return float(d.mean()), float((W @ d / W.sum(1)).std())


# ------------------------------------------------ the pilot ------------------------------------------------
class Luck:
    def __init__(self):
        import m6_rollout_value as R
        self.S = R.Searcher()                                       # run15, frozen; also installs the fused move features in m6_common
        assert os.path.samefile(R.NET, RUN15)

    def __call__(self, r, h, g, q, x6, need):
        out = [[], []]
        for i in range(0, len(r), 4096):
            j = slice(i, i + 4096)
            for o, x in zip(out, self.S.luck(*(to_dev(z[j]) for z in (r, h, g, q, x6, need)))):
                o.append(x.cpu().numpy())
        return [np.concatenate(o) for o in out]


def one_round(luck, T, A, H, r, games, stop):
    """Data of round r. T: undecided starts, A: random starts, H: earlier decisions of B with a known bag (or None)."""
    P, P2 = recorder()
    P.rng = np.random.default_rng(2000 + r)
    rng, gen = np.random.default_rng(1000 + r), torch.Generator(device=dev).manual_seed(3000 + r)
    out = {}
    n, i = rng.choice([5, 4, 3], games, p=[.6, .3, .1]), rng.integers(0, len(T["rows"]), games)
    S = {k: T[k][i].copy() for k in ("rows", "hold", "bag", "win")}
    new = np.nonzero(rng.random(games) < .5)[0] if H is not None and len(H["need"]) else np.zeros(0, int)
    if len(new):
        j = rng.integers(0, len(H["need"]), len(new))
        S["rows"][new], S["hold"][new], n[new] = H["wrows"][j], H["whold"][j], H["need"][j]
        S["win"][new, 0] = C.draw(to_dev(H["wbag"][j]), gen).cpu().numpy()
        S["bag"][new] = P2.bags(H["wbag"][j], S["win"][new, :1])[:, 0]
    S["win"][:, 1:] = C.draw_queue(to_dev(S["bag"]), gen).cpu().numpy()        # new NEXT pieces for every start
    out["B"] = play(P, P2, luck, S, n, sequences(S, np.arange(games), 5000 + r, P2.CAP + 8), stop)
    if out["B"] is None:
        return None
    i = rng.choice(np.nonzero(A["tall"] | (rng.random(len(A["tall"])) < .1))[0], games)
    S = {k: A[k][i].copy() for k in ("rows", "hold", "bag", "win")}
    S["win"][:, 1:] = C.draw_queue(to_dev(S["bag"]), gen).cpu().numpy()
    out["random"] = play(P, P2, luck, S, rng.choice([5, 4, 3, 2, 1], games, p=[.4, .2, .2, .1, .1]), sequences(S, np.arange(games), 6000 + r, P2.CAP + 8), stop)
    del P
    torch.cuda.empty_cache()
    return None if out["random"] is None else out


def decisions(Q, i, shift=0.0):
    X = {k: to_dev(Q[k], i) for k in DKEYS}
    X["mean"] = X["mean"].float()
    X["level"] = torch.sigmoid(lgt(X["mean"]) + shift)
    return X


def measured_order(nets, Q, most=6000):
    """How often a net puts siblings in the order of their refined means: by the search values (stored leaves) and by the boards after the moves."""
    i, res = np.random.default_rng(0).permutation(len(Q["mean"]))[:most], {}
    for name, net in nets.items():
        v = []
        for a in range(0, len(i), 500):
            X = decisions(Q, i[a:a + 500])
            with torch.no_grad():
                v.append([x.cpu().numpy() for x in decision_losses(net, X, torch.zeros(len(X["mean"]), dtype=torch.bool, device=dev))[3:]])
        after, s, has = (np.concatenate(x) for x in zip(*v))
        res[name] = {"search values": order(s, Q["mean"][i], has), "boards after the moves": order(after, Q["mean"][i], Q["valid"][i])}
    return res


class Memory:
    """All data so far on the device. Half of every draw comes from the newest round, half from everything."""

    def __init__(self):
        self.V, self.Q = {"B": [], "random": []}, []

    def add(self, out, shift):
        for k in ("B", "random"):
            V, Q = out[k][:2]
            ok = np.isfinite(V["label"])
            self.V[k].append([to_dev(V[a][ok].astype(t)) for a, t in (("rows", np.int16), ("hold", np.uint8), ("bag", np.uint8), ("q5", np.uint8))]
                             + [to_dev((V["left"][ok] - 1).astype(np.uint8)), to_dev(np.clip(V["label"][ok], -.5, 1.5).astype(np.float32))])
            if Q is not None:
                X = decisions(Q, None, shift)
                self.Q.append({a: x if x.dtype in (torch.bool, torch.float32) else x.to(torch.int16 if "rows" in a else torch.int8) for a, x in X.items()})

    def size(self):
        return sum(len(x[0]) for x in self.V["B"]), sum(len(x[0]) for x in self.V["random"]), sum(len(x["mean"]) for x in self.Q)

    def draw(self, parts, n, newest=1):
        """newest: how many of the last parts belong to the newest round."""
        size = torch.tensor([len(p[0]) for p in parts], device=dev)
        total = torch.cumsum(size, 0)
        old = total[-1] - size[-newest:].sum()
        u = torch.cat([old + torch.randint(int(total[-1] - old), (n // 2,), device=dev), torch.randint(int(total[-1]), (n - n // 2,), device=dev)])
        part, out = torch.searchsorted(total, u, right=True), [[] for _ in parts[0]]
        for k, p in enumerate(parts):
            i = u[part == k] - (total[k] - size[k])
            for o, x in zip(out, p):
                o.append(x[i])
        return [torch.cat(o) for o in out]

    def batch(self, B):
        nb, nr = int(.5 * BATCH), int(.3 * BATCH)
        V = [torch.cat(z) for z in zip(self.draw(self.V["B"], nb), self.draw(self.V["random"], nr))]
        keys = list(self.Q[0])
        S = dict(zip(keys, self.draw([[x[k] for k in keys] for x in self.Q], PAIRS, min(2, len(self.Q)))))
        i = torch.randint(len(B[0]), (BATCH - nb - nr,), device=dev)
        return V, [x[i] for x in B], S


def exact_bias(path):
    """Mean of (first shown value - exact) of P_2 and P_3 on the audit positions, inside the proof bounds of the app."""
    import m6_refine as E_
    import remix_test as R
    a, d = np.load(os.path.join(C.M2, "truth-audit", "audit.npz")), np.loadtxt(os.path.join(HERE, R.O, "dump-audit.tsv"))
    d = d[np.argsort(d[:, 0])]
    lo, hi = d[:, 16:21], d[:, 21:26]
    E, p, out = E_.Engine(path, E_.SHOWN), [], {}
    for i in range(0, len(a["rows"]), 40):
        j = slice(i, i + 40)
        p.append(E.arrays(a["rows"][j].astype(np.int16), a["hold"][j].astype(np.uint8), a["before"][j].astype(np.int64), a["win"][j].astype(np.uint8), np.full(len(a["rows"][j]), 6, np.uint8))[0])
    p = np.concatenate(p)
    del E
    torch.cuda.empty_cache()
    for n in (2, 3):
        k = (a["hi"][:, n - 1] - a["lo"][:, n - 1] <= 1e-4) & a["mid"][:, n - 1]
        x = np.clip(p[:, n - 1], lo[:, n - 1], np.maximum(lo, hi)[:, n - 1])[k] - a["lo"][k, n - 1]
        out[f"P_{n}"] = {"values": int(k.sum()), "signed": round(float(x.mean()), 4), "abs": round(float(np.abs(x).mean()), 4)}
    return out


def emit(r):
    print(json.dumps(r), flush=True)
    with open(os.path.join(D, "log.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")


def known(Q):
    """Decisions from which a game can start again: the set before the current piece is known (not for the first move of a game)."""
    return {k: Q[k][Q["wbag"] > 0] for k in ("wrows", "whold", "wbag", "need")}


def join(H, Q):
    return known(Q) if H is None else {k: np.concatenate([H[k], v]) for k, v in known(Q).items()}


def run():
    assert "result" not in json.load(open(OUT))
    halt = lambda: os.path.exists(os.path.join(D, "STOP"))  # noqa: E731
    if not os.path.exists(os.path.join(D, "smoke-ok")):
        sys.exit("run the smoke test first")
    luck, TR = Luck(), Trainer(torch.load(RUN15, map_location=dev))
    c, T, held = starts()
    A, (name, B) = random_starts(held), bounds(held)
    bad = excluded_games()
    assert not set(T["game"].tolist()) & (set(held.tolist()) | bad) and not set(c["game"].tolist()) & bad
    B = [to_dev(B[k]) for k in ("rows", "hold", "bag", "q5", "lo", "hi")]
    st, f, M, H = {"round": 0, "seconds": 0.0, "checks": [], "best": None, "worse": 0, "end": None}, os.path.join(D, "state.pt"), Memory(), None
    if os.path.exists(f):
        s = torch.load(f, map_location=dev, weights_only=False)
        st = s["st"]
        TR.load(s["trainer"])
        for r in range(st["round"]):
            out, shift = torch.load(os.path.join(D, f"data-{r:02d}.pt"), weights_only=False)
            M.add(out, shift)
            H = join(H, out["B"][1])
    if st["end"]:
        sys.exit("the pilot has ended: " + st["end"])
    emit({"checkpoint positions": len(c["rows"]), "their games": len(held), "undecided starts": len(T["rows"]), "random starts": len(A["rows"]), "bounds": [name, len(B[0])]})
    fb = os.path.join(D, "check-run15.npy")
    if not os.path.exists(fb):
        w = strength(RUN15, c, 88_001)
        if w is None:
            return emit({"stop file": "before round 0"})
        np.save(fb, w)
    base = np.load(fb)
    while True:
        t, r, fd = time.time(), st["round"], os.path.join(D, f"data-{st['round']:02d}.pt")
        if os.path.exists(fd):                                      # stopped after the games of this round
            out, shift = torch.load(fd, weights_only=False)
        else:
            out = one_round(luck, T, A, H, r, ROUND, halt)
            if out is None:
                return emit({"stop file": r})
            Q = out["B"][1]
            i = np.arange(len(Q["choice"]))
            k = Q["chosen"] & np.isfinite(Q["after"]) & (Q["left"][i, Q["choice"]] > 0)
            shift = float(level_shift(Q["mean"][i, Q["choice"]][k], np.clip(Q["after"][k], 0, 1)))
            emit({"round": r, "won": {a: round(float(o[2].mean()), 4) for a, o in out.items()}, "positions": {a: len(o[0]["label"]) for a, o in out.items()}, "decisions": len(i),
                  "label - run15 net": {a: round(float(np.nanmean(o[0]["label"] - o[0]["net"])), 4) for a, o in out.items()}, "level shift of the refined means (logit)": round(shift, 3),
                  "candidates with a stored leaf": round(float((Q["lleft"][..., 0] > -9)[Q["valid"]].mean()), 3), "order on these new decisions": measured_order({"run15": TR.start[0], "now": TR.emas[0]}, Q),
                  "s": round(time.time() - t)})
            torch.save((out, shift), fd + ".tmp")
            os.replace(fd + ".tmp", fd)
        M.add(out, shift)
        H = join(H, out["B"][1])
        s = [TR.step(*M.batch(B)) for _ in range(max(int(REUSE * len(out["B"][0]["label"]) / (.5 * BATCH)), 50))]
        emit({"round": r, "updates": TR.updates, "large net, last 30 updates: labels, bounds, siblings, difference after the moves, difference of search values, gradient length of the values, factor of the differences": [round(float(x), 4) for x in np.array(s)[-30:, 0].mean(0)]})
        path = os.path.join(D, f"net-{r:02d}.pt")
        torch.save(TR.state(), path)
        w = strength(path, c, 88_001)
        if w is None:
            return emit({"stop file": r})                           # the round is trained again from the last state with the same games
        d, se = paired(w, base, c["game"])
        st["round"], st["seconds"] = r + 1, st["seconds"] + time.time() - t
        st["worse"] = st["worse"] + 1 if st["checks"] and d < st["checks"][-1] else 0
        st["checks"].append(d)
        if st["best"] is None or d > st["best"][0]:
            st["best"] = (d, r)
        h = st["seconds"] / 3600
        st["end"] = "two worse checks in a row" if st["worse"] >= 2 else "best check below +.01 after 60 minutes" if h >= 1 and st["best"][0] < .01 else "time" if h * (r + 2) / (r + 1) > HOURS else None
        emit({"round": r, "check: new net - run15, se": [round(d, 4), round(se, 4)], "best": st["best"], "exact": exact_bias(path), "hours": round(h, 2), "end": st["end"]})
        torch.save({"st": st, "trainer": TR.state()}, f + ".tmp")
        os.replace(f + ".tmp", f)
        if st["end"]:
            return


def confirm():
    J, st = json.load(open(OUT)), torch.load(os.path.join(D, "state.pt"), map_location="cpu", weights_only=False)["st"]
    assert st["end"] and "result" not in J, "not ended, or confirmed already"
    if st["best"][0] < .01:
        J["result"] = {"end": st["end"], "checks": st["checks"], "passes": False, "confirmation": "not played: the best check is below +.01"}
    else:
        import m6_refine_player2 as P2
        S, path = confirmation(P2), os.path.join(D, f"net-{st['best'][1]:02d}.pt")
        x, y = strength(path, S, 88_002), strength(RUN15, S, 88_002)
        if x is None or y is None:
            sys.exit("stop file")
        d, se = paired(x, y, S["game"])
        e = {"new net": exact_bias(path), "run15": exact_bias(RUN15)}
        J["result"] = {"end": st["end"], "checks": st["checks"], "best round": st["best"][1], "positions": len(S["rows"]), "replay games": len(set(S["game"].tolist())),
                       "P_5 played: new net, run15": [round(float(x.mean()), 4), round(float(y.mean()), 4)], "difference, se": [round(d, 4), round(se, 4)], "exact": e,
                       "passes": bool(d >= .02 and d > 2 * se and all(abs(e["new net"][k]["signed"]) <= .02 for k in ("P_2", "P_3")))}
    json.dump(J, open(OUT, "w", newline="\n"), indent=1)
    print(json.dumps(J["result"], indent=1))


def smoke():
    """One small round on the GPU: the recorded player plays exactly like B, targets agree with the results, the stored leaves have the values the search used, one check runs."""
    os.makedirs(D, exist_ok=True)
    luck, TR = Luck(), Trainer(torch.load(RUN15, map_location=dev))
    c, T, held = starts()
    A, (_, B) = random_starts(held), bounds(held)
    P, P2 = recorder()
    S = {k: T[k][np.random.default_rng(0).permutation(len(T["rows"]))[:200]] for k in ("rows", "hold", "bag", "win")}
    seq, n = sequences(S, np.arange(200), 7, P2.CAP + 8), np.full(200, 5)
    P.rng = np.random.default_rng(3)
    V, Q, won, steps = play(P, P2, luck, S, n, seq)
    b = P2.Player()
    b.rng = np.random.default_rng(3)
    w = b.play(S["rows"], S["hold"], S["bag"], 5, seq, P2.ARMS["B"])
    del b, P
    torch.cuda.empty_cache()
    g, i = np.unique(V["game"], return_index=True)
    print("results equal to player B:", int((w == won).sum()), "of 200 | label of the first position - result:", round(float((V["label"][i] - won[g]).mean()), 4), "| spread of label and result", V["label"][i].std().round(3), won[g].std().round(3))
    assert (w == won).mean() > .97 and Q["chosen"].mean() > .99
    X = decisions(Q, None)
    s, h = [], []
    for a in range(0, len(Q["mean"]), 500):
        with torch.no_grad():
            o = decision_losses(TR.start[0], {k: v[a:a + 500] for k, v in X.items()}, torch.zeros(len(X["mean"][a:a + 500]), dtype=torch.bool, device=dev))
        s.append(o[4].cpu().numpy())
        h.append(o[5].cpu().numpy())
    s, h = np.concatenate(s), np.concatenate(h)
    top = (s[:, 0] >= np.where(h, s, -1).max(1) - .02)[h[:, 0]].mean()
    print("decisions", len(s), "| candidates with a leaf", round(float(h[Q["valid"]].mean()), 3), "| the search value of the base move is the largest of its decision:", round(float(top), 3))
    assert h[Q["valid"]].mean() > .8 and top > .8                   # the base move is the search's own choice, so its stored leaves must (nearly) hold the maximum
    out = one_round(luck, T, A, known(Q), 99, 256, lambda: False)
    M = Memory()
    M.add(out, .1)
    B = [to_dev(B[k]) for k in ("rows", "hold", "bag", "q5", "lo", "hi")]
    print("order on new decisions", measured_order({"run15": TR.start[0]}, out["B"][1]))
    t = time.time()
    x = np.array([TR.step(*M.batch(B)) for _ in range(60)])[:, 0]
    print("losses of the first / last 10 of 60 updates (labels, bounds, siblings, difference after moves, of search values):", x[:10].mean(0).round(4), x[-10:].mean(0).round(4), "| s per update", round((time.time() - t) / 60, 3))
    assert np.isfinite(x).all() and x[-10:, 4].mean() < x[:10, 4].mean() and all(torch.isfinite(p).all() for n in TR.nets for p in n.parameters())
    print("order on the same decisions afterwards", measured_order({"now": TR.nets[0]}, out["B"][1]))
    f = os.path.join(D, "smoke.pt")
    torch.save(TR.state(), f)
    x = strength(f, {k: v[:20] for k, v in c.items()}, 5)
    print("check runs:", x.shape, "| exact, run15:", exact_bias(RUN15), "| gpu GB", round(torch.cuda.max_memory_reserved() / 2 ** 30, 2))
    os.remove(f)
    open(os.path.join(D, "smoke-ok"), "w").write("ok")
    print("SMOKE OK")


def cputest():
    """Without a GPU: labels, level shift, gradient of the difference loss, positions, and the real nets on a few decisions."""
    global DIFF
    rng = np.random.default_rng(0)
    N, T = 200_000, 6                                               # a value v that moves by +- s with every piece; the result is drawn from the last value
    v, m, c = np.full(N, .5), np.zeros((N, T)), np.zeros((N, T))
    for t in range(T):
        m[:, t] = v
        v = v + .07 * np.where(rng.random(N) < .5, 1, -1)
        c[:, t] = v
    won = rng.random(N) < v
    L = luck_labels(np.full(N, T), won.astype(float), m, c)
    print("luck labels: mean", L[:, 0].mean().round(4), "(true .5), variance", L[:, 0].var().round(4), "against", won.var().round(4), "of the plain result")
    assert abs(L[:, 0].mean() - .5) < .005 and L[:, 0].var() < won.var()
    x = np.clip(rng.random(5000), .02, .98)
    assert abs(level_shift(x, 1 / (1 + np.exp(-(np.log(x / (1 - x)) + .4)))) - .4) < 1e-6
    z = torch.tensor([[.6, .2, 0.]], requires_grad=True)
    difference_loss(torch.sigmoid(z), torch.tensor([[.45, .55, .5]]), torch.ones(1, 3, dtype=torch.bool)).backward()
    print("gradient of the difference loss on three siblings", z.grad.numpy().round(4).tolist(), "sum", float(z.grad.sum()))
    assert abs(float(z.grad.sum())) < .05 and z.grad[0, 0] > 0 > z.grad[0, 1]
    k, U, held = starts()
    g = game_rows()
    bad = excluded_games()
    print("checkpoint positions", len(k["rows"]), "from", len(held), "games | undecided training starts", len(U["rows"]), "from", len(set(U["game"].tolist())), "games, after HOLD", round(float((U["hold"] > 7).mean()), 3), "| excluded games", len(bad))
    assert not set(U["game"].tolist()) & (bad | set(held.tolist()) | set(g[1].tolist())) and not set(k["game"].tolist()) & (bad | set(g[1].tolist()))
    A, (f, B) = random_starts(held), bounds(held)
    print("random starts", len(A["rows"]), "tall", int(A["tall"].sum()), "| bounds", f, len(B["rows"]))
    # the real nets on decisions made of real boards; the targets are the reverse of the start net's order
    n = 12
    i = rng.permutation(np.nonzero(A["tall"])[0])[:n * K * (1 + TOPL)]
    r, h = A["rows"][i], A["hold"][i]
    q = lambda m: np.array([rng.permutation(7)[:5] for _ in range(m)])  # noqa: E731
    Q = {"rows": r[:n * K].reshape(n, K, 20), "hold": h[:n * K].reshape(n, K), "left": np.full((n, K), 5), "valid": np.ones((n, K), bool), "mean": np.zeros((n, K)), "bag": np.full(n, 127), "q5": q(n), "bag6": np.full(n, 3),
         "lrows": r[n * K:].reshape(n, K, TOPL, 20), "lhold": h[n * K:].reshape(n, K, TOPL), "lleft": np.full((n, K, TOPL), 5)}
    Q["valid"][:2, 2], Q["lleft"][:, :, 3], Q["lleft"][:2, 2] = False, -9, -9
    ck, off = torch.load(RUN15, map_location=dev), torch.zeros(n, dtype=torch.bool)
    TR = Trainer(ck)
    with torch.no_grad():
        s0 = decision_losses(TR.start[0], decisions(Q, None), off)[4].numpy()
    Q["mean"] = .7 - .15 * s0.argsort(1).argsort(1)
    one = {"rows": r[:40], "hold": h[:40], "bag": np.full(40, 127), "q5": q(40), "left": np.full(40, 5), "label": np.r_[np.full(39, .6), np.nan]}
    M = Memory()
    for _ in range(2):
        M.add({"B": (one, Q), "random": (one, None)}, .1)
    P = [to_dev(B[a][:16]) for a in ("rows", "hold", "bag", "q5", "lo", "hi")]
    x = M.batch(P)
    print("memory", M.size(), "| batch", len(x[0][0]), len(x[1][0]), len(x[2]["mean"]))
    assert len(x[0][0]) + len(x[1][0]) == BATCH and len(x[2]["mean"]) == PAIRS and all(torch.isfinite(a.float()).all() for a in x[0])
    V, S = [a[:32] for a in x[0]], decisions(Q, None, .1)
    with torch.no_grad():                                           # labels in the test: what the net says already, plus .1, so that both kinds of lessons can be learned together
        V[5] = (layer_value(TR.start[0], V[0], V[1].long(), V[2].long(), V[3].long(), V[4].long()) + .1).clamp(0, 1).float()
    print("order of the search values against the targets, start net", order(s0, Q["mean"], Q["valid"]))
    plain, known_ = C.move_feats, {}                                # move features of a board, kept: without a GPU they take seconds per call

    def kept(b, h, q, look, *_):
        key = [x.tobytes() for x in torch.cat([b.long(), h.long()[:, None], q.long()], 1).numpy()]
        i = [j for j, x in enumerate(key) if x not in known_]
        if i:
            f = plain(b[i], h[i], q[i], look)
            known_.update({key[j]: f[a] for a, j in enumerate(i)})
        return torch.stack([known_[x] for x in key])
    C.move_feats = kept
    keep, res, first = DIFF, {}, [p.detach().clone() for p in TR.start[0].parameters()]
    for name, d in (("with the difference losses", keep), ("value losses only", 0.0)):
        DIFF, TR = d, Trainer(ck)
        TR.updates = 100                                            # no warm-up in the test
        torch.manual_seed(0)
        log = [TR.step(V, P, S) for _ in range(60)]
        with torch.no_grad():
            s = decision_losses(TR.nets[0], S, off)[4].numpy()
        res[name] = (*order(s, Q["mean"], Q["valid"]), log[-1][0][4])
        print(name, "- after 60 updates", res[name], "| losses first", [round(a, 3) for a in log[0][0]], "last", [round(a, 3) for a in log[-1][0]], flush=True)
        assert all(torch.isfinite(p).all() for p in TR.nets[0].parameters()) and all((p == a).all() for p, a in zip(first, TR.start[0].parameters()))
    DIFF = keep
    assert res["with the difference losses"][0] > res["value losses only"][0] and res["with the difference losses"][2] < .5 * res["value losses only"][2]
    T2 = Trainer(ck)
    T2.load(TR.state())
    assert all((p == a).all() for p, a in zip(T2.nets[0].parameters(), TR.nets[0].parameters()))
    print("CPU TEST OK")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "rule":
        if os.path.exists(OUT):
            sys.exit("the rule is written already")
        json.dump({"time of the rule": time.strftime("%Y-%m-%d %H:%M:%S"), "rule": RULE}, open(OUT, "w", newline="\n"), indent=1)
    elif mode == "cputest":
        if not CPU:
            sys.exit("cputest needs --cpu")
        cputest()
    else:
        if CPU:
            sys.exit("--cpu is for cputest only")
        gb = float(sys.argv[sys.argv.index("--gpu-gb") + 1]) if "--gpu-gb" in sys.argv else 2.8
        torch.cuda.set_per_process_memory_fraction(gb / 16)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("high")
        {"smoke": smoke, "run": run, "confirm": confirm}[mode]()
