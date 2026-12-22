"""Error anatomy: small correction nets on top of the frozen value (CPU, 4 threads).
label of a position = U_t + sum of (M_s - U_s), s >= t (layer = spins left at s): unbiased for the player's true rate, low variance.
Train: games from training replays (one game per start). Test: start positions of the 1,500 test states (mean of all their games)
and all later positions of the test games. Every option is trained with 3 seeds; the reported value is the mean of the 3 nets."""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

import error_anatomy as E
from error_anatomy_feat import MOVE, SHAPE

torch.set_num_threads(4)
LG = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731


def load(prefix, feat=True):
    """All positions of the files prefix-*.npz, with labels."""
    out, G, S0 = [], 0, []
    for f in sorted(os.listdir(E.D)):
        if not f.startswith(prefix + "-") or not f.endswith(".npz") or "tmp" in f:
            continue
        z = np.load(os.path.join(E.D, f))
        g, t, nd = z["p_game"].astype(np.int64), z["p_t"].astype(int), z["p_need"].astype(int)
        U, M = z["p_U"].astype(np.float64), z["p_M"].astype(np.float64)
        n2 = z["p_need2"].astype(int)
        u = U[np.arange(len(g)), nd - 1]
        m = np.where(n2 <= 0, 1.0, M[np.arange(len(g)), np.maximum(n2, 1) - 1])
        d = m - u
        o = np.lexsort((-t, g))                                     # last move first inside every game
        c = np.cumsum(d[o])
        st = np.r_[True, g[o][1:] != g[o][:-1]]
        base = np.maximum.accumulate(np.where(st, np.arange(len(o)), 0))
        tail = c - (c[base] - d[o][base])
        lab = np.empty(len(g))
        lab[o] = u[o] + tail
        first = np.nonzero(t == 0)[0]
        chk = np.abs(lab[first] - z["y"][g[first], 4]).max()
        assert chk < .05, chk                                      # half precision only
        a = dict(game=g + G, t=t, need=nd, u=u, m=m, v=z["p_v"].astype(np.float64), U=U.astype(np.float32), label=lab, state=z["state"][g], won=(z["spins"] >= 5)[g])
        if feat:
            q = np.load(os.path.join(E.D, "feat-" + f))
            a["shape"], a["move"] = q["shape"].astype(np.float32), q["move"].astype(np.float32)
        a["hold"], a["sq"], a["rows"], a["g1"] = z["p_hold"], z["p_sq"], z["p_rows"], z["p_g1"]
        out.append(a)
        G += len(z["y"])
    return {k: np.concatenate([a[k] for a in out]) for k in out[0]}


def inputs(d, sets):
    x = [LG(d["U"]), LG(d["v"])[:, None], LG(d["u"])[:, None], np.eye(5)[d["need"] - 1]]
    if "queue" in sets:                                            # what the frozen net already sees
        x += [np.eye(8)[d["hold"] & 7], *[np.eye(7)[d["sq"][:, k]] for k in range(6)], (d["g1"][:, None] >> np.arange(7)) & 1]
    if "board" in sets:
        x.append(((d["rows"].astype(np.int32)[:, :, None] >> np.arange(10)) & 1).reshape(len(d["u"]), -1))
    if "shape" in sets:
        x.append(d["shape"])
    if "move" in sets:
        x.append(d["move"])
    for s in sets:
        if s.startswith("x:"):
            x.append(d[s[2:]])
    return np.concatenate([np.asarray(y, np.float32) for y in x], 1)


class Fix(nn.Module):
    def __init__(self, n, w=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(n, w), nn.ReLU(), nn.Dropout(.1), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, 1))
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)

    def forward(self, x, l):
        return torch.sigmoid(l + self.f(x)[:, 0])


def fit(tr, tests, sets, base="v", seeds=3, epochs=6, w=256):
    X = inputs(tr, sets)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    P = lambda d: (torch.from_numpy((inputs(d, sets) - mu) / sd).float().clamp(-8, 8), torch.from_numpy(LG(d[base])).float())  # noqa: E731
    x, l = P(tr)
    y = torch.from_numpy(tr["label"]).float()
    val = torch.from_numpy(tr["game"] % 10 == 0)
    ti = torch.nonzero(~val & torch.from_numpy((tr[base] > .002) & (tr[base] < .9999))).squeeze(1)
    vi = torch.nonzero(val).squeeze(1)
    te = [P(d) for d in tests]
    preds = [[] for _ in tests]
    for s in range(seeds):
        torch.manual_seed(s)
        net = Fix(x.shape[1], w)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
        steps = epochs * (len(ti) // 2048)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps + 1)
        best = (1e9, None)
        for ep in range(epochs):
            net.train()
            for i in ti[torch.randperm(len(ti))].split(2048)[:len(ti) // 2048]:
                loss = ((net(x[i], l[i]) - y[i]) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            net.eval()
            with torch.no_grad():
                e = torch.cat([(net(x[i], l[i]) - y[i]) ** 2 for i in vi.split(65536)]).mean().item()
            if e < best[0]:
                best = (e, {k: v.clone() for k, v in net.state_dict().items()})
        net.load_state_dict(best[1]); net.eval()
        with torch.no_grad():
            for j, (a, b) in enumerate(te):
                preds[j].append(torch.cat([net(p, q) for p, q in zip(a.split(65536), b.split(65536))]).numpy())
    return [np.mean(p, 0) for p in preds], best[0]


def per_state(prefixes=("test", "more")):
    """Games of the test states: list of result arrays per state (label of the first position)."""
    R = [[] for _ in range(1500)]
    for p in prefixes:
        for f in sorted(os.listdir(E.D)):
            if f.startswith(p + "-") and f.endswith(".npz") and "tmp" not in f:
                z = np.load(os.path.join(E.D, f))
                for s, y in zip(z["state"], z["y"][:, 4]):
                    R[s].append(y)
    return [np.array(r) for r in R]


def score(p, R, w=None, boot=1000):
    """Bias and rmse of values p [1500] against the mean of the games, game noise removed. Standard error over states."""
    m, v = np.array([r.mean() for r in R]), np.array([r.var(ddof=1) / len(r) for r in R])
    q = (p - m) ** 2 - v
    w = np.ones(len(p)) if w is None else w
    b = np.random.default_rng(0).integers(0, len(p), (boot, len(p)))
    f = lambda i: np.sqrt(max((w[i] * q[i]).sum() / w[i].sum(), 0))  # noqa: E731
    return {"bias": float(np.average(p - m, weights=w)), "rmse": float(f(np.arange(len(p)))), "se": float(np.std([f(i) for i in b]))}


def main():
    tr = load("train-1")
    te = load("test")
    print("train positions", len(tr["t"]), "games", tr["game"].max() + 1, "test positions", len(te["t"]), flush=True)
    R = per_state()
    i0 = np.nonzero(te["t"] == 0)[0]
    _, k = np.unique(te["state"][i0], return_index=True)
    root = {a: b[i0[k]] for a, b in te.items()}
    J, late = {}, te["t"] > 0
    mse = lambda p: float(((p - te["label"]) ** 2)[late].mean())  # noqa: E731
    J["none (U, net alone)"] = score(root["u"], R) | {"mse_later": mse(te["u"])}
    J["none (v, search)"] = score(root["v"], R) | {"mse_later": mse(te["v"])}
    print(J, flush=True)
    for sets in ([], ["queue", "board"], ["queue", "shape"], ["queue", "move"], ["queue", "shape", "move"], ["queue", "board", "shape", "move"]):
        (p0, p1), e = fit(tr, [root, te], sets)
        J["+".join(sets) or "values only"] = score(p0, R) | {"mse_later": mse(p1), "val": e}
        print("+".join(sets) or "values only", J["+".join(sets) or "values only"], flush=True)
        np.save(os.path.join(E.D, "fix-" + ("-".join(sets) or "values") + ".npy"), p0)
    json.dump(J, open(os.path.join(E.D, "fit.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
