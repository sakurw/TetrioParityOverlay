"""G6: shared definitions of the multi-head net (trunk of the P_n net + one output layer) for tspin_evals_train.py / _mc.py.

Output columns (value scale after `decode`):
  P1..P5   >= n T-spins before the dead end (own optimum, as before)
  Q1..Q3   >= n T-spins that are TSD or better (own optimum; other spins are allowed, not counted)
  F1..F14  a T-spin within the next k turns (own optimum per k); a turn = one drawn piece
  D1..D3   each of the next m drawn Ts is spun on the turn it is drawn (own optimum)
  K1..K4   kind of the next T-spin is TSM/TSS/TSD/TST, under pi5
  V, A     expected number of T-spins / expected attack (0/2/4/6, TSM double 1) before the dead end (own optimum).
           Known problem: V = E max_a [r + V(child)] with a noisy net runs away upwards (step 3997: V net 8.6, play 4.6;
           A net 21.0, play 16.6). Do not display these two; A still chose the best moves of all policies tried.
  VP, AP   the same two under pi5;  N = E[turns to the next spin; spin happens] under pi5;
  H        E[holes right after the next spin (SFinder count, as the app); spin happens] under pi5
pi5 = every turn, the child maximising P_5 (P_4 after a spin): the target of 5 is renewed every turn.
"""
import torch
import torch.nn as nn

NAMES = [f"P{i}" for i in range(1, 6)] + [f"Q{i}" for i in range(1, 4)] + [f"F{i}" for i in range(1, 15)] + [f"D{i}" for i in range(1, 4)] \
    + [f"K{i}" for i in range(1, 5)] + ["V", "A", "VP", "AP", "N", "H"]
COL = {n: i for i, n in enumerate(NAMES)}
NPROB = COL["V"]
NOUT = len(NAMES)
SCALE = [5.0, 10.0, 5.0, 10.0, 10.0, 5.0]
T = 5


class Net(nn.Module):
    def __init__(self, d, width=1024, depth=4):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d, NOUT)

    def forward(self, x):
        """raw outputs, float32 (the output layer is never run in bf16)"""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.trunk(x)
        with torch.autocast("cuda", enabled=False):
            return self.head(z.float())

    def load_p_net(self, sd):
        """trunk and P head from an m5c-type state dict; every other head starts near 0"""
        with torch.no_grad():
            for i in (0, 2, 4, 6):
                self.trunk[i].weight.copy_(sd[f"net.{i}.weight"])
                self.trunk[i].bias.copy_(sd[f"net.{i}.bias"])
            self.head.weight.mul_(0.01)
            self.head.bias.zero_()
            self.head.bias[:NPROB] = -4.0
            self.head.weight[:5] = sd["net.8.weight"]
            self.head.bias[:5] = sd["net.8.bias"]


def decode(raw):
    s = torch.tensor(SCALE, device=raw.device)
    return torch.cat([torch.sigmoid(raw[:, :NPROB]), raw[:, NPROB:].clamp(min=0) * s], 1)


def child_scores(v, drawn, kind, att):
    """Own-optimum candidate value of every child for every own-optimum column [C, NOUT] (pi5 columns are filled with 0).
    v = decoded net values of the children, kind 0..4, att = attack of the spin."""
    spin = kind > 0
    big = kind >= 3
    one, zero = torch.ones_like(v[:, :1]), torch.zeros_like(v[:, :1])
    out = torch.zeros_like(v)

    def lay(a, n, cond):
        x = v[:, COL[a + "1"]:COL[a + "1"] + n]
        return torch.where(cond[:, None], torch.cat([one, x[:, :-1]], 1), x)

    out[:, 0:5] = lay("P", 5, spin)
    out[:, COL["Q1"]:COL["Q1"] + 3] = lay("Q", 3, big)
    f = v[:, COL["F1"]:COL["F1"] + 14]
    out[:, COL["F1"]:COL["F1"] + 14] = torch.where(spin[:, None], one, torch.cat([zero, f[:, :-1]], 1))
    d = lay("D", 3, (drawn == T) & spin)
    out[:, COL["D1"]:COL["D1"] + 3] = torch.where(((drawn == T) & ~spin)[:, None], zero, d)
    out[:, COL["V"]] = v[:, COL["V"]] + spin
    out[:, COL["A"]] = v[:, COL["A"]] + att
    return out


def pi5_values(v, kind, att, holes):
    """Policy-evaluation candidate values of the chosen children, columns K1..K4, VP, AP, N, H -> dict of column -> tensor"""
    spin = kind > 0
    k = v[:, COL["K1"]:COL["K1"] + 4]
    o = {COL["K1"] + j: torch.where(spin, (kind == j + 1).float(), k[:, j]) for j in range(4)}
    o[COL["VP"]] = v[:, COL["VP"]] + spin
    o[COL["AP"]] = v[:, COL["AP"]] + att
    o[COL["N"]] = torch.where(spin, 1.0, v[:, COL["N"]] + k.sum(1))
    o[COL["H"]] = torch.where(spin, holes, v[:, COL["H"]])
    return o
