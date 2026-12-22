"""Network family for the M6 network study. Every net maps an afterstate (rows, hold, g0, q1..q5) to logits of P_1..P_5.

Spec keys (all optional):
  trunk 'mlp' | 'res', width, depth          fully connected part
  enc   list of 'flat' (the m6 inputs), 'row' (row-pattern embeddings, emb), 'conv:C:L' (2-D residual convolutions with the
        hold / bag / queue vector added in every block), 'col:d:L' / 'tok:d:L' (transformer over 10 column / 20 row tokens + hold + bag + 5 queue tokens)
  extra list of 't' (T spins available now), 'mf' (placements per piece), 'mfq' (the same, looked up for hold and q1..q5 in order),
        'dl' (when a second T must be placed), 'look' (T slot reachable within 1..3 known pieces), 'lookc' (look, only at critical states), 'eng' (row empty counts, well depths, parities, cells left)
  qenc  'onehot' | 'pair' (adds learned tables for (hold,q1,q2) ... consecutive triples) | 'gate' (board features times a queue gate)
  mono  'prod' | 'none'
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import m6_common as C
from m6_common import EMPTY, NL, dev

DEFAULT = dict(trunk="mlp", width=1024, depth=4, enc=["flat"], extra=[], qenc="onehot", mono="prod", emb=192, bott=8)
PIECE_MIR = torch.tensor([0, 2, 1, 3, 6, 5, 4], device=dev)
MF_MIR = torch.cat([(PIECE_MIR[:, None] * 3 + torch.arange(3, device=dev)).flatten(), torch.arange(21, 32, device=dev)])


def mirror(x):
    rows, hold, g0, q, mf = x
    return [*C.mirror(rows, hold, g0, q), mf[:, MF_MIR]]


def eng_feat(rows, occ):
    """Row empty counts one-hot (0..4, 5+), well depths, checkerboard / column / row parities, room left. occ [N,20,10] float."""
    n = len(rows)
    h = (occ * C.YB[None, :, None].to(occ.dtype)).amax(1)
    e = (10 - occ.sum(2)).round().long().clamp(0, 5)
    hp = F.pad(h, (1, 1), value=20.)
    well = (torch.minimum(hp[:, :-2], hp[:, 2:]) - h).clamp(min=0)
    y, x = torch.arange(20, device=dev), torch.arange(10, device=dev)
    chk = ((y[:, None] + x) % 2 * 2 - 1).to(occ.dtype)
    colp = (x % 2 * 2 - 1).to(occ.dtype)
    s = torch.stack([(occ * chk).sum((1, 2)) / 10, (occ * colp).sum((1, 2)) / 10, occ.sum((1, 2)) % 2, occ.sum((1, 2)) % 4 / 4,
                     (200 - h.sum(1)) / 200, h.amax(1) / 20, h.amin(1) / 20, occ.sum((1, 2)) / 200], 1)
    return torch.cat([F.one_hot(e, 6).view(n, 120).to(occ.dtype), well / 5, (well >= 2).to(occ.dtype), (well >= 3).to(occ.dtype), s], 1)


NE = 120 + 30 + 8


def t_from_mf(mf):
    k = mf[:, 21:29].float()
    return torch.cat([(k >= 1).float(), (k >= 2).float(), k.clamp(max=8) / 4], 1)


def mf_feat(mf):
    f = mf[:, :21].float()
    n, c, lo = f[:, 0::3], f[:, 1::3], f[:, 2::3]
    return torch.cat([n / 20, (n == 0).float(), (n <= 3).float(), c / 10, (c == 0).float(), (c <= 2).float(), lo / 20], 1)


NM = 49


def deadline(hold, q):
    a = torch.cat([(hold & 7)[:, None] == 5, q == 5], 1).long().cumsum(1) >= 2
    return torch.where(a.any(1), a.float().argmax(1), 9)


def critical(hold, q, mf):
    """A T must be placed at known piece 2..4 and there is no T slot yet."""
    d = deadline(hold, q)
    return (d >= 2) & (d <= 4) & (mf[:, 21:25].sum(1) == 0)


def dl_feat(hold, q, mf):
    """Deadline one-hot (1..5, none), the same only while no slot exists."""
    e = F.one_hot(deadline(hold, q).clamp(max=6), 7)[:, 1:].float()
    return torch.cat([e, e * (mf[:, 21:25].sum(1) == 0)[:, None]], 1)


def look_feat(hold, q, mf, only_critical=False):
    """T slot reachable within 1 / 2 / 3 known pieces: log2 count, none, and none crossed with the deadline."""
    k = mf[:, 29:32].float()
    if only_critical:                                                      # 1 everywhere else: the count is then never needed at run time
        k = torch.where(critical(hold, q, mf)[:, None], k, 1.)
    e = F.one_hot(deadline(hold, q).clamp(max=6), 7)[:, 2:5].float()
    return torch.cat([k / 6, (k == 0).float(), (e[:, :, None] * (k == 0).float()[:, None]).flatten(1), (e[:, :, None] * k[:, None] / 6).flatten(1)], 1)


class Block(nn.Module):
    """Transformer block, pre-norm, ReLU."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.a, self.b = nn.Linear(d, 2 * d), nn.Linear(2 * d, d)
        self.h = heads
        for m in (self.o, self.b):
            m.weight.data.mul_(.3)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d))
        return x + self.b(F.relu(self.a(self.n2(x))))


class Tok(nn.Module):
    def __init__(self, kind, d, layers):
        super().__init__()
        self.kind = kind
        self.nt = 10 if kind == "col" else 20
        self.inp = nn.Linear(20 * 3 + 3 if kind == "col" else 10 * 3 + 12, d)
        self.pos = nn.Parameter(torch.randn(self.nt + 7, d) * .02)
        self.pc = nn.Embedding(8, d)
        self.bag = nn.Linear(9, d)
        self.blocks = nn.ModuleList(Block(d) for _ in range(layers))
        self.red = nn.Linear(d, 32)
        self.dim = 32 * self.nt + 7 * 32

    def forward(self, occ, hold, g0, q):
        n = len(occ)
        h = (occ * C.YB[None, :, None].to(occ.dtype)).amax(1)
        x = occ if self.kind == "tok" else occ.transpose(1, 2)
        pad = F.pad(x, (0, 0, 1, 1), value=1.)
        z = [pad[:, 1:-1], pad[:, :-2], pad[:, 2:]]
        if self.kind == "col":
            hp = F.pad(h, (1, 1), value=20.)
            z += [h[:, :, None] / 20, (hp[:, :-2] - h)[:, :, None] / 10, (hp[:, 2:] - h)[:, :, None] / 10]
        else:
            z += [h[:, None].expand(n, 20, 10) / 20, occ.sum(2, keepdim=True) / 10, (h.amin(1)[:, None] / 20).expand(n, 20)[:, :, None]]
        t = torch.cat([self.inp(torch.cat(z, 2)), self.pc(torch.cat([(hold & 7)[:, None], q], 1)), self.bag(torch.cat([C.BAGF[g0].to(occ.dtype), (hold > EMPTY).to(occ.dtype)[:, None]], 1))[:, None]], 1)
        t = t + self.pos
        for b in self.blocks:
            t = b(t)
        return F.relu(self.red(t)).flatten(1)


class Conv(nn.Module):
    def __init__(self, c, layers, bott, k=3):
        super().__init__()
        self.stem = nn.Conv2d(4, c, k, padding=k // 2)
        self.g = nn.Linear(C.NQF + 18, layers * c)
        self.c1 = nn.ModuleList(nn.Conv2d(c, c, k, padding=k // 2) for _ in range(layers))
        self.nm = nn.ModuleList(nn.GroupNorm(1, c) for _ in range(layers))
        self.red = nn.Conv2d(c, bott, 1)
        self.layers, self.c = layers, c
        self.dim = bott * 200 + c

    def forward(self, occ, hold, g0, q):
        n = len(occ)
        h = (occ * C.YB[None, :, None].to(occ.dtype)).amax(1)
        yy = C.YB.to(occ.dtype)[None, :, None]
        x = self.stem(torch.stack([occ, (h[:, None] >= yy).to(occ.dtype), (yy / 20).expand(n, 20, 10), ((yy - h.amin(1)[:, None, None]) / 10).expand(n, 20, 10)], 1))
        g = self.g(torch.cat([C.queue_feat(g0, q), C.EYE8[hold & 7], C.BAGF[g0], (hold > EMPTY).to(torch.bfloat16)[:, None], torch.ones(n, 1, device=dev, dtype=torch.bfloat16)], 1).to(occ.dtype)).view(n, self.layers, self.c)
        for i, (m, nm) in enumerate(zip(self.c1, self.nm)):
            x = x + m(F.relu(nm(x) + g[:, i, :, None, None]))
        x = F.relu(x)
        return torch.cat([F.relu(self.red(x)).flatten(1), x.mean((2, 3))], 1)


class SNet(nn.Module):
    def __init__(self, **spec):
        super().__init__()
        s = self.spec = {**DEFAULT, **spec}
        w, d = s["width"], s["depth"]
        self.encs = nn.ModuleDict()
        nb = 0
        for e in s["enc"]:
            p = e.split(":")
            if p[0] == "flat":
                nb += C.NBF
            elif p[0] == "row":
                self.abs, self.rel = nn.Embedding(20 * 1024, s["emb"]), nn.Embedding(10 * 1024, s["emb"])
                nn.init.normal_(self.abs.weight, std=.1); nn.init.normal_(self.rel.weight, std=.1)
                nb += 2 * s["emb"]
            elif p[0] in ("conv", "conv5"):
                self.encs[p[0]] = Conv(int(p[1]), int(p[2]), s["bott"], 5 if p[0] == "conv5" else 3)
                nb += self.encs[p[0]].dim
            else:
                self.encs[p[0]] = Tok(p[0], int(p[1]), int(p[2]))
                nb += self.encs[p[0]].dim
        nb += 24 * ("t" in s["extra"]) + NM * ("mf" in s["extra"]) + 36 * ("mfq" in s["extra"]) + NE * ("eng" in s["extra"]) + 12 * ("dl" in s["extra"]) + 24 * ("look" in s["extra"] or "lookc" in s["extra"])
        self.inb = nn.Linear(nb, w)
        self.inq = nn.Linear(C.NQF, w, bias=False)
        if s["qenc"] == "pair":
            self.tri = nn.Embedding(4 * 512, w)
            nn.init.normal_(self.tri.weight, std=.02)
        if s["qenc"] == "gate":
            self.gate = nn.Linear(C.NQF + 8, w)
            self.gate.weight.data.mul_(.1); self.gate.bias.data.zero_()
        self.mid = nn.ModuleList(nn.Linear(w, w) for _ in range(d - 1))
        if s["trunk"] == "res":
            self.norm = nn.ModuleList(nn.LayerNorm(w) for _ in range(d))
            for m in self.mid:
                m.weight.data.mul_(.5)
        self.out = nn.Linear(w, NL)

    def forward(self, rows, hold, g0, q, mf=None):
        s = self.spec
        with torch.autocast("cuda", dtype=torch.bfloat16):
            bf = C.board_feat(rows, hold, g0)
            occ = bf[:, C.NB:C.NB + 200].reshape(-1, 20, 10)
            z = []
            for e in s["enc"]:
                k = e.split(":")[0]
                if k == "flat":
                    z.append(bf)
                elif k == "row":
                    r = rows.long()
                    mn = (bf[:, :10].float() * 20).round().amin(1).long()
                    yy = mn[:, None] - 1 + torch.arange(10, device=dev)
                    rr = torch.where(yy < 0, 1023, torch.where(yy > 19, 0, r.gather(1, yy.clamp(0, 19))))
                    z += [self.abs(r + torch.arange(20, device=dev) * 1024).sum(1), self.rel(rr + torch.arange(10, device=dev) * 1024).sum(1)]
                else:
                    z.append(self.encs[k](occ.float(), hold, g0, q))
            if "t" in s["extra"]:
                z.append(t_from_mf(mf))
            if "mf" in s["extra"]:
                z.append(mf_feat(mf))
            if "mfq" in s["extra"]:
                f = torch.cat([mf[:, :21].float().view(-1, 7, 3), torch.zeros(len(mf), 1, 3, device=dev)], 1)       # hold empty -> zeros
                t = torch.cat([(hold & 7)[:, None], q], 1)
                f = f.gather(1, t[:, :, None].expand(-1, -1, 3))
                z.append(torch.cat([f / 20, (f <= 1).float()], 2).flatten(1))
            if "eng" in s["extra"]:
                z.append(eng_feat(rows, occ.float()))
            if "dl" in s["extra"]:
                z.append(dl_feat(hold, q, mf))
            if "look" in s["extra"]:
                z.append(look_feat(hold, q, mf))
            if "lookc" in s["extra"]:
                z.append(look_feat(hold, q, mf, True))
            qf = C.queue_feat(g0, q)
            x = self.inb(torch.cat(z, 1)) + self.inq(qf)
            if s["qenc"] == "pair":
                t = torch.cat([(hold & 7)[:, None], q], 1)
                x = x + self.tri(t[:, :4] * 64 + t[:, 1:5] * 8 + t[:, 2:6] + torch.arange(4, device=dev) * 512).sum(1)
            if s["qenc"] == "gate":
                x = x * (1 + self.gate(torch.cat([qf, C.EYE8[hold & 7]], 1)))
            if s["trunk"] == "mlp":
                x = F.relu(x)
                for m in self.mid:
                    x = F.relu(m(x))
            else:
                for m, nm in zip(self.mid, self.norm):
                    x = x + m(F.relu(nm(x)))
                x = F.relu(self.norm[-1](x))
        with torch.autocast("cuda", enabled=False):
            return C.monotone(self.out(x.float()), ["any"], s["mono"])


def macs(net):
    """Multiply-adds per leaf (matrix products only), counted with hooks on one forward pass; attention products included."""
    tot, hs = [0], []

    def f(m, i, o):
        if isinstance(m, nn.Linear):
            tot[0] += m.weight.numel() * (o.numel() // o.shape[0] // o.shape[-1])
        elif isinstance(m, nn.Conv2d):
            tot[0] += m.weight.numel() * o.shape[2] * o.shape[3]
        elif isinstance(m, Block):
            tot[0] += 2 * o.shape[1] ** 2 * o.shape[2]
    for m in net.modules():
        hs.append(m.register_forward_hook(f))
    z = torch.zeros(2, dtype=torch.long, device=dev)
    with torch.no_grad():
        net(torch.zeros(2, 20, dtype=torch.int16, device=dev), z, z + 127, torch.arange(5, device=dev).repeat(2, 1), torch.zeros(2, 32, dtype=torch.uint8, device=dev))
    for h in hs:
        h.remove()
    return tot[0]
