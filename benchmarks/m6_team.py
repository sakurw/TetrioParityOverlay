"""Players that use several M6 nets, to find lines one net misses. All of them start with the narrow search 8:3 of the first net and use
the strong stage only for states whose value is < .99.
  one:<w>    beam <w>:5 of the first net (= m6_common.pick_spec "8:3+<w>:5")
  vote:<w>   every net proposes the move of its own beam <w>:5; every net then searches every proposed move (16:4 from the state after
             it); the move with the highest mean value wins
  mix:<w>    one beam <w>:5 whose places are shared by the small nets of all members (each keeps its own best <w>/n lines); the best
             leaves of every small net are valued by the mean of all large nets
Usage: <venv python> m6_team.py test <out.json> <games> <player>=<net.pt>[,<net.pt>...] ...     on error-anatomy worst.npy / random.npy"""
import json
import os
import sys
import time

import numpy as np
import torch

import m6_common as C
import m6_evals as M
import m6_fast
from m6_common import EMPTY, NL, dev  # noqa: F401


class Team:
    def __init__(self, paths, kind="mix", width=64, top=32, load=16000):
        self.pl = M.Player(paths[0])                               # installs the fused functions in m6_common
        self.nets = []
        for p in paths:
            ck = torch.load(p, map_location=dev)
            n, x = C.load_net(p), C.Net(**ck["pcfg"]).to(dev).eval()
            x.load_state_dict(ck["proxy"])
            self.pl.fast[id(n)], self.pl.fast[id(x)] = m6_fast.Frozen(C, n), m6_fast.Frozen(C, x)
            self.nets.append((n, x))
        self.kind, self.w, self.top, self.load = kind, width, top, load      # load: states x width per call (memory against waits)

    @torch.no_grad()
    def pick(self, r, h, need, sq, af):
        """Same result as C.pick_spec: index into the children, children, value."""
        n = len(r)
        n0, x0 = self.nets[0]
        if self.kind == "one":
            return C.pick_spec(n0, r, h, need, sq, af, f"8:3+{self.w}:5", inner=x0, top=self.top, load=self.load)
        o, cr, ch, kd, _ = C.children(r, h, sq[:, 0])
        cnt = torch.bincount(o, minlength=n)
        first = torch.cumsum(cnt, 0) - cnt
        b, v = torch.full((n,), -1, dtype=torch.long, device=dev), torch.zeros(n, device=dev)
        for i in torch.arange(n, device=dev).split(2000):
            b0, c, v0 = C.pick_beam(n0, r[i], h[i], need[i], sq[i], af[i], 3, 8, inner=x0, top=self.top)
            c2 = cnt[i]
            b[i], v[i] = torch.where(b0 >= 0, b0 - (torch.cumsum(c2, 0) - c2) + first[i], -1), v0
        hard = torch.nonzero(v < .99).squeeze(1)
        for i in hard.split(max(16000 // self.w // (len(self.nets) if self.kind == "mix" else 1), 8)):
            c2 = cnt[i]
            off = first[i] - (torch.cumsum(c2, 0) - c2)
            j, x = (self.mix if self.kind == "mix" else self.vote)(r[i], h[i], need[i], sq[i], af[i])
            b[i], v[i] = torch.where(j >= 0, j + off, -1), x
        return b, (cr, ch, kd), v

    def vote(self, r, h, need, sq, af):
        n, c = len(r), None
        cand = []
        for net, small in self.nets:
            j, c1, _ = C.pick_beam(net, r, h, need, sq, af, 5, self.w, inner=small, top=self.top)
            c = c1 if c1 is not None else c
            cand.append(j)
        cand = torch.stack(cand, 1)
        if c is None or not len(c[0]):
            return cand[:, 0], torch.zeros(n, device=dev)
        s, m = torch.nonzero(cand >= 0, as_tuple=True)
        key = torch.unique(s * len(c[0]) + cand[s, m])
        s, j = key // len(c[0]), key % len(c[0])
        n2 = need[s] - (c[2][j] != 0).long()
        val = torch.ones(len(j), device=dev)
        go = torch.nonzero(n2 > 0).squeeze(1)
        pad = lambda x, f: torch.cat([x[:, 1:], torch.full((len(x), 1), f, dtype=x.dtype, device=dev)], 1)  # noqa: E731
        if len(go):
            q, a = pad(sq[s[go]], 7), pad(af[s[go]], 127)
            tot = torch.zeros(len(go), device=dev)
            for net, small in self.nets:
                for k in torch.arange(len(go), device=dev).split(1000):
                    tot[k] += C.pick_beam(net, c[0][j[go[k]]], c[1][j[go[k]]], n2[go[k]], q[k], a[k], 4, 16, inner=small, top=self.top)[2]
            val[go] = tot / len(self.nets)
        k = C.argbest(s, val, n)
        return torch.where(k >= 0, j[k.clamp(min=0)], -1), torch.where(k >= 0, val[k.clamp(min=0)], 0.0)

    def mix(self, r, h, need, sq, af, depth=5):
        n, m = len(r), len(self.nets)
        fr, fh, root0, rem, ff = r, h, torch.arange(n, device=dev), need, None
        choice, val = torch.full((n,), -1, dtype=torch.long, device=dev), torch.zeros(n, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)

        def best_of(score, root, k):                               # indices of the k best per root
            z = torch.argsort(score, descending=True, stable=True)
            z = z[torch.argsort(root[z], stable=True)]
            c = torch.bincount(root, minlength=n)
            return z[torch.arange(len(z), device=dev) - (torch.cumsum(c, 0) - c)[root[z]] < k]

        for k in range(depth + 1):
            if not len(root0):
                break
            o, cr, ch, kd, _ = C.children(fr, fh, sq[root0, k])
            if not len(o):
                break
            root, crem = root0[o], rem[o] - (kd != 0).long()
            first = torch.arange(len(o), device=dev) if k == 0 else ff[o]
            q = torch.cat([sq[:, k + 1:6], torch.full((n, k), 7, dtype=torch.long, device=dev)], 1)
            mf = C.move_feats(cr, ch, q[root], 1)
            at = (crem - 1).clamp(min=0)[:, None]
            read = lambda net, z=None: torch.where((crem if z is None else crem[z]) <= 0, 1.0,  # noqa: E731
                                                   (C.child_values(net, root, cr, ch, af[:, k], q, False, mf) if z is None else
                                                    C.child_values(net, root[z], cr[z], ch[z], af[:, k], q, False, mf[z])).gather(1, at if z is None else at[z]).squeeze(1))
            sc = [read(x) for _, x in self.nets]
            mean = torch.stack(sc).mean(0)
            if k == depth:
                z = torch.unique(torch.cat([best_of(s, root, self.top) for s in sc]))
                leaf = torch.stack([read(net, z) for net, _ in self.nets]).mean(0)
                mean = torch.full_like(mean, -1.0)
                mean[z] = leaf
            b = C.argbest(root, mean, n)
            up = (b >= 0) & ~done
            choice[up], val[up] = first[b[up]], mean[b[up]]
            done[root[crem <= 0]] = True
            if k == depth:
                break
            sub = torch.nonzero(~done[root]).squeeze(1)
            if not len(sub):
                break
            key = (cr[sub].long() * C._HW[:20]).sum(1) + ch[sub] * C._HW[20] + crem[sub] * C._HW[21]
            key = key ^ (root[sub] * 0x9E3779B97F4A7C1)
            i = torch.argsort(key)
            kk = key[i]
            sub = sub[i[torch.cat([torch.ones(1, dtype=torch.bool, device=dev), kk[1:] != kk[:-1]])]]
            sub = sub[torch.unique(torch.cat([best_of(s[sub], root[sub], max(self.w // m, 1)) for s in sc]))]
            sub = sub[torch.argsort(root[sub], stable=True)]
            fr, fh, root0, rem, ff = cr[sub], ch[sub], root[sub], crem[sub], first[sub]
        return choice, val


def test():
    out, K = sys.argv[2], int(sys.argv[3])
    torch.cuda.set_per_process_memory_fraction(float(os.environ.get("TEAM_GB", "4")) / 16)
    torch.set_num_threads(1)
    T = torch.load(os.path.join(C.M6, "exact", "dev-truth.pt"), map_location=dev)
    E = os.path.join(C.M2, "error-anatomy")
    ids = torch.from_numpy(np.concatenate([np.load(os.path.join(E, f)) for f in ("worst.npy", "random.npy")])).to(dev)
    ep = ids.repeat_interleave(K)
    res = json.load(open(out)) if os.path.exists(out) else {}
    base = None
    for a in sys.argv[4:]:
        name, paths = a.split("=")
        kind, w = name.split("#")[0].split(":")
        if name not in res:
            team = Team([os.path.join(C.M6, p) for p in paths.split(",")], kind, int(w))
            t, e = time.time(), C.EVALS
            sq, at = C.make_sequences(T["g0"][ep], T["win"][ep], 308, 31005)
            win, first, pos, _ = C.play(team.pick, T["rows"][ep], T["hold"][ep], torch.full((len(ep),), 5, device=dev), sq, at, 300, 512)
            res[name] = {"nets": paths, "played": win.float().view(-1, K).mean(1).tolist(), "value": first.view(-1, K).mean(1).tolist(), "s": round(time.time() - t), "evals_per_move": round((C.EVALS - e) / pos.sum().item())}
            json.dump(res, open(out, "w"))
        y = np.array(res[name]["played"])
        base = y if base is None else base
        f = lambda s: f"{y[s].mean():.4f} ({(y - base)[s].mean():+.4f} ± {(y - base)[s].std() / len(y[s]) ** .5:.4f})"  # noqa: E731
        print(f"{name:14s} worst {f(slice(0, 150))} random {f(slice(150, 300))} | {res[name]['s']} s, {res[name]['evals_per_move']} evals per move | {paths}", flush=True)


if __name__ == "__main__":
    test()
