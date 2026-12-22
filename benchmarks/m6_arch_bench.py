"""Compares network shapes for M6 on a fixed supervised problem: fit the exact one-step backup (mean over reveals, max over
plays) of a trained net on self-play states. Reports error on held-out states, GPU speed and CPU latency.
Usage: <venv python> m6_arch_bench.py data <ckpt.pt> [--states 2000000]
       <venv python> m6_arch_bench.py fit <out.jsonl> <arch:width:depth[:emb]> [--updates 20000] [--batch 8192] [--mirror 1] [--mono none|min|prod] [--tfeat 1]"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

import m6_common as C
from m6_common import dev

a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
torch.cuda.set_per_process_memory_fraction(3.0 / 16)
torch.set_num_threads(2)
DATA = os.path.join(C.M6, "arch-data.pt")


if a[0] == "data":
    ck = torch.load(a[1], map_location=dev)
    net = C.load_net(a[1])
    rows, hold, g0, q, need = ck["env"]
    n, want = len(rows), opt("--states", 2_000_000)
    X = []
    while len(X) * n < want:
        X.append((rows, hold, g0, q))
        nx = []
        for ix in torch.arange(n, device=dev).split(8192):
            r_, h_, g_, q_ = rows[ix], hold[ix], g0[ix], q[ix]
            p = C.draw(C.tail(g_, q_))
            q2, g1 = torch.cat([q_[:, 1:], p[:, None]], 1), C.bag_after(g_, q_[:, 0])
            o, cr, ch, kd, ln = C.children(r_, h_, q_[:, 0])
            v = C.shift(C.child_values(net, o, cr, ch, g1, q2), kd, ln)
            lg = torch.logit(v[torch.arange(len(o), device=dev), need[ix][o] - 1].clamp(1e-6, 1 - 1e-6))
            ex = torch.rand(len(ix), device=dev) < 0.25
            lg = torch.where(ex[o], lg - 0.7 * torch.log(-torch.log(torch.rand(len(o), device=dev).clamp(1e-12, 1 - 1e-7))), lg)
            b = C.argbest(o, lg, len(ix))
            j = torch.randint(n, (len(ix),), device=dev)              # dead: continue from a random other game
            ok = b >= 0
            b = b.clamp(min=0)
            nx.append([torch.where(ok[:, None], cr[b], X[0][0][j]), torch.where(ok, ch[b], X[0][1][j]), torch.where(ok, g1, X[0][2][j]),
                       torch.where(ok[:, None], q2, X[0][3][j])])
        rows, hold, g0, q = (torch.cat([z[i] for z in nx]) for i in range(4))
    X = [torch.cat([x[i] for x in X]) for i in range(4)]
    Y = torch.cat([C.backup_full(net, *[x[i:i + 65536] for x in X]) for i in range(0, len(X[0]), 65536)])
    te = C.is_test(X[0]) if len(X[0]) < 1_000_000 else torch.cat([C.is_test(b) for b in X[0].split(500_000)])
    torch.save({"x": [x.cpu() for x in X], "y": Y.cpu(), "test": te.cpu()}, DATA)
    print("states", len(Y), "test", int(te.sum()), "mean", Y.mean(0).tolist())
    sys.exit()

out, spec = a[1], a[2].split(":")
z = torch.load(DATA)
X, Y, te = [x.to(dev) for x in z["x"]], z["y"].to(dev), z["test"].to(dev)
ho = torch.cat([C.held_out(b) for b in X[0].split(200_000)])
tr, ti = torch.nonzero(~ho).squeeze(1), torch.nonzero(te).squeeze(1)[:200_000]
UPD, B, MIR = opt("--updates", 20000), opt("--batch", 8192), opt("--mirror", 0)
torch.manual_seed(0)
net = C.Net(spec[0], int(spec[1]), int(spec[2]), emb=int(spec[3]) if len(spec) > 3 else 192, chan=int(spec[3]) if len(spec) > 3 else 24, mono=opt("--mono", "none"), tfeat=opt("--tfeat", 0)).to(dev)
opt_ = torch.optim.AdamW(net.parameters(), lr=opt("--lr", 1e-3), weight_decay=1e-5, fused=True)
sch = torch.optim.lr_scheduler.OneCycleLR(opt_, opt("--lr", 1e-3), UPD, pct_start=0.05, final_div_factor=100)
t0 = time.time()


@torch.no_grad()
def test():
    p = torch.cat([torch.sigmoid(net(*[x[i] for x in X])) for i in ti.split(65536)])
    e = p - Y[ti]
    mid = (Y[ti] > .05) & (Y[ti] < .95)
    return {"mae": [round(v, 5) for v in e.abs().mean(0).tolist()], "bias": [round(v, 5) for v in e.mean(0).tolist()], "mae_mid": round(e.abs()[mid].mean().item(), 5),
            "rmse": round(e.square().mean().sqrt().item(), 5), "mono": C.violations(p)}


for u in range(UPD):
    i = tr[torch.randint(len(tr), (B,), device=dev)]
    x = [v[i] for v in X]
    if MIR and u % 2:
        x = C.mirror(*x)
    loss = F.binary_cross_entropy_with_logits(net(*x), Y[i])
    opt_.zero_grad(set_to_none=True); loss.backward(); opt_.step(); sch.step()
    if u + 1 in (UPD // 4, UPD // 2):
        print(a[2], u + 1, round(time.time() - t0), test(), flush=True)
r = {"spec": a[2], "updates": UPD, "batch": B, "mirror": MIR, "mono_mode": opt("--mono", "none"), "tfeat": opt("--tfeat", 0), "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "fit_s": round(time.time() - t0), **test()}
# GPU speed of inference and of a training step, best of several (the GPU is shared)
i = torch.arange(65536, device=dev)
ts, tt = [], []
for _ in range(12):
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        net(*[x[i] for x in X])
    torch.cuda.synchronize(); ts.append(time.time() - t)
    t = time.time(); F.binary_cross_entropy_with_logits(net(*[x[i[:B]] for x in X]), Y[i[:B]]).backward(); torch.cuda.synchronize(); tt.append(time.time() - t)
r |= {"evals_M_s_best": round(65536 / min(ts) / 1e6, 2), "evals_M_s_median": round(65536 / sorted(ts)[6] / 1e6, 2), "train_k_s_best": round(B / min(tt) / 1e3)}
if opt("--save", ""):
    torch.save({"cfg": net.cfg, "ema": net.state_dict()}, opt("--save", ""))
print(json.dumps(r), flush=True)
open(out, "a").write(json.dumps(r) + "\n")
