"""Small CPU network that orders moves in the exact solver (it never changes a value, only the order of the search).

Distilled from a value net with next pieces (m5e / m6, inputs board, hold, bag, 5 next): student = sums of tables over
3x3 cell patterns and row patterns + hold / bag / queue tables -> 32 -> 16 -> 5 logits. src/net.rs reads the raw file.
Usage: python train_order.py gen <teacher.pt> <data folder> [--minutes M] [--gb G]
       python train_order.py train <data folder> <out.f32> [--minutes M] [--gb G]
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import m6_common as C  # noqa: E402

args = sys.argv[1:]


def opt(k, d):
    return float(args[args.index(k) + 1]) if k in args else d


MIN, GB = opt("--minutes", 8), opt("--gb", 1.5)
dev = C.dev
torch.cuda.set_per_process_memory_fraction(GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
D = 32


class Order(nn.Module):
    def __init__(self):
        super().__init__()
        self.pat = nn.EmbeddingBag(8 * 512, D, mode="sum")
        self.row = nn.EmbeddingBag(20 * 1024, D, mode="sum")
        self.ctx = nn.EmbeddingBag(8 + 128 + 5 * 8, D, mode="sum")      # hold, bag set after the window, queue (7 = unknown)
        for e in (self.pat, self.row, self.ctx):
            nn.init.normal_(e.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(D))
        self.l1 = nn.Linear(D, 16)
        self.l2 = nn.Linear(16, 5)

    def forward(self, rows, hold, bag, q):
        occ = (rows.long()[:, :, None] >> C.BITS) & 1                   # [N, 20, 10]
        n = len(rows)
        occ = torch.cat([torch.ones(n, 1, 10, dtype=torch.long, device=dev), occ, torch.zeros(n, 2, 10, dtype=torch.long, device=dev)], 1)
        col = occ[:, :21] | occ[:, 1:22] << 1 | occ[:, 2:23] << 2       # vertical triples starting at y = -1..19
        p = col[:, :, :8] | col[:, :, 1:9] << 3 | col[:, :, 2:10] << 6
        x = self.pat((p + torch.arange(8, device=dev) * 512).flatten(1))
        x = x + self.row(rows.long() + torch.arange(20, device=dev) * 1024)
        x = x + self.ctx(torch.cat([hold[:, None] & 7, 8 + bag[:, None], 136 + q + torch.arange(5, device=dev) * 8], 1)) + self.bias
        x = F.relu(x)
        return self.l2(F.relu(self.l1(x)))


def generate(teacher_path, folder, minutes):
    """Children of positions met by noisy play from replay states, with the teacher's values. One .npz per 200 steps."""
    if f"{os.sep}m6{os.sep}" in teacher_path or "/m6/" in teacher_path:
        teacher = C.load_net(teacher_path)
    else:
        teacher = C.Net().to(dev)
        teacher.load_m5e(teacher_path)
        teacher.eval()
    rec = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
    pop = np.fromfile(os.path.join(C.M2, "exact-fullboard", "population.bin"), rec)
    top = 20 - (pop["rows"][:, ::-1] != 0).argmax(1)
    pop = pop[top >= 8]
    P, H = torch.from_numpy(pop["rows"].astype(np.int16)), torch.from_numpy(pop["hold"].astype(np.int64))
    B, t0, step, buf = 4096, time.time(), 0, []
    seed = len(os.listdir(folder))
    torch.manual_seed(1000 + seed)
    st = None
    while time.time() - t0 < minutes * 60:
        if st is None or step % 10 == 0:
            i = torch.randint(0, len(P), (B,))
            rows, hold = P[i].to(dev), H[i].to(dev)
            g0 = torch.randint(1, 128, (B,), device=dev)
            cur = C.draw(g0)
            g1 = C.bag_after(g0, cur)
            q = C.draw_queue(g1)
            st = True
        o, cr, ch, kd, ln = C.children(rows, hold, cur)
        keep = (torch.rand(len(o), device=dev) < 30000 / max(len(o), 1)) | (kd != 0)
        o, cr, ch, kd = o[keep], cr[keep], ch[keep], kd[keep]
        y = C.child_values(teacher, o, cr, ch, g1, q)[:, :5].float()
        buf.append([v.cpu().numpy() for v in (cr, ch.to(torch.uint8), q[o].to(torch.uint8), C.tail(g1, q)[o].to(torch.uint8), torch.logit(y.clamp(1e-6, 1 - 1e-6)).half())])
        u = torch.rand(len(o), device=dev) * torch.where(torch.rand(B, device=dev) < 0.7, 0.05, 3.)[o] + y.mean(1)
        b = C.argbest(o, u, B)
        ok = b >= 0
        b = b[ok]
        step += 1
        if step % 200 == 0:
            np.savez(os.path.join(folder, f"part-{seed}-{step}.npz"), **{k: np.concatenate([x[j] for x in buf]) for j, k in enumerate(("rows", "hold", "q", "bag", "y"))})
            buf = []
            print(f"{(time.time() - t0) / 60:.1f}m step {step}", flush=True)
        m = len(b)
        if m < B // 4:
            st = None
            continue
        rows, hold, cur, q0, g1n = cr[b], ch[b], q[ok, 0], q[ok], g1[ok]
        b5 = C.tail(g1n, q0)
        g1 = C.bag_after(g1n, cur)
        q = torch.cat([q0[:, 1:], C.draw(b5)[:, None]], 1)
        if m < B:
            r = torch.cat([torch.arange(m, device=dev), torch.randint(0, m, (B - m,), device=dev)])
            rows, hold, cur, g1, q = rows[r], hold[r], cur[r], g1[r], q[r]


def train(folder, out_path, minutes):
    files = sorted(os.listdir(folder))
    parts = [np.load(os.path.join(folder, f)) for f in files]
    d = {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in ("rows", "hold", "q", "bag", "y")}
    N = len(d["rows"])
    val = N - 200000
    print("samples", N, flush=True)
    net = Order().to(dev)
    opt_ = torch.optim.Adam(net.parameters(), 4e-3)
    t0, step, B, run = time.time(), 0, 32768, 0.

    def batch(i):
        return [d[k][i].to(dev) for k in ("rows", "hold", "q", "bag", "y")]

    def loss_of(r, h, q, bag, y, cut):
        q = torch.where(torch.arange(5, device=dev) < (cut[:, None] + 1).clamp(max=5), q.long(), 7)
        bag = torch.where(cut >= 4, bag.long(), 0)
        out, y = net(r, h.long(), bag, q), torch.sigmoid(y.float())
        return F.binary_cross_entropy_with_logits(out, y) - F.binary_cross_entropy(y, y)

    while True:
        el = (time.time() - t0) / 60
        if el > minutes:
            break
        for g in opt_.param_groups:
            g["lr"] = 4e-3 * min(1, (step + 1) / 300) * (0.5 + 0.5 * np.cos(np.pi * el / minutes)) + 1e-5
        i = torch.randint(0, val, (B,))
        x = batch(i)
        loss = loss_of(*x, torch.randint(0, 9, (B,), device=dev))
        opt_.zero_grad()
        loss.backward()
        opt_.step()
        run += loss.detach()
        step += 1
        if step % 1000 == 0:
            with torch.no_grad():
                v = np.mean([float(loss_of(*batch(torch.arange(a, a + 50000)), torch.full((50000,), 8, device=dev))) for a in range(val, N, 50000)])
            print(f"{el:5.1f}m step {step} train {float(run) / 1000:.4f} held out (full queue) {v:.4f}", flush=True)
            run = 0.
            save(net, d, out_path)
    save(net, d, out_path)


@torch.no_grad()
def save(net, d, path):
    pat, row, bias = net.pat.weight.clone(), net.row.weight.clone(), net.bias.clone()
    # pattern 0 is skipped in Rust: fold it into the bias
    for w, a, b, reps in ((pat, 8, 512, 21), (row, 20, 1024, 1)):
        z = w.view(a, b, D)[:, 0].clone()
        w.view(a, b, D).sub_(z[:, None])
        bias += reps * z.sum(0)
    parts = [pat, row, net.ctx.weight, bias, net.l1.weight, net.l1.bias, net.l2.weight, net.l2.bias]
    np.concatenate([p.float().cpu().numpy().ravel() for p in parts]).astype("<f4").tofile(path)
    r, h, q, b = (d[k][-256:].to(dev) for k in ("rows", "hold", "q", "bag"))
    np.savez(path + ".ref.npz", rows=r.cpu().numpy(), hold=h.cpu().numpy(), bag=b.cpu().numpy(), q=q.cpu().numpy(), out=net(r, h.long(), b.long(), q.long()).cpu().numpy())


if args[0] == "gen":
    os.makedirs(args[2], exist_ok=True)
    generate(args[1], args[2], MIN)
else:
    train(args[1], args[2], MIN)
