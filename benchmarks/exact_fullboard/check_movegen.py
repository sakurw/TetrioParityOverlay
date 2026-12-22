"""CPU move generator (Rust) against gpu_movegen, child by child: check_movegen.py <exe> <tmp dir> [boards]"""
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gpu_movegen import GpuMoveGen  # noqa: E402

exe, tmp = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100_000
rng = np.random.default_rng(1)
rec = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
pool = np.fromfile(os.path.join(os.path.dirname(HERE), "results", "m2", "m5b-pool-1000000-boards.bin"), rec)["rows"]
pool = np.unique(pool[(pool[:, 20:] == 0).all(1)][:, :20], axis=0)
pool = pool[rng.permutation(len(pool))[:n]]
# synthetic: near-full rows, caves, T slots (random garbage with 1-3 empty cells per row under random stacks)
m = n // 2
syn = np.zeros((m, 20), np.uint16)
for y in range(20):
    k = rng.integers(1, 4, m)
    r = np.full(m, 1023)
    for j in range(3):
        r = np.where(j < k, r & ~(1 << rng.integers(0, 10, m)), r)
    dens = rng.integers(0, 1024, m) & rng.integers(0, 1024, m)
    top = rng.integers(4, 19, m)
    syn[:, y] = np.where(y < top - 4, r, np.where(y < top, dens, 0))
g = GpuMoveGen(max_jobs=1 << 16)
gen = torch.Generator(device="cuda").manual_seed(5)
walk = []                                   # boards met by random play on the GPU
x = torch.from_numpy(pool[:20000].astype(np.int16)).cuda()
for _ in range(8):
    c = g.expand(x, torch.randint(0, 7, (len(x),), device="cuda", generator=gen))
    x = c.rows[torch.randperm(len(c), device="cuda", generator=gen)[:20000]]
    walk.append(x.cpu().numpy().astype(np.uint16))
bad_total = 0
for name, b in (("pool", pool), ("synthetic", syn), ("walk", np.concatenate(walk))):
    b = b.astype("<u2")
    src, dst = os.path.join(tmp, "mg-in.bin"), os.path.join(tmp, "mg-out.bin")
    b.tofile(src)
    print(name, subprocess.run([exe, "expand", src, dst], capture_output=True, text=True, check=True).stdout.strip())
    cpu = np.fromfile(dst, np.dtype([("b", "<u4"), ("p", "<u4"), ("rows", "<u2", 20)]))
    cpu = np.concatenate([cpu["b"][:, None] * 7 + cpu["p"][:, None], cpu["rows"]], 1).astype(np.int32)
    t = torch.from_numpy(b.astype(np.int16)).cuda()
    parts = []
    for i in range(0, len(b), 20000):
        sub = t[i:i + 20000]
        k = len(sub)
        c = g.expand(sub, torch.arange(7, device="cuda").repeat(k), torch.arange(k, device="cuda").repeat_interleave(7))
        parts.append(np.concatenate([c.owner.cpu().numpy()[:, None] + 7 * i, c.rows.cpu().numpy()], 1).astype(np.int32))
    gpu = np.concatenate(parts)
    gpu = np.unique(gpu, axis=0)            # the GPU keeps T-spins that differ only in kind / height; boards decide here
    cs = np.unique(cpu, axis=0)
    diff = 0 if cs.shape == gpu.shape and (cs == gpu).all() else abs(len(cs) - len(gpu)) + 1
    print(name, "boards", len(b), "children cpu", len(cpu), "distinct", len(cs), "gpu distinct", len(gpu), "DIFF", diff,
          "T-spin children", int((cs[:, 0] % 7 == 5).sum()))
    if diff:
        both, n_ = np.unique(np.concatenate([cs, gpu]), axis=0, return_counts=True)
        for r in both[n_ == 1][:10]:
            where = "gpu only" if (gpu == r).all(1).any() else "cpu only"
            print("  ", where, "board", r[0] // 7, "piece", r[0] % 7, "child", r[1:].tolist(), "from", b[r[0] // 7].tolist())
    bad_total += diff
    os.remove(src); os.remove(dst)
print("RESULT", "identical" if not bad_total else "DIFFERENT")
