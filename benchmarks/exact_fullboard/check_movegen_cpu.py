"""CPU move generator (Rust) against the C# reference `EdgeVerify fullboard-expand`, child by child, without a GPU.
    python check_movegen_cpu.py <solver.exe> <EdgeVerify.exe> <tmp dir> [synthetic boards] [threads]"""
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
exe, ref, tmp = sys.argv[1:4]
m, threads = (int(sys.argv[k]) if len(sys.argv) > k else d for k, d in ((4, 100000), (5, 1)))
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
text = open(os.path.join(HERE, "check_movegen.py"), encoding="utf-8").read()
ns = {"np": np, "os": os, "n": 2 * m, "HERE": HERE}
exec(text[text.index("rng = np.random"):text.index("g = GpuMoveGen(")], ns)      # the same boards as the GPU check
bad = 0
for name, b in (("pool", ns["pool"][:m // 2]), ("synthetic", ns["syn"])):
    total = nt = diff = 0
    for at in range(0, len(b), 10000):
        x = b[at:at + 10000].astype("<u2")
        src, dst = os.path.join(tmp, f"mgc-{os.getpid()}.in"), os.path.join(tmp, f"mgc-{os.getpid()}.out")
        x.tofile(src)
        subprocess.run([exe, "expand", src, dst], check=True, stdout=subprocess.DEVNULL)
        a = np.fromfile(dst, np.dtype([("b", "<u4"), ("p", "<u4"), ("rows", "<u2", 20)]))
        cpu = np.concatenate([(a["b"] * 7 + a["p"])[:, None], a["rows"]], 1).astype(np.int32)
        r = np.zeros(len(x), REC)
        r["rows"][:, :20], r["hold"], r["bag"] = x, 7, 127
        r.tofile(src)
        subprocess.run([ref, "fullboard-expand", src, dst, str(threads)], check=True, stdout=subprocess.DEVNULL)
        d = np.fromfile(dst, np.uint8)
        os.remove(src), os.remove(dst)
        keep, pos, own = np.ones(len(d), bool), 16, []
        keep[:16] = False
        for k in range(len(x)):
            i, c = np.frombuffer(d[pos:pos + 8].tobytes(), "<i4")
            assert i == k
            keep[pos:pos + 8] = False
            own.append(int(c))
            pos += 8 + 88 * int(c)
        assert pos == len(d)
        ch = d[keep].view(CH)
        o = np.repeat(np.arange(len(x)), own)
        u = ch["action"] == 0
        cs = np.concatenate([(o[u] * 7 + ch["placed"][u])[:, None], ch["rows"][u][:, :20]], 1).astype(np.int32)
        cpu, cs = np.unique(cpu, axis=0), np.unique(cs, axis=0)
        total += len(cs)
        nt += int((cs[:, 0] % 7 == 5).sum())
        if cpu.shape != cs.shape or not (cpu == cs).all():
            both, k = np.unique(np.concatenate([cpu, cs]), axis=0, return_counts=True)
            diff += int((k == 1).sum())
            for q in both[k == 1][:3]:
                print("  only in", "C#" if (cs == q).all(1).any() else "Rust", "piece", q[0] % 7, "child", q[1:].tolist(), "from", x[q[0] // 7].tolist())
    print(name, "boards", len(b), "distinct children C#", total, "T-spin children", nt, "differences", diff, flush=True)
    bad += diff
print("RESULT", "identical" if not bad else "DIFFERENT")
