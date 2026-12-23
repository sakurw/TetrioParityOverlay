"""Bundle for the refiner-B experiment (docs/REFINER_B_20261224.md) on a rented GPU: code, net, boards and pieces only. Uses the privacy check of build_bundle.py; nothing is uploaded here.
    build_refiner_b.py       -> results/m2/colab/refiner_b.tar.gz
In the bundle: benchmarks/ (engine code, run15, the mix file), prelude.py, data/refiner_b.npz with P5_* (766 positions), P2_*, P3_* (truth audit, exact middle values): rows, hold, bag
(set just before win[1] is drawn), win, and for the audit the row number in audit.npz. No game number, no result of any player, no exact value."""
import os
import shutil
import sys
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_bundle as BB  # noqa: E402

CODE = ["m6_common.py", "m6_fast.py", "m6_refine.py", "m6_refine_player.py", "m6_refine_b.py", "gpu_movegen/__init__.py", "gpu_movegen/movegen.py", "gpu_movegen/tables.py", "gpu_movegen/kernel.cu",
        "m6_kernels/__init__.py", "m6_kernels/m6_fast.cu", "m6_refine_kernels/refine.cu", "results/m2/m6/exact/run15-best-30min.pt", "results/m2/app-model/reliability.json"]


def main():
    os.makedirs(BB.OUT, exist_ok=True)
    d = tempfile.mkdtemp(prefix="bundle-")
    try:
        os.makedirs(os.path.join(d, "data"))
        for f in CODE:
            q = os.path.join(d, "benchmarks", f)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            shutil.copyfile(os.path.join(BB.B, f), q)
            for a, b in BB.PATCH.get(f, []):
                s = open(q, encoding="utf-8").read()
                assert s.count(a) == 1, (f, a)
                open(q, "w", encoding="utf-8", newline="\n").write(s.replace(a, b))
        shutil.copyfile(os.path.join(HERE, "prelude.py"), os.path.join(d, "prelude.py"))
        P = np.load(os.path.join(BB.M2, "m6", "refine-player2", "positions.npz"))
        A = np.load(os.path.join(BB.M2, "truth-audit", "audit.npz"))
        out = {"P5_rows": P["rows"].astype(np.int16), "P5_hold": P["hold"].astype(np.int8), "P5_bag": P["bag"].astype(np.int16), "P5_win": P["win"].astype(np.int8)}
        for n in (2, 3):
            k = np.nonzero((A["hi"][:, n - 1] - A["lo"][:, n - 1] <= 1e-4) & A["mid"][:, n - 1])[0]
            out |= {f"P{n}_rows": A["rows"][k].astype(np.int16), f"P{n}_hold": A["hold"][k].astype(np.int8), f"P{n}_bag": A["before"][k].astype(np.int16), f"P{n}_win": A["win"][k].astype(np.int8), f"P{n}_ix": k.astype(np.int32)}
        np.savez_compressed(os.path.join(d, "data", "refiner_b.npz"), **out)
        print({k: v.shape for k, v in out.items()})
        BB.private(d)
        L = sorted(os.path.relpath(os.path.join(a, f), d).replace(os.sep, "/") for a, _, fs in os.walk(d) for f in fs)
        open(os.path.join(d, "SHA256.txt"), "w", newline="\n").writelines(f"{BB.sha(os.path.join(d, f))}  {f}\n" for f in L)

        def plain(t):
            t.uid = t.gid = 0
            t.uname = t.gname = ""
            t.mtime = 1_790_000_000
            return t
        name = os.path.join(BB.OUT, "refiner_b.tar.gz")
        with tarfile.open(name, "w:gz") as t:
            for f in [*L, "SHA256.txt"]:
                t.add(os.path.join(d, f), arcname=f"refiner_b/{f}", filter=plain)
        print(name, round(os.path.getsize(name) / 2 ** 20, 1), "MB,", len(L), "files; sha256", BB.sha(name))
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
