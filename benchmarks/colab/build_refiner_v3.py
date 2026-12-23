"""Bundle for the refined values of v3's tall positions (rule: results/refined-v3-rule-20261224.json). Code, net, boards, hold, bag and pieces only.
    build_refiner_v3.py   -> results/m2/colab/refiner_v3.tar.gz
Sets v3_P2 .. v3_P5: the 785 positions of results/m2/acceptance-v3/states49.bin with lowest column 6 or more (index in v3_Pn_ix). v3 is reported; no game, result, weight or file name goes in."""
import os
import shutil
import sys
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_bundle as BB  # noqa: E402
import build_refiner_b2 as B2  # noqa: E402


def main():
    d = tempfile.mkdtemp(prefix="bundle-")
    try:
        os.makedirs(os.path.join(d, "data"))
        for f in B2.CODE:
            q = os.path.join(d, "benchmarks", f)
            os.makedirs(os.path.dirname(q), exist_ok=True)
            shutil.copyfile(os.path.join(BB.B, f), q)
            for a, b in BB.PATCH.get(f, []):
                s = open(q, encoding="utf-8").read()
                assert s.count(a) == 1, (f, a)
                open(q, "w", encoding="utf-8", newline="\n").write(s.replace(a, b))
        shutil.copyfile(os.path.join(HERE, "prelude.py"), os.path.join(d, "prelude.py"))
        V = os.path.join(BB.M2, "acceptance-v3")
        b, band = np.fromfile(os.path.join(V, "states49.bin"), np.uint8).reshape(-1, 49), np.load(os.path.join(V, "states.npz"))["band"]
        i = np.nonzero(band >= 1)[0]
        out = {}
        for n in (2, 3, 4, 5):
            out |= {f"v3_P{n}_rows": np.ascontiguousarray(b[i, :40]).view("<u2").astype(np.int16), f"v3_P{n}_hold": b[i, 40].astype(np.int8), f"v3_P{n}_bag": b[i, 48].astype(np.int16), f"v3_P{n}_win": b[i, 41:47].astype(np.int8), f"v3_P{n}_ix": i.astype(np.int32)}
        np.savez_compressed(os.path.join(d, "data", "refiner_v3.npz"), **out)
        print(len(i), "positions, after HOLD", int((b[i, 40] >= 8).sum()))
        BB.private(d)
        L = sorted(os.path.relpath(os.path.join(a, f), d).replace(os.sep, "/") for a, _, fs in os.walk(d) for f in fs)
        open(os.path.join(d, "SHA256.txt"), "w", newline="\n").writelines(f"{BB.sha(os.path.join(d, f))}  {f}\n" for f in L)

        def plain(t):
            t.uid = t.gid = 0
            t.uname = t.gname = ""
            t.mtime = 1_790_000_000
            return t
        name = os.path.join(BB.OUT, "refiner_v3.tar.gz")
        with tarfile.open(name, "w:gz") as t:
            for f in [*L, "SHA256.txt"]:
                t.add(os.path.join(d, f), arcname=f"refiner_v3/{f}", filter=plain)
        print(name, round(os.path.getsize(name) / 2 ** 20, 1), "MB; sha256", BB.sha(name))
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
