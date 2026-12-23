"""Bundle for the second refiner-B run (docs/REFINER_B2_20261224.md): raw refined material for the W5 game sets. Code, net, boards, hold, bag and pieces only; no game number, no result.
    build_refiner_b2.py   -> results/m2/colab/refiner_b2.tar.gz
Sets: cal, play, playhold (fit), heldplay, heldhold (test) for P_4 and P_5, and held for P_4 (P_5 of held is on file already); positions = results/m2/refit-w5/index-<set>-P<n>.npy."""
import os
import shutil
import sys
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_bundle as BB  # noqa: E402
import build_refiner_b as B1  # noqa: E402

CODE = [*B1.CODE, "m6_refine_b2.py"]


def main():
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
        O, out = os.path.join(BB.M2, "refit-w5"), {}
        for s in ("cal", "play", "playhold", "held", "heldplay", "heldhold"):
            z = np.load(os.path.join(O, s + ".npz"))
            for n in (4, 5):
                if s == "held" and n == 5:
                    continue
                i = np.load(os.path.join(O, f"index-{s}-P{n}.npy"))
                out |= {f"{s}_P{n}_rows": z["rows"][i].astype(np.int16), f"{s}_P{n}_hold": z["hold"][i].astype(np.int8), f"{s}_P{n}_bag": z["bag"][i].astype(np.int16), f"{s}_P{n}_win": z["win"][i].astype(np.int8),
                        f"{s}_P{n}_ix": i.astype(np.int32)}
        np.savez_compressed(os.path.join(d, "data", "refiner_b2.npz"), **out)
        print({k: v.shape[0] for k, v in out.items() if k.endswith("_rows")}, "after HOLD:", {k[:-5]: int((v >= 8).sum()) for k, v in out.items() if k.endswith("_hold")})
        BB.private(d)
        L = sorted(os.path.relpath(os.path.join(a, f), d).replace(os.sep, "/") for a, _, fs in os.walk(d) for f in fs)
        open(os.path.join(d, "SHA256.txt"), "w", newline="\n").writelines(f"{BB.sha(os.path.join(d, f))}  {f}\n" for f in L)

        def plain(t):
            t.uid = t.gid = 0
            t.uname = t.gname = ""
            t.mtime = 1_790_000_000
            return t
        name = os.path.join(BB.OUT, "refiner_b2.tar.gz")
        with tarfile.open(name, "w:gz") as t:
            for f in [*L, "SHA256.txt"]:
                t.add(os.path.join(d, f), arcname=f"refiner_b2/{f}", filter=plain)
        print(name, round(os.path.getsize(name) / 2 ** 20, 1), "MB,", len(L), "files; sha256", BB.sha(name))
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()
