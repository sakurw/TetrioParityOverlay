"""CPU reference (no GPU) of the move features (t_feat, look_feat) and of the values of the nets that use them, for the C# runtime.
m6_common.py itself is executed on the CPU; only its GPU move generator is replaced by EdgeVerify fullboard-expand with the children
sorted into the order of the GPU generator (rotation, leftmost column, highest first), because look_feat keeps every k-th child.

Usage: <venv python> queue_look_reference.py feats <EdgeVerify.exe built with the TETR.IO I kicks> <out.bin> [--n 12000] [--seed 1]
           random states: boards of results/m2/m6/starts.npz after 0..2 random moves, any hold (also just stored), hidden pieces
           record: rows u16[20], hold u8, queue u8[5] (7 = not visible), t_feat + look_feat as 51 bfloat16
       <venv python> queue_look_reference.py values <EdgeVerify.exe> <checkpoint.pt> <out prefix> [--step 14]
           the start states of queue_runtime_fixtures.py: -mode0, -mode1-all (one exact backup of all children) and
           -beam8d3, -beam8d3-zero (pick_beam for n = 1..5; zero: a beam that dies before its last ply counts as 0),
           -beam8d3-small-zero (the proxy net of the checkpoint ranks, the net values all final positions)
       <venv python> queue_look_reference.py tiny <EdgeVerify.exe> <Fixtures/queue/tiny-look>
       <venv python> queue_look_reference.py starts <out.bin>
           evaluation starts for `ContinuationRuntime.Bench search`: rows u16[20], hold i8, bag i16 (with the current piece),
           6 pieces i8, group u8 (0 real, 1 pool_high, 2 pool_easy), weight f32 (real: number of replay positions it stands for)
"""
import array
import contextlib
import os
import subprocess
import sys
import tempfile
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
THREADS = 4
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


class Moves:
    """GpuMoveGen.expand on the CPU, same children in the same order."""

    def __init__(self, exe):
        sys.path.insert(0, HERE)
        from importlib import util
        spec = util.spec_from_file_location("tables", os.path.join(HERE, "gpu_movegen", "tables.py"))
        tables = util.module_from_spec(spec)
        spec.loader.exec_module(tables)
        self.exe, self.tmp, self.shape = exe, tempfile.mkdtemp(), {}
        for p in range(7):
            for r in range(3, -1, -1):                                    # equal shapes: the smallest rotation wins
                c = [tuple(map(int, x)) for x in tables.cells(p, r)]
                x0, y0 = min(x for x, _ in c), min(y for _, y in c)
                self.shape[p, frozenset((x - x0, y - y0) for x, y in c)] = r, y0

    def run(self, rows, piece):
        """One process call: owner, child records."""
        rec = np.zeros(len(piece), REC)
        rec["rows"][:, :20], rec["hold"], rec["bag"] = rows, 7, 1 << piece
        a, b = os.path.join(self.tmp, "in.bin"), os.path.join(self.tmp, "out.bin")
        rec.tofile(a)
        subprocess.run([self.exe, "fullboard-expand", a, b, str(THREADS)], check=True, capture_output=True)
        w = array.array("i")
        with open(b, "rb") as f:
            w.frombytes(f.read())
        at, first, count = 4, [], []
        for _ in range(len(rec)):
            n = w[at + 1]
            first.append(at + 2)
            count.append(n)
            at += 2 + 22 * n
        assert at == len(w)
        d, first, count = np.frombuffer(w, np.int32), np.array(first), np.array(count)
        o = np.repeat(np.arange(len(rec)), count)
        j = np.arange(len(o)) - np.repeat(np.cumsum(count) - count, count)
        c = np.ascontiguousarray(d[(first[o] + 22 * j)[:, None] + np.arange(22)]).view(CH).reshape(-1)
        keep = c["action"] == 0
        return o[keep], c[keep]

    def expand(self, rows, piece, board=None, with_rows=True):
        r = (rows if board is None else rows[board]).numpy().astype(np.uint16)
        p = piece.numpy()
        key = np.ascontiguousarray(np.concatenate([r, p[:, None].astype(np.uint16)], 1)).view(np.dtype((np.void, 42))).reshape(-1)
        _, one, back = np.unique(key, return_index=True, return_inverse=True)
        parts = [self.run(r[k], p[k]) for k in np.array_split(one, max(1, len(one) // 400_000))]
        base = np.cumsum([0] + [len(k) for k in np.array_split(one, len(parts))])
        o, c = np.concatenate([a + b for (a, _), b in zip(parts, base)]), np.concatenate([x for _, x in parts])
        if with_rows:
            rank = np.zeros(len(c), np.int64)
            add = c["rows"][:, :20] & ~r[one][o]
            ks = c["kind"] == 0
            for i in np.nonzero(ks)[0]:
                cells = [(x, y) for y in np.nonzero(add[i])[0].tolist() for x in range(10) if add[i, y] >> x & 1]
                x0, y0 = min(x for x, _ in cells), min(y for _, y in cells)
                rot, low = self.shape[int(c["placed"][i]), frozenset((x - x0, y - y0) for x, y in cells)]
                rank[i] = (rot * 10 + x0) * 64 + 40 - (y0 - low)
            z = np.lexsort((rank, o))
            o, c = o[z], c[z]
        num = np.bincount(o, minlength=len(one))
        start = np.cumsum(num) - num
        cnt = num[back]
        own = np.repeat(np.arange(len(p)), cnt)
        src = start[back][own] + np.arange(len(own)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        c = c[src]
        cells = lambda x: np.bitwise_count(x[:, :20].astype(np.uint16)).sum(1).astype(int)  # noqa: E731
        t = lambda x, d: torch.from_numpy(np.ascontiguousarray(x).astype(d))  # noqa: E731
        return types.SimpleNamespace(owner=t(own, np.int64), rows=t(c["rows"][:, :20], np.int16), kind=t(c["kind"], np.uint8),
                                     lines=t((cells(r)[own] + 4 - cells(c["rows"])) // 10, np.uint8), maxy=t(c["maxy"], np.int64), count=t(cnt, np.int64))


def load_common(exe):
    torch.set_num_threads(THREADS)
    src = open(os.path.join(HERE, "m6_common.py"), encoding="utf-8").read()
    for a, b in (('dev = torch.device("cuda")', 'dev = torch.device("cpu")'), ("from gpu_movegen import GpuMoveGen", "GpuMoveGen = None")):
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    C = types.ModuleType("m6_common_cpu")
    C.__file__ = os.path.join(HERE, "m6_common.py")
    exec(compile(src, C.__file__, "exec"), C.__dict__)
    C._gen = Moves(exe)
    return C


def plain_fp32(C):
    """No autocast, no 16-bit inputs (the logarithms of look_feat stay rounded as in training)."""
    torch.autocast = lambda *a, **k: contextlib.nullcontext()
    for k in ("ROWBITS", "YB", "EYE8", "EYE20", "BAGF"):
        setattr(C, k, getattr(C, k).float())
    C.BAGF = torch.cat([C.BAGF[:, :7], C.POP[:, None] / 7], 1)
    f = C.move_feats
    C.move_feats = lambda *a: f(*a).float()


def feats(exe, out):
    C, n, rng = load_common(exe), opt("--n", 12000), np.random.default_rng(opt("--seed", 1))
    s = np.load(os.path.join(HERE, "results", "m2", "m6", "starts.npz"))
    real = np.concatenate([s["real_rows"], s["pool_high_rows"], s["pool_easy_rows"]])
    pool = np.concatenate([real[rng.integers(0, len(real), n // 2)], s["train_rows"][rng.integers(0, len(s["train_rows"]), n - n // 2)]])
    rows = torch.from_numpy(pool.astype(np.int16))
    for ply in range(2):
        c = C._gen.expand(rows, torch.from_numpy(rng.integers(0, 7, n)))
        first = torch.cumsum(c.count, 0) - c.count
        go = torch.from_numpy(rng.random(n) < .6) & (c.count > 0)
        pick = (first + (torch.from_numpy(rng.random(n)) * c.count).long())[go]
        rows[go] = c.rows[pick]
    hold, q = rng.integers(0, 8, n), rng.integers(0, 7, (n, 5))
    hold = np.where(rng.random(n) < .1, 8 + hold % 7, hold)               # just stored
    want = rng.random(n) < .5                                             # the second T comes at 2..4
    hold[want] = np.where(rng.random(want.sum()) < .15, 13, 5)
    q[want] = np.where(q[want] == 5, 0, q[want])
    q[want, rng.integers(1, 4, want.sum())] = 5
    seen = np.where(rng.random(n) < .5, 5, rng.integers(0, 6, n))
    q[np.arange(5)[None] >= seen[:, None]] = 7
    f = []
    for i in range(0, n, 500):
        b = slice(i, i + 500)
        f.append(C.move_feats(rows[b], torch.from_numpy(hold[b]), torch.from_numpy(q[b]), 1))
        print(i, flush=True)
    f = torch.cat(f)
    rec = np.zeros(n, [("rows", "<u2", 20), ("hold", "u1"), ("q", "u1", 5), ("f", "<u2", 51)])
    rec["rows"], rec["hold"], rec["q"], rec["f"] = rows.numpy(), hold, q, f.view(torch.uint16).numpy()
    rec.tofile(out)
    l = f[:, 24:].float()
    print("states", n, "look-ahead", int((l[:, 12:24].sum(1) > 0).sum()), "by deadline", l[:, 12:24].view(n, 3, 4).sum(0).tolist())


def values(exe, path, out):
    C = load_common(exe)
    plain_fp32(C)
    sys.path.insert(0, HERE)
    sys.modules["m6_common"] = C
    from queue_runtime_fixtures import m6_values, starts
    net = C.load_net(path)
    s, win, after = starts()
    sel = np.arange(0, len(s), opt("--step", 14))

    def save(name, v):
        np.asarray(v, "<f4").tofile(f"{out}-{name}.f32")
        print(name, v.shape, np.asarray(v).mean(0).round(4).tolist(), flush=True)

    for sym in (False, True) if "--sym" in sys.argv else (False,):
        for name, v in zip(("mode0", "mode1-all"), m6_values(C, net, sel, sym)):
            save("sym-" * sym + name, v)
    rows, hold = torch.from_numpy(s["rows"][sel].astype(np.int16)), torch.from_numpy(s["hold"][sel].astype(np.int64))
    sq, af = torch.from_numpy(win[sel]), torch.from_numpy(after[sel])
    children, plies = C.children, []

    def counted(*a):
        c = children(*a)
        if sys._getframe(1).f_code.co_name == "pick_beam":                # not the calls of look_feat
            plies.append(len(c[0]))
        return c

    C.children = counted
    ck = torch.load(path, map_location="cpu", weights_only=True)
    small = C.Net(**ck["pcfg"]).eval() if "proxy" in ck else None
    if small is not None:
        small.load_state_dict(ck["proxy"])
    val, zero, two = np.zeros((3, len(sel), 5))
    for i in range(len(sel)):
        for n in range(1, 6):
            b = slice(i, i + 1)
            a = net, rows[b], hold[b], torch.full((1,), n), sq[b], af[b], 3, 8
            plies.clear()
            v = C.pick_beam(*a)[2].item()
            val[i, n - 1], zero[i, n - 1] = v, 0 if v < 1 and plies[-1] == 0 else v
            if small is not None:
                plies.clear()
                v = C.pick_beam(*a, inner=small, top=10 ** 6)[2].item()
                two[i, n - 1] = 0 if v < 1 and plies[-1] == 0 else v
    save("beam8d3", val)
    save("beam8d3-zero", zero)
    if small is not None:
        save("beam8d3-small-zero", two)


def tiny(exe, out):
    """A small random net with every input, exported to `out` (tiny-look), and its values."""
    C = load_common(exe)
    sys.path.insert(0, HERE)
    from export_queue_net import export
    torch.manual_seed(12)
    net = C.Net("row", 32, 2, ["any", "tsd"], emb=2, mono="prod", tfeat=1, look=1)
    with torch.no_grad():
        net.out.weight.mul_(4)
    small = C.Net("mlp", 32, 2, ["any", "tsd"], mono="prod", tfeat=1, look=1)
    torch.save({"cfg": net.cfg, "ema": net.state_dict(), "pcfg": small.cfg, "proxy": small.state_dict()}, out + ".pt")
    export(out + ".pt", out)
    sys.argv.append("--sym")
    values(exe, out + ".pt", out)
    os.remove(out + ".pt")


def export_starts(out):
    s = np.load(os.path.join(HERE, "results", "m2", "m6", "starts.npz"))
    for g, name in enumerate(("real", "pool_high", "pool_easy")):
        r = np.zeros(len(s[name + "_w"]), [("rows", "<u2", 20), ("hold", "i1"), ("bag", "<i2"), ("win", "i1", 6), ("group", "u1"), ("w", "<f4")])
        r["rows"], r["hold"], r["bag"], r["win"], r["group"], r["w"] = (*(s[f"{name}_{k}"] for k in ("rows", "hold", "bag0", "win")), g, s[name + "_w"])
        with open(out, "ab" if g else "wb") as f:
            f.write(r.tobytes())


if __name__ == "__main__":
    {"feats": feats, "values": values, "tiny": tiny, "starts": export_starts}[sys.argv[1]](*[a for i, a in enumerate(sys.argv[2:]) if not a.startswith("--") and not sys.argv[1 + i].startswith("--")])
