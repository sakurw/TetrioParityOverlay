"""CPU reference (no GPU) for the second net of the C# runtime, the other T-spin quantities (m6_evals.py, "evals41"). The functions of
m6_evals.py (decode_log, after_move, EvalNet) and m6_common.pick_beam are used as they are, in fp32; moves: see queue_look_reference.py.

Usage: <venv python> queue_metrics_reference.py <EdgeVerify.exe with the TETR.IO I kicks> <P net checkpoint.pt> <evals checkpoint.pt> <out prefix> [--step 14]
       <venv python> queue_metrics_reference.py <EdgeVerify.exe> tiny <Fixtures/queue/tiny-look> <Fixtures/queue/tiny-metrics>      small random net, exported too
Files: <prefix>-states.bin   500 positions after a move: rows u16[20], hold u8, g0 u8, queue u8[5] (7 = hidden), raw f32[41], decoded f32[41]
       <prefix>-roots.f32    [starts of queue_runtime_fixtures.py, 41]: value of the move that pick_beam (width 8, 3 NEXT pieces) chooses for P_5
                             (P_3, P_1 when that is below 0.02),
                             F_k limited to the chance that a T has appeared by turn k. Attack is not divided by 6 n."""
import functools
import json
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import queue_look_reference as L  # noqa: E402


def load(exe):
    C = L.load_common(exe)
    L.plain_fp32(C)
    sys.modules["m6_common"] = C
    sys.modules["m6_fast"] = types.ModuleType("m6_fast")                   # only the player and the trainer need it
    import m6_evals
    return C, m6_evals


@functools.lru_cache(None)
def arrives(bag, draws):
    """Chance that a T (5) is among the next draws, piece by piece."""
    if draws == 0:
        return 0.0
    left = [p for p in range(7) if bag >> p & 1]
    return sum(1.0 if p == 5 else arrives((bag & ~(1 << p)) or 127, draws - 1) for p in left) / len(left)


@torch.no_grad()
def reference(C, E, net, evals, prefix):
    from queue_runtime_fixtures import starts
    data = np.fromfile(os.path.join(L.HERE, "..", "tools", "ContinuationRuntime.Tests", "Fixtures", "queue", "look-states.bin"),
                       [("rows", "<u2", 20), ("hold", "u1"), ("q", "u1", 5), ("f", "<u2", 51)])[:500]
    g0 = np.random.default_rng(9).integers(1, 128, 500)
    t = lambda x, d=np.int64: torch.from_numpy(x.astype(d))  # noqa: E731
    z = evals(t(data["rows"], np.int16), t(data["hold"]), t(g0), t(data["q"]))
    v = E.decode_log(z)[0].exp()
    v[:, E.A_:E.A_ + E.NA] *= E.ASCALE
    rec = np.zeros(500, [("rows", "<u2", 20), ("hold", "u1"), ("g0", "u1"), ("q", "u1", 5), ("raw", "<f4", E.NOUT), ("decoded", "<f4", E.NOUT)])
    for k, x in (("rows", data["rows"]), ("hold", data["hold"]), ("g0", g0), ("q", data["q"]), ("raw", z.numpy()), ("decoded", v.numpy())):
        rec[k] = x
    rec.tofile(prefix + "-states.bin")
    s, win, after = starts()
    out, kinds, aims, plies = [], [], [], []
    children = C.children

    def counted(*a):
        c = children(*a)
        if sys._getframe(1).f_code.co_name == "pick_beam":
            plies.append(len(c[0]))
        return c

    C.children = counted
    for i in range(0, len(s), L.opt("--step", 14)):
        b = slice(i, i + 1)
        rows, hold, sq, af = t(s["rows"][b], np.int16), t(s["hold"][b]), t(win[b]), t(after[b])
        for n in (5, 3, 1):                                                # m6_evals.Player: a hopeless P_5 (< 0.02) -> P_3 -> P_1
            plies.clear()
            c, ch, v = C.pick_beam(net, rows, hold, torch.full((1,), n), sq, af, 3, 8)
            aims.append(n)
            if v.item() == 1 or v.item() >= 0.02 and plies[-1]:           # a beam that dies counts as 0
                break
        r = torch.zeros(1, E.NOUT)
        if c.item() >= 0:
            r2, h2, kd = (x[c] for x in ch)
            n = lambda x: int(np.bitwise_count(x.numpy().astype(np.uint16)).sum())  # noqa: E731
            ln = torch.tensor([(n(rows) + 4 - n(r2)) // 10 if kd.item() else 0])
            w = E.decode_log(evals(r2, h2, af[:, 0], sq[:, 1:]))[0].exp()
            r = E.after_move(w, kd, ln, sq[:, 0] == 5)
            r[:, E.A_:E.A_ + E.NA] *= E.ASCALE
            kinds.append(kd.item())
        if hold.item() != 5:
            for k in range(1, E.NF + 1):
                if 5 in win[i][:k]:
                    break
                r[0, E.F_ + k - 1] = min(r[0, E.F_ + k - 1].item(), 0.0 if k <= 6 else arrives(int(after[i][5]), k - 6))
        out.append(r[0].numpy())
    np.asarray(out, "<f4").tofile(prefix + "-roots.f32")
    print("searches for P_5, P_3, P_1", [aims.count(n) for n in (5, 3, 1)])
    print("roots", len(out), "kinds of the chosen moves", np.bincount(kinds, minlength=5).tolist())
    print({k: round(float(x), 4) for k, x in zip(E.NAMES, np.mean(out, 0))})


def main(exe, p_net, evals_path, prefix):
    C, E = load(exe)
    if p_net == "tiny":
        m = json.load(open(os.path.join(evals_path, "model.json")))
        t = {e["name"]: torch.from_numpy(np.fromfile(os.path.join(evals_path, e["file"]), "<f4").reshape(e["shape"]).copy()) for e in m["tensors"]}
        w, emb = t.pop("input.weight"), t["emb.abs"].shape[1]
        sd = {"inb.weight": torch.cat([w[:, :356], w[:, 399:]], 1), "inq.weight": w[:, 356:399], "inb.bias": t.pop("input.bias"),
              "abs.weight": t.pop("emb.abs"), "rel.weight": t.pop("emb.rel"), **t}
        cfg = dict(arch=m["arch"], width=m["width"], depth=m["depth"], heads=[h["name"] for h in m["heads"]], emb=emb, mono=m["outputRule"], tfeat=1, look=1)
        net = C.Net(**cfg).eval()
        net.load_state_dict(sd)
        torch.manual_seed(5)
        evals = E.EvalNet({**cfg, "heads": ["any"]}).eval()
        evals.out.weight.data.mul_(3)
        ck = {"kind": "evals41", "cfg": {**cfg, "heads": ["any"]}, "ema": evals.state_dict(), "spec": "none", "policy": "none", "outputs": E.NAMES}
        torch.save(ck, prefix + ".pt")
        sys.argv = ["m6_evals.py", "export", prefix + ".pt", prefix]
        E.export()
        os.remove(prefix + ".pt")
    else:
        net = C.load_net(p_net)
        ck = torch.load(evals_path, map_location="cpu")
        evals = E.EvalNet(ck["cfg"]).eval()
        evals.load_state_dict(ck["ema"])
    reference(C, E, net, evals, prefix)


if __name__ == "__main__":
    main(*[a for i, a in enumerate(sys.argv[1:]) if not a.startswith("--") and not sys.argv[i].startswith("--")])
