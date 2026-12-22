"""Reference values for the C# queue-aware runtime, computed by the Python training code in fp32 / fp64 without autocast.
Start states: tools/ContinuationRuntime.Tests/Fixtures/e1-states.bin (546 boards, no identities).

Usage: <venv python> queue_runtime_fixtures.py m5e <m5e model.pt> <EdgeVerify.exe with the kicks of 2026-12-15> [--threads 6]
           m5e_next_aware.py itself on the CPU, net in fp64: decide_q mode 0 and mode 1 (beam 8, and all children on every 14th start)
       <venv python> queue_runtime_fixtures.py m6 <exported model dir> <m6 checkpoint.pt>
       <venv python> queue_runtime_fixtures.py tiny
           m6_common.py on the GPU in fp32: greedy value and exact backup below every child, with and without
           averaging over the mirror image (sym). m6: golden-*.f32 next to the exported weights, found by the C# tests.
           tiny = small random nets of every supported arch with both heads, so the tests cover them without the real weights."""
import contextlib
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
FIX = os.path.join(os.path.dirname(HERE), "tools", "ContinuationRuntime.Tests", "Fixtures")
OUT = os.path.join(FIX, "queue")
REC = np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("bag0", "<i2"), ("win", "i1", 6), ("group", "i1")])


def starts():
    raw = open(os.path.join(FIX, "e1-states.bin"), "rb").read()
    s = np.frombuffer(raw, REC, offset=4)
    assert len(s) == np.frombuffer(raw[:4], "<i4")[0] and REC.itemsize == 50
    win = s["win"].astype(np.int64)
    after = np.zeros_like(win)
    g = s["bag0"].astype(np.int64)
    for t in range(6):
        assert ((g >> win[:, t]) & 1).all()
        g = g & ~(1 << win[:, t])
        g = np.where(g == 0, 127, g)
        after[:, t] = g
    return s, win, after


def m5e(model_path, exe, threads):
    src = open(os.path.join(HERE, "m5e_next_aware.py"), encoding="utf-8").read()

    def sub(a, b):
        nonlocal src
        assert src.count(a) == 1, (a, src.count(a))
        src = src.replace(a, b)

    sub('dev = torch.device("cuda")', 'dev = torch.device("cpu")')
    sub("score = val + 1e-6 * score * (val >= 0)", "score = val")      # the tie-break would be part of the returned value
    head, tail = src.rsplit("\n    try:", 1)                             # everything but the final main() call
    assert tail.split()[0] == "main()", tail
    ns = {"__name__": "m5e", "__file__": os.path.join(HERE, "m5e_next_aware.py")}
    tmp = os.path.join(HERE, "results", "m2", "queue-runtime", "tmp")
    sys.argv = ["m5e", "eval", model_path, "unused.json", "--threads", str(threads), "--exe", exe, "--tmp", tmp]
    exec(compile(head, "m5e_next_aware.py", "exec"), ns)
    net = ns["load_q"](model_path).double()

    @torch.no_grad()
    def net_value(model, rows, hold, bag, q=None):
        x = torch.cat([ns["feat_a"](rows, hold, bag), ns["qfeat"](bag, q)], 1).double()
        return torch.cat([torch.sigmoid(model.net(c)).float() for c in x.split(8192)]) if len(x) else torch.zeros(0, 5)

    ns["net_value"] = net_value
    s, win, after = starts()

    def run(sel, mode, beam):
        out = np.zeros((len(sel), 5), np.float32)
        rows = np.zeros((len(sel), 40), np.uint16)
        rows[:, :20] = s["rows"][sel]
        for n in range(1, 6):
            for k in range(0, len(sel), 50):
                b = slice(k, k + 50)
                out[b, n - 1] = ns["decide_q"](net, rows[b], s["hold"][sel][b].astype(np.int64), np.full(len(sel[b]), n), win[sel][b], after[sel][b], mode, beam)[2]
        return out

    every = np.arange(len(s))
    os.makedirs(OUT, exist_ok=True)
    for name, v in (("m5e-run4-mode0", run(every, 0, 8)), ("m5e-run4-mode1-b8", run(every, 1, 8)), ("m5e-run4-mode1-all", run(every[::14], 1, 10 ** 6))):
        v.astype("<f4").tofile(os.path.join(OUT, name + ".f32"))
        print(name, v.shape, v.mean(0).round(4).tolist(), flush=True)
    for f in (ns["TMP_IN"], ns["TMP_OUT"]):
        os.remove(f)


def m6_values(C, net, sel, sym):
    s, win, after = starts()
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(C.dev)  # noqa: E731
    rows, hold = t(s["rows"][sel].astype(np.int16)), t(s["hold"][sel].astype(np.int64))
    c, q, g = t(win[sel][:, 0]), t(win[sel][:, 1:]), t(after[sel][:, 0])
    n = len(sel)
    o, cr, ch, kd, ln = C.children(rows, hold, c)
    v0 = C.rowmax(o, C.shift(C.child_values(net, o, cr, ch, g, q, sym), kd, ln, net.heads), n)
    w = torch.cat([C.backup_full(net, cr[i], ch[i], g[o[i]], q[o[i]], net.heads, 1024, sym) for i in torch.arange(len(o), device=C.dev).split(1024)])
    return v0.cpu().numpy(), C.rowmax(o, C.shift(w, kd, ln, net.heads), n).cpu().numpy()


def m6(jobs):
    torch.cuda.set_per_process_memory_fraction(0.5 / 16)
    import m6_common as C
    from export_queue_net import export
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.autocast = lambda *a, **k: contextlib.nullcontext()                       # plain fp32
    for k in ("ROWBITS", "YB", "EYE8", "EYE20", "BAGF"):
        setattr(C, k, getattr(C, k).float())
    C.BAGF = torch.cat([C.BAGF[:, :7], C.POP[:, None] / 7], 1)                      # the /7 was rounded to bf16
    C.CHUNK = 8192
    os.makedirs(OUT, exist_ok=True)
    for name, path in jobs:
        step = 14
        if path is None:
            arch, depth, heads, mono, tfeat = {"tiny-mlp": ("mlp", 3, ["any", "tsd"], "prod", 1), "tiny-res": ("res", 3, ["any"], "none", 0),
                                               "tiny-row": ("row", 2, ["any", "tsd"], "min", 1)}[name]
            torch.manual_seed(len(name) + ord(name[-1]))
            net = C.Net(arch, 32, depth, heads, emb=2, mono=mono, tfeat=tfeat).to(C.dev).eval()
            with torch.no_grad():
                net.out.weight.mul_(4)
            pt = os.path.join(OUT, name + ".pt")
            torch.save({"cfg": net.cfg, "ema": net.state_dict()}, pt)
            export(pt, os.path.join(OUT, name), rules="tetrio")
            os.remove(pt)
        else:
            net = C.load_net(path)
        base = os.path.join(OUT, name) if path is None else os.path.join(name, "golden")
        for sym in (False, True):
            for mode, v in zip(("mode0", "mode1-all"), m6_values(C, net, np.arange(0, 546, step), sym)):
                v.astype("<f4").tofile(base + ("-sym-" if sym else "-") + mode + ".f32")
                print(os.path.basename(name), sym, mode, v.shape, v.mean(0).round(4).tolist(), flush=True)
    print(json.dumps({"gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)}))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "m5e":
        m5e(os.path.abspath(a[1]), os.path.abspath(a[2]), int(a[a.index("--threads") + 1]) if "--threads" in a else 6)
    elif a[0] == "m6":
        m6([(a[1], a[2])])
    else:
        m6([("tiny-mlp", None), ("tiny-res", None), ("tiny-row", None)])
