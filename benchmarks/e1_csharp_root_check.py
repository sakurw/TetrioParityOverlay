"""C# root value of the E1 policy (b{B}d{d}) vs the Python root value (benchmarks/e1_root_value_vs_mc.py).

Usage:
  <venv python> e1_csharp_root_check.py export <model.pt> <outdir> [--configs 8:1,8:3] [--threads 8]
      Rebuilds the E1 start table exactly as e1_root_value_vs_mc.py main() does (same seed / per-cell / selection; the
      start signature is checked against the E1 result file), and writes into <outdir>:
        e1-states.bin      int32 S, then per start: ushort rows[20], sbyte hold, short bag0, sbyte win[6], byte group
                           (group 0 = real, 1 = pool_high, 2 = pool_easy); bag0 includes the current piece win[0]
        py-fp32-b{B}d{d}.f64   float64 [S, 5]: root_value() of the E1 script, recomputed on the CPU in fp32
                           (the E1 run used the GPU with bf16 autocast; here the same code with dev = cpu, no autocast)
        e1-ckpt-b{B}d{d}.f64   float64 [S, 5]: the root values stored in the E1 checkpoints (GPU, bf16 autocast)
        e1-states.json     counts, signature, timing
      Everything runs on the CPU (no CUDA context). Round ids are never written.
  <venv python> e1_csharp_root_check.py report <outdir> <out.json> [--configs 8:1,8:3]
      Reads the files above and the C# outputs of `EdgeVerify m5c-e1root` (cs-{net}-b{B}d{d}.f32, cs-k0display.f32,
      cs-*.json) and writes the comparison JSON.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
import json
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MAXN = 5


def opt(args, name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


def load_patched(fname, argv, subst, inject=None):
    """Execute a benchmark script up to its trailing `try: main()` block with textual substitutions (CPU device, no
    autocast, no CUDA memory cap). The files themselves are not modified."""
    path = os.path.join(HERE, fname)
    src = open(path, encoding="utf-8").read()
    src = src[:src.rindex("\ntry:\n    main()")]
    for a, b in subst:
        assert a in src, (fname, a)
        src = src.replace(a, b)
    mod = types.ModuleType(fname[:-3])
    mod.__file__ = path
    if inject:
        mod.__dict__.update(inject)
    old = sys.argv
    sys.argv = [path] + argv
    try:
        exec(compile(src, path, "exec"), mod.__dict__)
    finally:
        sys.argv = old
    return mod


CPU = [('dev = torch.device("cuda")', 'dev = torch.device("cpu")'),
       ('torch.autocast("cuda", dtype=torch.bfloat16)', 'torch.autocast("cpu", enabled=False)')]


def export(args):
    model_path, outdir = args[0], args[1]
    configs = [tuple(int(v) for v in x.split(":")) for x in opt(args, "--configs", "8:1,8:3").split(",") if x]
    threads = opt(args, "--threads", 8)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    FS2 = load_patched("m5c_mc_fullstate_v2.py", [model_path, "unused.json", "--threads", "1"], CPU + [
        ("torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_GB * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))", "pass")])
    DP = load_patched("m5c_mc_lookahead_deep.py", [model_path, "unused.json", "--threads", str(threads)], CPU)
    E1 = load_patched("e1_root_value_vs_mc.py", [model_path, "unused.json"], [
        ('FS2 = import_script("m5c_mc_fullstate_v2.py", [MODEL, OUTJ, "--gpu-gb", str(GPU_GB), "--threads", "1"])', "FS2 = _FS2"),
        ('DP = import_script("m5c_mc_lookahead_deep.py", [MODEL, OUTJ, "--threads", str(THREADS)])', "DP = _DP"),
        ('os.makedirs(CKPT, exist_ok=True)', 'pass')], inject={"_FS2": FS2, "_DP": DP})
    import torch
    torch.set_num_threads(threads)
    try:
        sd = torch.load(model_path, map_location="cpu")
        model = DP.MLP(sd["net.0.weight"].shape[1])
        model.load_state_dict(sd)
        model.eval()
        # ---- start table: verbatim steps of e1_root_value_vs_mc.main() ----
        SEED, PER_CELL, HOLD_EMPTY, TIDX = E1.SEED, E1.PER_CELL, E1.HOLD_EMPTY, E1.TIDX
        rng = np.random.default_rng(SEED)
        D = E1.load_real()
        L = np.nonzero(D["ok"])[0]
        mnh = DP.heights_np(D["R"][L]).min(1)
        hb = np.digitize(mnh, [3, 6, 10])
        hc = np.where(D["HD"][L] == HOLD_EMPTY, 0, np.where(D["HD"][L] == TIDX, 1, 2))
        cellL = hb * 3 + hc
        picks = []
        for j, (a, b) in enumerate(E1.HBUCKETS):
            for c, cn in enumerate(E1.HOLDCLS):
                cand = np.nonzero(cellL == j * 3 + c)[0]
                picks.append(np.sort(rng.choice(cand, min(PER_CELL, len(cand)), replace=False)))
        P = np.concatenate(picks)
        rI = L[P]
        real = dict(rows=D["R"][rI], hold=D["HD"][rI], bag0=D["BR"][rI] | (1 << D["CUR"][rI]),
                    win=np.concatenate([D["CUR"][rI][:, None], D["NX"][rI]], 1), hb=hb[P], hc=hc[P])
        del D
        pools = E1.deep_pool_starts(model)
        wrng = np.random.default_rng([SEED, 3])
        groups = [("real", real)]
        for name in ("pool_high", "pool_easy"):
            rows, diff, ref, refps = pools[name]
            n = len(rows)
            wseq, _ = FS2.gen_seq_forced(np.full(n, 127), np.full((n, 6), -1), 6, wrng)
            groups.append((name, dict(rows=rows, hold=np.full(n, HOLD_EMPTY), bag0=np.full(n, 127), win=wseq.astype(np.int64))))
        rows_all = np.concatenate([g["rows"] for _, g in groups]).astype(np.int64)
        hold_all = np.concatenate([g["hold"] for _, g in groups]).astype(np.int64)
        bag_all = np.concatenate([g["bag0"] for _, g in groups]).astype(np.int64)
        win_all = np.concatenate([g["win"] for _, g in groups]).astype(np.int64)
        gname = np.concatenate([np.full(len(g["rows"]), i) for i, (_, g) in enumerate(groups)])
        S = len(rows_all)
        import hashlib
        sig = hashlib.sha256(np.concatenate([rows_all.ravel(), hold_all, bag_all, win_all.ravel(), [E1.EPIS, E1.CAP, SEED]]).tobytes()).hexdigest()[:16]
        e1res = json.load(open(os.path.join(ROOT, "benchmarks", "results", "e1-root-value-vs-mc-20261215.json"), encoding="utf-8"))
        assert sig == e1res["config"]["start_signature"], (sig, e1res["config"]["start_signature"])
        print(f"starts {S} signature {sig} (matches the E1 result) {time.time() - t0:.0f}s", flush=True)
        assert win_all.shape[1] >= 6 and (win_all[:, :6] >= 0).all()
        # ---- states file ----
        rec = np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("bag", "<i2"), ("win", "i1", 6), ("group", "u1")])
        st = np.zeros(S, rec)
        st["rows"], st["hold"], st["bag"], st["win"], st["group"] = rows_all, hold_all, bag_all, win_all[:, :6], gname
        with open(os.path.join(outdir, "e1-states.bin"), "wb") as f:
            f.write(np.int32(S).tobytes())
            f.write(st.tobytes())
        meta = {"starts": int(S), "signature": sig, "groups": {nm: int((gname == i).sum()) for i, (nm, _) in enumerate(groups)},
                "real_height_bucket": real["hb"].tolist(), "real_hold_class": real["hc"].tolist(), "timing_s": {}}
        # ---- E1 checkpoint root values (GPU bf16 run) ----
        ck = os.path.join(ROOT, "benchmarks", "results", "m2", "e1-ckpt")
        for (beam, depth) in configs:
            tag = f"b{beam}d{depth}"
            V = np.full((S, MAXN), np.nan)
            for ci in range(6):
                z = np.load(os.path.join(ck, f"e1-{sig}-{tag}-c{ci}of6.npz"))
                V[z["idx"]] = z["root"]
            assert not np.isnan(V).any()
            V.astype(np.float64).tofile(os.path.join(outdir, f"e1-ckpt-{tag}.f64"))
        # ---- Python root value, CPU fp32 ----
        for (beam, depth) in configs:
            tag = f"b{beam}d{depth}"
            t1 = time.time()
            targets = np.arange(1, MAXN + 1)
            si = np.tile(np.arange(S), MAXN)              # root r = (n index) * S + start
            remn = np.repeat(targets, S)
            forced = np.full((len(si), depth + 1), -1, np.int64)
            forced[:] = win_all[si, :depth + 1]
            sq, af = FS2.gen_seq_forced(bag_all[si], forced, depth + 1, np.random.default_rng(0))
            assert (sq == win_all[si, :depth + 1]).all()
            rr = np.zeros((len(si), 40), np.uint16)
            rr[:, :20] = rows_all[si]
            out = np.zeros((S, MAXN))
            blk = 546  # roots per call (memory)
            for b0 in range(0, len(si), blk):
                sl = slice(b0, b0 + blk)
                has, chosen, val, lvl, done = E1.root_value(model, rr[sl], hold_all[si][sl], remn[sl], sq[sl], af[sl], depth, beam)
                out[si[sl], remn[sl] - 1] = val
            out.tofile(os.path.join(outdir, f"py-fp32-{tag}.f64"))
            meta["timing_s"][tag] = round(time.time() - t1, 1)
            print(f"{tag} python fp32 cpu {time.time() - t1:.0f}s mean {out.mean(0).round(4)}", flush=True)
        json.dump(meta, open(os.path.join(outdir, "e1-states.json"), "w", encoding="utf-8"))
    finally:
        for f in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
            if os.path.exists(f):
                os.remove(f)


def disp(x):
    return np.round(x, 2)


def cmp(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    d = np.abs(a - b)
    return {"max_abs_diff": float(d.max()), "mean_abs_diff": round(float(d.mean()), 7),
            "mean_signed_diff_a_minus_b": round(float((a - b).mean()), 7),
            "agree_2dec_share_values": round(float((disp(a) == disp(b)).mean()), 4),
            "agree_2dec_share_starts_all_P": round(float((disp(a) == disp(b)).all(1).mean()), 4),
            "per_P_max_abs_diff": [float(v) for v in d.max(0)],
            "per_P_agree_2dec": [round(float(v), 4) for v in (disp(a) == disp(b)).mean(0)]}


def report(args):
    outdir, outj = args[0], args[1]
    configs = [tuple(int(v) for v in x.split(":")) for x in opt(args, "--configs", "8:1,8:3").split(",") if x]
    meta = json.load(open(os.path.join(outdir, "e1-states.json"), encoding="utf-8"))
    S = meta["starts"]
    rec = np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("bag", "<i2"), ("win", "i1", 6), ("group", "u1")])
    st = np.frombuffer(open(os.path.join(outdir, "e1-states.bin"), "rb").read()[4:], rec)
    real = st["group"] == 0
    res = {"date": "2026-12-15", "starts": meta["starts"], "start_signature": meta["signature"], "groups": meta["groups"],
           "python_fp32_cpu_seconds": meta["timing_s"], "configs": {},
           "code": "tools/EdgeVerify/M5cE1Root.cs (m5c-e1root), benchmarks/e1_csharp_root_check.py (export / report)",
           "notes": ["python_fp32_cpu = root_value() of e1_root_value_vs_mc.py run on the CPU without autocast; e1_stored = the "
                     "E1 checkpoints (GPU, bf16 autocast), i.e. the values the E1 gate was computed from",
                     "agree_2dec = np.round(x, 2) equal; latency = ms per root for all five P_n, 8 threads, other processes "
                     "running (see cpu_load_* in cs_*), not an idle-CPU measurement",
                     "E1 root value keeps the previous level's value when every line dies at the next known piece; the "
                     "m5c-search Query backs such a root up to 0 (see starts_k0_P1_lt_0.01_b8d1_P1_ge_0.1)"]}
    for (beam, depth) in configs:
        tag = f"b{beam}d{depth}"
        py = np.fromfile(os.path.join(outdir, f"py-fp32-{tag}.f64")).reshape(S, MAXN)
        ck = np.fromfile(os.path.join(outdir, f"e1-ckpt-{tag}.f64")).reshape(S, MAXN)
        e = {"python_fp32_cpu_vs_e1_stored_bf16_gpu": cmp(py, ck), "python_mean_P1_P5_real": [round(float(v), 4) for v in py[real].mean(0)]}
        for net in ("fp32", "int8"):
            fn = os.path.join(outdir, f"cs-{net}-{tag}.f32")
            if not os.path.exists(fn):
                continue
            cs = np.fromfile(fn, np.float32).reshape(S, MAXN).astype(np.float64)
            e[f"cs_{net}_vs_python_fp32_cpu"] = cmp(cs, py)
            e[f"cs_{net}_vs_python_fp32_cpu_real_only"] = cmp(cs, py, real)
            e[f"cs_{net}_vs_e1_stored_bf16_gpu"] = cmp(cs, ck)
            e[f"cs_{net}_vs_e1_stored_real_only"] = cmp(cs, ck, real)
            e[f"cs_{net}_mean_P1_P5_real"] = [round(float(v), 4) for v in cs[real].mean(0)]
        res["configs"][tag] = e
    # C# k0 display (m5c-search Query, queue = cur + 4 next, k = 0, beam 64, chance 3) vs C# b8d1 root value, same roots
    fn = os.path.join(outdir, "cs-k0display.f32")
    if os.path.exists(fn):
        k0 = np.fromfile(fn, np.float32).reshape(S, MAXN).astype(np.float64)
        b81 = np.fromfile(os.path.join(outdir, "cs-fp32-b8d1.f32"), np.float32).reshape(S, MAXN).astype(np.float64)
        hb = np.array(meta["real_height_bucket"])
        k = {"definition": "m5c-search display: Query(queue = cur + next 4, k = 0, beam 64, chance top 3, fp32); vs C# fp32 b8d1 "
                           "root value; diff = k0 - b8d1 (unweighted over starts, real states are NOT reweighted to the real "
                           "cell frequencies)"}
        for gi, gn in enumerate(("real", "pool_high", "pool_easy")):
            m = st["group"] == gi
            d = k0[m] - b81[m]
            k[gn] = {"starts": int(m.sum()), "mean_k0": [round(float(v), 4) for v in k0[m].mean(0)],
                     "mean_b8d1": [round(float(v), 4) for v in b81[m].mean(0)],
                     "mean_diff": [round(float(v), 4) for v in d.mean(0)], "mean_abs_diff": [round(float(v), 4) for v in np.abs(d).mean(0)],
                     "max_abs_diff": [round(float(v), 4) for v in np.abs(d).max(0)],
                     "share_display_differs": [round(float(v), 4) for v in (disp(k0[m]) != disp(b81[m])).mean(0)],
                     "share_abs_diff_gt_0.05": [round(float(v), 4) for v in (np.abs(d) > 0.05).mean(0)],
                     # E1 keeps the previous level's value when every line dies at the next known piece; Query backs up 0
                     "starts_k0_P1_lt_0.01_b8d1_P1_ge_0.1": int(((k0[m][:, 0] < 0.01) & (b81[m][:, 0] >= 0.1)).sum())}
        for j, (a, b) in enumerate([(0, 2), (3, 5), (6, 9), (10, 20)]):
            m = hb == j
            d = k0[real][m] - b81[real][m]
            k[f"real_h{a}-{b}"] = {"starts": int(m.sum()), "mean_diff": [round(float(v), 4) for v in d.mean(0)],
                                   "mean_abs_diff": [round(float(v), 4) for v in np.abs(d).mean(0)]}
        res["k0_display_vs_b8d1"] = k
    for fn in sorted(os.listdir(outdir)):
        if fn.startswith("cs-") and fn.endswith(".json"):
            res[fn[:-5].replace("-", "_")] = json.load(open(os.path.join(outdir, fn), encoding="utf-8"))
    json.dump(res, open(outj, "w", encoding="utf-8"), indent=1)
    print("wrote", outj)


if __name__ == "__main__":
    (export if sys.argv[1] == "export" else report)(sys.argv[2:])
