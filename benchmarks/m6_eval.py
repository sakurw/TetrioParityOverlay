"""Plays the evaluation starts (real / pool_high / pool_easy, m6_make_starts.py) with several policies on the same pieces.
Runs in rounds of --eps episodes per start and target n; every finished round is stored, so it can be stopped, resumed and
extended. Standard errors are Monte Carlo errors for the fixed start sets.
Usage: <venv python> m6_eval.py run <name> <policy> [--rounds 8] [--eps 16] [--groups real,pool_high,pool_easy] [--gpu-gb 2]
         policy = greedy:<net.pt> | deep<K>:<net.pt> (K best children get one full backup) | b<B>d<D> (old search, v2 net) | b<B>d<D>:<net.pt> (search over the visible queue; --top 32 = leaves valued by the net, 0 = every ply by the net)
         + --sym 1: net values averaged over board and mirror image
       <venv python> m6_eval.py table <out.json> <name> <name> ...   (first name = baseline of the paired differences)"""
import json
import os
import re
import sys
import time

import numpy as np

import m6_common as C
import m6_fast

C.move_feats = m6_fast.move_feats                         # same values, faster

a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
OUT = os.path.join(C.M6, "eval")
os.makedirs(OUT, exist_ok=True)
starts = C.load_starts()

if a[0] == "run":
    name, policy = a[1], a[2]
    C.torch.cuda.set_per_process_memory_fraction(opt("--gpu-gb", 2.0) / 16)
    C.torch.set_num_threads(1)
    kind, _, path = policy.partition(":")
    block = 32768
    if m := re.fullmatch(r"b(\d+)d(\d+)", kind):
        net = C.load_net(path) if path else C.OldNet(os.path.join(C.M2, "m5c2-models", "A_m5c2_final_seed0.pt"))
        inner = None
        if not path:                                               # the old net with the fused layers
            T, u8 = C.torch, C.torch.uint8
            fr, zero = m6_fast.Frozen(C, net.n), T.zeros(1, 43, dtype=T.bfloat16, device=C.dev)

            def value(r, h, g):
                C.EVALS += len(r)
                return fr(r.contiguous(), h.to(u8), g.to(u8), zero, None, None, None, None, own=T.zeros(len(r), dtype=T.int32, device=C.dev))
            net.value = value
        if path and opt("--top", 32):                              # the proxy ranks the plies, the net values the best leaves
            ck = C.torch.load(path, map_location=C.dev)
            inner = C.Net(**ck["pcfg"]).to(C.dev).eval()
            inner.load_state_dict(ck["proxy"])
        pick = lambda *x: C.pick_beam(net, *x, int(m[2]), int(m[1]), sym=opt("--sym", 0), inner=inner, top=opt("--top", 32))  # noqa: E731
        block = (20000 if path else 60000) // (1 + int(m[1])) + 256
    elif kind.startswith("spec="):                                 # spec=4:3>16:5 : staged beam (path after |)
        kind, _, path = policy.partition("|")
        from m6_evals import Player
        who = Player(path)                                          # fused layers: same values up to bfloat16 rounding, faster
        pick = lambda *x: C.pick_spec(who.net, *x, kind[5:], inner=who.prox, top=opt("--top", 32))  # noqa: E731
        block = 1024
    else:
        net = C.load_net(path)
        k = 0 if kind == "greedy" else int(kind[4:])
        pick = lambda *x: C.pick_greedy(net, *x, deeper=k, margin=opt("--margin", 0.05), sym=opt("--sym", 0))  # noqa: E731
        block = 32768 if k == 0 else 8192
    groups = opt("--groups", "real,pool_high,pool_easy").split(",")
    for r in range(1, opt("--rounds", 8) + 1):
        fn = os.path.join(OUT, f"{name}-r{r}.npz")
        have = dict(np.load(fn)) if os.path.exists(fn) else {}
        todo = [g for g in groups if f"{g}_P1_played" not in have]
        if not todo:
            continue
        t, e = time.time(), C.EVALS
        for g in todo:
            if os.path.exists(os.path.join(OUT, "STOP")):               # end by itself: a killed CUDA process can crash the others
                sys.exit()
            res, per = C.evaluate(pick, starts, opt("--eps", 16), seed=100 + r, groups=(g,), block=block, detail=True)
            for key, (pl, pv) in per.items():
                have[key + "_played"], have[key + "_pred"] = pl, pv
            have["eps"] = np.array(opt("--eps", 16))
            np.savez(fn, **have)
            print(name, "round", r, g, "pred", [res[g][f"P{n}"]["pred"] for n in range(1, 6)], "played", [res[g][f"P{n}"]["played"] for n in range(1, 6)],
                  f"{time.time() - t:.0f}s {(C.EVALS - e) / 1e6:.0f}M evals", flush=True)
else:
    out, names = a[1], a[2:]
    D = {}
    for n in names:
        D[n] = {int(f.rsplit("-r", 1)[1][:-4]): dict(np.load(os.path.join(OUT, f))) for f in os.listdir(OUT) if f.rsplit("-r", 1)[0] == n}
    T = {}
    for g in ("real", "pool_high", "pool_easy"):
        w = starts[f"{g}_w"] / starts[f"{g}_w"].sum()
        for n in names:
            row = {}
            for k in range(1, 6):
                key = f"{g}_P{k}"
                rs = [r for r in D[n] if key + "_played" in D[n][r]]
                if not rs:
                    continue
                E = int(D[n][rs[0]]["eps"])
                pl = np.mean([D[n][r][key + "_played"] for r in rs], 0)
                pv = np.mean([D[n][r][key + "_pred"] for r in rs], 0)
                e = {"pred": round(float(w @ pv), 4), "played": round(float(w @ pl), 4), "se": round(float(np.sqrt((w ** 2 * pl * (1 - pl)).sum() / (E * len(rs)))), 4),
                     "gap": round(float(w @ (pv - pl)), 4), "episodes": E * len(rs)}
                both = [r for r in rs if r in D[names[0]] and key + "_played" in D[names[0]][r]]
                if n != names[0] and both:
                    # rounds are independent repeats of the paired difference
                    d = np.array([w @ (D[n][r][key + "_played"] - D[names[0]][r][key + "_played"]) for r in both])
                    e["minus_base"] = round(float(d.mean()), 4)
                    e["minus_base_se"] = round(float(d.std(ddof=1) / np.sqrt(len(d))), 4) if len(d) > 1 else None
                row[f"P{k}"] = e
            T.setdefault(g, {})[n] = row
            if row:
                print(f"{g:10s} {n:16s}", " ".join(f"{e['pred']:.3f}/{e['played']:.3f}±{e['se']:.3f}" + (f"({e['minus_base']:+.3f})" if "minus_base" in e else "") for e in row.values()), "eps", row["P1"]["episodes"])
    json.dump(T, open(out, "w"), indent=1)
