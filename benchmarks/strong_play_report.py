"""Analysis of strong_play.py (docs/STRONG_PLAY_20261222.md).
  strong_play_report.py report-proof <config> [--eps 0:16] [--nodes 20000]   exhaustive search with all pieces known (EdgeVerify ub-clair) on lost episodes
  strong_play_report.py report-exact <config> [--eps 0:4] [--secs 20]        exact value (solver.exe) of the states where 2 / 1 T-spins are left, against the played rate
  strong_play_report.py report-export                                        training data: benchmarks/results/m2/strong-play/imitation-*.npz
  strong_play_report.py report-json                                          benchmarks/results/strong-play-20261222.json
CPU only, 4 threads."""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(HERE, "results", "m2")
D = os.path.join(M2, "strong-play")
EPD = os.path.join(D, "episodes")
XF = os.path.join(M2, "exact-fullboard")
a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731


def fn(st, cfg, e):
    return os.path.join(EPD, f"{st}__{cfg.replace('@', '_')}__e{e}.npz")


def configs(st):
    out = {}
    for f in glob.glob(os.path.join(EPD, f"{st}__*__e*.npz")):
        m = re.fullmatch(rf"{st}__(.+)__e(\d+)\.npz", os.path.basename(f))
        if m and not m[1].startswith(("clair", "proof", "exact")):
            out.setdefault(m[1], []).append(int(m[2]))
    return {k: sorted(v) for k, v in out.items()}


def eps_of(cfg, st="eval"):
    lo, hi = (int(v) for v in opt("--eps", "0:16").split(":"))
    return [e for e in range(lo, hi) if os.path.exists(fn(st, cfg, e))]


def proof(cfg):
    import strong_play as S                                     # the piece sequences come from the GPU generator
    st = S.load_set("eval")
    for e in eps_of(cfg):
        out = fn("eval", "proof-of-" + cfg, e)
        if os.path.exists(out):
            continue
        z = np.load(fn("eval", cfg, e))
        lost = np.nonzero(z["spins"] < 5)[0]
        seq = S.sequences(st, e)[0][:, :128].cpu().numpy()
        r = np.zeros(len(lost), np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("s0", "u1"), ("tgt", "u1"), ("pad", "u1"), ("seq", "u1", 128)]))
        r["rows"], r["hold"], r["tgt"], r["seq"] = st["rows"][lost], st["hold"][lost], 5, seq[lost]
        t = [os.path.join(D, f"tmp-{os.getpid()}-{x}.bin") for x in ("in", "out")]
        with open(t[0], "wb") as f:
            f.write(b"UBC1" + np.array([len(r), 128], "<i4").tobytes() + r.tobytes())
        q = subprocess.run([os.path.join(D, "bin", "EdgeVerify.exe"), "ub-clair", *t, "4", str(opt("--nodes", 20000))], capture_output=True, text=True, check=True)
        o = np.fromfile(t[1], np.uint8)[12:].reshape(len(r), 16)
        best, status = np.full(len(z["spins"]), -1, np.int8), np.full(len(z["spins"]), -1, np.int8)
        best[lost], status[lost] = o[:, 0], o[:, 1]
        np.savez(out[:-4] + ".tmp.npz", best=best, status=status)
        os.replace(out[:-4] + ".tmp.npz", out)
        for x in t:
            os.remove(x)
        print("proof", cfg, e, q.stdout.strip().splitlines()[-1], flush=True)


REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def exact(cfg):
    """First state of every episode where n = 2 (and n = 1) T-spins are left: exact P_n against what the player reached from there."""
    secs = opt("--secs", 20)
    for n in (1, 2):
        rec, won, key = [], [], []
        for e in eps_of(cfg):
            z = np.load(fn("eval", cfg, e))
            s, i = np.unique(z["m_start"] * 10 + z["m_need"], return_index=True)     # moves are sorted by start and time
            i = i[s % 10 == n]
            r = np.zeros(len(i), REC)
            r["rows"], r["hold"], r["w"], r["bag"] = z["m_rows"][i], z["m_hold"][i], z["m_pieces"][i], z["m_bag"][i]
            rec.append(r); won.append(z["spins"][z["m_start"][i]] >= 5); key += [(e, int(x)) for x in z["m_start"][i]]
        r, won = np.concatenate(rec), np.concatenate(won)
        assert (r["hold"] < 8).all()
        base = os.path.join(D, f"exact-n{n}-{cfg}-{a[a.index('--eps') + 1].replace(':', '-') if '--eps' in a else 'all'}")
        r.tofile(base + ".bin")
        subprocess.run([os.path.join(XF, "bin", "solver.exe"), "solve", base + ".bin", base + ".tsv", "4", "1024", str(secs), str(n)], check=True,
                       env={**os.environ, "ORDER_NET": os.path.join(XF, "order2.f32")})
        lo, hi = np.zeros(len(r)), np.ones(len(r))
        for line in open(base + ".tsv"):
            f = line.split("\t")
            if len(f) > 3 and int(f[1]) == n:
                lo[int(f[0])], hi[int(f[0])] = float(f[2]), float(f[3])
        np.savez(base + ".npz", lo=lo, hi=hi, won=won, key=np.array(key))
        ex = hi - lo < 1e-4
        print(f"exact n={n} {cfg}: states {len(r)} solved {ex.mean():.3f}; solved: optimum {lo[ex].mean():.4f} played {won[ex].mean():.4f}; all: optimum in [{lo.mean():.4f}, {hi.mean():.4f}] played {won.mean():.4f};"
              f" value 1 but lost {int((ex & (lo > .9999) & ~won).sum())} of {int((ex & (lo > .9999)).sum())}", flush=True)


def table(cfg, eps, st="eval"):
    return np.stack([np.load(fn(st, cfg, e))["spins"] for e in eps], 1)                # [start, episode]


def export():
    """One file per configuration. Only episodes that started from boards outside the test shapes ("train" set) go to
    imitation-train-*; episodes from the evaluation starts go to eval-only-* and must never be trained on."""
    import torch

    import m6_common as C
    for f in sorted({(m[1], m[2]) for g in glob.glob(os.path.join(EPD, "*__e*.npz"))
                     if (m := re.fullmatch(r"(train\w*|eval)__((?!clair|proof).+)__e\d+\.npz", os.path.basename(g))) and not re.search(r"-t\d$", m[2])}):
        rows = {}
        for g in sorted(glob.glob(os.path.join(EPD, f"{f[0]}__{f[1]}__e*.npz"))):
            e = int(re.search(r"__e(\d+)\.npz", g)[1])
            z = np.load(g)
            sp = z["spins"][z["m_start"]]
            nd = z["m_need"].astype(np.int8)
            add = dict(rows=z["m_rows"], hold=z["m_hold"], pieces=z["m_pieces"], bag_after=z["m_bag"], need=z["m_need"], child_rows=z["m_child_rows"],
                       child_hold=z["m_child_hold"], kind=z["m_kind"], value=z["m_value"], further=(sp - (5 - nd)).astype(np.int8), t=z["m_t"],
                       episode=e * 1000000 + z["m_start"])
            for k, v in add.items():
                rows.setdefault(k, []).append(v)
        d = {k: np.concatenate(v) for k, v in rows.items()}
        n, z0 = len(d["rows"]), []
        for i in range(0, n, 65536):
            z0.append(C.held_out(torch.from_numpy(d["rows"][i:i + 65536].astype(np.int16)).to(C.dev)).cpu().numpy())
        d["test_shape"] = np.concatenate(z0)
        name = os.path.join(D, ("imitation-train-" if f[0] != "eval" else "eval-only-") + f"{f[0]}-{f[1]}.npz")
        np.savez_compressed(name[:-4] + ".tmp.npz", **d)
        os.replace(name[:-4] + ".tmp.npz", name)
        print("export", os.path.basename(name), n, "decisions", len(np.unique(d["episode"])), "episodes, target reached", round(float((d["further"] >= d["need"]).mean()), 3),
              "test shapes", round(float(d["test_shape"].mean()), 3), flush=True)


if __name__ == "__main__" and a[0] == "report-proof":
    proof(a[1])
if __name__ == "__main__" and a[0] == "report-exact":
    exact(a[1])
if __name__ == "__main__" and a[0] == "report-show":
    cs = configs("eval")
    rng = np.random.default_rng(0)
    base = a[1] if len(a) > 1 else "v2-b16d5"
    for c in sorted(cs, key=lambda c: table(c, cs[c]).mean()):
        t = table(c, cs[c])
        ev = np.load(fn("eval", c, cs[c][0]))
        both = [e for e in cs[c] if e in cs.get(base, [])]
        line = f"{c:26s} eps {len(cs[c]):3d} " + " ".join(f"{(t >= k).mean():.3f}" for k in range(1, 6))
        if both and c != base:
            x, y = table(c, both), table(base, both)
            for k in (3, 4, 5):
                d = ((x >= k).astype(float) - (y >= k)).mean(1)
                b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
                line += f"  dP{k} {d.mean():+.3f}±{b.std():.3f}"
        print(line, f" evals/move {ev['evals'] / len(ev['m_t']):.0f} s/ep-round {ev['seconds']:.0f}")
if __name__ == "__main__" and a[0] == "report-export":
    export()


def aim(c):
    m = re.search(r"-t(\d)$", c)
    return int(m[1]) if m else 5


def boot(d, n=4000):
    """Standard error of the mean over starts (starts are resampled, their episodes stay together)."""
    r = np.random.default_rng(0)
    return float(d[r.integers(0, len(d), (n, len(d)))].mean(1).std())


def summary():
    cs = configs("eval")
    group = np.load(fn("eval", "v2-b16d5", 0))["group"]
    J = {"set": {"starts": int(len(group)), "real": int((group == 0).sum()), "pool_high": int((group == 1).sum()),
                 "selection": "min height >= 6 and b16d5 (m6/eval/old-b16d5-r1.npz, 16 episodes) below 16/16 at P_5; new piece sequences"},
         "definition": "one episode aims at 5 T-spins; P_n = share of episodes with at least n; same pieces for every configuration; se: starts resampled",
         "configs": {}, "ladders": {}, "clairvoyant": {}, "per_start": {}}
    for c, e in cs.items():
        t = table(c, e)
        z = np.load(fn("eval", c, e[0]))
        J["configs"][c] = {"episodes_per_start": len(e), "evals_per_move": round(float(z["evals"]) / len(z["m_t"])),
                           **{f"P{n}": {"played": round(float((t >= n).mean()), 4), "se": round(boot((t >= n).mean(1)), 4),
                                        "real": round(float((t[group == 0] >= n).mean()), 4), "pool_high": round(float((t[group == 1] >= n).mean()), 4)} for n in range(1, aim(c) + 1)}}
    for name, steps in {"m6 width": ["m6s2_run9-b16d5", "m6s2_run9-b64d5", "m6s2_run9-b256d5", "m6s2_run9-b1024d5", "m6s2_run9-b4096d5"], **{f"m6 width, aim {x}": [f"m6s2_run9-b{b}d5-t{x}" for b in (16, 64, 256, 1024)] for x in (3, 4)},
                        "newest m6 width": [f"m6s2_run9m171-b{b}d5" for b in (16, 64, 256, 1024)], "v2 width": ["v2-b16d5", "v2-b64d5", "v2-b256d5", "v2-b1024d5"], "m5f width": ["m5f-b16d5", "m5f-b64d5", "m5f-b256d5", "m5f-b1024d5"]}.items():
        steps = [c for c in steps if c in cs]
        e = sorted(set.intersection(*[set(cs[c]) for c in steps])) if steps else []
        if len(steps) < 3 or not e:
            continue
        T = np.stack([table(c, e) for c in steps])                                    # [step, start, episode]
        L = {"steps": steps, "episodes_per_start": len(e)}
        rng = np.random.default_rng(1)
        for n in range(1, aim(steps[0]) + 1):
            m = (T >= n).mean(2)                                                       # [step, start]
            r = m.mean(1)
            d = np.diff(m, axis=0)
            i = rng.integers(0, m.shape[1], (4000, m.shape[1]))
            inc = d[:, i].mean(2)                                                      # [step, boot]
            # geometric tail with one common ratio: last gains / first gains
            q = np.clip(inc[1:].sum(0) / np.maximum(inc[:-1].sum(0), 1e-9), 0, .95)
            lim = m[-1][i].mean(1) + np.maximum(inc[-1], 0) * q / (1 - q)
            lim = np.minimum(lim, 1)
            q0 = float(np.clip(np.diff(r)[1:].sum() / max(np.diff(r)[:-1].sum(), 1e-9), 0, .95))
            L[f"P{n}"] = {"played": r.round(4).tolist(), "gain_per_step": np.diff(r).round(4).tolist(), "gain_se": [round(boot(x), 4) for x in d],
                          "ratio": round(q0, 3), "extrapolated": round(float(r[-1] + max(np.diff(r)[-1], 0) * q0 / (1 - q0)), 4),
                          "extrapolated_90": np.quantile(lim, [.05, .95]).round(4).tolist()}
        J["ladders"][name] = L
    # per sequence: won by the player / impossible even with all pieces known / possible with all pieces known / open.
    # Impossible and possible are facts about the pieces, so proofs and winning lines found for any player are shared.
    N = len(group)
    allv = {k: v for k, v in cs.items() if not k.endswith(("-t3", "-t4"))}
    imp_best, wit = {}, {}
    for x in range(64):
        pf = [np.load(f) for f in glob.glob(glob.escape(EPD) + f"/eval__proof-of-*__e{x}.npz")]
        if not pf:
            continue
        b = np.full(N, 9)
        for p in pf:
            b = np.where(p["status"] == 0, np.minimum(b, p["best"]), b)
        w = np.max([np.load(f)["best"] for f in glob.glob(glob.escape(EPD) + f"/eval__clair*__e{x}.npz")] + [np.full(N, -1)]
                   + [np.load(fn("eval", c, x))["spins"] for c in cs if x in cs[c]] + [np.where(p["status"] >= 0, p["best"], -1) for p in pf], 0)
        assert (w <= b).all()                                                          # nobody ever beat a proof
        imp_best[x], wit[x] = b, w
    for c, e in allv.items():
        e = [x for x in e if x in imp_best]
        if not e:
            continue
        t, b, w = table(c, e), np.stack([imp_best[x] for x in e], 1), np.stack([wit[x] for x in e], 1)
        J["clairvoyant"][c] = {"episodes_per_start": len(e)}
        for n in range(1, 6):
            won = t >= n
            imp, pos = ~won & (b < n), ~won & (w >= n)
            op, L = ~won & ~imp & ~pos, max(1, int((~won).sum()))
            J["clairvoyant"][c][f"P{n}"] = {"won": round(float(won.mean()), 4), "lost": int((~won).sum()), "impossible": int(imp.sum()), "winnable_with_all_pieces_known": int(pos.sum()), "open": int(op.sum()),
                                            "share_of_lost": [round(float(v.sum()) / L, 3) for v in (imp, pos, op)], "upper_bound": round(float(1 - (b < n).mean()), 4),
                                            "best_line_known": round(float((w >= n).mean()), 4)}
    # exact values of the starts themselves (fixed solver, 60 s per layer)
    lo, hi = np.zeros((N, 5)), np.ones((N, 5))
    for line in open(os.path.join(D, "starts-exact.tsv")):
        f = line.split("\t")
        if len(f) > 3:
            lo[int(f[0]), int(f[1]) - 1], hi[int(f[0]), int(f[1]) - 1] = float(f[2]), float(f[3])
    lo = np.maximum.accumulate(lo[:, ::-1], 1)[:, ::-1]                                # P_n >= P_{n+1}
    top_c = max((c for c in allv), key=lambda c: (table(c, cs[c][:4]) >= 5).mean())
    t = table(top_c, cs[top_c][:4])
    J["start_values"] = {"player": top_c}
    for n in range(1, 6):
        l, h, m = lo[:, n - 1], hi[:, n - 1], (t >= n).mean(1)
        ex = h - l < 1e-4
        assert not (m[h < 1e-6] > 0).any()
        J["start_values"][f"P{n}"] = {"proven_0": int((h < 1e-6).sum()), "proven_1": int((l > .9999).sum()), "exact_between": int((ex & (l > 1e-4) & (l < .9999)).sum()), "open": int((~ex).sum()),
                                      "mean_lower": round(float(l.mean()), 4), "mean_upper": round(float(h.mean()), 4), "played": round(float(m.mean()), 4), "played_on_proven_1": round(float(m[l > .9999].mean()), 4) if (l > .9999).any() else None,
                                      "played_on_open": round(float(m[~ex].mean()), 4) if (~ex).any() else None, "starts_by_wins_of_4": np.bincount((t >= n).sum(1), minlength=5).tolist(),
                                      "mc_se_fixed_starts": round(float(np.sqrt((m * (1 - m) / (t.shape[1] - 1)).sum()) / N), 4)}
    base, J["paired_total_gain"] = "m6s2_run9-b16d5", {}
    for b0 in ("m6s2_run9-b16d5", "v2-b16d5"):
        u = table(b0, cs[b0][:4])
        J["paired_total_gain"][f"{top_c} minus {b0}"] = {f"P{n}": [round(float((t >= n).mean() - (u >= n).mean()), 4), round(boot(((t >= n).astype(float) - (u >= n)).mean(1)), 4)] for n in range(1, 6)}
    for c, e in cs.items():
        if len(e) >= 16:
            t = table(c, e)
            J["per_start"][c] = {f"P{n}": (t >= n).mean(1).round(4).tolist() for n in range(1, 6)}
            k = len(e)
            J["configs"][c]["starts_by_rate"] = {f"P{n}": {"0": int((x == 0).sum()), "0-0.05": int(((x > 0) & (x <= .05)).sum()), "0.05-0.95": int(((x > .05) & (x < .95)).sum()),
                                                                 "0.95-1": int(((x >= .95) & (x < 1)).sum()), "1": int((x == 1).sum())} for n in range(1, 6) for x in [(t >= n).mean(1)]}
    J["pairs"] = {}
    for x, y in [(f"m6s2_run9-b{b}d5-t{t}", f"m6s2_run9-b{b}d5") for t in (3, 4) for b in (16, 64, 256)] + [(f"m6s2_run9m171-b{b}d5", f"m6s2_run9-b{b}d5") for b in (16, 64, 256)] \
            + [(f"m6s2_run9-b256d5-t{t}", "m6s2_run9-b1024d5") for t in (3, 4)] + [("m6s2_run9m171-b256d5", "m6s2_run9-b1024d5")] \
            + [(f"m6s2_run9-b256d5-t{t}", f"m6s2_run9-b16d5-t{t}") for t in (3, 4)] + [("m6s2_run9m171-b256d5", "m6s2_run9m171-b16d5")]:
        if x in cs and y in cs:
            e = sorted(set(cs[x]) & set(cs[y]))
            u, v = table(x, e), table(y, e)
            J["pairs"][f"{x} minus {y}"] = {f"P{n}": [round(float((u >= n).mean() - (v >= n).mean()), 4), round(boot(((u >= n).astype(float) - (v >= n)).mean(1)), 4)] for n in range(1, min(aim(x), aim(y)) + 1)}
    J["optimum_range"] = {}
    for n in range(1, 6):                                                              # best player per n (4 common episodes) .. mean of the exact upper limits
        b = {c: float((table(c, e[:4]) >= n).mean()) for c, e in cs.items() if len(e) >= 4 and aim(c) >= n}
        c = max(b, key=b.get)
        J["optimum_range"][f"P{n}"] = {"played_best": round(b[c], 4), "player": c, "upper": round(float(hi[:, n - 1].mean()), 4)}
    J["exact"] = [x.strip() for f in glob.glob(os.path.join(D, "exact*.log")) for x in open(f) if x.startswith("exact n=")]
    out = os.path.join(HERE, "results", "strong-play-20261222.json")
    json.dump(J, open(out, "w"), indent=1)
    print(json.dumps({k: J[k] for k in ("ladders", "start_values", "paired_total_gain", "clairvoyant", "exact")})[:200])


if __name__ == "__main__" and a[0] == "report-json":
    summary()
