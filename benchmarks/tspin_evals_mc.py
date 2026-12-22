"""G6: Monte Carlo check of the multi-head net (tspin_evals_train.py) on held-out real full boards.

Usage: <venv python> tspin_evals_mc.py <net.pt> <out.json> [--per-bucket 150] [--games 24] [--threads 6] [--exe EdgeVerify.exe]
           [--gpu-gb 2.5] [--seed 20261222] [--policies pi5,VP+,AP+,V,A,Q1,Q2,F7,F14,D1,D2,P5] [--cpu] [--p-net m5f/models/control_final.pt]

Starts: results/m2/boards_full.jsonl (states of real games; the nets never saw them), at most one state per round,
--per-bucket states per bucket of the lowest column height (0-2, 3-5, 6-9, 10+). Real board and HOLD; bag = the real
remainder including the current piece, which is drawn again at random (the net's state is "before the draw").
VP+ / AP+ = greedy on [r + VP(child)] / [r + AP(child)]: one improvement step over pi5, renewed every turn.
Every evaluation is played with ITS OWN greedy 1-ply policy (no look at the next queue) and compared with the net value of
the start state; pi5 checks all pi5 columns in one run. Greedy play is a lower bound of the optimum, so for the own-optimum
columns `net - MC` = net error + loss of the greedy policy; for the pi5 columns the MC is an unbiased estimate of the target.
Round ids are used in memory only (one state per round); nothing derived from them is printed or saved.
"""
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tspin_evals_net import COL, NAMES, Net, child_scores, decode  # noqa: E402

A_ = sys.argv[1:]


def o_(n, d):
    return type(d)(A_[A_.index(n) + 1]) if n in A_ else d


NETF, OUTJ = A_[0], A_[1]
PER, GAMES, THREADS, SEED = o_("--per-bucket", 150), o_("--games", 24), o_("--threads", 6), o_("--seed", 20261222)
M2 = os.path.join(HERE, "results", "m2")
EXE = os.path.abspath(o_("--exe", os.path.join(M2, "g6", "exe", "EdgeVerify.exe")))
POL = o_("--policies", "pi5,VP+,AP+,V,A,Q1,Q2,F7,F14,D1,D2,P5").split(",")
PNET = o_("--p-net", os.path.join(M2, "m5f", "models", "control_final.pt"))
CPU = "--cpu" in A_
if not CPU and os.path.exists(os.path.join(M2, "g6", "train", "stop")):  # the GPU was released on request
    sys.exit(0)
dev = torch.device("cpu" if CPU else "cuda")
torch.set_num_threads(THREADS)
if not CPU:
    torch.cuda.set_per_process_memory_fraction(o_("--gpu-gb", 2.5) * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
t0_ = time.time()


def log(*a):
    print(f"[{(time.time() - t0_) / 60:6.1f}m]", *a, flush=True)


HOLD_EMPTY, MAXN, T = 7, 5, 5
S_ = open(os.path.join(HERE, "m5c2_fullboard_fvi.py"), encoding="utf-8").read()
exec(S_[S_.index("BITS = torch.arange(10"):S_.index("NF = feat_a(")])  # noqa: S102  feat_a, MLP: identical encoding
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])
TMP = os.path.join(M2, "g6", f"mc-{os.getpid()}")
POP10 = np.array([bin(i).count("1") for i in range(1024)])


def expand(rows, hold, p):
    r = np.zeros(len(rows), REC)
    r["rows"][:, :20], r["hold"], r["bag"] = rows, hold, 1 << p
    r.tofile(TMP + "-in.bin")
    subprocess.run([EXE, "fullboard-expand", TMP + "-in.bin", TMP + "-out.bin", str(THREADS)], check=True, capture_output=True, timeout=900)
    data = np.fromfile(TMP + "-out.bin", np.uint8)
    cnt, hdr, pos = np.zeros(len(r), np.int64), np.zeros(len(r), np.int64), 16
    for i in range(len(r)):
        cnt[i], hdr[i] = struct.unpack_from("<i", data, pos + 4)[0], pos
        pos += 8 + 88 * int(cnt[i])
    k = np.ones(len(data), bool)
    k[:16] = False
    k[hdr[:, None] + np.arange(8)] = False
    return np.repeat(np.arange(len(r)), cnt), data[k].view(CH).reshape(-1)


@torch.no_grad()
def val(net, rows, hold, bag):
    out = []
    for k in range(0, len(rows), 65536):
        s = slice(k, k + 65536)
        x = feat_a(*(torch.from_numpy(np.asarray(a[s], np.int64)).to(dev) for a in (rows, hold, bag)))
        if isinstance(net, Net):
            out.append(decode(net(x)))
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net.net(x)
            v = torch.zeros(len(x), len(NAMES), device=dev)
            v[:, :5] = torch.sigmoid(z.float())
            out.append(v)
    return torch.cat(out) if out else torch.zeros((0, len(NAMES)), device=dev)


def lines_of(before, after, spin):
    return np.where(spin, (POP10[before].sum(1) + 4 - POP10[after].sum(1)) // 10, 0)


def play(net, pol, rows0, hold0, bag0, seed):
    """Greedy play of one policy. Returns the per-game record."""
    rng = np.random.default_rng(seed)
    n = len(rows0)
    rows, hold, bag = rows0.astype(np.int64).copy(), hold0.copy(), bag0.copy()
    rec = {k: np.zeros(n) for k in ("spins", "att", "tsd", "first_kind", "first_turn", "first_holes", "tdraws", "tok", "turns")}
    alive = np.arange(n)
    t = 0
    while len(alive) and t < 2000:
        mem = ((bag[alive, None] >> np.arange(7)) & 1).astype(float)
        p = (np.cumsum(mem, 1) <= rng.random(len(alive))[:, None] * mem.sum(1, keepdims=True)).sum(1)
        rest = bag[alive] & ~(1 << p)
        bn = np.where(rest == 0, 127, rest)
        o, ch = expand(rows[alive], hold[alive], p)
        cr = ch["rows"][:, :20].astype(np.int64)
        kind = ch["kind"].astype(np.int64)
        ln = lines_of(rows[alive][o], cr, kind > 0)
        att = np.where(kind == 1, (ln == 2) * 1.0, np.array([0, 0, 2, 4, 6.0])[kind])
        v = val(net, cr, ch["hold"].astype(np.int64), bn[o])
        sc = child_scores(v, torch.from_numpy(p[o]).to(dev), torch.from_numpy(kind).to(dev), torch.from_numpy(att).to(dev).float()).cpu().numpy()
        a = alive
        if pol in ("V", "A", "VP+", "AP+"):
            col = np.full(len(a), COL[pol.rstrip("+")])
            if pol[-1] == "+":
                gain = kind > 0 if pol[0] == "V" else att
                sc[:, col[0]] = v[:, col[0]].cpu().numpy() + gain
        elif pol == "pi5":
            col = np.full(len(a), COL["P5"])
        elif pol[0] == "Q":
            col = COL["Q1"] + int(pol[1:]) - 1 - rec["tsd"][a].astype(int)
        elif pol[0] == "P":
            col = COL["P1"] + int(pol[1:]) - 1 - rec["spins"][a].astype(int)
        elif pol[0] == "F":
            col = np.full(len(a), COL["F1"] + int(pol[1:]) - 1 - t)
        else:
            col = COL["D1"] + int(pol[1:]) - 1 - rec["tok"][a].astype(int)
        s = sc[np.arange(len(o)), col[o]]
        order = np.lexsort((-s, o))
        c = order[np.r_[0, np.nonzero(np.diff(o[order]))[0] + 1]] if len(o) else np.zeros(0, np.int64)
        g = a[o[c]]
        kk = kind[c]
        rec["tdraws"][a] += p == T
        rec["tok"][g] += (kk > 0) & (p[o[c]] == T)
        f = (kk > 0) & (rec["spins"][g] == 0)
        rec["first_kind"][g[f]], rec["first_turn"][g[f]] = kk[f], t + 1
        rec["first_holes"][g[f]] = POP10[cr[c][f][:, 1:] & ~cr[c][f][:, :-1]].sum(1)
        rec["spins"][g] += kk > 0
        rec["att"][g] += att[c]
        rec["tsd"][g] += kk >= 3
        rec["turns"][g] += 1
        rows[g], hold[g], bag[g] = cr[c], ch["hold"][c], bn[o[c]]
        t += 1
        if pol in ("V", "A", "pi5", "VP+", "AP+"):
            stop = np.zeros(len(g), bool)
        elif pol[0] == "Q":
            stop = rec["tsd"][g] >= int(pol[1:])
        elif pol[0] == "P":
            stop = rec["spins"][g] >= int(pol[1:])
        elif pol[0] == "F":
            stop = (rec["spins"][g] > 0) | (t >= int(pol[1:]))
        else:
            stop = (rec["tok"][g] < rec["tdraws"][g]) | (rec["tok"][g] >= int(pol[1:]))
        alive = g[~stop]
    rec["cap"] = len(alive)
    return rec


def main():
    from collections import defaultdict
    rng = np.random.default_rng(SEED)
    by, pop = defaultdict(list), np.zeros(4, np.int64)
    rounds = {}
    for line in open(os.path.join(M2, "boards_full.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        r = list(e["rows"])
        while r and r[-1] == 0:
            r.pop()
        if len(r) > 20 or any(not 0 <= x < 1023 for x in r):
            continue
        r += [0] * (20 - len(r))
        a = np.array(r)
        h = max(0, 0)
        occ = (a[:, None] >> np.arange(10)) & 1
        h = int((occ * np.arange(1, 21)[:, None]).max(0).min())
        b = 0 if h <= 2 else 1 if h <= 5 else 2 if h <= 9 else 3
        pop[b] += 1
        cur = "ijlostz".index(e["cur"])
        br = sum(1 << "ijlostz".index(c) for c in e["bag_rem"])
        by[b].append((rounds.setdefault(e["id"], len(rounds)), r, 7 if e["hold"] is None else "ijlostz".index(e["hold"]), br | 1 << cur))
    used, sel, bk = set(), [], []
    for b in (3, 2, 1, 0):  # rare bucket first; one state per round
        k = 0
        for i in rng.permutation(len(by[b])):
            g, *s = by[b][i]
            if g in used:
                continue
            used.add(g); sel.append(s); bk.append(b); k += 1
            if k == PER:
                break
    del by, rounds, used
    bk = np.array(bk)
    rows, hold, bag = np.array([s[0] for s in sel]), np.array([s[1] for s in sel]), np.array([s[2] for s in sel])
    S = len(rows)
    w = np.array([pop[b] / pop.sum() / (bk == b).sum() for b in bk])  # population weight per start
    net = Net(155).to(dev).eval()
    net.load_state_dict(torch.load(NETF, map_location=dev))
    old = MLP(155).to(dev).eval()
    old.load_state_dict(torch.load(PNET, map_location=dev))
    pred = val(net, rows, hold, bag).cpu().numpy().astype(np.float64)
    pold = val(old, rows, hold, bag).cpu().numpy().astype(np.float64)[:, :5]
    BK = ["0-2", "3-5", "6-9", "10+"]
    R = {"net": os.path.basename(NETF), "starts": S, "starts_per_bucket": {BK[b]: int((bk == b).sum()) for b in range(4)},
         "population_share": {BK[b]: round(float(pop[b] / pop.sum()), 4) for b in range(4)}, "games_per_start": GAMES, "seed": SEED,
         "P_heads_new_minus_old": {"mean": np.round((pred[:, :5] - pold).mean(0), 4).tolist(), "mean_abs": np.round(np.abs(pred[:, :5] - pold).mean(0), 4).tolist(),
                                   "display_2dec_changed_share": np.round((np.round(pred[:, :5], 2) != np.round(pold, 2)).mean(0), 3).tolist()}, "evals": {}, "cross": {}, "play_minutes": {}}
    log("starts", R["starts_per_bucket"], "population", R["population_share"], "P drift", json.dumps(R["P_heads_new_minus_old"]))
    G = [np.repeat(x, GAMES, 0) for x in (rows, hold, bag)]

    def cmp(name, p, x, edges=None):
        x = x.reshape(S, GAMES)
        e = x.mean(1)
        d = p - e
        noise = x.std(1, ddof=1) / np.sqrt(GAMES) * np.sqrt(2 / np.pi)
        hw = lambda q: round(float(1.96 * q.std(ddof=1) / np.sqrt(len(q))), 4)
        row = {"net_mean": round(float(p.mean()), 4), "mc_mean": round(float(e.mean()), 4), "net_minus_mc": round(float(d.mean()), 4), "ci95_half": hw(d),
               "mean_abs_err": round(float(np.abs(d).mean()), 4), "noise_only_mean_abs": round(float(noise.mean()), 4),
               "corr": round(float(np.corrcoef(p, e)[0, 1]), 3) if p.std() > 0 and e.std() > 0 else None,
               "population_weighted": {"net": round(float((w * p).sum()), 4), "mc": round(float((w * e).sum()), 4), "mean_abs_err": round(float((w * np.abs(d)).sum()), 4)},
               "buckets": {BK[b]: {"net": round(float(p[bk == b].mean()), 4), "mc": round(float(e[bk == b].mean()), 4), "diff": round(float(d[bk == b].mean()), 4), "ci95_half": hw(d[bk == b]),
                                   "mae": round(float(np.abs(d[bk == b]).mean()), 4), "noise": round(float(noise[bk == b].mean()), 4)} for b in range(4)}}
        ed = np.quantile(p, np.linspace(0, 1, 7)) if edges is None else edges
        row["calibration"] = []
        for i in range(len(ed) - 1):
            m = (p >= ed[i]) & ((p < ed[i + 1]) if i < len(ed) - 2 else (p <= ed[i + 1]))
            if m.sum() >= 5:
                row["calibration"].append({"from": round(float(ed[i]), 3), "to": round(float(ed[i + 1]), 3), "n": int(m.sum()), "net": round(float(p[m].mean()), 4), "mc": round(float(e[m].mean()), 4)})
        R["evals"][name] = row
        log(name, json.dumps({k: row[k] for k in ("net_mean", "mc_mean", "net_minus_mc", "ci95_half", "mean_abs_err", "noise_only_mean_abs", "corr")}))

    PE = np.array([0, .1, .3, .5, .7, .9, 1.0])
    for j, pol in enumerate(POL):
        t1 = time.time()
        r = play(net, pol, *G, seed=SEED + 10 * j)
        assert r["cap"] == 0
        R["play_minutes"][pol] = round((time.time() - t1) / 60, 1)
        c = lambda n: pred[:, COL[n]]
        if pol in ("V", "A", "pi5", "VP+", "AP+"):
            R["cross"][pol] = {"spins": round(float(r["spins"].mean()), 3), "attack": round(float(r["att"].mean()), 3), "attack_plus1_per_later_spin": round(float((r["att"] + np.maximum(r["spins"] - 1, 0)).mean()), 3),
                               "share_ge1": round(float((r["spins"] >= 1).mean()), 4), "share_ge5": round(float((r["spins"] >= 5).mean()), 4), "share_tsd_ge1": round(float((r["tsd"] >= 1).mean()), 4),
                               "tsd_per_game": round(float(r["tsd"].mean()), 3), "turns_per_game": round(float(r["turns"].mean()), 1), "max_spins": int(r["spins"].max())}
            log("cross", pol, json.dumps(R["cross"][pol]))
        if pol[-1] == "+":  # value of the improved policy against the pi5 value it starts from
            cmp(pol, c(pol[:-1]), r["spins"] if pol[0] == "V" else r["att"])
        elif pol == "V":
            cmp("V", c("V"), r["spins"])
        elif pol == "A":
            cmp("A", c("A"), r["att"])
        elif pol == "pi5":
            for i in range(1, 5):
                cmp(f"K{i}", c(f"K{i}"), (r["first_kind"] == i) * 1.0, PE)
            cmp("VP", c("VP"), r["spins"]); cmp("AP", c("AP"), r["att"]); cmp("N", c("N"), r["first_turn"]); cmp("H", c("H"), r["first_holes"])
            ks = pred[:, COL["K1"]:COL["K1"] + 4].sum(1)
            fs = r["spins"].reshape(S, GAMES) > 0
            ok = (fs.sum(1) >= 5) & (ks > 0.05)
            for nm, col, key in (("turns_to_next_spin_given_spin", "N", "first_turn"), ("holes_after_next_spin_given_spin", "H", "first_holes")):
                q = c(col)[ok] / ks[ok]
                m = r[key].reshape(S, GAMES).sum(1)[ok] / fs.sum(1)[ok]
                R["evals"][nm] = {"starts": int(ok.sum()), "net_mean": round(float(q.mean()), 3), "mc_mean": round(float(m.mean()), 3), "mean_abs_err": round(float(np.abs(q - m).mean()), 3),
                                  "corr": round(float(np.corrcoef(q, m)[0, 1]), 3)}
                log(nm, json.dumps(R["evals"][nm]))
        elif pol[0] == "Q":
            cmp(pol, c(pol), (r["tsd"] >= int(pol[1:])) * 1.0, PE)
        elif pol[0] == "P":
            cmp(pol, c(pol), (r["spins"] >= int(pol[1:])) * 1.0, PE)
        elif pol[0] == "F":
            cmp(pol, c(pol), (r["spins"] > 0) * 1.0, PE)
        else:
            cmp(pol, c(pol), (r["tok"] >= int(pol[1:])) * 1.0, PE)
        json.dump(R, open(OUTJ, "w", encoding="utf-8"), indent=1)
    if "P5" in POL:  # the same check for the P net the training started from
        r = play(old, "P5", *G, seed=SEED + 10 * POL.index("P5"))
        x = (r["spins"] >= 5).reshape(S, GAMES).mean(1)
        R["P5_start_net"] = {"net_mean": round(float(pold[:, 4].mean()), 4), "mc_mean": round(float(x.mean()), 4)}
        log("P5 start net", json.dumps(R["P5_start_net"]))
    R["minutes"] = round((time.time() - t0_) / 60, 1)
    json.dump(R, open(OUTJ, "w", encoding="utf-8"), indent=1)
    for x in ("-in.bin", "-out.bin"):
        if os.path.exists(TMP + x):
            os.remove(TMP + x)
    log("done")


main()
