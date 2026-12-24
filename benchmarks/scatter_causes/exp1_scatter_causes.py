"""Experiment 1: Orthogonal Common-Random-Number (CRN) decomposition of undecided value scatter on v3/v4 development positions.

Separates five causes of the ~0.11 scatter on undecided tall (lowest column >= 6) positions without retraining:
  1. Evaluation protocol target mismatch: V^B(aim=n) vs V^B(aim=5) for P_2, P_3, P_4 on identical piece streams.
  2. Reference player weakness & policy ceiling: V^B - V^{run15} (all undecided tall states) and V^{B+} - V^B (stratified subset).
  3. Root m=0 pruning & timeout loss: 80 ms CPU shown value (with IsCut shift skips) vs clean GPU 64:5 (top=32) vs move-diverse top=128 + root-rescue.
  4. Fixed-policy bag/queue horizon blindness: telescoping innovations D_0..D_5 from m=0 -> m=1 (exact 7th piece) -> m=2..6 (L=32 Sobol CRN lines).
  5. In-tree move-selection & calibration gap: 1-cand run15 rollout vs multi-candidate sequential-halving B2-Tree (K0=3, K1=2, top=128) + 4-range shift.

Positions are loaded ONLY through the existing acceptance_v3 and acceptance_v4 loaders.
    python -u new/exp1_scatter_causes.py run [--dataset both|v3|v4] [--games 64] [--bplus-states 120] [--lines 32] [--chunk 64] [--gpu-gb 4.0] [--out new/out/exp1]
    python -u new/exp1_scatter_causes.py score [--dataset both|v3|v4] [--out new/out/exp1]
    python -u new/exp1_scatter_causes.py tiny [--dataset v3] [--gpu-gb 2.8]
Stop: create file STOP in the output folder; never kill a CUDA process."""
import json
import os
import sys
import time

import numpy as np
import torch

ORIG_ARGV = sys.argv[:]
NEW_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(NEW_DIR)
BENCH_DIR = os.path.join(ROOT_DIR, "benchmarks")
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)


def cli_opt(name, default):
    if name in ORIG_ARGV:
        idx = ORIG_ARGV.index(name)
        if idx + 1 < len(ORIG_ARGV):
            return type(default)(ORIG_ARGV[idx + 1])
    return default


OUT_DIR = os.path.abspath(cli_opt("--out", os.path.join(NEW_DIR, "out", "exp1")))

sys.argv = [ORIG_ARGV[0]]
import acceptance_v3 as V3  # noqa: E402
D_V3 = os.path.join(V3.A.M2, "acceptance-v3")
FROZEN_V3 = os.path.join(V3.HERE, "results", "acceptance-v3-frozen.json")

sys.argv = ["acceptance_v4.py"]
import acceptance_v4 as V4  # noqa: E402
D_V4 = V4.D

sys.argv = ORIG_ARGV[:]
os.chdir(BENCH_DIR)

import m6_common as C  # noqa: E402
import m6_fast  # noqa: E402
import m6_refine as E_  # noqa: E402
import m6_refine_b as G  # noqa: E402
import m6_refine_player as P1  # noqa: E402
import refit_w5 as W  # noqa: E402
from m6_common import dev  # noqa: E402

C.move_feats = m6_fast.move_feats
m6_fast.ROOTS = 2048  # avoid CAP = 7,864,320 overflow on 4096-root look-ahead chunks

CAP, GROUPS = P1.CAP, 512
LOW_U, HIGH_U = 0.005, 0.995
B_CFG = (3, 0.20, 128, 8, False)
BPLUS_CFG = (4, 0.25, 128, 16, True)     # K=4, close=0.25, top=128 + root-rescue, L=16, depth m=3
DECISION_THRESHOLD_STREE6 = 0.75         # pre-fixed gate: >= 75% noise-removed MSE cut at m=6 -> proceed with search-only B2-Tree (Exp 2)
DECISION_THRESHOLD_RESID = 0.20          # pre-fixed gate: > 20% irreducible m=6 leaf residual -> trigger Exp 4 & Exp 5
DECISION_THRESHOLD_AIM = 0.15            # pre-fixed gate: >= 15% of P_2..P_4 aim=5 MSE from aim mismatch -> report per-aim reference


class Stopped(Exception):
    pass


def check_stop(stop_path):
    if stop_path and os.path.exists(stop_path):
        torch.cuda.synchronize()
        raise Stopped("STOP file detected")


def atomic_savez(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ------------------------------------------------ existing v3 / v4 loaders ------------------------------------------------
def load_dev_dataset(which):
    """Loads v3 or v4 development positions strictly via acceptance_v3 / acceptance_v4 and checks official verdicts."""
    if which == "v3":
        V3.D = V3.F.D = D_V3
        z = json.load(open(FROZEN_V3, encoding="utf-8"))
        s = dict(np.load(os.path.join(D_V3, "states.npz")))
        rec = np.fromfile(os.path.join(D_V3, "states48.bin"), V3.A.REC)
        N = len(s["w"])
        lo, hi, _, _ = V3.R.bounds(N, True)
        play = {p["name"]: dict(np.load(os.path.join(D_V3, f"play-{p['name']}.npz"))) for p in z["players"]}
        head = [p["name"] for p in z["players"] if p["table"] == "headline"]
        tsv = [x.rstrip("\n").split("\t") for x in open(os.path.join(D_V3, "shown-candidate.tsv"), encoding="utf-8")]
        v = np.array([[float(y) for y in x[3:8]] for x in tsv], np.float64)
        lo_app = np.array([[float(y) for y in x[8:13]] for x in tsv], np.float64)
        hi_app = np.array([[float(y) for y in x[13:18]] for x in tsv], np.float64)
        cert = np.array([[x[18 + c] == "1" for c in range(5)] for x in tsv], bool)
        cut = np.array([x[23] == "1" for x in tsv], bool)
        L = V3.limits([play[n] for n in head], lo, hi, 0.05)
        k = V3.judge(v, L, lo, hi)
        off_path = os.path.join(V3.HERE, "results", "acceptance-v3.json")
        if os.path.exists(off_path):
            off = json.load(open(off_path, encoding="utf-8"))["tables"]["headline: one assigned player per state"]["all"]
            assert all(np.bincount(k[:, n], minlength=6).tolist() == off[f"P{n + 1}"]["counts"] for n in range(5)), "v3 verdicts differ from report"
        rate, G_ref = np.full((N, 5), np.nan), np.zeros(N, int)
        for n in head:
            i = play[n]["games"] > 0
            rate[i], G_ref[i] = play[n]["wins"][i] / np.maximum(play[n]["games"][i], 1)[:, None], play[n]["games"][i]
    elif which == "v4":
        V4.V.D = V4.V.F.D = D_V4
        z = json.load(open(os.path.join(D_V4, "frozen.json"), encoding="utf-8"))
        s = dict(np.load(os.path.join(D_V4, "states.npz")))
        rec = np.fromfile(os.path.join(D_V4, "states48.bin"), V3.A.REC)
        N = len(s["w"])
        lo, hi, _, _ = V4.R.bounds(N, True)
        play = {p["name"]: dict(np.load(os.path.join(D_V4, f"play-{p['name']}.npz"))) for p in z["players"]}
        tsv = [x.rstrip("\n").split("\t") for x in open(os.path.join(D_V4, "shown-candidate.tsv"), encoding="utf-8")]
        v = np.array([[float(y) for y in x[3:8]] for x in tsv], np.float64)
        lo_app = np.array([[float(y) for y in x[8:13]] for x in tsv], np.float64)
        hi_app = np.array([[float(y) for y in x[13:18]] for x in tsv], np.float64)
        cert = np.array([[x[18 + c] == "1" for c in range(5)] for x in tsv], bool)
        cut = np.array([x[23] == "1" for x in tsv], bool)
        al = V4.alphas(play)
        L = V4.limits(play, lo, hi, al)
        k = V3.judge(v, L, lo, hi)
        off_path = os.path.join(V3.HERE, "results", "acceptance-v4.json")
        if os.path.exists(off_path):
            off = json.load(open(off_path, encoding="utf-8"))["tables"]["headline"]["all"]
            assert all(np.bincount(k[:, n], minlength=6).tolist() == off[f"P{n + 1}"]["counts"] for n in range(5)), "v4 verdicts differ from report"
        b = play["B"]["games"] > 0
        G_ref = np.where(b, play["B"]["games"], play["run15"]["games"])
        rate = np.where(b[:, None], play["B"]["wins"], play["run15"]["wins"]) / np.maximum(G_ref, 1)[:, None]
    else:
        raise ValueError(f"unknown dataset {which}")

    rows = rec["rows"].astype(np.int16)
    hold = rec["hold"].astype(np.int64)
    win = rec["w"].astype(np.int64)
    bag = s["before"].astype(np.int64)
    assert (P1.bags(bag, win[:, 1:])[:, -1] == rec["bag"]).all(), f"{which}: bag before next[0] does not match tail in states48.bin"
    hi_disp = np.where((hi_app >= 0.0) & (hi_app <= 1.0), np.maximum(hi_app, v), 1.0)
    lo_disp = np.where((lo_app >= 0.0) & (lo_app <= 1.0), np.minimum(lo_app, v), 0.0)
    exact = (hi - lo) <= 1e-4
    undec_layer = (s["band"][:, None] >= 1) & (v > LOW_U) & (v < HIGH_U) & (~cert) & (~exact)
    undec_tall = np.nonzero(undec_layer[:, 1:].any(1))[0]  # states at 6+ with at least one undecided P_2..P_5
    w5_path = os.path.join(W.O, "fit.json")
    w5_shift = {n: json.load(open(w5_path, encoding="utf-8"))[f"P{n}"]["used"] for n in (4, 5)} if os.path.exists(w5_path) else {4: [[0.0] * 4], 5: [[0.0] * 4]}
    return dict(
        name=which, z=z, s=s, rows=rows, hold=hold, win=win, bag=bag, v=v, cert=cert, cut=cut,
        lo_disp=lo_disp, hi_disp=hi_disp, lo=lo, hi=hi, exact=exact, L=L, k=k, play=play,
        rate=rate, G_ref=G_ref, undec_layer=undec_layer, undec_tall=undec_tall, w5_shift=w5_shift,
    )


# ------------------------------------------------ search & move-diverse tree engine ------------------------------------------------
class TreeRunner:
    """Batched GPU searches on top of m6_refine.Engine (top <= 128) + root-move diversity rescue via m6_common.pick_beam."""

    def __init__(self, stop_path=None):
        self.E = E_.Engine(E_.NET, E_.SHOWN, groups=GROUPS)
        self.stop_path = stop_path
        if stop_path:
            self.E.stop = lambda: os.path.exists(stop_path)

    def _part(self, rows, hold, bag, sq, need, firsts):
        try:
            r = self.E.arrays(rows, hold.astype(np.uint8), bag, sq.astype(np.uint8), (1 << (need - 1)).astype(np.uint8), firsts=firsts)
        except E_.Cancelled as exc:
            torch.cuda.synchronize()
            raise Stopped("STOP file detected inside Engine") from exc
        except E_.Full:
            h = len(rows) // 2
            x, y = (self._part(rows[s], hold[s], bag[s], sq[s], need[s], firsts) for s in (slice(0, h), slice(h, None)))
            f = [np.concatenate([u, v]) for u, v in zip(x[1], [y[1][0] + h, *y[1][1:]])] if firsts else None
            return [np.concatenate([u, v]) for u, v in zip(x[0], y[0])], f
        idx, aim = np.arange(len(rows)), need - 1
        out_arr = [r[k][idx, aim] for k in range(6)]
        if not firsts:
            return out_arr, None
        f_raw = r[7]
        if len(f_raw[0]) == 0:
            f_arr = [
                np.zeros((0,), np.int64), np.zeros((0,), np.float64),
                np.zeros((0, 20), np.int16), np.zeros((0,), np.int64), np.zeros((0,), bool),
            ]
        else:
            f_arr = [
                f_raw[0].astype(np.int64), f_raw[2].astype(np.float64),
                f_raw[3].astype(np.int16), f_raw[4].astype(np.int64), f_raw[5].astype(bool),
            ]
        return out_arr, f_arr

    def search(self, rows, hold, bag, sq, need, firsts=False, top=32):
        """Returns [shown_p, rows, hold, spin, ok, raw_v], and optional first-move list [pos, raw_v, rows, hold, spin]."""
        check_stop(self.stop_path)
        if len(rows) == 0:
            empty = [np.zeros((0,), np.float64), np.zeros((0, 20), np.int16), np.zeros((0,), np.int64),
                     np.zeros((0,), bool), np.zeros((0,), bool), np.zeros((0,), np.float64)]
            ef = [np.zeros((0,), np.int64), np.zeros((0,), np.float64), np.zeros((0, 20), np.int16),
                  np.zeros((0,), np.int64), np.zeros((0,), bool)]
            return empty, (ef if firsts else None)
        assert top <= 128, "m6_refine.Engine.list caps top at 128"
        self.E.top, out, lists = top, [], []
        try:
            for i in range(0, len(rows), GROUPS):
                j = slice(i, i + GROUPS)
                x, f = self._part(rows[j], hold[j], bag[j], sq[j], need[j], firsts)
                out.append(x)
                if firsts:
                    lists.append([f[0].astype(np.int64) + i, *f[1:]])
        finally:
            self.E.top = 32
        return [np.concatenate(z) for z in zip(*out)], ([np.concatenate(z) for z in zip(*lists)] if firsts else None)

    def mix_shown(self, raw_v, child_q, aim_idx, ok):
        clip = self.E.clip
        lg = lambda x: np.log(np.clip(x, clip, 1.0 - clip) / (1.0 - np.clip(x, clip, 1.0 - clip)))  # noqa: E731
        co = self.E.co[aim_idx]
        p = 1.0 / (1.0 + np.exp(-(co[:, 0] + co[:, 1] * lg(raw_v) + co[:, 2] * lg(child_q))))
        return np.where(ok & (raw_v > clip), p, 0.0)

    @torch.no_grad()
    def eval_forced_root_moves(self, cr, ch, spin, bag, q5, need):
        """Exact 5-ply continuation search (depth=4, beam=64, top=32 on remaining 5 NEXT pieces) for specific proxy-starved root moves."""
        check_stop(self.stop_path)
        M = len(cr)
        if M == 0:
            return np.zeros((0,), np.float64), np.zeros((0,), np.float64), np.zeros((0,), np.float64)
        left = need - spin.astype(np.int64)
        raw_v = np.ones((M,), np.float64)
        q_val = np.ones((M,), np.float64)
        live = np.nonzero(left > 0)[0]
        if len(live):
            q_val[live] = self.E.child_net(cr[live], ch[live], bag[live], q5[live], left[live])
            af5 = P1.bags(bag[live], q5[live])
            af6 = np.concatenate([af5, af5[:, 4:5]], 1)
            sq6 = np.concatenate([q5[live], np.full((len(live), 1), 7, np.int64)], 1)
            vals = []
            for s in range(0, len(live), 256):
                e = min(s + 256, len(live))
                fr = torch.from_numpy(cr[live[s:e]]).to(dev, torch.int16)
                fh = torch.from_numpy(ch[live[s:e]]).to(dev, torch.long)
                frem = torch.from_numpy(left[live[s:e]]).to(dev, torch.long)
                sq_t = torch.from_numpy(sq6[s:e]).to(dev, torch.long)
                af_t = torch.from_numpy(af6[s:e]).to(dev, torch.long)
                n_b = len(fr)
                froot = torch.arange(n_b, device=dev)
                val_t = torch.zeros(n_b, device=dev)
                done_t = torch.zeros(n_b, dtype=torch.bool, device=dev)
                for k in range(5):
                    if len(froot) == 0:
                        break
                    o, c_r, c_h, c_kd, _ = C.children(fr, fh, sq_t[froot, k])
                    if len(o) == 0:
                        break
                    root = froot[o]
                    crem = frem[o] - (c_kd != 0).long()
                    q_k = torch.cat([sq_t[:, k + 1:6], torch.full((n_b, k), 7, dtype=torch.long, device=dev)], 1)
                    mf = C.move_feats(c_r, c_h, q_k[root], self.E.net.look)
                    v = C.child_values(self.E.prox, root, c_r, c_h, af_t[:, k], q_k, False, mf)[:, :C.NL]
                    sc = torch.where(crem <= 0, 1.0, v.gather(1, (crem - 1).clamp(min=0)[:, None]).squeeze(1))
                    if k == 4:
                        z = torch.argsort(sc, descending=True, stable=True)
                        z = z[torch.argsort(root[z], stable=True)]
                        cnt = torch.bincount(root, minlength=n_b)
                        z = z[torch.arange(len(z), device=dev) - (torch.cumsum(cnt, 0) - cnt)[root[z]] < 32]
                        w = C.child_values(self.E.net, root[z], c_r[z], c_h[z], af_t[:, k], q_k, False, mf[z])[:, :C.NL]
                        w = torch.where(crem[z] <= 0, 1.0, w.gather(1, (crem[z] - 1).clamp(min=0)[:, None]).squeeze(1))
                        sc = torch.full_like(sc, -1.0)
                        sc[z] = w
                    b = C.argbest(root, sc, n_b)
                    hit = torch.zeros(n_b, dtype=torch.bool, device=dev)
                    hit[root[crem <= 0]] = True
                    done_t |= hit
                    val_t[hit] = 1.0
                    if k == 4:
                        upd = (b >= 0) & ~done_t
                        val_t[upd] = sc[b[upd]]
                        break
                    sub_b = torch.nonzero(~done_t[root]).squeeze(1)
                    if len(sub_b) == 0:
                        break
                    key = (c_r[sub_b].long() * C._HW[:20]).sum(1) + c_h[sub_b] * C._HW[20] + crem[sub_b] * C._HW[21]
                    key = key ^ (root[sub_b] * 0x9E3779B97F4A7C1)
                    idx_s = torch.argsort(key)
                    kk_s = key[idx_s]
                    sub_b = sub_b[idx_s[torch.cat([torch.ones(1, dtype=torch.bool, device=dev), kk_s[1:] != kk_s[:-1]])]]
                    sub_b = sub_b[torch.argsort(sc[sub_b], descending=True, stable=True)]
                    sub_b = sub_b[torch.argsort(root[sub_b], stable=True)]
                    rs = root[sub_b]
                    cnt = torch.bincount(rs, minlength=n_b)
                    sub_b = sub_b[(torch.arange(len(rs), device=dev) - (torch.cumsum(cnt, 0) - cnt)[rs]) < 64]
                    fr, fh, froot, frem = c_r[sub_b], c_h[sub_b], root[sub_b], crem[sub_b]
                vals.append(val_t.double().cpu().numpy())
            raw_v[live] = np.concatenate(vals)
        p_shown = self.mix_shown(raw_v, q_val, need - 1, np.ones((M,), bool))
        return p_shown, raw_v, q_val

    @torch.no_grad()
    def diverse_candidates(self, rows, hold, bag, win, need, K=3, close=0.20, rescue=True, top=128, base32=None):
        """Candidate 0 = run15 (top=32); candidates 1..K-1 from top + optional rescue of best proxy-starved root move."""
        N = len(rows)
        b32 = self.search(rows, hold, bag, win, need, firsts=False, top=32)[0] if base32 is None else base32
        if K <= 1 and not rescue:
            return dict(p32=b32[0], p128=b32[0], p_strat=b32[0], ok0=b32[4],
                        cr=b32[1][:, None], ch=b32[2][:, None], cs=b32[3][:, None],
                        valid=b32[4][:, None], vcand=b32[5][:, None])

        b128, first = self.search(rows, hold, bag, win, need, firsts=True, top=top)
        p_strat = b128[0].copy()
        v_best128 = b128[5].copy()

        if rescue and N > 0:
            o_t, cr_t, ch_t, kd_t, _ = C.children(
                torch.from_numpy(rows).to(dev, torch.int16),
                torch.from_numpy(hold).to(dev, torch.long),
                torch.from_numpy(win[:, 0]).to(dev, torch.long),
            )
            if len(o_t) > 0:
                o_np = o_t.cpu().numpy()
                cr_np = cr_t.cpu().numpy().astype(np.int16)
                ch_np = ch_t.cpu().numpy().astype(np.int64)
                sp_np = (kd_t.cpu().numpy() > 0)
                q_all = np.empty(len(o_np), np.float64)
                for s in range(0, len(o_np), 4096):
                    e = min(s + 4096, len(o_np))
                    oo = o_np[s:e]
                    q_all[s:e] = self.E.child_net(cr_np[s:e], ch_np[s:e], bag[oo], win[oo, 1:], need[oo] - sp_np[s:e])

                seen = [set() for _ in range(N)]
                for p in range(N):
                    if b32[4][p]:
                        seen[p].add((b32[1][p].tobytes(), int(b32[2][p]), bool(b32[3][p])))
                for p, _, rr, hh, ss in zip(*first):
                    seen[int(p)].add((rr.tobytes(), int(hh), bool(ss)))

                best_q = np.full(N, -1.0)
                np.maximum.at(best_q, o_np, q_all)
                pick_idx = np.full(N, -1, np.int64)
                pick_q = np.full(N, -1.0)
                for idx_m in range(len(o_np)):
                    p = int(o_np[idx_m])
                    if not b32[4][p] or b128[5][p] >= 0.999 or q_all[idx_m] < best_q[p] - 0.15 or q_all[idx_m] <= pick_q[p]:
                        continue
                    key_m = (cr_np[idx_m].tobytes(), int(ch_np[idx_m]), bool(sp_np[idx_m]))
                    if key_m not in seen[p]:
                        pick_idx[p] = idx_m
                        pick_q[p] = q_all[idx_m]

                who = np.nonzero(pick_idx >= 0)[0]
                if len(who):
                    mi = pick_idx[who]
                    p_res, v_res, _ = self.eval_forced_root_moves(cr_np[mi], ch_np[mi], sp_np[mi], bag[who], win[who, 1:], need[who])
                    better_root = v_res > v_best128[who]
                    p_strat[who] = np.where(better_root, p_res, p_strat[who])
                    first = [
                        np.concatenate([first[0], who.astype(np.int64)]),
                        np.concatenate([first[1], v_res]),
                        np.concatenate([first[2], cr_np[mi]]),
                        np.concatenate([first[3], ch_np[mi]]),
                        np.concatenate([first[4], sp_np[mi]]),
                    ]
                    order = np.argsort(first[0].astype(np.float64) * 4.0 - first[1])
                    first = [arr[order] for arr in first]

        K_eff = max(K, 1)
        if K_eff == 1:
            return dict(p32=b32[0], p128=b128[0], p_strat=p_strat, ok0=b32[4],
                        cr=b32[1][:, None], ch=b32[2][:, None], cs=b32[3][:, None],
                        valid=b32[4][:, None], vcand=b32[5][:, None])
        r2, h2, s2, ok2, v2, own = G.others(first, b32[1], b32[2], b32[3], K_eff, close)
        cr = np.concatenate([b32[1][:, None], r2], 1)
        ch = np.concatenate([b32[2][:, None], h2], 1)
        cs = np.concatenate([b32[3][:, None], s2], 1)
        valid = np.concatenate([b32[4][:, None], ok2 & b32[4][:, None]], 1)
        vcand = np.concatenate([np.where(np.isnan(own), b32[5], own)[:, None], v2], 1)
        return dict(p32=b32[0], p128=b128[0], p_strat=p_strat, ok0=b32[4],
                    cr=cr, ch=ch, cs=cs, valid=valid, vcand=vcand)


def draw_sobol(N, L, depth, seed):
    assert L <= E_.SOBOL.shape[0] and depth <= E_.SOBOL.shape[1]
    rng = np.random.default_rng([20261225, int(seed)])
    return ((E_.SOBOL[None, :L, :depth] ^ rng.integers(0, 64, (N, 1, depth))) + rng.random((N, L, depth))) / 64.0


def rao_blackwell_lines(p1_exact, have, piece1, line_vals, valid_cand, ok0, p0):
    """Exact 1/|bag| stratified average over 1st-piece reveals using L=32 Sobol lines per reveal."""
    N, K, L = line_vals.shape
    out = np.full((N, K), -np.inf, np.float64)
    for c in range(7):
        at = (piece1[:, None, :] == c) & have[:, None, c:c + 1]
        cnt = at.sum(2)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_c = np.where(cnt > 0, np.where(at, line_vals, 0.0).sum(2) / np.maximum(cnt, 1), p1_exact[:, :, c])
        add = np.where(have[:, None, c], mu_c, 0.0)
        out = np.where(c == 0, add, out + add)
    nhave = np.maximum(have.sum(1)[:, None], 1)
    out = out / nhave
    out = np.where(valid_cand, out, -np.inf)
    return out, np.where(ok0 & valid_cand[:, 0], out[:, 0], p0)


def rollout_decompose(TR, rows, hold, bag, win, aim_n, L=32, depth=6, seed=0):
    """Paired CRN rollout on N positions for aim_n:
      - 1-cand run15 fixed-policy trajectory A_0..A_depth (top=32),
      - B2-Tree sequential-halving trajectory T_0..T_depth (K0=3 move-diverse top=128 + rescue, K1=2 top=128 at m=1, pruned at m=3).
    Both use the exact same Sobol matrix u [N, L, depth]."""
    N = len(rows)
    need = np.full(N, aim_n, np.int64)
    u = draw_sobol(N, L, depth, seed)

    # 1. Root candidates (also gives p32 = A_0^{32}, p128 = A_0^{128}, p_strat = A_0^{strat128})
    root = TR.diverse_candidates(rows, hold, bag, win, need, K=3, close=0.20, rescue=True)
    p32, p128, p_strat, ok0 = root["p32"], root["p128"], root["p_strat"], root["ok0"]
    cr, ch, cs, valid = root["cr"], root["ch"], root["cs"], root["valid"]
    q5 = win[:, 1:]
    tail = P1.bags(bag, q5)[:, -1]
    after1 = P1.bags(bag, q5[:, :1])[:, 0]
    have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
    p1_draw, tail2 = G.draw(np.repeat(tail[:, None], L, 1), u[..., 0])

    # ---- Helper to run m=1..depth for either 1-cand (K0=1, K1=1, top=32) or B2-Tree (K0=3, K1=2, top=128) ----
    def run_mode(K0, K1, top_m1):
        v_c = valid[:, :K0]
        left1 = np.where(v_c, aim_n - cs[:, :K0], -9)
        P1_v = np.full((N, K0, 7), np.nan, np.float64)
        fin1 = v_c & (left1 <= 0)
        P1_v[fin1[:, :, None] & have[:, None, :]] = 1.0
        i, k, c = np.nonzero(have[:, None, :] & (v_c & (left1 > 0))[:, :, None])
        at = np.full((N, K0, 7), -1, np.int64)
        at[i, k, c] = np.arange(len(i))
        x1, f1 = TR.search(
            cr[i, k], ch[i, k], after1[i], np.concatenate([q5[i], c[:, None]], 1),
            left1[i, k], firsts=(K1 > 1 and depth >= 3), top=top_m1,
        ) if len(i) else ([np.zeros(0)] * 6, None)
        if len(i):
            P1_v[i, k, c] = x1[0]

        m1_cand = np.where(v_c, np.nanmean(np.where(have[:, None, :], P1_v, np.nan), 2), -np.inf)
        ans = np.zeros((depth + 1, N), np.float64)
        ans[0] = p_strat if K0 > 1 else p32
        pick1 = np.where(m1_cand.max(1) > m1_cand[:, 0] + 0.005, m1_cand.argmax(1), 0) if K0 > 1 else np.zeros(N, int)
        ans[1] = np.where(ok0 & v_c[:, 0], m1_cand[np.arange(N), pick1], ans[0])
        if depth < 2 or not len(i):
            for m in range(2, depth + 1):
                ans[m] = ans[1]
            return ans

        # Build line states at m=1 -> m=2..depth
        ii, kk, ll = np.nonzero(np.broadcast_to((v_c & (left1 > 0))[:, :, None], (N, K0, L)))
        j = at[ii, kk, p1_draw[ii, ll]]
        v1_line = x1[0][j].astype(np.float64)
        sp1, ok1 = x1[3][j].astype(bool), x1[4][j].astype(bool)
        l2 = left1[ii, kk] - sp1
        g2 = P1.bags(after1[ii], q5[ii][:, 1:2])[:, 0]
        q6 = np.concatenate([q5[ii][:, 1:], p1_draw[ii, ll][:, None]], 1)
        settled1 = (v1_line <= 0.02) | (v1_line >= 0.98)

        cur_val = np.zeros((2, N, K0, L), np.float64)
        for w_idx in range(2):
            cur_val[w_idx] = np.where(fin1[:, :, None], 1.0, 0.0)
            cur_val[w_idx, ii, kk, ll] = np.where(~ok1, 0.0, np.where(l2 <= 0, 1.0, v1_line))

        main_st = dict(
            pid=j.copy(), rows=x1[1][j].astype(np.int16), hold=x1[2][j].astype(np.int64),
            g=g2, q5=q6, left=l2, live=ok1 & (l2 > 0) & (~settled1), base=len(i),
        )
        paths = [(0, main_st)]
        has_alt = np.zeros((N, K0, 7), bool)
        if K1 > 1 and depth >= 3 and f1 is not None and len(i):
            ar, ah, as_, aok, _, _ = G.others(f1, x1[1].astype(np.int16), x1[2].astype(np.int64), x1[3].astype(bool), 2, 0.15)
            has_alt[i, k, c] = aok[:, 0]
            okA = aok[j, 0] & (~settled1)
            l2a = left1[ii, kk] - as_[j, 0]
            cur_val[1, ii, kk, ll] = np.where(okA & (l2a <= 0), 1.0, cur_val[0, ii, kk, ll])
            alt_st = dict(
                pid=j + 10 ** 8, rows=ar[j, 0], hold=ah[j, 0], g=g2.copy(), q5=q6.copy(),
                left=np.where(okA, l2a, -9), live=okA & (l2a > 0), base=2 * 10 ** 8,
            )
            paths.append((1, alt_st))

        tails = tail2
        pick_root = None
        for m in range(2, depth + 1):
            pieces, tails = G.draw(tails, u[..., m - 1])
            new_paths = []
            for w_idx, st in paths:
                live = np.nonzero(st["live"])[0]
                if len(live):
                    key, inv = np.unique(np.stack([st["pid"][live], pieces[ii[live], ll[live]]], 1), axis=0, return_inverse=True)
                    f = np.zeros(len(key), int)
                    f[inv.ravel()] = np.arange(len(live))
                    jj = live[f]
                    sq = np.concatenate([st["q5"][jj], pieces[ii[jj], ll[jj]][:, None]], 1)
                    xm, _ = TR.search(st["rows"][jj], st["hold"][jj], st["g"][jj], sq, st["left"][jj], firsts=False, top=32)
                    map_k = inv.ravel()
                    pm, rm, hm, spm, okm = xm[0][map_k], xm[1][map_k], xm[2][map_k], xm[3][map_k], xm[4][map_k]
                    left_next = st["left"][live] - spm
                    v_upd = np.where(~okm, 0.0, np.where(left_next <= 0, 1.0, pm))
                    cur_val[w_idx, ii[live], kk[live], ll[live]] = v_upd
                    st = {k_: (v_.copy() if isinstance(v_, np.ndarray) else v_) for k_, v_ in st.items()}
                    st["pid"][live] = st["base"] + map_k
                    st["rows"][live], st["hold"][live] = rm, hm
                    st["g"][live] = P1.bags(st["g"][live], st["q5"][live][:, 1:2])[:, 0]
                    st["q5"][live] = sq[map_k][:, 1:]
                    st["left"][live] = left_next
                    st["live"][live] = okm & (left_next > 0) & (v_upd > 0.02) & (v_upd < 0.98)
                    st["base"] = st["base"] + len(key)
                new_paths.append((w_idx, st))
            paths = new_paths

            if m == 3 and len(paths) == 2:
                # Sequential halving step 1: merge winning m=1 alt sub-moves into main state
                use_alt = np.zeros((N, K0, L), bool)
                for c_piece in range(7):
                    at_c = (p1_draw[:, None, :] == c_piece) & has_alt[:, :, c_piece:c_piece + 1]
                    cnt_c = at_c.sum(2)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        m0 = np.where(at_c, cur_val[0], 0.0).sum(2) / np.maximum(cnt_c, 1)
                        m1 = np.where(at_c, cur_val[1], 0.0).sum(2) / np.maximum(cnt_c, 1)
                    win_alt = (cnt_c >= 2) & (m1 > m0 + 0.005)
                    use_alt |= at_c & win_alt[:, :, None]
                cur_val[0] = np.where(use_alt, cur_val[1], cur_val[0])
                sel_flat = use_alt[ii, kk, ll]
                st0, st1 = paths[0][1], paths[1][1]
                for field in ("pid", "rows", "hold", "g", "q5", "left", "live"):
                    st0[field] = np.where(sel_flat[:, None] if st0[field].ndim == 2 else sel_flat, st1[field], st0[field])
                st0["base"] = max(st0["base"], st1["base"]) + 1
                paths = [(0, st0)]

            cand_scores, ans0 = rao_blackwell_lines(P1_v, have, p1_draw, cur_val[0], v_c, ok0, ans[0])
            if K0 == 1:
                ans[m] = ans0
            else:
                if m <= 3 or pick_root is None:
                    pick_m = np.where(cand_scores.max(1) > cand_scores[:, 0] + 0.005, cand_scores.argmax(1), 0)
                    if m == 3:
                        pick_root = pick_m
                        # Sequential halving step 2: prune non-selected root branches before m=4..depth
                        paths[0][1]["live"] &= (kk == pick_root[ii])
                else:
                    pick_m = pick_root
                ans[m] = np.where(ok0 & v_c[:, 0], cand_scores[np.arange(N), pick_m], ans[0])
        return ans

    A = run_mode(K0=1, K1=1, top_m1=32)
    T = run_mode(K0=3, K1=2, top_m1=128)
    return dict(p32=p32, p128=p128, p_strat=p_strat, A=A, T=T)


# ------------------------------------------------ paired CRN games (run15, B, B+) ------------------------------------------------
def play_crn_arm(TR, rows, hold, bag, aim_n, seq, cfg, rng_seed, rescue=False):
    """Plays N*G episodes with identical piece sequences `seq` [E, CAP+8]. Returns `reached` [E] int8 (0..aim_n T-spins)."""
    E = len(rows)
    rows, hold, g, left = rows.copy(), hold.copy(), bag.copy(), np.full(E, aim_n, np.int64)
    reached = np.zeros(E, np.int8)
    act = np.arange(E, dtype=np.int64)
    rng = np.random.default_rng(rng_seed)

    for t in range(CAP):
        if not len(act):
            break
        check_stop(TR.stop_path)
        sq = seq[act, t:t + 6].astype(np.int64)
        b, _ = TR.search(rows[act], hold[act], g[act], sq, left[act], firsts=False, top=32)
        nr, nh, spin, ok = b[1].copy(), b[2].copy(), b[3].copy(), b[4]

        if cfg is not None:
            K, close, top_l, L_lines, deep3 = cfg
            sub = np.nonzero(ok & (b[0] > P1.LOW) & (b[0] < P1.HIGH))[0]
            if len(sub):
                a_idx = act[sub]
                cand = TR.diverse_candidates(rows[a_idx], hold[a_idx], g[a_idx], sq[sub], left[a_idx],
                                             K=K, close=close, rescue=rescue, top=top_l, base32=[arr[sub] for arr in b])
                many = np.nonzero(cand["valid"].sum(1) > 1)[0]
                if len(many):
                    m_sub = sub[many]
                    m_act = a_idx[many]
                    cr_c, ch_c, cs_c, val_c = (cand[k][many] for k in ("cr", "ch", "cs", "valid"))
                    left_c = np.where(val_c, left[m_act][:, None] - cs_c, -9)
                    g_c, q5_c = g[m_act], sq[m_sub, 1:]
                    depth_p = 3 if deep3 else 2
                    u = ((E_.SOBOL[None, :L_lines, :depth_p] ^ rng.integers(0, 64, (len(many), 1, depth_p)))
                         + rng.random((len(many), L_lines, depth_p))) / 64.0
                    scores = eval_candidate_lines(TR, cr_c, ch_c, left_c, val_c, g_c, q5_c, u, depth=depth_p)
                    better = scores > scores[:, :1] + (0.005 if deep3 else 1e-9)
                    pick = np.where(better.any(1), scores.argmax(1), 0)
                    ar = np.arange(len(many))
                    nr[m_sub], nh[m_sub], spin[m_sub] = cr_c[ar, pick], ch_c[ar, pick], cs_c[ar, pick]

        g[act] = P1.bags(g[act], sq[:, 1:2])[:, 0]
        rows[act] = np.where(ok[:, None], nr, rows[act])
        hold[act] = np.where(ok, nh, hold[act])
        got = (spin & ok).astype(np.int8)
        reached[act] += got
        left[act] -= got
        act = act[ok & (left[act] > 0)]
    return reached


def eval_candidate_lines(TR, cr, ch, left, valid, bag, q5, u, depth=2):
    """Vectorized m=2 or m=3 candidate evaluator for B (depth=2, L=8) and B+ (depth=3, L=16)."""
    M, K = left.shape
    L = u.shape[1]
    val = np.zeros((M, K, L), np.float64)
    val[valid & (left <= 0)] = 1.0
    live_cand = valid & (left > 0)
    if not live_cand.any():
        return np.where(valid, val.mean(2), -1.0)

    tail = P1.bags(bag, q5)[:, -1]
    have = (tail[:, None] >> np.arange(7) & 1).astype(bool)
    after1 = P1.bags(bag, q5[:, :1])[:, 0]
    i, k, c = np.nonzero(have[:, None, :] & live_cand[:, :, None])
    x1, _ = TR.search(cr[i, k], ch[i, k], after1[i], np.concatenate([q5[i], c[:, None]], 1), left[i, k], firsts=False, top=32)
    P1_v = np.zeros((M, K, 7), np.float64)
    P1_v[valid[:, :, None] & (left <= 0)[:, :, None] & have[:, None, :]] = 1.0
    P1_v[i, k, c] = x1[0]
    at = np.full((M, K, 7), -1, np.int64)
    at[i, k, c] = np.arange(len(i))

    p1, tails = G.draw(np.repeat(tail[:, None], L, 1), u[..., 0])
    ii, kk, ll = np.nonzero(np.broadcast_to(live_cand[:, :, None], (M, K, L)))
    j = at[ii, kk, p1[ii, ll]]
    ok1, sp1, v1 = x1[4][j], x1[3][j], x1[0][j]
    l2 = left[ii, kk] - sp1
    val[ii, kk, ll] = np.where(~ok1, 0.0, np.where(l2 <= 0, 1.0, v1))
    st = dict(
        pid=j.copy(), rows=x1[1][j].astype(np.int16), hold=x1[2][j].astype(np.int64),
        g=P1.bags(after1[ii], q5[ii][:, 1:2])[:, 0],
        q5=np.concatenate([q5[ii][:, 1:], p1[ii, ll][:, None]], 1),
        left=l2, live=ok1 & (l2 > 0) & (v1 > 0.02) & (v1 < 0.98), base=len(i),
    )
    for m in range(2, depth + 1):
        pieces, tails = G.draw(tails, u[..., m - 1])
        live = np.nonzero(st["live"])[0]
        if not len(live):
            break
        key, inv = np.unique(np.stack([st["pid"][live], pieces[ii[live], ll[live]]], 1), axis=0, return_inverse=True)
        f = np.zeros(len(key), int)
        f[inv.ravel()] = np.arange(len(live))
        jj = live[f]
        sq = np.concatenate([st["q5"][jj], pieces[ii[jj], ll[jj]][:, None]], 1)
        xm, _ = TR.search(st["rows"][jj], st["hold"][jj], st["g"][jj], sq, st["left"][jj], firsts=False, top=32)
        mk = inv.ravel()
        pm, rm, hm, spm, okm = xm[0][mk], xm[1][mk], xm[2][mk], xm[3][mk], xm[4][mk]
        ln = st["left"][live] - spm
        vu = np.where(~okm, 0.0, np.where(ln <= 0, 1.0, pm))
        val[ii[live], kk[live], ll[live]] = vu
        st["pid"][live] = st["base"] + mk
        st["rows"][live], st["hold"][live] = rm, hm
        st["g"][live] = P1.bags(st["g"][live], st["q5"][live][:, 1:2])[:, 0]
        st["q5"][live] = sq[mk][:, 1:]
        st["left"][live] = ln
        st["live"][live] = okm & (ln > 0) & (vu > 0.02) & (vu < 0.98)
        st["base"] += len(key)

    scores, _ = rao_blackwell_lines(P1_v, have, p1, val, valid, np.ones(M, bool), np.zeros(M))
    return np.where(valid, scores, -1.0)


def make_crn_sequences(bag, win, G_ep, seed):
    ep = np.repeat(np.arange(len(bag)), G_ep)
    t_bag = torch.from_numpy(bag[ep].astype(np.int64)).to(dev)
    t_forced = torch.from_numpy(win[ep, 1:].astype(np.int64)).to(dev)
    seq = C.make_sequences(t_bag, t_forced, CAP + 8, int(seed))[0].cpu().numpy()
    return np.concatenate([win[ep, :1].astype(np.uint8), seq], 1)


# ------------------------------------------------ run / score / tiny ------------------------------------------------
def select_bplus_subset(ds, max_states):
    ix = ds["undec_tall"]
    if len(ix) <= max_states:
        return ix
    rng = np.random.default_rng(20261225 + (0 if ds["name"] == "v3" else 1))
    b1 = ix[ds["s"]["band"][ix] == 1]
    b2 = ix[ds["s"]["band"][ix] == 2]
    n2 = min(len(b2), (max_states * 2) // 3)
    n1 = min(len(b1), max_states - n2)
    pick = np.concatenate([rng.choice(b1, n1, replace=False), rng.choice(b2, n2, replace=False)])
    return np.sort(pick)


def run_dataset(TR, ds, G_ep, bplus_states, L_lines, chunk_sz):
    name = ds["name"]
    ds_id = 0 if name == "v3" else 1
    ix_all = ds["undec_tall"]
    bp_set = set(select_bplus_subset(ds, bplus_states).tolist())
    G_bp = min(G_ep, 32)
    os.makedirs(OUT_DIR, exist_ok=True)

    for part, s in enumerate(range(0, len(ix_all), chunk_sz)):
        e = min(s + chunk_sz, len(ix_all))
        sub_ix = ix_all[s:e]
        out_f = os.path.join(OUT_DIR, f"{name}-part-{s:04d}.npz")
        if os.path.exists(out_f):
            continue
        check_stop(TR.stop_path)
        t0, s0 = time.time(), TR.E.searches
        r_s, h_s, g_s, w_s = ds["rows"][sub_ix], ds["hold"][sub_ix], ds["bag"][sub_ix], ds["win"][sub_ix]

        # Stage A: Paired CRN games on identical sequences
        seq = make_crn_sequences(g_s, w_s, G_ep, 810_000 + ds_id * 10_000 + part)
        ep = np.repeat(np.arange(len(sub_ix)), G_ep)
        reach_r15 = play_crn_arm(TR, r_s[ep], h_s[ep], g_s[ep], 5, seq, None, [11, ds_id, part]).reshape(len(sub_ix), G_ep)
        reach_B5 = play_crn_arm(TR, r_s[ep], h_s[ep], g_s[ep], 5, seq, B_CFG, [12, ds_id, part]).reshape(len(sub_ix), G_ep)

        won_B_aim = np.full((3, len(sub_ix), G_ep), -1, np.int8)  # aims 2, 3, 4 on undecided layers
        for ai, aim_n in enumerate((2, 3, 4)):
            need_mask = ds["undec_layer"][sub_ix, aim_n - 1]
            loc = np.nonzero(need_mask)[0]
            if len(loc):
                ep_loc = np.repeat(loc, G_ep)
                seq_loc = seq.reshape(len(sub_ix), G_ep, -1)[loc].reshape(-1, seq.shape[1])
                rc = play_crn_arm(TR, r_s[ep_loc], h_s[ep_loc], g_s[ep_loc], aim_n, seq_loc, B_CFG, [20 + aim_n, ds_id, part])
                won_B_aim[ai, loc] = (rc.reshape(len(loc), G_ep) >= aim_n).astype(np.int8)

        bp_loc = np.array([j for j, idx_g in enumerate(sub_ix.tolist()) if idx_g in bp_set], np.int64)
        reach_Bp = np.full((len(sub_ix), G_bp), -1, np.int8)
        if len(bp_loc):
            ep_bp = np.repeat(bp_loc, G_bp)
            seq_bp = seq.reshape(len(sub_ix), G_ep, -1)[bp_loc, :G_bp].reshape(-1, seq.shape[1])
            rc_bp = play_crn_arm(TR, r_s[ep_bp], h_s[ep_bp], g_s[ep_bp], 5, seq_bp, BPLUS_CFG, [30, ds_id, part], rescue=True)
            reach_Bp[bp_loc] = rc_bp.reshape(len(bp_loc), G_bp)

        # Stage B: Paired CRN rollout & tree decomposition for P_2..P_5
        p32_all = np.full((len(sub_ix), 4), np.nan)
        p128_all = np.full((len(sub_ix), 4), np.nan)
        pstrat_all = np.full((len(sub_ix), 4), np.nan)
        A_all = np.full((7, len(sub_ix), 4), np.nan)
        T_all = np.full((7, len(sub_ix), 4), np.nan)
        for li, aim_n in enumerate((2, 3, 4, 5)):
            loc = np.nonzero(ds["undec_layer"][sub_ix, aim_n - 1])[0]
            if not len(loc):
                continue
            d_max = 4 if aim_n == 2 else 6
            dec = rollout_decompose(TR, r_s[loc], h_s[loc], g_s[loc], w_s[loc], aim_n, L=L_lines, depth=d_max,
                                    seed=820_000 + ds_id * 10_000 + aim_n * 1000 + s)
            p32_all[loc, li], p128_all[loc, li], pstrat_all[loc, li] = dec["p32"], dec["p128"], dec["p_strat"]
            A_all[:d_max + 1, loc, li] = dec["A"]
            T_all[:d_max + 1, loc, li] = dec["T"]
            if d_max < 6:
                A_all[d_max + 1:, loc, li] = dec["A"][d_max]
                T_all[d_max + 1:, loc, li] = dec["T"][d_max]

        m6_fast.check()
        atomic_savez(
            out_f, ix=sub_ix, reach_r15=reach_r15, reach_B5=reach_B5, won_B_aim=won_B_aim, reach_Bp=reach_Bp,
            p32=p32_all, p128=p128_all, pstrat=pstrat_all, A=A_all, T=T_all,
        )
        print(json.dumps({
            "dataset": name, "chunk": [int(s), int(e)], "of": int(len(ix_all)),
            "seconds": round(time.time() - t0, 1), "searches": int(TR.E.searches - s0),
            "gpu_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
        }), flush=True)


def weighted_boot(values, weights, games, draws=2000, seed=20261225):
    g = np.unique(games, return_inverse=True)[1]
    ng = int(g.max()) + 1
    rng = np.random.default_rng(seed)
    mult = np.stack([np.bincount(rng.integers(0, ng, ng), minlength=ng) for _ in range(draws)]).astype(np.float64)[:, g]
    ww = weights.astype(np.float64)
    est = float((ww * values).sum() / max(ww.sum(), 1e-12))
    b = (mult * ww * values).sum(1) / np.maximum((mult * ww).sum(1), 1e-12)
    return est, float(b.std()), b


def nonneg_shifts(raw_v, target_y, game, minh, weights, which="best", draws=100, seed=1):
    sh = W.shifts(np.clip(raw_v, 1e-4, 1.0 - 1e-4), target_y, game, minh, draws=draws, seed=seed, w=weights, split=False)[which]
    if which == "best":
        sh = [W.ordered([max(0.0, float(x)) for x in row]) for row in sh]
    return sh


def cv_four_range(raw_v, target_y, game, minh, weights, which="best", seed=7, draws=100):
    """5-fold replay-game cross-validated 4-range piecewise logit shift with non-negative ordered shifts."""
    v = np.clip(raw_v, 1e-4, 1.0 - 1e-4)
    g = np.unique(game, return_inverse=True)[1]
    fold = np.random.default_rng(seed).permutation(g.max() + 1)[g] % 5
    new = v.copy()
    for i in range(5):
        t, o = fold != i, fold == i
        sh = nonneg_shifts(v[t], target_y[t], game[t], minh[t], weights[t], which=which, draws=draws, seed=1)
        new[o] = W.move(v[o], sh, minh[o])
    return new


def oos_four_range(raw_v, target_y, game, minh, weights):
    """5-fold replay-game cross-validated 4-range piecewise logit shift (refit_w5.shifts + move), never peeking at in-fold games."""
    if len(raw_v) < 25 or len(np.unique(game)) < 6:
        return raw_v.copy()
    return cv_four_range(raw_v, target_y, game, minh, weights, which="best", seed=7, draws=100)


def score_dataset(ds):
    name = ds["name"]
    parts = sorted(
        os.path.join(OUT_DIR, f) for f in os.listdir(OUT_DIR)
        if f.startswith(f"{name}-part-") and f.endswith(".npz") and ".tmp" not in f
    ) if os.path.isdir(OUT_DIR) else []
    assert parts, f"no finished chunks for {name} in {OUT_DIR}"
    Z = [np.load(f) for f in parts]
    ix = np.concatenate([z["ix"] for z in Z])
    assert np.array_equal(ix, ds["undec_tall"]), f"{name}: chunks cover {len(ix)} of {len(ds['undec_tall'])} states"

    reach_r15 = np.concatenate([z["reach_r15"] for z in Z], 0)
    reach_B5 = np.concatenate([z["reach_B5"] for z in Z], 0)
    won_B_aim = np.concatenate([z["won_B_aim"] for z in Z], 1)
    reach_Bp = np.concatenate([z["reach_Bp"] for z in Z], 0)
    p32 = np.concatenate([z["p32"] for z in Z], 0)
    pstrat = np.concatenate([z["pstrat"] for z in Z], 0)
    A = np.concatenate([z["A"] for z in Z], 1)
    T = np.concatenate([z["T"] for z in Z], 1)

    G_ep = reach_B5.shape[1]
    w_s = ds["s"]["w"][ix]
    g_s = ds["s"]["game"][ix]
    minh_s = ds["s"]["minh"][ix]
    hi_d = ds["hi_disp"][ix]
    v_shown = ds["v"][ix]
    cut_s = ds["cut"][ix]

    report = {"dataset": name, "undecided_tall_states": int(len(ix)), "games_per_state": int(G_ep), "cut_states": int(cut_s.sum()), "by_layer": {}}
    pool_mse0, pool_mset6, pool_w, pool_g = [], [], [], []
    aim_shares = []

    for li, aim_n in enumerate((2, 3, 4, 5)):
        sel = ds["undec_layer"][ix, aim_n - 1]
        if sel.sum() < 10:
            continue
        w = w_s[sel]
        gm = g_s[sel]
        mh = minh_s[sel]
        hd = hi_d[sel, aim_n - 1]
        vs = v_shown[sel, aim_n - 1]

        y_r15_5 = (reach_r15[sel] >= aim_n).mean(1)
        b5_mat = (reach_B5[sel] >= aim_n).astype(np.float64)
        y_b5 = b5_mat.mean(1)
        nz_b5 = (b5_mat.var(1, ddof=1) / G_ep) if G_ep > 1 else np.zeros_like(y_b5)

        if aim_n in (2, 3, 4):
            ba_mat = won_B_aim[aim_n - 2, sel].astype(np.float64)
            assert (ba_mat >= 0).all()
            y_bn = ba_mat.mean(1)
            nz_bn = (ba_mat.var(1, ddof=1) / G_ep) if G_ep > 1 else np.zeros_like(y_bn)
            diff_mat = ba_mat - b5_mat
            var_aim = diff_mat.mean(1) ** 2 - ((diff_mat.var(1, ddof=1) / G_ep) if G_ep > 1 else 0.0)
        else:
            y_bn, nz_bn, var_aim = y_b5, nz_b5, np.zeros_like(y_b5)

        # Clean GPU m=0 W5 value (without CPU 80 ms timeout cut) and move-diverse root W5 / 4-range values
        a0_32 = p32[sel, li].copy()
        a0_st = pstrat[sel, li].copy()
        if aim_n in ds["w5_shift"]:
            a0_32 = np.minimum(np.maximum(W.move(a0_32, ds["w5_shift"][aim_n], mh), a0_32), hd)
            a0_st = np.minimum(np.maximum(W.move(a0_st, ds["w5_shift"][aim_n], mh), a0_st), hd)

        a0_st_cal = np.minimum(np.maximum(oos_four_range(pstrat[sel, li], y_bn, gm, mh, w), pstrat[sel, li]), hd)
        t4_cal = np.minimum(np.maximum(oos_four_range(T[4, sel, li], y_bn, gm, mh, w), T[4, sel, li]), hd)
        t6_cal = np.minimum(np.maximum(oos_four_range(T[6, sel, li], y_bn, gm, mh, w), T[6, sel, li]), hd)
        a6_cal = np.minimum(np.maximum(oos_four_range(A[6, sel, li], y_bn, gm, mh, w), A[6, sel, li]), hd)

        sq_aim5 = (vs - y_b5) ** 2 - nz_b5
        sq0 = (vs - y_bn) ** 2 - nz_bn
        sq_a0_32 = (a0_32 - y_bn) ** 2 - nz_bn
        sq_a0_st = (a0_st - y_bn) ** 2 - nz_bn
        sq_a0_st_cal = (a0_st_cal - y_bn) ** 2 - nz_bn
        sq_a1 = (A[1, sel, li] - y_bn) ** 2 - nz_bn
        sq_a4 = (A[4, sel, li] - y_bn) ** 2 - nz_bn
        sq_a6 = (A[6, sel, li] - y_bn) ** 2 - nz_bn
        sq_a6_cal = (a6_cal - y_bn) ** 2 - nz_bn
        sq_t4_cal = (t4_cal - y_bn) ** 2 - nz_bn
        sq_t6_cal = (t6_cal - y_bn) ** 2 - nz_bn

        mse_aim5, se_aim5, _ = weighted_boot(sq_aim5, w, gm)
        mse0, se0, b_mse0 = weighted_boot(sq0, w, gm)
        mse_t6, se_t6, b_t6 = weighted_boot(sq_t6_cal, w, gm)
        s_aim = float(weighted_boot(var_aim, w, gm)[0] / max(mse_aim5, 1e-9)) if aim_n < 5 else 0.0
        if aim_n < 5:
            aim_shares.append(s_aim)

        # Telescoping fixed-policy step innovations D_0 .. D_5
        d_var = [round(weighted_boot((A[m + 1, sel, li] - A[m, sel, li]) ** 2, w, gm)[0], 6) for m in range(6)]
        mse_a0_st = weighted_boot(sq_a0_st, w, gm)[0]
        mse_a0_st_cal = weighted_boot(sq_a0_st_cal, w, gm)[0]
        mse_a6_cal = weighted_boot(sq_a6_cal, w, gm)[0]
        s_root = (mse0 - mse_a0_st) / max(mse0, 1e-9)
        s_root_cal = (mse_a0_st - mse_a0_st_cal) / max(mse0, 1e-9)
        s_horizon = (mse_a0_st_cal - mse_a6_cal) / max(mse0, 1e-9)
        s_tree = (mse_a6_cal - mse_t6) / max(mse0, 1e-9)
        s_resid = mse_t6 / max(mse0, 1e-9)

        # B+ residual player gap on the B+ subsample
        bp_ok = sel & (reach_Bp[:, 0] >= 0)
        bp_info = None
        if bp_ok.sum() >= 10:
            G_bp = reach_Bp.shape[1]
            m_bp = (reach_Bp[bp_ok] >= aim_n).astype(np.float64)
            m_b5_sub = (reach_B5[bp_ok, :G_bp] >= aim_n).astype(np.float64)
            d_bp = m_bp - m_b5_sub
            mean_bp, se_bp, _ = weighted_boot(d_bp.mean(1), w_s[bp_ok], g_s[bp_ok])
            nz_bp = (d_bp.var(1, ddof=1) / G_bp) if G_bp > 1 else 0.0
            v_bp = weighted_boot(d_bp.mean(1) ** 2 - nz_bp, w_s[bp_ok], g_s[bp_ok])[0]
            bp_info = {"states": int(bp_ok.sum()), "mean_Bplus_minus_B": round(mean_bp, 4), "se": round(se_bp, 4),
                       "noise_removed_var_share_of_mse0": round(max(v_bp, 0.0) / max(mse0, 1e-9), 4)}

        rmse_of = lambda arr: round(max(weighted_boot(arr, w, gm)[0], 0.0) ** 0.5, 4)  # noqa: E731
        report["by_layer"][f"P{aim_n}"] = {
            "states": int(sel.sum()),
            "mean_B_aimN_minus_B_aim5": round(weighted_boot(y_bn - y_b5, w, gm)[0], 4),
            "mean_B_aim5_minus_run15_aim5": round(weighted_boot(y_b5 - y_r15_5, w, gm)[0], 4),
            "rmse_vs_B_aimN": {
                "shown_80ms": round(max(mse0, 0.0) ** 0.5, 4),
                "clean_m0_top32": rmse_of(sq_a0_32),
                "diverse_m0_top128": rmse_of(sq_a0_st),
                "diverse_m0_top128_4range": rmse_of(sq_a0_st_cal),
                "1cand_m1": rmse_of(sq_a1),
                "1cand_m4_raw": rmse_of(sq_a4),
                "1cand_m6_raw": rmse_of(sq_a6),
                "1cand_m6_4range": rmse_of(sq_a6_cal),
                "B2_tree_m4_4range": rmse_of(sq_t4_cal),
                "B2_tree_m6_4range": round(max(mse_t6, 0.0) ** 0.5, 4),
            },
            "telescoping_step_var_D0_to_D5": d_var,
            "shares_of_mse0": {
                "S_aim_vs_aim5_mse": round(s_aim, 4),
                "S_root_pruning_and_cut": round(s_root, 4),
                "S_root_4range_cal": round(s_root_cal, 4),
                "S_horizon_m0_to_m6": round(s_horizon, 4),
                "S_tree_policy_over_1cand": round(s_tree, 4),
                "S_residual_leaf_beyond_m6": round(s_resid, 4),
                "S_tree6_total_cut": round(1.0 - s_resid, 4),
                "S_tree6_se": round(float(np.std(1.0 - b_t6 / np.maximum(b_mse0, 1e-9))), 4),
            },
            "Bplus_ceiling_check": bp_info,
        }
        pool_mse0.append(sq0)
        pool_mset6.append(sq_t6_cal)
        pool_w.append(w)
        pool_g.append(gm)

    all_sq0, all_sq6 = np.concatenate(pool_mse0), np.concatenate(pool_mset6)
    all_w, all_g = np.concatenate(pool_w), np.concatenate(pool_g)
    m0, _, b0 = weighted_boot(all_sq0, all_w, all_g)
    m6, _, b6 = weighted_boot(all_sq6, all_w, all_g)
    s_tree6 = 1.0 - m6 / max(m0, 1e-9)
    s_tree6_se = float(np.std(1.0 - b6 / np.maximum(b0, 1e-9)))
    s_resid = 1.0 - s_tree6
    max_aim = max(aim_shares) if aim_shares else 0.0

    report["pooled_P2_to_P5"] = {
        "rmse_shown_80ms": round(max(m0, 0.0) ** 0.5, 4),
        "rmse_B2_tree_m6_4range": round(max(m6, 0.0) ** 0.5, 4),
        "rmse_reduction_factor": round(max(m0, 0.0) ** 0.5 / max(max(m6, 0.0) ** 0.5, 1e-6), 3),
        "deciding_S_tree6": round(s_tree6, 4),
        "deciding_S_tree6_se": round(s_tree6_se, 4),
        "S_residual": round(s_resid, 4),
        "max_S_aim_P2_to_P4": round(max_aim, 4),
        "decisions": {
            "pass_for_exp2_search_only": bool(s_tree6 >= DECISION_THRESHOLD_STREE6),
            "trigger_exp4_exp5_leaf_retrain": bool(s_resid > DECISION_THRESHOLD_RESID),
            "flag_aim5_eval_distortion": bool(max_aim >= DECISION_THRESHOLD_AIM),
        },
    }
    return report


def tiny():
    ds = load_dev_dataset(cli_opt("--dataset", "v3"))
    TR = TreeRunner()
    sub = ds["undec_tall"][:4]
    r, h, g, w = ds["rows"][sub], ds["hold"][sub], ds["bag"][sub], ds["win"][sub]
    seq = make_crn_sequences(g, w, 4, 901)
    ep = np.repeat(np.arange(len(sub)), 4)
    r15 = play_crn_arm(TR, r[ep], h[ep], g[ep], 5, seq, None, 1).reshape(len(sub), 4)
    rb5 = play_crn_arm(TR, r[ep], h[ep], g[ep], 5, seq, B_CFG, 2).reshape(len(sub), 4)
    rbp = play_crn_arm(TR, r[ep], h[ep], g[ep], 5, seq, BPLUS_CFG, 3, rescue=True).reshape(len(sub), 4)
    dec = rollout_decompose(TR, r, h, g, w, 5, L=8, depth=4, seed=7)
    assert np.isfinite(dec["A"]).all() and np.isfinite(dec["T"]).all()
    assert ((dec["A"] >= -1e-6) & (dec["A"] <= 1.0 + 1e-6)).all()
    assert ((dec["T"] >= -1e-6) & (dec["T"] <= 1.0 + 1e-6)).all()
    print("tiny check ok:", {
        "dataset": ds["name"], "states": len(sub),
        "mean_reached_r15_B_Bplus": [round(float(x.mean()), 3) for x in (r15, rb5, rbp)],
        "A_m0_m4": np.round(dec["A"][[0, 1, 4]].mean(1), 4).tolist(),
        "T_m0_m4": np.round(dec["T"][[0, 1, 4]].mean(1), 4).tolist(),
    }, flush=True)


def main():
    if len(ORIG_ARGV) < 2 or ORIG_ARGV[1] not in ("run", "score", "tiny"):
        print(__doc__)
        sys.exit(1)
    mode = ORIG_ARGV[1]
    which_opt = cli_opt("--dataset", "both" if mode != "tiny" else "v3")
    names = ("v3", "v4") if which_opt == "both" else (which_opt,)

    if mode in ("run", "tiny"):
        total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(cli_opt("--gpu-gb", 4.0 if mode == "run" else 2.8) / total_gb, 0.95))
        torch.set_num_threads(1)

    if mode == "tiny":
        tiny()
        return

    if mode == "run":
        os.makedirs(OUT_DIR, exist_ok=True)
        stop_path = os.path.join(OUT_DIR, "STOP")
        TR = TreeRunner(stop_path=stop_path)
        G_ep = cli_opt("--games", 64)
        bp_n = cli_opt("--bplus-states", 120)
        L_lines = cli_opt("--lines", 32)
        chunk_sz = cli_opt("--chunk", 64)
        try:
            for nm in names:
                run_dataset(TR, load_dev_dataset(nm), G_ep, bp_n, L_lines, chunk_sz)
        except Stopped as exc:
            print(str(exc), flush=True)
            sys.exit(3)
        print("EXP1 RUN COMPLETE", flush=True)
        return

    out = {
        "thresholds_fixed_beforehand": {
            "S_tree6_pass_for_exp2": DECISION_THRESHOLD_STREE6,
            "S_residual_trigger_retrain": DECISION_THRESHOLD_RESID,
            "S_aim_protocol_flag": DECISION_THRESHOLD_AIM,
        },
        "datasets": {nm: score_dataset(load_dev_dataset(nm)) for nm in names},
    }
    out_file = os.path.join(OUT_DIR, "exp1-causes.json")
    atomic_json(out_file, out)
    print(json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    main()
