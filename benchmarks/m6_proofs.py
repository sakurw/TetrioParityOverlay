"""M6 nets against certified P_1..P_3 (results/m2/exact-labels), and states for the W-form labeller.
Usage: <venv python> m6_proofs.py bias <net.pt> ...    shown value (24:5 search) against exact values by lowest column -> exact-labels/bias-<file>.json
       <venv python> m6_proofs.py wstates <net.pt> [n]  -> exact-labels/w-states.bin (48-byte records) + w-states-rows.npy (row in real.npz train_*)
wstates: tall training states without reserved games; for P_2 and P_3 the position after the chosen move of the display search and, with
drawn pieces, the leaf it picks; only positions the net does not call sure (.03-.985)."""
import json
import os
import sys

import numpy as np
import torch

import m6_common as C
import m6_evals as M
import m6_fit as F_
from m6_common import dev

E = os.path.join(C.M2, "exact-labels")
torch.cuda.set_per_process_memory_fraction(1.4 / 16)
torch.set_num_threads(1)


def bias():
    f = sorted((x for x in os.listdir(E) if x.startswith("labels-v") and x.endswith(".npz")), key=lambda x: int(x[8:-4]))[-1]
    L = dict(np.load(os.path.join(E, f)))
    t = {k: torch.from_numpy(L[k].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "g0", "win")}
    band, names, out = np.digitize(L["low"], [8, 10, 13]), ["0-7", "8-9", "10-12", "13+"], {"labels": f, "states": len(L["low"]), "nets": {}}
    for p in sys.argv[2:]:
        pl, r = M.Player(p, F_.SPEC), {}
        for n in (1, 2, 3):
            v = F_.search(pl, pl.net, pl.prox, t["rows"], t["hold"], t["g0"], t["win"], n, "24:5").cpu().numpy()
            lo, hi = L["lo"][:, n - 1], L["hi"][:, n - 1]
            ex = hi - lo <= 1e-5
            r[f"P{n}"] = {b: {"exact": int(q.sum()), "true": round(float(lo[q].mean()), 4), "bias": round(float((v - lo)[q].mean()), 4), "mae": round(float(np.abs(v - lo)[q].mean()), 4),
                              "true<.999": int((q & (lo < .999)).sum()), "bias there": round(float((v - lo)[q & (lo < .999)].mean()), 4) if (q & (lo < .999)).any() else None}
                          for i, b in enumerate(names) if (q := ex & (band == i)).any()}
            op = ~ex
            r[f"P{n}"]["open intervals"] = {"n": int(op.sum()), "above hi by > .01": int((v > hi + .01)[op].sum()), "below lo by > .01": int((v < lo - .01)[op].sum())}
        k = "/".join(p.replace("\\", "/").split("/")[-2:])
        out["nets"][k] = r
        print(k, json.dumps(r), flush=True)
    json.dump(out, open(os.path.join(E, "bias-" + f[7:-4] + ".json"), "w"), indent=1)


def wstates():
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 6000
    pl = M.Player(sys.argv[2], F_.SPEC)
    z, keep = np.load(os.path.join(C.M2, "m6-netstudy", "real.npz")), None
    keep = np.ones(len(z["train_rows"]), bool)
    keep[np.load(F_.SPLIT)["held_games_rows"]] = False
    keep[np.load(os.path.join(C.M2, "acceptance-final", "final-games-real-npz-train-rows.npz"))["rows"]] = False
    low = M.lowest_column(torch.from_numpy(z["train_rows"].astype(np.int16)).to(dev)).cpu().numpy()
    rng = np.random.default_rng(12)
    rows = rng.permutation(np.nonzero(keep & (low >= 10))[0])[:12000]
    t = {k: torch.from_numpy(z["train_" + k][rows].astype(np.int16 if k == "rows" else np.int64)).to(dev) for k in ("rows", "hold", "g0", "win")}
    rec = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("q", "u1", 5), ("x", "u1"), ("bag", "u1")])
    out, src = [], []
    torch.manual_seed(12)
    for n in (2, 3):
        for i in torch.arange(len(rows), device=dev).split(250):
            r, h, g, w = (t[k][i] for k in ("rows", "hold", "g0", "win"))
            af, lv, ar = F_.bags(g, w), {}, torch.arange(len(i), device=dev)
            b, (cr, ch, kd), _ = C.pick_beam(pl.net, r, h, torch.full((len(i),), n, device=dev), w, af, 5, 24, inner=pl.prox, leaves=lv)
            j = b.clamp(min=0)
            m = n - (kd[j] != 0).long()
            v = C.child_values(pl.net, ar, cr[j], ch[j], af[:, 0], w[:, 1:6])[ar, (m - 1).clamp(min=0)]
            q = torch.nonzero((b >= 0) & (m > 0) & (v > .03) & (v < .985)).squeeze(1)
            parts = [(cr[j[q]], ch[j[q]], w[q, 1:6], af[q, 5], q)]
            if lv and len(lv["root"]):
                c = torch.bincount(lv["root"], minlength=len(i))
                f = (torch.cumsum(c, 0) - c)[c > 0]
                u = ar[c > 0]
                q = torch.nonzero((lv["need"][f] > 0) & (lv["value"][f] > .03) & (lv["value"][f] < .985)).squeeze(1)
                f, u = f[q], u[q]
                qq = C.draw_queue(af[u, 5])
                parts.append((lv["rows"][f], lv["hold"][f], qq, C.tail(af[u, 5], qq), u))
            for a, b_, c_, d, e in parts:
                x = np.zeros(len(a), rec)
                x["rows"], x["hold"], x["q"], x["x"], x["bag"] = a.cpu().numpy(), b_.cpu().numpy(), c_.cpu().numpy(), 255, d.cpu().numpy()
                out.append(x); src.append(rows[i[e].cpu().numpy()])
    x, s = np.concatenate(out), np.concatenate(src)
    _, k = np.unique(np.frombuffer(x.tobytes(), "V48"), return_index=True)
    k = rng.permutation(k)[:N]
    x[k].tofile(os.path.join(E, "w-states.bin"))
    np.save(os.path.join(E, "w-states-rows.npy"), s[k].astype(np.int64))
    print("states", len(k), "of", len(x), "record", rec.itemsize, "locked holds", int((x["hold"][k] >= 8).sum()), "bag sets never empty", bool((x["bag"][k] > 0).all()))


{"bias": bias, "wstates": wstates}[sys.argv[1]]()
