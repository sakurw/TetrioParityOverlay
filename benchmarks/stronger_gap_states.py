"""Where does run15 lose against the optimum? (docs/STRONGER_PLAYER_PLAN_20261223.md, part 3) Step 1, CPU (m6_cpu: C# move generator, 2 threads, logical CPUs 16-31, below normal).
Truth-audit states with a middle exact P_2: the 30 with the largest (exact - played by run15, 200 games) and 30 random ones with |gap| < .02.
For each: the move of run15 (8:3+64:5, aim 2), the 64:5 search statistics (best leaf per first move among the 32 leaves the large net values), every first move as a
record for the exact solver (labelw: value after the move = mean over the next piece of exact P_n).
    <python with torch (cpu)> stronger_gap_states.py   -> results/m2/stronger/gap-states.npz, children.bin"""
import os
import sys

import m6_cpu  # noqa: F401
import numpy as np
import torch

import m6_common as C
import next_stats as S

D = "results/m2/stronger/"
REC = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])


def main():
    os.makedirs(D, exist_ok=True)
    z = np.load("results/m2/truth-audit/audit.npz")
    p = np.load("results/m2/truth-audit/play-run15b30@64.5.npz")
    exact = (z["lo"] + z["hi"]) / 2
    mid = np.nonzero(z["mid"][:, 1])[0]
    played = p["s1"][:, 1] / np.maximum(p["n"][:, 1], 1)                      # luck-subtracted win share of 200 games
    gap = exact[mid, 1] - played[mid]
    rng = np.random.default_rng(20261223)
    worst = mid[np.argsort(-gap)[:30]]
    calm = mid[np.abs(gap) < .02]
    calm = calm[rng.permutation(len(calm))[:30]]
    ix = np.concatenate([worst, calm])
    A = torch.load("results/m2/next-experiment/audit.pt", weights_only=False)
    r, h, g, w = A["rows"][ix].short(), A["hold"][ix].long(), A["g0"][ix].long(), A["win"][ix].long()
    ck = torch.load(S.NET, map_location="cpu", weights_only=False)
    net, prox = C.load_net(S.NET), C.Net(**ck["pcfg"]).eval()
    prox.load_state_dict(ck["proxy"])
    af, n = S.bags(C, g, w), len(ix)
    need = torch.full((n,), 2)
    out = {"ix": ix, "worst": np.r_[np.ones(len(worst), bool), np.zeros(len(calm), bool)], "exact": exact[ix, 1], "played": played[ix], "played_se": np.sqrt(np.maximum(p["s2"][ix, 1] / np.maximum(p["n"][ix, 1], 1) - played[ix] ** 2, 1e-6) / np.maximum(p["n"][ix, 1], 1)), "low": z["low"][ix], "hold": z["hold"][ix], "win": z["win"][ix]}
    recs, own, kinds, lines_, cholds = [], [], [], [], []
    choice, val, sval, top, tf = [], [], [], [], []
    with torch.no_grad():
        for i in torch.arange(n).split(10):
            b, (cr, ch, kd), v = C.pick_spec(net, r[i], h[i], need[i], w[i], af[i], "8:3+64:5", inner=prox)
            b2, _, v2, tp, tfi, done = S.beam_stats(C, net, prox, r[i], h[i], need[i], w[i], af[i], 5, 64)
            o, cr2, ch2, kd2, ln2 = C.children(r[i], h[i], w[i][:, 0])
            assert (cr2 == cr).all()
            cnt = torch.bincount(o, minlength=len(i))
            first = torch.cumsum(cnt, 0) - cnt
            by = torch.argsort(o, stable=True)                    # children are not contiguous: b and the first-move numbers index the raw order
            for k in range(len(i)):
                m = torch.nonzero(o == k).squeeze(1)
                rec = np.zeros(len(m), REC)
                rec["rows"], rec["hold"] = cr[m].numpy().astype(np.uint16), ch[m].numpy().astype(np.uint8)
                rec["w"][:, :5] = w[i][k, 1:6].numpy()
                rec["bag"] = int(z["bag"][ix[int(i[k])]])
                recs.append(rec); own += [int(i[k])] * len(m)
                kinds.append(kd[m].numpy()); lines_.append(ln2[m].numpy()); cholds.append(ch[m].numpy())
                pos = {int(x): j for j, x in enumerate(m.tolist())}
                choice.append(pos.get(int(b[k]), -1)); val.append(float(v[k])); sval.append(float(v2[k]))
                top.append(tp[k].numpy()); tf.append(np.array([pos.get(int(x), -1) for x in tfi[k].tolist()]))
            print(int(i[-1]) + 1, "states", m6_cpu.GpuMoveGen.calls, "calls", flush=True)
    np.concatenate(recs).tofile(D + "children.bin")
    np.savez(D + "gap-states.npz", **out, owner=np.array(own), kind=np.concatenate(kinds), lines=np.concatenate(lines_), child_hold=np.concatenate(cholds), choice=np.array(choice), value=np.array(val),
             value64=np.array(sval), top=np.stack(top), top_first=np.stack(tf))
    print("children", len(own), "gap of the worst 30:", np.round(np.sort(out["exact"][:30] - out["played"][:30]), 2), "calm", int((~out["worst"]).sum()))


if __name__ == "__main__":
    main()
