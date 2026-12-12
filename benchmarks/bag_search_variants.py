"""Search variants on the 7-bag world (B4): does "board-advancing depth" fix the empty-hold weakness of
expectimax over the exact graph (research doc §10.7)? Definitions come from display_accuracy_bag.py.

  A) standard depth-d search (every move consumes one ply, including "hold the drawn piece into an empty hold")
  B) board-advancing depth: a hold-into-empty move does not consume depth. It can happen at most once in a
     row (after it the hold is non-empty), so the recursion terminates.
  C) B with the 4-model ensemble.

Usage: <venv python> bag_search_variants.py <layers dir (export-layers bag)> <out.json>
"""
import json
import os
import sys
import time

LAYERS, OUTJ = sys.argv[1], sys.argv[2]
sys.argv = ["display_accuracy_bag.py", LAYERS, OUTJ + ".unused"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy_bag.py"), encoding="utf-8").read()
exec(compile(src[:src.index("for depth in (1, 2):")], "display_accuracy_bag.py", "exec"))

result = {"layers": LAYERS, "test_uniform_states": 20000, "depth3_states": 2000}


def expand_flagged(idx):
    """Same as expand() of display_accuracy_bag.py, plus a flag marking the hold-into-empty candidates."""
    s, h, hold, b = split(idx)
    ar = torch.arange(len(idx), device=dev)
    out = [[], [], [], [], []]  # root, drawn piece, child, spin, is_hold_into_empty

    def add(sel, play, hold_after, bn, label):
        rs = ar[sel]
        ss, hs, pl = s[sel], h[sel], play[sel]
        lo = offsets[ss * 7 + pl]
        cnt = offsets[ss * 7 + pl + 1] - lo
        rep_ = torch.repeat_interleave(torch.arange(len(rs), device=dev), cnt)
        t = torch.repeat_interleave(lo - torch.cumsum(cnt, 0) + cnt, cnt) + torch.arange(len(rep_), device=dev)
        nh = hs[rep_] + dh[t]
        ok_ = (hs[rep_] + maxy[t] < CEIL) & (nxt[t] >= 0) & (nh < HT)
        ok_ &= (pl[rep_] != TI) | (kind[t] != 0)
        t, rep_, nh = t[ok_], rep_[ok_], nh[ok_]
        out[0].append(rs[rep_]); out[1].append(torch.full_like(t, label))
        out[2].append(make_idx(nxt[t], nh, hold_after[sel][rep_], bn[sel][rep_])); out[3].append(kind[t] != 0)
        out[4].append(torch.zeros_like(t, dtype=torch.bool))

    for p in range(7):
        bn = BNEXT[b, p]
        can = bn >= 0
        pv = torch.full_like(s, p)
        add(can, pv, hold, bn, p)
        empty = can & (hold == HOLD_EMPTY)
        rs = ar[empty]
        out[0].append(rs); out[1].append(torch.full_like(rs, p))
        out[2].append(make_idx(s[empty], h[empty], pv[empty], bn[empty])); out[3].append(torch.zeros_like(rs, dtype=torch.bool))
        out[4].append(torch.ones_like(rs, dtype=torch.bool))
        swap = can & (hold != HOLD_EMPTY) & (hold != p)
        add(swap, hold, pv, bn, p)
    return [torch.cat(x) for x in out]


def search_adv(idx, depth, leaf):
    """Variant B: only placements decrement depth; hold-into-empty children are searched at the same depth."""
    if depth == 0 or len(idx) == 0:
        return leaf(idx) if len(idx) else torch.empty(0, MAXN, device=dev)
    out = torch.empty(len(idx), MAXN, device=dev)
    chunk = max(1, 50_000 // (60 ** (depth - 1)))
    for k in range(0, len(idx), chunk):
        part = idx[k:k + chunk]
        r, p, c, spin, ish = expand_flagged(part)
        v = torch.empty(len(c), MAXN, device=dev)
        v[~ish] = search_adv(c[~ish], depth - 1, leaf)
        if ish.any():
            # the child has a non-empty hold, so it has no hold-into-empty move: recursion terminates
            assert (split(c[ish])[2] != HOLD_EMPTY).all()
            v[ish] = search_adv(c[ish], depth, leaf)
        full = torch.cat([torch.ones(len(v), 1, device=dev), v], 1)
        cand = torch.where(spin[:, None], full[:, :MAXN], full[:, 1:])
        best = torch.zeros(len(part) * 7, MAXN, device=dev)
        best.scatter_reduce_(0, (r * 7 + p)[:, None].expand(-1, MAXN), cand, "amax", include_self=True)
        prob = PROB[part % NB]
        out[k:k + chunk] = (best.view(len(part), 7, MAXN) * prob[:, :, None]).sum(1)
    return out


class Counter:
    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def __call__(self, i):
        self.n += len(i)
        return self.fn(i)


def score_split(pred, true, idx):
    hold = split(idx)[2]
    groups = {"all": torch.ones_like(hold, dtype=torch.bool), "hold_empty": hold == HOLD_EMPTY,
              "hold_T": hold == TI, "hold_other": (hold != HOLD_EMPTY) & (hold != TI)}
    res = {}
    for name, m in groups.items():
        row = {"states": int(m.sum().item())}
        for n in range(2):
            mis = disp(pred[m, n]) != disp(true[m, n])
            nz = disp(true[m, n]) >= 1
            row[f"P{n + 1}_mismatch_pct_true_ge_0.01"] = round(100 * mis[nz].float().mean().item(), 2) if nz.any() else None
            row[f"P{n + 1}_nz_count"] = int(nz.sum().item())
            row[f"P{n + 1}_mae"] = round((pred[m, n] - true[m, n]).abs().mean().item(), 5)
        res[name] = row
    return res


def replay_by_board(pred, true, idx):
    """Mismatch averaged per distinct board (shape, height), then over boards. Anecdotal: few boards."""
    s, H, hold, _ = split(idx)
    key = s * HT + H
    uk, inv = torch.unique(key, return_inverse=True)
    res = {"distinct_boards_shape_height": int(len(uk)), "distinct_shapes": int(len(torch.unique(s))),
           "distinct_states": int(len(torch.unique(idx))), "states": int(len(idx))}
    for n in range(2):
        mis = (disp(pred[:, n]) != disp(true[:, n])).float()
        nz = disp(true[:, n]) >= 1
        per = []
        for j in range(len(uk)):
            m = (inv == j) & nz
            if m.any():
                per.append(mis[m].mean().item())
        res[f"P{n + 1}_boards_with_nz"] = len(per)
        res[f"P{n + 1}_board_avg_mismatch_pct_true_ge_0.01"] = round(100 * sum(per) / len(per), 2) if per else None
        res[f"P{n + 1}_state_mismatch_pct_true_ge_0.01"] = round(100 * mis[nz].mean().item(), 2) if nz.any() else None
        res[f"P{n + 1}_mae"] = round((pred[:, n] - true[:, n]).abs().mean().item(), 5)
    return res


def run(fn, idx, depth, leaf_fn):
    leaf = Counter(leaf_fn)
    torch.cuda.synchronize(); t1 = time.time()
    pred = fn(idx, depth, leaf)
    torch.cuda.synchronize()
    return pred, {"leaves_per_state": round(leaf.n / len(idx), 1), "us_per_state": round(1e6 * (time.time() - t1) / len(idx), 1)}


def save():
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)


# 1) exact-leaf verification of B (and A as a reference)
U = TEST_U[:20000]
hold_u = split(U)[2]
checks = {}
for depth in (1, 2):
    for name, idx in (("first5000", U[:5000]), ("hold_empty_first2000", U[hold_u == HOLD_EMPTY][:2000])):
        pred, _ = run(search_adv, idx, depth, EX)
        d = (pred - EX(idx)).abs().max().item()
        checks[f"B_depth{depth}/{name}"] = {"states": int(len(idx)), "max_abs_diff": round(d, 7)}
        print("check B", depth, name, d, flush=True)
        assert d < 1e-4, "variant B does not reproduce the exact values"
pred, _ = run(search_adv, U[hold_u == HOLD_EMPTY][:300], 3, EX)
d = (pred - EX(U[hold_u == HOLD_EMPTY][:300])).abs().max().item()
checks["B_depth3/hold_empty_first300"] = {"states": 300, "max_abs_diff": round(d, 7)}
print("check B 3", d, flush=True)
assert d < 1e-4
result["exact_leaf_checks"] = checks
save()

# 2) network leaves
nets = [load_or_train(seed) for seed in range(4)]
variants = [("A_mlp", search_value, nets[:1]), ("B_mlp", search_adv, nets[:1]),
            ("A_ens4", search_value, nets), ("B_ens4", search_adv, nets)]
for vname, fn, nn_ in variants:
    rows = {}
    for depth in (0, 1, 2, 3):
        if depth == 0 and vname not in ("A_mlp", "A_ens4"):
            continue
        idx = U[:2000] if depth == 3 else U
        pred, cost = run(fn, idx, depth, lambda i: net_value(nn_, i))
        rows[f"test_uniform/depth{depth}"] = {**cost, **score_split(pred, EX(idx), idx)}
        a = rows[f"test_uniform/depth{depth}"]["all"]
        print(vname, "U", depth, cost, a["P1_mismatch_pct_true_ge_0.01"], a["P2_mismatch_pct_true_ge_0.01"],
              {k: rows[f"test_uniform/depth{depth}"][k]["P1_mismatch_pct_true_ge_0.01"] for k in ("hold_empty", "hold_T", "hold_other")}, flush=True)
        save()
        ridx = TEST_R[:2000] if depth == 3 else TEST_R
        pred, cost = run(fn, ridx, depth, lambda i: net_value(nn_, i))
        rows[f"test_replay/depth{depth}"] = {**cost, **replay_by_board(pred, EX(ridx), ridx), "by_hold": score_split(pred, EX(ridx), ridx)}
        r_ = rows[f"test_replay/depth{depth}"]
        print(vname, "R", depth, cost, r_["distinct_boards_shape_height"], r_["P1_board_avg_mismatch_pct_true_ge_0.01"], r_["P1_state_mismatch_pct_true_ge_0.01"], flush=True)
        result[vname] = rows
        save()
print("done", flush=True)
