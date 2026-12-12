"""Surface-shape diversity of replay boards vs the pilot B7 graph (research doc §10.7, §10.11, plan M5c).

Read-only. Inputs:
  benchmarks/results/m2/boards.jsonl          replay boards (rows = uint16 rows, bottom-up)
  benchmarks/results/m2/layers-iid/shapes.bin pilot graph shapes (10 x int8 rel heights, int16 roof, int8 bump)
Output: benchmarks/results/replay-shape-diversity-20261212.json (aggregates only; no replay ids / names).

Definitions (mirroring tools/EdgeVerify/Pilot.cs):
  heights[x] = 1 + highest filled row of column x (0 if empty); profile = heights - min(heights).
  bump = sum |heights[x+1]-heights[x]| (Pilot Clip = 20, so differences are effectively exact here).
  pilot range B7: bump <= 7, at most one roof (cell at heights[x]-2 empty), no other holes,
  cells below row 20 only (max height <= 20), lowest column H in 0..19.
  neighbour (edit distance <= 1): one column's height changed by +-1, then renormalised.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BOARDS = os.path.join(ROOT, "benchmarks", "results", "m2", "boards.jsonl")
SHAPES = os.path.join(ROOT, "benchmarks", "results", "m2", "layers-iid", "shapes.bin")
OUT = os.path.join(ROOT, "benchmarks", "results", "replay-shape-diversity-20261212.json")
PILOT_MAX_BUMP = 7
PILOT_MAX_ROOFS = 1
PILOT_CEILING = 20
PILOT_HEIGHTS = 20
RNG = np.random.default_rng(20261212)
PERMS = 50


def heights_of(rows):
    h = [0] * 10
    for x in range(10):
        for y in range(len(rows) - 1, -1, -1):
            if rows[y] >> x & 1:
                h[x] = y + 1
                break
    return h


def rel(h):
    m = min(h)
    return tuple(v - m for v in h)


def mirror_canon(p):
    return min(p, p[::-1])


def bump(p):
    return sum(abs(p[i + 1] - p[i]) for i in range(9))


def neighbours(p):
    out = set()
    for x in range(10):
        for d in (-1, 1):
            q = list(p)
            q[x] += d
            if q[x] < 0:
                continue
            out.add(rel(q))
    out.discard(p)
    return out


def analyse_board(rows):
    h = heights_of(rows)
    lo = min(h)
    holes = []
    for x in range(10):
        for y in range(h[x]):
            if not (rows[y] >> x & 1):
                holes.append((x, y))
    roof_cols = [x for x in range(10) if h[x] >= 2 and not (rows[h[x] - 2] >> x & 1)]
    roof_cells = {(x, h[x] - 2) for x in roof_cols}
    other = [c for c in holes if c not in roof_cells]
    return {
        "h": h, "min": lo, "p": rel(h), "holes": len(holes), "roofs": len(roof_cols),
        "other_holes": len(other),
        "holes_below_min": sum(1 for (_, y) in holes if y < lo),
        "holes_above_min": sum(1 for (_, y) in holes if y >= lo),
    }


def count_l1_ball(max_bump):
    """Number of 9-vectors of integer differences with L1 <= B (= profiles with bump <= B)."""
    # ways[s] = number of vectors so far with L1 sum exactly s
    ways = np.zeros(max_bump + 1, dtype=np.int64)
    ways[0] = 1
    for _ in range(9):
        new = np.zeros_like(ways)
        for s in range(max_bump + 1):
            if ways[s] == 0:
                continue
            for d in range(-max_bump, max_bump + 1):
                t = s + abs(d)
                if t <= max_bump:
                    new[t] += ways[s]
        ways = new
    return int(ways.sum())


def pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def quantiles(v):
    v = np.asarray(v)
    return {q: float(np.percentile(v, q)) for q in (5, 25, 50, 75, 90, 95, 99)} | {"max": int(v.max()), "mean": round(float(v.mean()), 3)}


def main():
    boards = []
    with open(BOARDS, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            b = analyse_board(d["rows"])
            b["split"] = d.get("split")
            b["replay"] = hash(d.get("r", "").split("#")[0])  # in-memory only, never written
            boards.append(b)
    n = len(boards)
    profs = [b["p"] for b in boards]
    mprofs = [mirror_canon(p) for p in profs]
    cnt = Counter(profs)
    mcnt = Counter(mprofs)
    res = {"inputs": {"boards": n, "replays": len({b["replay"] for b in boards}),
                      "splits": dict(Counter(b["split"] for b in boards))}}

    # ---------- Q1: distinct profiles, rarefaction, Good-Turing ----------
    def gt(c, total):
        f1 = sum(1 for v in c.values() if v == 1)
        f2 = sum(1 for v in c.values() if v == 2)
        chao1 = len(c) + (f1 * f1 / (2 * f2) if f2 else f1 * (f1 - 1) / 2)
        return {"distinct": len(c), "singletons_f1": f1, "doubletons_f2": f2,
                "good_turing_unseen_mass_pct": pct(f1, total), "sample_coverage_pct": round(100 - 100 * f1 / total, 2),
                "chao1_total_distinct_estimate": round(chao1)}

    res["q1"] = {"raw": gt(cnt, n), "mirror_canonical": gt(mcnt, n)}
    fracs = [i / 10 for i in range(1, 11)]
    idx = np.arange(n)
    rare = {"raw": [], "mirror": []}
    perms = [RNG.permutation(idx) for _ in range(PERMS)]
    for fr in fracs:
        k = int(round(fr * n))
        r_raw, r_m, r_cov = [], [], []
        for pm in perms:
            sub = pm[:k]
            c = Counter(profs[i] for i in sub)
            r_raw.append(len(c))
            r_m.append(len({mprofs[i] for i in sub}))
            r_cov.append(1 - sum(1 for v in c.values() if v == 1) / k)
        rare["raw"].append({"frac": fr, "boards": k, "distinct": round(float(np.mean(r_raw)), 1),
                            "gt_coverage_pct": round(100 * float(np.mean(r_cov)), 2)})
        rare["mirror"].append({"frac": fr, "boards": k, "distinct": round(float(np.mean(r_m)), 1)})
    res["q1"]["rarefaction"] = rare
    # growth exponent: distinct ~ a * boards^b, fit on 50..100%
    xs = np.log([r["boards"] for r in rare["raw"][4:]])
    ys = np.log([r["distinct"] for r in rare["raw"][4:]])
    b_exp, a_log = np.polyfit(xs, ys, 1)
    res["q1"]["heaps_exponent_raw"] = round(float(b_exp), 3)

    # ---------- Q2: bump / height distributions, pilot graph ----------
    bumps = [bump(p) for p in profs]
    relmax = [max(p) for p in profs]
    maxdiff = [max(abs(p[i + 1] - p[i]) for i in range(9)) for p in profs]
    absmax = [max(b["h"]) for b in boards]
    res["q2"] = {
        "bump_quantiles": quantiles(bumps), "rel_max_height_quantiles": quantiles(relmax),
        "max_adjacent_diff_quantiles": quantiles(maxdiff), "abs_max_height_quantiles": quantiles(absmax),
        "bump_cdf_pct": {B: pct(sum(1 for v in bumps if v <= B), n) for B in (2, 4, 7, 10, 12, 15, 20, 25, 30)},
        "boards_with_bump_le7_pct": pct(sum(1 for v in bumps if v <= PILOT_MAX_BUMP), n),
        "distinct_replay_profiles_with_bump_le7": sum(1 for p in cnt if bump(p) <= PILOT_MAX_BUMP),
        "holes_pct": {"no_holes": pct(sum(1 for b in boards if b["holes"] == 0), n),
                      "only_le1_roof": pct(sum(1 for b in boards if b["other_holes"] == 0 and b["roofs"] <= 1), n),
                      "holes_below_min_height": pct(sum(1 for b in boards if b["holes_below_min"] > 0), n),
                      "holes_above_min_height": pct(sum(1 for b in boards if b["holes_above_min"] > 0), n)},
    }
    raw = np.fromfile(SHAPES, dtype=np.uint8).reshape(-1, 13)
    hs = raw[:, :10].astype(np.int8).astype(np.int64)
    roofs = raw[:, 10].astype(np.int64) | (raw[:, 11].astype(np.int64) << 8)
    pilot_prof = {tuple(int(v) for v in row) for row in np.unique(hs, axis=0)}
    pilot_mirror = {mirror_canon(p) for p in pilot_prof}
    res["q2"]["pilot_graph"] = {
        "shapes_incl_roof_variants": int(raw.shape[0]), "distinct_profiles": len(pilot_prof),
        "distinct_profiles_mirror_canonical": len(pilot_mirror),
        "shapes_with_roof": int((roofs != 0).sum()),
        "analytic_count_bump_le7": count_l1_ball(PILOT_MAX_BUMP),
    }

    # ---------- Q3: membership and reasons ----------
    in_pilot = [p in pilot_prof for p in profs]
    reasons = Counter()
    full_state_ok = 0
    for b, ok in zip(boards, in_pilot):
        p = b["p"]
        hole_ok = b["other_holes"] == 0 and b["roofs"] <= PILOT_MAX_ROOFS
        height_ok = max(b["h"]) <= PILOT_CEILING and b["min"] < PILOT_HEIGHTS
        if ok and hole_ok and height_ok:
            full_state_ok += 1
        if not ok:
            reasons["profile_bump_gt7"] += 1  # only possible reason for profile absence
            if max(p) > 7:
                reasons["profile_bump_gt7_and_relmax_gt7"] += 1
        else:
            if not hole_ok:
                reasons["profile_in_but_holes"] += 1
            if not height_ok:
                reasons["profile_in_but_height"] += 1
    nb_bump = [bumps[i] for i in range(n) if not in_pilot[i]]
    res["q3"] = {
        "boards_profile_in_pilot_pct": pct(sum(in_pilot), n),
        "distinct_profiles_in_pilot": sum(1 for p in cnt if p in pilot_prof),
        "distinct_profiles_total": len(cnt),
        "boards_full_state_in_pilot_pct": pct(full_state_ok, n),
        "reason_counts": dict(reasons),
        "reason_pct_of_boards": {k: pct(v, n) for k, v in reasons.items()},
        "out_of_pilot_bump_quantiles": quantiles(nb_bump) if nb_bump else None,
        "boards_profile_or_neighbour_in_pilot_pct": pct(
            sum(1 for p in profs if p in pilot_prof or any(q in pilot_prof for q in neighbours(p))), n),
    }

    # ---------- Q4: pool size for 95% coverage ----------
    q4 = {}
    # (a) enumerated L1 balls: bump <= B
    balls = []
    for B in range(4, 41):
        exact = sum(1 for v in bumps if v <= B)
        nbr = sum(1 for p, v in zip(profs, bumps) if v <= B or any(bump(q) <= B for q in neighbours(p)))
        mirror_size = None
        balls.append({"B": B, "profiles": count_l1_ball(B), "exact_pct": pct(exact, n), "neighbour_pct": pct(nbr, n)})
    q4["l1_ball_bump_le_B"] = balls
    q4["smallest_ball_95_exact"] = next((r for r in balls if r["exact_pct"] >= 95), None)
    q4["smallest_ball_95_neighbour"] = next((r for r in balls if r["neighbour_pct"] >= 95), None)
    # (a2) boxes: bump <= B, max |adjacent diff| <= c, relative max height <= M (counted exactly by DP)
    def box_count(B, c, M):
        st = np.zeros((M + 1, B + 1, 2), dtype=np.int64)
        for h in range(M + 1):
            st[h, 0, 1 if h == 0 else 0] = 1
        for _ in range(9):
            nw = np.zeros_like(st)
            for h in range(M + 1):
                for s in range(B + 1):
                    for z in (0, 1):
                        w = st[h, s, z]
                        if not w:
                            continue
                        for d in range(-c, c + 1):
                            h2, s2 = h + d, s + abs(d)
                            if 0 <= h2 <= M and s2 <= B:
                                nw[h2, s2, 1 if (z or h2 == 0) else 0] += w
            st = nw
        return int(st[:, :, 1].sum())

    def in_box(p, B, c, M):
        return max(p) <= M and bump(p) <= B and all(abs(p[i + 1] - p[i]) <= c for i in range(9))

    uniq = list(cnt.items())
    nb_list = {p: neighbours(p) for p in cnt}
    boxes = []
    for B in range(12, 25):
        for c in range(4, 11):
            for M in range(6, 15):
                ex = sum(v for p, v in uniq if in_box(p, B, c, M))
                if ex < 0.90 * n:
                    continue
                nb = sum(v for p, v in uniq if in_box(p, B, c, M) or any(in_box(q, B, c, M) for q in nb_list[p]))
                boxes.append({"B": B, "c": c, "M": M, "exact_pct": pct(ex, n), "neighbour_pct": pct(nb, n)})
    for r in boxes:
        r["profiles"] = box_count(r["B"], r["c"], r["M"])
    e95 = [r for r in boxes if r["exact_pct"] >= 95]
    n95 = [r for r in boxes if r["neighbour_pct"] >= 95]
    q4["smallest_box_95_exact"] = min(e95, key=lambda r: r["profiles"]) if e95 else None
    q4["smallest_box_95_neighbour"] = min(n95, key=lambda r: r["profiles"]) if n95 else None
    # (b) data-driven pool: leave-one-out coverage of held-out boards vs number of distinct profiles in the pool
    nbr_of = {p: neighbours(p) for p in cnt}
    loo_exact = sum(v for p, v in cnt.items() if v >= 2) / n
    loo_nbr = sum(v for p, v in cnt.items() if v >= 2 or any(q in cnt for q in nbr_of[p])) / n
    q4["leave_one_out_full_sample"] = {"pool_profiles": len(cnt), "exact_pct": round(100 * loo_exact, 2),
                                        "neighbour_pct": round(100 * loo_nbr, 2)}
    # held-out curve: pool = profiles of a random train subset, test = remaining boards
    curve = []
    for fr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        k = int(round(fr * n))
        e_l, nb_l, d_l = [], [], []
        for pm in perms[:20]:
            pool = {profs[i] for i in pm[:k]}
            test = pm[k:]
            e_l.append(np.mean([profs[i] in pool for i in test]))
            nb_l.append(np.mean([profs[i] in pool or any(q in pool for q in nbr_of[profs[i]]) for i in test]))
            d_l.append(len(pool))
        curve.append({"pool_boards": k, "pool_profiles": round(float(np.mean(d_l))),
                      "heldout_exact_pct": round(100 * float(np.mean(e_l)), 2),
                      "heldout_neighbour_pct": round(100 * float(np.mean(nb_l)), 2)})
    q4["heldout_curve_replay_pool"] = curve

    # power-law fit of miss rate vs pool size: miss = a * D^-b, solve for miss = 5%
    def extrapolate(key):
        D = np.array([c["pool_profiles"] for c in curve], dtype=float)
        miss = np.array([1 - c[key] / 100 for c in curve])
        b_, a_ = np.polyfit(np.log(D), np.log(miss), 1)
        need = float(np.exp((np.log(0.05) - a_) / b_)) if b_ < 0 else None
        # slope is tiny -> extrapolation explodes; report only the order of magnitude
        return {"slope": round(float(b_), 3),
                "log10_profiles_needed_for_95pct": round(float(np.log10(need)), 1) if need else None,
                "note": "power-law fit of held-out miss rate; unreliable far outside the sampled range"}

    q4["extrapolation_replay_like_pool"] = {"exact": extrapolate("heldout_exact_pct"),
                                             "neighbour": extrapolate("heldout_neighbour_pct")}
    # (c) in-sample greedy set cover (lower bound; ignores unseen profiles)
    order = sorted(cnt.items(), key=lambda kv: -kv[1])
    acc = 0
    top_exact = None
    for i, (_, v) in enumerate(order, 1):
        acc += v
        if acc >= 0.95 * n:
            top_exact = i
            break
    covered = Counter()
    cand_cover = {}
    for p in cnt:
        for q in nbr_of[p] | {p}:
            cand_cover.setdefault(q, set()).add(p)
    import heapq
    uncovered = dict(cnt)
    heap = [(-sum(cnt[p] for p in s), i, q) for i, (q, s) in enumerate(cand_cover.items())]
    heapq.heapify(heap)
    chosen = 0
    got = 0
    while got < 0.95 * n and heap:
        negg, i, q = heapq.heappop(heap)
        gain = sum(uncovered.get(p, 0) for p in cand_cover[q])
        if gain < -negg:  # lazy greedy: stale key
            heapq.heappush(heap, (-gain, i, q))
            continue
        for p in cand_cover[q]:
            uncovered.pop(p, None)
        got += gain
        chosen += 1
    q4["in_sample_95pct"] = {"exact_top_profiles": top_exact, "neighbour_greedy_profiles": chosen}
    res["q4"] = q4

    # train/test profile reuse (§10.11)
    tr = {b["p"] for b in boards if b["split"] == "train"}
    te = [b["p"] for b in boards if b["split"] == "test"]
    res["split_reuse"] = {"test_boards_profile_seen_in_train_pct": pct(sum(1 for p in te if p in tr), len(te))}

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    json.dump({k: res[k] for k in ("inputs",)}, sys.stdout)
    print()


if __name__ == "__main__":
    main()
