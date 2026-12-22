"""Collects the results of the dual (information-relaxation) bound study into benchmarks/results/dual-bound-20261222.json
(docs/DUAL_BOUND_20261222.md). CPU only, no torch.

Inputs: results/m2/dual-bound/pilot-tables.tsv, pilot-nets.tsv (benchmarks/dual_bound, exact pilot world),
        results/m2/dual-bound/real/*.npz (dual_bound_real.py), results/m2/strong-play/episodes (played games and proofs)."""
import glob
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(HERE, "results", "m2")
D = os.path.join(M2, "dual-bound")
EPD = os.path.join(M2, "strong-play", "episodes")
NAMES = {"exact": "exact V*_5", "noise02": "V*_5 + uniform noise 0.02", "noise05": "V*_5 + uniform noise 0.05", "lowbias": "V*_5 - 0.2 V (1 - V)",
         "blend4": "0.7 V*_5 + 0.3 V*_4", "netA": "net trained on exact values (cpu_exact_w256)", "netB": "net trained by one-step backups (cpu_samp_w256)",
         "zero": "no penalty (clairvoyant)"}
VN = ["exact", "noise02", "noise05", "lowbias", "blend4", "netA", "netB", "zero"]


def load_tsv(path):
    with open(path) as f:
        head = f.readline().rstrip("\n").split("\t")
        rows = [l.rstrip("\n").split("\t") for l in f if l.strip()]
    d = {h: np.array([r[i] for r in rows]) for i, h in enumerate(head)}
    for h in head:
        if h != "group":
            d[h] = d[h].astype(float)
    return d


def by_start(d, sel, col):
    """Per start: mean over sequences of (value - V*), its standard error, V*, number of sequences."""
    st = d["start"][sel]
    x = d[col][sel] - d["vstar"][sel]
    out = []
    for s in np.unique(st):
        v = x[st == s]
        out.append((v.mean(), v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0, v.std(ddof=1) if len(v) > 1 else 0.0, len(v)))
    return np.array(out)


def summarise(d, sel, col):
    if np.isnan(d[col][sel]).all():
        return None
    b = by_start(d, sel, col)
    gap = b[:, 0]
    return {"excess_mean": round(float(gap.mean()), 5), "excess_se": round(float(gap.std(ddof=1) / np.sqrt(len(gap))), 5),
            "per_sequence_sd": round(float(b[:, 2].mean()), 5),
            "starts_below_exact_by_3se": int(((gap < -3 * b[:, 1] - 2e-4)).sum()), "min_start_excess": round(float(gap.min()), 5),
            "max_start_excess": round(float(gap.max()), 5), "share_starts_excess_le_0.01": round(float((gap <= 0.01).mean()), 4),
            "share_starts_excess_le_0.05": round(float((gap <= 0.05).mean()), 4)}


def pilot(paths, full_sets):
    parts = [load_tsv(p) for p in paths]
    d = {h: np.concatenate([q[h] for q in parts]) for h in parts[0]}
    # a stopped run leaves the last starts with fewer sequences: keep only complete (group, start, n) sets
    key = np.array([f"{g}|{int(s)}|{int(n)}" for g, s, n in zip(d["group"], d["start"], d["n"])])
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    keep = cnt[inv] == full_sets
    d = {h: v[keep] for h, v in d.items()}
    out = {"jobs": int(len(d["n"])), "groups": {}}
    for g in sorted(set(d["group"])):
        for n in sorted(set(d["n"][d["group"] == g])):
            sel = (d["group"] == g) & (d["n"] == n)
            o = {"starts": int(len(np.unique(d["start"][sel]))), "sequences_per_start": int(sel.sum() / len(np.unique(d["start"][sel]))),
                 "exact_mean": round(float(np.mean([d["vstar"][sel][d["start"][sel] == s][0] for s in np.unique(d["start"][sel])])), 5),
                 "search": {"time_steps_mean": round(float(d["levels"][sel].mean()), 1), "states_mean": int(d["nodes"][sel].mean()), "states_max": int(d["nodes"][sel].max()),
                            "largest_step_mean": int(d["max_level"][sel].mean())},
                 "exact_W_max_abs_pathwise_difference": round(float(np.abs(d["full_exact"][sel] - d["vstar"][sel]).max()), 6),
                 "full": {}, "penalise_first_H_then_clairvoyant": {}, "penalise_first_H_then_1": {}, "scaled_penalty": {}, "beam_instead_of_exact_max": {}}
            for v in VN:
                s = summarise(d, sel, f"full_{v}")
                if s:
                    o["full"][v] = s
            for c in d:
                if (m := re.fullmatch(r"hclair_v(\d)_H(\d+)", c)) and (s := summarise(d, sel, c)):
                    o["penalise_first_H_then_clairvoyant"].setdefault(VN[int(m[1])], {})[f"H{m[2]}"] = s
                if (m := re.fullmatch(r"hone_v0_H(\d+)", c)) and (s := summarise(d, sel, c)):
                    o["penalise_first_H_then_1"][f"H{m[1]}"] = s
                if (m := re.fullmatch(r"lam_v(\d)_L(\d+)", c)) and (s := summarise(d, sel, c)):
                    o["scaled_penalty"].setdefault(VN[int(m[1])], {})[f"lambda_0.{m[2]}"] = s
                if (m := re.fullmatch(r"beam_v(\d)_B(\d+)", c)) and (s := summarise(d, sel, c)):
                    o["beam_instead_of_exact_max"].setdefault(VN[int(m[1])], {})[f"B{m[2]}"] = s
            out["groups"][f"{g}_P{int(n)}"] = o
    return out


def cluster(x):
    """x [starts, episodes] -> mean, standard error over starts."""
    m = x.mean(1)
    return round(float(m.mean()), 4), round(float(m.std(ddof=1) / np.sqrt(len(m))), 4)


def real():
    R = os.path.join(D, "real")
    out = {"beam": {}, "reach": {}}
    files = sorted(glob.glob(os.path.join(R, "beam__*.npz")))
    pat = r"beam__n(\d)__B(\d+)__every(\d+)__e(\d+)\.npz"
    keys = sorted({re.fullmatch(pat, os.path.basename(f)).groups()[:3] for f in files if re.fullmatch(pat, os.path.basename(f))}, key=lambda k: tuple(map(int, k)))
    played_cfg = "m6s2_run9m171-b256d5"
    for n, B, ev in keys:
        fs = sorted([f for f in glob.glob(os.path.join(R, f"beam__n{n}__B{B}__every{ev}__e*.npz")) if re.search(r"__e(\d+)\.npz", f)], key=lambda f: int(re.search(r"__e(\d+)\.npz", f)[1]))
        eps = [int(re.search(r"__e(\d+)\.npz", f)[1]) for f in fs]
        z = [np.load(f) for f in fs]
        idx = z[0]["start"]
        val = np.stack([q["value"] for q in z], 1)
        won = np.stack([q["won"] for q in z], 1).astype(float)
        n_ = int(n)
        played = np.stack([np.load(os.path.join(EPD, f"eval__{played_cfg}__e{e}.npz"))["spins"][idx] >= n_ for e in eps], 1).astype(float)
        imp = []
        for e in eps:
            b = np.full(len(np.load(os.path.join(EPD, f"eval__{played_cfg}__e{e}.npz"))["spins"]), 9)
            for f in glob.glob(glob.escape(EPD) + f"/eval__proof-of-*__e{e}.npz"):
                p = np.load(f)
                b = np.where(p["status"] == 0, np.minimum(b, p["best"]), b)
            imp.append(b[idx] < n_)
        clair = 1 - np.stack(imp, 1).astype(float)
        o = {"starts": int(len(idx)), "episodes": eps, "beam_value_mean_se": cluster(val), "beam_value_max": round(float(val.max()), 3),
             "beam_value_min": round(float(val.min()), 3), "share_of_sequences_value_above_1": round(float((val > 1.0001).mean()), 4),
             "beam_found_a_win_mean_se": cluster(won), "played_lower_bound_mean_se": cluster(played), "played_by": played_cfg,
             "clairvoyant_upper_mean_se": cluster(clair), "value_minus_played_mean_se": cluster(val - played),
             "value_minus_clairvoyant_mean_se": cluster(val - clair), "value_minus_won_mean_se": cluster(val - won),
             "beam_value_mean_where_beam_won": round(float(val[won > 0].mean()), 4) if (won > 0).any() else None,
             "beam_value_mean_where_beam_did_not_win": round(float(val[won == 0].mean()), 4) if (won == 0).any() else None,
             "time_steps_mean": round(float(np.mean([q["levels"].mean() for q in z])), 1),
             "states_expanded": int(sum(int(q["expanded"]) for q in z)), "net_evaluations_M": round(sum(float(q["evals"]) for q in z) / 1e6, 1),
             "seconds": round(sum(float(q["seconds"]) for q in z))}
        rz = [q["resid"] for q in z if "resid" in q.files] or [q["resid"] for q in (np.load(f) for f in glob.glob(os.path.join(R, f"beam__n{n}__B{B}__every{ev}__e*r.npz")))]
        if rz:
            c, s1, s2, sa, big = np.sum(rz, 0)
            o["bellman_residual_of_net_at_visited_states"] = {"states": int(c), "mean": round(s1 / c, 5), "sd": round(float(np.sqrt(s2 / c - (s1 / c) ** 2)), 5),
                                                             "mean_abs": round(sa / c, 5), "share_abs_above_0.05": round(big / c, 4)}
        out["beam"][f"P{n}_B{B}_every{ev}"] = o
    for f in sorted(glob.glob(os.path.join(R, "reach__*.npz"))):
        n, cap, ev, e = re.fullmatch(r"reach__n(\d)__cap(\d+)__every(\d+)__e(\d+)\.npz", os.path.basename(f)).groups()
        z = np.load(f)
        over, sizes = z["over"], z["sizes"]
        fin = over < 0
        grow = []
        for k in np.nonzero(~fin)[0]:
            s = sizes[k][:over[k] + 1].astype(float)
            s = s[s > 0]
            if len(s) >= 4:
                grow.append((s[-1] / s[-4]) ** (1 / 3))
        out["reach"][f"P{n}_cap{cap}_every{ev}_e{e}"] = {
            "starts": int(len(over)), "search_would_finish_below_cap": int(fin.sum()), "of_these_won_possible": int(z["won"][fin].sum()),
            "states_when_finished_median": int(np.median(z["total"][fin])) if fin.any() else None,
            "states_when_finished_max": int(z["total"][fin].max()) if fin.any() else None,
            "cap_passed_at_step_median": float(np.median(over[~fin])) if (~fin).any() else None,
            "cap_passed_at_step_min_max": [int(over[~fin].min()), int(over[~fin].max())] if (~fin).any() else None,
            "growth_per_step_before_cap_median": round(float(np.median(grow)), 2) if grow else None}
    return out


if __name__ == "__main__":
    J = {"task": "G5: information-relaxation (dual, martingale penalty) upper bound of the optimal P_n, player sees hold + current + 5 next",
         "doc": "docs/DUAL_BOUND_20261222.md", "variants": NAMES,
         "definition": {"excess": "dual bound minus exact V*_5, mean over starts of the per-start mean over sequences",
                        "starts_below_exact_by_3se": "starts whose estimate is below the exact value by more than 3 standard errors (soundness check; expected 0)"}}
    for name, files, m in (("tables", ("pilot-tables-fresh.tsv", "pilot-tables-mid.tsv"), 16), ("nets", ("pilot-nets.tsv",), 4)):
        ps = [os.path.join(D, f) for f in files if os.path.exists(os.path.join(D, f))]
        if ps:
            J[f"pilot_{name}"] = pilot(ps, m)
    J["real"] = real()
    extra = os.path.join(D, "notes.json")
    if os.path.exists(extra):
        J["notes"] = json.load(open(extra))
    with open(os.path.join(HERE, "results", "dual-bound-20261222.json"), "w") as f:
        json.dump(J, f, indent=1)
    print("written", len(json.dumps(J)))
