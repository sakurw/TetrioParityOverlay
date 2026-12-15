"""E1 root-value fix (review docs/REVIEW_E1_RUNTIME_20261215.md, high-severity finding): the E1 root value of
benchmarks/e1_root_value_vs_mc.py root_value() (and C# m5c-e1root) keeps the value of the deepest level that still has
a live line, so when EVERY kept line dies on a later known piece, the root shows a non-zero net value although the
policy's line is dead.

Corrected root value (this script, "fixed"):
  Backed-up value over the tree the policy actually searched (kept beam lines only):
    - a line that reaches the target n inside the window scores 1 at that level (search stops there, as before);
    - a line at the last level d scores the net value P_remaining(leaf, bag set after the known draws), as before;
    - a kept line at level k < d whose known piece k+1 cannot be placed (no child) scores 0 at that level (dead);
      a kept node whose children were all pruned by the beam also contributes 0 (its children are not in the tree);
    - node value = max over its children in the tree; root value = max over root moves.
  Because the beam keeps up to B lines per root as long as any child exists, this equals
    fixed = old value  if the search reached level d with a live line or hit the target (lvl == d or hit),
    fixed = 0          otherwise (every kept line died on a known piece before level d; a dead root was already 0).
  Policy consistency: the move with the max backed-up value is the policy's move (best line at level d) whenever the
  fixed value is > 0; in the dead-end case every root move has backed-up value 0, so any move (incl. the policy's
  fallback = best line at the shallower level) is consistent. Whether the POLICY should change there is checked by a
  full-width search (beam 10**6, no pruning): if some unpruned line survives to level d, the fallback plays into a
  forced death that a wider search would avoid.

Parts
  1 counts: dead-end (lvl < d, no hit) roots in the cached E1 checkpoints (real / pool_high / pool_easy) and in a
    uniform sample of the eligible real-state population (same filter as E1), b8d1 and b8d3, with the old value they
    displayed; full-width survival check of every dead-end root.
  3 gate: e1_root_value_vs_mc.main() re-run from the cached checkpoints (no MC is re-run; played rates reused) twice:
    'old' (must reproduce the stored E1 json) and 'fixed' (root arrays corrected while loading the checkpoints).

Usage: <venv python> e1_rootfix.py <model.pt> <out.json> [--pop 20000] [--pop-configs 8:1,8:3] [--gpu-gb 1.5]
           [--threads 6] [--parts 1,3]
Existing files are not modified (the E1 script is executed from its source up to its main() call).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import glob
import json
import sys
import time
import types

import numpy as np

A = sys.argv[1:]


def opt(name, default):
    return type(default)(A[A.index(name) + 1]) if name in A else default


MODEL, OUTJ = A[0], A[1]
POP, GPU_GB, THREADS = opt("--pop", 20000), opt("--gpu-gb", 1.5), opt("--threads", 6)
POPCFG = [tuple(int(v) for v in x.split(":")) for x in opt("--pop-configs", "8:1,8:3").split(",") if x]
PARTS = set(opt("--parts", "1,3").split(","))
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
CKPT = os.path.join(M2, "e1-ckpt")
STORED = os.path.join(ROOT, "benchmarks", "results", "e1-root-value-vs-mc-20261215.json")
TMPD = os.path.join(M2, "e1-rootfix")
os.makedirs(TMPD, exist_ok=True)
t0 = time.time()


def log(*a):
    print(f"[{(time.time() - t0) / 60:6.1f}m]", *a, flush=True)


# E1 module (same arguments as the stored run so the start signature and chunking match)
src_path = os.path.join(HERE, "e1_root_value_vs_mc.py")
src = open(src_path, encoding="utf-8").read()
E = types.ModuleType("e1")
E.__file__ = src_path
_old = sys.argv
sys.argv = [src_path, MODEL, os.path.join(TMPD, "old.json"), "--configs", "8:1,8:3,16:5", "--per-cell", "32",
            "--episodes", "32", "--chunks", "6", "--threads", str(THREADS), "--gpu-gb", str(GPU_GB), "--budget-min", "1"]
try:
    exec(compile(src[:src.rindex("\ntry:\n    main()")], src_path, "exec"), E.__dict__)
finally:
    sys.argv = _old
DP, FS2 = E.DP, E.FS2
torch = E.torch
TARGETS, MAXN, HOLD_EMPTY = E.TARGETS, E.MAXN, E.HOLD_EMPTY
r4 = lambda x: round(float(x), 4)  # noqa: E731

out = {"definition": {
    "old": "max score at the deepest level that still has a live kept line (e1_root_value_vs_mc.root_value, C# m5c-e1root)",
    "fixed": "backed-up value over the kept beam tree: target hit = 1 at that level; leaf at level d = net P_remaining; a kept "
             "line with no child at level k < d = 0 (dead at the level it dies); node = max over children; root = max over "
             "root moves. Equivalent: fixed = old if (lvl == d or hit) else 0.",
    "policy_consistency": "argmax of the fixed backed-up value = policy's move whenever fixed > 0; when fixed == 0 all root moves "
                          "tie at 0. Full-width check (beam 1e6) tells whether an unpruned line survives (policy should widen)."},
    "model": os.path.relpath(MODEL, ROOT)}


def save():
    out["minutes"] = round((time.time() - t0) / 60, 2)
    json.dump(out, open(OUTJ, "w", encoding="utf-8"), indent=1)


def load_ckpt(tag):
    zs = [np.load(f) for f in sorted(glob.glob(os.path.join(CKPT, f"e1-*-{tag}-c*of6.npz")))]
    idx = np.concatenate([z["idx"] for z in zs])
    o = np.argsort(idx)
    return {k: np.concatenate([z[k] for z in zs])[o] for k in ("root", "played", "lvl", "hit", "dead", "same")}


def windows_after(bag0, win):
    """bag set after each known draw (same law as gen_seq_forced / C#: refill 127 when empty)."""
    after = np.zeros(win.shape, np.int64)
    bag = bag0.astype(np.int64).copy()
    for k in range(win.shape[1]):
        p = win[:, k]
        assert ((bag >> p) & 1).all()
        rest = bag & ~(1 << p)
        bag = np.where(rest == 0, 127, rest)
        after[:, k] = bag
    return after


def search(model, rows20, hold, bag0, win, depth, beam, block=200):
    """E1 root_value for every start x n (n = 1..5) in blocks; returns val, lvl, hit as [S, 5]."""
    S = len(rows20)
    V = np.zeros((S, MAXN)); L = np.zeros((S, MAXN), np.int64); H = np.zeros((S, MAXN), bool)
    af = windows_after(bag0, win[:, :depth + 1])
    for b in range(0, S, block):
        ix = np.arange(b, min(S, b + block))
        n = len(ix)
        st = np.tile(ix, len(TARGETS))
        rem = np.repeat(np.array(TARGETS), n)
        rr = np.zeros((len(st), 40), np.uint16)
        rr[:, :20] = rows20[st]
        _, _, val, lvl, hit = E.root_value(model, rr, hold[st], rem, win[st, :depth + 1], af[st], depth, beam)
        V[ix] = val.reshape(len(TARGETS), n).T
        L[ix] = lvl.reshape(len(TARGETS), n).T
        H[ix] = hit.reshape(len(TARGETS), n).T
    return V, L, H


def dead_end(lvl, hit, depth):
    return (lvl >= 0) & (lvl < depth) & ~hit


def part1(model):
    res = {}
    # ---- E1 starts (cached checkpoints); full-width check needs the start table ----
    st = np.fromfile(os.path.join(M2, "e1cs", "e1-states.bin"), np.uint8)
    S = int(np.frombuffer(st[:4].tobytes(), "<i4")[0])
    rec = np.dtype([("rows", "<u2", 20), ("hold", "i1"), ("bag", "<i2"), ("win", "i1", 6), ("group", "u1")])
    T = np.frombuffer(st[4:4 + S * rec.itemsize].tobytes(), rec)
    assert 4 + S * rec.itemsize == len(st) and S == 546
    rows20, hold, bag0, win, grp = (T["rows"].astype(np.int64), T["hold"].astype(np.int64), T["bag"].astype(np.int64),
                                    T["win"].astype(np.int64), T["group"].astype(np.int64))
    e1 = {}
    for tag, d in (("b8d1", 1), ("b8d3", 3), ("b16d5", 5)):
        z = load_ckpt(tag)
        de = dead_end(z["lvl"], z["hit"].astype(bool), d)
        ent = {}
        for gi, gn in enumerate(("real", "pool_high", "pool_easy")):
            m = grp == gi
            dm = de[m]
            ent[gn] = {"starts": int(m.sum()), "dead_end_roots_per_n": dm.sum(0).tolist(),
                       "dead_end_starts_any_n": int(dm.any(1).sum()),
                       "dead_end_root_nonzero_per_n": (dm & (z["root"][m] > 0)).sum(0).tolist(),
                       "old_value_on_dead_end_mean": r4(z["root"][m][dm].mean()) if dm.any() else None,
                       "old_value_on_dead_end_max": r4(z["root"][m][dm].max()) if dm.any() else None,
                       "played_on_dead_end_max": r4(z["played"][m][dm].max()) if dm.any() else None,
                       "dead_root_starts(lvl=-1)": int((z["lvl"][m] < 0).any(1).sum())}
        # full-width check on the dead-end E1 starts (only b8d1 / b8d3: b16d5 full width at depth 5 is too large)
        if d <= 3:
            sidx = np.nonzero(de.any(1))[0]
            if len(sidx):
                Vf, Lf, Hf = search(model, rows20[sidx], hold[sidx], bag0[sidx], win[sidx], d, 10 ** 6, block=50 if d == 1 else 2)
                surv = (Lf == d) | Hf
                ent["full_width"] = {"starts": [int(x) for x in sidx], "group": grp[sidx].tolist(),
                                     "unpruned_line_survives_per_n": surv[de[sidx]].sum().item(),
                                     "dead_end_roots": int(de[sidx].sum()),
                                     "full_width_old_def_value_max_on_dead_end": r4(Vf[de[sidx]].max())}
                # reproduction check of the cached old value on those starts with this script's windows
                V8, L8, H8 = search(model, rows20[sidx], hold[sidx], bag0[sidx], win[sidx], d, 8, block=50)
                ent["recompute_check"] = {"max_abs_old_value_diff": r4(np.abs(V8 - z["root"][sidx]).max()),
                                          "lvl_equal": bool((L8 == z["lvl"][sidx]).all())}
        e1[tag] = ent
        log("E1", tag, {g: (ent[g]["dead_end_starts_any_n"], ent[g]["dead_end_roots_per_n"]) for g in ("real", "pool_high", "pool_easy")},
            ent.get("full_width"), ent.get("recompute_check"))
    res["e1_starts"] = e1
    out["part1"] = res
    save()
    # ---- real-state population (eligible legal states, same filter as E1), uniform sample ----
    D = E.load_real()
    Lr = np.nonzero(D["ok"])[0]

    rng = np.random.default_rng([20261215, 501])
    smp = np.sort(rng.choice(Lr, min(POP, len(Lr)), replace=False))
    rows20, hold = D["R"][smp], D["HD"][smp]
    bag0 = D["BR"][smp] | (1 << D["CUR"][smp])
    win = np.concatenate([D["CUR"][smp][:, None], D["NX"][smp][:, :5]], 1)
    mnh = DP.heights_np(rows20).min(1)
    hb = np.digitize(mnh, [3, 6, 10])
    pop = {"eligible_legal_states": int(len(Lr)), "sample": int(len(smp)), "sampling": "uniform without replacement, rng [20261215, 501]"}
    for beam, d in POPCFG:
        tag = f"b{beam}d{d}"
        ts = time.time()
        V, Lv, Hv = search(model, rows20, hold, bag0, win, d, beam)
        de = dead_end(Lv, Hv, d)
        anyn = de.any(1)
        e = {"minutes": round((time.time() - ts) / 60, 1),
             "dead_end_states_any_n": int(anyn.sum()), "share_any_n": r4(anyn.mean()),
             "share_any_n_ci95_binomial": [r4(max(0, anyn.mean() - 1.96 * np.sqrt(anyn.mean() * (1 - anyn.mean()) / len(smp)))),
                                           r4(anyn.mean() + 1.96 * np.sqrt(anyn.mean() * (1 - anyn.mean()) / len(smp)))],
             "dead_end_roots_per_n": de.sum(0).tolist(), "nonzero_old_value_per_n": (de & (V > 0)).sum(0).tolist(),
             "old_value_on_dead_end_mean_per_n": [r4(V[de[:, j], j].mean()) if de[:, j].any() else None for j in range(MAXN)],
             "old_value_on_dead_end_gt_0.05_roots": int((de & (V > 0.05)).sum()),
             "mean_old_minus_fixed_per_n": [r4(np.where(de[:, j], V[:, j], 0).mean()) for j in range(MAXN)],
             "dead_root_states(lvl=-1)": int((Lv < 0).any(1).sum()),
             "by_height_bucket": {f"h{a}-{b}": {"states": int((hb == j).sum()), "dead_end_any_n": int(anyn[hb == j].sum())}
                                  for j, (a, b) in enumerate(E.HBUCKETS)},
             "hold_T_or_cur_T_share_among_dead_end": r4(((hold[anyn] == 5) | (win[anyn, 0] == 5)).mean()) if anyn.any() else None}
        sidx = np.nonzero(anyn)[0]
        if len(sidx) and d <= 3:
            Vf, Lf, Hf = search(model, rows20[sidx], hold[sidx], bag0[sidx], win[sidx], d, 10 ** 6, block=50 if d == 1 else 2)
            surv = ((Lf == d) | Hf) & de[sidx]
            e["full_width"] = {"dead_end_roots": int(de[sidx].sum()), "unpruned_line_survives_roots": int(surv.sum()),
                               "states_with_survivor_any_n": int(surv.any(1).sum()),
                               "full_width_value_where_survives_mean": r4(Vf[surv].mean()) if surv.any() else None,
                               "share_of_population_states_with_survivor": r4(surv.any(1).sum() / len(smp))}
        pop[tag] = e
        log("population", tag, {k: e[k] for k in ("dead_end_states_any_n", "share_any_n", "dead_end_roots_per_n")}, e.get("full_width"))
        out["part1"]["population"] = pop
        save()


def part3():
    real_load = np.load
    state = {"fix": False}

    def patched(fn, *a, **k):
        z = real_load(fn, *a, **k)
        if state["fix"] and isinstance(fn, str) and os.path.basename(fn).startswith("e1-") and fn.endswith(".npz"):
            d = int(os.path.basename(fn).split("-")[2].split("d")[1])
            z = {k_: z[k_] for k_ in z.files}
            de = (z["lvl"] >= 0) & (z["lvl"] < d) & (z["hit"] == 0)
            z["root"] = np.where(de, 0.0, z["root"])
            state["changed"] = state.get("changed", 0) + int(de.sum())
        return z

    np.load = patched
    try:
        res = {}
        for mode in ("old", "fixed"):
            state["fix"] = mode == "fixed"
            E.OUTJ = os.path.join(TMPD, f"{mode}.json")
            log("gate run", mode)
            E.main()
            res[mode] = json.load(open(E.OUTJ, encoding="utf-8"))
        res["changed_roots_all_configs"] = state.get("changed", 0)
    finally:
        np.load = real_load
    stored = json.load(open(STORED, encoding="utf-8"))
    g = {"changed_root_entries_loaded": res["changed_roots_all_configs"]}
    for tag in ("b8d1", "b8d3", "b16d5"):
        so, o, f = stored["results"][tag], res["old"]["results"][tag], res["fixed"]["results"][tag]
        g[tag] = {"old_reproduces_stored_gate": so["gate"] == o["gate"],
                  "old_reproduces_stored_real_overall": so["real"]["means"]["overall"] == o["real"]["means"]["overall"],
                  "gate_old": o["gate"], "gate_fixed": f["gate"],
                  "real_overall_gap_old": {p: o["real"]["means"]["overall"][p]["gap"]["est"] for p in o["gate"]},
                  "real_overall_gap_fixed": {p: f["real"]["means"]["overall"][p]["gap"]["est"] for p in o["gate"]},
                  "real_overall_gap_fixed_ci95": {p: f["real"]["means"]["overall"][p]["gap"]["ci95"] for p in o["gate"]},
                  "real_height_bucket_gap_fixed": {h: {p: f["real"]["means"][h][p]["gap"]["est"] for p in o["gate"]}
                                                   for h in ("h0-2", "h3-5", "h6-9", "h10-20")},
                  "real_height_bucket_gap_old": {h: {p: o["real"]["means"][h][p]["gap"]["est"] for p in o["gate"]}
                                                 for h in ("h0-2", "h3-5", "h6-9", "h10-20")},
                  "per_start_fixed": f["real"]["per_start"], "per_start_old": o["real"]["per_start"],
                  "pool_high_gap": {m: {p: r[tag]["pool_high"][p]["gap"]["est"] for p in o["gate"]} for m, r in (("old", res["old"]["results"]), ("fixed", res["fixed"]["results"]))},
                  "pool_easy_gap": {m: {p: r[tag]["pool_easy"][p]["gap"]["est"] for p in o["gate"]} for m, r in (("old", res["old"]["results"]), ("fixed", res["fixed"]["results"]))}}

        def verdict(gt):
            return all(v["overall_pass_point"] and not v["height_buckets_fail_point"] for v in gt.values())
        g[tag]["gate_pass_point_old"] = verdict(o["gate"])
        g[tag]["gate_pass_point_fixed"] = verdict(f["gate"])
        g[tag]["gate_ci_inside_band_all_P_fixed"] = all(v["overall_ci_inside_band"] for v in f["gate"].values())
        log(tag, "pass old", g[tag]["gate_pass_point_old"], "fixed", g[tag]["gate_pass_point_fixed"], "gap fixed", g[tag]["real_overall_gap_fixed"])
    out["part3_gate"] = g
    save()


def part4():
    """merge the e1_rootfix_widen.py runs (policy widened on a beam dead end, fixed root value): gate, and how many E1
    starts changed their played rates vs the cached E1 checkpoints of the unchanged policy (same piece sequences)."""
    prev = json.load(open(OUTJ, encoding="utf-8"))
    for k in ("part1", "part3_gate"):
        if k in prev:
            out[k] = prev[k]
    w = {}
    for tag, d in (("b8d1", 1), ("b8d3", 3)):
        fn = os.path.join(M2, f"e1-rootfix-widen-{tag}.json")
        if not os.path.exists(fn) or tag not in json.load(open(fn, encoding="utf-8")).get("results", {}):
            w[tag] = {"missing": True}
            continue
        r = json.load(open(fn, encoding="utf-8"))
        res = r["results"][tag]
        zo = load_ckpt(tag)
        zs = [np.load(f) for f in sorted(glob.glob(os.path.join(M2, "e1-rootfix-widen-ckpt", f"e1-*-{tag}-c*of6.npz")))]
        idx = np.concatenate([z["idx"] for z in zs])
        o = np.argsort(idx)
        pw = np.concatenate([z["played"] for z in zs])[o]
        rw = np.concatenate([z["root"] for z in zs])[o]
        fixed_root = np.where(dead_end(zo["lvl"], zo["hit"].astype(bool), d), 0.0, zo["root"])
        chg = np.abs(pw - zo["played"]) > 0
        grp = np.r_[np.zeros(346), np.ones(100), 2 * np.ones(100)].astype(int)
        w[tag] = {"widen_stats": r["widen"]["stats"], "gate": res["gate"],
                  "real_overall_gap": {p: res["real"]["means"]["overall"][p]["gap"]["est"] for p in res["gate"]},
                  "real_overall_gap_ci95": {p: res["real"]["means"]["overall"][p]["gap"]["ci95"] for p in res["gate"]},
                  "real_height_bucket_gap": {h: {p: res["real"]["means"][h][p]["gap"]["est"] for p in res["gate"]}
                                             for h in ("h0-2", "h3-5", "h6-9", "h10-20")},
                  "pool_high_gap": {p: res["pool_high"][p]["gap"]["est"] for p in res["gate"]},
                  "pool_easy_gap": {p: res["pool_easy"][p]["gap"]["est"] for p in res["gate"]},
                  "per_start_P5": res["real"]["per_start"]["P5"],
                  "gate_pass_point": all(v["overall_pass_point"] and not v["height_buckets_fail_point"] for v in res["gate"].values()),
                  "starts_with_changed_played_any_n": {g: int(chg[grp == gi].any(1).sum()) for gi, g in enumerate(("real", "pool_high", "pool_easy"))},
                  "max_abs_played_change": r4(np.abs(pw - zo["played"]).max()),
                  "mean_played_change_real_unweighted_per_n": [r4((pw - zo["played"])[grp == 0, j].mean()) for j in range(MAXN)],
                  "roots_where_widened_root_differs_from_fixed": int((np.abs(rw - fixed_root) > 1e-9).sum())}
        log("widen", tag, w[tag]["real_overall_gap"], w[tag]["starts_with_changed_played_any_n"], w[tag]["gate_pass_point"])
    out["part4_widen_policy"] = w
    save()


def main():
    if PARTS == {"4"}:
        part4()
        log("done", OUTJ)
        return
    sd = torch.load(MODEL, map_location=DP.dev)
    model = DP.MLP(sd["net.0.weight"].shape[1]).to(DP.dev)
    model.load_state_dict(sd)
    model.eval()
    if "3" in PARTS:
        part3()
    if "1" in PARTS:
        part1(model)
    save()
    log("done", OUTJ)


try:
    main()
finally:
    for f in list(DP.TMP_ALL) + [DP.TMP_IN, DP.TMP_OUT, FS2.TMP_IN, FS2.TMP_OUT]:
        if os.path.exists(f):
            os.remove(f)
