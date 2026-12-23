"""Where does run15 lose against the optimum? Step 2 (numpy only): exact value of every first move (labelw output of stronger_gap_states.py) against the move run15 plays.
    Q(a) = W_2 of the position after a (W_1 when a scores a T-spin): mean over the next piece of the exact P_n. Root optimum = max Q.
    first-move loss = max Q - Q(move of run15); later loss = Q(move of run15) - win share of run15 (200 games, luck subtracted)
    <python with numpy> stronger_gap_report.py   -> results/stronger-gap-report-20261223.json"""
import json

import numpy as np

D = "results/m2/stronger/"
z = np.load(D + "gap-states.npz")
lo, hi, done = np.full((len(z["owner"]), 3), np.nan), np.full((len(z["owner"]), 3), np.nan), np.zeros(len(z["owner"]), bool)
for line in open(D + "children.tsv"):
    x = line.rstrip("\n").split("\t")
    if x[1] == "end":
        done[int(x[0])] = True
    else:
        lo[int(x[0]), int(x[1]) - 1], hi[int(x[0]), int(x[1]) - 1] = float(x[2]), float(x[3])
spin = z["kind"] != 0
qlo, qhi = np.where(spin, lo[:, 0], lo[:, 1]), np.where(spin, hi[:, 0], hi[:, 1])
rows = []
for s in range(len(z["ix"])):
    m = np.nonzero(z["owner"] == s)[0]
    if not done[m].all():
        continue
    a, b = qlo[m], qhi[m]
    q = (a + b) / 2
    c = int(z["choice"][s])
    best = int(np.argmax(a))
    root = float(z["exact"][s])                                    # the exact root value is known; a first move is optimal when its certified lower bound reaches it
    opt = np.nonzero(a >= root - .005)[0]
    known = len(opt) > 0
    if not known:
        opt = np.array([best])
    # order of the first moves in the 64 wide search: best leaf (large net) per first move among the 32 valued leaves
    tf, tp = z["top_first"][s], z["top"][s]
    order = []
    for f, v in zip(tf, tp):
        if f >= 0 and f not in order:
            order.append(int(f))
    lv = {f: float(tp[list(tf).index(f)]) for f in order}
    rk = min([order.index(o) + 1 for o in opt if o in order], default=99)
    bo = min((o for o in opt if o in order), key=lambda o: order.index(o), default=best)       # the optimal move the search likes most
    root_hold = int(z["hold"][s])
    used_hold = lambda j: int(z["child_hold"][m[j]]) != root_hold  # noqa: E731
    rows.append(dict(state=int(z["ix"][s]), worst=bool(z["worst"][s]), low=int(z["low"][s]), exact=float(z["exact"][s]), root_from_moves=float(a.max()), open_width=float(b[c] - a[c]), optimal_known=bool(known), played=float(z["played"][s]),
                     moves=len(m), q_choice=float(q[c]), first_loss=float(root - q[c]), later_loss=float(q[c] - z["played"][s]), n_optimal=int(len(opt)), choice_optimal=bool(c in opt),
                     rank_of_optimal=int(rk), search_gap=float(lv[order[0]] - lv[bo]) if bo in lv else None, second_within_10=bool(len(order) > 1 and lv[order[0]] - lv[order[1]] <= .10),
                     first_moves_in_leaves=len(order), opt_kind=int(z["kind"][m[bo]]), choice_kind=int(z["kind"][m[c]]), opt_hold=bool(used_hold(bo)), choice_hold=bool(used_hold(c)),
                     opt_store=bool(z["child_hold"][m[bo]] >= 8), choice_store=bool(z["child_hold"][m[c]] >= 8), search_value=float(z["value"][s]),
                     moves_within_05=int((b >= root - .05).sum()), spread=float(root - np.sort(b)[-2]) if len(q) > 1 else 1.0))
J = {"states solved": len(rows), "children solved": int(done.sum()), "children": int(len(done)), "groups": {}}
ok = [r for r in rows if r["open_width"] < 1e-4]
J["states where the move of run15 has an exact value"] = len(ok)
J["largest (best certified first move - exact root), must be <= 0"] = round(max(r["root_from_moves"] - r["exact"] for r in rows), 5)
J["states whose optimal first move is certified"] = sum(r["optimal_known"] for r in ok)
for name, sel in (("largest gap", True), ("small gap", False)):
    R = [r for r in ok if r["worst"] == sel]
    if not R:
        continue
    f = lambda k: np.array([r[k] for r in R], float)  # noqa: E731
    lose = [r for r in R if r["first_loss"] > .02 and r["optimal_known"]]
    g_unknown = sum(1 for r in R if r["first_loss"] > .02 and not r["optimal_known"])
    g = {"states": len(R), "exact - played, mean": round(float((f("exact") - f("played")).mean()), 4), "first-move loss, mean": round(float(f("first_loss").mean()), 4), "later loss, mean": round(float(f("later_loss").mean()), 4),
         "share of the gap from the first move": round(float(f("first_loss").sum() / (f("exact") - f("played")).sum()), 3), "states with first-move loss > .02": len(lose) + g_unknown, "of them with the optimal move certified": len(lose), "states with later loss > .05": int((f("later_loss") > .05).sum()), "first moves per state, mean": round(float(f("moves").mean()), 1),
         "optimal first moves per state (within .005), mean": round(float(f("n_optimal").mean()), 2), "first moves within .05 of the best, mean": round(float(f("moves_within_05").mean()), 2),
         "exact gap best - second best first move, median": round(float(np.median(f("spread"))), 3)}
    if lose:
        h = lambda k: [r[k] for r in lose]  # noqa: E731
        rk = np.array(h("rank_of_optimal"))
        sg = np.array([np.nan if x is None else x for x in h("search_gap")], float)
        g["where the first move loses > .02"] = {
            "mean loss": round(float(np.mean(h("first_loss"))), 3), "rank of the optimal move in the search: 2 / 3 / 4-8 / lower / not among the 32 leaves": [int((rk == 2).sum()), int((rk == 3).sum()), int(((rk >= 4) & (rk <= 8)).sum()), int(((rk > 8) & (rk < 99)).sum()), int((rk == 99).sum())],
            "rank 1 (search preferred it, the staged player did not)": int((rk == 1).sum()),
            "search value gap to it <= .10 (of those in the leaves)": [int(np.nansum(sg <= .10)), int(np.isfinite(sg).sum())], "it is rank 2 and within .10 (what the refined player compares)": int(((rk == 2) & (sg <= .10)).sum()),
            "rank <= 3 and within .20": int(((rk <= 3) & (sg <= .20)).sum()),
            "optimal move uses hold / run15's move uses hold": [int(sum(h("opt_hold"))), int(sum(h("choice_hold")))], "optimal move stores into the empty hold / run15's": [int(sum(h("opt_store"))), int(sum(h("choice_store")))],
            "optimal move is a T-spin now (mini, full) / run15's": [[int(sum(k == 1 for k in h("opt_kind"))), int(sum(k >= 2 for k in h("opt_kind")))], [int(sum(k == 1 for k in h("choice_kind"))), int(sum(k >= 2 for k in h("choice_kind")))]],
            "search value of run15 at the root, mean / exact root, mean": [round(float(np.mean(h("search_value"))), 3), round(float(np.mean(h("exact"))), 3)]}
    J["groups"][name] = g
J["states"] = rows
json.dump(J, open("results/stronger-gap-report-20261223.json", "w", newline="\n"), indent=1)
print(json.dumps({k: v for k, v in J.items() if k != "states"}, indent=1))
