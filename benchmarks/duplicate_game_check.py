"""Which splits of old replays share a REAL game (docs/DUPLICATE_GAMES_20261224.md), and the published numbers again without the shared positions. Uses only files on disk; CPU.
Reads no result of the W5 games and nothing of the formal test v3 but its extracted boards and its list of fresh games (no value, no game, no proof).
    duplicate_game_check.py      -> results/duplicate-games-check-20261224.json"""
import json
import os
import sys

import numpy as np

import replay_real_games as G

G.quiet()
os.environ["OMP_NUM_THREADS"] = "2"
os.chdir(G.HERE)
sys.argv = sys.argv[:1]
import torch
torch.set_num_threads(2)
M = "results/m2/"
T = G.table()
real, rnd = T["real"], T["round"]
LINES = G.rows_with_numbers()
one = {}                                                      # (board, hold, pieces) -> replay number, the last recording that has it
exact = lambda r, h, w: (np.asarray(r).astype(np.int16).tobytes(), int(h), tuple(int(x) for x in w))  # noqa: E731
for n, r, h, w in zip(LINES["number"].tolist(), LINES["rows"].astype(np.int16), LINES["hold"].tolist(), LINES["win"].tolist()):
    one[r.tobytes(), h, tuple(w)] = n
test = np.isin(LINES["number"], np.random.default_rng(1).permutation(LINES["ids"])[:max(LINES["ids"] // 8, 1)])
TR, TE = LINES["number"][~test & LINES["fits"]], LINES["number"][test & LINES["fits"]]
z = np.load(M + "m6-netstudy/real.npz")
assert len(TR) == len(z["train_rows"]) and len(TE) == len(z["test_rows"]) and (LINES["rows"][~test & LINES["fits"]] == z["train_rows"]).all()
sp, fin, aud = np.load(M + "m6/exact/fit-split.npz"), np.load(M + "acceptance-final/final-games-real-npz-train-rows.npz")["rows"], np.load(M + "m6/exact/audit-games-rows.npz")["rows"]
keep = np.ones(len(TR), bool)
keep[sp["held_games_rows"]] = False
keep[fin] = False
b49 = lambda f: np.fromfile(M + f, np.uint8).reshape(-1, 49)      # noqa: E731
rows_of = lambda b: np.ascontiguousarray(b[:, :40]).view("<u2").astype(int)      # noqa: E731


def numbers(r, h, w):
    """Replay number of positions; -1 when the exact position is in no replay. After HOLD through the real-game search (a representative number)."""
    out = np.array([one.get(exact(a, b, c), -1) for a, b, c in zip(r, h, w)])
    k = np.nonzero(out < 0)[0]
    if len(k):
        q = G.of_positions(np.asarray(r)[k], np.asarray(h)[k], np.asarray(w)[k], LINES)
        first = np.unique(real, return_index=True)[1]
        out[k] = np.where(q < 0, -1, first[np.maximum(q, 0)])
    return out


def from49(f):
    b = b49(f)
    return numbers(rows_of(b), b[:, 40].astype(int), b[:, 41:47].astype(int))


S = {"run15 starts": TR[keep], "all training rows (test split by id)": TR, "test rows": TE, "1,000 validation": TR[sp["val_rows"]], "766 (player B)": np.load(M + "m6/refine-player2/positions.npz")["game"],
     "first acceptance": from49("acceptance/states49.bin"), "final acceptance": from49("acceptance-final/states49.bin"), "truth audit": from49("truth-audit/states49.bin")}
c = torch.load(M + "m6/exact/fit-cal-run15.pt", map_location="cpu", weights_only=False)
S["mix states of W45"] = numbers(c["rows"].numpy(), c["hold"].numpy(), c["win"].numpy())
low = G_low = np.concatenate([(((x[:, :, None] >> np.arange(10)) & 1) * np.arange(1, 21)[None, :, None]).max(1).min(1) for x in np.array_split(z["test_rows"].astype(int), 40)])
p = np.load(M + "m6/refine-player2/positions.npz")
used = {tuple(x) for x in p["rows"].astype(int).tolist()} | {tuple(x) for f in ("acceptance", "acceptance-final") for x in rows_of(b49(f + "/states49.bin")).tolist()}
u = (low >= 6) & np.isin(TE, np.unique(p["game"])) & np.array([tuple(x) not in used for x in z["test_rows"].astype(int).tolist()])
S["unused tall positions of the 279 games (holds the 622)"] = TE[u]
W5 = {s: np.load(M + f"refit-w5/{s}.npz")["game"] for s in ("cal", "play", "playhold", "held", "heldplay", "heldhold")}
ix = lambda s: np.unique(np.concatenate([np.load(M + f"refit-w5/index-{s}-P{n}.npy") for n in (4, 5)]))      # noqa: E731
S["W5 fit (played)"] = np.concatenate([W5[s][ix(s)] for s in ("cal", "play", "playhold")])
S["W5 test (played)"] = np.concatenate([W5[s][ix(s)] for s in ("held", "heldplay", "heldhold")])
A = "results/m2/error-anatomy/"
q = np.load(M + "m6-netstudy/test.npz")
print({k: (len(v), int((v < 0).sum()), len(np.unique(v[v >= 0]))) for k, v in S.items()})


def pair(a, b):
    """Positions of b in games that a also has: by replay id, and by real game; the difference is what a split by id cannot see."""
    x, y = S[a], S[b]
    x, ok = x[x >= 0], y >= 0
    by_id = ok & np.isin(y, x)
    by_real = ok & np.isin(real[np.maximum(y, 0)], real[x])
    by_round = ok & np.isin(rnd[np.maximum(y, 0)], rnd[x])
    ho = by_real & ~by_id
    return {"positions": len(y), "in games shared by id": int(by_id.sum()), "in games shared only through a second recording": int(ho.sum()), "those games": int(len(np.unique(real[y[ho]]))) if ho.any() else 0,
            "opponent of the same round is in the other set (not the same game)": int((by_round & ~by_real).sum())}, by_real, by_id


J = {"pairs of ids that are one game": int((np.bincount(real) == 2).sum()), "splits": {}}
SH = {}
for a, b in (("all training rows (test split by id)", "test rows"), ("run15 starts", "1,000 validation"), ("run15 starts", "766 (player B)"), ("run15 starts", "unused tall positions of the 279 games (holds the 622)"), ("run15 starts", "first acceptance"),
             ("run15 starts", "final acceptance"), ("run15 starts", "truth audit"), ("mix states of W45", "1,000 validation"), ("mix states of W45", "766 (player B)"), ("mix states of W45", "first acceptance"), ("mix states of W45", "final acceptance"), ("mix states of W45", "truth audit"),
             ("W5 fit (played)", "W5 test (played)"), ("1,000 validation", "766 (player B)"), ("first acceptance", "final acceptance"), ("1,000 validation", "first acceptance"), ("1,000 validation", "final acceptance")):
    J["splits"][f"{a} -> {b}"], x, y = pair(a, b)
    SH[a, b] = x, y
    print(a, "->", b, J["splits"][f"{a} -> {b}"])

# ------------------------------------------------ reliability classes: fit on the first acceptance set and the anatomy states, tested on the final set ------------------------------------------------
ab = torch.load(M + "m6/exact/ab-truth.pt", map_location="cpu", weights_only=False)
S["anatomy test states"] = numbers(ab[0].numpy(), ab[1].numpy(), ab[3].numpy())
S["reliability fit (first acceptance + anatomy)"] = np.concatenate([S["first acceptance"], S["anatomy test states"]])
num = {x: i for i, x in enumerate(T["ids"])}                    # m6_make_starts.py: the lines marked split = train. (Never match by the board alone: low boards are in up to 346 games.)
S["run9-11 starts"] = np.array([num[k] for k, e, _, ok in G.lines() if ok and e.get("split") == "train"])
for a, b in (("reliability fit (first acceptance + anatomy)", "final acceptance"), ("first acceptance", "anatomy test states"), ("run15 starts", "anatomy test states"), ("run9-11 starts", "1,000 validation"), ("run9-11 starts", "766 (player B)"), ("run9-11 starts", "first acceptance"),
             ("run9-11 starts", "final acceptance"), ("run9-11 starts", "truth audit")):
    J["splits"][f"{a} -> {b}"], x, y = pair(a, b)
    SH[a, b] = x, y
    print(a, "->", b, J["splits"][f"{a} -> {b}"])


# ------------------------------------------------ published numbers again ------------------------------------------------
def boot(x, y, g, stat, n=2000):
    """Standard error of stat(sum x, sum y) over whole groups g."""
    u, i = np.unique(g, return_inverse=True)
    X, Y = np.bincount(i, x), np.bincount(i, y)
    B = np.random.default_rng(1).multinomial(len(u), np.full(len(u), 1 / len(u)), n)
    return float(np.std(stat(B @ X, B @ Y)))


def lines(name, x, y, num, drop, stat=lambda a, b: a / b, scale=1.0, digits=4, opponents=None, parents=None):
    """The number on all positions and without the shared ones; standard errors over ids, real games and rounds."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    r = lambda k: [round(scale * float(stat(x[k].sum(), y[k].sum())), digits)] + [round(scale * boot(x[k], y[k], g[k], stat), digits) for g in (num, real[num], rnd[num])]      # noqa: E731
    J.setdefault("published numbers", {})[name] = {"columns": "value, standard error over replay ids, over real games, over rounds", "all": r(np.ones(len(x), bool)), "without shared games": r(~drop), "positions left out": int(drop.sum())}
    if opponents is not None:
        J["published numbers"][name]["also without opponents of the same round"] = r(~drop & ~opponents)
        J["published numbers"][name]["positions left out then"] = int((drop | opponents).sum())
    if parents is not None:
        J["published numbers"][name]["also without games in which run9-11 started"] = r(~drop & ~parents)
        J["published numbers"][name]["positions left when these are out"] = int((~drop & ~parents).sum())
    print(name, J["published numbers"][name])


opp = lambda a, b: np.isin(rnd[np.maximum(S[b], 0)], rnd[S[a][S[a] >= 0]]) & (S[b] >= 0)      # noqa: E731
import remix_test as RT
y = np.load(RT.O + "val.npz")
V = S["1,000 validation"]
assert len(np.unique(np.c_[V, y["game"]], axis=0)) == len(np.unique(V)) == len(np.unique(y["game"])), "the order of the 1,000 differs"
dV, oV, pV = SH["run15 starts", "1,000 validation"][0], opp("run15 starts", "1,000 validation"), SH["run9-11 starts", "1,000 validation"][0]
p7 = SH["run9-11 starts", "766 (player B)"][0]
W, W45 = (RT.shown("val", RT.VARIANTS[m])[0][:, 3:] for m in ("W", "W45"))
fit = lambda who: torch.load(M + f"m6/exact/fit-val-{who}.pt", map_location="cpu", weights_only=False)["wins"]      # noqa: E731
Y = {who: np.stack([fit(who)[n].numpy().astype(float) for n in (4, 5)], 1) for who in ("run15", "vote")}
err = lambda v, who: ((v - Y[who].mean(2)) ** 2 - Y[who].var(2, ddof=1) / Y[who].shape[2])      # noqa: E731
I = np.ones(1000)
for who in ("vote", "run15"):
    for nm, v in (("W45", W45), ("W", W)):
        e = err(v, who)
        for k, n in ((0, 4), (1, 5)):
            lines(f"rmse of the shown P_{n}, {nm}, against {who}", e[:, k], I, V, dV, lambda a, b: np.sqrt(np.maximum(a / b, 0)), opponents=oV, parents=pV)
for k, n in ((0, 4), (1, 5)):
    lines(f"W45 check (b): signed error P_{n}", (W45 - Y["run15"].mean(2))[:, k], I, V, dV)
lines("W45 check (b): mean abs error, W45 - W", (np.abs(W45 - Y["run15"].mean(2)) - np.abs(W - Y["run15"].mean(2))).mean(1), I, V, dV, digits=5)
base, L = np.load(M + "m6/rollout/w45-root.npy").T, np.load(M + "m6/rollout/lines-16ties.npz")["V"]
for m in (1, 2, 4, 6):
    lines(f"refined value, m = {m}: squared error, change %", err(L[m, 0].T, "run15").mean(1), err(base, "run15").mean(1), V, dV, lambda a, b: a / b - 1, 100, 1, oV, pV)

z1 = [np.load(M + f"m6/refine-player/P5-0{k}.npz") for k in range(4)]
i1 = np.concatenate([q["ix"] for q in z1])
d1 = np.concatenate([q["refined"].astype(float).mean(1) - q["base"].astype(float).mean(1) for q in z1])
assert sorted(i1.tolist()) == list(range(1000))
lines("player of the first test - run15, P_5 (1,000)", d1, I, V[i1], dV[i1], opponents=oV[i1], parents=pV[i1])
z2 = [np.load(M + f"m6/refine-player2/P5-new-0{k}.npz") for k in range(3)]
i2 = np.concatenate([q["ix"] for q in z2])
N7, d7, o7 = S["766 (player B)"][i2], SH["run15 starts", "766 (player B)"][0][i2], opp("run15 starts", "766 (player B)")[i2]
for arm in ("refined", "B"):
    lines(f"{arm} - run15, P_5 (766)", np.concatenate([q[arm].astype(float).mean(1) - q["base"].astype(float).mean(1) for q in z2]), np.ones(len(i2)), N7, d7, opponents=o7, parents=p7[i2])

# refined value on the 167 old positions, with the scoring of m6_refine_old.py
import acceptance_final as F
import acceptance_final_report as R
import m6_refine_old as O
Q = np.load(O.NPZ)
E0, EM, NN_, DD = [], {m: [] for m in (1, 2, 4, 6)}, [], []
for name, folder in O.SETS.items():
    r, h, w, b = O.records(folder)
    p_, u_ = O.undecided(name, r)
    k = Q[folder + " index"]
    if folder == "acceptance":
        ref = np.load(M + "acceptance/reference-first-set-20261223.npz")
        t, nz, lo, hi = ref["ref"][:, 3:], ref["se"][:, 3:] ** 2, ref["lo"][:, 3:], ref["hi"][:, 3:]
    else:
        F.D = os.path.abspath(M + folder)
        lo, hi = (x[:, 3:] for x in R.bounds(1250, True)[:2])
        g = np.load(M + "acceptance-final/play-run10f@64.5-bands12-g190.npz")
        n_ = np.maximum(g["games"], 1)[:, None]
        t = g["wins"][:, 3:] / n_
        nz = t * (1 - t) / np.maximum(n_ - 1, 1)
    c_ = lambda x: np.clip(x, lo[k], np.maximum(hi, lo)[k])      # noqa: E731
    e = lambda x: np.where(u_[k], (x - t[k]) ** 2 - nz[k], 0).sum(1)      # noqa: E731
    E0.append(e(p_[k][:, 3:]))
    for m in EM:
        EM[m].append(e(c_(Q[folder][m, 3:].T)))
    nm = "first acceptance" if folder == "acceptance" else "final acceptance"
    NN_.append(S[nm][k]); DD.append(SH["run15 starts", nm][0][k])
for m in EM:
    lines(f"refined value on the 167 old positions, m = {m}: squared error, change %", np.concatenate(EM[m]), np.concatenate(E0), np.concatenate(NN_), np.concatenate(DD), lambda a, b: a / b - 1, 100, 1)

# formal result of the final set (candidate avg-9-10-11)
s = np.load(M + "acceptance-final/states.npz")
lo, hi, _, _ = R.bounds(1250, False)
v = np.array([[float(x) for x in l.split("\t")[3:8]] for l in open(M + "acceptance-final/shown-states.tsv")])
play = [np.load(M + f"acceptance-final/play-{f}.npz") for f in ("v2@b16d5-bands0-g150", "v2@b16d5-bands12-g190", "run10f@64.5-bands12-g190")]
np_ = sum((g["games"] > 0).astype(int) for g in play)
L_ = lo.copy()
for g in play:
    for i in np.nonzero(g["games"])[0]:
        for c_ in range(5):
            L_[i, c_] = max(L_[i, c_], R.lower(g["wins"][i, c_], g["games"][i], .05 / np_[i]))
L_ = np.minimum(L_, np.maximum(hi, lo))
sys.argv = sys.argv[:1]
import acceptance_v3 as V3
F.D = V3.D
k = V3.judge(v, L_, lo, hi)
nF, dF = S["final acceptance"], SH["run9-11 starts", "final acceptance"][0]      # the net under test was the mean of run9, 10, 11
for nm, x in (("all five right or within .02", ((k != 1) & (k != 5)).all(1)), ("some value wrong", (k == 1).any(1)), ("all five proven right", (k == 0).all(1))):
    lines(f"final acceptance test, {nm} %", s["w"] * x, s["w"], nF, dF, lambda a, b: a / b, 100, 2)

# formal test v3: how its new games relate to each other and to the old ones (boards only)
import acceptance as A
D3 = M + "acceptance-v3/"
fresh = set(json.load(open(D3 + "fresh.json")))
z3 = G.build(D3 + "boards.jsonl")
ok = np.isin(z3["ids"], list(fresh))
J["v3"] = {"ids": len(z3["ids"]), "fresh ids": int(ok.sum()), "pairs of fresh ids that are one game": int((np.bincount(z3["real"][ok]) == 2).sum()), "real games": int(len(np.unique(z3["real"][ok]))), "rounds": int(len(np.unique(z3["round"][ok])))}
zb = G.build([G.SRC, D3 + "boards.jsonl"])                    # old and new games together: the strict rule instead of the counts of the overlap stage
old, new = np.isin(zb["ids"], T["ids"]), np.isin(zb["ids"], list(fresh))
every = np.isin(zb["ids"], z3["ids"])
a_, b_ = zb["pair"].T
cross = (old[a_] & new[b_]) | (old[b_] & new[a_])
J["v3"] |= {"new ids that are a second recording of an old game (all of them)": int(np.isin(zb["real"][every & ~old], zb["real"][old]).sum()), "of these still among the fresh ones": int(np.isin(zb["real"][new], zb["real"][old]).sum()),
            "fresh ids whose round is in the old data (the opponent's game)": int(np.isin(zb["round"][new], zb["round"][old]).sum()), "largest number of equal positions of a fresh and an old game": int(zb["equal_positions"][cross].max()) if cross.any() else 0,
            "largest equal part of the shorter recording": round(float((zb["equal_positions"] / zb["positions"][zb["pair"]].min(1))[cross].max()), 3) if cross.any() else 0.0}
b3 = np.fromfile(D3 + "states49.bin", np.uint8).reshape(-1, 49)
J["v3"]["states"], J["v3"]["states that are drawn twice (two recordings)"] = len(b3), int(len(b3) - len(np.unique(b3, axis=0)))
print("v3", J["v3"])
json.dump(J, open("results/duplicate-games-check-20261224.json", "w", newline="\n"), indent=1)
