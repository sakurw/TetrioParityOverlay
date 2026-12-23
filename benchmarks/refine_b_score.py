"""Scores the refiner variants of results/refiner-b-rule-20261224.json (committed before this script read any result). CPU, numpy only.
Input: results/m2/refiner-b/P5.npz, P2.npz, P3.npz, time.npz (m6_refine_b.py on the rented L4), results/m2/m6/refine-player2 (positions, B's games), results/m2/truth-audit/audit.npz.
    refine_b_score.py            -> results/refiner-b-20261224.json
Everything follows the rule file; where the rule left a detail open, the choice is written in NOTES and in the document."""
import itertools
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "3")
import glob

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
D, P2D = "results/m2/refiner-b/", "results/m2/m6/refine-player2/"
REF_MS = {1: 57.0, 2: 96.0, 4: 182.0}                              # refiner of this PC, P_4 and P_5, docs/REFINER_ENGINE_20261223.md
NOTES = ["settled lines (value <= .02 or >= .98) keep their value in every variant, as in the engine; the test uses the installed mix value",
         "B-map: the (a, b) of the answer's depth are applied to every line end with 4 or 5 T-spins left, also to one that settled earlier",
         "K = 2 takes its second move from the same 128-leaf list as K = 3",
         "second move: the node's alternative replaces the move of run15 for the odd lines when its even-line mean at depth 3 is higher; with the second move the value always comes from the odd lines",
         "adaptive time: 8-line time, and where 32 lines are used: time of 8 lines to m = 2 plus the 32-line time after m = 1",
         "a position without any move keeps the root value"]
LG = lambda x: np.log(np.clip(x, 1e-3, 1 - 1e-3) / (1 - np.clip(x, 1e-3, 1 - 1e-3)))  # noqa: E731
SG = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def boot_se(x, g, B=2000, seed=0):
    u, inv = np.unique(g, return_inverse=True)
    s, c = np.bincount(inv, x), np.bincount(inv)
    i = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    return float(np.std(s[i].sum(1) / c[i].sum(1)))


class Raw:
    def __init__(self, path):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        self.N = len(self.z["p0"])
        self._lv = {}

    def cands(self, K):
        z = self.z
        v = z["valid"].copy()
        if K == 1:
            v[:, 1:] = False
        elif K == 2:
            lead = np.nanmax(np.where(v, np.nan_to_num(z["v128"], nan=-1.0), -1.0), 1)
            v[:, 1] &= lead - np.nan_to_num(z["v128"][:, 1], nan=-9) <= .10
            v[:, 2] = False
        return v

    def m1(self, ab):
        """[N, 3] mean over the possible pieces of the value after the candidate; nan where there is no candidate."""
        z = self.z
        p = z["P1"].astype(np.float64)
        if ab is not None:
            p = np.where((z["N1"] == 4) | (z["N1"] == 5), SG(ab[0] + ab[1] * LG(p)), p)
        return np.nanmean(np.where(z["have"][:, None, :], p, np.nan), 2)

    def lines(self, m):
        """Values and T-spins left at depth m for [main / alt, N, 3, 32], settled lines frozen; mask of lines whose alt path exists (and the node was not settled)."""
        if m in self._lv:
            return self._lv[m]
        z = self.z
        n = np.arange(self.N)[:, None, None]
        k = np.arange(3)[None, :, None]
        c = z["piece1"].astype(int)[:, None, :]
        v1, n1 = z["P1"][n, k, c].astype(np.float64), z["N1"][n, k, c].astype(int)
        v1 = np.where(z["fin"][:, :, None], 1.0, v1)
        n1 = np.where(z["fin"][:, :, None], -1, n1)
        cur, need = np.stack([v1, v1]), np.stack([n1, n1])
        frozen = (cur <= .02) | (cur >= .98)
        altok = np.broadcast_to(z["A1"][n, k, c], v1.shape) & ~frozen[0]
        for d in range(2, m + 1):
            nv, nn = z["PL"][..., d - 2].astype(np.float64), z["NL"][..., d - 2].astype(int)
            up = ~frozen & ~np.isnan(nv)
            cur, need = np.where(up, nv, cur), np.where(up, nn, need)
            frozen |= (cur <= .02) | (cur >= .98)
        self._lv[m] = (cur, need, altok)
        return self._lv[m]

    def answer(self, K, choice, second, ab, L, m):
        """ab: None or {depth: (a, b)}. Returns the answer [N] and the number of candidates [N]."""
        if L == "adaptive":
            a8, nc = self.answer(K, choice, second, ab, 8, m)
            a32, _ = self.answer(K, choice, second, ab, 32, m)
            return np.where(self.adaptive(K), a32, a8), nc
        z, C = self.z, self.cands(K)
        nc = C.sum(1)
        coef = None if ab is None else ab[m]
        if m == 1:
            v = np.where(C, self.m1(coef), -np.inf)
            ans = v.max(1)
            return np.where(z["ok0"] & (nc > 0), ans, z["p0"]), nc
        mp = (lambda p, nd: p) if coef is None else (lambda p, nd: np.where((nd == 4) | (nd == 5), SG(coef[0] + coef[1] * LG(p)), p))
        v2, n2, _ = self.lines(2)
        vm, nm, altok = self.lines(m)
        c2 = None if ab is None else ab[2]
        V2 = v2[0] if c2 is None else np.where((n2[0] == 4) | (n2[0] == 5), SG(c2[0] + c2[1] * LG(v2[0])), v2[0])
        Vm = mp(vm[0], nm[0])
        ev, od = np.arange(0, L, 2), np.arange(1, L, 2)
        if second and m >= 3:
            v3, n3, _ = self.lines(3)
            c3 = None if ab is None else ab[3]
            M3 = [v3[w] if c3 is None else np.where((n3[w] == 4) | (n3[w] == 5), SG(c3[0] + c3[1] * LG(v3[w])), v3[w]) for w in (0, 1)]
            Va = mp(vm[1], nm[1])
            p1 = z["piece1"].astype(int)
            use = np.zeros(Vm.shape, bool)
            for c in range(7):
                at = (p1 == c)[:, None, :] & altok                  # lines through node c that have an alternative
                e, o = at[:, :, ev], at[:, :, od]
                okn = (e.sum(2) >= 2) & (o.sum(2) >= 2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ma = np.where(e, M3[0][:, :, ev], 0).sum(2) / e.sum(2)
                    mb = np.where(e, M3[1][:, :, ev], 0).sum(2) / e.sum(2)
                use |= at & (okn & (mb > ma + 1e-9))[:, :, None]
            Vm = np.where(use, Va, Vm)
        if choice == "all" and not (second and m >= 3):
            sel, val = V2[:, :, :L].mean(2), Vm[:, :, :L].mean(2)
        else:
            sel = V2[:, :, ev].mean(2) if K > 1 else V2[:, :, :L].mean(2)
            val = Vm[:, :, od].mean(2) if (K > 1 or (second and m >= 3)) else Vm[:, :, :L].mean(2)
        sel = np.where(C, sel, -np.inf)
        pick = np.where(sel.max(1) > sel[:, 0] + 1e-9, sel.argmax(1), 0)
        ans = val[np.arange(self.N), pick]
        return np.where(z["ok0"] & (nc > 0), ans, z["p0"]), nc

    def adaptive(self, K):
        C = self.cands(K)
        v2 = self.lines(2)[0][0]
        e = np.where(C, v2[:, :, 0:8:2].mean(2), -np.inf)
        s = np.sort(e, 1)
        return (C.sum(1) > 1) & (s[:, -1] - s[:, -2] < .04)


def fit_map(R, T, sel, m):
    """(a, b) of logit p' = a + b logit p for line ends with 4 or 5 T-spins left, K = 1, on the positions `sel`; ridge 3 on b towards 1."""
    if m == 1:
        z = R.z
        p, nd, ok = z["P1"][:, 0].astype(np.float64), z["N1"][:, 0], z["have"] & z["valid"][:, :1]
        y = np.broadcast_to(T[:, None], p.shape)
        w = np.broadcast_to(1 / np.maximum(z["have"].sum(1), 1)[:, None], p.shape)
    else:
        v, n, _ = R.lines(m)
        p, nd, ok = v[0][:, 0], n[0][:, 0], np.broadcast_to(R.z["valid"][:, :1], v[0][:, 0].shape)
        y, w = np.broadcast_to(T[:, None], p.shape), np.full(p.shape, 1 / p.shape[1])
    k = ok & ((nd == 4) | (nd == 5)) & sel[:, None]
    x, y, w = LG(p[k]), y[k], w[k]
    A = np.c_[np.ones(len(x)), x]
    co, pr = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    Pn = np.diag([0.0, 3.0])
    for _ in range(40):
        q = SG(A @ co)
        co = co + np.linalg.solve((A * (w * q * (1 - q) + 1e-9)[:, None]).T @ A + Pn, A.T @ (w * (y - q)) - Pn @ (co - pr))
    return [float(co[0]), float(co[1])]


def main():
    rule = json.load(open("results/refiner-b-rule-20261224.json", encoding="utf-8"))
    G5, G2, G3 = Raw(D + "P5.npz"), Raw(D + "P2.npz"), Raw(D + "P3.npz")
    P = np.load(P2D + "positions.npz")
    game = P["game"]
    T = np.full(len(game), np.nan)
    for f in sorted(glob.glob(P2D + "P5-new-*.npz")):
        z = np.load(f)
        T[z["ix"]] = z["B"].mean(1)
    assert not np.isnan(T).any() and G5.N == len(T) == 766
    u = np.unique(game)
    perm = np.random.default_rng(20261224).permutation(u)
    choose = np.isin(game, perm[:(len(u) + 1) // 2])
    noise = T * (1 - T) / 15
    A = np.load("results/m2/truth-audit/audit.npz")
    B_ = np.load(os.path.join("results", "m2", "colab", "refiner_b_data.npz")) if os.path.exists("results/m2/colab/refiner_b_data.npz") else None
    ix2 = np.nonzero((A["hi"][:, 1] - A["lo"][:, 1] <= 1e-4) & A["mid"][:, 1])[0]
    ix3 = np.nonzero((A["hi"][:, 2] - A["lo"][:, 2] <= 1e-4) & A["mid"][:, 2])[0]
    assert len(ix2) == G2.N and len(ix3) == G3.N
    E2, E3, cl2, cl3 = (A["lo"][ix2, 1] + A["hi"][ix2, 1]) / 2, (A["lo"][ix3, 2] + A["hi"][ix3, 2]) / 2, A["cluster"][ix2], A["cluster"][ix3]
    J = {"rule sha256": __import__("hashlib").sha256(open("results/refiner-b-rule-20261224.json", "rb").read()).hexdigest(), "notes": NOTES,
         "positions": {"all": 766, "choose": int(choose.sum()), "confirm": int((~choose).sum()), "games choose / confirm": [int(len(np.unique(game[choose]))), int(len(np.unique(game[~choose])))]},
         "B win share: all, choose, confirm": [round(float(T.mean()), 4), round(float(T[choose].mean()), 4), round(float(T[~choose].mean()), 4)],
         "root value of the L4 against the value stored with the positions (this PC): mean abs, max": [round(float(np.abs(G5.z["p0"] - P["shown"]).mean()), 5), round(float(np.abs(G5.z["p0"] - P["shown"]).max()), 4)],
         "candidates per position (K = 3): share with 1, 2, 3": [round(float((G5.cands(3).sum(1) == k).mean()), 3) for k in (1, 2, 3)]}
    # ---------------- value map, fitted on the CHOOSE half ----------------
    ab = {m: fit_map(G5, T, choose, m) for m in (1, 2, 3, 4)}
    J["B-map (a, b) per depth, CHOOSE half"] = {str(m): [round(x, 4) for x in v] for m, v in ab.items()}
    # ---------------- time ----------------
    tz = np.load(D + "time.npz")
    cfg, sec, tp = tz["cfgs"], tz["seconds"][:, :int(tz["done"])], tz["positions"][:int(tz["done"])]
    med = {(int(K), bool(s), int(L)): np.nanmedian(sec[i], 0) for i, (K, s, L) in enumerate(cfg)}                   # seconds until m = 0..4
    scale = float(np.mean([REF_MS[m] / (1000 * med[1, False, 16][m]) for m in (1, 2, 4)]))
    J["time"] = {"positions": int(len(tp)), "gpu": str(tz["gpu"]) if "gpu" in tz.files else "L4", "L4 ms of the baseline until m = 0..4": [round(1000 * float(x), 1) for x in med[1, False, 16]], "scale to this PC": round(scale, 3),
                 "searches per position (median), by structure": {f"K {K}, second {int(s)}, lines {L}": float(np.median(tz["searches"][i, :len(tp)])) for i, (K, s, L) in enumerate(cfg)}}

    def ms(K, second, L, m):
        s = bool(second and m >= 3)
        if L != "adaptive":
            return 1000 * scale * float(med[K, s, L][m])
        i8, i32 = [next(i for i, c in enumerate(cfg) if tuple(c) == (K, int(s), LL)) for LL in (8, 32)]
        ad = G5.adaptive(K)[tp]
        t = np.where(ad, sec[i8][:, min(m, 2)] + sec[i32][:, m] - sec[i32][:, 1], sec[i8][:, m]) if m >= 2 else sec[i8][:, m]
        return 1000 * scale * float(np.nanmedian(t))

    # ---------------- all answers ----------------
    V = []
    for K, choice, second, bm, L, m in itertools.product((1, 2, 3), ("split", "all"), (False, True), (False, True), (8, 16, 32, "adaptive"), (1, 2, 3, 4)):
        if (K == 1 and choice == "all") or (second and m < 3) or (m == 1 and (L != 16 or choice == "all")) or (second and choice == "all") or (L == "adaptive" and K == 1):
            continue
        V.append(dict(K=K, choice=choice, second=second, bmap=bm, L=L, m=m))
    base = lambda m: dict(K=1, choice="split", second=False, bmap=False, L=16, m=m)  # noqa: E731
    cache2 = {}

    def exact2(v):
        key = (v["K"], v["choice"], v["second"], v["L"], v["m"])
        if key not in cache2:
            cache2[key] = G2.answer(v["K"], v["choice"], v["second"], None, v["L"], v["m"])[0]
        return cache2[key]

    for v in V:
        v["ans"] = G5.answer(v["K"], v["choice"], v["second"], ab if v["bmap"] else None, v["L"], v["m"])[0]
        v["ms"] = ms(v["K"], v["second"], v["L"], v["m"])
        v["sq"] = (v["ans"] - T) ** 2 - noise
        v["e2"] = exact2(v) - E2
    J["answers"] = len(V)
    name = lambda v: f"K {v['K']}, {v['choice']}, second {'yes' if v['second'] else 'no'}, {'B-map' if v['bmap'] else 'W45'}, lines {v['L']}, m {v['m']}"  # noqa: E731
    find = lambda d: next(v for v in V if all(v[k] == d[k] for k in d))  # noqa: E731
    bases = {m: find(base(m)) for m in (1, 2, 3, 4)}
    J["baseline"] = {str(m): {"scaled ms": round(b["ms"], 1), "rmse all": round(float(np.sqrt(max(b["sq"].mean(), 0))), 4), "signed all": round(float((b["ans"] - T).mean()), 4)} for m, b in bases.items()}
    band = (bases[2]["ans"] >= .3) & (bases[2]["ans"] <= .7)

    def row(v, sel, b):
        d = v["sq"][sel] - b["sq"][sel]
        e = v["ans"][sel] - T[sel]
        k = sel & band
        return {"answer": name(v), "scaled ms": round(v["ms"], 1), "squared error": round(float(v["sq"][sel].mean()), 5), "rmse": round(float(np.sqrt(max(v["sq"][sel].mean(), 0))), 4),
                "change to the baseline %": round(100 * float(d.mean() / b["sq"][sel].mean()), 1), "se %": round(100 * boot_se(d, game[sel]) / float(b["sq"][sel].mean()), 1), "difference / se": round(float(d.mean() / max(boot_se(d, game[sel]), 1e-12)), 2),
                "signed against B": round(float(e.mean()), 4), "signed se": round(boot_se(e, game[sel]), 4), "more than .10 above B: share (baseline)": [round(float((e > .10).mean()), 3), round(float((b["ans"][sel] - T[sel] > .10).mean()), 3)],
                "band .3-.7: positions, rmse, baseline rmse, signed": [int(k.sum()), round(float(np.sqrt(max(v["sq"][k].mean(), 0))), 4), round(float(np.sqrt(max(b["sq"][k].mean(), 0))), 4), round(float((v["ans"][k] - T[k]).mean()), 4)],
                "exact P_2: signed, abs, baseline abs, abs difference se": [round(float(v["e2"].mean()), 4), round(float(np.abs(v["e2"]).mean()), 4), round(float(np.abs(b["e2"]).mean()), 4), round(boot_se(np.abs(v["e2"]) - np.abs(b["e2"]), cl2), 4)],
                "exact P_3: signed, abs": [round(float((G3.answer(v["K"], v["choice"], v["second"], None, v["L"], v["m"])[0] - E3).mean()), 4), round(float(np.abs(G3.answer(v["K"], v["choice"], v["second"], None, v["L"], v["m"])[0] - E3).mean()), 4)]}

    R = {}
    for cls in (100, 200, 400):
        inb = [m for m, b in bases.items() if b["ms"] <= cls]
        if not inb:
            R[str(cls)] = {"baseline": None, "note": "no baseline answer fits"}
            continue
        b = bases[max(inb)]
        fit = [v for v in V if v["ms"] <= cls]
        el = []
        for v in fit:
            s_ = float((v["ans"][choose] - T[choose]).mean())
            a2, ab2 = np.abs(v["e2"]), np.abs(b["e2"])
            ok = s_ <= .010 and abs(float(v["e2"].mean())) <= .020 and float((a2 - ab2).mean()) <= boot_se(a2 - ab2, cl2, 500)
            v["eligible", cls] = ok
            if ok:
                el.append(v)
        out = {"baseline": row(b, choose, b), "answers that fit": len(fit), "eligible": len(el)}
        if el:
            best = min(el, key=lambda v: v["sq"][choose].mean())
            near = [v for v in el if (v["sq"][choose] - best["sq"][choose]).mean() <= boot_se(v["sq"][choose] - best["sq"][choose], game[choose], 500)]
            pick = min(near, key=lambda v: v["ms"])
            out |= {"lowest squared error (CHOOSE)": row(best, choose, b), "within 1 se of it": len(near), "chosen (CHOOSE)": row(pick, choose, b)}
            c = row(pick, ~choose, b)
            cb = row(b, ~choose, b)
            passes = c["difference / se"] < -2 and c["signed against B"] <= .010 and abs(c["exact P_2: signed, abs, baseline abs, abs difference se"][0]) <= .020 and \
                c["exact P_2: signed, abs, baseline abs, abs difference se"][1] - c["exact P_2: signed, abs, baseline abs, abs difference se"][2] <= c["exact P_2: signed, abs, baseline abs, abs difference se"][3]
            out |= {"CONFIRM: baseline": cb, "CONFIRM: chosen": c, "better": bool(passes), "weak": bool(passes and c["difference / se"] > -2.5)}
            # the ten best eligible answers of the class on the CHOOSE half, and the reference with the 'all' choice
            out["ten best eligible (CHOOSE)"] = [{k: r[k] for k in ("answer", "scaled ms", "rmse", "change to the baseline %", "se %", "signed against B")} for r in (row(v, choose, b) for v in sorted(el, key=lambda v: v["sq"][choose].mean())[:10])]
            twin = [v for v in V if v["choice"] == "all" and all(v[k] == pick[k] for k in ("K", "second", "bmap", "L", "m"))]
            if twin:
                out["the same with the 'all' choice (CHOOSE)"] = row(twin[0], choose, b)
        out["not eligible: by signed error, by exact P_2"] = [sum(1 for v in fit if float((v["ans"][choose] - T[choose]).mean()) > .010), sum(1 for v in fit if abs(float(v["e2"].mean())) > .020)]
        R[str(cls)] = out
    J["classes"] = R
    # ---------------- what each factor does (CHOOSE half, m = 2 and 4, 16 lines, changes to the baseline of the same depth) ----------------
    F = {}
    for m in (1, 2, 3, 4):
        b = bases[m]
        for lab, d in (("K 2", dict(K=2, choice="split", second=False, bmap=False, L=16, m=m)), ("K 3", dict(K=3, choice="split", second=False, bmap=False, L=16, m=m)), ("K 3, all lines choose and value", dict(K=3, choice="all", second=False, bmap=False, L=16, m=m)),
                       ("B-map", dict(K=1, choice="split", second=False, bmap=True, L=16, m=m)), ("K 3 + B-map", dict(K=3, choice="split", second=False, bmap=True, L=16, m=m)), ("second move", dict(K=1, choice="split", second=True, bmap=False, L=16, m=m)),
                       ("K 3 + second + B-map, 32 lines", dict(K=3, choice="split", second=True, bmap=True, L=32, m=m)), ("K 3 + B-map, 32 lines", dict(K=3, choice="split", second=False, bmap=True, L=32, m=m)),
                       ("K 3 + B-map, adaptive", dict(K=3, choice="split", second=False, bmap=True, L="adaptive", m=m)), ("K 1, 32 lines", dict(K=1, choice="split", second=False, bmap=False, L=32, m=m)), ("K 1, 8 lines", dict(K=1, choice="split", second=False, bmap=False, L=8, m=m))):
            try:
                v = find(d)
            except StopIteration:
                continue
            for hn, sel in (("choose", choose), ("confirm", ~choose)):
                r = row(v, sel, b)
                F.setdefault(f"m {m}", {}).setdefault(lab, {})[hn] = {k: r[k] for k in ("scaled ms", "rmse", "change to the baseline %", "se %", "signed against B", "exact P_2: signed, abs, baseline abs, abs difference se")}
    J["factors (16 lines unless said; change to the baseline of the same depth)"] = F
    J["baseline by depth and half"] = {f"m {m}": {hn: {k: r[k] for k in ("scaled ms", "rmse", "signed against B", "band .3-.7: positions, rmse, baseline rmse, signed", "exact P_2: signed, abs, baseline abs, abs difference se", "exact P_3: signed, abs")}
                                                  for hn, sel in (("choose", choose), ("confirm", ~choose)) for r in [row(bases[m], sel, bases[m])]} for m in (1, 2, 3, 4)}
    J["adaptive: share of positions with 32 lines (K 3)"] = round(float(G5.adaptive(3).mean()), 3)
    json.dump(J, open("results/refiner-b-20261224.json", "w", newline="\n"), indent=1, default=float)
    print(json.dumps({k: v for k, v in J.items() if k not in ("factors (16 lines unless said; change to the baseline of the same depth)",)}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
