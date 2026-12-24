"""T-spin suggestion audit: the app's decision search against the enumerated truth.
    analyze.py [app run name = app] [long run name]   -> ../results/tspin-suggestion-audit-20261224.json
Truth (truth.jsonl): per position and number of placements k the kinds of T-spin the visible pieces can make; exact for k <= 4, a beam
(lower bound) for k = 5, 6. Flags of a route: 1 a setup clears a line, 2 a T is a setup piece, 4 a setup is a tuck or spin.
"clean" = reachable without flags 1 and 2 (the app's own model: no line clear before the T-spin, no T as a setup piece).
App (app-*.jsonl): every publication of LatestDecisionAnalysisCoordinator with the time since Submit.
Kinds: 0 mini single, 1 mini double, 3 single, 4 double, 5 triple; "full" = 3, 4, 5."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "results", "m2", "tspin-audit")
NAME = sys.argv[1] if len(sys.argv) > 1 else "app"
LONG = sys.argv[2] if len(sys.argv) > 2 else None
ALL, CLEAN, PLAIN = 0xFF, 0x11, 0x01
TIMES = (100, 300, 1000)
RANK = {0: 1, 1: 2, 3: 3, 4: 4, 5: 5}  # what a player wants more
KIND = {0: "mini single", 1: "mini double", 3: "single", 4: "double", 5: "triple"}


def lines(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


pos = {p["i"]: p for p in json.load(open(os.path.join(D, "positions.json")))}
truth = {r["i"]: r for r in lines(os.path.join(D, "truth.jsonl"))}
root = {}
for l in open(os.path.join(D, "states.tsv")):
    f = l.rstrip("\n").split("\t")
    if len(f) > 5:
        root[int(f[0])] = dict(rows=[int(x) for x in f[1].split(",")], cur=int(f[2]), hold=int(f[3]), used=f[4] != "0", next=[int(x) for x in f[5].split(",")])


def load(name):
    out = {}
    for f in sorted(glob.glob(os.path.join(D, f"{name}-[0-9].jsonl"))):
        for r in lines(f):
            out[r["i"]] = r
    return out


app = load(NAME)
ids = [i for i in pos if i in truth and i in app]
print(len(pos), "positions,", len(truth), "with truth,", len(app), "with the app's search,", len(ids), "used")


# ---------------------------------------------------------------- truth
def kinds(i, k, filt=ALL):
    return [j for j, m in enumerate(truth[i]["res"].get(str(k), [0] * 6)) if m & filt]


def first_k(i, filt=ALL, only=None, upto=6):
    for k in range(1, upto + 1):
        ks = kinds(i, k, filt)
        if only is not None:
            ks = [j for j in ks if j in only]
        if ks:
            return k
    return 99


def best_kind(i, upto, filt=ALL):
    ks = [j for k in range(1, upto + 1) for j in kinds(i, k, filt)]
    return max(ks, key=RANK.get) if ks else None


def needs(i, k, bit):
    """True when every route of every kind at k carries the flag."""
    m = 0
    for x in truth[i]["res"].get(str(k), []):
        m |= x
    return m != 0 and not any(m >> c & 1 for c in range(8) if not c & bit)


T_CELLS = [[(1, 2), (0, 1), (1, 1), (2, 1)]]
for _ in range(3):
    T_CELLS.append([(y, 2 - x) for x, y in T_CELLS[-1]])


def example(i, k):
    """The route with the fewest flags among the kinds at k (the best kind on a tie) and what its T does."""
    ex = [(e["cost"], -RANK[int(key.split(":")[1])], key, e) for key, e in truth[i]["ex"].items() if int(key.split(":")[0]) == k]
    if not ex:
        return None
    _, _, key, e = min(ex)
    p, r, x, y, held, nlines, simple = e["steps"][-1]
    cells = [(x + dx, y + dy) for dx, dy in T_CELLS[r]]
    before = e["before"]
    cleared = [yy for yy in sorted({c[1] for c in cells}) if before[yy] | sum(1 << cx for cx, cy in cells if cy == yy) == 1023]
    setup_clears = any(s[5] for s in e["steps"][:-1])
    rows0 = root[i]["rows"]
    covered = None if setup_clears else any(cy in cleared and any(rows0[yy] >> cx & 1 for yy in range(cy + 1, 20)) for cx, cy in cells)
    garbage = None if setup_clears else any(bin(rows0[yy]).count("1") == 9 for yy in cleared)
    return dict(kind=int(key.split(":")[1]), steps=e["steps"], t_straight_drop=bool(simple), covered_in_root=covered, one_hole_row_in_root=garbage)


# ---------------------------------------------------------------- app
def at(i, t, run=None):
    """The last publication up to t ms: (shown plans, all plans held, the publication)."""
    r = (run or app)[i]
    pubs = [p for p in r["publications"] if p["t"] <= t]
    if not pubs:
        return [], [], None
    p = pubs[-1]
    plans = r["plans"]
    return [plans[k] for k in p["shown"]], [plans[k] for k in dict.fromkeys(p["held"] + p["first"])], p


def kind_of(plan):
    return (0 if plan["mini"] else 3) + plan["lines"] - 1


def first_time(i, test, run=None):
    r = (run or app)[i]
    for p in r["publications"]:
        if any(test(r["plans"][k]) for k in p["shown"]):
            return p["t"]
    return None


def share(mask, sel):
    n = int(sel.sum())
    return [round(100 * float(mask[sel].mean()), 1) if n else None, n]


I = np.array(ids)
group = np.array([pos[i]["group"] for i in ids])
minh = np.array([pos[i]["minh"] for i in ids])
held_ = np.array([pos[i]["after_hold"] for i in ids]) > 0
play = group == "play"
G = {"as in play (500)": play, "lowest column 6+ (the 300 extra and those of the 500)": minh >= 6, "0-5": minh < 6, "6-9": (minh >= 6) & (minh < 10), "10+": minh >= 10,
     "after HOLD": held_, "start of a piece": ~held_}
J = {"positions": len(ids), "run": NAME, "times_ms": TIMES, "note": "times are wall-clock on logical CPUs 16-31 (efficiency cores), one position at a time per process"}

# ---- 1. truth
k_all = np.array([first_k(i) for i in ids])
k_clean = np.array([first_k(i, CLEAN) for i in ids])
k_plain = np.array([first_k(i, PLAIN) for i in ids])
k_full = np.array([first_k(i, CLEAN, only=(3, 4, 5)) for i in ids])
k_tsd = np.array([first_k(i, CLEAN, only=(4, 5)) for i in ids])
first_t = np.array([truth[i]["firstT"] for i in ids])
t1 = {}
for g, sel in G.items():
    t = {"positions": int(sel.sum()), "T can be placed within 6 placements": share(first_t <= 6, sel)}
    for nm, kk in (("any route", k_all), ("clean (no setup clear, no T setup)", k_clean), ("plain (also no tuck or spin in the setup)", k_plain),
                   ("clean, a full T-spin (single / double / triple)", k_full), ("clean, double or triple", k_tsd)):
        t[nm + ": fewest placements 1 / 2 / 3 / 4 / 5-6 (beam) / none found, %"] = [share(kk == k, sel)[0] for k in (1, 2, 3, 4)] + [share((kk >= 5) & (kk <= 6), sel)[0], share(kk > 6, sel)[0]]
        t[nm + ": within 3, %"] = share(kk <= 3, sel)[0]
    t1[g] = t
J["1 truth"] = t1
feat = {}
for nm, sel in (("as in play (500)", play), ("lowest column 6+", minh >= 6)):
    f = {}
    for k in (1, 2, 3, 4):
        s = sel & (k_all == k)
        ex = [example(i, k) for i in I[s]]
        f[f"fewest = {k}"] = {
            "positions": int(s.sum()),
            "every route clears a line in the setup, %": share(np.array([needs(i, k, 1) for i in ids]), s)[0],
            "every route needs a tuck or spin in the setup, %": share(np.array([needs(i, k, 4) for i in ids]), s)[0],
            "every route uses a T as a setup piece, %": share(np.array([needs(i, k, 2) for i in ids]), s)[0],
            "kinds at this k, % of positions": {KIND[j]: round(100 * float(np.mean([j in kinds(i, k) for i in I[s]])), 1) if s.sum() else None for j in KIND},
            "T of the example is not a straight drop, %": round(100 * float(np.mean([not e["t_straight_drop"] for e in ex])), 1) if ex else None,
            "T fills a cell that was covered in the root board, %": round(100 * float(np.mean([bool(e["covered_in_root"]) for e in ex])), 1) if ex else None,
            "a cleared row had one hole in the root board, %": round(100 * float(np.mean([bool(e["one_hole_row_in_root"]) for e in ex])), 1) if ex else None,
        }
    feat[nm] = f
J["1b what the soonest T-spin needs"] = feat

# ---- 2. recall
def recall(kk, filt, label, only=None):
    out = {}
    for g, sel in G.items():
        rows = {}
        for k in (1, 2, 3, 4, "5-6"):
            s = sel & ((kk == k) if k != "5-6" else ((kk >= 5) & (kk <= 6)))
            row = {"positions": int(s.sum())}
            for t in TIMES:
                any_, soon, held_soon, kind_ok = [], [], [], []
                for i, ks in zip(I[s], kk[s]):
                    shown, holds, _ = at(i, t)
                    ok = (lambda p: only is None or kind_of(p) in only)
                    any_.append(any(ok(p) for p in shown))
                    soon.append(any(ok(p) and p["k"] <= ks for p in shown))
                    held_soon.append(any(ok(p) and p["k"] <= ks for p in holds))
                row[f"{t} ms: shown any / shown with k <= truth / held with k <= truth, %"] = [round(100 * float(np.mean(x)), 1) if len(x) else None for x in (any_, soon, held_soon)]
            rows[f"fewest = {k}"] = row
        s = sel & (kk <= 3)
        row = {"positions": int(s.sum())}
        for t in TIMES:
            v = [any((only is None or kind_of(p) in only) and p["k"] <= ks for p in at(i, t)[0]) for i, ks in zip(I[s], kk[s])]
            row[f"{t} ms: shown with k <= truth, %"] = round(100 * float(np.mean(v)), 1) if v else None
        rows["fewest <= 3"] = row
        out[g] = rows
    J[label] = out


recall(k_clean, CLEAN, "2a recall, truth = clean routes, any kind")
recall(k_all, ALL, "2b recall, truth = any route, any kind")
recall(k_full, CLEAN, "2c recall of full T-spins (single / double / triple), clean routes", only=(3, 4, 5))
recall(k_tsd, CLEAN, "2d recall of doubles and triples, clean routes", only=(4, 5))

# ---- first plan times
tm = {}
for k in (1, 2, 3, 4):
    s = k_clean == k
    v = [first_time(i, lambda p, k=k: p["k"] <= k) for i in I[s]]
    w = np.array([x for x in v if x is not None])
    tm[f"fewest = {k}"] = {"positions": int(s.sum()), "found within the run": len(w), "ms to the first shown plan with k <= truth: median, 90%": [round(float(np.median(w)), 0), round(float(np.quantile(w, .9)), 0)] if len(w) else None}
J["2e time to the first shown plan at the truth's k (clean)"] = tm
two = [next((p["t"] for p in app[i]["publications"] if p["twoPiece"]), None) for i in ids]
J["2f two-piece layer complete (seen at a publication) within the run, %"] = round(100 * float(np.mean([x is not None for x in two])), 1)
last = [app[i]["publications"][-1] if app[i]["publications"] else None for i in ids]
J["2g state of the last publication"] = {k: int(v) for k, v in zip(*np.unique([f"{p['state']}/{p['completeness']}" if p else "none" for p in last], return_counts=True))}

# ---- 3. what the UI hides (at 1000 ms)
hide = {"positions where the search holds a plan": 0, "holds a plan with fewer pieces than any shown": 0, "holds a kind better than any shown (same or fewer pieces)": 0,
        "holds a plan but shows none": 0, "plans held in all": 0, "of them with a T as a setup piece (never shown)": 0, "positions with more than 3 first moves held": 0}
for i in ids:
    shown, holds, p = at(i, 1000)
    if not holds:
        continue
    hide["positions where the search holds a plan"] += 1
    hide["plans held in all"] += len(holds)
    hide["of them with a T as a setup piece (never shown)"] += sum(h["tSetup"] for h in holds)
    hide["holds a plan but shows none"] += not shown
    hide["positions with more than 3 first moves held"] += len(p["first"]) > 3
    if shown:
        hide["holds a plan with fewer pieces than any shown"] += min(h["k"] for h in holds) < min(s["k"] for s in shown)
        hide["holds a kind better than any shown (same or fewer pieces)"] += any(RANK[kind_of(h)] > max(RANK[kind_of(s)] for s in shown) and h["k"] <= max(s["k"] for s in shown) for h in holds)
J["3 held but not shown, at 1000 ms"] = hide
order = {"positions with a shown plan": 0, "first shown is a mini while the search holds a full T-spin with the same or fewer pieces": 0,
         "first shown is a mini while a full T-spin exists (truth, clean) with the same or fewer pieces": 0,
         "first shown is below the best kind that exists (truth, clean) with the same or fewer pieces": 0,
         "first shown is not the plan with the fewest pieces among those held": 0,
         "only 1-piece plans are shown while the search holds a better kind within 3 pieces": 0,
         "a 1-piece T-spin exists and a better kind exists within 3 pieces (truth, clean)": 0, "of them: 1-piece is a mini, a full T-spin within 3": 0,
         "of them: the better kind is among the 3 shown": 0}
for i in ids:
    shown, holds, p = at(i, 1000)
    k1 = [j for j in kinds(i, 1, CLEAN)]
    b3 = best_kind(i, 3, CLEAN)
    if k1 and RANK[b3] > max(RANK[j] for j in k1):
        order["a 1-piece T-spin exists and a better kind exists within 3 pieces (truth, clean)"] += 1
        order["of them: 1-piece is a mini, a full T-spin within 3"] += max(k1, key=RANK.get) < 3 and b3 >= 3
        order["of them: the better kind is among the 3 shown"] += any(RANK[kind_of(s)] > max(RANK[j] for j in k1) for s in shown)
    if not shown:
        continue
    f = shown[0]
    order["positions with a shown plan"] += 1
    order["first shown is a mini while the search holds a full T-spin with the same or fewer pieces"] += f["mini"] and any(not h["mini"] and h["k"] <= f["k"] for h in holds)
    bk = best_kind(i, min(f["k"], 6), CLEAN)
    order["first shown is a mini while a full T-spin exists (truth, clean) with the same or fewer pieces"] += bool(f["mini"] and bk is not None and bk >= 3)
    order["first shown is below the best kind that exists (truth, clean) with the same or fewer pieces"] += bool(bk is not None and RANK[bk] > RANK[kind_of(f)])
    order["first shown is not the plan with the fewest pieces among those held"] += f["k"] > min(h["k"] for h in holds)
    order["only 1-piece plans are shown while the search holds a better kind within 3 pieces"] += all(s["k"] == 1 for s in shown) and any(
        h["k"] <= 3 and RANK[kind_of(h)] > max(RANK[kind_of(s)] for s in shown) for h in holds)
J["3c order of what is shown, at 1000 ms"] = order
shown_kind = {}
for t in TIMES:
    c = {}
    for i in ids:
        shown, _, _ = at(i, t)
        if shown:
            key = f"{KIND[kind_of(shown[0])]}, {shown[0]['k']} pieces"
            c[key] = c.get(key, 0) + 1
    shown_kind[f"{t} ms"] = dict(sorted(c.items(), key=lambda x: -x[1]))
J["3b the first plan shown: kind and pieces"] = shown_kind

# ---- 4. plans against the truth
ver = os.path.join(D, f"{NAME}-verify.jsonl")
if os.path.exists(ver):
    c, beyond = {}, []
    order = {r["i"]: r for r in lines(os.path.join(D, f"{NAME}-plans.jsonl"))}
    for r in lines(ver):
        for key, v in zip(order[r["i"]]["keys"], r["verdicts"]):
            head = v.split(";")[0] if v.startswith("ok") else v.split(":")[0] + ": " + v.split(": ", 1)[-1]
            c[v if v.startswith("ok") else head] = c.get(v if v.startswith("ok") else head, 0) + 1
            pl = app[r["i"]]["plans"][key]
            if v.startswith("ok") and pl["k"] <= truth[r["i"]]["exact"] and kind_of(pl) not in kinds(r["i"], pl["k"]) and "mini here" not in v and "full here" not in v:
                beyond.append([r["i"], pl["k"], kind_of(pl)])
    J["4 every plan the search held, replayed with the audit's rules"] = dict(sorted(c.items(), key=lambda x: -x[1]))
    J["4b legal plans within the exact depth that the truth does not have (must be empty)"] = beyond

# ---- 5. the misses with k <= 3
miss = []
for i, kc, ka in zip(ids, k_clean, k_all):
    if min(kc, ka) > 3:
        continue
    shown, holds, p = at(i, 1000)
    got = any(s["k"] <= kc for s in shown) if kc <= 3 else False
    got_any = any(s["k"] <= ka for s in shown)
    if got and got_any:
        continue
    miss.append(dict(i=i, minh=pos[i]["minh"], after_hold=pos[i]["after_hold"], k_any=int(ka), k_clean=int(kc), k_plain=int(first_k(i, PLAIN)),
                     kinds_at_k=[KIND[j] for j in kinds(i, int(min(ka, kc)))], shown=[[s["k"], KIND[kind_of(s)]] for s in shown], held=len(holds),
                     two_piece_done=bool(p and p["twoPiece"]), slices=p and p["slices"], states=p and p["states"], ordered=p and p["ordered"],
                     example=example(i, int(min(ka, kc)))))
J["5 misses at 1000 ms with truth k <= 3"] = {"count": len(miss), "by (any, clean) k": {f"{a}/{b}": int(n) for (a, b), n in zip(*np.unique([(m["k_any"], m["k_clean"]) for m in miss], axis=0, return_counts=True))} if miss else {}}
json.dump(miss, open(os.path.join(D, f"{NAME}-misses.json"), "w"), indent=0)
open(os.path.join(D, f"{NAME}-misses.txt"), "w").write(" ".join(str(m["i"]) for m in miss))

if LONG:
    long = load(LONG)
    c = {}
    for m in miss:
        if m["i"] not in long:
            continue
        kc, ka = m["k_clean"], m["k_any"]
        r = long[m["i"]]
        tt = first_time(m["i"], lambda p: p["k"] <= min(kc, 3) if kc <= 3 else False, long)
        if kc > 3:
            cause = "only with a setup line clear or a T setup (outside the search's model)"
        elif tt is None:
            cause = f"k = {kc}: not found in the long run either"
        else:
            cause = f"k = {kc}: found later ({'under 3 s' if tt < 3000 else '3 s or more'})"
        c[cause] = c.get(cause, 0) + 1
        m["long_ms"] = tt
    J["5b the same misses in the long run"] = c
    json.dump(miss, open(os.path.join(D, f"{NAME}-misses.json"), "w"), indent=0)

out = os.path.join(HERE, "..", "results", "tspin-suggestion-audit-20261224.json")
json.dump(J, open(out, "w", newline="\n"), indent=1)
for k, v in J.items():
    if k.startswith(("1 ", "2a", "2c")):
        for g in ("as in play (500)", "lowest column 6+ (the 300 extra and those of the 500)"):
            print(k, "|", g)
            for a, b in v[g].items():
                print("   ", a, b)
    elif not k.startswith(("1b", "2b", "2d")):
        print(k, json.dumps(v, ensure_ascii=False)[:1500])
