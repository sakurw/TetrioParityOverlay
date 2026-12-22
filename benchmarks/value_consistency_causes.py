"""Why the largest drifts happen: value_consistency_causes.py run [--ms 4000] | report [--json <file>]
Takes the 30 largest |d| of self-play (one per game) and the 30 largest rises of human moves (one per source game), values the position and every position
after the move again with a four times wider beam (96, 128 leaves) and with a long proof, and names one cause per case:
  proof      the search alone has less than half of the drift: a bound is found on one side of the move and not on the other
  width      the wider beam removes at least half of the drift of the search
  net        neither: the net values the two sides differently
and which side is wrong where the long bounds decide it."""
import json
import os
import subprocess
import sys

import numpy as np

import acceptance as A
import value_consistency as C
import value_consistency_report as R


def child(first, e_next, p):
    """The position after the move with p revealed; e_next: hex of the position after it with any piece."""
    s = np.frombuffer(bytes.fromhex(first), C.STATE).copy()
    c = np.frombuffer(bytes.fromhex(e_next), C.STATE).copy()
    c["w"][0, 5] = p
    c["tail"][0] = int(s["tail"][0]) & ~(1 << p) or 127
    return c.tobytes()


def cases():
    z = A.load()
    _, S = R.play(5, z)
    nxt = {(e["g"], e["t"]): e["s"] for e in R.lines("play-5.jsonl")}
    out = []
    for s in R.worst_list(S, 30):
        e = s["e"]
        kids = [child(e["s"], nxt[e["g"], e["t"] + 1], y["p"]) for y in e["after"]]
        out.append(dict(kind="play", e=e, n=s["n"], spin=s["spin"], d=s["d"], h=s["h"], reveal=s["noise"], kids=kids, id=f"game {e['g']} move {e['t']}"))
    _, H = R.human()
    P = np.fromfile(os.path.join(C.D, "pairs.bin"), C.PAIR)
    game = np.load(os.path.join(C.D, "pairs.npz"))["game"]
    used = set()
    for h in sorted(H, key=lambda h: -h["d"].max()):
        i = h["e"]["i"]
        if game[i] in used or not h["e"]["after"]:
            continue
        used.add(game[i])
        p, s = P[i], P[i]["s"]
        c = np.zeros(1, C.STATE)
        c["rows"], c["hold"], c["used"], c["bag"] = p["rows"], p["hold"], p["used"], int(s["bag"]) & ~(1 << int(s["w"][1])) or 127
        c["w"][0] = [*s["w"][1:], 0]
        j = int(h["d"].argmax())
        out.append(dict(kind="human", e=h["e"], n=j + 1, spin=int(h["e"]["kind"] > 0), d=float(h["d"][j]), h=h["h"], reveal=0.0, kids=[child(s.tobytes().hex(), c.tobytes().hex(), y["p"]) for y in h["e"]["after"]], id=f"pair {i}"))
        if len(used) == 30:
            break
    return out


def main():
    L = cases()
    data, f = os.path.join(C.D, "again.bin"), os.path.join(C.D, "again.jsonl")
    if sys.argv[1] == "run":
        ms = sys.argv[sys.argv.index("--ms") + 1] if "--ms" in sys.argv else "4000"
        if os.path.exists(f):
            os.remove(f)
        open(data, "wb").write(b"".join(bytes.fromhex(c["e"]["s"]) + b"".join(c["kids"]) for c in L))
        C.run("again", "again.bin", "again.jsonl", ms)
        return
    T = [json.loads(x) for x in open(f)]
    at, out = 0, []
    for c in L:
        s, kids = T[at], T[at + 1:at + 1 + len(c["kids"])]
        assert s["s"] == c["e"]["s"] and all(k["s"] == b.hex().upper() for k, b in zip(kids, c["kids"]))
        at += 1 + len(kids)
        n, k = c["n"], c["spin"]
        m = lambda q, src: float(R.after(np.array([y[q] for y in src]), n - 1, k).mean())            # noqa: E731
        search = m("r", c["e"]["after"]) - c["e"]["r"][n - 1]
        wide = m("wide", kids) - s["wide"][n - 1]
        cause = "proof" if abs(search) < abs(c["d"]) / 2 or search * c["d"] < 0 else "width" if abs(wide) < abs(search) / 2 or wide * search < 0 else "net"
        v, lo, hi = c["e"]["v"][n - 1], max(s["L"][n - 1], m("L", kids)), s["H"][n - 1]             # the move is one way to play, so its lower bound holds before it too
        ev, kl, kh = m("v", c["e"]["after"]), m("L", kids), m("H", kids)
        side = [t for t, x in (("before too low", v < lo - .005), ("before too high", v > hi + .005), ("after too low", ev < kl - .005), ("after too high", ev > kh + .005)) if x]
        out.append(dict(kind=c["kind"], id=c["id"], P=n, height=c["h"], before=round(v, 3), after_mean=round(ev, 3), drift=round(c["d"], 3), reveal=round(c["reveal"], 3), drift_search_alone=round(search, 3), drift_wide=round(wide, 3),
                        t_spin=k, cause=cause, proven=side, bounds_before=[round(lo, 3), round(hi, 3)], bounds_after=[round(kl, 3), round(kh, 3)], state=c["e"]["s"]))
    for kind in ("play", "human"):
        X = [o for o in out if o["kind"] == kind]
        print(kind, {q: sum(o["cause"] == q for o in X) for q in ("proof", "width", "net")}, "| proven side", {q: sum(q in o["proven"] for o in X) for q in ("before too low", "before too high", "after too low", "after too high")}, "| undecided", sum(not o["proven"] for o in X))
        for o in X:
            print("  ", {q: v for q, v in o.items() if q not in ("kind", "state")})
    if "--json" in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)


if __name__ == "__main__":
    main()
