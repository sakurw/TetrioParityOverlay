"""Full decision states (board + current + hold + next queue + bag remainder) from TETR.IO replays.

Usage:
  python -I replay_full_state.py <replay-dir> <locks.jsonl> <summary.json> <boards_full.jsonl>
                                 [--boards boards.jsonl]

  locks/summary for all replays (anonymized tags, with engine hold/next):
    node tools/replay-extract/extract.mjs <replay-dir> locks_full.jsonl locks_full_summary.json anon

Inputs
  replay-dir     .ttrm files (JSON; parsed only). Used for the bag seed and the hold key events.
  locks.jsonl    output of tools/replay-extract/extract.mjs (board after every lock, placed piece).
                 Round tags may be raw or anonymized ("anon" mode); raw tags are hashed here.
                 If the lines carry "hold"/"next" (engine state right after the lock), they are
                 compared with the reconstruction (engine_check in the printed stats).
  summary.json   same tool; rounds listed as mismatched/errors are skipped (as in export_tspin_boards.py).
  --boards       benchmarks/results/m2/boards.jsonl; adds "bid"/"split" to the state that starts from
                 that post-T-spin board and checks that the rows are identical.

How the state is reconstructed
  queue  TETR.IO 7-bag: Lehmer LCG (x = 16807 * x mod 2^31-1, seed from options.seed), each bag is
         a Fisher-Yates shuffle of "zlosijt". Reproduced here and verified against the placed pieces.
  hold   Viterbi over (pieces drawn, hold piece): every placed piece must be either the current
         piece, the hold piece, or (first hold) the next piece. Where both are possible the hold
         key events of that piece's frame window decide. A round is "verified" only if the whole
         placed sequence is explained by the seeded queue. hold_used is not identifiable from the
         pieces when hold == cur (same state either way); there the key events alone decide.

One output line per placed piece (state at spawn, before the player acts):
  id        sha256("<file>#<round>#<gameid>")[:12]  (no file name / user name is written)
  i, f      piece index in the round, engine frame of its lock
  rows      board before the piece (bottom-up 10-bit row masks, same as boards.jsonl)
  cur       spawned piece           hold      hold piece or null
  next      next 5 pieces           bag_rem   pieces of the current 7-bag not yet drawn (after cur), sorted
  bag_pos   index of cur in its bag (0..6); bag_rem has 6 - bag_pos pieces
  hold_used whether hold was used for this piece
  placed    piece actually locked   hold_after hold piece after the lock
  spin, lines, gIn  result of the lock (from locks.jsonl)
  bid, split        boards.jsonl id whose board equals rows (null if none)
"""
import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter

MOD = 2147483647
BAG = "zlosijt"
NEXT = 5


class Queue:
    """TETR.IO 7-bag piece sequence for a seed."""

    def __init__(self, seed):
        self.v = seed % MOD
        if self.v <= 0:
            self.v += MOD - 1
        self.seq = []

    def _float(self):
        self.v = (16807 * self.v) % MOD
        return (self.v - 1) / (MOD - 1)

    def ensure(self, n):
        while len(self.seq) < n:
            a = list(BAG)
            for i in range(len(a) - 1, 0, -1):
                r = int(self._float() * (i + 1))
                a[i], a[r] = a[r], a[i]
            self.seq.extend(a)
        return self.seq


def anon(tag):
    if re.fullmatch(r"[0-9a-f]{12}", tag):
        return tag
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()[:12]


def infer_holds(q, placed, evidence):
    """Returns (list of (idx, hold_before, used) per piece, key disagreements, locally ambiguous steps) or None."""
    states = {(0, None): 0}
    back = []
    for i, p in enumerate(placed):
        new, bp = {}, {}
        for (idx, hold), cost in states.items():
            cur = q[idx]
            opts = []
            if cur == p:
                opts.append(((idx + 1, hold), False))
            if hold is None:
                if q[idx + 1] == p:
                    opts.append(((idx + 2, cur), True))
            elif hold == p:
                opts.append(((idx + 1, cur), True))
            for st, used in opts:
                c = cost + (used != evidence[i])
                if st not in new or c < new[st]:
                    new[st] = c
                    bp[st] = ((idx, hold), used, len(opts) > 1)
        if not new:
            return None
        back.append(bp)
        states = new
    st = min(states, key=lambda s: states[s])
    disagree = states[st]
    path, ambiguous = [], 0
    for i in range(len(placed) - 1, -1, -1):
        prev, used, amb = back[i][st]
        ambiguous += amb
        path.append((prev[0], prev[1], used))
        st = prev
    path.reverse()
    return path, disagree, ambiguous


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("replay_dir")
    ap.add_argument("locks")
    ap.add_argument("summary")
    ap.add_argument("out")
    ap.add_argument("--boards")
    a = ap.parse_args()

    summary = json.load(open(a.summary, encoding="utf-8"))
    bad = {anon(m["tag"]) for m in summary["mismatched"]} | {anon(e["tag"]) for e in summary["errors"]}
    rounds = {}
    for line in open(a.locks, encoding="utf-8"):
        e = json.loads(line)
        r = anon(e["r"])
        if r not in bad:
            rounds.setdefault(r, []).append(e)

    # boards.jsonl ids: per round, the post-T-spin locks selected by export_tspin_boards.py, in order
    bids = {}
    if a.boards:
        boards = [json.loads(x) for x in open(a.boards, encoding="utf-8")]
        per = {}
        for b in boards:
            per.setdefault(anon(b["r"]), []).append(b)
        for tag, bs in per.items():
            locks = rounds.get(tag, [])
            sel = [i for i, e in enumerate(locks)
                   if e["mino"] == "t" and e["spin"] in ("normal", "mini") and e["lines"] > 0
                   and len(locks[i + 1:i + 8]) == 7 and len(e["rows"]) <= 30]
            if len(sel) == len(bs) and all(locks[i]["rows"] == b["rows"] for i, b in zip(sel, bs)):
                for i, b in zip(sel, bs):
                    bids[(tag, i + 1)] = b

    # seeds and hold key frames from the replay files
    meta = {}
    files = sorted(f for f in os.listdir(a.replay_dir) if f.endswith(".ttrm"))
    for f in files:
        data = json.load(open(os.path.join(a.replay_dir, f), encoding="utf-8"))
        for ri, rnd in enumerate(data["replay"]["rounds"]):
            for p in rnd:
                rep = p.get("replay")
                if not rep:
                    continue
                o = rep["options"]
                tag = anon("%s#%d#%s" % (f, ri, o["gameid"]))
                if tag in rounds:
                    meta[tag] = (o["seed"], o.get("bagtype") or "7-bag",
                                 [ev["frame"] for ev in rep["events"]
                                  if ev["type"] == "keydown" and ev["data"].get("key") == "hold"])

    st = Counter()
    eng = Counter()
    out = open(a.out, "w", encoding="utf-8")
    for tag, locks in rounds.items():
        st["rounds"] += 1
        m = meta.get(tag)
        if m is None:
            st["rounds_no_replay_file"] += 1
            continue
        seed, bagtype, hold_frames = m
        if bagtype != "7-bag":
            st["rounds_other_bagtype"] += 1
            continue
        placed = [e["mino"] for e in locks]
        if [e["i"] for e in locks] != list(range(len(locks))):
            st["rounds_bad_index"] += 1
            continue
        q = Queue(seed).ensure(len(placed) + NEXT + 16)
        evidence, lo, k = [], -1, 0
        for e in locks:
            hit = False
            while k < len(hold_frames) and hold_frames[k] <= e["f"]:
                hit = hit or hold_frames[k] > lo
                k += 1
            evidence.append(hit)
            lo = e["f"]
        res = infer_holds(q, placed, evidence)
        if res is None:
            st["rounds_queue_mismatch"] += 1
            st["pieces_in_mismatched_rounds"] += len(placed)
            print("queue mismatch: round", tag, "pieces", len(placed), file=sys.stderr)
            continue
        path, disagree, ambiguous = res
        st["rounds_verified"] += 1
        st["pieces"] += len(placed)
        st["hold_key_disagreements"] += disagree
        st["steps_ambiguous_by_sequence"] += ambiguous
        rid = tag
        prev_rows = []
        for i, (e, (idx, hold, used)) in enumerate(zip(locks, path)):
            cur = q[idx]
            if hold is None and used:
                hold_after, drawn = cur, idx + 2
            else:
                hold_after, drawn = (cur if used else hold), idx + 1
            assert e["mino"] == (cur if not used else (q[idx + 1] if hold is None else hold))
            b = bids.get((tag, i))
            if b is not None:
                assert b["rows"] == prev_rows
                st["bids"] += 1
            st["hold_used"] += used
            if "next" in e:
                # The engine reports the lock after the next piece has spawned, so its queue starts
                # one piece later; if that piece was held on spawn (IHS) the hold is already swapped.
                eng["locks"] += 1
                got = (e["hold"], "".join(e["next"])[:NEXT])
                if got == (hold_after, "".join(q[drawn + 1:drawn + 1 + NEXT])):
                    eng["ok"] += 1
                elif i + 1 < len(path) and path[i + 1][2]:
                    nidx, nhold, _ = path[i + 1]
                    nd = nidx + (2 if nhold is None else 1)
                    eng["ok_next_piece_held_on_spawn" if got == (q[nidx], "".join(q[nd:nd + NEXT])) else "mismatch"] += 1
                else:
                    eng["mismatch"] += 1
            out.write(json.dumps({
                "id": rid, "i": i, "f": e["f"], "rows": prev_rows,
                "cur": cur, "hold": hold, "next": "".join(q[idx + 1:idx + 1 + NEXT]),
                "bag_rem": "".join(sorted(q[idx + 1:(idx // 7 + 1) * 7])), "bag_pos": idx % 7,
                "hold_used": used, "placed": e["mino"], "hold_after": hold_after,
                "spin": e["spin"], "lines": e["lines"], "gIn": e["gIn"],
                "bid": b["bid"] if b else None, "split": b["split"] if b else None,
            }, separators=(",", ":")) + "\n")
            prev_rows = e["rows"]
    out.close()
    st["rounds_skipped_bad_summary"] = len(bad)
    if a.boards:
        st["boards_jsonl"] = len(boards)
    print(json.dumps({"stats": dict(st), "engine_check": dict(eng)}, indent=1))


if __name__ == "__main__":
    main()
