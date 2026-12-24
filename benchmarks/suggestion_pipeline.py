"""What the overlay shows while a piece is in play, rebuilt from the application's own logs (docs/SUGGESTION_PIPELINE_20261224.md). Reads counts and times only.
    suggestion_pipeline.py <log folder> [--since 20261224] [--out <json>]
Order in the log: ScheduleDecisionAnalysis writes "DECISION queued" or "DECISION blocked" BEFORE the line of the event that caused it (NEXT, BOARD, INPUT Hold). An event without such a line:
the piece-flow gate (LiveDecisionSearchBridge.GetFlowWaitReason) blanked the display without a log line. A hard drop blanks it at once (MarkLockPending).
Play time: from the first to the last input of a game; pauses of more than 20 s are left out."""
import collections
import datetime
import glob
import json
import os
import re
import sys

import numpy as np

a = sys.argv[1:]
opt = lambda n, d: a[a.index(n) + 1] if n in a else d      # noqa: E731
files = [f for f in sorted(glob.glob(os.path.join(a[0], "session-*.log"))) if os.path.basename(f)[8:16] >= opt("--since", "20261224") and os.path.basename(f)[8:16] <= opt("--until", "99999999")]
T = lambda s: datetime.datetime.fromisoformat(s[:26] + s[27:33]).timestamp()      # noqa: E731
share, pieces, delays, sessions = collections.Counter(), collections.Counter(), collections.defaultdict(list), []
gap_reason, plan, blocked, completion = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
gaps, search_first, late, spans = [], [], collections.Counter(), collections.defaultdict(list)


def play(ev):
    """One session file: events (time, kind, data) -> intervals of what is on the screen."""
    state, since, last_input, pending = "nothing yet", None, None, 0
    ctx, cand, queued_at, commit_at, drop_at, shown = None, {}, None, None, None, False
    decided, hold_open, next_since_commit, plan_left = False, False, True, None
    own = collections.Counter()

    def add(t, new):
        nonlocal state, since
        if since is not None and last_input is not None and t > since:
            d_ = min(t, last_input + 20) - since if since < last_input + 20 else 0
            own[state] += d_
            if state != new:
                spans[state].append(d_)
        state, since = new, t
    for t, k, d in ev:
        if k == "RESET":
            add(t, "game start"); pending, drop_at, commit_at, queued_at, shown, hold_open, plan_left = 0, None, None, None, False, False, None
        elif k == "INPUT":
            if last_input is not None and t - last_input > 20:
                since = t
            last_input = t
            if since is None:
                since = t
            if d == "HardDrop":
                if drop_at is not None:
                    gaps.append(t - drop_at)
                    pieces["suggestion before the next drop" if shown else "no suggestion: " + state] += 1
                plan_left = cand.get("n") if state == "suggestion" and cand.get("n", 0) >= 2 else None
                if state == "suggestion":
                    delays["suggestion visible until the drop"].append(t - shown_at)
                if plan_left:
                    plan["pieces dropped while a plan of 2 or more pieces was on screen"] += 1
                drop_at, commit_at, queued_at, shown = t, None, None, False
                hold_open = False
                pending += 1
                add(t, "waiting: board after the lock")
                decided = False
            elif d == "Hold":
                hold_open = True
                if not decided:
                    add(t, "waiting: piece flow, HOLD not confirmed")
                decided = False
        elif k == "BLOCK":
            blocked[d] += 1
            add(t, "waiting: board after the lock" if d == "配置後の盤面確定待ち" else "waiting: history lost, new board" if "再同期" in d or "再取得" in d else "waiting: board sync, " + d); decided = True
        elif k == "QUEUE":
            decided = True
            if d != ctx:
                ctx = d
                if drop_at and queued_at is None:
                    queued_at = t
                add(t, "searching, no candidate yet")
        elif k == "PUB":
            c, st, comp, el, n = d
            completion[comp] += 1
            if c != ctx:
                continue
            if n:
                if not shown:
                    shown, shown_at = True, t
                    search_first.append(el)
                    if drop_at and commit_at and queued_at:
                        delays["1 lock to board accepted"].append(commit_at - drop_at); delays["2 board accepted to search queued"].append(queued_at - commit_at)
                        delays["3 search queued to first candidate, search itself"].append(el / 1000); delays["4 first candidate to screen"].append(max(0, t - queued_at - el / 1000)); delays["all: lock to first suggestion"].append(t - drop_at)
                    if plan_left:
                        plan["one piece fewer at the next piece, first result under 90 ms" if min(n) == plan_left - 1 and el < 90 else "one piece fewer, slower" if min(n) == plan_left - 1 else "another length"] += 1
                        plan_left = None
                now_best = n[0]
                cand["n"] = now_best
                add(t, "suggestion")
            elif state != "suggestion":
                add(t, "finished: no candidate" if st == "Completed" else "searching, no candidate yet")
        elif k in ("BOARD", "NEXT", "HOLD"):
            if k == "BOARD":
                pending, committed = d
                if committed:
                    commit_at = t
            if k == "HOLD":
                hold_open = False
            if k == "LOST":
                pass
            if not decided and (k != "BOARD" or d[1]) and state != "suggestion" or not decided and k in ("BOARD",) and d[1]:
                w = "waiting: next piece already dropped (play faster than recognition)" if pending > 0 else "waiting: piece flow, HOLD not confirmed" if hold_open else "waiting: piece flow, NEXT or CURRENT not confirmed"
                gap_reason[w] += 1
                add(t, w)
            elif not decided and k == "NEXT":
                w = "waiting: next piece already dropped (play faster than recognition)" if pending > 0 else "waiting: piece flow, HOLD not confirmed" if hold_open else "waiting: piece flow, NEXT or CURRENT not confirmed"
                gap_reason[w] += 1
                add(t, w)
            decided = False
        elif k == "LOST":
            add(t, "waiting: history lost, new board"); late["history lost"] += 1; decided = True
        elif k == "OUT":
            add(t, "game start")
    add(ev[-1][0], "end")
    return own


for f in files:
    ev, cands = [], collections.defaultdict(list)
    L = [x for x in open(f, encoding="utf-8", errors="replace")]
    for i, x in enumerate(L):
        m = re.match(r"(\S+) \[\w+\] \[T\d+\] (.*)", x)
        if not m:
            continue
        b = m[2]
        t = T(m[1])
        if b.startswith("INPUT") and " down " in b:
            ev.append((t, "INPUT", b.split()[1]))
        elif b.startswith("DECISION queued"):
            ev.append((t, "QUEUE", int(re.search(r"context=(\d+)", b)[1])))
        elif b.startswith("DECISION blocked"):
            ev.append((t, "BLOCK", re.search(r"reason=(\S+(?: / \S+)?)", b)[1]))
        elif b.startswith("DECISION published"):
            c = int(re.search(r"context=(\d+)", b)[1])
            n = []
            for y in L[i + 1:i + 9]:
                q = re.search(r"DECISION candidate context=(\d+) rank=\d+ .*?pieces=(\d+)", y)
                if q and int(q[1]) == c:
                    n.append(int(q[2]))
                elif "DECISION published" in y or q:
                    break
            ev.append((t, "PUB", (c, re.search(r"state=(\w+)", b)[1], re.search(r"completion=(\w+)", b)[1], float(re.search(r"elapsed=([\d.]+)", b)[1]), n)))
        elif b.startswith("BOARD "):
            p = re.search(r" P(\d+)/B", b)
            ev.append((t, "BOARD", (int(p[1]) if p else 0, "AcceptedLegalRecovery" in b or "ConfirmedPrediction" in b or "InitialSeed" in b)))
        elif b.startswith("NEXT ") and "ignored" not in b:
            ev.append((t, "NEXT", b.split()[1]))
        elif b.startswith("HOLD visual"):
            ev.append((t, "HOLD", None))
        elif b.startswith("HISTORY"):
            ev.append((t, "LOST", None))
        elif b.startswith("RESET") or b.startswith("EPOCH"):
            ev.append((t, "OUT" if "OutsideGame" in b else "RESET", None))
    if sum(e[1] == "INPUT" for e in ev) < 20:
        continue
    own = play(ev)
    for s, v in own.items():
        share[s] += v
    sessions.append({"day": os.path.basename(f)[8:16], "minutes": round(sum(own.values()) / 60, 2), "suggestion %": round(100 * own["suggestion"] / max(sum(own.values()), 1e-9), 1), "drops": sum(e[1] == "INPUT" and e[2] == "HardDrop" for e in ev)})
tot = sum(share.values())
q = lambda v: {"n": len(v), "median ms": round(1000 * float(np.median(v))), "10%-90% ms": [round(1000 * float(np.quantile(v, p))) for p in (.1, .9)]} if v else None      # noqa: E731
J = {"sessions": sessions, "play minutes": round(tot / 60, 1), "share of play time %": {k: round(100 * v / tot, 1) for k, v in share.most_common()}, "pieces": dict(pieces.most_common()), "drop to drop": q(gaps),
     "drops within ms %": {str(m): round(100 * float(np.mean(np.array(gaps) < m / 1000)), 1) for m in (200, 300, 400, 600, 1000)}, "delays of the pieces that got a suggestion": {k: q(v) for k, v in delays.items()},
     "length of the waits: total s, median ms, share of the time in waits over 1 s": {k: [round(sum(v)), round(1000 * float(np.median(v))), round(100 * sum(x for x in v if x > 1) / max(sum(v), 1e-9))] for k, v in spans.items()},
     "share of the time left after a fixed delay from every drop % (upper limit for a suggestion on screen)": {str(ms): round(100 * sum(max(0, g - ms / 1000) for g in gaps if g < 20) / max(sum(g for g in gaps if g < 20), 1e-9), 1) for ms in (0, 80, 155, 250, 400, 550)},
     "share of the pieces that last longer than a delay %": {str(ms): round(100 * float(np.mean(np.array(gaps) > ms / 1000)), 1) for ms in (80, 155, 250, 400, 550)},
     "first candidate, search time": q([x / 1000 for x in search_first]), "silent blankings": dict(gap_reason.most_common()), "blocked lines": dict(blocked.most_common()), "completion of publications": dict(completion.most_common()), "history lost": late["history lost"], "length of the plan at the next piece": dict(plan)}
print(json.dumps(J, ensure_ascii=False, indent=1))
if "--out" in a:
    json.dump(J, open(opt("--out", ""), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
