"""Refiner process of the app: positions in, better P_1..P_5 out, one JSON object per line over stdin / stdout (docs/REFINER_PROTOCOL_20261223.md). Engine: m6_refine.py.

    python -u m6_refiner.py --net <net.pt> --shown <json with "shownValue"> [--gpu-gb 1.5] [--lines 16] [--budget-ms 250]

It ends when stdin is closed; a second thread watches that, so it also ends when a computation hangs. Never kill it: a killed CUDA process can crash others.
stdout carries protocol lines only. Nothing about the user or the file paths is written anywhere."""
import argparse
import ctypes
import hashlib
import json
import os
import sys
import threading
import time

RULES = "srsplus-allminiplus-ikick-tetrio"
MAX_M = 6
OUT = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")     # the real stdout; everything that prints goes to stderr from here on
os.dup2(2, 1)
sys.stdout = sys.stderr
IN = os.fdopen(os.dup(0), "rb")                                      # and the real stdin: while a thread waits in a read of a pipe, Windows blocks every other call on it,
_nul = os.open(os.devnull, os.O_RDONLY)                             # also the one that each DLL makes on "stdin" when it is loaded (torch), so those get an empty file
os.dup2(_nul, 0)
LOCK = threading.Lock()


def leave(code=0):
    os._exit(code)                                                  # ends the process from any thread, CUDA is released by the driver


def send(x):
    try:
        with LOCK:
            OUT.write(json.dumps(x, separators=(",", ":")) + "\n")
            OUT.flush()
    except (OSError, ValueError):                                   # nobody reads any more
        leave()


class Inbox(threading.Thread):
    """Reads stdin. Only the newest position waits; `now` is the id in work and `stale` says that it is no longer wanted."""

    def __init__(self):
        super().__init__(daemon=True)
        self.lock, self.wake, self.next, self.now, self.stale = threading.Lock(), threading.Event(), None, None, False
        self.closed = threading.Event()

    def run(self):
        try:
            for line in IN:
                at = time.perf_counter()
                if not line.strip():
                    continue
                try:
                    if len(line) > 8192:
                        raise ValueError("line too long")
                    x = json.loads(line.decode("utf-8"))
                    if not isinstance(x, dict):
                        raise ValueError("not an object")
                except ValueError as e:
                    send({"id": None, "end": "error", "code": "bad_json", "text": str(e)[:100]})
                    continue
                self.take(x, at)
        except Exception:                                           # noqa: BLE001  a broken pipe is the end as well
            pass
        self.closed.set()
        with self.lock:
            self.stale = True
        self.wake.set()
        time.sleep(.6)                                              # the main thread ends between two plies; if it hangs, end here
        leave()

    def take(self, x, at):
        gone = None
        with self.lock:
            if "cancel" in x:
                if self.next and self.next[0].get("id") == x["cancel"]:
                    gone, self.next = self.next[0].get("id"), None
                elif self.now is not None and self.now == x["cancel"]:
                    self.stale = True
            else:
                if self.next:
                    gone = self.next[0].get("id")
                self.next, self.stale = (x, at), True
                self.wake.set()
        if gone is not None:
            send({"id": gone, "end": "cancelled"})

    def get(self):
        while True:
            self.wake.wait()
            with self.lock:
                self.wake.clear()
                if self.closed.is_set():
                    return None
                if self.next:
                    x, self.next = self.next, None
                    self.now, self.stale = x[0].get("id"), False
                    return x


class Bad(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


def whole(x, lo, hi, name):
    if type(x) is not int or not lo <= x <= hi:
        raise Bad("bad_request", name)
    return x


def pieces_of(x):
    """Checked request -> rows, hold, pieces, list of g0 (set the current piece was drawn from), need, max_m, after."""
    whole(x.get("id"), 0, 2 ** 53, "id")
    rows = x.get("rows")
    if not isinstance(rows, list) or len(rows) != 20:
        raise Bad("bad_request", "rows")
    rows = [whole(r, 0, 1022, "rows") for r in rows]
    nxt = x.get("next")
    if not isinstance(nxt, list) or len(nxt) != 5:
        raise Bad("bad_request", "next")
    p = [whole(x.get("current"), 0, 6, "current"), *(whole(c, 0, 6, "next") for c in nxt)]
    hold, used = whole(x.get("hold"), 0, 7, "hold"), x.get("hold_used", False)
    if type(used) is not bool or used and hold == 7:
        raise Bad("bad_request", "hold_used")
    need = x.get("need", [1, 2, 3, 4, 5])
    if not isinstance(need, list) or not need:
        raise Bad("bad_request", "need")
    need = sorted({whole(n, 1, 5, "need") for n in need})
    bags = x.get("bags")
    if not isinstance(bags, list) or not 1 <= len(bags) <= 16:
        raise Bad("bad_request", "bags")
    g0 = []
    for b in bags:
        g = whole(b, 1, 127, "bags")
        for c in p[1:]:
            if not g >> c & 1:
                raise Bad("bad_bag", "next does not fit the bag")
            g = g & ~(1 << c) or 127
        # the engine wants the set BEFORE the current piece was drawn; 127 = the current piece was the last one of its bag (or nothing is known to be missing)
        g0.append((0 if b == 127 else b) | 1 << p[0])
    after = x.get("after")
    if after is not None:
        if not isinstance(after, list) or len(after) != 5:
            raise Bad("bad_request", "after")
        for n in need:
            a = after[n - 1]
            if a is None:
                continue
            if not isinstance(a, dict) or not isinstance(a.get("rows"), list) or len(a["rows"]) != 20 or type(a.get("spin")) is not bool or type(a.get("stored", False)) is not bool:
                raise Bad("bad_request", "after")
            for r in a["rows"]:
                whole(r, 0, 1022, "after")
            if whole(a.get("hold"), 0, 7, "after") == 7 and a.get("stored"):
                raise Bad("bad_request", "after")
    return rows, hold + 8 if used else hold, p, g0, need, whole(x.get("max_m", MAX_M), 1, MAX_M, "max_m"), after


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--net", required=True); ap.add_argument("--shown", required=True); ap.add_argument("--gpu-gb", type=float, default=1.5); ap.add_argument("--lines", type=int, default=16, help="games carried on after the first play")
    ap.add_argument("--room", type=int, default=48, help="at most this many (game, P_n) pairs per step: fewer games when many P_n are open")
    ap.add_argument("--budget-ms", type=float, default=250.0, help="no further step is begun that would probably end later than this after the request")
    A = ap.parse_args()
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32")
        k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_uint32]
        k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)           # below normal
    inbox = Inbox()
    inbox.start()
    try:
        import torch
        if not torch.cuda.is_available():
            send({"fatal": "no_gpu", "text": "CUDA is not available"})
            leave(2)
        torch.cuda.set_per_process_memory_fraction(min(1.0, A.gpu_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
        torch.set_num_threads(1)
        import m6_refine
        E = m6_refine.Engine(A.net, A.shown)
        list(E.lines([0] * 20, 7, 127, [0, 1, 2, 3, 4, 5], max_m=2, skip=2))
        list(E.lines([1007] * 8 + [0] * 12, 2, 127, [5, 0, 1, 2, 3, 4], max_m=3, skip=2, lines=A.lines))
        E.cache.clear()
        sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()  # noqa: E731
        send({"hello": 1, "protocol": 1, "net": sha(A.net), "model": os.path.splitext(os.path.basename(A.net))[0], "rules": RULES, "shown": sha(A.shown), "max_m": MAX_M,
              "gpu_mb": round(torch.cuda.max_memory_reserved() / 2 ** 20)})
    except Exception as e:                                          # noqa: BLE001
        print(type(e).__name__, file=sys.stderr)
        send({"fatal": "start", "text": type(e).__name__})
        leave(2)
    step = [30.0, 45.0]                                             # ms of a step: usual and slow (kept up to date)
    E.stop = lambda: inbox.stale
    while True:
        got = inbox.get()
        if got is None:
            leave()
        x, at = got
        i = x.get("id")
        try:
            rows, hold, p, g0, need, max_m, after = pieces_of(x)
            if len(g0) > 3:
                max_m = 1
            before = E.searches
            budget = float(x["budget_ms"]) if isinstance(x.get("budget_ms"), (int, float)) and x["budget_ms"] > 0 else A.budget_ms
            runs = [E.lines(rows, hold, g, p, need=need, max_m=max_m, lines=A.lines, room=A.room, after=after) for g in g0]
            last = time.perf_counter()
            for m in range(max_m + 1):
                R = [next(r) for r in runs]
                if m == 0:
                    first = [None if n + 1 not in need or not R[0][3]["moves"][n][3] else {"rows": [int(c) for c in R[0][3]["moves"][n][0]], "hold": R[0][3]["moves"][n][1] - 8 if R[0][3]["moves"][n][1] > 7 else R[0][3]["moves"][n][1],
                                                                                              "stored": R[0][3]["moves"][n][1] > 7, "spin": bool(R[0][3]["moves"][n][2])} for n in range(5)]
                    last = time.perf_counter()
                    continue
                now = time.perf_counter()
                if m > 1 and now - last > .002:                     # (kept results take no time)
                    t = 1000 * (now - last)
                    step[0] += .05 * (t - step[0])
                    step[1] += (.095 if t > step[1] else -.005) * step[0] * .5        # follows the 95th percentile
                last = now
                if inbox.stale:
                    raise m6_refine.Cancelled
                P = [None if R[0][1][n] is None else round(sum(r[1][n] for r in R) / len(R), 5) for n in range(5)]
                a = {"id": i, "m": m, "p": P, "done": m == max_m or m > 1 - (budget < 100) and 1000 * (now - at) + len(R) * step[1] > budget, "ms": round(1000 * (now - at), 1)}
                if len(R) > 1:
                    a["p_bags"] = [[None if v is None else round(v, 5) for v in r[1]] for r in R]
                if m == 1 and after is None:
                    a["moves"] = first
                if E.searches == before:
                    a["reused"] = True
                send(a)
                if a["done"]:
                    break
        except Bad as e:
            send({"id": i if type(i) is int else None, "end": "error", "code": e.code, "text": str(e)})
        except m6_refine.Cancelled:
            if not inbox.closed.is_set():
                send({"id": i, "end": "cancelled"})
        except Exception as e:                                      # noqa: BLE001
            text = f"{type(e).__name__}: {e}"[:300]
            print(text, file=sys.stderr)
            if "CUDA" in text and "out of memory" not in text:      # the CUDA context is lost: this process cannot go on
                send({"fatal": "cuda", "text": "CUDA error"})
                leave(3)
            send({"id": i, "end": "error", "code": "internal", "text": type(e).__name__})
        with inbox.lock:
            inbox.now = None


if __name__ == "__main__":
    main()
