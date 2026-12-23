"""Test of m6_refiner.py through its pipes: answers equal to the engine, order, cancel, errors, `after`, several bags, reuse, end by closing stdin. Usage: <venv python> m6_refiner_test.py [out.json]
Never kills the process."""
import json
import os
import queue
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
M2 = os.path.join(HERE, "results", "m2")
NET, SHOWN = os.path.join(M2, "m6", "exact", "run15-best-30min.pt"), os.path.join(M2, "app-model", "reliability.json")


class Refiner:
    def __init__(self, *extra):
        self.t0 = time.time()
        self.p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "m6_refiner.py"), "--net", NET, "--shown", SHOWN, *extra], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  creationflags=0x08000000 if sys.platform == "win32" else 0)
        self.q, self.err = queue.Queue(), []
        threading.Thread(target=lambda: [self.q.put((time.perf_counter(), json.loads(x))) for x in self.p.stdout], daemon=True).start()
        threading.Thread(target=lambda: [self.err.append(x.decode(errors="replace")) for x in self.p.stderr], daemon=True).start()

    def send(self, x):
        self.p.stdin.write((x if isinstance(x, str) else json.dumps(x)).encode() + b"\n")
        self.p.stdin.flush()

    def get(self, timeout=10):
        return self.q.get(timeout=timeout)[1]

    def until_end(self, i):
        out = []
        while True:
            x = self.get()
            assert x["id"] == i, x
            out.append(x)
            if x.get("done") or "end" in x:
                return out

    def close(self):
        t = time.time()
        self.p.stdin.close()
        self.p.wait(30)
        return time.time() - t


def main():
    import torch
    V = torch.load(os.path.join(M2, "m6", "exact", "fit-val-run15.pt"), map_location="cpu")
    y = V["wins"][5].mean(1)
    req = []
    for k in torch.nonzero((y > .2) & (y < .9)).squeeze(1).tolist()[:40]:
        w, g, h = V["win"][k].tolist(), int(V["g0"][k]), int(V["hold"][k])
        left = g & ~(1 << w[0]) or 127
        req.append({"rows": V["rows"][k].tolist(), "current": w[0], "hold": h % 8 if h > 7 else h, "hold_used": h > 7, "next": w[1:], "bags": [left]})
    res = {}
    R = Refiner("--budget-ms", "250")
    hello = R.get(90)
    res["seconds until hello"] = round(time.time() - R.t0, 1)
    assert hello.get("protocol") == 2 and hello["model"] == "run15-best-30min", hello
    print("hello", {k: (v[:8] if isinstance(v, str) and len(v) == 64 else v) for k, v in hello.items()}, res)
    # 1 answers, order, monotone ids
    ms, vals, i = {}, {}, 0
    for x in req[:30]:
        i += 1
        R.send({"id": i, **x, "need": [4, 5]})
        a = R.until_end(i)
        assert [z["m"] for z in a] == list(range(1, len(a) + 1)) and len(a) >= 2 and [z["done"] for z in a] == [False] * (len(a) - 1) + [True] and all(z["p"][:3] == [None] * 3 and all(0 <= v <= 1 for v in z["p"][3:]) for z in a), a
        assert len(a[0]["moves"]) == 5 and "moves" not in a[1]
        vals[i] = [z["p"] for z in a]
        for z in a:
            ms.setdefault(z["m"], []).append(z["ms"])
    res["ms, P_4 and P_5 (median, largest, number)"] = {m: [sorted(v)[len(v) // 2], max(v), len(v)] for m, v in ms.items()}
    t5 = []
    for x in req[:30]:                                              # all five P_n, new numbers of the pieces' lines do not matter: kept results are avoided by another hold state
        i += 1
        R.send({"id": i, **{**x, "hold_used": x["hold"] < 7 and not x["hold_used"]}})
        t5.append(R.until_end(i)[-1])
    res["all five: last m and its ms"] = {"m": sorted(z["m"] for z in t5), "ms median, largest": [sorted(z["ms"] for z in t5)[15], max(z["ms"] for z in t5)]}
    # 2 same position again: kept results
    R.send({"id": 100, **req[0], "need": [4, 5]})
    a = R.until_end(100)
    assert a[0].get("reused") and [z["p"] for z in a][:2] == vals[1][:2], a
    res["ms of a repeated position"] = a[-1]["ms"]
    # 3 the position after the predicted move and a possible piece: m = 1, 2 come from the kept results where the enumeration was exact
    R.send({"id": 101, **req[1], "need": [5]})
    a = R.until_end(101)
    m5 = a[0]["moves"][4]
    left = req[1]["bags"][0]
    g = left
    for c in req[1]["next"]:
        g = g & ~(1 << c) or 127
    new = next(c for c in range(7) if g >> c & 1)
    if m5 and not m5["spin"] and not m5["stored"]:
        x = {"rows": m5["rows"], "current": req[1]["next"][0], "hold": m5["hold"], "next": [*req[1]["next"][1:], new], "bags": [left & ~(1 << req[1]["next"][0]) or 127], "need": [5]}
        R.send({"id": 102, **x})
        c = R.until_end(102)
        res["predicted move: ms at m = 1, 2, 3"] = [z["ms"] for z in c]
        res["predicted move: reused"] = [z.get("reused", False) for z in c]
        # 4 `after` with the engine's own move gives the same values
    R.send({"id": 103, **req[1], "need": [5], "max_m": 2, "budget_ms": 5000, "after": [None] * 4 + [m5]})
    c = R.until_end(103)
    assert [z["p"] for z in c] == [z["p"] for z in a[:len(c)]] and "moves" not in c[0], (c, a)
    # 5 several bags
    x = {**req[2], "bags": [127, *[z for z in req[2]["bags"] if z != 127]]}
    R.send({"id": 104, **x, "max_m": 1})
    c = R.until_end(104)
    assert (len(c[0].get("p_bags", [0])) == len(x["bags"])) and all(abs(sum(q[n] for q in c[0]["p_bags"]) / len(x["bags"]) - c[0]["p"][n]) < 2e-5 for n in range(5)) if len(x["bags"]) > 1 else True, c
    # 6 a burst: only the last one is finished, every id ends once
    t = time.perf_counter()
    for k in range(200, 210):
        R.send({"id": k, **req[30 + k % 10]})
        time.sleep(.004)
    ends, last = {}, None
    while last is None:
        z = R.get()
        if z.get("end") == "cancelled":
            assert z["id"] not in ends
            ends[z["id"]] = time.perf_counter() - t
        elif z.get("done"):
            last = z["id"]
    assert last == 209 and sorted(ends) == list(range(200, 209)), (last, ends)
    # 7 explicit cancel, time until the answer
    R.send({"id": 300, **req[35]})
    time.sleep(.03)
    t = time.perf_counter()
    R.send({"cancel": 300})
    while R.get().get("end") != "cancelled":
        pass
    res["ms from cancel to its answer"] = round(1000 * (time.perf_counter() - t), 1)
    R.send({"cancel": 12345})                                       # unknown: no answer
    # 8 errors; the process goes on
    for k, (x, code) in enumerate([({"rows": [0] * 19}, "bad_request"), ({"rows": [1023] + [0] * 19}, "bad_request"), ({"bags": [1 << req[0]["next"][0] ^ 127]}, "bad_bag"), ({"next": [0, 1]}, "bad_request"),
                                   ({"hold": 7, "hold_used": True}, "bad_request"), ({"need": []}, "bad_request")]):
        R.send({"id": 400 + k, **{**req[0], **x}})
        z = R.get()
        assert z["id"] == 400 + k and z["end"] == "error" and z["code"] == code, (z, code)
    R.send("{not json")
    z = R.get()
    assert z == {**z, "id": None, "code": "bad_json"}, z
    R.send({"id": 500, "unknown": 1, **req[3], "max_m": 1})
    assert R.until_end(500)[-1]["done"]
    # a dead end: a board without any move
    R.send({"id": 501, "rows": [1022] * 20, "current": 0, "hold": 7, "hold_used": False, "next": [1, 2, 3, 4, 5], "bags": [126]})
    z = R.until_end(501)
    res["full board"] = z[-1]["p"]
    # after HOLD (both kinds of swap, first HOLD): the bag must be used as it is sent
    import m6_refine_old
    AH, after = m6_refine_old.after_hold(), {}
    for kind, v in AH.items():
        for x in v[:8]:
            i = 700 + len(after)
            R.send({"id": i, "rows": x[0], "current": x[2][0], "hold": x[1] - 8, "hold_used": True, "next": x[2][1:], "bags": [x[3]], "need": [4, 5], "max_m": 1})
            after[i] = (kind, x, R.until_end(i)[-1]["p"][3:])
    # 9 end in the middle of a computation
    R.send({"id": 600, **req[36]})
    time.sleep(.02)
    res["seconds from closing stdin to the end"], res["exit code"] = round(R.close(), 2), R.p.returncode
    res["stderr lines"] = len(R.err)
    assert R.p.returncode == 0, R.err
    # 10 the same against the engine in this process
    torch.cuda.set_per_process_memory_fraction(1.5 / 16)
    import m6_refine
    E = m6_refine.Engine(NET, SHOWN)
    d = 0.0
    for k in range(1, 9):
        x = req[k - 1]
        b = x["bags"][0]
        p = [q for m, q, _, _ in E.lines(x["rows"], x["hold"] + 8 * x["hold_used"], b, [x["current"], *x["next"]], need=(4, 5), max_m=2, lines=16, room=48)][1:]
        d = max(d, max(abs(u - v) for r, s in zip(p, vals[k]) for u, v in zip(r[3:], s[3:])))
    res["largest difference to the engine called directly"] = round(d, 6)
    for i, (kind, x, p) in after.items():                           # (the engine itself is compared with a separate calculation in m6_refine_old.py hold)
        q = [q for _, q, _, _ in E.lines(x[0], x[1], x[3], x[2], need=(4, 5), max_m=1)][1][3:]
        k = "after HOLD, " + kind
        res[k] = max(res.get(k, 0), round(max(abs(a - b) for a, b in zip(p, q)), 6))
        assert res[k] < 1e-3, (kind, p, q)
    assert d < 1e-3
    print(json.dumps(res, indent=1))
    print("REFINER TEST OK")
    if len(sys.argv) > 1:
        json.dump(res, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
