"""fetch.py を、手元の模擬サーバー（127.0.0.1）だけで試す。外部には通信しない。 python test_fetch.py"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
GOOD = json.dumps({"replay": {"rounds": [[{}, {}], [{}, {}]]}}).encode()
log, mode = [], {"replay": "ok"}


def entry(i, **k):
    return {"replayid": f"abcdef{i:04d}", "stub": False, "ts": f"2026-12-{1 + i % 20:02d}T00:00:00Z", "p": {"pri": 1000 - i, "sec": 0, "ter": 0}, **k}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        log.append(self.path)
        code, body = 200, GOOD
        if "/records/league/recent" in self.path:
            es = [entry(i) for i in range(100)] if "after=" not in self.path else [entry(100), entry(5), entry(101, stub=True), entry(0, replayid="../../evil")]
            body = json.dumps({"success": True, "data": {"entries": es}}).encode()
        elif mode["replay"] == "429":
            code, body = 429, b"slow down"
        elif mode["replay"] == "bad":
            body = b"<html>not a replay</html>"
        elif self.path.endswith("0000"):
            code, body = 404, b"gone"
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body)


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    with tempfile.TemporaryDirectory() as d:
        users, out = os.path.join(d, "users.txt"), os.path.join(d, "out")
        with open(users, "w", encoding="utf-8") as f:
            f.write("# comment\nsecretname\n")

        def run(*a, api=True):
            extra = ["--out", out, *(["--list-api", base, "--replay-api", base + "/replay", "--delay", "0"] if api else [])]
            r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "fetch.py"), *a, *extra], capture_output=True, encoding="utf-8")
            assert "secretname" not in r.stdout + r.stderr, "user name leaked"
            return r

        def saved():
            return sorted(f for f in os.listdir(out) if f.endswith(".ttrm"))

        assert run("plan", "--users", users, "--pages", "3").returncode == 0
        with open(os.path.join(out, "plan.json"), encoding="utf-8") as f:
            text = f.read()
        plan = json.loads(text)
        assert len(plan) == 101 and "secretname" not in text and "evil" not in text, len(plan)
        assert len(log) == 2 and "after=901:0:0" in log[1], log

        log.clear()
        assert run("get").returncode == 0 and not log and not saved(), "a dry run must not use the network"
        assert run("get", "--max", "5", "--yes").returncode == 0 and len(log) == 5
        assert len(saved()) == 4, "404 is not saved"
        first = saved()
        assert run("get", "--max", "3", "--yes").returncode == 0 and set(first) < set(saved()), "saved files are kept and skipped"

        n = len(saved())
        for m, calls in (("429", 1), ("bad", 3)):
            mode["replay"] = m
            log.clear()
            r = run("get", "--max", "9", "--yes")
            assert r.returncode == 1 and len(log) == calls and len(saved()) == n, (m, r.stdout, len(log))
        assert not [f for f in os.listdir(out) if f.endswith(".part")]

        assert run("get", "--max", "201", "--yes").returncode == 2
        assert run("get", "--delay", "1", "--yes", api=False).returncode == 2, "too fast for the real servers"
    print("fetch tests passed")


if __name__ == "__main__":
    main()
