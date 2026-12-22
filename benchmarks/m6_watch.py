"""Every --every minutes: plays the newest checkpoint of a run with its own search on the pieces of the stored b16d5 round and
appends the table to results/m2/m6/<tag>/search-evals.jsonl. Ends by itself when the run ends, after 9.5 h, or with <tag>/STOP-watch.
Usage: <venv python> m6_watch.py <tag> [--every 60] [--spec b16d3] [--rounds 1]"""
import json
import os
import shutil
import subprocess
import sys
import time

a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
here = os.path.dirname(os.path.abspath(__file__))
M6 = os.path.join(here, "results", "m2", "m6")
D = os.path.join(M6, a[0])
spec, rounds = opt("--spec", "b16d3"), opt("--rounds", 1)
end, nxt = time.time() + 9.5 * 3600, time.time() + opt("--first", 0.0) * 60
PAUSE = os.path.join(M6, "PAUSE-side")                       # m6_evals.py train leaves the GPU while this file exists


def over():
    if time.time() > end or os.path.exists(os.path.join(D, "STOP-watch")):
        return True
    # the run is over when its checkpoint has not been written for 40 minutes
    return time.time() - os.path.getmtime(os.path.join(D, "ckpt.pt")) > 2400


while not over():
    if time.time() < nxt:
        time.sleep(20)
        continue
    nxt = time.time() + opt("--every", 60.0) * 60
    with open(os.path.join(D, "log.jsonl"), encoding="utf-8") as f:
        m = int([json.loads(x) for x in f][-1]["min"])
    name = f"{a[0]}-m{m:04d}-{spec}"
    pt = os.path.join(M6, "exact", f"{a[0]}-m{m:04d}.pt")
    shutil.copy(os.path.join(D, "ckpt.pt"), pt)
    open(PAUSE, "w").close()
    time.sleep(90)
    for _ in range(5):                                            # finished groups are kept, so a crash only repeats one group
        r = subprocess.run([sys.executable, "-u", "m6_eval.py", "run", name, f"spec={spec[1:].replace(chr(100), chr(58))}|{pt}", "--rounds", str(rounds), "--eps", "16",
                            "--groups", "pool_high,real,pool_easy", "--gpu-gb", "1.5"], cwd=here)
        if r.returncode == 0:
            break
        time.sleep(20)
    os.remove(PAUSE)
    t = os.path.join(M6, "eval", f"table-{name}.json")
    if subprocess.run([sys.executable, "m6_eval.py", "table", t, "old-b16d5", name], cwd=here).returncode == 0:
        with open(os.path.join(D, "search-evals.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"min": m, "spec": spec, **{g: v.get(name) for g, v in json.load(open(t)).items()}}) + "\n")
