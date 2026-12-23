"""All games of the frozen W5 rule (results/refit-w5-frozen.json) one set after the other, by m6_refit_w5_games.py: fit sets first, then test sets, so that a stop leaves complete sets.
Win rates are left out of the log on purpose. Starts only when every pinned file is unchanged. The same command goes on after a stop (STOP file in results/m2/refit-w5; never kill it)."""
import hashlib
import json
import os
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))
O = "results/m2/refit-w5/"
PLAN = [(s, n, g) for g, names in ((8, ("cal", "play", "playhold")), (16, ("held", "heldplay", "heldhold"))) for s in names for n in (4, 5)]


def pinned():
    J = json.load(open("results/refit-w5-frozen.json"))
    bad = [k for k, h in J["sha256"].items() if hashlib.sha256(open(k if os.path.exists(k) else "../" + k, "rb").read()).hexdigest() != h]
    if bad:
        sys.exit("changed since the freeze: " + ", ".join(bad))
    return J["player"]


seed = [1000 * n + 50_000 * (sum(map(ord, s)) % 97) for s, n, _ in PLAN]
assert len(set(seed)) == len(PLAN)                                  # every set has its own pieces
arm = pinned()
for s, n, g in PLAN:
    if os.path.exists(O + "STOP"):
        sys.exit("stop file")
    pinned()
    t = time.time()
    p = subprocess.Popen([sys.executable, "-u", "m6_refit_w5_games.py", "run", "--arm", arm, "--set", s, "--n", str(n), "--index", f"{O}index-{s}-P{n}.npy", "--games", str(g), "--gpu-gb", "2.8"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    last = ""
    for line in p.stdout:
        last = line.strip()
        try:
            x = json.loads(line)
            x.pop("won", None)
            print(json.dumps(x), flush=True)
        except ValueError:
            print(last, flush=True)
    if p.wait() or last != "done":
        sys.exit(f"ended early: {s} P_{n}")
    print("SET COMPLETE", s, f"P_{n}", "games per position", g, "s", round(time.time() - t), flush=True)
print("ALL COMPLETE", flush=True)
