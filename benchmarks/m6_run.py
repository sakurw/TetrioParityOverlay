"""Keeps one M6 training run alive: restarts it from its checkpoint after a crash (e.g. a CUDA error while the shared GPU is
short of memory). At most 200 starts, 3 failures in a row within a minute end it, every exit is logged in
starts.jsonl. Ends when the trainer ends normally, when results/m2/m6/<tag>/STOP exists, or 10 h after the start.
Usage: <venv python> m6_run.py <tag> [--script m6_evals.py] [arguments of the trainer]"""
import json
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
script = ["m6_gpu_fvi.py"]
if "--script" in sys.argv:                                     # --script m6_evals.py / m6_fit.py: that trainer instead
    i = sys.argv.index("--script")
    script = [sys.argv[i + 1], "train"]
    del sys.argv[i:i + 2]
d = os.path.join(here, "results", "m2", "m6", sys.argv[1])
os.makedirs(d, exist_ok=True)
if os.path.exists(os.path.join(d, "STOP")):
    os.remove(os.path.join(d, "STOP"))
open(os.path.join(d, "supervisor-pid"), "w").write(str(os.getpid()))
end = time.time() + 9.95 * 3600
quick = 0
for k in range(200):
    left = (end - time.time()) / 3600
    if left < 0.05 or os.path.exists(os.path.join(d, "STOP")):
        break
    t0 = time.time()
    r = subprocess.run([sys.executable, "-u", os.path.join(here, script[0]), *script[1:], *sys.argv[1:], "--wall", f"{left:.3f}"], cwd=here)
    with open(os.path.join(d, "starts.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "start": k, "exit_code": r.returncode}) + "\n")
    print("trainer exit code", r.returncode, "start", k, flush=True)
    if r.returncode == 0:
        break
    quick = quick + 1 if time.time() - t0 < 60 else 0              # a wrong argument, not a GPU fault: do not loop
    if quick >= 3:
        print("gives up: 3 failures in a row within a minute of the start", flush=True)
        break
    time.sleep(10)
