"""Keeps one M6 training run alive: restarts it from its checkpoint after a crash (e.g. a CUDA error while the shared GPU is
short of memory). At most 200 starts, every exit is logged in
starts.jsonl. Ends when the trainer ends normally, when results/m2/m6/<tag>/STOP exists, or 10 h after the start.
Usage: <venv python> m6_run.py <tag> [arguments of m6_gpu_fvi.py]"""
import json
import os
import subprocess
import sys
import time

here = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(here, "results", "m2", "m6", sys.argv[1])
os.makedirs(d, exist_ok=True)
if os.path.exists(os.path.join(d, "STOP")):
    os.remove(os.path.join(d, "STOP"))
open(os.path.join(d, "supervisor-pid"), "w").write(str(os.getpid()))
end = time.time() + 9.95 * 3600
for k in range(200):
    left = (end - time.time()) / 3600
    if left < 0.05 or os.path.exists(os.path.join(d, "STOP")):
        break
    r = subprocess.run([sys.executable, "-u", os.path.join(here, "m6_gpu_fvi.py"), *sys.argv[1:], "--wall", f"{left:.3f}"], cwd=here)
    with open(os.path.join(d, "starts.jsonl"), "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "start": k, "exit_code": r.returncode}) + "\n")
    print("trainer exit code", r.returncode, "start", k, flush=True)
    if r.returncode == 0:
        break
    time.sleep(10)
