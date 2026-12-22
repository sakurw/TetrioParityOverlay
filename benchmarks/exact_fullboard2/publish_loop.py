"""Publishes new label files under new names while the label runs work: every <minutes> a labels-v<k>.npz and a w-labels-v<k>.npz
with k counting up (readers reload on a new name). Stops when results/m2/exact-labels/STOP_PUBLISH exists or nothing grew twice.

    python publish_loop.py <first version number> [minutes]
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "m2", "exact-labels")
k, minutes = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 30
size = lambda: sum(os.path.getsize(os.path.join(OUT, f)) for f in ("labels.tsv", "w-labels.tsv") if os.path.exists(os.path.join(OUT, f)))  # noqa: E731
last, idle = size(), 0
while not os.path.exists(os.path.join(OUT, "STOP_PUBLISH")) and idle < 2:
    time.sleep(minutes * 60)
    now = size()
    idle = idle + 1 if now == last else 0
    last = now
    if idle:
        continue
    for script in ("labels_build.py", "w_build.py"):
        r = subprocess.run([sys.executable, os.path.join(HERE, script), f"v{k}"], capture_output=True, text=True)
        open(os.path.join(OUT, "publish.log"), "a").write(f"{time.strftime('%H:%M')} {script} v{k} exit {r.returncode} {r.stdout[-300:] if script == 'w_build.py' else ''}{r.stderr[-300:]}\n")
    k += 1
