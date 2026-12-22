"""Runs the jobs of the network study one after the other, so that only ONE process uses the GPU (<= 1.5 GB with its CUDA context).
Usage: <venv python> m6_netstudy_run.py <jobs.txt>      one command line per job (m6_netstudy_*.py arguments); lines can be appended while running.
Graceful stop: file STOP-all in results/m2/m6-netstudy (the running job sees it too and ends by itself; nothing is killed)."""
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "m2", "m6-netstudy")
done = 0
while not os.path.exists(os.path.join(OUT, "STOP-all")):
    jobs = [j.strip() for j in open(sys.argv[1], encoding="utf-8") if j.strip() and not j.startswith("#")]
    if done >= len(jobs):
        time.sleep(10)
        continue
    a = shlex.split(jobs[done])
    for attempt in range(3):                                          # the shared move generator sometimes fails with an illegal address
        t = time.time()
        with open(os.path.join(OUT, "run.out"), "a", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, "-u", *a], cwd=HERE, env={**os.environ, "NS_GB": "1.0"}, stdout=f, stderr=subprocess.STDOUT, creationflags=0x08000000).returncode
        print(time.strftime("%H:%M:%S"), "exit", r, round(time.time() - t), "s:", jobs[done], flush=True)
        if r == 0 or os.path.exists(os.path.join(OUT, "STOP-all")):
            break
        time.sleep(5)
    done += 1
