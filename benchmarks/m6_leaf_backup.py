"""Runs m6_leaf_test.py only if the run that writes argv[1] ended without its last line. Usage: m6_leaf_backup.py <log> <pid file text> <nets...>"""
import os
import subprocess
import sys
import time

log, nets = sys.argv[1], sys.argv[2:]
done = lambda f: os.path.exists(f) and open(f, encoding="utf-8", errors="replace").read().count("true value of the best leaf - truth") >= 2 * len(nets)  # noqa: E731
last, since = -1, time.time()
while not done(log):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'leaf\\.py' }).Count"], capture_output=True, text=True)
    if r.stdout.strip() == "0":
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "m2", "m6", "leaf-test.log")
        subprocess.run([sys.executable, "-u", os.path.join(os.path.dirname(os.path.abspath(__file__)), "m6_leaf_test.py"), *nets], stdout=open(out, "w"), stderr=subprocess.STDOUT)
        break
    time.sleep(30)
print("done", flush=True)
