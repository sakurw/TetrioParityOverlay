"""Jobs on a rented Colab GPU from this PC, without Google Drive (docs/COLAB_JOBS_20261224.md). Only sessions given by name are touched; nothing is ever bought.
    remote.py launch <session> <job> <command of the job ...>     upload the bundle, unpack it, take back results that are here already, start detached
    remote.py watch <session> <job> [--every 600] [--keep]                 copies new results to results/m2/colab/<job>/ (hashes checked), prints counts; ends with the job, then stops the session
    remote.py pull <session> <job>                                one copy              remote.py state <session> <job>       log tail, GPU, is it running
    remote.py halt <session> <job>                                STOP file: the job ends at its next step; launch continues it
watch stops the session when the job has ended (after the last copy; not with --keep, when others share it) and stops it as well when the balance is below 250 units."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "m2", "colab")
CLI = os.environ.get("COLAB_CLI", os.path.join(os.path.expanduser("~"), ".venvs", "colab-cli", "Scripts", "colab.exe"))
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8"}
LEAST = 250


def cli(*a, timeout=900):
    r = subprocess.run([CLI, *a], capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV, timeout=timeout, creationflags=0x08000000 if os.name == "nt" else 0)
    if r.returncode:
        raise RuntimeError(f"colab {a[0]}: {(r.stdout + r.stderr)[-400:]}")
    return r.stdout


def there(session, code, timeout=300):
    """Runs python code in the session; it prints one JSON line that starts with @@."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write("import json,os,subprocess,hashlib\ndef out(x):\n    print('@@'+json.dumps(x))\n" + code)
    try:
        t = cli("exec", "-s", session, "--timeout", str(timeout), "-f", f.name, timeout=timeout + 120)
    finally:
        os.remove(f.name)
    m = [x for x in t.splitlines() if "@@" in x]
    if not m:
        raise RuntimeError("no answer: " + t[-400:])
    return json.loads(m[-1].split("@@", 1)[1])


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def balance():
    return float(re.search(r"balance:\s*([\d.,]+)", cli("usage"))[1].replace(",", ""))


LIST = """
S = {}
d = '/content/safe/%s'
for a, _, fs in os.walk(d):
    for f in fs:
        p = os.path.join(a, f)
        if not f.endswith('.part') and f != 'state.json':
            S[os.path.relpath(p, d)] = [os.path.getsize(p), hashlib.sha256(open(p, 'rb').read()).hexdigest()]
run = subprocess.run(['pgrep', '-f', 'start.py --safe /content/safe/%s '], capture_output=True, text=True).stdout.split()
log = open('/content/%s.log').read()[-3000:] if os.path.exists('/content/%s.log') else ''
gpu = subprocess.run('nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
out({'files': S, 'running': bool(run), 'log': log, 'gpu': gpu})
"""


def state(session, job):
    return there(session, LIST % (job, job, job, job))


def pull(session, job):
    s, new = state(session, job), 0
    for f, (size, h) in s["files"].items():
        p = os.path.join(OUT, job, *f.split("/"))
        if os.path.exists(p) and os.path.getsize(p) == size and sha(p) == h:
            continue
        os.makedirs(os.path.dirname(p), exist_ok=True)
        cli("download", "-s", session, f"/content/safe/{job}/{f}", p + ".part")
        if sha(p + ".part") != h:                                   # it changed while it was copied: next time
            os.remove(p + ".part")
            continue
        os.replace(p + ".part", p)
        new += 1
    return s, new


def launch(session, job, command):
    if balance() < LEAST:
        sys.exit("balance below 250 units")
    b = os.path.join(OUT, job + ".tar.gz")
    cli("upload", "-s", session, b, f"/content/{job}.tar.gz")
    back = [os.path.relpath(os.path.join(a, f), os.path.join(OUT, job)).replace(os.sep, "/") for a, _, fs in os.walk(os.path.join(OUT, job)) for f in fs if not f.endswith(".part") and f != "RESULT-SHA256.txt"]
    dirs = sorted({os.path.dirname(f) for f in back})
    r = there(session, f"""
assert hashlib.sha256(open('/content/{job}.tar.gz','rb').read()).hexdigest() == '{sha(b)}'
assert not subprocess.run(['pgrep', '-f', 'start.py --safe /content/safe/{job} '], capture_output=True, text=True).stdout.split(), 'this job is running'
subprocess.run('rm -rf /content/{job} && tar xzf /content/{job}.tar.gz -C /content', shell=True, check=True)
for d in {['', *dirs]!r}:
    os.makedirs(os.path.join('/content/safe/{job}', d), exist_ok=True)
out('ok')""")
    for f in back:
        cli("upload", "-s", session, os.path.join(OUT, job, *f.split("/")), f"/content/safe/{job}/{f}")
    r = there(session, f"""
p = subprocess.Popen('cd /content/{job} && BUNDLE_GB={os.environ.get('BUNDLE_GB', '')} nohup python -u start.py --safe /content/safe/{job} --hours 11.5 {command} > /content/{job}.log 2>&1 &', shell=True, start_new_session=True)
out('started')""")
    print(r, "taken back:", len(back), "files", flush=True)


def watch(session, job, every, keep):
    bad = 0
    while True:
        time.sleep(every)
        try:
            s, new = pull(session, job)
            bad = 0
        except (RuntimeError, subprocess.TimeoutExpired) as e:      # a broken connection, or the session is gone
            bad += 1
            print(time.strftime("%H:%M"), "no contact", bad, str(e)[:150], flush=True)
            if bad >= 4:
                sys.exit("the session does not answer: start again with launch, the results so far are here")
            continue
        last = [x for x in s["log"].splitlines() if x.strip()][-1:]
        b = balance()
        print(time.strftime("%H:%M"), "files", len(s["files"]), "new", new, "gpu", s["gpu"], "running", s["running"], "units", b, "|", *last, flush=True)
        if not s["running"] or b < LEAST:
            pull(session, job)
            if keep and b >= LEAST:
                print("job ended; the session stays (others use it)", flush=True)
            else:
                print("job ended" if not s["running"] else "balance below 250", "- the session is stopped:", cli("stop", "-s", session).strip()[-100:], flush=True)
            print("\n".join(s["log"].splitlines()[-6:]))
            return


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) < 3:
        sys.exit(__doc__)
    if a[0] == "launch":
        launch(a[1], a[2], " ".join(a[3:]))
    elif a[0] == "watch":
        watch(a[1], a[2], int(a[a.index("--every") + 1]) if "--every" in a else 600, "--keep" in a)
    elif a[0] == "pull":
        print(pull(a[1], a[2])[1], "new files")
    elif a[0] == "halt":
        print(there(a[1], f"""
for k in open('/content/{a[2]}/KEEP.txt').read().split():
    open(os.path.join('/content/{a[2]}', k, 'STOP'), 'w').close()
out('STOP written')"""))
    elif a[0] == "state":
        s = state(a[1], a[2])
        print("running", s["running"], "gpu", s["gpu"], "files", len(s["files"]), "\n" + s["log"][-1500:])
