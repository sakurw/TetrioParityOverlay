"""Runs a job so that a session may die at any time: self check first, results are copied to a safe folder every minute, and what is there already is taken back at the start.
    python start.py --safe /content/drive/MyDrive/<folder> [--hours 11.5] <command of the job, see README.txt>
Only files are copied, by name and size; the job continues from its own finished parts. At --hours a STOP file ends the job between two steps. The bundle's own files are checked against SHA256.txt."""
import hashlib
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
KEEP = [x.strip() for x in open(os.path.join(ROOT, "KEEP.txt")) if x.strip()]       # folders with results


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def copy(a, b):
    """New or changed files of a -> b, each complete before it gets its name."""
    n = 0
    for d, _, fs in os.walk(a):
        for f in fs:
            p = os.path.join(d, f)
            if ".tmp" in f or f == "STOP":
                continue
            q = os.path.join(b, os.path.relpath(p, a))
            try:
                s = os.stat(p)
                if os.path.exists(q) and os.stat(q).st_size == s.st_size and os.stat(q).st_mtime >= s.st_mtime - 2:
                    continue
                os.makedirs(os.path.dirname(q), exist_ok=True)
                shutil.copy2(p, q + ".part")
                os.replace(q + ".part", q)
                n += 1
            except FileNotFoundError:
                pass
    return n


def main():
    a = sys.argv[1:]
    take = lambda k, d: (lambda i: (a.pop(i), a.pop(i))[1])(a.index(k)) if k in a else d  # noqa: E731
    safe, hours = take("--safe", ""), float(take("--hours", "11.5"))
    if not safe or not a:
        sys.exit(__doc__)
    for line in open(os.path.join(ROOT, "SHA256.txt")):
        h, f = line.rstrip("\n").split("  ", 1)
        if sha(os.path.join(ROOT, f)) != h:
            sys.exit("damaged file: " + f)
    for k in KEEP:
        os.makedirs(os.path.join(ROOT, k), exist_ok=True)
        if os.path.isdir(os.path.join(safe, k)):
            print("taken back:", copy(os.path.join(safe, k), os.path.join(ROOT, k)), "files of", k, flush=True)
    if subprocess.call([sys.executable, "-u", os.path.join(ROOT, "selfcheck.py")]):
        sys.exit("the self check failed: nothing is started")
    t, end = time.time(), None
    p = subprocess.Popen([sys.executable, "-u", *a], cwd=ROOT)
    while end is None:
        try:
            end = p.wait(60)
        except subprocess.TimeoutExpired:
            pass
        if (time.time() - t) / 3600 > hours:
            for k in KEEP:
                open(os.path.join(ROOT, k, "STOP"), "w").close()
        for k in KEEP:
            copy(os.path.join(ROOT, k), os.path.join(safe, k))
    with open(os.path.join(safe, "RESULT-SHA256.txt"), "w") as f:
        for k in KEEP:
            for d, _, fs in os.walk(os.path.join(safe, k)):
                f.writelines(f"{sha(os.path.join(d, x))}  {os.path.relpath(os.path.join(d, x), safe).replace(os.sep, '/')}\n" for x in sorted(fs))
    for k in KEEP:
        if os.path.exists(os.path.join(ROOT, k, "STOP")):
            os.remove(os.path.join(ROOT, k, "STOP"))
    print("job ended with code", end, flush=True)
    sys.exit(end)


if __name__ == "__main__":
    main()
