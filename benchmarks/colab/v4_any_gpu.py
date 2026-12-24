"""Amendment of 2026-12-24 to the formal test v4 (docs/ACCEPTANCE_V4_PLAN_20261224.md, section 10): the rented GPU may be another type than L4. Runs the "colab" command of the frozen pack, unchanged.
    v4_any_gpu.py          asks for L4, A100, G4, H100, T4 in this order until one is given; again after a session was lost; ends when all parts exist, on STOP or when the run of v4 has ended
    v4_any_gpu.py test     the replaced calls with a made-up Colab; asks for nothing
What differs from the frozen code, and nothing else:
1. the call "new --gpu L4" is tried with the other types too; other types than L4 only after the amendment and this file are committed
2. before parts of a session are copied, its log must hold the passed self check (selfcheck.py of the pack against reference.npz); a type that failed is not asked for again
3. results/m2/acceptance-v4/colab/gpu-types.json: for every copied part the type asked for, the name of the GPU, its self check and the units per hour
Batch sizes and memory are not changed: a job needs under 4 GB. One session at a time, the limit of 250 units and the end of a session are those of the frozen code."""
import glob
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(REPO, "benchmarks", "results", "m2", "acceptance-v4")
ORDER, MARK = ["L4", "A100", "G4", "H100", "T4"], "## 10. 追補"
TESTING = sys.argv[1:] == ["test"]
sys.path.insert(0, os.path.join(D, "pack", "benchmarks"))
sys.argv = ["acceptance_v4.py"]
import acceptance_v4 as Q

assert Q.IN_PACK and Q.D == D
Q.frozen()                                                    # the pack is unchanged
M = Q.bundle_tools()[1]
RECORD = os.path.join(D, "colab", "gpu-types.json")
frozen_cli, frozen_pull = M.cli, M.pull
now, failed = {}, set()
say = lambda *x: print(time.strftime("%H:%M"), *x, flush=True)      # noqa: E731


def committed():
    git = lambda *x: subprocess.run(["git", "-C", REPO, *x], capture_output=True, text=True, encoding="utf-8")      # noqa: E731
    files = ["docs/ACCEPTANCE_V4_PLAN_20261224.md", "benchmarks/colab/v4_any_gpu.py"]
    return MARK in git("show", "HEAD:" + files[0]).stdout and git("cat-file", "-e", "HEAD:" + files[1]).returncode == 0 and not git("status", "--porcelain", "--", *files).stdout


def cli(*a, **k):
    if a[:1] != ("new",):
        return frozen_cli(*a, **k)
    assert a[-2:] == ("--gpu", "L4")
    now.clear()
    types, last = [x for x in (ORDER if committed() else ORDER[:1]) if x not in failed], RuntimeError("no type left")
    for x in types:
        try:
            r = frozen_cli(*a[:-1], x, **k)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            last = e
            say(x, "not given")
            if Q.JOB not in frozen_cli("sessions"):
                continue
            r = "found in the list of sessions"               # the answer was lost, the session exists
        now.update(asked=x)
        say("GOT", x)
        return r
    raise last


CHECK = """
t = open('/content/%s.log').read() if os.path.exists('/content/%s.log') else ''
i, j = t.find('{'), t.find('\\n}')
gpu = subprocess.run('nvidia-smi --query-gpu=name --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
out({'gpu': gpu, 'check': json.loads(t[i:j + 2]) if 0 <= i < j else None, 'failed': 'the self check failed' in t})
"""


def pull(session, job):
    if "check" not in now:
        x = M.there(session, CHECK % (job, job))
        if x["failed"] or x["check"] and not x["check"]["passed"]:
            failed.add(now.get("asked"))
            say("SELF CHECK FAILED on", x["gpu"], "- no part of it is used", json.dumps(x["check"]))
        elif x["check"]:
            now.update(gpu=x["gpu"], check=x["check"], usage=" ".join(frozen_cli("usage").split()))
            say("self check passed:", json.dumps(now))
        else:                                                 # not there yet: nothing is copied
            return M.state(session, job) | {"files": {}}, 0
    if "check" not in now:
        return M.state(session, job) | {"files": {}}, 0
    old = set(os.listdir(Q.THEIRS)) if os.path.isdir(Q.THEIRS) else set()
    s, n = frozen_pull(session, job)
    new = [f for f in sorted(os.listdir(Q.THEIRS)) if f not in old and f.startswith("part-") and f.endswith(".npz")] if os.path.isdir(Q.THEIRS) else []
    if new:
        J = json.load(open(RECORD)) if os.path.exists(RECORD) else {}
        J |= {f: {"time": time.strftime("%Y-%m-%d %H:%M"), **now} for f in new}
        Q.write(RECORD, J)
    return s, n


M.cli, M.pull = cli, pull


def main():
    lines = lambda: subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\").CommandLine"], capture_output=True, text=True, errors="replace").stdout      # noqa: E731
    while True:
        c = lines()
        if "acceptance_v4.py colab" in c:                     # an attempt of the frozen command itself is still running
            time.sleep(10)
            continue
        if not Q.missing() or os.path.exists(Q.STOP) or Q.is_done("games") or "acceptance_v4.py run" not in c:
            return say("ended; parts missing:", len(Q.missing()))
        Q.colab()
        time.sleep(30)


def test():
    global frozen_cli, committed
    calls = []

    def fake(*a, **k):
        calls.append(a)
        if a[0] == "new" and a[-1] != "G4":
            raise RuntimeError("no capacity")
        return "none"
    frozen_cli, committed = fake, lambda: False
    try:
        cli("new", "-s", "v4", "--gpu", "L4")
        raise SystemExit("BAD")
    except RuntimeError:
        assert [x[-1] for x in calls if x[0] == "new"] == ["L4"]
    calls.clear()
    committed = lambda: True
    failed.add("A100")
    cli("new", "-s", "v4", "--gpu", "L4")
    assert [x[-1] for x in calls if x[0] == "new"] == ["L4", "G4"] and now == {"asked": "G4"}
    assert all(x[:4] == ("new", "-s", "v4", "--gpu") for x in calls if x[0] == "new")
    M.state = lambda s, j: {"files": {"out/part-B-000.npz": 0}, "running": True, "log": "", "gpu": ""}
    for answer, bad in (({"gpu": "x", "check": None, "failed": False}, False), ({"gpu": "x", "check": {"passed": False}, "failed": True}, True)):
        M.there = lambda *a, answer=answer: answer
        assert pull("v4", "v4")[0]["files"] == {} and ("G4" in failed) == bad
    print("test ok: order, commit first, failed types left out, nothing copied without a passed self check")


if __name__ == "__main__":
    test() if TESTING else main()
