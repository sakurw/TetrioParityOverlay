"""Second amendment of 2026-12-24 to the formal test v4 (docs/ACCEPTANCE_V4_PLAN_20261224.md, section 11). Runs the frozen job job_v4.py, unchanged, with more room for the look-ahead of the net's inputs.
    v4_more_room.py pc                  this PC, from the last part backwards, with the job folder results/m2/acceptance-v4/here/v4; started again after a crash
    v4_more_room.py rent                the rented GPU as in v4_any_gpu.py (first amendment), its job started through this file; a session of ours that is open is used
    v4_more_room.py job <folder> [arguments of job_v4.py]        one run in a job folder (the rented GPU: /content/v4)
What differs from the frozen code, and nothing else:
1. m6_fast.CAP, the room for follow-up boards of one step, times 4
2. m6_fast.look_ahead is the same function with a counter: a step that needs more than the room is not read at all, and the search then stops with an error, so its part is never written
Why: with more follow-up boards than room, the kernel lookLocksK leaves places unwritten and lookRestK reads them: a memory error (part run15-139), or wrong inputs of the net. Boards, pieces, seeds, number of
games and counting are not touched. Where the old room was enough, the numbers are the same."""
import json
import os
import re
import runpy
import subprocess
import sys
import time

OLD = 4096 * 48 * 40


def more_room(times=4):
    """Changes the loaded m6_fast; returns a function: [steps, steps that needed more than the old room, largest need, steps over the new room]."""
    import m6_fast as F
    import torch
    assert F.CAP == OLD
    F.CAP = OLD * times
    count = torch.zeros(4, dtype=torch.int64, device=F.dev)

    def look_ahead(rows, hold, q, crit, out, sub=48, workers=1 << 16):
        K = F.kernels()
        child, some = (torch.empty(F.CAP, dtype=torch.int32, device=F.dev) for _ in range(2))
        for root in crit.split(F.ROOTS):
            r_ = len(root)
            mem = torch.empty(r_ * (4 + 72 + 48 + 2 * 48 * 11), dtype=torch.int32, device=F.dev)
            K("lookStartK", r_, rows, hold, root, r_, mem)
            for k in range(3):
                c = torch.zeros(4, dtype=torch.int32, device=F.dev)
                K("lookLocksK", r_ * 2 * (48 if k else 1), q, r_, k, mem, child, F.CAP, c[:1], F.ERR)
                n = c[0].long()                               # what the step needs, also when it does not fit
                count[0] += 1
                count[1] += n > OLD
                count[2] = torch.maximum(count[2], n)
                count[3] += n > F.CAP
                c[0] *= n <= F.CAP                            # does not fit: nothing is read
                K("lookRestK", workers, q, r_, k, mem, child, F.CAP, c[:1], c[1:2], some, c[2:3], workers)
                K("lookReachK", workers, q, r_, k, mem, some, c[2:3], c[3:], workers)
                K("lookNextK", r_, q, hold, 51, sub, F.LOG, len(F.LOG), r_, k, mem, out)
                if k < 2:
                    K("lookMoveK", r_ * 48, q, r_, k, mem)
    F.look_ahead = look_ahead
    return lambda: count.tolist()


def job(folder, args):
    os.chdir(folder)
    sys.path.insert(0, folder)
    sys.argv = ["job_v4.py", *args]
    import prelude  # noqa: F401
    import m6_fast
    import m6_refine_player2 as P2
    assert os.path.abspath(m6_fast.__file__).startswith(os.path.abspath(folder))
    need, search = more_room(), P2.Player.search

    def checked(self, *a, **k):
        r = search(self, *a, **k)
        if need()[3]:
            raise RuntimeError(f"OVERFLOW also with more room: {need()}")
        return r
    P2.Player.search = checked
    try:
        runpy.run_path(os.path.join(folder, "job_v4.py"), run_name="__main__")
    finally:
        try:
            print("look-ahead steps, over the old room, largest need, over the new room:", need(), "| old room", OLD, flush=True)
        except Exception:                                     # after a crash of the GPU nothing can be read
            pass


def pc():
    D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "m2", "acceptance-v4")
    J = os.path.join(D, "here", "v4")
    OUT, STOP, REC = os.path.join(J, "out"), os.path.join(D, "STOP"), os.path.join(D, "colab", "more-room-pc.json")
    inner = os.path.join(OUT, "STOP")
    parts = lambda: {f for f in os.listdir(OUT) if f.startswith("part-") and ".tmp" not in f}      # noqa: E731
    bad = 0
    while bad < 6 and not os.path.exists(STOP) and not os.path.exists(os.path.join(D, "games.done.json")):
        if os.path.exists(inner):
            os.remove(inner)
        old = parts()
        p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "job", J, "--back", "--theirs", os.path.join(D, "colab", "v4", "out")], env={**os.environ, "BUNDLE_GB": "6"}, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        while p.poll() is None:
            if os.path.exists(STOP) and not os.path.exists(inner):
                open(inner, "w").close()
            time.sleep(2)
        new = parts() - old
        have = json.load(open(REC)) if os.path.exists(REC) else []
        json.dump(sorted({*have, *new}), open(REC, "w"), indent=0)
        print(time.strftime("%H:%M:%S"), "job ended with", p.returncode, "new parts", len(new), flush=True)
        if p.returncode in (0, 3):
            break
        bad = 0 if new else bad + 1
        time.sleep(10)
    if os.path.exists(inner):
        os.remove(inner)


def rent():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    me = os.path.abspath(__file__)
    import v4_any_gpu as G
    for x in (["cat-file", "-e", "HEAD:benchmarks/colab/v4_more_room.py"], ["diff", "--quiet", "HEAD", "--", "benchmarks/colab/v4_more_room.py"]):
        assert subprocess.run(["git", "-C", G.REPO, *x], capture_output=True).returncode == 0, "commit this file first"
    at = re.search(r"\[%s\].*?Hardware: (\w+)" % G.Q.JOB, G.frozen_cli("sessions"))
    if at:
        G.ORDER = [at[1], *(x for x in G.ORDER if x != at[1])]
    launch = G.M.launch

    def start(session, job_, command):
        assert command == "job_v4.py"
        G.M.cli("upload", "-s", session, me, "/content/more_room.py")
        launch(session, job_, f"/content/more_room.py job /content/{job_}")
        G.now.update({"look-ahead room": "x 4"})
    G.M.launch = start
    G.main()


if __name__ == "__main__":
    if sys.argv[1:2] == ["job"]:
        job(os.path.abspath(sys.argv[2]), sys.argv[3:])
    elif sys.argv[1:] in (["pc"], ["rent"]):
        {"pc": pc, "rent": rent}[sys.argv[1]]()
    else:
        print(__doc__)
