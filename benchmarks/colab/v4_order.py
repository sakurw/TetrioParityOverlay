"""Third amendment of 2026-12-24 to the formal test v4 (docs/ACCEPTANCE_V4_PLAN_20261224.md, section 12): only the order in which the two machines play the parts.
    v4_order.py pc        this PC from the first part on (player B first), started again after a crash; parts copied from the rented GPU are not played
    v4_order.py rent      the rented GPU from the last part backwards; it gets the names of the parts that are finished on this PC and does not play them
    v4_order.py tidy      before the merge: where both machines made a part, the first one written on this PC's disk stays, the other goes to colab/unused
    v4_order.py test      the list and tidy with made-up folders
Everything goes through the committed v4_more_room.py and the frozen job_v4.py with its own options --back and --theirs."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.path.dirname(HERE), "results", "m2", "acceptance-v4")
J = os.path.join(D, "here", "v4")
OUT, THEIRS, UNUSED, STOP = os.path.join(J, "out"), os.path.join(D, "colab", "v4", "out"), os.path.join(D, "colab", "unused"), os.path.join(D, "STOP")


def parts(d):
    return sorted(f for f in os.listdir(d) if f.startswith("part-") and f.endswith(".npz") and ".tmp" not in f) if os.path.isdir(d) else []


def pc():
    rec, inner, bad = os.path.join(D, "colab", "more-room-pc.json"), os.path.join(OUT, "STOP"), 0
    while bad < 6 and not os.path.exists(STOP) and not os.path.exists(os.path.join(D, "games.done.json")):
        if os.path.exists(inner):
            os.remove(inner)
        old = set(parts(OUT))
        p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "v4_more_room.py"), "job", J, "--theirs", THEIRS], env={**os.environ, "BUNDLE_GB": "6"}, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        while p.poll() is None:
            if os.path.exists(STOP) and not os.path.exists(inner):
                open(inner, "w").close()
            time.sleep(2)
        new = set(parts(OUT)) - old
        have = json.load(open(rec)) if os.path.exists(rec) else []
        json.dump(sorted({*have, *new}), open(rec, "w"), indent=0)
        print(time.strftime("%H:%M:%S"), "job ended with", p.returncode, "new parts", len(new), flush=True)
        if p.returncode in (0, 3):
            break
        bad = 0 if new else bad + 1
        time.sleep(10)
    if os.path.exists(inner):
        os.remove(inner)


def done_list(names):
    """Code for the rented machine: empty files with the names of the finished parts. No result leaves this PC."""
    assert all(n.replace("-", "").replace(".", "").isalnum() for n in names)
    return f"""
import shutil
shutil.rmtree('/content/done', ignore_errors=True)
os.makedirs('/content/done')
for f in {names!r}:
    open('/content/done/' + f, 'w').close()
out(len(os.listdir('/content/done')))"""


def rent():
    sys.path.insert(0, HERE)
    import v4_any_gpu as G
    import v4_more_room as W
    for f in ("benchmarks/colab/v4_order.py", "docs/ACCEPTANCE_V4_PLAN_20261224.md"):
        assert subprocess.run(["git", "-C", G.REPO, "cat-file", "-e", "HEAD:" + f]).returncode == 0 and subprocess.run(["git", "-C", G.REPO, "diff", "--quiet", "HEAD", "--", f]).returncode == 0, "commit first: " + f
    launch = G.M.launch

    def start(session, job, command):
        assert command == f"/content/more_room.py job /content/{job}"
        names = parts(OUT)
        n = G.M.there(session, done_list(names))
        assert n == len(names)
        launch(session, job, command + " --back --theirs /content/done")
        G.now.update(order="backward", left_out=n)
    G.M.launch = start                                        # v4_more_room.rent calls this one
    W.rent()


def tidy(here=OUT, theirs=THEIRS, unused=UNUSED):
    both = sorted(set(parts(here)) & set(parts(theirs)))
    out = []
    for f in both:
        x, y = os.path.join(here, f), os.path.join(theirs, f)
        late = y if os.path.getmtime(x) <= os.path.getmtime(y) else x
        q = os.path.join(unused, "pc" if late == x else "rented")
        os.makedirs(q, exist_ok=True)
        shutil.move(late, os.path.join(q, f))
        out.append((f, "of this PC" if late == y else "of the rented GPU"))
    print("made by both machines:", len(both), "| kept, by the time of writing alone:", out, flush=True)
    return out


def test():
    t = tempfile.mkdtemp()
    a, b, u = (os.path.join(t, x) for x in "abu")
    os.makedirs(a), os.makedirs(b)
    for d, f, m in ((a, "part-run15-001.npz", 100), (b, "part-run15-001.npz", 200), (a, "part-run15-002.npz", 300), (b, "part-run15-002.npz", 200), (a, "part-B-000.npz", 1), (a, "part-B-001.npz.tmp.npz", 1), (b, "part-run15-003.npz", 1)):
        open(os.path.join(d, f), "w").write(d)
        os.utime(os.path.join(d, f), (m, m))
    assert parts(a) == ["part-B-000.npz", "part-run15-001.npz", "part-run15-002.npz"]
    assert [x[1] for x in tidy(a, b, u)] == ["of this PC", "of the rented GPU"]
    assert parts(a) == ["part-B-000.npz", "part-run15-001.npz"] and parts(b) == ["part-run15-002.npz", "part-run15-003.npz"] and not tidy(a, b, u)
    got, done = [], os.path.join(t, "done").replace("\\", "/")
    exec("import os\n" + done_list(["part-run15-199.npz", "part-B-000.npz"]).replace("/content/done", done), {"out": got.append})
    assert got == [2] and sorted(os.listdir(done)) == ["part-B-000.npz", "part-run15-199.npz"]
    shutil.rmtree(t)
    print("test ok: list, unfinished files left out, first written stays")


if __name__ == "__main__":
    if sys.argv[1:] and sys.argv[1] in ("pc", "rent", "tidy", "test"):
        {"pc": pc, "rent": rent, "tidy": tidy, "test": test}[sys.argv[1]]()
    else:
        print(__doc__)
