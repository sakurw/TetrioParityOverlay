"""The supplement on two machines: tp1 plays its parts forward, this PC the same bundle's parts from the last one backwards, until they meet. Parts of this PC are uploaded, tp1 skips them and builds the result.
    both_ways.py here <session>      plays here (GPU limit BUNDLE_GB, default 6; stop: a file STOP in results/m2/colab/here/supplement/out)
    both_ways.py watch <session>     copies the results of supplement and metrics every 10 minutes, writes supplement-play.npz, stops the session when both jobs have ended and its GPU is idle"""
import json
import os
import subprocess
import sys
import time

import remote as R

ROOT = os.path.join(R.OUT, "here", "supplement")
MINE, THEIRS, PLAY = os.path.join(ROOT, "out"), os.path.join(R.OUT, "supplement", "out"), os.path.join(R.OUT, "supplement-play.npz")
LOST = (RuntimeError, subprocess.TimeoutExpired, OSError, ValueError)
say = lambda *a: print(time.strftime("%H:%M"), *a, flush=True)  # noqa: E731
name = lambda k: f"part-{k:03d}.npz"  # noqa: E731


def again(f, *a, times=4):
    for i in range(times):
        try:
            return f(*a)
        except LOST as e:
            say("no contact", i + 1, str(e)[-120:].replace("\n", " "))
            time.sleep(30)


def send(session, k):
    p, t = os.path.join(MINE, name(k)), f"/content/here-{name(k)}"
    R.cli("upload", "-s", session, p, t)
    return R.there(session, f"""
assert hashlib.sha256(open('{t}','rb').read()).hexdigest() == '{R.sha(p)}'
q = '/content/supplement/out/{name(k)}'
new = not os.path.exists(q)
os.replace('{t}', q) if new else os.remove('{t}')
out('taken' if new else 'was there already')""")


def here(session):
    os.environ.setdefault("BUNDLE_GB", "6")
    for line in open(os.path.join(ROOT, "SHA256.txt")):
        h, f = line.rstrip("\n").split("  ", 1)
        assert R.sha(os.path.join(ROOT, f)) == h, "damaged file: " + f
    os.makedirs(MINE, exist_ok=True)
    sys.path.insert(0, ROOT)
    import job_supplement as J
    import numpy as np
    import torch
    S, G, n = J.S, J.GAMES, len(J.S["rows"])
    parts, P = np.array_split(np.arange(n), -(-n // J.PER)), lambda x: torch.from_numpy(x.astype(np.int64)).to(J.C.dev)  # noqa: E731
    player = J.P2.Player()
    for part in reversed(range(len(parts))):
        f, i = os.path.join(MINE, name(part)), parts[part]
        if not os.path.exists(f):
            s = again(R.state, session, "supplement")
            done = {os.path.basename(x) for x in (s["files"] if s else os.listdir(THEIRS))}
            at = next((k for k in range(len(parts)) if name(k) not in done), len(parts))     # tp1 is playing this one
            if part <= at:
                say("met at part", at)
                break
            t, ep = time.time(), np.repeat(i, G)                    # from here as job_supplement.main
            seq = np.concatenate([S["win"][ep][:, :1], J.C.make_sequences(P(S["bag"][ep]), P(S["win"][ep][:, 1:]), J.P2.CAP + 8, 260_000 + part)[0].cpu().numpy()], 1)
            player.rng = np.random.default_rng([26, part])
            k = J.play(player, S["rows"][ep].astype(np.int16), S["hold"][ep].astype(np.int64), S["bag"][ep].astype(np.int64), seq).reshape(len(i), G)
            np.savez(f + ".tmp.npz", index=i, reached=k.astype(np.uint8))
            os.replace(f + ".tmp.npz", f)
            say(json.dumps({"part": part, "ms per game": round(1000 * (time.time() - t) / k.size, 1)}))
        say("part", part, "on the session:", again(send, session, part))
    say("ended")


def finish():
    """Hashes, completeness, whose part is whose; then the play file."""
    import numpy as np
    d = os.path.dirname(THEIRS)
    out = subprocess.run([sys.executable, os.path.join(R.HERE, "build_bundle.py"), "collect", d, PLAY], capture_output=True, text=True)
    say("collect", out.returncode, (out.stdout + out.stderr)[-400:].strip())
    n = -(-len(np.load(os.path.join(ROOT, "data", "states.npz"))["rows"]) // 8)
    x = [np.load(os.path.join(THEIRS, name(k))) for k in range(n)]
    w = np.concatenate([y["reached"] for y in x])
    r = np.load(os.path.join(THEIRS, "result.npz"))
    same = [k for k in range(n) if os.path.exists(os.path.join(MINE, name(k))) and R.sha(os.path.join(MINE, name(k))) == R.sha(os.path.join(THEIRS, name(k)))]
    ok = out.returncode == 0 and (np.concatenate([y["index"] for y in x]) == np.arange(len(w))).all() and (np.stack([(w >= k).sum(1) for k in range(1, 6)], 1) == r["wins"]).all() and (r["games"] == w.shape[1]).all()
    say("SUPPLEMENT", "COMPLETE" if ok else "NOT COMPLETE", "states", *w.shape, "| parts played on this PC", same, "| play file", R.sha(PLAY) if ok else None)


def watch(session):
    ended, bad, idle, collected = {}, 0, 0, False
    while True:
        try:
            for job in ("supplement", "metrics"):
                if not ended.get(job):
                    s, new = R.pull(session, job)
                    if not s["running"]:
                        R.pull(session, job)                        # the last files, after the job has ended
                        ended[job] = True
                        say(job, "ENDED", s["log"][-600:])
                    say(job, "files", len(s["files"]), "new", new, "gpu", s["gpu"], "|", s["log"].strip().splitlines()[-1][:200] if s["log"].strip() else "")
            if ended.get("supplement") and not collected:
                collected = True
                try:
                    finish()
                except Exception as e:                              # the session must still be stopped later
                    say("SUPPLEMENT NOT COMPLETE", repr(e))
            b, bad = R.balance(), 0
            busy = [int(x) for x in R.there(session, "import time\nu=[]\nfor _ in range(10):\n    u.append(subprocess.run('nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits', shell=True, capture_output=True, text=True).stdout.strip())\n    time.sleep(2)\nout(u)")] if len(ended) == 2 else [100]
            idle = idle + 1 if max(busy) < 5 else 0
            say("units", b, "ended", sorted(ended), "idle looks", idle)
            if b < R.LEAST or idle >= 2:                            # two looks: work of somebody else on the session is not cut off
                say("session stopped:", R.cli("stop", "-s", session).strip()[-150:])
                return
        except LOST as e:
            bad += 1
            say("no contact", bad, str(e)[-150:].replace("\n", " "))
            if bad >= 12:
                sys.exit("the session does not answer; results so far are here")
        time.sleep(120 if len(ended) == 2 or bad else 600)


if __name__ == "__main__":
    {"here": here, "watch": watch}[sys.argv[1]](sys.argv[2])
