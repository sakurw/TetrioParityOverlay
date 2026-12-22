"""Compare GpuMoveGen with `EdgeVerify fullboard-expand` child by child, then measure throughput of both.

    python verify.py <EdgeVerify.exe> <tmp dir> <out.json> [--pool N] [--stress N] [--walk N] [--seed S] [--threads T]
                     [--gb G] [--skip-throughput 1]      (GPU memory limit; the throughput part needs about 3 GB)

EdgeVerify.exe must be a fresh build (corrected Core): dotnet build tools/EdgeVerify -c Release -o <scratch>.
Every board is expanded for all 7 pieces (hold 7 = empty, bag 127; the C# "hold the piece" rows are dropped).
Exact comparison of the sorted records (board, piece, kind, maxY, all 40 after rows): no hashing. `lines` has no C#
column and is checked against the cell count. Groups:
  states   all of fullboard-states-100k.bin           pool     random distinct rows of m5b-pool-1000000-boards.bin
  walk     boards met in random GPU self-play (hold ignored) from the empty board and from pool boards
  stress   synthetic: random garbage, caves, near-full rows, T slots, full rows, and cells at rows 20..39 (40-row input)
A control run with EDGEVERIFY_IKICK_LEGACY=1 must show differences for I only.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(HERE))
from gpu_movegen import GpuMoveGen, tables  # noqa: E402

args = sys.argv[1:]
EXE, TMP, OUT = args[:3]


def opt(name, default):
    return int(args[args.index(name) + 1]) if name in args else default


POOL, STRESS, WALK = opt("--pool", 200_000), opt("--stress", 100_000), opt("--walk", 100_000)
SEED, THREADS, CHUNK = opt("--seed", 20261222), opt("--threads", 12), 20_000
M2 = os.path.join(ROOT, "benchmarks", "results", "m2")
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"),
               ("bag", "<i2"), ("rows", "<u2", 40)])
torch.set_num_threads(min(THREADS, 12))
if "--gb" in args:
    torch.cuda.set_per_process_memory_fraction(float(args[args.index("--gb") + 1]) * 2**30 / torch.cuda.get_device_properties(0).total_memory)
dev = torch.device("cuda")
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


def csharp(boards, legacy=False):
    """Returns owner, records (action 0 only), and the C# timing line."""
    rec = np.zeros(len(boards), REC)
    rec["rows"], rec["hold"], rec["bag"] = boards, 7, 127
    src, dst = (os.path.join(TMP, f"gpu-movegen-{os.getpid()}.{e}") for e in ("in", "out"))
    rec.tofile(src)
    env = {k: v for k, v in os.environ.items() if not k.startswith("EDGEVERIFY_")}
    if legacy:
        env["EDGEVERIFY_IKICK_LEGACY"] = "1"
    t = time.time()
    run = subprocess.run([EXE, "fullboard-expand", src, dst, str(THREADS)], capture_output=True, text=True, env=env)
    if run.returncode:
        raise RuntimeError(f"EdgeVerify exit code {run.returncode}: {run.stderr[-500:]}")
    wall = time.time() - t
    data = np.fromfile(dst, np.uint8)
    os.remove(src), os.remove(dst)
    assert data[:4].tobytes() == b"FBX1" and np.frombuffer(data[4:16].tobytes(), "<i4").tolist() == [1, len(boards), 88]
    cnt, keep, pos = np.zeros(len(boards), np.int64), np.ones(len(data), bool), 16
    keep[:16] = False
    for k in range(len(boards)):
        i, c = np.frombuffer(data[pos:pos + 8].tobytes(), "<i4")
        assert i == k
        cnt[k] = c
        keep[pos:pos + 8] = False
        pos += 8 + 88 * int(c)
    assert pos == len(data)
    ch = data[keep].view(CH)
    own = np.repeat(np.arange(len(boards)), cnt)
    use = ch["action"] == 0
    seconds = float(run.stdout.split("expandSeconds=")[1].split()[0])
    return own[use], ch[use], seconds, wall


def table(job, kind, maxy, rows):
    t = np.empty((len(job), 11), np.uint64)
    t[:, 0] = job.astype(np.uint64) << np.uint64(16) | kind.astype(np.uint64) << np.uint64(8) | maxy.astype(np.uint8).astype(np.uint64)
    t[:, 1:] = np.ascontiguousarray(rows).view(np.uint64).reshape(len(job), 10)
    return t[np.lexsort(t.T[::-1])]


def rows_as_set(t):
    return set(map(bytes, t))


def gpu(gen, boards, h):
    n = len(boards)
    b = torch.from_numpy(boards[:, :h].astype(np.int16)).to(dev)
    c = gen.expand(b, torch.arange(7, device=dev).repeat(n), torch.arange(n, device=dev).repeat_interleave(7))
    rows = np.zeros((len(c), 40), np.uint16)
    rows[:, :h] = c.rows.cpu().numpy().astype(np.uint16)
    owner = c.owner.cpu().numpy().astype(np.int64)
    assert (np.bincount(owner, minlength=7 * n) == c.count.cpu().numpy()).all() and (np.diff(owner) >= 0).all()
    return owner, c.kind.cpu().numpy(), c.maxy.cpu().numpy(), c.lines.cpu().numpy(), rows, c.pose.cpu().numpy().astype(np.int64)


CELLS = np.array([[tables.cells(p, r) for r in range(4)] for p in range(7)])


def pose_ok(boards, owner, maxy, lines, rows, pose):
    """The reported pose placed on the parent must give the child (checked for children without a clear)."""
    m = lines == 0
    p, b = owner[m] % 7, owner[m] // 7
    xy = CELLS[p, pose[m] & 3] + np.stack([(pose[m] >> 2 & 15) - 4, (pose[m] >> 6 & 63) - 4], 1)[:, None]
    after = boards[b].astype(np.uint16)
    for c in range(4):
        after[np.arange(len(b)), xy[:, c, 1]] |= (1 << xy[:, c, 0]).astype(np.uint16)
    return bool((after == rows[m]).all() and (xy[:, :, 1].max(1) == maxy[m]).all())


def compare(gen, name, boards, heights, result, legacy=False):
    boards = boards.astype(np.uint16)
    g = {"boards": len(boards), "board_pieces": 7 * len(boards), "children_csharp": 0, "children_gpu": 0, "board_pieces_mismatched": 0,
         "children_only_csharp": 0, "children_only_gpu": 0, "lines_errors": 0, "pose_errors": 0, "csharp_duplicates": 0, "gpu_duplicates": 0,
         "mismatched_pieces": {}, "kinds": [0] * 5, "mini_by_lines": [0] * 41, "boards_with_t_spin": 0, "dead_board_pieces_non_t": 0,
         "max_height_histogram": np.bincount(np.where(boards.any(1), 40 - (boards[:, ::-1] != 0).argmax(1), 0), minlength=41).tolist(),
         "boards_with_covered_hole": 0, "input_rows": heights}
    pop = np.bitwise_count(boards).sum(1).astype(np.int64)
    roofed = np.bitwise_or.accumulate(boards[:, ::-1], 1)[:, ::-1]
    g["boards_with_covered_hole"] = int(((roofed & ~boards) != 0).any(1).sum())
    for at in range(0, len(boards), CHUNK):
        b = boards[at:at + CHUNK]
        own, ch, _, _ = csharp(b, legacy)
        assert (ch["placed"] == ch["drawn"]).all()
        a = table(own * 7 + ch["drawn"], ch["kind"], ch["maxy"], ch["rows"])
        for h in heights:
            owner, kind, maxy, lines, rows, pose = gpu(gen, b, h)
            z = table(owner, kind, maxy, rows)
            g["lines_errors"] += int((pop[at + owner // 7] + 4 - np.bitwise_count(rows).sum(1).astype(np.int64) != 10 * lines.astype(np.int64)).sum())
            g["pose_errors"] += int(not pose_ok(b, owner, maxy, lines, rows, pose))
            g["gpu_duplicates"] += int((z[1:] == z[:-1]).all(1).sum())
            if a.shape != z.shape or not (a == z).all():
                sa, sz = rows_as_set(a), rows_as_set(z)
                g["children_only_csharp"] += len(sa - sz)
                g["children_only_gpu"] += len(sz - sa)
                jobs = {int(np.frombuffer(r[:8], "<u8")[0]) >> 16 for r in sa ^ sz}
                g["board_pieces_mismatched"] += len(jobs)
                for j in jobs:
                    key = tables.PIECES[j % 7]
                    g["mismatched_pieces"][key] = g["mismatched_pieces"].get(key, 0) + 1
        g["csharp_duplicates"] += int((a[1:] == a[:-1]).all(1).sum())
        g["children_csharp"] += len(a)
        g["children_gpu"] += len(z)
        g["kinds"] = (np.array(g["kinds"]) + np.bincount(kind, minlength=5)).tolist()
        g["mini_by_lines"] = (np.array(g["mini_by_lines"]) + np.bincount(lines[kind == 1], minlength=41)).tolist()
        g["boards_with_t_spin"] += len(np.unique(owner[kind != 0] // 7))
        g["dead_board_pieces_non_t"] += int((np.bincount(owner, minlength=7 * len(b)).reshape(-1, 7)[:, [0, 1, 2, 3, 4, 6]] == 0).sum())
    log(name, json.dumps({k: v for k, v in g.items() if k != "max_height_histogram"}))
    result[name] = g
    return g


def load(name):
    raw = np.fromfile(os.path.join(M2, name), REC)
    return raw["rows"].astype(np.uint16)


def walk_boards(gen, starts, want, rng):
    """Random play without hold; every board met is a sample."""
    g = torch.Generator(device=dev).manual_seed(int(rng.integers(1 << 30)))
    cur, seen = torch.from_numpy(starts[:, :20].astype(np.int16)).to(dev), []
    first = cur.clone()
    for _ in range(60):
        c = gen.expand(cur, torch.randint(0, 7, (len(cur),), device=dev, generator=g))
        ends = c.count.long().cumsum(0)
        # uniform child, but one of the T-spins (or any low child) half of the time so that walks live longer
        score = torch.rand(len(c), device=dev, generator=g) + (c.kind != 0) * 2.0
        greedy = torch.rand(len(cur), device=dev, generator=g) < 0.5
        score += torch.where(greedy[c.owner.long()], -c.maxy.float(), torch.zeros_like(score))
        order = torch.argsort(score, descending=True)
        order = order[torch.argsort(c.owner[order], stable=True)]
        pick = order[(ends - c.count).clamp(max=len(c) - 1)]
        dead = c.count == 0
        nxt = first.clone()
        nxt[~dead] = c.rows[pick[~dead]]
        cur = nxt
        seen.append(cur.cpu().numpy())
    u = np.unique(np.concatenate(seen).astype(np.uint16), axis=0)
    u = u[rng.choice(len(u), min(want, len(u)), replace=False)]
    return np.pad(u, ((0, 0), (0, 20)))


def stress_boards(n, rng):
    out = np.zeros((n, 40), np.uint16)
    for i in range(n):
        mode, top = i % 6, int(rng.integers(1, 21))
        b = np.zeros((40, 10), bool)
        if mode == 0:                                   # garbage of random density
            b[:top] = rng.random((top, 10)) < rng.uniform(0.1, 0.95)
        elif mode == 1:                                 # nearly full rows (1-3 holes), many clears
            b[:top] = True
            for y in range(top):
                b[y, rng.choice(10, rng.integers(1, 4), replace=False)] = False
        elif mode == 2:                                 # carved tunnels from the top
            b[:top] = True
            x, y = int(rng.integers(10)), top - 1
            for _ in range(int(rng.integers(5, 80))):
                b[y, max(0, x - 1):x + int(rng.integers(1, 3))] = False
                x, y = int(np.clip(x + rng.integers(-1, 2), 0, 9)), int(np.clip(y + rng.integers(-1, 1), 0, top - 1))
        elif mode == 3:                                 # T slots with overhangs in a filled stack
            b[:top] = True
            for _ in range(int(rng.integers(1, 6))):
                x, y = int(rng.integers(0, 8)), int(rng.integers(0, max(1, top - 2)))
                for dx, dy in tables.cells(5, int(rng.integers(4))):
                    b[y + dy, x + dx] = False
                b[y + 1:, x + int(rng.integers(0, 3))] = False
        elif mode == 4:                                 # cells in and above the spawn rows
            b[:40] = rng.random((40, 10)) < rng.uniform(0.02, 0.4)
            if i % 12 == 4:
                b[18:24, 2:8] = False
        else:                                           # garbage with some full rows already on the board
            b[:top] = rng.random((top, 10)) < 0.8
            b[rng.integers(0, top, 2)] = True
        out[i] = (b * (1 << np.arange(10))).sum(1)
    return out


def throughput(gen, boards, result):
    r = {"threads_csharp": THREADS, "boards": len(boards), "note": "board x piece jobs per second, all 7 pieces per board"}
    exe = []
    for _ in range(3):
        _, _, s, wall = csharp(boards[:200_000])
        exe.append((s, wall))
    n = 200_000 * 7
    r["csharp_expand_only"] = round(n / min(s for s, _ in exe))
    r["csharp_with_process_and_file_write"] = round(n / min(w for _, w in exe))
    b = torch.from_numpy(boards[:, :20].astype(np.int16)).to(dev)
    for jobs in (16_384, 131_072, 1_048_576):
        idx = torch.randint(0, len(b), (jobs // 7,), device=dev).repeat_interleave(7)
        piece = torch.arange(7, device=dev).repeat(jobs // 7)
        for with_rows in (True, False):
            times = []
            for _ in range(30):
                torch.cuda.synchronize()
                t = time.perf_counter()
                c = gen.expand(b, piece, idx, with_rows=with_rows)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t)
            r[f"gpu_{jobs}_jobs_{'rows' if with_rows else 'poses_only'}"] = {
                "board_pieces_per_s_median": round(len(idx) / float(np.median(times))), "board_pieces_per_s_best": round(len(idx) / min(times)),
                "children_per_s_median": round(len(c) / float(np.median(times))), "ms_median": round(1e3 * float(np.median(times)), 3)}
            del c
    best = r["gpu_1048576_jobs_rows"]["board_pieces_per_s_median"]
    r["speedup_vs_csharp_expand_only"] = round(best / r["csharp_expand_only"], 1)
    r["speedup_vs_csharp_with_files"] = round(best / r["csharp_with_process_and_file_write"], 1)
    result["throughput"] = r
    log("throughput", json.dumps(r))


def main():
    os.makedirs(TMP, exist_ok=True)
    tables.check_against_core(ROOT)
    rng = np.random.default_rng(SEED)
    gen = GpuMoveGen()
    groups, res = {}, {"date": "2026-12-22", "seed": SEED, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                       "reference": "EdgeVerify fullboard-expand (FastReach, corrected SRS+ I kicks = Core at 6ccc1d4)",
                       "comparison": "exact sorted records (board, piece, kind, maxY, 40 after rows)"}
    res["groups"] = groups
    states, pool = load("fullboard-states-100k.bin"), load("m5b-pool-1000000-boards.bin")
    pick = np.unique(pool[np.sort(rng.choice(len(pool), min(len(pool), POOL + 1000), replace=False))], axis=0)
    pick = pick[rng.permutation(len(pick))[:POOL]]
    compare(GpuMoveGen(max_jobs=50_000), "states", states, [20], groups)   # every chunk is split into 3 launches
    compare(gen, "pool", pick, [20], groups)
    starts = np.concatenate([np.zeros((4096, 40), np.uint16), pick[:4096]])
    compare(gen, "walk", walk_boards(gen, starts, WALK, rng), [20], groups)
    st = stress_boards(STRESS, rng)
    compare(gen, "stress_40_rows", st, [40], groups)
    low = st[(st[:, 20:] == 0).all(1)][:20_000]
    compare(gen, "stress_20_and_40_rows", low, [20, 40], groups)
    bad = ("board_pieces_mismatched", "lines_errors", "pose_errors", "csharp_duplicates", "gpu_duplicates")
    res["total_board_pieces"] = sum(g["board_pieces"] for g in groups.values())
    res["total_errors"] = {k: sum(g[k] for g in groups.values()) for k in bad}
    control = {}
    compare(gen, "legacy_i_kicks", np.concatenate([st[:10_000], pick[:10_000]]), [40], control, legacy=True)
    c = control["legacy_i_kicks"]
    res["control_legacy_i_kicks"] = {k: c[k] for k in ("boards", "board_pieces_mismatched", "mismatched_pieces")}
    res["control_ok"] = list(c["mismatched_pieces"]) == ["I"]
    if not opt("--skip-throughput", 0):
        throughput(gen, pick, res)
    gen.check()
    res["gpu_peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    res["gpu_peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
    res["pass"] = not any(res["total_errors"].values()) and res["control_ok"]
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
    log("PASS" if res["pass"] else "FAIL", res["total_errors"], "board x piece", res["total_board_pieces"])
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
