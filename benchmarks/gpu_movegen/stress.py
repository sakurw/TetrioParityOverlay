"""Memory-safety stress of GpuMoveGen with calls like a trainer's.

    python stress.py [--calls N] [--max-jobs J] [--gb G] [--seed S] [--quick]

Random batch sizes (0 included), extreme boards, temporaries freed right after the call, a nearly full torch memory limit
(OOM is caught, the generator must stay usable), guard tensors between the working tensors (checked for foreign writes),
other streams, bad arguments. Every 10th call is replayed with another split size and must be identical.
For out-of-bounds reads run it under compute-sanitizer with every tensor in its own allocation:
    PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck --target-processes all python stress.py --quick
To end a run early create a file STOP in this folder. Never end it by force: on this PC that can break other processes
that use the GPU.
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpu_movegen import GpuMoveGen  # noqa: E402

args = sys.argv[1:]


def opt(name, default):
    return type(default)(args[args.index(name) + 1]) if name in args else default


STOP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "STOP")
QUICK = "--quick" in args
CALLS, MAX_JOBS, GB = opt("--calls", 60 if QUICK else 3000), opt("--max-jobs", 3000 if QUICK else 400_000), opt("--gb", 1.2)
torch.set_num_threads(2)
dev = torch.device("cuda")
torch.manual_seed(opt("--seed", 1))
torch.cuda.set_per_process_memory_fraction(GB * 1.1 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
X, Y = torch.arange(10, device=dev), torch.arange(40, device=dev)


def boards(n, h):
    """Random density and height (up to all rows), 1/8 empty, 1/8 all 0x3FF, 1/8 one hole per row, 1/8 checkerboard."""
    cells = torch.rand(n, h, 10, device=dev) < torch.rand(n, 1, 1, device=dev)
    cells &= (Y[:h] < torch.randint(0, h + 1, (n, 1), device=dev))[:, :, None]
    kind = torch.randint(0, 8, (n,), device=dev)
    cells[kind == 0] = False
    cells[kind == 1] = True
    k = torch.nonzero(kind == 2).squeeze(1)
    cells[k] = torch.randint(0, 10, (len(k), h, 1), device=dev) != X
    cells[kind == 3] = (Y[:h, None] + X) % 2 == 0
    if h == 40:
        cells[torch.rand(n, device=dev) < 0.5, 20:] = False
    return (cells.int() << X).sum(2).to(torch.int16)


def same(a, b):
    return all(torch.equal(getattr(a, f), getattr(b, f)) for f in ("owner", "count", "rows", "kind", "lines", "maxy", "pose"))


def intact(j, g):
    return all(bool((part == j % 251).all()) for part in g.split(1 << 22))


def expect(error, gen, *a, **k):
    try:
        gen.expand(*a, **k)
    except error:
        return
    raise SystemExit(f"FAIL: no {error.__name__}")


def bad_arguments(gen):
    r = boards(64, 20)
    p = torch.randint(0, 7, (64,), device=dev)
    ar = torch.arange(64, device=dev)
    good = gen.expand(r, p)
    for v in (-1, 7, 255, 263, 2**40):
        q = p.clone(); q[13] = v
        expect(ValueError, gen, r, q)
    for v in (-1, 64, 10**6, 2**32, 2**32 + 3, -2**40):
        q = ar.clone(); q[13] = v
        expect(ValueError, gen, r, p, q)
    q = r.clone(); q[5, 3] = 1 << 10
    expect(ValueError, gen, q, p)
    q = r.clone(); q[5, 3] = -1
    expect(ValueError, gen, q, p)
    for a in ((r.int(), p), (r[:, :19], p), (r, p[:5]), (r, p.float()), (r.cpu(), p), (r, p.cpu()), (r, p, ar[:3]), (r, p[:, None])):
        expect(ValueError, gen, *a)
    for a in ((r.to(torch.uint16), p.to(torch.uint8)), (r, p.to(torch.int8), ar.to(torch.int16)), (r.T.contiguous().T, p),
              (torch.cat([r, r], 1)[:, :20], p), (torch.cat([r[:1], r])[1:], p.repeat_interleave(2)[::2], ar)):
        if not same(gen.expand(*a), good):
            raise SystemExit("FAIL: dtype / stride variant differs")
    e = gen.expand(r[:0], p[:0])
    if len(e) or len(e.count) or len(gen.expand(r, p[:0], ar[:0])) or len(gen.expand(r[:0], p[:0], ar[:0], with_rows=False)):
        raise SystemExit("FAIL: empty batch")
    gen.check()


def other_stream(gen):
    r, p = boards(500, 20), torch.randint(0, 7, (500,), device=dev)
    want = gen.expand(r, p)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        got = gen.expand(r, p)
    torch.cuda.current_stream().wait_stream(s)
    if not same(got, want):
        raise SystemExit("FAIL: other stream")
    s.synchronize()


def main():
    t0 = time.time()
    gen, small = GpuMoveGen(), GpuMoveGen(max_jobs=997)
    bad_arguments(gen)
    other_stream(gen)
    guards, jobs, children, oom, replayed, ran = [], 0, 0, 0, 0, 0
    lim = GB * 2**30
    for it in range(CALLS):
        if os.path.exists(STOP):
            print("stopped by the STOP file after", it, "calls")
            break
        ran += 1
        n = 0 if it % 37 == 0 else int(torch.exp(torch.rand(()) * torch.log(torch.tensor(float(MAX_JOBS)))))
        try:
            h = 40 if it % 5 == 4 else 20
            b = max(1, int(n * float(torch.rand(()))))
            r = boards(min(b, 60_000), h)
            idx = torch.randint(0, len(r), (n,), device=dev)
            p = torch.randint(0, 7, (n,), device=dev) if it % 3 else torch.full((n,), 5, device=dev)
            c = gen.expand(r, p, idx, with_rows=it % 4 != 1)
            jobs += n
            children += len(c)
            if it % 10 == 0 and n < 60_000:
                d = small.expand(r.clone(), p.clone(), idx.clone())
                if not same(c, d):
                    raise SystemExit(f"FAIL: replay differs in call {it}")
                replayed += 1
                del d
            if c.rows is not None and len(c):          # a second generation from temporaries that are freed at once
                k = torch.randint(0, len(c), (min(n, 20_000),), device=dev)
                gen.expand(c.rows[k], torch.randint(0, 7, (len(k),), device=dev), with_rows=False)
            del r, idx, p, c
        except torch.OutOfMemoryError:
            oom += 1
            r = idx = p = c = d = k = None
            guards = guards[len(guards) // 2:]
            torch.cuda.empty_cache()
        try:                                           # keep the pool fragmented and close to the limit
            guards.append((it, torch.full((int(torch.randint(1, 2_000_000, ())),), it % 251, dtype=torch.uint8, device=dev)))
            if it % 7 == 0:
                guards.append((it, torch.full((int(lim * 0.1),), it % 251, dtype=torch.uint8, device=dev)))
        except torch.OutOfMemoryError:
            oom += 1
        while guards and sum(len(g) for _, g in guards) > lim * 0.75:
            j, g = guards.pop(int(torch.randint(0, len(guards), ())))
            if not intact(j, g):
                raise SystemExit(f"FAIL: guard tensor of call {j} was overwritten")
    gen.check(), small.check()
    for j, g in guards:
        if not intact(j, g):
            raise SystemExit(f"FAIL: guard tensor of call {j} was overwritten")
    print(f"{'PASS' if ran == CALLS else 'STOPPED EARLY'} calls={ran}/{CALLS} jobs={jobs} children={children} replayed={replayed} oom_caught={oom} "
          f"peak_reserved_mb={torch.cuda.max_memory_reserved() >> 20} seconds={time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
