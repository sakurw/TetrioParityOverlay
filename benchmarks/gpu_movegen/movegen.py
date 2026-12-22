"""GPU move generator with the rules of `EdgeVerify fullboard-expand` (one action: "place this piece").

    from gpu_movegen import GpuMoveGen
    gen = GpuMoveGen()                       # compiles the kernels with NVRTC (~30 s once, then cached; no MSVC)
    ch = gen.expand(rows, piece)             # rows [B, 20] or [B, 40] int16/uint16 cuda, bit x = column x, row 0 = bottom
    ch = gen.expand(rows, piece, board=idx)  # job j places piece[j] on rows[idx[j]] (no copy of the boards)

piece: 0..6 = I J L O S T Z, one per job. Result (cuda tensors, C = number of children, grouped by job in job order):
    owner [C] int32   job index            count [J] int32   children per job (0 = dead end)
    rows  [C, H] int16 board after the move (cleared rows removed); None with with_rows=False
    kind  [C] uint8   0 no spin, 1 mini T-spin, 2 / 3 / 4 full T-spin single / double / triple (the C# `kind`)
    lines [C] uint8   lines cleared (0 for non-T), so mini single and mini double can be told apart
    maxy  [C] int8    highest row of the placed piece before the clear (always < 20)
    pose  [C] uint16  rotation | x+4 << 2 | y+4 << 6 (SRS box origin of one pose that gives this child)
    spin (property)   kind != 0

Rules: spawn (3, 20), left / right / soft drop / CW / CCW / 180 with SRS+ (corrected I rows); a non-T move that clears
a line is dropped; T only as an all-mini+ T-spin that clears >= 1 line; a piece with a cell at row >= 20 is dropped.
Children are distinct per job by (rows, kind, maxy), like the C#. Only the ORDER inside a job differs from the C# (its
BFS order). Hold, bag and queue are the caller's: a hold swap is one more job with the held piece.
The kernels run on torch's CUDA context and torch's current stream, directly on the tensors' memory, so torch's caching
allocator orders reuse correctly; tensors made on ANOTHER stream need the usual wait_stream / record_stream by the caller.
Bad input (piece, board index, bits above column 9) raises ValueError; the kernels check every index before using it.
"CUDA error: illegal memory access" can also come from another process: on this Windows PC, force-killing a python that
runs CUDA work made other CUDA processes fail with it (driver event 153). The context is lost then: restart the process.
"""
import ctypes
import glob
import hashlib
import os
import sys
from dataclasses import dataclass

import torch

from . import tables

_INTS = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)
_HERE = os.path.dirname(os.path.abspath(__file__))
_ERRORS = {1: "a board index is outside of rows", 2: "a row has bits above column 9 (values must be 0..1023)",
           4: "a board has more than 40 distinct T-spin placements (slot buffer too small)",
           8: "the job order was overwritten during the call", 16: "scratch memory changed between the count and the write kernel"}


@dataclass
class Children:
    owner: torch.Tensor
    count: torch.Tensor
    rows: torch.Tensor | None
    kind: torch.Tensor
    lines: torch.Tensor
    maxy: torch.Tensor
    pose: torch.Tensor

    @property
    def spin(self):
        return self.kind != 0

    def __len__(self):
        return len(self.owner)


def _table_source():
    def arr(v):
        return "{" + ",".join(arr(x) if isinstance(x, (list, tuple)) else str(int(x)) for x in v) + "}"

    k = [[[tables.kicks(p, r, (r + d) & 3) for d in (1, 2, 3)] for r in range(4)] for p in range(7)]
    pad = [[[t + [(0, 0)] * (6 - len(t)) for t in rr] for rr in pp] for pp in k]
    up = [[tables.JLSTZ_KICKS[(r, (r + d) & 3)][3] == tables.UPGRADE[(r, (r + d) & 3)] for d in (1, 2, 3)] for r in range(4)]
    q = "__device__ constexpr int "
    return "\n".join([
        f"{q}DX[7][4][4] = {arr([[[c[0] for c in tables.cells(p, r)] for r in range(4)] for p in range(7)])};",
        f"{q}DY[7][4][4] = {arr([[[c[1] for c in tables.cells(p, r)] for r in range(4)] for p in range(7)])};",
        f"{q}KN[7][4][3] = {arr([[[len(t) for t in rr] for rr in pp] for pp in k])};",
        f"{q}KX[7][4][3][6] = {arr([[[[a[0] for a in t] for t in rr] for rr in pp] for pp in pad])};",
        f"{q}KY[7][4][3][6] = {arr([[[[a[1] for a in t] for t in rr] for rr in pp] for pp in pad])};",
        f"{q}UP[4][3] = {arr(up)};", ""])


def _library(pattern_win, pattern_linux):
    folder = os.path.join(os.path.dirname(torch.__file__), "lib")
    hits = sorted(glob.glob(os.path.join(folder, pattern_win if os.name == "nt" else pattern_linux)))
    if not hits:
        raise RuntimeError(f"torch ships no NVRTC library in its lib folder ({pattern_win})")
    return ctypes.CDLL(hits[-1])


def _compile(source, names, arch):
    rtc = _library("nvrtc64_*_0.dll", "libnvrtc*.so*")
    prog = ctypes.c_void_p()

    def ok(code):
        if code:
            size = ctypes.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            text = ctypes.create_string_buffer(size.value + 1)
            rtc.nvrtcGetProgramLog(prog, text)
            raise RuntimeError(f"NVRTC error {code}\n{text.value.decode(errors='replace')}")

    if rtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"gpu_movegen.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    for n in names:
        ok(rtc.nvrtcAddNameExpression(prog, n.encode()))
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++17", b"-diag-suppress=128"]
    ok(rtc.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts)))
    lowered = []
    for n in names:
        s = ctypes.c_char_p()
        ok(rtc.nvrtcGetLoweredName(prog, n.encode(), ctypes.byref(s)))
        lowered.append(bytes(s.value))
    size = ctypes.c_size_t()
    ok(rtc.nvrtcGetCUBINSize(prog, ctypes.byref(size)))
    image = ctypes.create_string_buffer(size.value)
    ok(rtc.nvrtcGetCUBIN(prog, image))
    rtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return image, lowered


def _cached_compile(source, names, arch):
    """Compiling takes about 30 s, so the binary is kept in __pycache__ (git-ignored), keyed by source and arch."""
    tag = hashlib.sha256("\0".join([source, arch, torch.__version__, *names]).encode()).hexdigest()[:24]
    path = os.path.join(_HERE, "__pycache__", f"kernel-{tag}.cubin")
    if os.path.exists(path):
        with open(path, "rb") as f:
            head, image = f.read().split(b"\0", 1)
        return ctypes.create_string_buffer(image, len(image)), head.split(b"\n")
    image, lowered = _compile(source, names, arch)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(b"\n".join(lowered) + b"\0" + image.raw)
    os.replace(tmp, path)
    return image, lowered


class GpuMoveGen:
    _functions = {}

    def __init__(self, device="cuda", max_jobs=1 << 18):
        """max_jobs: jobs per kernel launch; larger inputs are split (scratch: about 180 bytes per job)."""
        torch.cuda.init()
        self.device = torch.device(device)
        self.index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        self.device = torch.device("cuda", self.index)
        self.max_jobs = max_jobs
        torch.zeros(1, device=self.device)   # makes sure torch's primary context exists
        self._pending = None                 # error word of the last write kernels, looked at by the next call or check()
        self.cuda = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")

    def _ok(self, code, what):
        if code:
            raise RuntimeError(f"{what} failed with CUDA error {code}")

    def _kernels(self, h):
        key = (self.index, h)
        if key not in self._functions:
            names = [f"{k}<{p}>" for k in ("countK", "emitK") for p in range(7)]
            with open(os.path.join(_HERE, "kernel.cu"), encoding="utf-8") as f:
                source = f"#define H {h}\n" + _table_source() + f.read()
            cap = torch.cuda.get_device_capability(self.index)
            image, lowered = _cached_compile(source, names, f"sm_{cap[0]}{cap[1]}")
            module = ctypes.c_void_p()
            self._ok(self.cuda.cuModuleLoadData(ctypes.byref(module), image), "cuModuleLoadData")
            fns = []
            for n in lowered:
                fn = ctypes.c_void_p()
                self._ok(self.cuda.cuModuleGetFunction(ctypes.byref(fn), module, n), "cuModuleGetFunction")
                fns.append(fn)
            self._functions[key] = (fns[:7], fns[7:])
        return self._functions[key]

    def _launch(self, fn, threads, args):
        c = [ctypes.c_void_p(a.data_ptr() if a.numel() else None) if isinstance(a, torch.Tensor)
             else ctypes.c_void_p(None) if a is None else a for a in args]
        ptrs = (ctypes.c_void_p * len(c))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in c])
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        block = 128
        self._ok(self.cuda.cuLaunchKernel(fn, (threads + block - 1) // block, 1, 1, block, 1, 1, 0, stream, ptrs, None),
                 "cuLaunchKernel")

    @staticmethod
    def _raise(bits, where):
        if bits:
            text = "; ".join(t for b, t in _ERRORS.items() if bits & b)
            raise (ValueError if bits & 3 else RuntimeError)(f"{where}: {text}")

    def check(self):
        """Waits for the last call's write kernels and raises if they found inconsistent scratch memory (every
        expand() does this for the call before it, so this is only needed after the last one)."""
        pending, self._pending = self._pending, None
        if pending is not None:
            self._raise(pending.item(), "the previous expand() call")

    @torch.no_grad()
    def expand(self, rows, piece, board=None, with_rows=True):
        if rows.dtype not in (torch.int16, torch.uint16) or rows.ndim != 2 or rows.shape[1] not in (20, 40):
            raise ValueError("rows must be [B, 20] or [B, 40] int16/uint16")
        jobs = len(piece)
        if piece.ndim != 1 or (len(rows) if board is None else len(board)) != jobs:
            raise ValueError("one piece per board (or per entry of `board`) is needed")
        if rows.device != self.device or piece.device != self.device or (board is not None and board.device != self.device):
            raise ValueError(f"all tensors must be on {self.device}")
        if not rows.is_contiguous() or rows.data_ptr() % 8:
            rows = rows.clone(memory_format=torch.contiguous_format)
        if piece.dtype not in _INTS or (board is not None and (board.dtype not in _INTS or board.ndim != 1)):
            raise ValueError("piece and board must be 1-d int8/uint8/int16/int32/int64")
        if len(rows) >= 2**31:
            raise ValueError("too many boards")
        with torch.cuda.device(self.index):
            parts = []
            for at in range(0, max(jobs, 1), self.max_jobs):
                part = slice(at, at + self.max_jobs)
                sub = rows if board is not None else rows[part]
                index = None
                if board is not None:         # clamp first: an int64 index must not wrap to a valid int32 one
                    index = board[part].long().clamp(-1, len(rows)).to(torch.int32)
                parts.append(self._chunk(sub, piece[part], index, with_rows))
                parts[-1].owner.add_(at)
        if len(parts) == 1:
            return parts[0]
        return Children(*[None if getattr(parts[0], f) is None else torch.cat([getattr(p, f) for p in parts])
                          for f in Children.__dataclass_fields__])

    def _chunk(self, rows, piece, board, with_rows):
        dev, h, jobs = self.device, rows.shape[1], len(piece)
        count_k, emit_k = self._kernels(h)
        code = torch.where((piece >= 0) & (piece < 7), piece, 7).to(torch.uint8)
        order = torch.argsort(code, stable=True)
        pending, self._pending = self._pending, None
        *per_piece, bad, last = torch.cat([torch.bincount(code, minlength=8),
                                           torch.zeros(1, dtype=torch.int64, device=dev) if pending is None else pending.long()]).tolist()
        self._raise(last, "the previous expand() call")
        if bad:
            raise ValueError(f"{bad} of the pieces are not 0..6")
        slots = torch.empty((40, jobs), dtype=torch.int32, device=dev)
        count = torch.empty(jobs, dtype=torch.int32, device=dev)
        error = torch.zeros(1, dtype=torch.int32, device=dev)
        groups, at = [], 0
        for p, n in enumerate(per_piece):
            if n:
                groups.append((p, n, ctypes.c_longlong(at)))
                at += n
        n64, boards = ctypes.c_longlong(jobs), ctypes.c_longlong(len(rows))
        for p, n, first in groups:
            self._launch(count_k[p], n, [rows, boards, board, order, first, ctypes.c_int(n), n64, slots, count, error])
        ends = torch.cumsum(count, 0, dtype=torch.int64)
        total, bits = torch.cat([ends[-1:], error.long()]).tolist() if jobs else (0, 0)
        self._raise(bits, "expand()")
        offset = ends - count

        def new(dtype, *shape):
            return torch.empty((total, *shape), dtype=dtype, device=dev)

        out = Children(new(torch.int32), count, new(torch.int16, h) if with_rows else None,
                       new(torch.uint8), new(torch.uint8), new(torch.int8), new(torch.uint16))
        if total:
            for p, n, first in groups:
                self._launch(emit_k[p], n, [rows, boards, board, order, first, ctypes.c_int(n), n64, slots, count, offset, ctypes.c_longlong(total), error,
                                            out.owner, out.rows, out.kind, out.maxy, out.lines, out.pose])
            self._pending = error
        return out
