"""CPU stand-in for tests of the M6 scripts without a GPU: import this BEFORE m6_common / m6_fast.
"cuda" tensors become CPU tensors, the move generator is the C# one (EdgeVerify fullboard-expand, same rules and children as gpu_movegen, about 0.1 s per
call whatever the size), and the process keeps to two threads on logical CPUs 16-31 below normal priority. The fused kernels (m6_fast) do not exist here:
use the plain functions of m6_common. Only for tiny scale."""
import ctypes
import os
import subprocess
import sys
import tempfile
import types

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
if sys.platform == "win32":                                         # inherited by the C# process
    k32 = ctypes.WinDLL("kernel32")
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes, k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_size_t], [ctypes.c_void_p, ctypes.c_uint32]
    if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFFFF0000) or not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):
        raise OSError("affinity or priority not set")

import numpy as np
import torch

torch.set_num_threads(2)
_device, _autocast = torch.device, torch.autocast


class _Kind(type):
    def __call__(cls, *a, **k):
        return _device("cpu") if a and str(a[0]).startswith("cuda") else _device(*a, **k)

    def __instancecheck__(cls, x):
        return isinstance(x, _device)


class _Device(metaclass=_Kind):
    pass


torch.device = _Device
torch.autocast = lambda kind, **k: _autocast("cpu", **k)
torch.cuda.set_per_process_memory_fraction = lambda *a, **k: None
torch.cuda.max_memory_reserved = lambda *a, **k: 0

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "results", "m2", "g6", "exe", "EdgeVerify.exe")
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])
CH = np.dtype([("drawn", "u1"), ("action", "u1"), ("placed", "u1"), ("kind", "u1"), ("maxy", "i1"), ("hold", "i1"), ("bag", "<i2"), ("rows", "<u2", 40)])


class Children(types.SimpleNamespace):
    def __len__(self):
        return len(self.owner)


class GpuMoveGen:
    calls = 0

    def expand(self, rows, piece, board=None, with_rows=True):
        """Children grouped by job, in job order (order inside a job: that of the C#)."""
        jobs = len(piece)
        b = np.arange(jobs) if board is None else board.numpy().astype(np.int64)
        if jobs == 0:
            z = torch.zeros(0, dtype=torch.uint8)
            return Children(owner=z.int(), count=z.int(), rows=torch.zeros(0, 20, dtype=torch.int16), kind=z, lines=z, maxy=z)
        use, inv = np.unique(b, return_inverse=True)
        rec = np.zeros(len(use), REC)
        rec["rows"][:, :20], rec["hold"], rec["bag"] = rows.numpy()[use].astype(np.uint16), 7, 127
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "in"), os.path.join(d, "out")
            rec.tofile(src)
            subprocess.run([EXE, "fullboard-expand", src, dst, "2"], check=True, capture_output=True, creationflags=0x08000000)
            data = np.fromfile(dst, np.uint8)
        GpuMoveGen.calls += 1
        assert data[:4].tobytes() == b"FBX1"
        per, pos = [], 16
        for k in range(len(use)):
            i, c = np.frombuffer(data[pos:pos + 8].tobytes(), "<i4")
            assert i == k
            ch = data[pos + 8:pos + 8 + 88 * int(c)].view(CH)
            per.append(ch[ch["action"] == 0])
            pos += 8 + 88 * int(c)
        out = [per[inv[j]][per[inv[j]]["drawn"] == int(piece[j])] for j in range(jobs)]
        ch, cnt = np.concatenate(out), np.array([len(x) for x in out])
        own = np.repeat(np.arange(jobs), cnt)
        r = ch["rows"][:, :20].astype(np.int16)
        cells = lambda x: np.bitwise_count(x.astype(np.uint16)).sum(1).astype(int)  # noqa: E731
        lines = (cells(rows.numpy()[b])[own] + 4 - cells(r)) // 10
        return Children(owner=torch.from_numpy(own.astype(np.int32)), count=torch.from_numpy(cnt.astype(np.int32)), rows=torch.from_numpy(r.copy()),
                        kind=torch.from_numpy(ch["kind"].copy()), maxy=torch.from_numpy(ch["maxy"].copy()), lines=torch.from_numpy(lines.astype(np.uint8)))


_m = types.ModuleType("gpu_movegen")
_m.GpuMoveGen, _m.Children = GpuMoveGen, Children
sys.modules["gpu_movegen"] = _m
_k = types.ModuleType("m6_kernels")
_k.Kernels = None                                                  # any use of a fused kernel stops with an error
sys.modules["m6_kernels"] = _k
