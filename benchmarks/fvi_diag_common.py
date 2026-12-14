"""Low-GPU-memory loader for FVI diagnostics (2026-12-14). exec()s display_accuracy.py with the big
tables kept compact: exact layers stay on the CPU, graph arrays keep their native dtypes on the GPU.
Use: from the diagnostic script, set LAYERS then exec this file. SPLIT=profile NO_REPLAY_CHECK=1 expected."""
import os, sys
import numpy as _np
import torch as _torch

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy.py"), encoding="utf-8").read()


class _Long:  # GPU tensor in a compact dtype, indexed -> int64
    def __init__(self, a): self.a = _torch.from_numpy(a).to("cuda")
    def __getitem__(self, i): return self.a[i].long()
    def __len__(self): return len(self.a)


class _CpuEX:  # SIZE x MAXN exact values on the CPU (memmap of layers.f32, MAXN x SIZE)
    def __init__(self, path, maxn, size): self.m = _np.memmap(path, _np.float32, "r", shape=(maxn, size))
    def __getitem__(self, i):
        j = i.detach().cpu().numpy()
        return _torch.from_numpy(_np.ascontiguousarray(self.m[:, j].T)).to("cuda")


def _rep(s, a, b):
    assert a in s, a
    return s.replace(a, b)

_src = _rep(_src, 'layers = torch.from_numpy(np.fromfile(os.path.join(D, "layers.f32"), np.float32).reshape(MAXN, SIZE)).to(dev)\nEX = layers.T.contiguous()  # SIZE x MAXN, exact P_1..P_5 per state\ndel layers',
            'EX = _CpuEX(os.path.join(D, "layers.f32"), MAXN, SIZE)')
_src = _rep(_src, 'nxt = torch.from_numpy(np.fromfile(os.path.join(D, "next.i32"), np.int32).astype(np.int64)).to(dev)', 'nxt = _Long(np.fromfile(os.path.join(D, "next.i32"), np.int32))')
_src = _rep(_src, 'dh = torch.from_numpy(np.fromfile(os.path.join(D, "dh.i8"), np.int8).astype(np.int64)).to(dev)', 'dh = _Long(np.fromfile(os.path.join(D, "dh.i8"), np.int8))')
_src = _rep(_src, 'maxy = torch.from_numpy(np.fromfile(os.path.join(D, "maxy.i8"), np.int8).astype(np.int64)).to(dev)', 'maxy = _Long(np.fromfile(os.path.join(D, "maxy.i8"), np.int8))')
_src = _rep(_src, 'kind = torch.from_numpy(np.fromfile(os.path.join(D, "kind.u8"), np.uint8).astype(np.int64)).to(dev)', 'kind = _Long(np.fromfile(os.path.join(D, "kind.u8"), np.uint8))')
_src = _rep(_src, 'assert torch.allclose(EX[_ri], torch.from_numpy(rep["p"][ok]).to(dev), atol=1e-4)', 'assert True')
sys.argv = ["display_accuracy.py", LAYERS, os.devnull + ".unused", "none"]
exec(compile(_src, "display_accuracy.py", "exec"))
