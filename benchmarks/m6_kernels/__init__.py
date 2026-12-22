"""Compiles m6_fast.cu together with gpu_movegen/kernel.cu (same NVRTC path and cache) and launches its kernels."""
import ctypes
import os

import torch

from gpu_movegen import GpuMoveGen
from gpu_movegen import movegen as _mg

_HERE = os.path.dirname(os.path.abspath(__file__))


class Kernels:
    def __init__(self, names):
        self.gen = GpuMoveGen()
        with open(os.path.join(os.path.dirname(_mg.__file__), "kernel.cu"), encoding="utf-8") as f:
            source = "#define H 20\n" + _mg._table_source() + f.read()
        with open(os.path.join(_HERE, "m6_fast.cu"), encoding="utf-8") as f:
            source += "\n" + f.read()
        cap = torch.cuda.get_device_capability(self.gen.index)
        image, lowered = _mg._cached_compile(source, names, f"sm_{cap[0]}{cap[1]}")
        self.module = ctypes.c_void_p()
        self.gen._ok(self.gen.cuda.cuModuleLoadData(ctypes.byref(self.module), image), "cuModuleLoadData")
        self.fn = {}
        for n, low in zip(names, lowered):
            fn = ctypes.c_void_p()
            self.gen._ok(self.gen.cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, low), "cuModuleGetFunction")
            self.fn[n] = fn

    def __call__(self, name, threads, *args):
        """Runs `name` on `threads` threads (blocks of 128) on torch's current stream. int / float = C int / float, tensors = pointers."""
        if threads > 0:
            self.gen._launch(self.fn[name], threads, [ctypes.c_int(a) if isinstance(a, int) else ctypes.c_float(a) if isinstance(a, float) else a for a in args])
