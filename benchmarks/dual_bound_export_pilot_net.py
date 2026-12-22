"""Writes a pilot-v5 MLP (pilot_v5_train.py, width W, depth 4, CPU float32) as one flat little-endian f32 file for
benchmarks/dual_bound (docs/DUAL_BOUND_20261222.md): int32 width, then inp.weight [W, 100], inp.bias, mid.0.weight [W, W],
mid.0.bias, mid.1.weight, mid.1.bias, out.weight [5, W], out.bias. No GPU.

Usage: <venv python> dual_bound_export_pilot_net.py <model.pt> <out.f32>"""
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

sd = torch.load(sys.argv[1], map_location="cpu")
w = sd["inp.weight"].shape[0]
assert sd["inp.weight"].shape[1] == 100 and "mid.2.weight" not in sd
with open(sys.argv[2], "wb") as f:
    f.write(np.int32(w).tobytes())
    for k in ("inp.weight", "inp.bias", "mid.0.weight", "mid.0.bias", "mid.1.weight", "mid.1.bias", "out.weight", "out.bias"):
        f.write(sd[k].float().numpy().astype("<f4").tobytes())
print("ok", w)
