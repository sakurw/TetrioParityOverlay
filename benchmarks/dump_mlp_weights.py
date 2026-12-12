"""Dump a display_accuracy.py MLP state_dict (nn.Sequential of Linear/ReLU) to raw float32 files.

Usage: <venv python> dump_mlp_weights.py <model.pt> <out dir>
Writes <out dir>/layer{i}.weight.f32 (out x in, row-major), layer{i}.bias.f32 and mlp.json
({"layers": [{"in": .., "out": .., "weight": .., "bias": ..}, ...], "activation": "relu", "output": "sigmoid"}).
Read by EdgeVerify runtime-search (tools/EdgeVerify/RuntimeSearch.cs).
"""
import json
import os
import sys

import numpy as np
import torch

src, out = sys.argv[1], sys.argv[2]
sd = torch.load(src, map_location="cpu")
os.makedirs(out, exist_ok=True)
idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith("net.")})
layers = []
for i, j in enumerate(idx):
    w = sd[f"net.{j}.weight"].float().contiguous().numpy()
    b = sd[f"net.{j}.bias"].float().contiguous().numpy()
    wn, bn = f"layer{i}.weight.f32", f"layer{i}.bias.f32"
    w.astype(np.float32).tofile(os.path.join(out, wn))
    b.astype(np.float32).tofile(os.path.join(out, bn))
    layers.append({"in": int(w.shape[1]), "out": int(w.shape[0]), "weight": wn, "bias": bn})
json.dump({"source": os.path.basename(src), "layers": layers, "activation": "relu", "output": "sigmoid"},
          open(os.path.join(out, "mlp.json"), "w"), indent=1)
print(json.dumps(layers))
