"""CPU time per leaf (fp32, oneDNN, 4 threads, batches of 1000) of the building blocks of the network study. Prints JSON.
int8 with AVX-VNNI is about 2x faster than fp32 for the dense part (benchmarks/results/m5c2-runtime-20261214.json: 12.6 -> 6.3 us per state)."""
import json
import time

import torch
import torch.nn as nn

torch.set_num_threads(4)
torch.set_grad_enabled(False)


class Res(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.s = nn.Conv2d(4, c, 3, padding=1)
        self.m = nn.ModuleList(nn.Conv2d(c, c, 3, padding=1) for _ in range(n))

    def forward(self, x):
        x = self.s(x)
        for m in self.m:
            x = x + m(torch.relu(x))
        return x


def mlp(w, d, i=422):
    return nn.Sequential(nn.Linear(i, w), nn.ReLU(), *[z for _ in range(d - 1) for z in (nn.Linear(w, w), nn.ReLU())], nn.Linear(w, 5))


R = {}
for name, m, x, mac in [("mlp1024x4", mlp(1024, 4), torch.rand(1000, 422), 422 * 1024 + 3 * 1024 ** 2), ("mlp2048x4", mlp(2048, 4), torch.rand(1000, 422), 422 * 2048 + 3 * 2048 ** 2),
                        ("conv32x4", Res(32, 4), torch.rand(1000, 4, 20, 10), 200 * 9 * (4 * 32 + 4 * 32 ** 2)), ("conv64x8", Res(64, 8), torch.rand(1000, 4, 20, 10), 200 * 9 * (4 * 64 + 8 * 64 ** 2)),
                        ("tf_col_128x3", nn.TransformerEncoder(nn.TransformerEncoderLayer(128, 4, 256, 0., batch_first=True), 3).eval(), torch.rand(1000, 17, 128), 17 * 3 * 8 * 128 ** 2)]:
    t = []
    for _ in range(25):
        a = time.perf_counter(); m(x); t.append(time.perf_counter() - a)
    t.sort()
    R[name] = {"macs_M": round(mac / 1e6, 2), "us_per_leaf_best": round(t[1] * 1e3, 1), "us_per_leaf_median": round(t[12] * 1e3, 1), "gmac_s_best": round(mac * 1000 / t[1] / 1e9)}
print(json.dumps(R, indent=1))
