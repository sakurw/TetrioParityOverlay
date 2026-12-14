"""C# fp32 runtime of the M5c net (EdgeVerify m5c-eval, tools/EdgeVerify/M5cRuntime.cs) vs PyTorch fp32 on CPU.

Usage: <venv python> m5c_runtime_check.py <model.pt> <weights dir> <work dir> <out.json> [extra states.bin ...]
  <weights dir>: dump_mlp_weights.py output of <model.pt>.
  States: 2000 base-pool boards (results/m2/m5b-pool-1000000-root.npy) with random hold 0..7 / bag 1..127,
  every distinct replay board (results/m2/boards.jsonl, no cell at row >= 20) with random hold / bag (up to 2000),
  plus any extra 83-byte state files (e.g. search leaves dumped by m5c-search). Encoding A is copied verbatim
  from m5c_fullboard_fvi.py (feat_a / hold_bag) with the device set to CPU; the forward pass is fp32 (no autocast).
Reports max |diff| per output and display mismatches at 2 decimals (floor(v * 100 + 0.5)).
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn

model_path, wdir, work, out_json = sys.argv[1:5]
extra = sys.argv[5:]
torch.set_num_threads(8)
dev = torch.device("cpu")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXE = os.environ.get("EDGEVERIFY_EXE") or os.path.join(ROOT, "tools", "EdgeVerify", "bin", "Release", "net9.0", "EdgeVerify.exe")
MAXN = 5
REC = np.dtype([("rows", "<u2", 40), ("hold", "i1"), ("bag", "<i2")])

# ---- encoding A, verbatim from m5c_fullboard_fvi.py ----
BITS = torch.arange(10, device=dev)
YS = torch.arange(1, 21, device=dev)


def hold_bag(hold, bag):
    bits = ((bag[:, None] >> torch.arange(7, device=dev)) & 1).float()
    return torch.cat([nn.functional.one_hot(hold.long(), 8).float(), bits, bits.sum(1, keepdim=True) / 7], 1)


def feat_a(rows, hold, bag):
    occ = ((rows.int()[:, :, None] >> BITS) & 1)
    h = (occ * YS[None, :, None]).amax(1)
    holes = h - occ.sum(1)
    mn = h.amin(1)
    ywin = mn[:, None] + torch.arange(-1, 8, device=dev)[None, :]
    win = torch.gather(occ, 1, ywin.clamp(0, 19)[:, :, None].expand(-1, -1, 10)).float()
    win = torch.where((ywin < 0)[:, :, None], torch.ones_like(win), torch.where((ywin > 19)[:, :, None], torch.zeros_like(win), win))
    hf = h.float()
    return torch.cat([hf / 20, (hf[:, 1:] - hf[:, :-1]) / 10, holes.float() / 20, win.flatten(1),
                      nn.functional.one_hot(mn.clamp(0, 19).long(), 20).float(), hold_bag(hold, bag)], 1)


class MLP(nn.Module):
    def __init__(self, d, width=1024, depth=4):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers.append(nn.Linear(d, MAXN))
        self.net = nn.Sequential(*layers)

    def forward(self, rows, hold, bag):
        return self.net(feat_a(rows, hold, bag))


sd = torch.load(model_path, map_location="cpu")
model = MLP(sd["net.0.weight"].shape[1])
model.load_state_dict(sd)
model.eval()

rng = np.random.default_rng(20261214)
parts = {}
root = np.load(os.path.join(work, "m5b-pool-1000000-root.npy"))
pick = rng.choice(len(root), 2000, replace=False)
r = np.zeros(2000, REC)
r["rows"][:, :20] = root[pick].astype(np.uint16)
r["hold"], r["bag"] = rng.integers(0, 8, 2000), rng.integers(1, 128, 2000)
parts["pool"] = r
seen, rep = set(), []
for line in open(os.path.join(work, "boards.jsonl"), encoding="utf-8"):
    rows = json.loads(line)["rows"]
    rows = (rows + [0] * 40)[:40]
    if any(rows[20:]) or tuple(rows) in seen:
        continue
    seen.add(tuple(rows))
    rep.append(rows)
rep = np.array(rep, np.uint16)[rng.permutation(len(rep))[:2000]]
r = np.zeros(len(rep), REC)
r["rows"] = rep
r["hold"], r["bag"] = rng.integers(0, 8, len(rep)), rng.integers(1, 128, len(rep))
parts["replay"] = r
for p in extra:
    parts[os.path.basename(p)] = np.fromfile(p, REC)
allrec = np.concatenate(list(parts.values()))
assert (allrec["rows"][:, 20:] == 0).all()
tin, tout = os.path.join(work, "m5c-check-in.bin"), os.path.join(work, "m5c-check-out.f32")
allrec.tofile(tin)
print(subprocess.run([EXE, "m5c-eval", wdir, tin, tout, "8"], check=True, capture_output=True, text=True).stdout.strip())
cs = np.fromfile(tout, np.float32).reshape(-1, MAXN)
with torch.no_grad():
    pt = torch.sigmoid(model(torch.from_numpy(allrec["rows"][:, :20].astype(np.int16)), torch.from_numpy(allrec["hold"].astype(np.int64)),
                             torch.from_numpy(allrec["bag"].astype(np.int64)))).numpy()
disp = lambda a: np.floor(a.astype(np.float64) * 100 + 0.5)
res = {"model": os.path.basename(model_path), "states": int(len(allrec)), "parts": {k: int(len(v)) for k, v in parts.items()}}
off = 0
for name, v in list(parts.items()) + [("all", allrec)]:
    sl = slice(off, off + len(v)) if name != "all" else slice(0, len(allrec))
    if name != "all":
        off += len(v)
    d = np.abs(cs[sl] - pt[sl])
    mm = disp(cs[sl]) != disp(pt[sl])
    res[name] = {"states": int(len(v)), "max_abs_diff": [float(f"{x:.3g}") for x in d.max(0)], "max_abs_diff_all": float(d.max()),
                 "display_mismatch_values": int(mm.sum()), "display_mismatch_states": int(mm.any(1).sum()),
                 "pt_mean": [round(float(x), 4) for x in pt[sl].mean(0)]}
    print(name, json.dumps(res[name]))
json.dump(res, open(out_json, "w"), indent=1)
for f in (tin, tout) if not os.environ.get("M5C_KEEP_INPUT") else (tout,):
    os.remove(f)
