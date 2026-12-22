"""Rust order net against torch: check_net.py <exe> <net.f32> <tmp file>"""
import subprocess
import sys

import numpy as np

exe, net, tmp = sys.argv[1:4]
r = np.load(net + ".ref.npz")
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("q", "u1", 5), ("bag", "u1"), ("pad", "u1")])
a = np.zeros(len(r["rows"]), D)
a["rows"], a["hold"], a["q"], a["bag"] = r["rows"], r["hold"], r["q"], r["bag"]
a.tofile(tmp)
o = np.array([[float(v) for v in l.split()] for l in subprocess.run([exe, "netcheck", net, tmp], capture_output=True, text=True, check=True).stdout.splitlines()])
print("max |rust - torch| logit:", np.abs(o - r["out"]).max(), "of", len(o))
