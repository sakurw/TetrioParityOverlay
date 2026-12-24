"""Where the C# core spends its time: core_profile.py <core output made with TSPIN_CORE_PROFILE=1> [threads]"""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
R = [json.loads(l) for l in open(os.path.join(D, sys.argv[1]))]
threads = int(sys.argv[2]) if len(sys.argv) > 2 else 8
p = np.array([r["profile"] for r in R]).sum(0)
w = np.array([r["work"] for r in R], float).sum(0)
ms = sum(r["ms"] for r in R)
fin, exp, mer, setup, slot, told, tsearch, tell, work = p
print("positions %d, run ms %.0f = finals pass %.0f + expand pass %.0f + merge pass %.0f + rest %.0f" % (len(R), ms, fin, exp, mer, ms - fin - exp - mer))
print("worker ms in all %.0f = %.2f of %d threads x the two search passes" % (work, work / (threads * (fin + exp + mer)), threads))
other = work - setup - slot - told - tsearch - tell
for nm, v, n in (("setup-piece searches", setup, w[0] - w[2]), ("slot tests", slot, w[2]), ("check for told units", told, w[2]), ("T searches", tsearch, w[3]), ("telling finds", tell, w[3]),
                 ("the rest (child boards, hand-over, merge)", other, w[1])):
    print("  %-42s %7.0f ms  %4.1f%%  %6.0f ns each (%d)" % (nm, v, 100 * v / work, v * 1e6 / max(n, 1), n))
