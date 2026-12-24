"""Time until all slots are told (what the player sees), from outputs of the core's check: slot_times.py <core output>..."""
import json, os, sys
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
def q(v):
    v = np.asarray(v, float)
    return "median %6.1f  90%% %6.0f  99%% %6.0f  max %6.0f | within 100 ms %.3f, 300 ms %.3f" % (np.median(v), np.quantile(v, .9), np.quantile(v, .99), v.max(), (v <= 100).mean(), (v <= 300).mean())
for name in sys.argv[1:]:
    R = [json.loads(l) for l in open(os.path.join(D, name))]
    print(name, "positions", len(R))
    print("   run complete             ", q([r["ms"] for r in R]))
    print("   last new slot told       ", q([r["slot_ms"][0] for r in R]))
    print("   last new full slot       ", q([r["slot_ms"][1] for r in R]))
    print("   last new double / triple ", q([r["slot_ms"][2] for r in R]))
    ratio = [r["slot_ms"][0] / r["ms"] for r in R if r["ms"] > 20 and r["slot_ms"][0] > 0]
    print("   last new slot / run time on runs over 20 ms: median %.2f, 90%% %.2f (%d runs)" % (np.median(ratio), np.quantile(ratio, .9), len(ratio)))
