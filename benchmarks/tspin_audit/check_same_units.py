"""Two runs of the core's check program must tell the same units, way by way: check_same_units.py <run a> <run b> [only where both are complete to N]
A unit = (first placement with its HOLD, cells of the T, lines, mini, facts, placements). Reads <run>.jsonl and <run>-plans.jsonl."""
import json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
a, b = sys.argv[1], sys.argv[2]
need = int(sys.argv[3]) if len(sys.argv) > 3 else 0
done = [{r["i"]: r["done"] for r in map(json.loads, open(os.path.join(D, n + ".jsonl")))} for n in (a, b)]
def units(line):
    r = json.loads(line)
    return r["i"], {(json.dumps(p["steps"][0]), json.dumps(sorted(p["steps"][-1]["cells"])), p["lines"], p["mini"], p["facts"], len(p["steps"])) for p in r["plans"]}
positions = same = total = lost = extra = left = 0
bad = []
with open(os.path.join(D, a + "-plans.jsonl")) as fa, open(os.path.join(D, b + "-plans.jsonl")) as fb:
    for la, lb in zip(fa, fb):
        (i, ua), (j, ub) = units(la), units(lb)
        assert i == j
        if need and (done[0][i] < need or done[1][i] < need):
            left += 1
            continue
        positions += 1
        total += len(ua)
        if ua == ub: same += 1
        else:
            lost += len(ua - ub); extra += len(ub - ua); bad.append(i)
print("%s against %s: positions %d (left out as not complete in both: %d), same units in %d, units of a %d, missing in b %d, only in b %d%s"
      % (a, b, positions, left, same, total, lost, extra, " | differ: %s" % bad[:20] if bad else ""))
