"""State samples from results/m2/exact-fullboard/population.bin (no ids): population.bin -> A-population.bin, B-tall.bin.
A = uniform random states with highest column >= 10.   B = same number of states per bin of 5 empty cells, 20..74 empty cells
(cells of the 20 rows), order interleaved so that a partial run is balanced. meta.json has the counts for weighting."""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "m2", "exact-fullboard")
D = np.dtype([("rows", "<u2", 20), ("hold", "u1"), ("w", "u1", 6), ("bag", "u1")])
a = np.fromfile(os.path.join(OUT, "population.bin"), D)
top = 20 - (a["rows"][:, ::-1] != 0).argmax(1)
top[(a["rows"] == 0).all(1)] = 0
empty = 200 - np.unpackbits(a["rows"].view("u1").reshape(-1, 40), axis=1).sum(1)
high = np.nonzero(top >= 10)[0]                      # the file is already in random order
A = high[:800]
used = set(A.tolist())
bins = []
for lo in range(20, 75, 5):
    c = [i for i in high[(empty[high] >= lo) & (empty[high] < lo + 5)] if i not in used]
    bins.append(c[:130])
B = [b[k] for k in range(130) for b in bins if k < len(b)]
a[A].tofile(os.path.join(OUT, "A-population.bin"))
a[np.array(B)].tofile(os.path.join(OUT, "B-tall.bin"))
edges = list(range(0, 205, 5))
json.dump({"A": len(A), "B": len(B), "population_height_ge_10": int(len(high)), "empty_edges": edges,
           "population_by_empty": np.histogram(empty[high], edges)[0].tolist(), "share_of_all_states": round(len(high) / len(a), 4)},
          open(os.path.join(OUT, "meta.json"), "w"), indent=1)
print(len(A), len(B), [len(b) for b in bins])
