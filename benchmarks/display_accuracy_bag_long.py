"""Follow-up of display_accuracy_bag.py: is the 7-bag model under-trained? Longer / larger training,
evaluated at search depths 0-2 (research doc §10.7)."""
import json, os, sys, time
OUTJ = sys.argv[2]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "display_accuracy_bag.py"), encoding="utf-8").read()
exec(compile(src[:src.index("for depth in (1, 2):")], "display_accuracy_bag", "exec"))
res = {}
for label, kw in (("mlp_l_400k", dict(width=1024, depth=4, steps=400_000)), ("mlp_xl_200k", dict(width=2048, depth=6, steps=200_000))):
    t1 = time.time()
    m = load_or_train(0, **kw)
    rows = {"train_minutes": round((time.time() - t1) / 60, 1), "train_shapes_depth0": score(net_value([m], TRAIN_U), EX(TRAIN_U))}
    for set_label, idx in (("test_uniform", TEST_U[:20000]), ("test_replay", TEST_R)):
        for depth in (0, 1, 2):
            pred = search_value(idx, depth, lambda i: net_value([m], i))
            rows[f"{set_label}/depth{depth}"] = score(pred, EX(idx))
            x = rows[f"{set_label}/depth{depth}"]
            print(label, set_label, depth, json.dumps([x["P1"], x["P2"]]), flush=True)
    t = rows["train_shapes_depth0"]["P1"]
    print(label, "train P1", t["display_mismatch_pct_true_ge_0.01"], t["mean_abs_err"], flush=True)
    res[label] = rows
    result = json.load(open(OUTJ)); result.setdefault("longer_training", {}).update(res)
    json.dump(result, open(OUTJ, "w", encoding="utf-8"), indent=1)
print("done", flush=True)
