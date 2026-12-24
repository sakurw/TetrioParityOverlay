"""Every plan the app's search held, in the form the truth tool replays: plans_for_verify.py [run name = app] -> <name>-plans.jsonl"""
import glob, json, os, sys
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "m2", "tspin-audit")
name = sys.argv[1] if len(sys.argv) > 1 else "app"
n = 0
with open(os.path.join(D, f"{name}-plans.jsonl"), "w", newline="\n") as out:
    for f in sorted(glob.glob(os.path.join(D, f"{name}-[0-9].jsonl"))):
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            keys = list(r["plans"])
            n += len(keys)
            out.write(json.dumps({"i": r["i"], "keys": keys, "plans": [{"steps": [{"p": s["p"], "hold": s["hold"], "cells": s["cells"]} for s in r["plans"][k]["steps"]],
                                                                       "lines": r["plans"][k]["lines"], "mini": r["plans"][k]["mini"]} for k in keys]}) + "\n")
print(n, "plans")
