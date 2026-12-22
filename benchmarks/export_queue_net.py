"""Exports a queue-aware value net for tools/ContinuationRuntime (ContinuationQueueModel): model.json + one raw little-endian
float32 file per tensor, each with its SHA-256.

Usage: <venv python> export_queue_net.py <model.pt> <out dir> [--id NAME] [--rules auto|as-trained|tetrio] [--weights ema|net|proxy]
                                    [--order-net results/m2/exact-fullboard/order2.f32] [--metrics <evals .pt>]
  model.pt: m5e_next_aware.py (plain state_dict) or m6_gpu_fvi.py (checkpoint with cfg; arch mlp, res or row).
  Nets with the look-ahead inputs (cfg look): the proxy net of the checkpoint is written to <out dir>/small; the runtime ranks with it.
  --order-net: move order net of ContinuationProver, copied next to the model as prover-order.f32 with its SHA-256 in model.json.
  --metrics: net of the other T-spin quantities (m6_evals.py, kind "evals41"), written to <out dir>/metrics. Such a file can also be
  exported alone; its outputs are raw (outputRule "evals41", decoded by ContinuationMetrics).
  --rules auto: m5e nets were trained with the I kicks of 2026-12-15, m6 nets with the corrected TETR.IO kicks.
Weights are not committed (benchmarks/results/m2 is git-ignored)."""
import hashlib
import json
import os
import sys

import torch

RULES = {"as-trained": "srsplus-allminiplus-ikick-core20261215", "tetrio": "srsplus-allminiplus-ikick-tetrio"}
HEAD_LAYERS = {"any": 5, "tsd": 3, "evals41": 41}


def convert(ck, weights="ema"):
    """(config, tensors) of the runtime format from a loaded .pt."""
    if "cfg" not in ck:                                            # m5e: nn.Sequential, board and queue inputs in one matrix
        idx = sorted({int(k.split(".")[1]) for k in ck})
        t = {"input.weight": ck["net.0.weight"], "input.bias": ck["net.0.bias"]}
        for k, i in enumerate(idx[1:-1]):
            t[f"mid.{k}.weight"], t[f"mid.{k}.bias"] = ck[f"net.{i}.weight"], ck[f"net.{i}.bias"]
        t["out.weight"], t["out.bias"] = ck[f"net.{idx[-1]}.weight"], ck[f"net.{idx[-1]}.bias"]
        if t["input.weight"].shape[1] != 155 + 43:
            raise SystemExit(f"{t['input.weight'].shape[1]} inputs: not a queue-aware m5e net")
        return dict(encoding="A155Q43", arch="mlp", width=len(t["input.bias"]), depth=len(idx) - 1, heads=["any"],
                    rules="as-trained", mono="none"), t
    cfg, sd = ck["cfg"], ck[weights]
    if cfg["arch"] not in ("mlp", "res", "row"):
        raise SystemExit(f"arch {cfg['arch']} is not supported by the C# runtime")
    b, q = sd["inb.weight"], sd["inq.weight"]
    emb, tf = cfg["emb"] if cfg["arch"] == "row" else 0, 24 if cfg.get("tfeat") else 0
    lk = 27 if cfg.get("look") else 0
    lock = b.shape[1] - 355 - 2 * emb - tf - lk                        # nets from 2026-12-22 on have the hold lock input
    if lock not in (0, 1):
        raise SystemExit(f"{b.shape[1]} board inputs: unknown feature layout")
    n = 355 + lock
    t = {"input.weight": torch.cat([b[:, :n], q, b[:, n:]], 1), "input.bias": sd["inb.bias"], "out.weight": sd["out.weight"], "out.bias": sd["out.bias"]}
    enc = "A155O200" + "L1" * lock + "Q43"
    if emb:
        enc += f"R{emb}"
        t["emb.abs"], t["emb.rel"] = sd["abs.weight"], sd["rel.weight"]
    if tf:
        enc += "T24"
    if lk:
        enc += "D27"                                                   # m6_common.look_feat
    for k, v in sd.items():
        if k.startswith(("mid.", "norm.")):
            t[k] = v
    return dict(encoding=enc, arch=cfg["arch"], width=cfg["width"], depth=cfg["depth"], heads=list(cfg["heads"]), rules="tetrio",
                mono=cfg.get("mono", "none")), t


def export(src, out, model_id=None, rules="auto", weights="ema", order_net=None):
    ck = torch.load(src, map_location="cpu", weights_only=True)
    evals = ck.get("kind") == "evals41"
    if evals:
        ck = {**ck, "cfg": {**ck["cfg"], "heads": ["evals41"], "mono": "evals41"}}
    if weights != "proxy" and ck.get("cfg", {}).get("look") and "proxy" in ck:
        export(src, os.path.join(out, "small"), f"{model_id or os.path.basename(os.path.abspath(out))}-small", rules, "proxy")
    cfg, tensors = convert({"cfg": ck["pcfg"], "proxy": ck["proxy"]} if weights == "proxy" else ck, weights)
    os.makedirs(out, exist_ok=True)
    entries = []
    for name, v in tensors.items():
        data = v.detach().float().contiguous().numpy().astype("<f4").tobytes()
        with open(os.path.join(out, name + ".f32"), "wb") as f:
            f.write(data)
        entries.append({"name": name, "file": name + ".f32", "shape": list(v.shape), "sha256": hashlib.sha256(data).hexdigest()})
    with open(src, "rb") as f:
        src_hash = hashlib.sha256(f.read()).hexdigest()
    meta = {"formatVersion": 1, "modelId": model_id or os.path.basename(os.path.abspath(out)),
            "rulesId": RULES[cfg["rules"] if rules == "auto" else rules], "encoding": cfg["encoding"], "arch": cfg["arch"],
            "width": cfg["width"], "depth": cfg["depth"], "heads": [{"name": h, "layers": HEAD_LAYERS[h]} for h in cfg["heads"]], "outputRule": cfg["mono"],
            **({"outputs": ck["outputs"], "playedBy": f"beam {ck['spec']} of {ck['policy']}, aiming at P_5"} if evals else {}),
            "source": os.path.basename(src), "sourceSha256": src_hash, "tensors": entries}
    if order_net:
        with open(order_net, "rb") as f:
            data = f.read()
        with open(os.path.join(out, "prover-order.f32"), "wb") as f:
            f.write(data)
        meta["proverOrder"] = {"file": "prover-order.f32", "sha256": hashlib.sha256(data).hexdigest()}
    with open(os.path.join(out, "model.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


if __name__ == "__main__":
    a = sys.argv[1:]

    def opt(name, default):
        return a[a.index(name) + 1] if name in a else default

    if "--metrics" in a:
        export(opt("--metrics", None), os.path.join(a[1], "metrics"), f"{opt('--id', None) or os.path.basename(os.path.abspath(a[1]))}-metrics")
    m = export(a[0], a[1], opt("--id", None), opt("--rules", "auto"), opt("--weights", "ema"), opt("--order-net", None))
    print({k: m[k] for k in ("modelId", "rulesId", "encoding", "arch", "width", "depth", "heads")})
