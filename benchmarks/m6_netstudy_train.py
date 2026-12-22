"""Fits networks (m6_netstudy_nets.SNet) to the fixed labels of m6_netstudy_data.py, one spec after the other.

Usage: <venv python> m6_netstudy_train.py <queue.jsonl> [--gb 1.6] [--wait]
Each queue line is a JSON spec: {"name": ..., net keys ..., "n": train states, "samples": M samples, "batch", "lr", "loss": bce|mse|mid,
"label": y1|s1|y2, "ema", "mir": 0|1, "teacher": [names], "tw": weight, "quiet": 1 = no loss on critical states, "mask": share of rows with unknown last queue pieces, "seed", "wd"}. Finished names (fits.jsonl) are skipped; lines can be appended while running.
Results: fits.jsonl; models/<name>.pt (EMA weights). Stop: file STOP-train. A run that is interrupted resumes from ckpt-<name>.pt."""
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import m6_common as C
import m6_netstudy_nets as N
from m6_common import dev

a = sys.argv[1:]
opt = lambda n, d: type(d)(a[a.index(n) + 1]) if n in a else d  # noqa: E731
torch.cuda.set_per_process_memory_fraction(opt("--gb", 1.0) / 16)
torch.set_num_threads(3)
OUT = os.path.join(C.M2, "m6-netstudy")
FITS, MODELS = os.path.join(OUT, opt("--fits", "fits.jsonl")), os.path.join(OUT, "models")
os.makedirs(MODELS, exist_ok=True)
KEYS = ("rows", "hold", "g0", "q", "mf")
_cache = {}


def shards(prefix, n):
    return sum(os.path.exists(os.path.join(OUT, f"{prefix}-{k:03d}.npz")) for k in range(n))


def load_train(n, label):
    """First n states of a fixed random order over the shards used (shards 0..ceil), in CPU memory."""
    size = 1 << 19
    ns = max(1, math.ceil(n / size))
    if _cache.get("key") != (ns, label == "y2"):
        _cache.clear()
        z = [np.load(os.path.join(OUT, f"shard-{k:03d}.npz")) for k in range(ns)]
        d = {}
        for k in KEYS + ("y1", "s1"):
            v = np.empty((ns * size, *z[0][k].shape[1:]), z[0][k].dtype)
            for i, s in enumerate(z):
                v[i * size:(i + 1) * size] = s[k]
            d[k] = torch.from_numpy(v if v.dtype != np.uint16 else v.view(np.int16))
        if label == "y2":
            d["y2"] = torch.from_numpy(np.concatenate([np.load(os.path.join(OUT, f"two-{k:03d}.npz"))["y2"] for k in range(ns)]).view(np.int16))
        d["mf"] = torch.cat([d["mf"], torch.from_numpy(np.concatenate([np.load(os.path.join(OUT, f"look-{k:03d}.npz"))["look"] for k in range(ns)]))], 1)
        _cache.update(key=(ns, label == "y2"), d=d)
    return _cache["d"]


def to_dev(d, i=None):
    x = [(d[k] if i is None else d[k][i]).to(dev, non_blocking=True) for k in KEYS]
    return [x[0]] + [v.long() for v in x[1:4]] + [x[4]]


def lab(v):
    return (v.to(dev).int() & 0xFFFF).float() / 65535


def load_test():
    z = np.load(os.path.join(OUT, "test.npz"))
    lk, T = np.load(os.path.join(OUT, "look-test.npz")), {}
    for g in ("roll", "real"):
        d = {k: torch.from_numpy(z[f"{g}_{k}"]) for k in KEYS}
        d["mf"] = torch.cat([d["mf"], torch.from_numpy(lk[g + "look"])], 1)
        # The empty board has a "test shape", so it is in no training shard; as 6-10% of the test rows it would hide everything else.
        ok = (d["rows"] != 0).any(1)
        ok2 = ok[:len(z[f"{g}_y2"])]
        T[g] = dict(x={k: torch.cat([v[:len(ok2)][ok2], v[len(ok2):][ok[len(ok2):]]]) for k, v in d.items()}, y1=torch.from_numpy(z[f"{g}_y1"].view(np.int16))[ok], y2=torch.from_numpy(z[f"{g}_y2"].view(np.int16))[ok2])
    return T


@torch.no_grad()
def predict(net, d, mir=True, chunk=4096):
    p, m = [], []
    for i in range(0, len(d["rows"]), chunk):
        x = to_dev(d, slice(i, i + chunk))
        p.append(torch.sigmoid(net(*x)))
        if mir:
            m.append(torch.sigmoid(net(*N.mirror(x))))
    p = torch.cat(p)
    return (p, (p + torch.cat(m)) / 2) if mir else p


def metrics(p, y, h=None):
    e = (p - y).abs()
    mid = (y > .05) & (y < .95)
    r = {"mae": [round(v, 5) for v in e.mean(0).tolist()], "bias": [round(v, 5) for v in (p - y).mean(0).tolist()], "all": round(e.mean().item(), 5), "mid": round(e[mid].mean().item(), 5),
         "rmse": round(e.square().mean().sqrt().item(), 5), "in005": round((e <= .005).float().mean().item(), 4), "in005_mid": round((e[mid] <= .005).float().mean().item(), 4),
         "in02": round((e <= .02).float().mean().item(), 4), "p99": round(e.flatten().float().kthvalue(int(e.numel() * .99)).values.item(), 4)}
    return r


def evaluate(net, T, label, full=False):
    out = {}
    for g, t in T.items():
        n = None if label != "y2" else len(t["y2"])
        d = {k: v[:n] for k, v in t["x"].items()}
        y = lab(t["y2"] if label == "y2" else t["y1"])
        if full:
            p, m = predict(net, d)
            out[g], out[g + "_mir"] = metrics(p, y), metrics(m, y)
            h = (((d["rows"].to(dev).int()[:, :, None] >> C.BITS) & 1) * C.YS[None, :, None]).amax(1).amax(1)
            x = to_dev(d)
            cr = N.critical(x[1], x[3], x[4])
            for k, v in (("crit", cr), ("quiet", ~cr)):
                w = v[:, None] & (y > .05) & (y < .95)
                out[g][k] = {"share": round(v.float().mean().item(), 4), "all": round((m - y).abs()[v].mean().item(), 5), "mid": round((m - y).abs()[w].mean().item(), 5), "raw": round((p - y).abs()[v].mean().item(), 5), "rmse": round((m - y)[v].square().mean().sqrt().item(), 5),
                             "in005": round(((m - y).abs()[v] <= .005).float().mean().item(), 4), "in005_mid": round(((m - y).abs()[w] <= .005).float().mean().item(), 4), "p99": round((m - y).abs()[v].flatten().kthvalue(int(.99 * v.sum().item() * 5)).values.item(), 4)}
            out[g]["by_top"] = {f"{lo}-{hi}": round((m - y).abs()[(h >= lo) & (h <= hi)].mean().item(), 5) for lo, hi in ((0, 5), (6, 9), (10, 13), (14, 20))}
        else:
            r = metrics(predict(net, d, False), y)
            out[g] = [r["all"], r["mid"]]
    return out


def fit(s, T):
    n, B, total = int(s.get("n", 2 ** 21)), s.get("batch", 8192), s.get("samples", 50) * 1e6
    label, loss_kind, lr = s.get("label", "y1"), s.get("loss", "bce"), s.get("lr", 1e-3)
    D = load_train(n, label)
    ntot = len(D["rows"])
    perm = torch.randperm(ntot, generator=torch.Generator().manual_seed(11))[:n]
    if n <= 1 << 22:                                                                                # small sets live on the GPU (about 90 bytes per state)
        D = {k: D[k][perm].to(dev) for k in KEYS + (label,)}
        perm = torch.arange(n, device=dev)
    torch.manual_seed(s.get("seed", 0))
    net = N.SNet(**{k: s[k] for k in N.DEFAULT if k in s}).to(dev)
    ema = N.SNet(**{k: s[k] for k in N.DEFAULT if k in s}).to(dev).eval().requires_grad_(False)
    if s.get("init"):
        net.load_state_dict(torch.load(os.path.join(MODELS, s["init"] + ".pt"), map_location=dev)["sd"])
    ema.load_state_dict(net.state_dict())
    teach = [load_model(t) for t in s.get("teacher", [])]
    decay = [p for k, p in net.named_parameters() if p.ndim >= 2]
    O = torch.optim.AdamW([{"params": decay, "weight_decay": s.get("wd", 1e-5)}, {"params": [p for p in net.parameters() if p.ndim < 2], "weight_decay": 0.}], lr=lr, fused=True)
    U = int(total / B)
    ck = os.path.join(OUT, f"ckpt-{s['name']}.pt")
    u0, t_prev, curve = 0, 0., []
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev)
        net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); O.load_state_dict(c["opt"])
        u0, t_prev, curve = c["u"], c["t"], c["curve"]
        torch.manual_seed(1000 + u0)
    t0 = last = time.time()
    K = 32
    ev = {int(U * f) for f in (.125, .25, .5, .75)}
    for u in range(u0, U):
        j = u % K
        if j == 0 or u == u0:
            idx = perm[torch.randint(n, (K * B,), device=perm.device)]
            xb = to_dev(D, idx)
            yb = lab(D[label][idx])
        sl = slice(j * B, (j + 1) * B)
        x, y = [v[sl] for v in xb], yb[sl]
        if s.get("mir", 1):
            h = B // 2
            x = [torch.cat([p[:h], q]) for p, q in zip(x, N.mirror([v[h:] for v in x]))]
        if s.get("mask"):                                                                       # last 1..4 queue pieces unknown (7): the net learns the mean over them
            k = torch.where(torch.rand(B, device=dev) < s["mask"], torch.randint(1, 5, (B,), device=dev), 0)
            x[3] = torch.where(torch.arange(5, device=dev) >= (5 - k)[:, None], 7, x[3])
        if teach:
            with torch.no_grad():
                tv = sum((torch.sigmoid(t(*x)) + torch.sigmoid(t(*N.mirror(x)))) / 2 for t in teach) / len(teach)
            y = s.get("tw", 1.) * tv + (1 - s.get("tw", 1.)) * y
        O.zero_grad(set_to_none=True)
        M = s.get("micro", 8 if any(":" in e for e in s.get("enc", [])) else 1)                       # memory: gradient accumulation for board encoders
        for w in range(M):
            c = slice(w * B // M, (w + 1) * B // M)
            z, yc = net(*[v[c] for v in x]), y[c]
            if s.get("quiet"):                                                                  # critical states are left to the search
                ok = ~N.critical(x[1][c], x[3][c], x[4][c])
                z, yc = z[ok], yc[ok]
            if loss_kind == "mse":
                loss = 4 * F.mse_loss(torch.sigmoid(z), yc)
            else:
                l = F.binary_cross_entropy_with_logits(z, yc, reduction="none")
                if loss_kind == "mid":
                    l = l * (.5 + 4 * yc * (1 - yc))
                loss = l.mean()
            (loss / M).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, foreach=True)
        g = (u + 1) / U
        for pg in O.param_groups:
            pg["lr"] = lr * min(1., (u + 1) / 500) * (.01 + .99 * .5 * (1 + math.cos(math.pi * g)))
        O.step()
        d = min(s.get("ema", .999), (u + 1) / (u + 10))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - d)
        if u + 1 in ev:
            curve.append([round((u + 1) * B / 1e6, 1), evaluate(ema, T, label)])
            print(s["name"], curve[-1], round(time.time() - t0), "s", flush=True)
        stop = u % 64 == 63 and any(os.path.exists(os.path.join(OUT, f)) for f in ("STOP-all", "STOP-train"))
        if stop or u % 64 == 63 and time.time() - last > 300:
            last = time.time()
            torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=O.state_dict(), u=u + 1, t=t_prev + time.time() - t0, curve=curve), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            if stop:
                sys.exit()
    fit_s = t_prev + time.time() - t0
    with torch.no_grad():                                                                       # error on training states (same labels)
        i = perm[:60_000]
        tr = metrics(predict(ema, {k: D[k][i] for k in KEYS}, False), lab(D[label][i]))
    r = {**s, "params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "macs_M": round(N.macs(ema) / 1e6, 2), "fit_s": round(fit_s), "curve": curve,
         "train": {k: tr[k] for k in ("all", "mid", "rmse")}, **evaluate(ema, T, label, True)}
    if label == "y1":
        r["vs_y2"] = {g: evaluate(ema, T, "y2", True)[g + "_mir"]["mid"] for g in ("roll", "real")}
    torch.save({"spec": ema.spec, "sd": ema.state_dict()}, os.path.join(MODELS, s["name"] + ".pt"))
    if os.path.exists(ck):
        os.remove(ck)
    return r


def load_model(name):
    c = torch.load(os.path.join(MODELS, name + ".pt"), map_location=dev)
    n = N.SNet(**c["spec"]).to(dev).eval().requires_grad_(False)
    n.load_state_dict(c["sd"])
    return n


if __name__ == "__main__":
    T = load_test()
    while True:
        done = {json.loads(l)["name"] for l in open(FITS, encoding="utf-8")} if os.path.exists(FITS) else set()
        todo = [s for s in (json.loads(l) for l in open(a[0], encoding="utf-8") if l.strip()) if s["name"] not in done]
        ready = [s for s in todo if shards("look", 200) * 2 ** 19 >= s.get("n", 2 ** 21) and (s.get("label") != "y2" or shards("two", 200) * 2 ** 19 >= s.get("n", 2 ** 21))
                 and all(t in done for t in s.get("teacher", [])) and (not s.get("init") or s["init"] in done)]
        if os.path.exists(os.path.join(OUT, "STOP-train")):
            break
        if not ready:
            if not todo and "--wait" not in a:
                break
            time.sleep(20)
            continue
        s = ready[0]
        try:
            r = fit(s, T)
        except torch.cuda.OutOfMemoryError as e:
            r = {**s, "error": str(e)[:200]}
        torch.cuda.empty_cache()
        with open(FITS, "a", encoding="utf-8") as f:
            f.write(json.dumps(r) + "\n")
        print("DONE", s["name"], {k: r.get(k) for k in ("macs_M", "fit_s", "train")}, {g: (r[g]["all"], r[g]["mid"], r[g + "_mir"]["all"], r[g + "_mir"]["mid"], "crit", r[g]["crit"]["all"], "quiet", r[g]["quiet"]["all"], r[g]["quiet"]["mid"]) for g in ("roll", "real") if g in r}, flush=True)
