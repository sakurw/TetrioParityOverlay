"""Fix test: continue the existing FVI model with many more backups (frequent target sync, small lr). 2026-12-14.
Usage: SPLIT=profile NO_REPLAY_CHECK=1 python fvi_diag3_finetune.py <layers dir> <out dir> [steps] [sync] [lr] [seed]"""
import copy, json, math, os, sys, time
LAYERS, OUTD = sys.argv[1], sys.argv[2]
FT, SYNC, LR, SEED = int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fvi_diag_common.py"), encoding="utf-8").read(), "fvi_diag_common.py", "exec"))
tag = f"fvi_seed{SEED}_ft{FT}_sync{SYNC}_lr{LR}"
model = MLP(1024, 4).to(dev); model.load_state_dict(torch.load(os.path.join(LAYERS, MODELS_DIR, f"fvi_s100000_sync2000_seed{SEED}.pt")))
TR, U = TRAIN_U[:20000], TEST_U[:20000]
EXTR = EX[TR]
log = []
def probe(step, t0):
    model.eval(); v = net_value([model], TR); b = search_value(TR, 1, lambda i: net_value([model], i)); model.train()
    row = {"step": step, "min": round((time.time() - t0) / 60, 1), "bias": [round(x, 5) for x in (v - EXTR).mean(0).tolist()],
           "mae": [round(x, 5) for x in (v - EXTR).abs().mean(0).tolist()], "resid_bias": [round(x, 5) for x in (b - v).mean(0).tolist()]}
    log.append(row); print(json.dumps(row), flush=True)
def final(label):
    model.eval(); row = {}
    for lab, idx in (("uniform", U), ("replay", TEST_R)):
        ex = EX[idx]
        for depth in (0, 3):
            v = search_value(idx, depth, lambda i: net_value([model], i)); sc = score(v, ex)
            row[f"{lab}/depth{depth}"] = {"P1_mismatch_nz": sc["P1"]["display_mismatch_pct_true_ge_0.01"], "P2_mismatch_nz": sc["P2"]["display_mismatch_pct_true_ge_0.01"],
                                          "mae": [round(x, 5) for x in (v - ex).abs().mean(0).tolist()], "bias": [round(x, 5) for x in (v - ex).mean(0).tolist()]}
    print(label, json.dumps(row), flush=True); return row
res = {"before": final("before")}
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
gt = torch.Generator(device=dev); gt.manual_seed(900 + SEED)
target = copy.deepcopy(model).eval(); t0 = time.time(); model.train()
for s in range(FT):
    if s % SYNC == 0: target.load_state_dict(model.state_dict())
    if s % 1000 == 0: probe(s, t0)
    for pg in opt.param_groups: pg["lr"] = LR * 0.5 * (1 + math.cos(math.pi * s / FT)) + 1e-6
    b = sample_states(train_shapes, 4096, gt)
    with torch.no_grad(): y = search_value(b, 1, lambda i: net_value([target], i))
    with torch.autocast("cuda", dtype=torch.bfloat16): logits = model(b).float()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
probe(FT, t0)
res["after"] = final("after"); res["log"] = log; res["peak_gpu_mib"] = torch.cuda.max_memory_allocated() // 2**20
torch.save(model.state_dict(), os.path.join(OUTD, tag + ".pt"))
json.dump(res, open(os.path.join(OUTD, tag + ".json"), "w"), indent=1)
print("done peak MiB", res["peak_gpu_mib"])
