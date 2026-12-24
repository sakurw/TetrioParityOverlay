# Proof-Violation Diagnosis and Multi-Aim B-Tree Retraining Pilot Plan (2026-12-24)

## 1. Question 2: Which Single Check Explains the One Proof Violation?

In `new/exp1b_clean_gate.py` (`eval_dataset`, lines 655–663), predictions are clamped strictly to `ds["hi_disp"]` (`assert (pred_5layer <= ds["hi_disp"] + 1e-12).all()`) and then checked against the offline oracle proof upper bound `ds["hi"]` (`8 s` C# prover + `2 s` Rust exact solver):
```python
pred_5layer = np.maximum.accumulate(np.clip(pred_5layer, 0.0, 1.0)[:, ::-1], axis=1)[:, ::-1]
pred_5layer = np.minimum.accumulate(np.clip(pred_5layer, ds["lo_disp"], ds["hi_disp"]), axis=1)
pred_5layer = np.clip(pred_5layer, ds["lo_disp"], ds["hi_disp"])
...
new_upper_viol = int((((d2_1 - 0.005) > ds["hi"] + 1e-6) & ~((d2_0 - 0.005) > ds["hi"] + 1e-6)).sum())
```
Because `pred_5layer <= ds["hi_disp"]` everywhere, a violation can **only** occur at a single `(state i, layer n)` cell where `ds["hi"][i, n] < d2_1[i, n] - 0.005 <= ds["hi_disp"][i, n]`.

**The single check that explains it:**
Locate the one violating `(i, n)` index via `np.argwhere(((d2_1 - 0.005) > ds["hi"] + 1e-6) & ~((d2_0 - 0.005) > ds["hi"] + 1e-6))` and inspect `(i, n, v[i, n], cal_bt_before_max_accum[i, n], pred_5layer[i, n], hi_60[i, n], ds["hi"][i, n])` where `hi_60[i, n]` is the app's true `60 ms` runtime prover upper bound on state `i` (`AcceptanceApp` / `reliability-dump`):
1. **Missing `60 ms` uncertified bound on `v4` vs true offline-only bound (`hi_60 > hi_8s`):** On `v4`, `shown-candidate.tsv` did not store uncertified `60 ms` bounds, so `load_clean_dataset("v4")` set `hi_disp = 1.0` for all `~cert` states. If `hi_60[i, n] <= ds["hi"][i, n]`, the live app's `60 ms` clamp already blocks it. If `hi_60[i, n] > d2_1[i, n] - 0.005 > ds["hi"][i, n]` (as **must** hold for the `1` violation on `v3`, where `dev-W5.tsv` `60 ms` bounds *were* applied), `60 ms` was too short to prove the `8 s` / `2 s` upper bound `ds["hi"]`.
2. **Direct `B-tree` overshoot vs line-655 upward `maximum.accumulate`:** Comparing `cal_bt` before vs after line 655 on that same cell immediately distinguishes direct `B-tree` (`K=3` max / logit shift, e.g., `P_2` `K=3` `+0.0280` bias on `v4` and `3 -> 6` wrong count on `v3`) from line 655's right-to-left `maximum.accumulate` pulling an untouched earlier layer (e.g., `P_1` or an `8 s`-exact `~cert` `P_2`/`P_3` excluded from `undec_layer`) up to a raised later layer (note `refit_w5.w5` and `exp2_b2_tree_refiner.py` apply only downward `minimum.accumulate`).

---

## 2. Why the Five Failed Trainings in `docs/GOAL_TASKS.md` Failed and What Is Different Now

| # | Failed training in `docs/GOAL_TASKS.md` | Why it failed | What is different in this pilot (`exp5`) |
|---|---|---|---|
| 1 | **Plan-prover candidate net** (`証明の計画の候補を学習で出すこと`, `TRUTH_AUDIT_20261223.md` §5) | Even injecting 100% oracle plans only cut `P_5` proof median `85.2 s -> 25.6 s` (`> 20 s` stop rule); permutation counting + leaf proofs take ~2/3 of runtime. | Trains the runtime `P_1..P_5` value (`row 1024x4`) and `proxy` (`mlp 512x3`) nets directly on undecided tall `B-tree` values; runtime inference keeps its fixed `80 ms` CPU / fast GPU budget. |
| 2 | **Replay-start expansion in self-play FVI** (`学習の開始局面を増やすためのリプレイ集め`, `ALTERNATIVES_FABLE_20261223.md`) | 1-step/$\lambda$-TD self-play (`run9–10`) had identical error on exact training boards (distance `0`: `0.0328`) and unseen test boards (`0.0363`); bottleneck is `(board × hidden-bag horizon)` + TD bootstrap, not board diversity. | Consumes zero new replays; replaces 1-step TD with low-variance multi-step `B-tree(aim=1..5)` Rao-Blackwellized targets on both visible-queue states and masked `5`-ply search leaves (`q=[7]*5`). |
| 3 | **Width-24 search-leaf TD / control-sum fine-tuning (`run15`, `run16`)** (`G3` & `やらないこと`, `M6_GPU_FVI_20261222.md`) | Teacher had the same policy strength (`aim=5`-heavy), high 1-game rollout variance + TD bootstrap (`L_t = M_t + \lambda(Y_t - U_t)`), and cycled on `8,949` fixed starts, overfitting in `30–91 min` at `~0.091` RMSE (`P_5 ~0.10`). | Detached frozen-`run15` `B-tree` expectation targets (no TD bootstrap `Y_t`, ~`20–40x` lower target variance than 1-game outcomes) across **all `aim = 1..5`** simultaneously, fresh Sobol queue draws, `REUSE <= 3`. |
| 4 | **Width-64 search-leaf TD fine-tuning (`run17`)** (`幅 64 に合わせた run17`, `M6_GPU_FVI_20261222.md`) | Trained on max-selected `64:5` leaves with single-aim noisy 5-move TD rollouts and `0.01` off-layer anchor; all `6` checks worsened RMSE by `+4.3%..+6.6%` and pushed exact `P_2` bias past `-0.02`. | Labels **every** training state and masked leaf across all `5` layers (`aim = 1..5`) simultaneously (no off-layer starvation), includes `rank 33..128` proxy-excluded leaves (not just `top-32` max leaves), and anchors `20%` of every batch on certified `P_1..P_3` `w-labels`. |
| 5 | **Player-`B` game-outcome + sibling-diff pilot** (`強い打ち手 B の対局からネットを学習し直すこと`, `EXPERT_PILOT_20261224.md`) | Noisy 1-game `B` outcomes (`60% P_5, 30% P_4, 10% P_3, 0% P_1..P_2`) + global upward `level_shift` (`+0.096`) + top-4 leaf pairwise loss (unstored leaves took over the max); strength stayed `-0.003..+0.009` (`< +0.01`) while exact `P_2/P_3` drifted `+0.09..+0.13` high. | **Zero global `level_shift` and zero 1-game outcome/TD labels**: direct `B-tree(aim=1..5)` supervision on visible boards + `top-32` & `top-128 \ top-32` masked leaves for both `net` and `proxy`, gated directly on out-of-sample `v4` `V^B(aim=n)` value MSE + exact `P_2/P_3` bias + `0` proof violations. |

---

## 3. Multi-Stage Retraining Pilot Design, Per-Stage Gates, and GPU Budget

### Data Hygiene (Fixed Across All Stages)
- **Training boards & leaves:** Drawn strictly from pre-`2026-12-15` allowed training-split replay games (`m6_expert.starts()` + `random_starts(held)` tall boards), excluding `excluded_games()` (twin-recording closed: `real.npz` test split, `1,000` validation games, `acceptance`, `acceptance-final`, `truth-audit`), excluding `256` held-out `ckpt_dev` games (`93` twin-closed games), excluding all boards and mirror boards of `v3`, `v4`, and `ckpt_dev`, and excluding `m6_common.held_out` mirror-closed test shapes.
- **In-training checkpoint selection:** `256` held-out training-split undecided tall states (`ckpt_dev`) only.
- **Calibration & Out-of-Sample Gate:** `v3` (`180` undecided tall states) fits at most the `1`-parameter per-layer tapered logit shift (or `shownValue` mix in 5b); **`v4` (`189` undecided tall states, `160` paired `B(aim=n)` games from `exp1b`) + `truth-audit` (`444` states) are touched strictly once per stage as the out-of-sample refutation gate.**

### Stages, Gates, and GPU Hours (RTX 4080 SUPER vs A100)

| Stage | Work (detached frozen-`run15` `B-tree` targets, `aim = 1..5`, no TD) | RTX 4080 SUPER | A100 | Fixed Pass Gate (Refuted -> STOP immediately if any check fails) |
|---|---|---:|---:|---|
| **5a (Refutation Pilot)** `new/exp5a_btree_retrain_pilot.py` | `1,200` visible-queue tall `W`-states (exact `1/\|bag\|` 6th-piece enumeration × `B-tree` `K=3, m=2, L=8, aim=1..5`) + `1,200` masked `5`-ply leaves (`50%` `top-32`, `50%` `top-128 \ top-32` proxy-missed, `Q=4` Sobol queues × `B-tree` `K=3, m=2, L=8, aim=1..5`) + `20%` certified `P_1..P_3` `w-labels`; `1,200` AdamW steps (`REUSE=3`) on `net + proxy`. | **`~1.1 h`** (hard cap **`<= 2.0 h`**) | **`~0.7 h`** (`<= 1.3 h`) | **(1)** `v4` OOS undecided tall `P_2..P_5` `64:5 (top=32)` noise-removed MSE vs `V^B(aim=n)` drops **`>= 12%` (`S_gain >= 0.12`) and `> 2.0` paired SE** over `run15`; **(2)** held-out `proxy` `top=32` `B-tree` regret does not worsen (`<= +0.002`) and drops `>= 10%` (or `+2.0` pts move match); **(3)** `truth-audit` exact `P_2` & `P_3` `\|signed bias\| <= 0.020` and MAE within `+1.0` SE of `run15`; **(4)** `new_proof_upper_violations == 0` on `v3`, `v4`, and `truth-audit`. |
| **5b (Scaled Multi-Aim Distillation)** | Only if 5a passes: `12,000` visible tall `W`-states (`m=4, L=16, K=3, aim=1..5`, incl. `B`-trajectory mid-game restarts with fresh queues) + `8,000` masked `5`-ply leaves (`Q=6` queues × `m=3, L=8`) + `w-labels` & move-level `labels-v*` bounds; refit `24/64` `shownValue` mix + `4`-range shifts on `refit-w5` fit sets only. | **`~4.6 h`** | **`~3.0 h`** | **(1)** `v4` OOS `P_2..P_5` `m=0` MSE cut **`>= 25%` (`> 2.5` SE)** vs `W5`, AND `1-cand` `m=4/6` rollout residual `S_residual <= 0.20` (`S_tree6 >= 0.80` without `K=3`); **(2)** `v4` `1,600`-state wrong share **`<= 2.50%`**, Criterion 1a `>= 95.0%`, `0-5` wrong `<= 0.50%`, `0` new proof violations, exact `P_2/P_3` `\|bias\| <= 0.020`. |
| **5c (C# 80 ms Export, Reliability & `aim=n` Pre-`v5` Gate)** | Only if 5b passes: export `Net + proxy` to C# (`p95 <= 80 ms`), refit reliability classes `A/B/C`, run C# `80 ms + 60 ms prover` + paired `aim=1..5` (`600/650` games) verification on `v4` before freezing `v5`. | **`~2.5 h`** | **`~1.7 h`** | `v4` live C# `80 ms` `"some value wrong" <= 2.00%`, Criterion 1a `>= 95.0%`, `0-5` wrong `<= 0.50%`, `p95 <= 80 ms`, class A `> 0.005` error `== 0`, class B90 coverage `>= 90% (-2 SE)`, `0` new proof violations -> only then freeze formal test `v5` with `aim=n` games. |
| **Total GPU Hours** | **Expected stop at 5a: `~1.1 h` (4080S) / `~0.7 h` (A100)**; **Full 5a+5b+5c if all pass:** | **`~8.2 h`** | **`~5.4 h`** | Strict stop at the first failed gate; never tune thresholds after seeing `v4`. |

---

## 4. Honest Prediction: Why We Expect Stage 5a (or 5b) to Fail

**We predict that this retraining pilot will FAIL (most likely already at Gate 5a's `>= 12%` / `> 2.0 SE` out-of-sample `v4` MSE cut, and almost certainly before Gate 5b's `<= 2.5%` wrong-value target), for three quantitative reasons already established in this repository:**
1. **The `~0.11` root scatter is multi-bag horizon combinatorics, not noisy labels or missing board coverage:** `LOOKAHEAD_ANALYSIS_20261223.md` (§1.2, §3.1) showed that `~80%` of root MSE decomposes into orthogonal per-ply lookahead innovations $D_0 \dots D_5$ (`26%, 20%, 15%, 7%, 6%, 4%`) that could **not** be predicted even when noiseless `32`-line rollout means replaced 16-game outcomes, and `ALTERNATIVES_FABLE_20261223.md` showed identical error on boards seen thousands of times during training (`0.0328` vs `0.0363`). At a `5`-ply masked leaf (`q = [7,7,7,7,7]`), the network sees **zero** future pieces—only `(board, hold, bag)`—so it cannot foresee whether specific upcoming piece orders permit the `1–2` TSTs or timely `T` placements needed before row 21 (`FAILURE_PROOFS_20261223.md`).
2. **Even explicit `11`-ply (`6` visible + `m=6` reveals) search in `exp1b` left `S_residual = 0.2979` (`RMSE = 0.0609`, `3.78%` wrong states on `v4`):** Compressing deeper multi-step `B-tree` evaluations back into a single static `9.9M` `row` MLP and `512x3` `proxy` MLP at `m=0` cannot recover more information than `exp1b`'s explicit `m=6` search itself had, and `EXPERT_ITERATION_20261224.md` / `EXPERT_PILOT_20261224.md` already found that `5`-ply leaf value differences failed to generalize out-of-sample (`77.9–79.1%` vs `78.8–79.7%`).
3. **Why Stage 5a (`<= 2.0` GPU h) is still the right final test:** The one untested mechanism is removing `run15`'s `+0.08` max-selected masked-leaf optimism and `proxy` `top-32` pruning blind spots using **clean, zero-TD, variance-reduced `B-tree` targets across all five aims `aim = 1..5` simultaneously** (preventing `m6_expert`'s `+0.09..+0.13` single-aim bias bleed onto `P_2/P_3`). If even direct 5-aim `B-tree` supervision on `top-32` + `top-128 \ top-32` masked leaves cannot cut `v4` out-of-sample `m=0` MSE by `12%` (`> 2.0 SE`) in `~1` GPU hour, leaf/proxy retraining on this architecture is decisively refuted without wasting `8+` GPU hours.

## 結果: 段階 5a は不合格（2026-12-24 23:32）

- **学習するほど、開発用 256 局面の二乗誤差が増えました**（学習前 0.00386、40 回目 0.00579、80 回目 0.00735）。2 回続けて悪くなったので、決めたとおり途中で止まりました。
- 一番良いのは学習前の run15 のままでした。そのため v4 での差はちょうど 0 で、条件（12% 以上減る）を満たしません。先に決めた規則により、**段階 5b と 5c には進みません。**
- 手本は、見えているミノの盤面 1,200 個と、見えていない先の盤面 1,200 個でした。手本の数を増やせば違う結果になるかは、確かめていません。
- 小さいネット（手の候補を絞る役）が良い手を落とす損は、40 回目で 0.0394 から 0.0304 に減りました。ただし、選ぶ規則は値の誤差だったので、この版は残していません。これだけを学習する案は、別の実験として条件を決め直す必要があります。
- かかった時間は約 8 分でした。計画の 1.1 時間より短いのは、手本作りが見込みより速く、学習が途中で止まったためです。
- 動かす前に、`move_feats` に渡す余分な引数を 1 つ直しました。
