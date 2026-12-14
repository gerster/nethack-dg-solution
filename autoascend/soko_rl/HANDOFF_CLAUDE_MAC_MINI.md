# NetHack Sokoban RL — Mac Mini Handoff (for Claude)

**Date:** 2026-12-11
**Machine:** Local Apple M4 Pro Mac Mini (`12` cores: 8P+4E, `48 GB` unified RAM, `torch 2.14.0` with **MPS GPU active**, `$0/hr`)
**Cloud Constraint:** **ALL 4 GCP VMs are `TERMINATED` (`$0/hr`). Do NOT start any cloud VMs** — run everything strictly locally on this Mac Mini (`$0/hr`).
**Repo:** `/Users/davidgerster/Claude/nethack/dg_dev` (branch `dev`, base `bb31a4d` = `Pkg34`, Linux 948-seed `305/948 = 32.17%`, Mac `dev300` `86/300 = 28.7%`)
**Python Venv:** `/Users/davidgerster/Claude/nethack/.venv/bin/python` (`torch 2.14.0` + `mps`, `nle 1.3.0`, `numpy`, `scipy`, `sklearn`)
**Config Safety:** `SOKO41_RL_COMBAT_V1 = False` and `SOKO41_RL_ENTRY_ROUTER_V1 = False` in `autoascend/jf_config.py`; `242/242` unit tests (`18/18` in `tests/test_soko41_rl.py`) pass; **zero blind sets touched**.

---

## 1. What Was Built & Verified

### Track A — Episode-Level `4:1` First-Combat Confidence Router (Pure-NumPy)
- **Code:** `autoascend/soko_rl/entry_router.py`, wired into `Soko41RLController` (`controller.py`) and `jf_config.py` (`SOKO41_RL_ENTRY_ROUTER_V1`, `SOKO41_RL_ROUTER_PATH`, `SOKO41_RL_ROUTER_AUX_WEIGHTS_PATH`, `SOKO41_RL_ROUTER_THRESHOLD`).
- **Key Discovery:** Raw `4:1` entry features had near-random routing signal (`AUC ~0.50`), whereas probing `r2`/`r3` policy confidence strictly **once** at the first `4:1` combat turn (`10` features: `V_r2, V_r3, entropy_r2, entropy_r3, max_p_r2, max_p_r3, sym_kl(r2,r3), p_move, p_wait, top1_margin`) predicts `r2 > Pkg34` with **`AUC = 0.619`** strictly out-of-fold!
- **Verified Benchmarks:**
  - Disjoint Linux `val_4_1` (`n=456`): `Pkg34 = 253/456 (55.48%)`, `r2 = 289/456 (63.38%)`, **10-feature Ridge OOF = `298/456 (65.35%, +9 over r2, +45 over Pkg34)`** at `thr=0.0`.
  - **Live Full-Game Mac `dev300` (`n=300`, `0` errors, exact `0/300` Pre-Sokoban / `4:1` arrival churn):**
    - `Pkg34` (`bench/pkg34_dev300_mac_local`): **`86/300 (28.7%)`**, `conv_41=62.3%`, `drops=38`
    - `r2` pure RL (`bench/soko41_ppo_v3_6302_dev300_local`): **`86/300 (28.7%)`**, `conv_41=61.9%`, `drops=32`
    - **Track A Router (`bench/track_a_router_conf10_dev300_mac`, using `weights/soko41_router_conf10_v1.npz`):** **`88/300 (29.3%)`**, `conv_41=63.8%`, `drops=33` (`+19/-17` vs `Pkg34`, `+8/-6` vs `r2`; Oracle `Pkg34 ∪ r2 = 110/300`).

### Track B — RL v4 (`31ch × 21 × 21` + Lossless Species Embeddings + BotHack Solver Overlay)
- **Code:**
  - `features.py`: `GRID_CHANNELS = 31` (`ch0..25` identical v3 + `ch26..29` read-only BotHack solver overlay with zero `global_logic` mutation + `ch30` lossless monster species ID `0..383`).
  - `model.py` & `numpy_policy.py`: `nn.Embedding(384, 16, padding_idx=0)` concatenated to `46ch` into `conv_stem` & `center_fc`, exact `<1e-5` PyTorch/NumPy parity, plus `LegacyV3NumpyPolicy` auto-dispatch so banked v3 `r2`/`r3` weights run bit-identically inside v4.
  - `train_bc_ppo.py`: length-normalized RLOO (`--grpo-len-norm`), `--drop-penalty 0.25`, and packed `bc_shard_*.npz` streaming.
  - `harvest_router_and_bc.py` & `run_mac_mini_v4_pipeline.sh`: 100% local Mac Mini pipeline (note: Linux `x86_64` action tapes diverge on macOS `arm64`, so native Mac checkpoints are generated locally at `~1,250–1,350` full games/hr on 10 cores).

---

## 2. Overnight Mac Mini Pipeline Results (PID `96497` — at `PPO upd 117/120` as of `07:39`, ~10 min from done)

Log: `/Users/davidgerster/Claude/nethack/soko41_rl_data/mac_v4_pipeline.log`
Outputs: `/Users/davidgerster/Claude/nethack/soko41_rl_data/mac_v4_pipeline/`

- **Stage 1–2 (Native Mac Data Gen):** Generated **`308`** native Mac disjoint `val_ckpts` (`979000001..600`) and **`2,805`** native Mac `train_ckpts` (`978000001..6000`, `0` errors) + `bc_pkg34_raw`.
- **Stage 5 (v4 BC on MPS, 18 epochs, `1,708` train / `90` val winning eps):** `val_ce=0.6201`, `val_acc=77.89%` (`nw=73.78%`, `fw_nw=71.33%`), Gate 1 `val_4_1 = 174/308 (56.49%, d=87, dr=45)`. Saved to `v4_bc_run/bc_best.{pt,npz}`.
- **Stage 6 (v4 Online PPO on MPS, `gamma=0.999`, `drop_penalty=0.25`, EMA):**
  - **Best checkpoint (`v4_ppo_run/best_val.{pt,npz}` at `636,920` steps):** **`190/308 = 61.69%`** (`62.71%` clean, `d=76, dr=37, err=5`) — **beats BOTH `Pkg34` (`173/302 = 57.28%`, `+4.4pp`) AND `r2` (`181/302 = 59.93%`, `+1.8pp`) on native Mac `val_4_1`, while cutting drops from `51 → 37`!**
  - Drifted down to `55.5–58.4%` after `800k+` steps as `kl_bc_coef` annealed to `0.01` and `ent` collapsed to `0.08–0.10`.

---

## 3. Two High-Impact Bugs Spotted in the Overnight Log (Fix First!)

1. **BC `--bc-label-smoothing 0.02` + `-1e9` Masked Logits Bug (`tr_ce = 14,615,395`!):**
   - In `train_bc_ppo.py`, `F.cross_entropy(logits, a, label_smoothing=0.02)` puts `0.02/27` target mass on **illegal masked actions (`-1e9`)**, adding `~1.46e7` to `tr_ce` and sending massive spurious gradients into masked action logits!
   - **Fix:** Either set `--bc-label-smoothing 0.0` OR compute label smoothing strictly over the legal action mask `m` (`p_smooth = (1 - eps) * one_hot(a) + eps * m / m.sum(-1, keepdim=True)`). Re-training v4 BC with this fixed (takes ~1.5 hrs on MPS) should jump `val_acc` and Gate 1 `val_4_1` substantially!
2. **Stage 3 `track_a_train` Error Rate (`n=650` clean out of `2,805` in `paired_train.npz`, yielding only `107` `r2_rescues` instead of `~500+`):**
   - Inspect `mac_v4_pipeline/track_a_train/router_harvest_run_r2.npz` (`has_error` / `ep_cache/*.npz` `error_str`) to see why ~2,155 of 2,805 train checkpoints marked `has_error=True` (likely `ProcessPoolExecutor` reusing worker processes across many NLE episodes without `max_tasks_per_child=1` or an NLE/oracle handle leak; notice `val` had `302/308` clean while `train` hit errors after ~650!).
   - Fixing that unlocks all `2,805` clean paired Mac train episodes (for Track A router refit + `~500+` extra `r2` rescue demos for v4 BC!).

---

## 4. Immediate Next Actions (Prioritized for 30% → 35%+)

1. **Gate Overnight `v4_ppo_run/best_val.npz` (`190/308 = 61.69%`) on Mac `dev300` (~13 min, `$0`):**
   - Test BOTH pure RL v4 AND **Track A Entry Router (`Pkg34` vs RL v4)** on full-game `dev300` (`975200001..300`, compare directly against `Pkg34 = 86/300`, `r2 = 86/300`, `Router(Pkg34,r2) = 88/300`).
2. **Fix Bug #1 (masked label smoothing) & Bug #2 (`track_a_train` 2,155 errors):**
   - Re-harvest the missing `track_a_train` episodes + `r2` rescues (`~500+` wins), re-pack v4 BC shards (`~2,200+` winning episodes), retrain v4 BC cleanly on MPS (`--bc-label-smoothing 0.0` or legal-only smoothing), and run RL v4 PPO with higher `kl_bc_end` (`0.03–0.04`) / `ent_coef` (`0.004`) to prevent post-650k entropy collapse (or try length-normalized GRPO `--grpo-group-size 4 --grpo-len-norm`).
   - Also refit the **10-feature compact first-combat confidence router** (don't use overfit 104-dim MLP!) on all `2,805` paired Mac episodes (`Pkg34` vs RL v4).
3. **Path Beyond `4:1` (`30% → 35%+` Funnel from Mac `dev300`):**
   - `Pre-Sokoban`: **`122/300 (40.7%)` losses** (`40` prayer failures + `82` early combat deaths).
   - `Sokoban 4:4..4:2`: **`40/300 (13.3%)` losses** (`19` drops led by `pit walk failed` ×6 + `21` deaths led by `bolt of lightning` ×5).
   - `Sokoban 4:1`: **`52/300 (17.3%)` losses** (`16` drops + `36` deaths).
   - Fastest zero-Pre-Soko-churn lift after `4:1` v4: fix `4:4..4:2` `pit walk failed` + `bolt of lightning` and extend RL v4 combat to **all of Sokoban (`4:4..4:1`)** (`92/300` losses instead of `52/300`), then attack Pre-Sokoban (`40` prayer failures + `82` combat deaths).

---

## 5. Local Assets Ready on Disk
- `/Users/davidgerster/Claude/nethack/soko41_rl_data/mac_v4_pipeline/` — `train_ckpts` (`2,805`), `val_ckpts` (`308`), `bc_pkg34_raw`, `v4_bc_run/bc_best.{pt,npz}`, `v4_ppo_run/best_val.{pt,npz}`, `router_fit/`
- `/Users/davidgerster/Claude/nethack/soko41_rl_data/` — pulled Linux bundle (`train_ckpts` + `train_ckpts_v3` = `9,779`, `val_ckpts` = `457`, `track_a_val457`, `track_ab_manifests`)
- `/Users/davidgerster/Claude/nethack/dg_dev/autoascend/soko_rl/weights/` — `soko41_router_conf10_v1.npz`, `soko41_ppo_v3_6m_r2_best_val.npz`, `soko41_ppo_v3_6m_best_val.npz`
- `/Users/davidgerster/Claude/nethack/bench/` — `pkg34_dev300_mac_local` (`86/300`), `soko41_ppo_v3_6302_dev300_local` (`86/300`), `track_a_router_conf10_dev300_mac` (`88/300`)

**Hard Rules:** Never peek at per-seed logs of `val300` (`975200301..600`), `unseen300` (`975201001..1300`), or `lockbox48` (`974000193..240`). Keep `SOKO41_RL_COMBAT_V1 = False` until official promotion gates pass, then promote via `git -C /Users/davidgerster/Claude/nethack/dg_solution merge --ff-only dev`.

---

## 6. UPDATE 2026-12-11 08:50 — Gate results & a key finding (read before Track A work)

**Bug fixes (uncommitted, in `dg_dev`; 245/245 tests pass, incl. new `tests/test_soko41_harvest_fixes.py`):**
- Bug #2 fixed: `harvest_router_and_bc.py` now uses `run_pool_resilient` (one fresh spawn process per task, crash attributable to exactly one task, retry, `task_timeout`). Root cause was a single worker dying at ~650 → `BrokenProcessPool` cascaded to all 2,150 pending futures, which were cached as errors. Stale pool-crash cache entries are auto re-run.
- Bug #1 fixed: `masked_label_smoothed_ce` (legal-only smoothing). NOTE: logits are `masked_fill`ed, so no gradient ever reached masked logits — the old bug was mostly cosmetic (huge `tr_ce` constant), so don't expect a big BC jump from the fix.

**v4 `best_val.npz` (copied to `weights/soko41_ppo_v4_mac_best_val.npz`) on live full games:**
- dev300: **74/300** (conv_41 53.6%) vs Pkg34 86 / r2 86 / Router 88. 0 errors, 0 Pre-Soko churn (178/138 identical).
- Live on the 308 Mac val 4:1 seeds (`bench/v4_live_on_macval41`): **181/308** vs Pkg34 live 177/308 (+60/−56).
- Pooled live 4:1: v4 255/446 (57.2%) vs Pkg34 263/446 (59.0%) → **statistical tie, not a win.**

**Key finding — 4:1 outcomes are chaotic re-rolls; checkpoint replay ≠ live:**
- Pkg34 replayed from its own 4:1 ckpts (`track_a_val_pkg_replay`) vs its own live result: **64.8% agreement** (182 vs 176 wins). v4 replay vs v4 live: 64% agreement (189 vs 181).
- So per-seed outcome differences between policies are mostly noise. Pkg34 ∪ Pkg34-replay "oracle" = 233/307 (76%) ≈ the 78.6% Pkg34∪r2 oracle that motivated Track A → **router headroom is mostly noise** (explains AUC 0.62, +2 wins). Deprioritize Track A.
- Replay val is roughly unbiased in aggregate (+2pp) but SE ≈ 2.8pp on n=308; picking `best_val` over ~12 evals inflates it. Compare policies only on aggregate live conversion with large n (≈±7 wins noise per 138 4:1 arrivals).
- Unrun follow-up script: `brain/897f5cde-.../scratch/harvest_chain.sh` (r2 re-harvest + v4 train harvest) — low value given the above.

## 7. Pre-Soko danger-state headroom (bench/danger_v1, 2026-12-11)
Trigger: pre-Soko, HP < 50% max, non-pet monster adjacent; first firing per game. 1,200 seeds (978000031+), stop at Soko entry; 803 firings; 2 re-rolls per option; 0 errors; 80 min.

| option | P(enter Soko) | diff vs Pkg34 (paired) |
|---|---|---|
| Pkg34 default | 0.520 | — |
| Elbereth + rest | 0.494 | −2.6pp ±1.6 |
| upstairs (flee) | 0.440 | −7.5pp ±1.7 |
| pray @50% HP (pilot n=18) | 0.389 | −14pp |

- Cross-fit oracle (pick on one re-roll, score on the other): +1.0pp ±0.9 per firing, i.e. +0.7pp entries per game (~+0.3pp final win).
- Perfect-information ceiling: signal SD of the per-state δ is ~0.2 (var_obs 0.195 − var_noise 0.158). Gaussian E[max(0,δ)] is ~+5–6pp per firing, i.e. ~+4pp entries per game, i.e. ~+2pp win. This is an upper bound; label R² ceiling per sample ~0.19, so a learned arbiter realistically gets well under 1pp win.
- No depth or monster bucket shows a robust fixed-option win.
- The upstairs macro reaches the stairs only ~50% of the time: monster blocks corridor, stairs unseen. The NetHack travel port (`scripts/tactical_value/nh_travel.py`) gives the same 7/14; the pathfinder is not the bottleneck.
- **Verdict:** tactical option-switching at danger states is low-yield. Next Pre-Soko target: macro decisions (prayer-timeout management: 31% of pre-Soko losses had a failed prayer; Dlvl-3 grind deaths 40%).
