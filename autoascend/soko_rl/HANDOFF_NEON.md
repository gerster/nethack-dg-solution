# Handoff → neon (2026-12-11 evening, from Mac mini session)

## Setup
- Repo `/Users/davidgerster/Claude/nethack/dg_dev`, branch `dev` (base Pkg34). Python `/Users/davidgerster/Claude/nethack/.venv/bin/python`.
- Tests: `python -m unittest discover -s tests -p "test_*.py"` (all pass).
- Run locally only. No cloud VMs; all GCP VMs stay TERMINATED.
- Longer history: `autoascend/soko_rl/HANDOFF_CLAUDE_MAC_MINI.md` (sections 6–7). Full analysis: test_regime_report (copied in section 7 of that file).

## Hard rules
- Never look at per-seed results of val300 (975200301–600), unseen300 (975201001–1300) or lockbox48 (974000193–240). Aggregate counts only.
- New gameplay = default-off flag + unit tests. Keep `SOKO41_RL_COMBAT_V1=False` and `SOKO41_RL_ENTRY_ROUTER_V1=False`.
- Promote only via `git -C ../dg_solution merge --ff-only dev` after official gates pass.
- Any harness must run with `PYTHONHASHSEED=0` (the runners re-exec themselves).
- Launch games with `ProcessPoolExecutor(max_tasks_per_child=1)`. Raw `mp.Process` is ~6× slower (cause unknown).
- Don't edit `scripts/tactical_value/branch_runner.py` while a run is going. macOS spawn re-imports it in every worker.
- Uncommitted files in `autoascend/soko_rl/` and elsewhere are from earlier sessions. Leave them alone.

## Commits this session (on dev)
| commit | what |
|---|---|
| `bd59356` | crash-isolated harvest scheduler, legal-only BC label smoothing, `branch_runner.py` (fork-based branching rollouts) |
| `58972bd` | branch_runner uses PPE (6× faster), profiling hooks |
| `ea91035` | `run_pool_resilient` = per-task single-worker PPE + retries/timeout (17.7 s vs 106 s) |
| `8eee0dc` | branch_runner `danger` trigger + option macros (elbereth / upstairs / pray), `--stop-at-44` |
| `8410a3b` | `scripts/tactical_value/nh_travel.py`: Python port of NetHack `findtravelpath`/`test_move` (+ `tests/test_nh_travel.py`) |

## What we know (key numbers)
**Pkg34 baseline**, 6,000 seeds (`bench/mac_v4_train_gen`, 978000001+):
- win 28.2% ±1.1; enter Soko 58.7%; 4:1 given enter 79.7%; win given 4:1 60.3%.
- Pre-Soko losses: 31% had a failed prayer; 40% died at max_depth 3.

**PPO v4 neural net** (4:1 policy): ties Pkg34 on 4:1 (255/446 vs 263/446 pooled). It is worse on dev300 full games (74 vs 86). No NN beats Pkg34 yet.

**Noise:**
- Outcomes are mostly luck. The state-determined share of win is 0.04 from game start, 0.31 from Soko entry, 0.23 from 4:1.
- So seed pairing is useless: use unpaired arms, n per arm ≈ 3.16/Δ² for final win.
- 4:1 checkpoint replay ≠ live play (65% agreement), so the router/oracle-union headroom was noise. Track A is dropped.

**Pre-Soko test endpoint:**
- Use P(enter Soko) with `--stop-at-44`. That gives ~3.6× lower variance and ~2× faster games.
- ~1,000 games/arm detects +3pp final win.
- Confirm finalists with full games on fresh seeds.

**Danger-state headroom** (`bench/danger_v1`, 1,200 seeds, 803 states):
- Setting: HP < 50% with a hostile adjacent, pre-Soko.
- Elbereth+rest: −2.6pp ±1.6 vs Pkg34. Upstairs: −7.5pp ±1.7. Pray@50%: ~−14pp (pilot).
- Cross-fit oracle: +0.3pp final win. Perfect-info ceiling: ~+2pp win (upper bound; labels too noisy to learn cheaply).
- **Verdict: tactical option switching is low-yield. Do not pursue.**
- The upstairs macro reaches the stairs only ~50% of the time (monsters block, stairs unseen). That is not a pathfinder issue: the NH travel port gives the same result.

## Next steps (proposed, not started)
1. **Prayer-timing headroom (cheapest, most promising).**
   - Analyze the 6,000 baseline games (`bench/mac_v4_train_gen/prize-game-*.json` + logs) for failed prayers: when, why (timeout not reset?), and the outcome.
   - Then add a default-off flag "track prayer timeout; don't pray before it's safe; use alternatives (flee/Elbereth/quaff) instead".
   - Test with P(enter Soko), `--stop-at-44`, ~1,000 fresh seeds per arm vs the stored Pkg34 baseline.
2. **Dlvl-3 grind deaths** (40% of pre-Soko losses): analyze what kills the hero there and whether dive timing or gear choices could avoid it.
3. Only then, if needed: a learned arbiter for macro decisions. RL remains viable, and runtime cost per decision is not a constraint.
4. Always: never report best-of-N. Confirm on a fresh holdout with full games before any promotion.

## Tools
- **branch_runner:**
  `python scripts/tactical_value/branch_runner.py --tag X --first-seed N --count C --parallel 10 --triggers danger --stop-at-44 --early-stop-soko-drop --danger-R 2 --danger-opts default,elbereth,upstairs`
  - Other triggers: `early,soko44,a41,dlvlN` with `--K`.
  - Outputs: `bench/X/{prize-game-*.json, danger_meta/, branches/<name>/}`.
- **Analysis scripts:** `~/.gemini/antigravity/brain/897f5cde-b2db-424f-8277-18e86a7a2485/scratch/` (`danger_analyze.py <tag>`, `var_decomp_analyze.py <tag>`, `timing_ab.py`, `fit_vhandoff.py`).
- **Throughput:** ~1,250 games/hr on 10 workers. The danger run (1,200 seeds × 5 children) took 80 min.
