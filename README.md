# NetHack 3.6.7 Sokoban Bot (`AutoAscend` / `dg_solution`)

A high-performance, strictly **zero-peeking** NetHack 3.6.7 bot (`val-dwa-law-fem` Lawful Dwarven Valkyrie) engineered for the **Sokoban prize** task on the NetHack Learning Environment (`nle==1.3.0`).

Every policy decision uses **only public in-game observations** (screen glyphs, status line `blstats`, message log, shop quotes, altar flashes, and engrave/use tests) — never hidden game memory or leaked glyph identities.

---

## Built in Google Antigravity with Neon

This entire project was built between **Thanksgiving and Christmas** inside **Google Antigravity** using **Neon** — and it completely opened my eyes to how insanely good Neon is at real, heavy-duty vibe coding.

Most "vibe coding" demos are toy web apps. NetHack 3.6.7 is the opposite: a 40-year-old, famously unforgiving C codebase where every subsystem interacts, state spaces are massive, and one subtle misunderstanding kills your hero 20,000 turns later. Working conversationally in Antigravity, Neon didn't just generate snippets — it operated like a tireless staff engineer who genuinely understood the whole problem:

- **Source-level NetHack sleuthing:** Neon routinely dived straight into NetHack 3.6.7's C source (`pray.c`, `engrave.c`, `hack.c`, `read.c`, `shk.c`, `mthrowu.c`) to derive exact mechanics and turn them into clean, zero-peeking policies and unit tests.
- **Serious systems & architecture refactoring:** Untangled a huge legacy preemption hierarchy into a clean declarative `RuleTable` + `StateFacts` engine (`autoascend/rules/`), stripped dead complexity, and wrote optional C++17 accelerators (`_fastgrid.cpp`, `_fasttactical.cpp`) with zero gameplay regressions.
- **End-to-end scientific rigor at scale:** Diagnosed cross-architecture drift, unified bit-exact ARM64 Docker evaluation across a local Mac Mini and 72-core GCP Axion (`c4a-highcpu-72`) VMs, enforced strict `Blind-648*` holdout hygiene, ran autonomous overnight improvement sprints, and drove verified win rate from **`34.58% → 39.29%` (`+4.71pp` on `ALL-1848`, `+5.09pp` on untouched blind seeds)** — plus built a live highlight scouter (`showcase.py`) that finds and replays the wildest runs.

I started this as a fun holiday experiment; I walked away genuinely blown away by what Antigravity + Neon can build when you turn it loose on a hard, messy, real-world engineering problem.

---

## Verified Benchmark Results (`nethack-arm64:v1`)

Evaluated inside a single reproducible ARM64 Docker image (`python:3.12-slim-bookworm`, `nle==1.3.0`, `PYTHONHASHSEED=0`, `--max-steps 200000`, `--early-stop-soko-drop`), verified 100% bit-identical across Apple Silicon and GCP Axion (`c4a-highcpu-72`):

| Cohort | Seeds | Wins | Win Rate | Reached Sokoban (`4:4`) | `4:1` Conversion | Errors |
|---|---:|---:|---:|---:|---:|---:|
| **`Official-948`** (`dev300` + `Blind-648*`) | 948 | **360** | **37.97%** | 622 (65.6%) | 69.2% | 0 |
| **`Blind-648*`** (`val300`, `unseen300`, `lockbox48` — never inspected) | 648 | **237** | **36.57%** | 425 (65.6%) | 66.9% | 0 |
| **`NonBlind-1200`** (`dev300`, `fresh300`, `clean600`) | 1,200 | **489** | **40.75%** | 805 (67.1%) | 70.8% | 0 |
| **`ALL-1848`** (combined) | 1,848 | **726** | **39.29%** | 1,230 (66.6%) | 69.5% | 0 |

*Progress from canonical baseline (`93a2509`): **`34.58% → 39.29%` (`+4.71pp` on `ALL-1848`, `+5.09pp` on `Blind-648*`)**.*

---

## Architecture

```text
.
├── showcase.py                     # Scout N full runs, rank the coolest, and replay with slow-mo highlights
├── play.py                         # Standalone NLE runner (zero external arena deps)
├── bot.py                          # NetHackers ArenaBot entrypoint (nethackers.solution/v1)
├── arena_adapter.py                # NLE / Arena environment bridge & watchdog
├── autoascend/
│   ├── agent.py                    # Core Agent loop, engraving, movement, and state sync
│   ├── global_logic.py             # Macro milestones (D:1-3 grind, Excalibur, Minetown, Sokoban)
│   ├── dive_logic.py               # Dungeon descent, level traversal, and exploration
│   ├── jf_config.py                # Single-source runtime defaults
│   ├── rules/                      # Declarative RuleTable, StateFacts, and priority invariants
│   ├── combat/                     # Tactical Engine v2 (TE2), C++ _fasttactical, lightning retreat
│   ├── sokoban/                    # Sokoban puzzle solver, boulder-squeeze/breakthrough rescues
│   ├── sokorecover/                # Whole-board Sokoban recovery planner & validator
│   ├── soko_zoo_commander.py       # Sokoban 4:1 zoo tactical controller
│   ├── item/                       # Inventory manager, Bayesian item-ID (objects.c/shk.c/engrave.c)
│   ├── item_economy.py             # Target-kit shopping, altar BUC, and enchanting
│   ├── prayer/                     # Prayer governor (pray.c timeout/trouble model) & hunger tracking
│   ├── survival/                   # Emergency healing, Elbereth, polymorph/lycanthropy recovery
│   └── _fastgrid.cpp               # Optional C++17 BFS/grid accelerator
├── scripts/tactical_value/
│   └── fast_soko_runner.py         # Parallel in-process NLE benchmark runner & ESWR telemetry
├── tests/                          # 279 source-verified unit & invariant tests
├── docs/                           # Item-ID & arrival repricing design notes
└── kb/monsters.json                # NetHack 3.6.7 monster stats reference
```

### Key Capabilities
- **Declarative Strategy Dispatch (`autoascend/rules/`):** Replaces ad-hoc preemption pyramids with an ordered `RuleTable`, immutable `StateFacts`, and unit-tested priority invariants.
- **Source-Verified NetHack 3.6.7 Mechanics:** Prayer timing (`pray.c`), Elbereth burning/typo rates (`engrave.c`), boulder pushing/squeezing (`hack.c`), blind scroll safety (`read.c`), and price/engrave Bayesian item identification (`objects.c`, `shk.c`, `invent.c`).
- **Two-Stage Sokoban Execution (`autoascend/sokoban/`, `autoascend/sokorecover/`):** Combines table-driven moves with whole-board A\* recovery, pinned-monster clearing, boulder squeezing, and `4:1` zoo combat (`Tactical Engine v2` + `SokoZooCommander`).
- **Fast C++17 Accelerators:** Optional native extensions (`_fastgrid.cpp`, `_fasttactical.cpp`) with automatic pure-Python fallback.

---

## Quickstart

### Prerequisites
- **Python 3.10–3.12** (NLE 1.3.0 builds NetHack 3.6.7 natively; macOS needs Xcode Command Line Tools, Linux needs `build-essential cmake bison flex libbz2-dev`).

### 1. Install Dependencies
```bash
git clone https://github.com/gerster/nethack-dg-solution.git
cd nethack-dg-solution
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. (Optional) Build C++17 Accelerators
The bot runs in pure Python out of the box, or ~3–5× faster with the native extensions compiled:
```bash
python3 autoascend/build_fastgrid.py
python3 autoascend/combat/build_fasttactical.py
```

### 3. Run Unit Tests
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 \
  python3 -m unittest discover -s tests -p "test_*.py"
```

### 4. Watch the Coolest Run (`showcase.py` — Full Games, Pure NLE)
Scout multiple full games in parallel (playing past the Sokoban Prize as deep as the hero can go), automatically pick the most exciting run (prizes, depth/branches, near-death clutches, Excalibur, notable kills), and replay it in colored ANSI terminal graphics with automatic slow-motion on highlights:
```bash
# Scout 8 full games in parallel, then replay the coolest one:
python3 showcase.py --games 8 --parallel 4

# Watch a fast highlight reel (~1-2 min) of the winning run:
python3 showcase.py --games 12 --parallel 4 --highlights-only

# Scout random seeds and save the winning replay for instant re-watching:
python3 showcase.py --games 12 --random --save-replay best_run.npz
python3 showcase.py --replay best_run.npz --highlights-only
```

### 5. Play a Single Standalone Game (`play.py`)
```bash
python3 play.py --seed 975200001
# Stop as soon as the Sokoban Prize is claimed:
python3 play.py --seed 975200001 --stop-on-prize
# Watch live ASCII output on a short smoke run:
python3 play.py --seed 975200001 --max-steps 500 --render
```

### 6. Running Under the NetHackers Arena CLI (Optional)
This repository conforms to the `nethackers.solution/v1` schema ([nethackers.solution.json](nethackers.solution.json) + [bot.py](bot.py)). If you have the external `nethackers` arena CLI installed, point `nethackers eval` at the repo root. *(Note: `scripts/tactical_value/fast_soko_runner.py` is the internal parallel benchmarking harness used for the 1,848-seed table above and additionally requires the external `nethackers` and `probe_prize` packages.)*

---

## Credits, Provenance & Licenses

This repository combines multiple open-source components and community contributions. Please observe the individual license terms below:

| Component / Project | Usage in This Repo | License |
|---|---|---|
| **[AutoAscend](https://github.com/NetHack/autoascend)** (Maciej Sypetkowski & Michał Sypetkowski) | Core bot architecture and base codebase ([LICENSE](LICENSE)) | MIT |
| **[NetHack Learning Environment (`nle`)](https://github.com/facebookresearch/nle)** (Meta AI / Oxford / UCL) | Runtime interface to NetHack 3.6.7 | Apache-2.0 |
| **[NetHack 3.6.7](https://www.nethack.org/)** (The NetHack DevTeam) | Underlying game engine, C source mechanics reference, Sokoban fixtures, and travel port (`scripts/tactical_value/nh_travel.py`) | NetHack General Public License ([NetHack-LICENSE.txt](autoascend/sokorecover/data/NetHack-LICENSE.txt)) |
| **[BotHack](https://github.com/krajj7/BotHack)** (`krajj7/BotHack`) | Ported Sokoban push tables ([autoascend/bothack_soko_data.py](autoascend/bothack_soko_data.py)) and game-mechanic references | GPL-2.0 |
| **NetHackWiki Contributors** | Sokoban level descriptions (`autoascend/soko_solver/maps.py`), reference game tables, and Sokoban recovery plans (`autoascend/sokorecover/data/references.json`, full attribution in [autoascend/sokorecover/ATTRIBUTION.md](autoascend/sokorecover/ATTRIBUTION.md)) | CC BY-SA 3.0 |
| **`sokorecover`** ([autoascend/sokorecover/](autoascend/sokorecover/)) | Whole-board Sokoban recovery planner and validator ([autoascend/sokorecover/LICENSE](autoascend/sokorecover/LICENSE)) | MIT (code) / CC BY-SA 3.0 (reference plans) |
| **NetHackers Arena & Community Bots** ([nethackers.solution.json](nethackers.solution.json)) | Parent [`vkurenkov/nethacker`](https://github.com/vkurenkov/nethacker) and influences [`DT6A/nethacker`](https://github.com/DT6A/nethacker), [`daglar-dragomirov/nethacker`](https://github.com/daglar-dragomirov/nethacker), [`kefirski/nethacker`](https://github.com/kefirski/nethacker), and [`kenforthewin/nethack_astra`](https://github.com/kenforthewin/nethack_astra) | Per upstream repos |

*Note: Original AutoAscend-derived additions are under the [MIT License](LICENSE), while bundled third-party components (`bothack_soko_data.py` under GPL-2.0, NetHackWiki reference plans under CC BY-SA 3.0, and NetHack data under NGPL) retain their respective licenses.*
