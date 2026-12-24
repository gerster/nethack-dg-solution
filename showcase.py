#!/usr/bin/env python3
"""Scout multiple full NetHack 3.6.7 runs, pick the coolest one, and play it back live.

Plays complete games (does NOT stop at the Sokoban Prize), scores each run for
excitement (Sokoban prize, depth & branches explored, near-death comeback clutches,
Excalibur, notable kills, progression, and pacing), and replays the winning run in
colored ANSI NetHack terminal graphics with dynamic slow-motion on highlights.

Examples:
    # Scout 8 full games on 4 CPU cores, then watch the coolest one:
    python3 showcase.py --games 8 --parallel 4

    # Watch only the SportsCenter highlight clips (~1-2 min total):
    python3 showcase.py --games 12 --parallel 4 --highlights-only

    # Scout random seeds and save the winning replay for instant re-watching:
    python3 showcase.py --games 12 --random --save-replay best_run.npz

    # Instant playback of a saved replay (no scouting wait):
    python3 showcase.py --replay best_run.npz --highlights-only
"""
from __future__ import annotations

import argparse
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Single-threaded BLAS + deterministic hashing before numpy/numba imports
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("PYTHONHASHSEED", "0")

import numpy as np
import nle.nethack as nh
from nle.env.tasks import NetHackScore

from arena_adapter import AutoAscendDriver

BRANCH_NAMES = {
    0: "Dungeons of Doom",
    1: "Gehennom",
    2: "Gnomish Mines",
    3: "Quest",
    4: "Sokoban",
    5: "Fort Ludios",
    6: "Vlad's Tower",
    7: "Elemental Planes",
}

NOTABLE_MONSTERS = (
    "dragon",
    "minotaur",
    "jabberwock",
    "leocrotta",
    "mumak",
    "mind flayer",
    "ogre king",
    "ogre lord",
    "troll",
    "unicorn",
    "cockatrice",
    "pyrolisk",
    "vampire",
    "lich",
    "demilich",
    "arch-lich",
    "demon",
    "balrog",
    "medusa",
    "watch captain",
    "captain",
    "nymph",
    "elemental",
    "purple worm",
    "winged gargoyle",
    "elvenking",
    "elf-lord",
    "xorn",
    "umber hulk",
)

_KILL_RE = re.compile(r"You (?:kill|destroy) (?:the |an? )?([^!.\n]+)[!.]", re.IGNORECASE)
_NOTABLE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(m) for m in NOTABLE_MONSTERS) + r")\b",
    re.IGNORECASE,
)


_OBS_KEYS = (
    "glyphs",
    "chars",
    "colors",
    "specials",
    "blstats",
    "message",
    "inv_glyphs",
    "inv_strs",
    "inv_letters",
    "inv_oclasses",
    "tty_chars",
    "tty_colors",
    "tty_cursor",
    "misc",
)


def _make_env(character: str, max_steps: int) -> NetHackScore:
    return NetHackScore(
        character=character,
        actions=nh.ACTIONS,
        observation_keys=_OBS_KEYS,
        max_episode_steps=max_steps,
        savedir=None,
        allow_all_yn_questions=True,
        allow_all_modes=True,
    )


def _reset_env(env: NetHackScore, seed: int) -> dict[str, Any]:
    env.seed(seed, seed, reseed=False)
    out = env.reset()
    return out[0] if isinstance(out, tuple) else out


def _step_env(env: NetHackChallenge, action: int) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
    out = env.step(action)
    if len(out) == 5:
        obs, reward, terminated, truncated, info = out
        return obs, float(reward), bool(terminated or truncated), info
    obs, reward, done, info = out
    return obs, float(reward), bool(done), info


def _decode_message(obs: dict[str, Any]) -> str:
    raw = obs.get("message")
    if raw is None:
        return ""
    if isinstance(raw, (bytes, bytearray)):
        return raw.split(b"\x00", 1)[0].decode("latin1", errors="ignore").strip()
    try:
        return bytes(raw).split(b"\x00", 1)[0].decode("latin1", errors="ignore").strip()
    except Exception:
        return ""


def _branch_label(dnum: int, dlvl: int) -> str:
    return f"{BRANCH_NAMES.get(dnum, f'Branch {dnum}')} {dnum}:{dlvl}"


def compute_coolness_score(metrics: dict[str, Any]) -> float:
    """Score how exciting, dramatic, and watchable a completed NetHack run is."""
    score = 0.0
    if metrics.get("soko_prize"):
        score += 35.0
    if metrics.get("reached_41"):
        score += 10.0
    if metrics.get("forged_excalibur"):
        score += 15.0
    if metrics.get("wishes", 0) > 0:
        score += min(30.0, 20.0 * metrics["wishes"])

    max_depth = int(metrics.get("max_depth", 1))
    branches = len(metrics.get("branches", ()))
    score += min(45.0, max_depth * 3.0)
    score += max(0, branches - 1) * 10.0

    # Near-death comeback clutches (dropped <= 25% HP and recovered >= 70% HP)
    clutches = int(metrics.get("close_calls", 0))
    score += min(60.0, clutches * 12.0)

    # Combat richness
    kills = int(metrics.get("kills", 0))
    unique_kills = int(metrics.get("unique_kills", 0))
    notable_kills = int(metrics.get("notable_kills", 0))
    score += min(25.0, kills * 0.25)
    score += min(20.0, unique_kills * 0.9)
    score += min(35.0, notable_kills * 4.5)

    # Progression (XL, AC, score)
    max_xl = int(metrics.get("max_xl", 1))
    best_ac = int(metrics.get("best_ac", 10))
    nh_score = int(metrics.get("score", 0))
    score += min(25.0, max(0, max_xl - 1) * 2.2)
    score += min(22.0, max(0, 7 - best_ac) * 1.6)
    if nh_score > 0:
        score += min(20.0, math.log10(nh_score + 1) * 4.2)

    # Mildly penalize very long runs with very few highlights (stalls)
    steps = max(1, int(metrics.get("steps", 1)))
    hl_count = len(metrics.get("highlights", ()))
    if steps > 40_000 and hl_count < 6:
        score -= 15.0

    return round(score, 2)


def scout_seed(
    seed: int,
    *,
    max_steps: int = 200_000,
    character: str = "val-dwa-law-fem",
) -> dict[str, Any]:
    """Play one full game silently (never stopping at Sokoban Prize), recording tape & highlights."""
    env = _make_env(character, max_steps)
    driver = AutoAscendDriver()
    t0 = time.monotonic()

    actions: list[int] = []
    highlights: list[tuple[int, str, str]] = []  # (step, kind, label)
    seen_branches: set[int] = set()
    seen_kills: set[str] = set()
    notable_kill_names: list[str] = []

    max_depth = 1
    max_xl = 1
    best_ac = 10
    soko_entered = False
    reached_41 = False
    soko_prize = False
    forged_excal = False
    wishes = 0
    kills = 0
    close_calls = 0
    in_danger_hp = False
    danger_min_hp = 999
    danger_max_hp = 1
    danger_step = 0
    last_depth_hl = 1
    last_msg = ""
    info: dict[str, Any] = {}
    done = False

    try:
        obs = _reset_env(env, seed)
        driver.reset(obs)
        last_bl = obs["blstats"].copy()
        seen_branches.add(int(last_bl[nh.NLE_BL_DNUM]))

        while not done and len(actions) < max_steps:
            action = int(driver.act(obs))
            actions.append(action)
            step_idx = len(actions)
            obs, _reward, done, info = _step_env(env, action)

            bl = obs.get("blstats")
            msg = _decode_message(obs)
            if bl is not None and int(bl[nh.NLE_BL_HPMAX]) > 0:
                last_bl = bl.copy()
                hp = int(bl[nh.NLE_BL_HP])
                hpmax = int(bl[nh.NLE_BL_HPMAX])
                ac = int(bl[nh.NLE_BL_AC])
                xl = int(bl[nh.NLE_BL_XP])
                dnum = int(bl[nh.NLE_BL_DNUM])
                dlvl = int(bl[nh.NLE_BL_DLEVEL])
                depth = int(bl[nh.NLE_BL_DEPTH])

                if depth > max_depth:
                    max_depth = depth
                    if depth >= last_depth_hl + 4 and depth >= 8:
                        last_depth_hl = depth
                        highlights.append((step_idx, "depth", f"Reached depth {depth} ({_branch_label(dnum, dlvl)})"))
                if xl > max_xl:
                    max_xl = xl
                if ac < best_ac:
                    best_ac = ac

                if dnum not in seen_branches:
                    seen_branches.add(dnum)
                    highlights.append((step_idx, "branch", f"Entered {_branch_label(dnum, dlvl)}"))
                if dnum == 4:
                    soko_entered = True
                    if dlvl == 1 and not reached_41:
                        reached_41 = True
                        highlights.append((step_idx, "zoo", "Entered Sokoban 4:1 Zoo!"))

                # Track dramatic near-death comeback clutches
                if hpmax >= 25 and hp > 0:
                    hp_frac = hp / hpmax
                    if not in_danger_hp and hp_frac <= 0.25:
                        in_danger_hp = True
                        danger_min_hp = hp
                        danger_max_hp = hpmax
                        danger_step = step_idx
                    elif in_danger_hp:
                        if hp < danger_min_hp:
                            danger_min_hp = hp
                            danger_max_hp = hpmax
                            danger_step = step_idx
                        elif hp_frac >= 0.70:
                            close_calls += 1
                            in_danger_hp = False
                            highlights.append(
                                (
                                    danger_step,
                                    "clutch",
                                    f"CLOSE CALL! Survived {danger_min_hp}/{danger_max_hp} HP at {_branch_label(dnum, dlvl)}",
                                )
                            )

            if not soko_prize and getattr(driver._agent, "_soko_prize_logged", False):
                soko_prize = True
                highlights.append((step_idx, "prize", "SOKOBAN PRIZE CLAIMED! Continuing deeper..."))

            if msg and msg != last_msg:
                last_msg = msg
                low = msg.lower()
                if not forged_excal and "excalibur" in low and ("rises" in low or "handed" in low or "blade" in low or "dips" in low or "glows" in low):
                    forged_excal = True
                    highlights.append((step_idx, "excalibur", "EXCALIBUR FORGED!"))
                if "for what do you wish?" in low:
                    wishes += 1
                    highlights.append((step_idx, "wish", "WISH GRANTED!"))
                for km in _KILL_RE.finditer(msg):
                    mon = km.group(1).strip().lower()
                    kills += 1
                    seen_kills.add(mon)
                    if _NOTABLE_RE.search(mon):
                        notable_kill_names.append(mon)
                        if len(notable_kill_names) <= 12:
                            highlights.append((step_idx, "kill", f"Slain: {mon}!"))
    finally:
        driver.close()
        env.close()

    wall_s = time.monotonic() - t0
    turns = int(last_bl[nh.NLE_BL_TIME])
    score = int(last_bl[nh.NLE_BL_SCORE])
    end_dnum = int(last_bl[nh.NLE_BL_DNUM])
    end_dlvl = int(last_bl[nh.NLE_BL_DLEVEL])
    end_status = str(info.get("end_status", ""))

    # Add finale highlight
    if actions:
        highlights.append((len(actions), "finale", f"Run finale at {_branch_label(end_dnum, end_dlvl)} (score {score:,})"))

    result: dict[str, Any] = {
        "seed": seed,
        "character": character,
        "max_steps": max_steps,
        "steps": len(actions),
        "turns": turns,
        "score": score,
        "max_depth": max_depth,
        "max_xl": max_xl,
        "best_ac": best_ac,
        "branches": sorted(seen_branches),
        "soko_entered": soko_entered,
        "reached_41": reached_41,
        "soko_prize": soko_prize,
        "forged_excalibur": forged_excal,
        "wishes": wishes,
        "kills": kills,
        "unique_kills": len(seen_kills),
        "notable_kills": len(notable_kill_names),
        "close_calls": close_calls,
        "end_dlevel": f"{end_dnum}:{end_dlvl}",
        "end_status": end_status,
        "wall_s": round(wall_s, 2),
        "highlights": highlights,
        "actions": np.asarray(actions, dtype=np.uint16),
    }
    result["coolness"] = compute_coolness_score(result)
    return result


def save_replay(run: dict[str, Any], path: Path) -> None:
    meta = {k: v for k, v in run.items() if k != "actions"}
    import json

    np.savez_compressed(
        path,
        actions=run["actions"],
        meta_json=np.array(json.dumps(meta)),
    )


def load_replay(path: Path) -> dict[str, Any]:
    import json

    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta_json"].item()))
    meta["actions"] = data["actions"]
    meta["highlights"] = [tuple(h) for h in meta.get("highlights", ())]
    return meta


def build_highlight_windows(
    highlights: list[tuple[int, str, str]],
    total_steps: int,
    pre: int = 45,
    post: int = 35,
) -> list[tuple[int, int, str]]:
    """Merge overlapping highlight intervals into clean playback windows."""
    if not highlights or total_steps <= 0:
        return [(1, total_steps, "Full run")]
    raw = sorted(
        (max(1, int(st) - pre), min(total_steps, int(st) + post), label)
        for st, _kind, label in highlights
    )
    merged: list[tuple[int, int, str]] = []
    for s, e, label in raw:
        if merged and s <= merged[-1][1] + 10:
            ps, pe, pl = merged[-1]
            merged[-1] = (ps, max(pe, e), pl if label in pl else f"{pl} | {label}")
        else:
            merged.append((s, e, label))
    return merged


def _build_slow_lookup(
    highlights: list[tuple[int, str, str]],
    total_steps: int,
    pre: int = 25,
    post: int = 30,
) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for st, _kind, label in highlights:
        for i in range(max(1, int(st) - pre), min(total_steps, int(st) + post) + 1):
            lookup[i] = label
    return lookup


def replay_run(
    run: dict[str, Any],
    *,
    fps: float = 45.0,
    slow_fps: float = 10.0,
    highlights_only: bool = False,
) -> None:
    """Replay a scouted run in colored ANSI NetHack terminal graphics with dynamic slow-mo."""
    seed = int(run["seed"])
    character = str(run.get("character", "val-dwa-law-fem"))
    actions = run["actions"]
    total_steps = len(actions)
    highlights = list(run.get("highlights", ()))

    slow_map = _build_slow_lookup(highlights, total_steps)
    windows = build_highlight_windows(highlights, total_steps) if highlights_only else None
    win_idx = 0

    env = _make_env(character, max(total_steps + 10, int(run.get("max_steps", 200_000))))

    is_tty = sys.stdout.isatty()
    try:
        obs = _reset_env(env, seed)
        if is_tty:
            sys.stdout.write("\x1b[2J\x1b[?25l")  # clear screen & hide cursor
            sys.stdout.flush()

        for idx, act in enumerate(actions, start=1):
            obs, _reward, done, _info = _step_env(env, int(act))

            # In highlights-only mode, silently fast-forward between highlight windows
            active_banner = slow_map.get(idx, "")
            if windows is not None:
                while win_idx < len(windows) and idx > windows[win_idx][1]:
                    win_idx += 1
                if win_idx >= len(windows) or idx < windows[win_idx][0]:
                    if done:
                        break
                    continue
                active_banner = active_banner or windows[win_idx][2]

            bl = obs.get("blstats")
            turns = int(bl[nh.NLE_BL_TIME]) if bl is not None else 0
            hp = int(bl[nh.NLE_BL_HP]) if bl is not None else 0
            hpmax = int(bl[nh.NLE_BL_HPMAX]) if bl is not None else 0
            ac = int(bl[nh.NLE_BL_AC]) if bl is not None else 10
            xl = int(bl[nh.NLE_BL_XP]) if bl is not None else 1
            score = int(bl[nh.NLE_BL_SCORE]) if bl is not None else 0
            dnum = int(bl[nh.NLE_BL_DNUM]) if bl is not None else 0
            dlvl = int(bl[nh.NLE_BL_DLEVEL]) if bl is not None else 1

            in_slow = bool(active_banner) or (hpmax > 0 and hp * 100 <= hpmax * 35)
            cur_fps = slow_fps if in_slow else fps
            mode_tag = "SLOW-MO" if in_slow else ("CLIP" if highlights_only else "CRUISE")

            frame = nh.tty_render(obs["tty_chars"], obs["tty_colors"], obs["tty_cursor"])
            hud1 = (
                f"\x1b[1;36mSHOWCASE\x1b[0m seed={seed} | step {idx:,}/{total_steps:,} | "
                f"T={turns:,} | {_branch_label(dnum, dlvl)} | XL {xl} | AC {ac} | "
                f"HP {hp}/{hpmax} | Score {score:,} | [{mode_tag} {cur_fps:.0f}fps]"
            )
            banner_txt = active_banner or ("Low HP tension!" if (hpmax > 0 and hp * 100 <= hpmax * 35) else "Ctrl-C to stop")
            hud2 = f"\x1b[1;33m>>> {banner_txt[:96]}\x1b[0m\x1b[K"

            if is_tty:
                sys.stdout.write(f"\x1b[H{frame}\n{hud1}\x1b[K\n{hud2}\n")
                sys.stdout.flush()
                if cur_fps > 0:
                    time.sleep(1.0 / cur_fps)
            if done:
                break

        if is_tty:
            time.sleep(1.5)
    except KeyboardInterrupt:
        pass
    finally:
        if is_tty:
            sys.stdout.write("\x1b[?25h\n")  # restore cursor
            sys.stdout.flush()
        env.close()


def _print_leaderboard(runs: list[dict[str, Any]]) -> None:
    ranked = sorted(runs, key=lambda r: (-r["coolness"], -r["score"]))
    print("\n=== SCOUTED GAMES (RANKED BY COOLNESS) ===", flush=True)
    print(
        f"{'#':>2}  {'Seed':>10}  {'Cool':>6}  {'Prize':>5}  {'Depth':>5}  {'Br':>2}  "
        f"{'XL':>2}  {'AC':>3}  {'Kills':>5}  {'Clutch':>6}  {'Score':>7}  {'End':>5}",
        flush=True,
    )
    for rank, r in enumerate(ranked[:10], start=1):
        print(
            f"{rank:>2}  {r['seed']:>10}  {r['coolness']:>6.1f}  "
            f"{'YES' if r['soko_prize'] else 'no':>5}  {r['max_depth']:>5}  "
            f"{len(r['branches']):>2}  {r['max_xl']:>2}  {r['best_ac']:>3}  "
            f"{r['kills']:>5}  {r['close_calls']:>6}  {r['score']:>7}  {r['end_dlevel']:>5}",
            flush=True,
        )
    best = ranked[0]
    print(f"\n>>> WINNER: seed={best['seed']} (coolness={best['coolness']:.1f}, steps={best['steps']:,}, turns={best['turns']:,})", flush=True)
    if best["highlights"]:
        print("Highlights:", flush=True)
        for st, kind, label in best["highlights"][:12]:
            print(f"  [step {st:>6,}] ({kind:9s}) {label}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Scout multiple full NetHack 3.6.7 games, pick the coolest one, and replay it."
    )
    ap.add_argument("--seed", type=int, default=975200001, help="Starting seed for scouting")
    ap.add_argument("--random", action="store_true", help="Pick random seeds instead of consecutive seeds")
    ap.add_argument("--games", type=int, default=8, help="Number of full games to scout")
    ap.add_argument("--parallel", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes")
    ap.add_argument("--max-steps", type=int, default=200_000, help="Max NLE steps per full game")
    ap.add_argument("--character", default="val-dwa-law-fem", help="NetHack character spec")
    ap.add_argument("--fps", type=float, default=45.0, help="Normal playback FPS")
    ap.add_argument("--slow-fps", type=float, default=10.0, help="Slow-motion FPS during highlights / low HP")
    ap.add_argument("--highlights-only", action="store_true", help="Fast-forward dull stretches and play highlight clips")
    ap.add_argument("--no-play", action="store_true", help="Print rankings & highlights without terminal playback")
    ap.add_argument("--save-replay", type=Path, default=None, help="Save winning run tape (.npz) for instant playback")
    ap.add_argument("--replay", type=Path, default=None, help="Skip scouting and replay a saved .npz showcase file")
    args = ap.parse_args()

    if args.replay is not None:
        best = load_replay(args.replay)
        _print_leaderboard([best])
        if not args.no_play:
            replay_run(best, fps=args.fps, slow_fps=args.slow_fps, highlights_only=args.highlights_only)
        return

    if args.random:
        rng = random.SystemRandom()
        seeds = [rng.randint(1, 2_000_000_000) for _ in range(args.games)]
    else:
        seeds = [args.seed + i for i in range(args.games)]

    print(
        f"Scouting {len(seeds)} full games (max_steps={args.max_steps:,}, parallel={args.parallel})...",
        flush=True,
    )
    t0 = time.monotonic()
    runs: list[dict[str, Any]] = []

    if args.parallel <= 1 or len(seeds) == 1:
        for i, s in enumerate(seeds, start=1):
            r = scout_seed(s, max_steps=args.max_steps, character=args.character)
            runs.append(r)
            print(
                f"  [{i}/{len(seeds)}] seed={r['seed']} cool={r['coolness']:5.1f} "
                f"prize={'YES' if r['soko_prize'] else 'no':3s} depth={r['max_depth']:2d} "
                f"xl={r['max_xl']:2d} ac={r['best_ac']:3d} kills={r['kills']:3d} "
                f"clutches={r['close_calls']} ({r['wall_s']:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=min(args.parallel, len(seeds))) as pool:
            futs = {
                pool.submit(scout_seed, s, max_steps=args.max_steps, character=args.character): s
                for s in seeds
            }
            done_n = 0
            for fut in as_completed(futs):
                r = fut.result()
                runs.append(r)
                done_n += 1
                print(
                    f"  [{done_n}/{len(seeds)}] seed={r['seed']} cool={r['coolness']:5.1f} "
                    f"prize={'YES' if r['soko_prize'] else 'no':3s} depth={r['max_depth']:2d} "
                    f"xl={r['max_xl']:2d} ac={r['best_ac']:3d} kills={r['kills']:3d} "
                    f"clutches={r['close_calls']} ({r['wall_s']:.1f}s)",
                    flush=True,
                )

    print(f"Scouting finished in {time.monotonic() - t0:.1f}s.", flush=True)
    ranked = sorted(runs, key=lambda r: (-r["coolness"], -r["score"]))
    best = ranked[0]
    _print_leaderboard(ranked)

    if args.save_replay is not None:
        save_replay(best, args.save_replay)
        print(f"Saved replay to {args.save_replay}", flush=True)

    if not args.no_play:
        if sys.stdout.isatty():
            print("\nStarting playback of the winning run in 2 seconds (Ctrl-C to quit)...", flush=True)
            time.sleep(2.0)
        replay_run(best, fps=args.fps, slow_fps=args.slow_fps, highlights_only=args.highlights_only)


if __name__ == "__main__":
    main()
