#!/usr/bin/env python3
"""Standalone runner for playing NetHack 3.6.7 directly via NLE (no external arena required).

Example:
    python3 play.py --seed 975200001
    python3 play.py --seed 975200001 --games 4 --max-steps 200000
    python3 play.py --seed 975200001 --max-steps 2000 --render
"""
from __future__ import annotations

import argparse
import os
import time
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

import nle.nethack as nh
from nle.env.tasks import NetHackScore

from arena_adapter import AutoAscendDriver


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


def run_episode(
    seed: int,
    *,
    max_steps: int = 200_000,
    character: str = "val-dwa-law-fem",
    render: bool = False,
    stop_on_prize: bool = False,
) -> dict[str, Any]:
    env = _make_env(character, max_steps)
    driver = AutoAscendDriver()
    t0 = time.monotonic()
    steps = 0
    done = False
    info: dict[str, Any] = {}
    soko_entered = False
    soko_prize = False

    try:
        obs = _reset_env(env, seed)
        driver.reset(obs)
        last_bl = obs["blstats"].copy()

        while not done and steps < max_steps:
            action = driver.act(obs)
            obs, _reward, done, info = _step_env(env, action)
            steps += 1
            bl = obs.get("blstats")
            if bl is not None and int(bl[nh.NLE_BL_HPMAX]) > 0:
                last_bl = bl.copy()
                if int(bl[nh.NLE_BL_DNUM]) == 4:
                    soko_entered = True
            if getattr(driver._agent, "_soko_prize_logged", False):
                soko_prize = True
                if stop_on_prize:
                    break
            if render:
                env.render()
    finally:
        driver.close()
        env.close()

    wall_s = time.monotonic() - t0
    turns = int(last_bl[nh.NLE_BL_TIME])
    score = int(last_bl[nh.NLE_BL_SCORE])
    xl = int(last_bl[nh.NLE_BL_XP])
    ac = int(last_bl[nh.NLE_BL_AC])
    hp = int(last_bl[nh.NLE_BL_HP])
    hpmax = int(last_bl[nh.NLE_BL_HPMAX])
    dnum = int(last_bl[nh.NLE_BL_DNUM])
    dlvl = int(last_bl[nh.NLE_BL_DLEVEL])
    end_status = str(info.get("end_status", ""))

    return {
        "seed": seed,
        "steps": steps,
        "turns": turns,
        "score": score,
        "xl": xl,
        "ac": ac,
        "hp": f"{hp}/{hpmax}",
        "dlevel": f"{dnum}:{dlvl}",
        "soko_entered": soko_entered,
        "soko_prize": soko_prize,
        "end_status": end_status,
        "wall_s": round(wall_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the AutoAscend NetHack 3.6.7 bot directly on NLE.")
    ap.add_argument("--seed", type=int, default=975200001, help="Starting random seed")
    ap.add_argument("--games", type=int, default=1, help="Number of consecutive seeds to run")
    ap.add_argument("--max-steps", type=int, default=200_000, help="Max NLE steps per game")
    ap.add_argument("--character", default="val-dwa-law-fem", help="NetHack character spec")
    ap.add_argument("--render", action="store_true", help="Render ASCII game screen each step")
    ap.add_argument(
        "--stop-on-prize",
        action="store_true",
        help="Stop the episode as soon as the Sokoban prize is acquired",
    )
    args = ap.parse_args()

    prizes = 0
    for i in range(args.games):
        res = run_episode(
            args.seed + i,
            max_steps=args.max_steps,
            character=args.character,
            render=args.render,
            stop_on_prize=args.stop_on_prize,
        )
        prizes += int(res["soko_prize"])
        print(
            f"seed={res['seed']} prize={res['soko_prize']} soko={res['soko_entered']} "
            f"turns={res['turns']} steps={res['steps']} xl={res['xl']} ac={res['ac']} "
            f"hp={res['hp']} dlvl={res['dlevel']} score={res['score']} "
            f"wall={res['wall_s']}s status={res['end_status']}",
            flush=True,
        )
    if args.games > 1:
        print(f"Summary: {prizes}/{args.games} Sokoban prizes ({100.0 * prizes / args.games:.1f}%)")


if __name__ == "__main__":
    main()
