from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nethackers.contracts.bot import ArenaBot

_cache_root = Path(tempfile.gettempdir()) / "nethack_arena_submission_cache"
_cache_root.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_cache_root / "numba"))

from arena_adapter import AutoAscendDriver  # noqa: E402


_PROGRESS = os.environ.get("AA_PROGRESS_DIR")     # (ours) live per-game progress for the watcher
_TRACE = os.environ.get("AA_TRACE_DIR")           # (ours) per-move trace for autopsies
# (ours) hang watchdog: the driver's own hang guard can loop forever (45 s per move, then ESC) when the agent
# thread swallows the injected AgentHang. If the game clock has not moved for this many wall seconds, dump the
# agent thread's Python stack for diagnosis and end the episode (progress so far is kept).
_WATCHDOG_S = float(os.environ.get("AA_WATCHDOG_S", 60))


class Bot:
    def __init__(self) -> None:
        self._driver = AutoAscendDriver()
        self._steps, self._game = 0, 0

    def reset(self, initial_observation: Mapping[str, Any]) -> None:
        self._steps, self._game = 0, self._game + 1
        self._maxd, self._castle_turn, self._castle_depth, self._last_turn = 0, None, None, 0
        self._excal_turn = self._excal_depth = self._excal_xl = None
        self._wd_turn, self._wd_since, self._wd_fired = -1, 0.0, False
        self._driver.reset(initial_observation)

    def _watchdog(self, obs) -> None:
        import time
        now, turn = time.monotonic(), int(obs["blstats"][20])
        if turn != self._wd_turn:
            self._wd_turn, self._wd_since = turn, now
            return
        if self._wd_fired or self._steps < 100 or now - self._wd_since < _WATCHDOG_S:
            return          # (the first ~100 moves may wait on a cold numba compile)
        self._wd_fired = True
        try:
            import json
            import sys
            import threading
            import traceback
            names = {t.ident: t.name for t in threading.enumerate()}
            stacks = {names.get(i, str(i)): "".join(traceback.format_stack(f, limit=40))
                      for i, f in sys._current_frames().items()}
            screen = "\n".join(bytes(r).decode("latin-1") for r in obs["tty_chars"]) if "tty_chars" in obs else ""
            if _PROGRESS:
                (Path(_PROGRESS) / f"hang-{os.getpid()}-{self._game}.json").write_text(json.dumps(
                    {"turn": turn, "depth": int(obs["blstats"][12]), "xl": int(obs["blstats"][18]),
                     "steps": self._steps, "stalled_s": round(now - self._wd_since), "stacks": stacks,
                     "screen": screen}, indent=1))
        except Exception:  # noqa: BLE001
            pass
        self._driver._gave_up = True     # driver now answers ESC at once; NLE's no-progress cutoff ends the game

    def _report(self, obs) -> None:
        try:
            import json
            b = obs["blstats"]   # NLE blstats: 10 HP, 12 depth, 18 XL, 20 time
            d = Path(_PROGRESS) / f"g{os.getpid() % 100000 * 10 + self._game % 10}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "actions.jsonl").write_text(json.dumps({"turn": int(b[20]), "hp": int(b[10]), "depth": int(b[12]),
                                                         "xl": int(b[18])}) + "\n")
        except Exception:  # noqa: BLE001 - progress display must never break a game
            pass

    def _trace(self, obs) -> None:
        try:
            import json
            b = obs["blstats"]
            msg = bytes(obs["message"]).split(b"\0")[0].decode("latin-1").strip()
            rec = {"t": int(b[20]), "hp": int(b[10]), "hpmax": int(b[11]), "hunger": int(b[21]),
                   "depth": int(b[12]), "xl": int(b[18]), "msg": msg, "y": int(b[1]), "x": int(b[0])}
            if int(b[12]) >= 18:          # deep: which monsters are in view, and how far
                import nle.nethack as nh
                g = obs["glyphs"]
                mons = []
                for yy, xx in zip(*((g >= 0) & (g < nh.GLYPH_MON_OFF + nh.NUMMONS * 6)).nonzero()):
                    gl = int(g[yy, xx])
                    if nh.glyph_is_monster(gl) and not nh.glyph_is_pet(gl) and (yy, xx) != (int(b[1]), int(b[0])):
                        mons.append([nh.permonst(nh.glyph_to_mon(gl)).mname, max(abs(int(yy) - int(b[1])), abs(int(xx) - int(b[0])))])
                rec["mons"] = mons
                # what's under / around us (water autopsy): screen chars in the 3x3 box
                rows = obs["chars"]
                rec["around"] = "".join(chr(int(rows[yy][xx])) for yy in range(int(b[1]) - 1, int(b[1]) + 2)
                                        for xx in range(int(b[0]) - 1, int(b[0]) + 2)
                                        if 0 <= yy < rows.shape[0] and 0 <= xx < rows.shape[1])
            with open(Path(_TRACE) / f"trace-{os.getpid()}-{self._game}.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _phase(self):
        """(ours) 'dive' once jawfish's dive has started, else the AutoAscend milestone (e.g. grinding on Dlvl 1)."""
        try:
            gl = self._driver._agent.global_logic
            return "dive" if gl.dive.diving else f"milestone:{getattr(gl.milestone, 'name', gl.milestone)}"
        except Exception:  # noqa: BLE001
            return None

    def _castle_check(self, obs) -> None:
        """(ours) Castle detector: the drawbridge (cmap S_vodbridge..S_hcdbridge = glyphs 2394-2397,
        rm.h:152-155) exists only on the Castle level. Writes a summary per game for eval.py."""
        try:
            import json
            import numpy as np
            b = obs["blstats"]
            self._maxd = max(getattr(self, "_maxd", 0), int(b[12]))
            self._last_turn = int(b[20]) or getattr(self, "_last_turn", 0)
            try:        # jawfish's own detection: on the main line only the castle refuses a hole
                jf_castle = self._driver._agent.global_logic.dive.castle.castle_key is not None
            except Exception:  # noqa: BLE001
                jf_castle = False
            in_gehennom = int(b[23]) == 1     # NLE_BL_DNUM: Gehennom means we passed the castle
            if getattr(self, "_excal_turn", None) is None:
                try:     # Excalibur tracking: first turn it is in the inventory (named after the #dip blessing)
                    inv = [bytes(r).split(b"\0")[0].decode("latin-1") for r in obs["inv_strs"]]
                    if any("Excalibur" in t for t in inv):
                        self._excal_turn, self._excal_depth, self._excal_xl = int(b[20]), int(b[12]), int(b[18])
                except Exception:  # noqa: BLE001
                    pass
            if getattr(self, "_castle_turn", None) is None and (jf_castle or in_gehennom or
                                                                np.isin(obs["glyphs"], (2394, 2395, 2396, 2397)).any()):
                self._castle_turn, self._castle_depth = int(b[20]), int(b[12])
            if _PROGRESS and (self._steps % 500 == 0 or getattr(self, "_castle_turn", None) == int(b[20])):
                (Path(_PROGRESS) / f"summary-{os.getpid()}-{self._game}.json").write_text(json.dumps(
                    {"castle_turn": getattr(self, "_castle_turn", None), "castle_depth": getattr(self, "_castle_depth", None),
                     "excal_turn": getattr(self, "_excal_turn", None), "excal_depth": getattr(self, "_excal_depth", None),
                     "excal_xl": getattr(self, "_excal_xl", None), "xl": int(b[18]),
                     "dnum": int(b[23]), "phase": self._phase(),
                     "max_depth": self._maxd, "last_turn": self._last_turn}))
        except Exception:  # noqa: BLE001
            pass

    def act(self, observation: Mapping[str, Any]) -> int:
        if _TRACE:
            self._trace(observation)
        self._steps += 1
        self._watchdog(observation)
        if self._steps % 20 == 0 or int(observation["blstats"][12]) >= 20:
            self._castle_check(observation)
        if _PROGRESS and self._steps % 100 == 0:
            self._report(observation)
        return self._driver.act(observation)

    def close(self) -> None:
        self._driver.close()


def make_agent() -> ArenaBot:
    return Bot()
