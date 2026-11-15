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
_FORENSICS = os.environ.get("AA_FORENSICS_DIR")   # (ours) death forensics: last 400 moves + state snapshots
_WATCHDOG_S = float(os.environ.get("AA_WATCHDOG_S", 60))


# (ours) intrinsic gains/losses by message (eat.c givit/cpostfx, potion.c, sit.c attrcurse); Valkyrie role/race
# intrinsics (role.c): cold resistance + stealth from XL1, speed from XL7
_INTR_GAIN = {"You feel a momentary chill": "fire_res", "You feel full of hot air": "cold_res",
              "You feel wide awake": "sleep_res", "You feel healthy": "poison_res", "You feel especially healthy": "poison_res",
              "Your health currently feels amplified": "shock_res", "You feel very firm": "disint_res",
              "You feel a strange mental acuity": "telepathy", "You feel very jumpy": "teleportitis",
              "You feel in control of yourself": "teleport_control", "You feel perceptive": "see_invis",
              "You feel quick": "speed", "You feel stealthy": "stealth", "You feel sensitive": "warning"}
_INTR_LOSS = {"You feel warmer": "fire_res", "You feel cooler": "cold_res", "You feel tired": "sleep_res",
              "You feel a little sick": "poison_res", "You feel less jumpy": "teleportitis",
              "You feel slower": "speed", "You feel clumsy": "stealth", "You feel conductive": "shock_res"}


# (ours) analysis only: items whose presence we want to measure (true identity from the glyph -- NLE leaks it;
# the bot itself never sees these fields)
_WANTED = {"magic lamp", "slow digestion", "levitation", "free action", "conflict", "regeneration", "teleport control",
           "amulet of life saving", "amulet of reflection", "speed boots", "levitation boots", "gauntlets of power",
           "magic marker", "enchant armor", "enchant weapon", "remove curse", "wishing", "bag of holding",
           "unicorn horn", "blindfold", "towel", "gain level", "full healing", "magic resistance", "cloak of magic resistance",
           "gray dragon scale mail", "silver dragon scale mail", "digging", "sleep", "cold", "fire", "lightning", "death",
           "teleportation", "genocide", "charging", "oil lamp", "tinning kit", "lizard corpse"}


def _true_name(glyph):
    import nle.nethack as nh
    if not nh.glyph_is_object(glyph):
        return None
    return nh.OBJ_NAME(nh.objclass(nh.glyph_to_obj(glyph)))


class Bot:
    def __init__(self) -> None:
        from runtime_config_receipt import verify_runtime_config
        verify_runtime_config(Path(__file__).parent)
        self._driver = AutoAscendDriver(hang_timeout=float(os.environ.get("JF_HANG_TIMEOUT", 20)))   # (ours) Sokoban top-level solves took >20 s at low CPU priority
        self._steps, self._game = 0, 0

    def reset(self, initial_observation: Mapping[str, Any]) -> None:
        self._steps, self._game = 0, self._game + 1
        self._maxd, self._castle_turn, self._castle_depth, self._last_turn = 0, None, None, 0
        self._excal_turn = self._excal_depth = self._excal_xl = None
        self._soko = None
        self._wd_turn, self._wd_since, self._wd_fired = -1, 0.0, False
        if _FORENSICS:
            import collections
            self._flush_forensics()
            try:
                if getattr(self, "_esc", None) is not None:
                    self._esc.close()
                import escalation
                self._esc = escalation.Detector(_FORENSICS, os.getpid(), self._game, self._driver)
            except Exception:  # noqa: BLE001
                self._esc = None
            self._ring, self._snap_t, self._lvl, self._lvl_since = collections.deque(maxlen=400), -1, None, 0
            self._nm_armed, self._nm_due, self._nm_k = True, None, 0     # near-miss windows (controls for deaths)
            self._intr = {"cold_res", "stealth"}
            from public_state_diary import PublicStateDiary
            from public_soko_diary import PublicSokoDiary
            self._state_diary = PublicStateDiary(_FORENSICS, os.getpid(), self._game)
            self._soko_diary = PublicSokoDiary(_FORENSICS, os.getpid(), self._game)
            self._diary_error_logged = False
        self._driver.reset(initial_observation)

    def _watchdog(self, obs) -> None:
        import time
        now, turn = time.monotonic(), int(obs["blstats"][20])
        if turn != self._wd_turn:
            self._wd_turn, self._wd_since = turn, now
            return
        if self._wd_fired or self._steps < 100:
            return          # (the first ~100 moves may wait on a cold numba compile)
        trusted_finished = getattr(self._driver, 'trusted_advisor_finished', None)
        finished = trusted_finished(now) if callable(trusted_finished) else None
        if finished is not None:
            last = getattr(self, '_wd_advisor_finished', None)
            if last is None or finished > last:
                self._wd_advisor_finished = finished
                if finished > self._wd_since:
                    self._wd_since = finished
                    return
        if now - self._wd_since < _WATCHDOG_S:
            return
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

    def _forensic(self, obs, action) -> None:
        """One compact record per move (ring buffer), one state snapshot per 50 game turns."""
        try:
            import json
            import numpy as np
            import nle.nethack as nh
            b = obs["blstats"]
            y, x, t = int(b[1]), int(b[0]), int(b[20])
            lvl = (int(b[23]), int(b[12]))
            if lvl != self._lvl:
                self._lvl, self._lvl_since = lvl, t
            g = obs["glyphs"]
            mask = (g >= nh.GLYPH_MON_OFF) & (g < nh.GLYPH_PET_OFF)
            mask[y, x] = False
            mons = []
            for yy, xx in zip(*mask.nonzero()):
                pm = nh.permonst(nh.glyph_to_mon(int(g[yy, xx])))
                mons.append((max(abs(int(yy) - y), abs(int(xx) - x)), pm.mname, int(pm.difficulty)))
            mons.sort()
            ch = obs["chars"]
            box = [chr(int(ch[yy][xx])) for yy in range(y - 1, y + 2) for xx in range(x - 1, x + 2)
                   if (yy, xx) != (y, x) and 0 <= yy < ch.shape[0] and 0 <= xx < ch.shape[1]]
            opened = sum(c in ".#<>{_" for c in box)          # walkable neighbours: 2 = corridor, 8 = open room
            walls = sum(c in "|- " for c in box)
            msg = bytes(obs["message"]).split(b"\0")[0].decode("latin-1").strip()
            for k, v in _INTR_GAIN.items():
                if k in msg:
                    self._intr.add(v)
            for k, v in _INTR_LOSS.items():
                if k in msg:
                    self._intr.discard(v)
            if int(b[18]) >= 7:
                self._intr.add("speed")
            ag = self._driver._agent
            character = getattr(ag, 'character', None)
            tracked = character.known_passive_intrinsics() if character is not None else set()
            tracked.update(name for name in ('telepathic', 'teleportitis', 'teleport_control') if getattr(character, name, False))
            # Public knowledge is read from the existing controller, never queried here.
            knowledge = {'intrinsics': sorted(tracked), 'inventory_types': []}
            for it in getattr(getattr(ag, 'inventory', None), 'items', ()):
                if it.is_unambiguous():
                    knowledge['inventory_types'].append({'ref': ag.inventory.items.get_letter(it),
                        'known_type': it.object.name, 'charge_text': it.uses})
            try:
                self._state_diary.observe(obs, action, self._steps, tracked, knowledge)
                self._soko_diary.observe(ag, obs, action, self._steps)
            except Exception as error:  # logging must not interrupt game or other forensics
                if not getattr(self, '_diary_error_logged', False):
                    self._diary_error_logged = True
                    (Path(_FORENSICS) / f'diary-error-{os.getpid()}-{self._game}.txt').write_text(type(error).__name__ + ': ' + str(error))
            self._ring.append({"t": t, "hp": int(b[10]), "hpmax": int(b[11]), "ac": int(b[16]), "xl": int(b[18]),
                               "depth": lvl[1], "dnum": lvl[0], "hunger": int(b[21]), "a": int(action),
                               "adj": [[m[1], m[2]] for m in mons if m[0] <= 1], "near": mons[:6],
                               "open": opened, "walls": walls, "cond": int(b[25]), "msg": msg[:120]})
            # near miss: HP fell below 35%; dump the window 40 moves later (so it shows the outcome), re-arm above 80%
            frac = int(b[10]) / max(1, int(b[11]))
            if self._nm_armed and frac < 0.35 and self._nm_k < 12:
                self._nm_armed, self._nm_due = False, self._steps + 40
            elif frac > 0.8:
                self._nm_armed = True
            if self._nm_due is not None and self._steps >= self._nm_due:
                self._nm_due, self._nm_k = None, self._nm_k + 1
                with open(Path(_FORENSICS) / f"near-{os.getpid()}-{self._game}-{self._nm_k}.jsonl", "w") as f:
                    for r in list(self._ring)[-200:]:
                        f.write(json.dumps(r) + "\n")
            if t >= self._snap_t + 50:
                self._snap_t = t
                inv = [bytes(r).split(b"\0")[0].decode("latin-1") for r in obs["inv_strs"]]
                snap = {"t": t, "hp": int(b[10]), "hpmax": int(b[11]), "ac": int(b[16]), "xl": int(b[18]),
                        "exp": int(b[19]), "depth": lvl[1], "dnum": lvl[0], "maxd": self._maxd, "hunger": int(b[21]),
                        "gold": int(b[13]), "str": int(b[3]), "on_level": t - self._lvl_since,
                        "excal": any("Excalibur" in s for s in inv), "n_inv": sum(bool(s) for s in inv),
                        "n_mons": len(mons), "max_diff": max((m[2] for m in mons), default=0),
                        "near_diff": max((m[2] for m in mons if m[0] <= 5), default=0), "steps": self._steps,
                        "cond": int(b[25]), "intr": sorted(self._intr)}
                if t >= getattr(self, "_inv_t", -1) + 250:      # inventory every 250 turns
                    self._inv_t = t
                    # (2026-10-10) [game string, None] + letters: _true_name(glyph) was wrong for ~half of the
                    # randomized-appearance items (disc139: 341 of 647 identified ones); the truth now comes from the
                    # ctypes probe's per-object otyp (truth-<seed>-inv.jsonl), joined on steps + letter by truthjoin.py
                    snap["inv"] = [[s, None] for s in inv if s]
                    snap["inv_let"] = [chr(int(c)) for c, s in zip(obs["inv_letters"], inv) if s]
                    # (2026-10-10, David: 'we need to see full inventory, including bags') container contents as the
                    # bot knows them: [container path ('x', 'x/y' nested), item text]; None = never looked inside
                    try:
                        ag = self._driver._agent
                        bag = []

                        def walk(items, path, depth=0):
                            for k, it in enumerate(items):
                                if it.is_container():
                                    p2 = ag.inventory.items.get_letter(it) if depth == 0 else f"{path}/{k}"
                                    if it.content is None:
                                        bag.append([p2, None])
                                    elif depth < 3:
                                        for sub in it.content.items:
                                            bag.append([p2, sub.text])
                                        walk([x for x in it.content.items if x.is_container()], p2, depth + 1)
                        walk(list(ag.inventory.items), '')
                        snap["bag"] = bag
                    except Exception:  # noqa: BLE001
                        pass
                    seen = {}
                    for gl in np.unique(g):
                        name = _true_name(int(gl))
                        if name in _WANTED:
                            seen[name] = int((g == gl).sum())
                    snap["seen"] = seen
                with open(Path(_FORENSICS) / f"snap-{os.getpid()}-{self._game}.jsonl", "a") as f:
                    f.write(json.dumps(snap) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _flush_forensics(self) -> None:
        ring = getattr(self, "_ring", None)
        if not ring:
            return
        try:
            import json
            with open(Path(_FORENSICS) / f"tail-{os.getpid()}-{self._game}.jsonl", "w") as f:
                for r in ring:
                    f.write(json.dumps(r) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def _report(self, obs) -> None:
        try:
            import json
            b = obs["blstats"]   # NLE blstats: 10 HP, 12 depth, 18 XL, 20 time
            d = Path(_PROGRESS) / f"g{os.getpid() % 100000 * 10 + self._game % 10}"
            d.mkdir(parents=True, exist_ok=True)
            msg = bytes(obs["message"]).split(b"\0")[0].decode("latin-1").strip()
            noise = ("#", "Showing known terrain", "What do you want", "In what direction", "Call a", "Never mind",
                     "Unknown command", "You see no objects", "There is ", "You see here", "Things that are here",
                     "Where do you want", "Pick an object", "(For instructions")
            if msg and not msg.startswith(noise):
                self._last_msg = msg
            adj = []
            try:
                import nle.nethack as nh
                g, y, x = obs["glyphs"], int(b[1]), int(b[0])
                for yy in range(max(0, y - 1), min(g.shape[0], y + 2)):
                    for xx in range(max(0, x - 1), min(g.shape[1], x + 2)):
                        gl = int(g[yy, xx])
                        if (yy, xx) != (y, x) and nh.GLYPH_MON_OFF <= gl < nh.GLYPH_PET_OFF:
                            adj.append(nh.permonst(nh.glyph_to_mon(gl)).mname)
            except Exception:  # noqa: BLE001
                pass
            (d / "actions.jsonl").write_text(json.dumps({"turn": int(b[20]), "hp": int(b[10]), "hpmax": int(b[11]),
                                                         "depth": int(b[12]), "maxd": getattr(self, "_maxd", 0),
                                                         "xl": int(b[18]), "dnum": int(b[23]), "phase": self._phase(),
                                                         "excal": getattr(self, "_excal_turn", None) is not None,
                                                         "adj": adj[:4], "msg": getattr(self, "_last_msg", "")[:90]}) + "\n")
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
            # (ours) Sokoban route tracking: first turn in Sokoban, highest Sokoban level (1 = top), max milestone
            sk = getattr(self, "_soko", None) or {"entered": None, "top": None, "milestone": None, "prize": None}
            if int(b[23]) == 4:
                sk["entered"] = sk["entered"] or int(b[20])
                lvl = int(b[24])
                sk["top"] = lvl if sk["top"] is None else min(sk["top"], lvl)
            # The same authoritative acquisition receipt used by the controller
            # and analysis. Text changes/other amulets are not prize acquisition.
            # dat/sokoban.des:529-536; pickup.c:1595; soko_prize.confirm.
            receipt = getattr(self._driver._agent, '_soko_prize_evidence', None)
            sk['prize'] = dict(receipt, turn=receipt['t'], item=receipt['text']) if receipt else None
            ph = self._phase() or ""
            order = ["BE_ON_FIRST_LEVEL", "FIND_GNOMISH_MINES", "FIND_MINETOWN", "FIND_SOKOBAN", "SOLVE_SOKOBAN",
                     "FIND_MINES_END", "GO_DOWN"]
            m = ph.split(":")[-1]
            if m in order and (sk["milestone"] is None or order.index(m) > order.index(sk["milestone"])):
                sk["milestone"] = m
            self._soko = sk
            if _PROGRESS and (self._steps % 500 == 0 or getattr(self, "_castle_turn", None) == int(b[20])):
                (Path(_PROGRESS) / f"summary-{os.getpid()}-{self._game}.json").write_text(json.dumps(
                    {"castle_turn": getattr(self, "_castle_turn", None), "castle_depth": getattr(self, "_castle_depth", None),
                     "excal_turn": getattr(self, "_excal_turn", None), "excal_depth": getattr(self, "_excal_depth", None),
                     "excal_xl": getattr(self, "_excal_xl", None), "xl": int(b[18]),
                     "dnum": int(b[23]), "phase": self._phase(), "soko": getattr(self, "_soko", None),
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
        action = self._driver.act(observation)
        if _FORENSICS:
            self._forensic(observation, action)
            if getattr(self, "_esc", None) is not None:
                try:
                    self._esc.step(observation, int(action))
                except Exception:  # noqa: BLE001 - logging must never break a game
                    pass
            if self._steps % 1000 == 0:
                self._flush_forensics()      # in case close() never comes (crash, kill)
        return action

    def close(self) -> None:
        if _FORENSICS:
            self._flush_forensics()
            if getattr(self, "_esc", None) is not None:
                self._esc.close()
        self._driver.close()


def make_agent() -> ArenaBot:
    return Bot()
