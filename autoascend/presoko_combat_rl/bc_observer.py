"""Zero-perturbation BC Observer mapping live Pkg34 Pre-Sokoban combat turns onto actions 0..28.

Uses the exact pre/post `sub_keys` + `inv_map` protocol from Soko41BCCollector so multi-key
commands (`ZAP`, `QUAFF`, `ENGRAVE`, `FIRE`/`THROW`, `FIGHT`, `OPEN`, `APPLY`, `DROP`, `PRAY`,
`STAIRS`, `WAIT`/`SEARCH`) all map cleanly onto our 29 semantic actions.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from ..level import Level
from .actions import (
    ACT_ELBERETH,
    ACT_MOVE_BASE,
    ACT_PRAY,
    ACT_QUAFF_BUFF,
    ACT_QUAFF_HEAL,
    ACT_SCARE,
    ACT_STAIRS,
    ACT_THROW_RANGED,
    ACT_UNIHORN,
    ACT_WAIT,
    ACT_ZAP_BASE,
    ACT_ZAP_CONTROL,
    ACT_ZAP_DIG_ESC,
    ACT_ZAP_TELEPORT,
    DIRS_8,
    _BUFF_POTION_PRIORITY,
    _CONTROL_WAND_PRIORITY,
    _DAMAGE_WAND_PRIORITY,
    _HEAL_POTION_PRIORITY,
    compute_action_mask,
)
from .controller import is_active_combat_threat
from .features import extract_presoko_combat_features

_COMPASS_TO_DIR: Dict[int, int] = {
    int(A.CompassDirection.N): 0,
    int(A.CompassDirection.NE): 1,
    int(A.CompassDirection.E): 2,
    int(A.CompassDirection.SE): 3,
    int(A.CompassDirection.S): 4,
    int(A.CompassDirection.SW): 5,
    int(A.CompassDirection.W): 6,
    int(A.CompassDirection.NW): 7,
}

_ZERO_TURN_CMDS = frozenset({
    int(A.Command.ESC),
    int(A.Command.WHATIS),
    int(A.Command.LOOK),
    int(A.Command.AUTOPICKUP),
    int(A.Command.INVENTORY),
    int(A.Command.ATTRIBUTES),
    int(A.Command.EXTCMD),
    int(A.Command.ENHANCE),
    int(A.MiscAction.MORE),
})


class PreSokoCombatBCObserver:
    """Observes live Pkg34 combat turns and extracts clean surviving encounter trajectories."""

    def __init__(self, max_encounters_per_seed: int = 60, max_steps_per_enc: int = 50) -> None:
        self.max_encounters_per_seed = max_encounters_per_seed
        self.max_steps_per_enc = max_steps_per_enc
        self.completed_encounters: List[Dict[str, Any]] = []

        self._active: bool = False
        self._enc_start_turn: int = 0
        self._enc_start_hp: int = 1
        self._enc_start_pf: bool = False
        self._last_threat_turn: int = -999
        self._cur_grids: List[np.ndarray] = []
        self._cur_vecs: List[np.ndarray] = []
        self._cur_masks: List[np.ndarray] = []
        self._cur_acts: List[int] = []
        self._pending: Optional[Dict[str, Any]] = None

    def _flush_encounter(self, agent, *, survived: bool) -> None:
        if not self._active:
            return
        pf_now = bool(getattr(agent, 'prayer_failed', False))
        if (survived and len(self._cur_acts) >= 2 and not (pf_now and not self._enc_start_pf)
                and len(self.completed_encounters) < self.max_encounters_per_seed):
            self.completed_encounters.append({
                'grids': np.stack(self._cur_grids, axis=0).astype(np.float16),
                'vecs': np.stack(self._cur_vecs, axis=0).astype(np.float32),
                'masks': np.stack(self._cur_masks, axis=0).astype(np.uint8),
                'actions': np.asarray(self._cur_acts, dtype=np.int32),
            })
        self._active = False
        self._cur_grids.clear()
        self._cur_vecs.clear()
        self._cur_masks.clear()
        self._cur_acts.clear()
        self._pending = None

    def on_step_pre(self, agent, action, command_input: bool = False) -> None:
        try:
            if getattr(agent, 'blstats', None) is None or getattr(agent, 'last_observation', None) is None:
                return
            lv = agent.current_level()
            if lv.dungeon_number == Level.SOKOBAN:
                if self._active:
                    self._flush_encounter(agent, survived=True)
                return
            if len(self.completed_encounters) >= self.max_encounters_per_seed:
                return

            act_i = int(action)
            t = int(agent.blstats.time)

            if command_input:
                self._pending = None
                if act_i in _ZERO_TURN_CMDS:
                    return
                threat = is_active_combat_threat(agent, radius=7)
                if threat:
                    self._last_threat_turn = t
                    if not self._active:
                        self._active = True
                        self._enc_start_turn = t
                        self._enc_start_hp = int(agent.blstats.hitpoints)
                        self._enc_start_pf = bool(getattr(agent, 'prayer_failed', False))
                else:
                    if self._active and (t - self._last_threat_turn) > 2:
                        self._flush_encounter(agent, survived=True)
                    return

                if len(self._cur_acts) >= self.max_steps_per_enc:
                    self._flush_encounter(agent, survived=True)
                    return

                g, v = extract_presoko_combat_features(
                    agent,
                    turns_in_encounter=max(0, t - self._enc_start_turn),
                    hp_at_encounter_start=self._enc_start_hp,
                )
                m = compute_action_mask(agent)
                inv_map: Dict[str, str] = {}
                try:
                    for ltr, it in zip(agent.inventory.items.all_letters, agent.inventory.items.all_items):
                        if getattr(it, 'is_unambiguous', lambda: False)():
                            inv_map[str(ltr)] = str(getattr(it.object, 'name', '') or '')
                except Exception:
                    pass
                bl = agent.blstats
                self._pending = {
                    'cmd': act_i,
                    'sub': [],
                    'turn': t,
                    'lkey': lv.key(),
                    'hy': int(bl.y),
                    'hx': int(bl.x),
                    'grid': g,
                    'vec': v,
                    'mask': m,
                    'inv_map': inv_map,
                }
            elif self._pending is not None:
                self._pending['sub'].append(act_i)
        except Exception:
            pass

    @staticmethod
    def _first_dir(keys: List[int]) -> Optional[int]:
        for k in keys:
            if k in _COMPASS_TO_DIR:
                return _COMPASS_TO_DIR[k]
        return None

    @staticmethod
    def _first_item(keys: List[int], inv_map: Dict[str, str]) -> str:
        for k in keys:
            if 32 <= k < 127:
                c = chr(k)
                if c in inv_map:
                    return inv_map[c]
        return ''

    def _map_pending(self, p: Dict[str, Any]) -> Optional[int]:
        cmd = p['cmd']
        sub = p['sub']
        inv_map = p['inv_map']

        if cmd in (int(A.MiscDirection.UP), int(A.MiscDirection.DOWN)):
            return ACT_STAIRS
        if cmd in _COMPASS_TO_DIR:
            return ACT_MOVE_BASE + _COMPASS_TO_DIR[cmd]
        if cmd in (int(A.Command.OPEN), int(A.Command.FIGHT)):
            d = self._first_dir(sub)
            return (ACT_MOVE_BASE + d) if d is not None else None
        if cmd in (int(A.Command.SEARCH), int(A.MiscDirection.WAIT)):
            return ACT_WAIT
        if cmd == int(A.Command.ENGRAVE):
            return ACT_ELBERETH
        if cmd == int(A.Command.ZAP):
            nm = self._first_item(sub, inv_map)
            rest = sub[1:] if len(sub) > 1 else sub
            if nm == 'digging' and (int(A.MiscDirection.DOWN) in rest or ord('>') in rest):
                return ACT_ZAP_DIG_ESC
            d = self._first_dir(rest)
            if nm in _DAMAGE_WAND_PRIORITY and d is not None:
                return ACT_ZAP_BASE + d
            if nm in _CONTROL_WAND_PRIORITY:
                return ACT_ZAP_CONTROL
            if nm == 'teleportation':
                return ACT_ZAP_TELEPORT
            return None
        if cmd in (int(A.Command.FIRE), int(A.Command.THROW)):
            return ACT_THROW_RANGED
        if cmd == int(A.Command.QUAFF):
            nm = self._first_item(sub, inv_map)
            if nm in _HEAL_POTION_PRIORITY:
                return ACT_QUAFF_HEAL
            if nm in _BUFF_POTION_PRIORITY:
                return ACT_QUAFF_BUFF
            return None
        if cmd == int(A.Command.APPLY):
            nm = self._first_item(sub, inv_map)
            return ACT_UNIHORN if nm == 'unicorn horn' else None
        if cmd == int(A.Command.PRAY):
            return ACT_PRAY
        if cmd == int(A.Command.DROP):
            nm = self._first_item(sub, inv_map)
            return ACT_SCARE if nm == 'scare monster' else None
        return None

    def on_step_post(self, agent, action, obs: Dict[str, Any]) -> None:
        try:
            if self._pending is None:
                return
            bl_arr = obs['blstats']
            new_lkey = (int(bl_arr[nh.NLE_BL_DNUM]), int(bl_arr[nh.NLE_BL_DLEVEL]))
            new_t = int(bl_arr[nh.NLE_BL_TIME])
            new_y, new_x = int(bl_arr[nh.NLE_BL_Y]), int(bl_arr[nh.NLE_BL_X])
            p = self._pending
            if not (new_t > p['turn'] or new_lkey != p['lkey'] or (new_y, new_x) != (p['hy'], p['hx'])):
                return
            self._pending = None
            sem = self._map_pending(p)
            if sem is not None and bool(p['mask'][sem]):
                self._cur_grids.append(p['grid'])
                self._cur_vecs.append(p['vec'])
                self._cur_masks.append(p['mask'])
                self._cur_acts.append(int(sem))
        except Exception:
            pass

    def on_episode_end(self, agent, *, died: bool) -> None:
        if self._active:
            self._flush_encounter(agent, survived=not died)
