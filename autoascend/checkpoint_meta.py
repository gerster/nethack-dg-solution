"""Zero-skew checkpoint sidecar metadata extraction and hydration for fast_soko_runner.py."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

import nle.nethack as nh
import numpy as np

from .glyph import G
from .level import Level


def extract_agent_meta(agent) -> Dict[str, Any]:
    """Extract compact (~1 KB) public stateful memory needed for zero-skew 4:1 replay."""
    gl = getattr(agent, 'global_logic', None)
    ch = getattr(agent, 'character', None)
    inv = getattr(agent, 'inventory', None)
    dive = getattr(gl, 'dive', None) if gl is not None else None

    # Locate 4:2 upstair coordinate if already visited
    upstair_42 = getattr(agent, '_soko41_rl_42_upstair_yx', None)
    if upstair_42 is None:
        lv42 = getattr(agent, 'levels', {}).get((Level.SOKOBAN, 2))
        if lv42 is not None:
            ys, xs = np.where(np.isin(lv42.objects, list(G.STAIR_UP)))
            if len(ys) > 0:
                upstair_42 = [int(ys[0]), int(xs[0])]
    elif upstair_42 is not None:
        upstair_42 = [int(upstair_42[0]), int(upstair_42[1])]

    # Serialize known-empty wands (both exact wand_key entries and letters)
    empty_wands_raw = []
    known_empty_letters = []
    if inv is not None:
        for entry in sorted(getattr(inv, 'empty_wands', set()), key=str):
            if isinstance(entry, tuple) and len(entry) == 2:
                empty_wands_raw.append([str(entry[0]), str(entry[1])])
                if entry[0]:
                    known_empty_letters.append(str(entry[0]))
            else:
                empty_wands_raw.append(str(entry))

    # Serialize observed passive intrinsics
    passive_intr = {}
    if ch is not None:
        raw_pi = getattr(ch, 'observed_passive_intrinsics', None)
        if isinstance(raw_pi, dict):
            passive_intr = {str(k): bool(v) for k, v in raw_pi.items()}

    # Milestone timing
    ms_val = int(gl.milestone) if gl is not None and getattr(gl, 'milestone', None) is not None else None
    ms_since = {}
    if gl is not None:
        for k, v in getattr(gl, '_milestone_since', {}).items():
            try:
                ms_since[str(int(k))] = int(v)
            except Exception:
                pass

    cursed_horns = []
    for ref in getattr(agent, '_cursed_horn_refs', set()):
        try:
            cursed_horns.append(str(ref))
        except Exception:
            pass

    # Serialize ItemManager public ID narrowings (price-ID, engrave-tests, allowed names)
    im = getattr(inv, 'item_manager', None) if inv is not None else None
    im_price_range = {}
    im_wand_types = {}
    im_allowed_names = {}
    im_engraved = []
    im_not_bot = []
    if im is not None:
        for g_k, (lo, hi) in getattr(im, '_glyph_to_price_range', {}).items():
            im_price_range[str(int(g_k))] = [float(lo), float(hi)]
        for g_k, objs in getattr(im, '_glyph_to_possible_wand_types', {}).items():
            im_wand_types[str(int(g_k))] = sorted(str(getattr(o, 'name', '')) for o in objs if getattr(o, 'name', ''))
        for g_k, nms in getattr(im, '_glyph_to_allowed_names', {}).items():
            im_allowed_names[str(int(g_k))] = sorted(str(x) for x in nms)
        im_engraved = sorted(int(g_k) for g_k in getattr(im, '_already_engraved_glyphs', set()))
        im_not_bot = sorted(int(g_k) for g_k in getattr(im, '_is_not_bag_of_tricks', set()))

    # Serialize agent.rng state for deterministic replay parity
    rng_state_ser = None
    rng_obj = getattr(agent, 'rng', None)
    if rng_obj is not None and callable(getattr(rng_obj, 'get_state', None)):
        st = rng_obj.get_state()
        rng_state_ser = [str(st[0]), [int(x) for x in st[1]], int(st[2]), int(st[3]), float(st[4])]

    meta: Dict[str, Any] = {
        'schema_version': 1,
        'last_prayer_turn': int(agent.last_prayer_turn) if agent.last_prayer_turn is not None else None,
        'prayer_failed': bool(getattr(agent, 'prayer_failed', False)),
        'prayer_hold_until': int(getattr(agent, 'prayer_hold_until', -1)),
        'luck_penalty_until': int(getattr(agent, '_luck_penalty_until', -1)),
        'public_divine_anger': bool(getattr(agent, '_public_divine_anger', False)),
        'prayer_timeout_zero_turn': (
            int(agent._prayer_timeout_zero_turn)
            if getattr(agent, '_prayer_timeout_zero_turn', None) is not None else None
        ),
        'last_prayer_left_hungry_turn': (
            int(agent._last_prayer_left_hungry_turn)
            if getattr(agent, '_last_prayer_left_hungry_turn', None) is not None else None
        ),
        'observed_passive_intrinsics': passive_intr,
        'telepathic': bool(getattr(ch, 'telepathic', False)) if ch is not None else False,
        'teleportitis': bool(getattr(ch, 'teleportitis', False)) if ch is not None else False,
        'teleport_control': bool(getattr(ch, 'teleport_control', False)) if ch is not None else False,
        'empty_wands': empty_wands_raw,
        'known_empty_inv_letters': sorted(set(known_empty_letters)),
        'scare_labels': sorted(str(x) for x in getattr(inv, 'scare_labels', set())) if inv is not None else [],
        'cursed_horn_refs': sorted(set(cursed_horns)),
        'milestone': ms_val,
        'milestone_since': ms_since,
        'dive_diving': bool(getattr(dive, 'diving', False)) if dive is not None else False,
        'soko_42_upstair_yx': upstair_42,
        'soko_last_push_t': (
            int(gl._soko_last_push_t)
            if gl is not None and getattr(gl, '_soko_last_push_t', None) is not None else None
        ),
        'got_artifact': bool(getattr(agent, '_got_artifact', False)),
        'zoo_prep_done': bool(getattr(agent, '_zoo_prep_done', False)),
        'oracle_level': [int(x) for x in gl.oracle_level] if (gl is not None and gl.oracle_level is not None) else None,
        'minetown_level': [int(x) for x in gl.minetown_level] if (gl is not None and gl.minetown_level is not None) else None,
        'soko_entered_t': (
            int(gl._soko_entered_t)
            if gl is not None and getattr(gl, '_soko_entered_t', None) is not None else None
        ),
        'faint_measure': (
            [int(agent._faint_measure[0]), float(agent._faint_measure[1])]
            if getattr(agent, '_faint_measure', None) is not None else None
        ),
        'weak_since': int(agent._weak_since) if getattr(agent, '_weak_since', None) is not None else None,
        'fainting_since': int(agent._fainting_since) if getattr(agent, '_fainting_since', None) is not None else None,
        'im_price_range': im_price_range,
        'im_wand_types': im_wand_types,
        'im_allowed_names': im_allowed_names,
        'im_engraved': im_engraved,
        'im_not_bot': im_not_bot,
        'rng_state': rng_state_ser,
    }
    return meta


def hydrate_agent_meta(agent, meta: Optional[Dict[str, Any]]) -> None:
    """Restore saved sidecar metadata onto a resumed Agent before agent.main()."""
    from .global_logic import Milestone

    if meta is None:
        gl = getattr(agent, 'global_logic', None)
        if gl is not None:
            gl.milestone = Milestone.SOLVE_SOKOBAN
        return

    if isinstance(meta, (str, bytes)):
        meta = json.loads(meta)
    elif isinstance(meta, np.ndarray):
        meta = json.loads(str(meta.item()))

    if meta.get('last_prayer_turn') is not None:
        agent.last_prayer_turn = int(meta['last_prayer_turn'])
    else:
        agent.last_prayer_turn = None
    agent.prayer_failed = bool(meta.get('prayer_failed', False))
    agent.prayer_hold_until = int(meta.get('prayer_hold_until', -1))
    if meta.get('luck_penalty_until', -1) is not None and int(meta.get('luck_penalty_until', -1)) >= 0:
        agent._luck_penalty_until = int(meta['luck_penalty_until'])
    if meta.get('public_divine_anger'):
        agent._public_divine_anger = True
    if meta.get('prayer_timeout_zero_turn') is not None:
        agent._prayer_timeout_zero_turn = int(meta['prayer_timeout_zero_turn'])
    if meta.get('last_prayer_left_hungry_turn') is not None:
        agent._last_prayer_left_hungry_turn = int(meta['last_prayer_left_hungry_turn'])
    if meta.get('got_artifact'):
        agent._got_artifact = True
    if meta.get('zoo_prep_done'):
        agent._zoo_prep_done = True

    ch = getattr(agent, 'character', None)
    if ch is not None:
        pi = meta.get('observed_passive_intrinsics')
        if isinstance(pi, dict):
            ch.observed_passive_intrinsics = {str(k): bool(v) for k, v in pi.items()}
        ch.telepathic = bool(meta.get('telepathic', False))
        ch.teleportitis = bool(meta.get('teleportitis', False))
        ch.teleport_control = bool(meta.get('teleport_control', False))

    inv = getattr(agent, 'inventory', None)
    if inv is not None:
        ew = set()
        for entry in meta.get('empty_wands', ()):
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                ew.add((str(entry[0]), str(entry[1])))
            else:
                ew.add(str(entry))
        inv.empty_wands = ew
        inv.scare_labels = set(str(x) for x in meta.get('scare_labels', ()))
        letters = meta.get('known_empty_inv_letters') or []
        if letters:
            agent._hydrated_empty_wand_letters = set(str(c) for c in letters)

        im = getattr(inv, 'item_manager', None)
        if im is not None:
            from . import objects as O
            for g_s, lh in (meta.get('im_price_range') or {}).items():
                im._glyph_to_price_range[int(g_s)] = (float(lh[0]), float(lh[1]))
            for g_s, wnames in (meta.get('im_wand_types') or {}).items():
                objs_set = set()
                for wn in wnames:
                    try:
                        objs_set.add(O.from_name(wn, nh.WAND_CLASS))
                    except Exception:
                        pass
                if objs_set:
                    im._glyph_to_possible_wand_types[int(g_s)] = objs_set
            for g_s, nms in (meta.get('im_allowed_names') or {}).items():
                im._glyph_to_allowed_names[int(g_s)] = set(str(x) for x in nms)
            im._already_engraved_glyphs = set(int(g) for g in (meta.get('im_engraved') or ()))
            im._is_not_bag_of_tricks = set(int(g) for g in (meta.get('im_not_bot') or ()))

    rng_ser = meta.get('rng_state')
    if rng_ser is not None and getattr(agent, 'rng', None) is not None:
        try:
            agent.rng.set_state((
                str(rng_ser[0]),
                np.asarray(rng_ser[1], dtype=np.uint32),
                int(rng_ser[2]),
                int(rng_ser[3]),
                float(rng_ser[4]),
            ))
        except Exception:
            pass

    if meta.get('cursed_horn_refs'):
        agent._cursed_horn_refs = set(str(x) for x in meta['cursed_horn_refs'])

    gl = getattr(agent, 'global_logic', None)
    if gl is not None:
        ms_raw = meta.get('milestone')
        if ms_raw is not None:
            try:
                gl.milestone = Milestone(int(ms_raw))
            except Exception:
                gl.milestone = Milestone.SOLVE_SOKOBAN
        else:
            gl.milestone = Milestone.SOLVE_SOKOBAN

        ms_since = meta.get('milestone_since') or {}
        for k_s, v_t in ms_since.items():
            try:
                gl._milestone_since[Milestone(int(k_s))] = int(v_t)
            except Exception:
                pass
        if meta.get('soko_last_push_t') is not None:
            gl._soko_last_push_t = int(meta['soko_last_push_t'])
        if meta.get('oracle_level') is not None:
            gl.oracle_level = tuple(int(x) for x in meta['oracle_level'])
        if meta.get('minetown_level') is not None:
            gl.minetown_level = tuple(int(x) for x in meta['minetown_level'])
        if meta.get('soko_entered_t') is not None:
            gl._soko_entered_t = int(meta['soko_entered_t'])
        dive = getattr(gl, 'dive', None)
        if dive is not None:
            dive.diving = bool(meta.get('dive_diving', False))

    if meta.get('faint_measure') is not None:
        fm = meta['faint_measure']
        agent._faint_measure = (int(fm[0]), float(fm[1]))
    if meta.get('weak_since') is not None:
        agent._weak_since = int(meta['weak_since'])
    if meta.get('fainting_since') is not None:
        agent._fainting_since = int(meta['fainting_since'])

    up42 = meta.get('soko_42_upstair_yx')
    if up42 is not None and len(up42) == 2:
        agent._soko41_rl_42_upstair_yx = (int(up42[0]), int(up42[1]))
