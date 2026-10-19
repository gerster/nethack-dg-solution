"""Opt-in DeepSeek strategic consultant for public in-game decisions.

This module is a pure public-state packet builder, run-scoped event ledger and
bounded executor.  It does not inspect native memory, refresh inventory, call
BFS, consume the bot RNG or issue commands while building a packet.  The only
commands are issued by the bounded executor after a fresh current binding check.

The existing HaikuItems item guards remain authoritative for item actions.  The
new strategic primitives are intentionally small: current-level travel to an
observed Python-provided target, one take-stair at an observed target, one
ordinary forage/exploration attempt, or continue_bot.
"""
from __future__ import annotations

import hashlib
import json
import os
import re

import nle.nethack as nh
import numpy as np

from . import jf_config
from . import utils
from .exceptions import AgentChangeStrategy, AgentPanic
from .glyph import G
from .item.consultation import observation_state
from .level import Level
from .public_snapshot import environment_snapshot


_HISTORY_ATTR = '_deepseek_strategy_history'
_HISTORY_LIMIT = 2048
_ALLOWED_DUNGEONS = frozenset((Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES, Level.QUEST))
_DECISION_KEYS = frozenset({
    'action', 'target_id', 'item_action', 'food_training_hypothesis',
    'contingent_plan', 'needs_capability',
})
_ACTIONS = frozenset({'continue_bot', 'travel', 'take_stair', 'forage', 'item', 'pray'})


def enabled():
    """The strategic mode is valid only with the existing DeepSeek provider."""
    return bool(getattr(jf_config, 'DEEPSEEK_STRATEGIC', False)) and \
        getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek'


def cadence_state(haiku):
    """Read-only public decision events; no routing, commands or native memory."""
    agent = haiku.agent
    bl = agent.blstats
    return (int(bl.dungeon_number), int(bl.level_number),
            int(bl.experience_level), int(bl.hunger_state),
            _current_stair_direction(agent, allow_cached=True), haiku._sig())


def intensive_due(haiku):
    """Called only after the shared call cap and calm-state guards pass."""
    now = int(haiku.agent.blstats.time)
    gap = now - haiku.last_t
    previous = getattr(haiku, '_strategic_cadence_state', None)
    current = cadence_state(haiku)
    if previous is None:
        return gap > 0
    # A fresh public observation after a bounded action deserves feedback.
    # Limit consecutive feedback calls so no-progress actions cannot eat the cap.
    feedback = getattr(haiku, '_strategic_feedback', None)
    if feedback and now > int(feedback['t']) and \
            (getattr(haiku, '_strategic_feedback_chain', 0) < 3 or
             gap >= jf_config.DEEPSEEK_EVENT_GAP):
        return True
    # Hungry/weak transitions are decision events, not a 300-turn item timer.
    if current[3] != previous[3] and current[3] >= 2 and gap >= 1:
        return True
    if current != previous and gap >= jf_config.DEEPSEEK_EVENT_GAP:
        return True
    return gap >= jf_config.DEEPSEEK_IDLE_GAP


def mark_consultation(haiku):
    haiku._strategic_cadence_state = cadence_state(haiku)
    if getattr(haiku, '_strategic_feedback', None):
        chain = getattr(haiku, '_strategic_feedback_chain', 0)
        if int(haiku.agent.blstats.time) - haiku.last_t >= jf_config.DEEPSEEK_EVENT_GAP:
            chain = 0
        haiku._strategic_feedback_chain = chain + 1
    else:
        haiku._strategic_feedback_chain = 0
    haiku._strategic_feedback = None


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def _sha256(value):
    return hashlib.sha256(_canonical(value).encode('utf-8')).hexdigest()


def _is_integer_field(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _raw_level_pair(agent):
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return None
    try:
        stats = observation['blstats']
        return stats[nh.NLE_BL_DNUM], stats[nh.NLE_BL_DLEVEL]
    except Exception:
        return None


def _parsed_level_pair(agent):
    try:
        return agent.blstats.dungeon_number, agent.blstats.level_number
    except (AttributeError, TypeError):
        return None


def _level_key(agent):
    raw = _raw_level_pair(agent)
    parsed = _parsed_level_pair(agent)
    if raw is None or parsed is None:
        return [None, None]
    raw_dungeon, raw_level = raw
    parsed_dungeon, parsed_level = parsed
    if not all(_is_integer_field(value) for value in
               (raw_dungeon, raw_level, parsed_dungeon, parsed_level)):
        return [None, None]
    if int(raw_dungeon) != int(parsed_dungeon) or int(raw_level) != int(parsed_level):
        return [None, None]
    return [int(raw_dungeon), int(raw_level)]


def _level_guard_error(level_key):
    if not isinstance(level_key, (list, tuple)) or len(level_key) != 2:
        return 'invalid current level key'
    dungeon, level = level_key
    if not _is_integer_field(dungeon):
        return 'invalid current dungeon branch'
    dungeon = int(dungeon)
    if dungeon == Level.SOKOBAN:
        return 'Sokoban refused'
    if dungeon not in _ALLOWED_DUNGEONS:
        return 'unknown dungeon branch'
    if not _is_integer_field(level) or int(level) <= 0:
        return 'invalid current level number'
    return None


def _raw_blstat(agent, name, fallback=None):
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return fallback
    try:
        return int(observation['blstats'][getattr(nh, name)])
    except Exception:
        return fallback


def _raw_hero_position(agent):
    y = _raw_blstat(agent, 'NLE_BL_Y')
    x = _raw_blstat(agent, 'NLE_BL_X')
    if y is None or x is None:
        try:
            return [int(agent.blstats.y), int(agent.blstats.x)]
        except (AttributeError, TypeError, ValueError):
            return None
    return [y, x]


def _raw_observation_time(agent):
    return _raw_blstat(agent, 'NLE_BL_TIME')


def _raw_glyph_is_actor_overlay(glyph):
    try:
        return bool(nh.glyph_is_monster(glyph) or
                    nh.glyph_is_pet(glyph) or
                    nh.glyph_is_detected_monster(glyph) or
                    glyph == nh.GLYPH_INVISIBLE)
    except Exception:
        return False


def _current_stair_direction(agent, allow_cached=False):
    position = _raw_hero_position(agent)
    if position is None:
        return None
    y, x = position
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return None
    try:
        glyph = int(observation['glyphs'][y, x])
    except Exception:
        return None
    if glyph in G.STAIR_UP:
        return '<'
    if glyph in G.STAIR_DOWN:
        return '>'
    if not allow_cached:
        return None
    if not _raw_glyph_is_actor_overlay(glyph):
        return None
    try:
        level = agent.current_level()
        if not level.seen[y, x]:
            return None
        if level.objects[y, x] in G.STAIR_UP:
            return '<'
        if level.objects[y, x] in G.STAIR_DOWN:
            return '>'
    except Exception:
        return None
    return None


def _stair_at_position(agent, level, position_yx, direction):
    y, x = int(position_yx[0]), int(position_yx[1])
    observation = getattr(agent, '_observation', None)
    if observation is not None:
        try:
            glyph = int(observation['glyphs'][y, x])
            return (direction == '<' and glyph in G.STAIR_UP) or \
                (direction == '>' and glyph in G.STAIR_DOWN)
        except Exception:
            pass
    if level is None:
        return False
    try:
        if not level.seen[y, x]:
            return False
        return (direction == '<' and level.objects[y, x] in G.STAIR_UP) or \
            (direction == '>' and level.objects[y, x] in G.STAIR_DOWN)
    except Exception:
        return False


def _level_key_error(agent, level_key):
    level_error = _level_guard_error(level_key)
    if level_error is not None:
        return level_error
    dungeon, level = int(level_key[0]), int(level_key[1])
    try:
        current = agent.current_level()
    except Exception as error:
        return 'current level unavailable: ' + type(error).__name__
    if current is None:
        return 'current level unavailable'
    try:
        if int(current.dungeon_number) != dungeon:
            return 'current level mismatch'
        if hasattr(current, 'level_number') and int(current.level_number) != level:
            return 'current level mismatch'
    except (AttributeError, TypeError, ValueError):
        return 'current level mismatch'
    return None


def _raw_observation_sha(agent):
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return None
    digest = hashlib.sha256()
    for key in sorted(observation):
        digest.update(str(key).encode('utf-8'))
        try:
            digest.update(np.asarray(observation[key]).tobytes())
        except Exception:
            digest.update(str(observation[key]).encode('utf-8', 'replace'))
    return digest.hexdigest()


def _public_map_fingerprint(agent, level_key, targets):
    def array_sha(array):
        return hashlib.sha256(np.asarray(array).tobytes()).hexdigest()

    try:
        level = agent.current_level()
        seen_sha = array_sha(level.seen)
        objects_sha = array_sha(level.objects)
    except Exception as error:
        return _sha256({'level_key': level_key, 'unavailable': type(error).__name__})
    target_rows = []
    for target_id in sorted(targets or {}):
        target = (targets or {})[target_id]
        target_rows.append([
            target_id,
            target.get('position_yx'),
            target.get('direction'),
            target.get('kind'),
            target.get('observed_t'),
            target.get('hero_on_target'),
            target.get('offered_actions'),
        ])
    return _sha256({'level_key': level_key, 'seen': seen_sha,
                    'objects': objects_sha, 'targets': target_rows})


def stair_target_id(level_key, position_yx, direction):
    return 'stair:' + _sha256({
        'kind': 'stair',
        'level_key': [int(level_key[0]), int(level_key[1])],
        'position_yx': [int(position_yx[0]), int(position_yx[1])],
        'direction': direction,
    })


def food_target_id(level_key, position_yx, public_texts):
    return 'food:' + _sha256({
        'kind': 'food',
        'level_key': [int(level_key[0]), int(level_key[1])],
        'position_yx': [int(position_yx[0]), int(position_yx[1])],
        'public_texts': list(public_texts),
    })


def targets_from_public_rows(level_key, rows, observed_t, max_targets=24):
    """Pure fixture/test helper for public ASCII stair rows.

    The production builder uses the same target-ID helper on Agent.current_level
    cached public map data.  This function never imports root tooling.
    """
    key = [int(level_key[0]), int(level_key[1])]
    targets = {}
    for y, row in enumerate(rows):
        if not isinstance(row, str):
            raise ValueError('public map rows must be strings')
        for x, char in enumerate(row):
            if char not in '<>':
                continue
            target_id = stair_target_id(key, [y, x], char)
            targets[target_id] = {
                'kind': 'stair',
                'level_key': list(key),
                'position_yx': [y, x],
                'direction': char,
                'observed_t': int(observed_t) if observed_t is not None else None,
                'offered_actions': ['travel'],
                'take_stair_refused': None,
                'knowledge': 'public ASCII stair glyph; terrain as of the provided/as-of map',
            }
    return {target_id: targets[target_id] for target_id in sorted(targets)[:int(max_targets)]}


def _raw_inventory(observation):
    out = []
    for letter, raw in zip(observation['inv_letters'], observation['inv_strs']):
        ref = int(letter)
        if ref == 0:
            continue
        out.append({
            'ref': chr(ref),
            'text': bytes(raw).split(b'\0')[0].decode('latin-1'),
        })
    return sorted(out, key=lambda row: row['ref'])


def _raw_message(observation):
    return bytes(observation['message']).decode('latin-1').replace('\0', ' ').strip()


def new_history(t=0):
    return {
        'schema': 1,
        'created_t': int(t),
        'events': [],
        'dropped_events': 0,
        'observations': 0,
        'last_obs_t': None,
        'last_status': None,
        'last_inventory': None,
        'last_message': None,
        'last_trajectory_t': None,
        'gap_turns': 0,
        'gap_count': 0,
    }


def _history(agent):
    history = getattr(agent, _HISTORY_ATTR, None)
    if not isinstance(history, dict) or history.get('schema') != 1:
        history = new_history(int(getattr(getattr(agent, 'blstats', None), 'time', 0)))
        setattr(agent, _HISTORY_ATTR, history)
    return history


def append_history_event(history, event):
    history.setdefault('events', []).append(event)
    while len(history['events']) > _HISTORY_LIMIT:
        history['events'].pop(0)
        history['dropped_events'] = history.get('dropped_events', 0) + 1


def _inventory_changes(previous, current):
    before = {row['ref']: row['text'] for row in previous or []}
    after = {row['ref']: row['text'] for row in current or []}
    added = [{'ref': ref, 'text': after[ref]} for ref in sorted(set(after) - set(before))]
    removed = [{'ref': ref, 'text': before[ref]} for ref in sorted(set(before) - set(after))]
    changed = [{'ref': ref, 'before': before[ref], 'after': after[ref]}
               for ref in sorted(set(before) & set(after)) if before[ref] != after[ref]]
    added_truncated = len(added) > 20
    removed_truncated = len(removed) > 20
    changed_truncated = len(changed) > 20
    return {'added': added[:20], 'removed': removed[:20], 'changed': changed[:20],
            'added_truncated': added_truncated,
            'removed_truncated': removed_truncated,
            'changed_truncated': changed_truncated,
            'truncated': added_truncated or removed_truncated or changed_truncated}


def _message_tags(message):
    text = (message or '').casefold()
    tags = []
    if any(word in text for word in (
            'eat', 'meal', 'taste', 'finish eating', 'chew', 'swallow',
            'stomach', 'food', 'corpse', 'ration', 'hunger', 'hungry',
            'weak', 'faint', 'starve')):
        tags.append('food_or_hunger_text')
    if any(word in text for word in (
            'pray', 'god', 'tyr', 'displeased', 'pleased', 'mollified',
            'reconciliation', 'sacrifice')):
        tags.append('prayer_text')
    if any(word in text for word in ('hit point', 'hp', 'damage', 'wound')):
        tags.append('health_text')
    return tags


def observe(agent, observation):
    """Record one public NLE observation through Agent.update.

    The recorder allows HAIKU_ITEMS=False during native warmup.  It never calls
    BFS, refreshes inventory, derives glyph identity/true_name, spends RNG or
    issues commands.  It is bounded and per-Agent.
    """
    if not enabled():
        return
    history = _history(agent)
    stats = observation['blstats']
    t = int(stats[nh.NLE_BL_TIME])
    if history.get('last_obs_t') is not None and t < int(history['last_obs_t']):
        history = new_history(t)
        setattr(agent, _HISTORY_ATTR, history)
    if history.get('last_obs_t') is not None:
        delta = t - int(history['last_obs_t'])
        if delta > 1:
            missing = delta - 1
            history['gap_turns'] = history.get('gap_turns', 0) + missing
            history['gap_count'] = history.get('gap_count', 0) + 1
            if missing >= 5:
                append_history_event(history, {
                    't': t,
                    'kind': 'observation_gap',
                    'missing_turns': missing,
                    'limits': 'No observations were captured for these turns; absence is unknown.',
                })

    status = {
        't': t,
        'level_key': [int(stats[nh.NLE_BL_DNUM]), int(stats[nh.NLE_BL_DLEVEL])],
        'position': [int(stats[nh.NLE_BL_Y]), int(stats[nh.NLE_BL_X])],
        'hp': int(stats[nh.NLE_BL_HP]),
        'hpmax': int(stats[nh.NLE_BL_HPMAX]),
        'xl': int(stats[nh.NLE_BL_XP]),
        'hunger': int(stats[nh.NLE_BL_HUNGER]),
        'carrying_capacity': int(stats[nh.NLE_BL_CAP]),
        'depth': int(stats[nh.NLE_BL_DEPTH]),
    }

    inventory = _raw_inventory(observation)
    if history.get('last_inventory') is None:
        append_history_event(history, {
            't': t,
            'kind': 'inventory_initial',
            'inventory': inventory[:80],
            'truncated': len(inventory) > 80,
            'limits': 'Public inventory display only; identity/true_name may be unknown.',
        })
    else:
        changes = _inventory_changes(history.get('last_inventory'), inventory)
        if any(changes[key] for key in ('added', 'removed', 'changed')):
            append_history_event(history, {
                't': t,
                'kind': 'inventory_change',
                'changes': changes,
                'inventory_count': len(inventory),
                'limits': 'Observed display changes only; no nutrition or acquisition is inferred.',
            })

    message = _raw_message(observation)
    if message and message != history.get('last_message'):
        tags = _message_tags(message)
        if tags:
            append_history_event(history, {
                't': t,
                'kind': 'public_message',
                'text': message[:300],
                'tags': tags,
                'limits': 'Raw public text; no success, cooldown, nutrition or causal label inferred.',
            })

    previous = history.get('last_status')
    if isinstance(previous, dict):
        changed = {}
        for key in ('hp', 'hpmax', 'xl', 'hunger', 'carrying_capacity', 'depth',
                    'level_key'):
            if previous.get(key) != status.get(key):
                changed[key] = {'before': previous.get(key), 'after': status.get(key)}
        if changed:
            append_history_event(history, {
                't': t,
                'kind': 'status_change',
                'changes': changed,
                'limits': 'Public status changes only; no cause is inferred.',
            })

    last_trajectory = history.get('last_trajectory_t')
    if last_trajectory is None or t < int(last_trajectory) or t - int(last_trajectory) >= 50:
        history['last_trajectory_t'] = t
        append_history_event(history, {
            't': t,
            'kind': 'trajectory_sample',
            'level_key': status['level_key'],
            'position': status['position'],
            'hp': status['hp'],
            'hpmax': status['hpmax'],
            'xl': status['xl'],
            'hunger': status['hunger'],
            'carrying_capacity': status['carrying_capacity'],
            'inventory_count': len(inventory),
        })

    history['observations'] = history.get('observations', 0) + 1
    history['last_obs_t'] = t
    history['last_status'] = status
    history['last_inventory'] = inventory
    history['last_message'] = message


def history_packet_from_history(history):
    events = list(history.get('events', []))
    first = events[0].get('t') if events else None
    last = events[-1].get('t') if events else None
    return {
        'schema': 1,
        'scope': 'Per-Agent public NLE observation events; no native memory, BFS, commands or bot RNG.',
        'coverage': {
            'events': len(events),
            'capacity': _HISTORY_LIMIT,
            'dropped_events': int(history.get('dropped_events', 0)),
            'observations': int(history.get('observations', 0)),
            'first_event_t': first,
            'last_event_t': last,
            'last_observation_t': history.get('last_obs_t'),
            'gap_turns': int(history.get('gap_turns', 0)),
            'gap_count': int(history.get('gap_count', 0)),
        },
        'events': events,
        'limits': ('event-sampled public history, not every game turn.  Dropped events and turn gaps '
                   'are explicitly unknown.  Absence of an event is not negative evidence.  No exact '
                   'nutrition, cooldown, successful prayer, hidden corpse or causal label is inferred.'),
    }


def history_packet(agent):
    return history_packet_from_history(_history(agent))


def _public_readiness(agent, haiku=None):
    observation = getattr(agent, '_observation', None)
    misc = [bool(item) for item in observation['misc']] if observation is not None else [False, False, False]
    condition = 0
    if observation is not None:
        condition = int(observation['blstats'][nh.NLE_BL_CONDITION])
    mask = agent.monster_tracker.monster_mask & ~agent.monster_tracker.peaceful_monster_mask
    hostiles = [(int(y), int(x)) for y, x in zip(*mask.nonzero())]
    glyphs = getattr(agent, 'glyphs', None)
    held = bool(utils.isin(glyphs, G.SWALLOW).any()) if glyphs is not None else False
    calm = None
    if haiku is not None:
        try:
            calm = bool(haiku._calm())
        except Exception:
            calm = False
    return {
        'inventory_valid': bool(getattr(agent.inventory.items, '_inventory_valid', True)),
        'inventory_refreshing': bool(getattr(agent.inventory.items, '_refreshing', False)),
        'hostile_positions': sorted(hostiles)[:200],
        'hostile_count': len(hostiles),
        'polymorph': bool(getattr(agent.character.prop, 'polymorph', False)),
        'blind': bool(getattr(agent.character.prop, 'blind', False)),
        'hallucinating': bool(getattr(agent.character.prop, 'hallu', False)),
        'misc': misc,
        'normal_input': not any(misc),
        'prompt': any(misc),
        'levitating': bool(condition & nh.BL_MASK_LEV),
        'held_or_engulfed': held,
        'carrying_capacity': int(getattr(agent.blstats, 'carrying_capacity', 0)),
        'calm': calm,
    }


def _target_still_public(agent, target):
    try:
        level = agent.current_level()
        y, x = (int(target['position_yx'][0]), int(target['position_yx'][1]))
        if target.get('kind') == 'stair':
            direction = target.get('direction')
            if direction == '<':
                return level.objects[y, x] in G.STAIR_UP
            if direction == '>':
                return level.objects[y, x] in G.STAIR_DOWN
            return False
        if target.get('kind') == 'food':
            declared = list(target.get('public_texts') or ())
            if not declared:
                return False
            observed = sorted({str(getattr(item, 'text', '') or '')
                               for item in (level.items[y, x] or ())
                               if getattr(item, 'category', None) == nh.FOOD_CLASS})
            observed = [text for text in observed if text]
            return observed == sorted(declared)
    except Exception:
        return False
    return False


def _build_targets(agent, level_key, readiness):
    level = agent.current_level()
    targets = {}
    hero = _raw_hero_position(agent) or [int(agent.blstats.y), int(agent.blstats.x)]
    raw_t = _raw_observation_time(agent)

    stair_mask = utils.isin(level.objects, G.STAIR_UP) | utils.isin(level.objects, G.STAIR_DOWN)
    stair_positions = sorted((int(y), int(x)) for y, x in zip(*stair_mask.nonzero()))[:16]
    for y, x in stair_positions:
        direction = '<' if level.objects[y, x] in G.STAIR_UP else '>'
        at_target = [int(hero[0]), int(hero[1])] == [y, x]
        try:
            known_stair = bool(level.seen[y, x]) and (
                (direction == '<' and level.objects[y, x] in G.STAIR_UP) or
                (direction == '>' and level.objects[y, x] in G.STAIR_DOWN))
        except Exception:
            known_stair = False
        hero_on_target = bool(at_target and known_stair and
                              _current_stair_direction(agent, allow_cached=True) == direction)
        offered = ['travel']
        refused = None
        if direction == '<':
            if level_key == [Level.DUNGEONS_OF_DOOM, 1]:
                refused = 'D1 upstairs exits the dungeon'
            elif not readiness.get('normal_input'):
                refused = 'normal input or prompt required'
            elif readiness.get('held_or_engulfed'):
                refused = 'held or engulfed'
            elif int(readiness.get('carrying_capacity') or 0) >= 2:
                refused = 'too burdened to climb'
        else:
            if readiness.get('levitating'):
                refused = 'ordinary descent refused while floating (NetHack3.6.7 do.c dodown)'
            elif not readiness.get('normal_input'):
                refused = 'normal input or prompt required'
            elif readiness.get('held_or_engulfed'):
                refused = 'held or engulfed'
        if refused is None and hero_on_target:
            offered.append('take_stair')
        target_id = stair_target_id(level_key, [y, x], direction)
        targets[target_id] = {
            'kind': 'stair',
            'level_key': list(level_key),
            'position_yx': [y, x],
            'direction': direction,
            'observed_t': raw_t if hero_on_target else None,
            'hero_on_target': bool(hero_on_target),
            'at_current_position': bool(hero_on_target),
            'presence_proved': bool(hero_on_target),
            'offered_actions': offered,
            'take_stair_refused': refused,
            'knowledge': ('public observed stair glyph on the cached current-level map; '
                          'take_stair is offered only when the raw current hero square is '
                          'that stair.  Cached terrain is not refreshed by packet generation.'),
        }

    food_positions = []
    try:
        for y, x in zip(*np.nonzero(level.item_count)):
            items = level.items[int(y), int(x)] or ()
            texts = sorted({str(getattr(item, 'text', '') or '')
                            for item in items
                            if getattr(item, 'category', None) == nh.FOOD_CLASS})
            texts = [text for text in texts if text]
            if texts:
                food_positions.append((int(y), int(x), texts[:4]))
    except Exception:
        food_positions = []

    hero_y, hero_x = int(hero[0]), int(hero[1])
    food_positions.sort(key=lambda row: (max(abs(row[0] - hero_y), abs(row[1] - hero_x)),
                                         row[0], row[1]))
    for y, x, texts in food_positions[:24]:
        target_id = food_target_id(level_key, [y, x], texts)
        targets[target_id] = {
            'kind': 'food',
            'level_key': list(level_key),
            'position_yx': [y, x],
            'observed_t': None,
            'hero_on_target': False,
            'at_current_position': False,
            'presence_proved': False,
            'public_texts': texts,
            'identity_class': 'public food class/display text only',
            'offered_actions': ['travel'],
            'knowledge': ('cached public floor-item class/display text; exact identity, freshness and '
                          'nutrition may be unknown.  The cache cannot prove the food is currently present.  '
                          'Travel alone does not acquire food.'),
        }
    return {target_id: targets[target_id] for target_id in sorted(targets)}


def _build_binding(agent, haiku=None):
    level_key = _level_key(agent)
    level_error = _level_key_error(agent, level_key)
    readiness_error = None
    try:
        readiness = _public_readiness(agent, haiku)
    except Exception as error:
        readiness_error = 'public readiness unavailable: ' + type(error).__name__
        readiness = {
            'available': False,
            'error': type(error).__name__,
            'normal_input': False,
            'held_or_engulfed': False,
            'levitating': False,
            'carrying_capacity': 0,
        }
    if level_error is None and readiness_error is None:
        targets = _build_targets(agent, level_key, readiness)
        map_fingerprint = _public_map_fingerprint(agent, level_key, targets)
    else:
        targets = {}
        map_fingerprint = _sha256({'level_key': level_key,
                                   'unavailable': level_error or readiness_error})
    return {
        'current': observation_state(agent),
        'level_key': level_key,
        'level_error': level_error,
        'readiness_error': readiness_error,
        'input_step': int(getattr(agent, 'step_count', 0)),
        'raw_observation_sha': _raw_observation_sha(agent),
        'map_fingerprint': map_fingerprint,
        'public_readiness': readiness,
        'targets': targets,
    }


def current_snapshot_id(agent, haiku=None):
    return _sha256(_build_binding(agent, haiku))


def _unavailable(reason, binding):
    return {
        'schema': 1,
        'available': False,
        'reason': reason,
        'snapshot_id': _sha256(binding),
        'current': binding.get('current'),
        'level_key': binding.get('level_key'),
        'public_readiness': binding.get('public_readiness'),
        'targets': binding.get('targets'),
        'limits': ('Unavailable packets are not executable.  No command was issued.  '
                   'Unknown/invalid/Sokoban state fails closed.'),
    }


def _controller_config():
    names = (
        'DEEPSEEK_STRATEGIC', 'ITEM_ADVISOR_PROVIDER', 'HAIKU_ITEMS',
        'HAIKU_MIN_GAP', 'HAIKU_MAX_GAP',
        'GRIND_LEVELS', 'GRIND_END_XL', 'GRIND_DEEP_XL', 'GRIND_STAGNANT',
        'DEEPSEEK_REASONING', 'DEEPSEEK_MAX_TOKENS', 'DEEPSEEK_TIMEOUT',
    )
    return {name: getattr(jf_config, name, None) for name in names}


def _prayer_offer(agent, haiku, item_candidates):
    """Read public state only; preserve the ordinary controller's prayer gates."""
    from .specialist_facts import prayer_contract
    try:
        level = _level_key(agent)
        context = haiku._strategic_context()
        public = {'hero': {'hunger': int(agent.blstats.hunger_state),
                          'hp': int(agent.blstats.hitpoints), 'hpmax': int(agent.blstats.max_hitpoints),
                          'time': int(agent.blstats.time)},
                  'level': {'key': list(level)}, 'readiness': _public_readiness(agent, haiku),
                  'controller': {'public_context': context},
                  'legal_actions': {str(i): {'item_action': a} for i, a in enumerate(item_candidates)}}
        public['readiness']['calm'] = bool(haiku._calm())
        contract = prayer_contract(public)
        if not contract['eligible']: return contract
        if getattr(agent, 'prayer_failed', True) or getattr(agent, '_public_divine_anger', False):
            return dict(contract, eligible=False, reason='public prayer failure/anger')
        if (int(agent.blstats.y), int(agent.blstats.x)) in agent.current_level().altars:
            return dict(contract, eligible=False, reason='altar prayers outside this contract')
        if not agent.is_safe_to_pray(max(1500, agent.SAFE_HUNGER_PRAYER_GAP)):
            return dict(contract, eligible=False, reason='ordinary prayer policy refused')
        return contract
    except Exception:
        return {'eligible': False, 'reason': 'public prayer eligibility unavailable', 'success_guaranteed': False}


def build_packet(agent, haiku, item_candidates=None):
    item_candidates = list(item_candidates or [])
    binding = _build_binding(agent, haiku)
    state = binding.get('current') or {}
    level_key = binding.get('level_key') or _level_key(agent)
    reason = None
    if binding.get('level_error'):
        reason = binding['level_error']
    elif binding.get('readiness_error'):
        reason = binding['readiness_error']
    elif not state.get('available'):
        reason = 'public observation unavailable'
    elif not state.get('normal_input'):
        reason = 'native input is not ordinary'
    elif state.get('parsed_inventory_disagreements'):
        reason = 'public inventory disagreement'
    if reason is None and haiku is not None:
        try:
            if not haiku._calm():
                reason = 'not calm'
        except Exception:
            reason = 'calm check unavailable'
    if reason is not None:
        return _unavailable(reason, binding)

    targets = binding.get('targets') or {}
    strategic_actions = [{'action': 'continue_bot'}, {'action': 'forage'}]
    prayer = _prayer_offer(agent, haiku, item_candidates)
    if prayer['eligible']:
        strategic_actions.append({'action': 'pray'})
    for target_id in sorted(targets):
        target = targets[target_id]
        for action in target.get('offered_actions', ()):
            if action in ('travel', 'take_stair'):
                strategic_actions.append({'action': action, 'target_id': target_id})

    controller_context = {}
    if haiku is not None:
        try:
            controller_context = haiku._strategic_context()
        except Exception as error:
            controller_context = {'unavailable': type(error).__name__}
    try:
        snapshot = environment_snapshot(agent)
    except Exception as error:
        snapshot = {'available': False, 'error': type(error).__name__}

    packet = {
        'schema': 1,
        'snapshot_id': _sha256(binding),
        'available': True,
        'calm': True,
        'current_level': {
            'key': list(level_key),
            'dungeon': Level.dungeon_names.get(level_key[0], str(level_key[0])),
            'level_number': level_key[1],
            'depth': int(getattr(agent.blstats, 'depth', 0)),
        },
        'hero': {
            'position_yx': [int(agent.blstats.y), int(agent.blstats.x)],
            'hp': int(agent.blstats.hitpoints),
            'hpmax': int(agent.blstats.max_hitpoints),
            'xl': int(_raw_blstat(agent, 'NLE_BL_XP',
                                  getattr(agent.blstats, 'experience_level', 0))),
            'experience_points': int(_raw_blstat(agent, 'NLE_BL_EXP',
                                                 getattr(agent.blstats, 'experience_points', 0))),
            'hunger': int(agent.blstats.hunger_state),
            'carrying_capacity': int(agent.blstats.carrying_capacity),
            'armor_class': int(agent.blstats.armor_class),
            'time': int(_raw_observation_time(agent) or getattr(agent.blstats, 'time', 0)),
        },
        'current': state,
        'environment_snapshot': snapshot,
        'public_map': {
            'origin': [0, 0],
            'rows': [''.join(chr(int(char)) for char in row)
                     for row in agent._observation['chars']],
            'coordinates': 'absolute [row,column], zero based; hero.position_yx identifies the hero',
            'limits': ('Unmodified whole public display, including remembered terrain/items. '
                       'This is not a visibility or reachability map. Omitted creatures and food '
                       'are unknown. Target observed_t may be unknown; use only offered target IDs.'),
        },
        'public_readiness': binding.get('public_readiness'),
        'map_asof': {
            'level_key': list(level_key),
            'request_t': int(agent.blstats.time),
            'limits': ('Cached public exploration map and public item display only.  '
                       'request_t is not target observation time; target observed_t is None '
                       'unless the current raw observation actually proves the target now.  '
                       'Packet generation never refreshes, BFSes or commands.'),
        },
        'targets': targets,
        'candidates': {
            'strategic_actions': strategic_actions,
            'item_actions': item_candidates,
        },
        'public_controller': {
            'config': _controller_config(),
            'public_context': controller_context,
            'training_progress': {
                'xl': int(_raw_blstat(agent, 'NLE_BL_XP',
                                      getattr(agent.blstats, 'experience_level', 0))),
                'depth': int(getattr(agent.blstats, 'depth', 0)),
                'hunger': int(getattr(agent.blstats, 'hunger_state', 0)),
            },
            'source': ('AutoAscend tour/global controller and jf_config.  This explains current public '
                       'training/progression behavior from source/config; it does not infer hidden intent.'),
        },
        'prayer_support': prayer,
        'public_history': history_packet(agent),
        'field_notes': [
            'Use hero.xl for experience level. observation_state.state.exp is experience POINTS per the supplied schema; do not treat it as XL.',
            'Older public_history events and earlier message exchanges are historical. Current packet facts are authoritative and last.',
            'Unlisted terrain, monsters, food, nutrition, cooldowns, prayer success, corpses and capabilities are unknown, not absent.',
        ],
        'limits': [
            'Public raw NLE/Agent observations only; no native memory, true_name, BFS, RNG, refresh or commands in packet generation.',
            'Target IDs are opaque Python bindings to current-level observed positions; arbitrary coordinates are not accepted.',
            'Item actions remain subject to the existing HaikuItems guards; strategic primitives are only the offered travel/take_stair/forage/guarded-pray/continue_bot choices.',
            'Non-Sokoban only; D1 upstairs exit and ordinary downstairs while floating fail closed at execution.',
        ],
    }
    return packet


STRATEGIC_SYSTEM = """Strategic DeepSeek consultant mode is ON.

You are not merely choosing an item menu re-label.  You may question prolonged
training versus food acquisition and dungeon progression.  Use only the public
packet, historical public event ledger, current public map/targets and the
static source-backed doctrine.  The current facts in the newest packet are
authoritative; older events/exchanges are historical.

The existing item/hunger doctrine above remains static before dynamic state.
The item_actions menu is guard-approved, not a to-do list.  Item-only wording
above does not prohibit the offered strategic primitives: travel to a
Python-provided observed current-level target, one take_stair at an offered
observed stair target, one ordinary forage/exploration attempt, or continue_bot.
Do not invent arbitrary coordinates, destinations, multi-descent macros,
training-threshold mutations, dig-for-victory, tactical combat advice, Sokoban
planning, or any capability not in candidates.

Static source-backed public-controller doctrine (not hidden intent):
- global_logic.py:tour_strategy advances public Milestones in order:
  BE_ON_FIRST_LEVEL -> FIND_GNOMISH_MINES -> FIND_MINETOWN -> FIND_SOKOBAN
  -> SOLVE_SOKOBAN -> FIND_MINES_END.  The early tour therefore grinds and
  explores before branch/Sokoban progression; milestone stalls are bounded.
- global_logic.py:_grind_level uses jf_config.GRIND_LEVELS to choose the
  early main-dungeon grind depth by XL.  GRIND_STAGNANT is the source flag;
  GRIND_STALL is not a jf_config name.
- agent.emergency_strategy / agent._hunger_prayer_gap and item/hunger.py:
  knowledge expose public hunger state, carried-meal eligibility, observed
  prayer history and a public prayer gap.  Exact nutrition and exact prayer
  timeout remain unknown.  Prayer eligibility is not a success guarantee.
The current packet's public_controller.config, public_context,
training_progress and food/hunger facts are the live state and supersede this
static explanation.

Strategic schema override: the item SYSTEM JSON schema (an {"actions": [...]}
object) does NOT apply in strategic mode.  Return ONLY the strategic shape
below, with exactly one immediate action and any item_action copied exactly
from the offered item tuple.  Never invent unoffered fields or capabilities.

Return exactly ONE final JSON block with this shape:
{"snapshot_id":"<copy current packet snapshot_id>","decision":{
  "action":"continue_bot|travel|take_stair|forage|pray|item",
  "target_id":"<required only for travel/take_stair and exactly from targets>",
  "item_action":{"action":"...","letter":"...","...":"..."},
  "food_training_hypothesis":"short public-facts hypothesis",
  "contingent_plan":"short contingent plan; not an executed macro",
  "needs_capability":null
}}

Rules:
- The strategic JSON shape below replaces, and must not be combined with, the
  item-system {"actions": [...]} response shape.
- Unused target_id/item_action may be omitted or null. Non-null extra choices are refused.
- Exactly one immediate step or continue_bot.  For item, item_action must be an
  exact supplied guard-approved tuple (an explanatory why may be included).
- travel/take_stair must use an offered target_id from targets on the current
  level.  take_stair must be offered.  No free coordinates or unlisted targets.
- forage is one ordinary exploration attempt.  Do not scope it as combat advice.
- needs_capability is null or a short honest string if the larger desired plan
  needs an unsupported capability.  It never authorizes execution.
- Do not claim food acquired, nutrition, cooldown, successful prayer, hidden
  corpse, unseen monster identity or causal labels.  Preserve gaps as unknown.
- Explain current public training/progression using source/config facts in the
  packet; do not guess hidden intent.  Do not include compressed EXPLORE/search
  debug snapshots.  Do not consume the whole turn budget with excessive output.
"""


def strategic_system():
    return STRATEGIC_SYSTEM


def prompt_section(packet):
    history = packet.get('public_history', {})
    current = {key: value for key, value in packet.items() if key != 'public_history'}
    return (
        '\nStrategic consultation packet follows.\n'
        'Historical public event ledger (older, bounded; gaps/truncation are explicit):\n' +
        json.dumps(history, separators=(',', ':')) +
        '\nCurrent authoritative strategic packet (LAST; supersedes historical events and earlier exchanges):\n' +
        json.dumps(current, separators=(',', ':')) +
        '\nReturn exactly one final ```json block in the strategic decision schema.'
    )


def decode_response(text):
    blocks = re.findall(r'```json\s*(.*?)```', text or '', re.S)
    if blocks:
        payload = blocks[-1]
    else:
        match = re.search(r'(\{.*\})', text or '', re.S)
        if match is None:
            raise ValueError('missing strategic JSON')
        payload = match.group(1)
    decoded = json.loads(payload)
    if not isinstance(decoded, dict):
        raise ValueError('final strategic response must be an object')
    return decoded


def _clean_item(action):
    if not isinstance(action, dict):
        return None
    return {key: value for key, value in action.items()
            if key != 'why' and not str(key).startswith('_')}


def _result(ok, reason, target=None):
    return {'ok': bool(ok), 'reason': reason, 'target': target}


def validate_response(packet, response, item_candidates=(), current_snapshot_id=None):
    """Pure protocol validation; executor still rechecks current binding."""
    if not isinstance(packet, dict) or packet.get('available') is not True:
        return _result(False, 'packet unavailable')
    if not isinstance(response, dict):
        return _result(False, 'malformed response')
    if response.get('snapshot_id') != packet.get('snapshot_id'):
        return _result(False, 'snapshot_id mismatch')
    if current_snapshot_id is not None and current_snapshot_id != packet.get('snapshot_id'):
        return _result(False, 'stale current binding')
    decision = response.get('decision')
    if not isinstance(decision, dict):
        return _result(False, 'missing decision')
    extra = sorted(set(decision) - _DECISION_KEYS)
    if extra:
        return _result(False, 'unoffered decision fields: ' + ','.join(extra))
    action = decision.get('action')
    if action not in _ACTIONS:
        return _result(False, 'invalid action')
    for field in ('food_training_hypothesis', 'contingent_plan'):
        if not isinstance(decision.get(field), str) or not decision[field].strip():
            return _result(False, 'missing ' + field)
    needs = decision.get('needs_capability')
    if needs is not None and not isinstance(needs, str):
        return _result(False, 'invalid needs_capability')

    current_level = packet.get('current_level', {}).get('key')
    level_error = _level_guard_error(current_level)
    if level_error is not None:
        return _result(False, level_error)
    current_level = [int(current_level[0]), int(current_level[1])]
    readiness = packet.get('public_readiness')
    if not isinstance(readiness, dict):
        return _result(False, 'public readiness unavailable')
    if readiness.get('normal_input') is not True:
        return _result(False, 'native input is not ordinary')

    if action == 'continue_bot':
        if decision.get('target_id') is not None or decision.get('item_action') is not None:
            return _result(False, 'continue_bot must not choose target/item')
        return _result(True, 'continue_bot')

    if action == 'pray':
        if decision.get('target_id') is not None or decision.get('item_action') is not None:
            return _result(False, 'pray must not choose target/item')
        if packet.get('calm') is not True or packet.get('prayer_support', {}).get('eligible') is not True:
            return _result(False, 'prayer is not currently offered')
        if {'action': 'pray'} not in packet.get('candidates', {}).get('strategic_actions', []):
            return _result(False, 'unlisted prayer capability')
        return _result(True, 'guarded hunger prayer')

    if action == 'forage':
        if decision.get('target_id') is not None or decision.get('item_action') is not None:
            return _result(False, 'forage must not choose target/item')
        if packet.get('calm') is not True:
            return _result(False, 'forage requires calm')
        return _result(True, 'forage')

    if action == 'item':
        if decision.get('target_id') is not None:
            return _result(False, 'item must not choose a target')
        clean = _clean_item(decision.get('item_action'))
        if clean is None:
            return _result(False, 'missing item_action')
        supplied = [_clean_item(candidate) for candidate in item_candidates
                    if isinstance(candidate, dict)]
        if clean not in supplied:
            return _result(False, 'unlisted item candidate')
        return _result(True, 'valid item', {'item_action': clean})

    if decision.get('item_action') is not None:
        return _result(False, 'movement must not choose an item')
    target_id = decision.get('target_id')
    if not isinstance(target_id, str) or not target_id:
        return _result(False, 'target_id required')
    targets = packet.get('targets')
    if not isinstance(targets, dict) or target_id not in targets:
        return _result(False, 'unknown target_id')
    target = targets[target_id]
    if not isinstance(target, dict):
        return _result(False, 'malformed target')
    if target.get('level_key') != current_level:
        return _result(False, 'target not on current level')
    if target.get('kind') not in ('stair', 'food'):
        return _result(False, 'invalid target kind')
    if packet.get('calm') is not True:
        return _result(False, 'movement requires calm')
    if readiness.get('held_or_engulfed') is True:
        return _result(False, 'held or engulfed')

    if action == 'travel':
        if 'travel' not in target.get('offered_actions', ()):
            return _result(False, 'target travel not offered')
        return _result(True, 'valid travel', target)

    # take_stair
    if 'take_stair' not in target.get('offered_actions', ()):
        return _result(False, 'take_stair not offered')
    if target.get('kind') != 'stair':
        return _result(False, 'take_stair target is not a stair')
    direction = target.get('direction')
    if direction not in ('<', '>'):
        return _result(False, 'invalid stair direction')
    if current_level == [Level.DUNGEONS_OF_DOOM, 1] and direction == '<':
        return _result(False, 'cannot exit D1 upstairs')
    if direction == '>' and readiness.get('levitating') is True:
        return _result(False, 'ordinary descent refused while floating')
    if direction == '<' and int(readiness.get('carrying_capacity') or 0) >= 2:
        return _result(False, 'too burdened to climb')
    return _result(True, 'valid take_stair', target)


def validate_decision(agent, packet, response, item_candidates=(), haiku=None):
    try:
        current = current_snapshot_id(agent, haiku)
    except Exception as error:
        return _result(False, 'current binding unavailable: ' + type(error).__name__)
    return validate_response(packet, response, item_candidates, current_snapshot_id=current)


def response_from_plan(plan):
    if not isinstance(plan, list) or len(plan) != 1 or not isinstance(plan[0], dict):
        return None
    row = plan[0]
    if row.get('action') != 'strategic':
        return None
    decision = row.get('_strategy_decision')
    snapshot_id = row.get('_strategy_snapshot_id')
    if not isinstance(decision, dict) or not isinstance(snapshot_id, str):
        return None
    return {'snapshot_id': snapshot_id, 'decision': decision}


def is_strategic_plan(plan):
    return response_from_plan(plan) is not None


def executable(haiku, plan):
    response = response_from_plan(plan)
    if response is None:
        haiku.agent.log('HAIKU strategic handback malformed')
        return []
    check = validate_decision(
        haiku.agent,
        getattr(haiku, '_strategic_packet', None),
        response,
        getattr(haiku, '_strategic_item_candidates', ()),
        haiku=haiku,
    )
    if not check['ok']:
        haiku.agent.log(f'HAIKU strategic handback refused: {check["reason"]}')
        return []
    if response['decision']['action'] == 'continue_bot':
        _receipt(haiku, response, 'no_action', observation_state(haiku.agent),
                 stop_reason='continue_bot',
                 extra={'executor': 'executable', 'issued': 0,
                        'controller_cleanup_recorded': True})
        haiku._strategic_no_action_snapshot = response['snapshot_id']
        haiku.agent.log('HAIKU strategic no action: continue_bot')
        return []
    return [{
        'action': 'strategic',
        '_strategy_decision': response['decision'],
        '_strategy_snapshot_id': response['snapshot_id'],
    }]


def _hostile_positions(agent):
    mask = agent.monster_tracker.monster_mask & ~agent.monster_tracker.peaceful_monster_mask
    return set((int(y), int(x)) for y, x in zip(*mask.nonzero()))


def _movement_stop_reason(agent, target, start_t, start_hp, start_hunger,
                          start_level, start_hostiles):
    if int(agent.blstats.time) - start_t >= 100:
        return 'turn_limit'
    observation = getattr(agent, '_observation', None)
    if observation is not None and any(observation['misc']):
        return 'unexpected_prompt'
    if not getattr(agent.inventory.items, '_inventory_valid', True) or \
            getattr(agent.inventory.items, '_refreshing', False):
        return 'inventory_not_ready'
    current_level = _level_key(agent)
    if current_level != start_level:
        return 'level_changed'
    if int(agent.blstats.hitpoints) < start_hp:
        return 'damage'
    if int(agent.blstats.hunger_state) > start_hunger:
        return 'worse_hunger'
    if _hostile_positions(agent) - start_hostiles:
        return 'new_hostile'
    if not _target_still_public(agent, target):
        return 'target_changed'
    return None


def _write_receipt(agent, record):
    directory = os.environ.get('JF_LOG_DIR')
    if not directory:
        return
    try:
        with open(os.path.join(directory, f'deepseek-strategy-{os.getpid()}.jsonl'), 'a') as stream:
            stream.write(json.dumps(record, default=str) + '\n')
    except OSError:
        agent.log('DEEPSEEK strategy receipt unavailable')


def _receipt(haiku, response, status, before, target=None, stop_reason=None,
             verified='UNKNOWN', extra=None):
    agent = haiku.agent
    meta = getattr(haiku, '_advisor_meta', {}) or {}
    record = {
        'schema': 1,
        't': int(agent.blstats.time),
        'snapshot_id': response.get('snapshot_id'),
        'decision': response.get('decision'),
        'status': status,
        'verified': verified,
        'stop_reason': stop_reason,
        'target': target,
        'before': before,
        'after': observation_state(agent),
        'request_sha256': meta.get('request_sha256'),
        'history_evicted': getattr(haiku, '_advisor_history_evicted', 0),
        'calls': getattr(haiku, 'calls', None),
        'controller_cleanup': {
            'normal_input': not any(agent._observation['misc']) if getattr(agent, '_observation', None) is not None else None,
            'inventory_valid': bool(getattr(agent.inventory.items, '_inventory_valid', True)),
            'inventory_refreshing': bool(getattr(agent.inventory.items, '_refreshing', False)),
        },
        'limits': ('Strategic executor receipt.  MethodTrue/queued command alone is not success; '
                   'UNKNOWN means the public after-observation did not prove the postcondition.'),
    }
    if extra:
        record.update(extra)
    # This receipt contains public observations only. Preserve the actual result,
    # including refusal/UNKNOWN, rather than implying the requested action worked.
    haiku._strategic_last_result = record
    if response.get('decision', {}).get('action') != 'continue_bot':
        haiku._strategic_feedback = {'t': int(agent.blstats.time)}
    append_history_event(_history(agent), {
        't': int(agent.blstats.time), 'kind': 'consultant_action_result',
        'result': record,
    })
    _write_receipt(agent, record)


def _check_motion_binding(agent, haiku, response):
    bound = getattr(haiku, '_deepseek_bound_state', None)
    if bound is not None:
        try:
            if observation_state(agent) != bound:
                return 'first-execution observation binding changed'
        except Exception as error:
            return 'first-execution binding unavailable: ' + type(error).__name__
    bound_snapshot = getattr(haiku, '_deepseek_bound_snapshot_id', None)
    if bound_snapshot is not None:
        try:
            if current_snapshot_id(agent, haiku) != bound_snapshot:
                return 'first-execution public binding changed'
        except Exception as error:
            return 'first-execution public binding unavailable: ' + type(error).__name__
    return None


def _take_stair_precondition_error(agent, target, haiku=None):
    if not isinstance(target, dict) or target.get('kind') != 'stair':
        return 'take_stair target is not a stair'
    level_key = _level_key(agent)
    level_error = _level_key_error(agent, level_key)
    if level_error is not None:
        return level_error
    if list(target.get('level_key') or ()) != list(level_key):
        return 'target is not on the current level'
    position = _raw_hero_position(agent)
    target_position = list(target.get('position_yx') or ())
    if position is None or [int(position[0]), int(position[1])] != target_position:
        return 'hero is not standing on the target stair'
    direction = target.get('direction')
    if direction not in ('<', '>'):
        return 'invalid stair direction'
    if _current_stair_direction(agent, allow_cached=True) != direction:
        return 'raw current terrain is not the offered stair'
    readiness = _public_readiness(agent, haiku)
    if not readiness.get('normal_input'):
        return 'native input is not ordinary'
    if readiness.get('held_or_engulfed'):
        return 'held or engulfed'
    if level_key == [Level.DUNGEONS_OF_DOOM, 1] and direction == '<':
        return 'cannot exit D1 upstairs'
    if direction == '>' and readiness.get('levitating') is True:
        return 'ordinary descent refused while floating'
    if direction == '<' and int(readiness.get('carrying_capacity') or 0) >= 2:
        return 'too burdened to climb'
    if haiku is not None:
        try:
            if not haiku._calm():
                return 'not calm'
        except Exception:
            return 'calm check unavailable'
    return None


def _execute_travel(agent, haiku, response, target, before):
    start_t = int(agent.blstats.time)
    start_hp = int(agent.blstats.hitpoints)
    start_hunger = int(agent.blstats.hunger_state)
    start_level = _level_key(agent)
    start_hostiles = _hostile_positions(agent)
    stop_holder = {'reason': None}
    issued = False

    def stop():
        reason = _movement_stop_reason(agent, target, start_t, start_hp, start_hunger,
                                       start_level, start_hostiles)
        if reason is not None:
            stop_holder['reason'] = reason
            return True
        return False

    try:
        with agent.context_preempt([stop]) as outcome:
            if outcome() is not None:
                stop_holder['reason'] = 'preempt_before_first_command'
            else:
                issued = True
                agent.go_to(int(target['position_yx'][0]), int(target['position_yx'][1]),
                            max_steps=100, callback=stop)
    except AgentChangeStrategy as error:
        stop_holder['reason'] = 'interrupted:' + type(error).__name__
        _receipt(haiku, response, 'interrupted', before, target=target,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'go_to', 'issued': issued,
                        'preempt_outcome': outcome() if 'outcome' in locals() else None})
        raise
    except AgentPanic as error:
        stop_holder['reason'] = 'panic:' + type(error).__name__
        _receipt(haiku, response, 'failed', before, target=target,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'go_to', 'issued': issued,
                        'preempt_outcome': outcome() if 'outcome' in locals() else None})
        raise
    except AssertionError as error:
        stop_holder['reason'] = 'assertion:' + type(error).__name__
        _receipt(haiku, response, 'failed', before, target=target,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'go_to', 'issued': issued,
                        'preempt_outcome': outcome() if 'outcome' in locals() else None})
        raise

    after_pos = [int(agent.blstats.y), int(agent.blstats.x)]
    verified = after_pos == target.get('position_yx') and _level_key(agent) == start_level and \
        _target_still_public(agent, target)
    reason = stop_holder['reason'] or (None if verified else 'arrival_unproved')
    _receipt(haiku, response,
             'arrived_public_observation' if verified else 'UNKNOWN',
             before, target=target, stop_reason=reason,
             verified='arrived' if verified else 'UNKNOWN',
             extra={'executor': 'go_to', 'issued': issued,
                    'preempt_outcome': outcome() if 'outcome' in locals() else None})
    return 1 if issued else 0


def _execute_take_stair(agent, haiku, response, target, before):
    direction = target.get('direction')
    start_level = _level_key(agent)
    start_hp = int(agent.blstats.hitpoints)
    start_hunger = int(agent.blstats.hunger_state)
    start_hostiles = _hostile_positions(agent)
    error = _take_stair_precondition_error(agent, target, haiku)
    if error is not None:
        _receipt(haiku, response, 'refused', before, target=target,
                 stop_reason=error)
        return 0

    stop_holder = {'reason': None}
    issued = False
    precondition_error = None

    def stop():
        observation = getattr(agent, '_observation', None)
        if observation is not None and any(observation['misc']):
            stop_holder['reason'] = 'unexpected_prompt'
            return True
        if int(agent.blstats.hitpoints) < start_hp:
            stop_holder['reason'] = 'damage'
            return True
        if int(agent.blstats.hunger_state) > start_hunger:
            stop_holder['reason'] = 'worse_hunger'
            return True
        if _hostile_positions(agent) - start_hostiles:
            stop_holder['reason'] = 'new_hostile'
            return True
        return False

    try:
        with agent.context_preempt([stop]) as outcome:
            if outcome() is not None:
                stop_holder['reason'] = 'preempt_before_first_command'
            else:
                precondition_error = _take_stair_precondition_error(agent, target, haiku)
                if precondition_error is not None:
                    stop_holder['reason'] = precondition_error
                else:
                    issued = True
                    agent.move(direction)
    except AgentChangeStrategy as error:
        stop_holder['reason'] = 'interrupted:' + type(error).__name__
        _receipt(haiku, response, 'interrupted', before, target=target,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'move', 'direction': direction, 'issued': issued,
                        'preempt_outcome': outcome() if 'outcome' in locals() else None})
        raise
    except AgentPanic as error:
        stop_holder['reason'] = 'panic:' + type(error).__name__
        _receipt(haiku, response, 'failed', before, target=target,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'move', 'direction': direction, 'issued': issued,
                        'preempt_outcome': outcome() if 'outcome' in locals() else None})
        raise
    except AssertionError as error:
        stop_holder['reason'] = 'assertion:' + type(error).__name__
        _receipt(haiku, response, 'failed', before, target=target,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'move', 'direction': direction, 'issued': issued,
                        'preempt_outcome': outcome() if 'outcome' in locals() else None})
        raise

    if precondition_error is not None:
        _receipt(haiku, response, 'refused', before, target=target,
                 stop_reason=precondition_error,
                 extra={'executor': 'move', 'direction': direction, 'issued': 0})
        return 0

    verified = _level_key(agent) != start_level
    reason = stop_holder['reason'] or (None if verified else 'level_transition_unproved')
    _receipt(haiku, response,
             'level_transition_public_observation' if verified else 'UNKNOWN',
             before, target=target, stop_reason=reason,
             verified='level_changed' if verified else 'UNKNOWN',
             extra={'executor': 'move', 'direction': direction, 'issued': issued,
                    'preempt_outcome': outcome() if 'outcome' in locals() else None})
    return 1 if issued else 0


def _execute_forage(agent, haiku, response, before):
    start_t = int(agent.blstats.time)
    start_hp = int(agent.blstats.hitpoints)
    start_hunger = int(agent.blstats.hunger_state)
    start_level = _level_key(agent)
    start_hostiles = _hostile_positions(agent)
    stop_holder = {'reason': None}
    issued = False

    def stop():
        if int(agent.blstats.time) - start_t >= 100:
            stop_holder['reason'] = 'turn_limit'
            return True
        observation = getattr(agent, '_observation', None)
        if observation is not None and any(observation['misc']):
            stop_holder['reason'] = 'unexpected_prompt'
            return True
        if _level_key(agent) != start_level:
            stop_holder['reason'] = 'level_changed'
            return True
        if int(agent.blstats.hitpoints) < start_hp:
            stop_holder['reason'] = 'damage'
            return True
        if int(agent.blstats.hunger_state) > start_hunger:
            stop_holder['reason'] = 'worse_hunger'
            return True
        if _hostile_positions(agent) - start_hostiles:
            stop_holder['reason'] = 'new_hostile'
            return True
        return False

    try:
        with agent.context_preempt([stop]) as outcome:
            if outcome() is not None:
                stop_holder['reason'] = stop_holder['reason'] or 'preempt_before_first_command'
            else:
                issued = True
                agent.exploration.explore1(None).until(agent, stop).run()
    except AgentPanic as error:
        stop_holder['reason'] = 'panic:' + type(error).__name__
        _receipt(haiku, response, 'failed', before,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'explore1.until', 'issued': issued})
        raise
    except AgentChangeStrategy as error:
        stop_holder['reason'] = 'interrupted:' + type(error).__name__
        _receipt(haiku, response, 'interrupted', before,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'explore1.until', 'issued': issued})
        raise
    except AssertionError as error:
        stop_holder['reason'] = 'assertion:' + type(error).__name__
        _receipt(haiku, response, 'failed', before,
                 stop_reason=stop_holder['reason'], verified='UNKNOWN',
                 extra={'executor': 'explore1.until', 'issued': issued})
        raise

    _receipt(haiku, response, 'UNKNOWN', before,
             stop_reason=stop_holder['reason'] or 'bounded_forage_returned',
             verified='UNKNOWN',
             extra={'executor': 'explore1.until', 'issued': issued})
    return 1 if issued else 0


def _execution_guard_error(agent, haiku, action):
    if action == 'continue_bot':
        return None
    readiness = _public_readiness(agent, haiku)
    if not readiness.get('normal_input'):
        return 'native input is not ordinary'
    if readiness.get('held_or_engulfed'):
        return 'held or engulfed'
    try:
        if not haiku._calm():
            return 'not calm'
    except Exception:
        return 'calm check unavailable'
    return None


def execute_decision(agent, haiku, response):
    packet = getattr(haiku, '_strategic_packet', None)
    candidates = getattr(haiku, '_strategic_item_candidates', ())
    check = validate_decision(agent, packet, response, candidates, haiku=haiku)
    before = observation_state(agent)
    if not check['ok']:
        _receipt(haiku, response, 'refused', before, stop_reason=check['reason'])
        agent.log(f'HAIKU strategic execution refused: {check["reason"]}')
        return 0
    action = response['decision'].get('action')
    guard_error = _execution_guard_error(agent, haiku, action)
    if guard_error is not None:
        _receipt(haiku, response, 'refused', before,
                 stop_reason=guard_error)
        agent.log(f'HAIKU strategic execution refused: {guard_error}')
        return 0
    target = check.get('target')
    if action == 'continue_bot':
        if getattr(haiku, '_strategic_no_action_snapshot', None) == response.get('snapshot_id'):
            haiku._strategic_no_action_snapshot = None
            return 0
        _receipt(haiku, response, 'no_action', before,
                 stop_reason='continue_bot')
        return 0

    if action == 'pray':
        offer = _prayer_offer(agent, haiku, candidates)
        if not offer['eligible']:
            _receipt(haiku, response, 'refused', before, stop_reason=offer['reason'])
            return 0
        try:
            agent._pray_reason = 'DeepSeek guarded hunger consultation'
            agent.pray()
            after = observation_state(agent)
            old_h = (before.get('state') or {}).get('hunger')
            new_h = (after.get('state') or {}).get('hunger')
            improved = isinstance(old_h, int) and isinstance(new_h, int) and new_h < old_h
            _receipt(haiku, response, 'prayer_public_hunger_improved' if improved else 'prayer_attempted', before,
                     verified='public_hunger_improved' if improved else 'UNKNOWN',
                     stop_reason='ordinary Agent.pray returned', extra={'executor': 'Agent.pray', 'success_guaranteed': False})
            return 1
        except (AgentChangeStrategy, AgentPanic, AssertionError) as error:
            _receipt(haiku, response, 'interrupted', before, stop_reason=type(error).__name__, verified='UNKNOWN')
            raise

    if action == 'item':
        clean = _clean_item(response['decision'].get('item_action'))
        enriched = haiku.executable([clean]) if clean is not None else []
        if not enriched:
            _receipt(haiku, response, 'preflight_refused', before,
                     stop_reason='item preflight refused')
            return 0
        try:
            did = haiku.execute(enriched)
            _receipt(haiku, response, 'UNKNOWN', before,
                     target={'item_action': clean},
                     stop_reason='item executor returned',
                     verified='UNKNOWN',
                     extra={'executor': 'HaikuItems.execute',
                            'executor_actions': did})
            return int(did) if isinstance(did, int) else (1 if did else 0)
        except AgentChangeStrategy as error:
            _receipt(haiku, response, 'interrupted', before,
                     target={'item_action': clean},
                     stop_reason='interrupted:' + type(error).__name__,
                     verified='UNKNOWN')
            raise
        except (AgentPanic, AssertionError) as error:
            _receipt(haiku, response, 'failed', before,
                     target={'item_action': clean},
                     stop_reason=type(error).__name__,
                     verified='UNKNOWN')
            return 0

    binding_error = _check_motion_binding(agent, haiku, response)
    if binding_error is not None:
        _receipt(haiku, response, 'refused', before, target=target,
                 stop_reason=binding_error)
        return 0
    haiku._deepseek_bound_state = None
    haiku._deepseek_bound_snapshot_id = None

    if action == 'travel':
        return _execute_travel(agent, haiku, response, target, before)
    if action == 'take_stair':
        return _execute_take_stair(agent, haiku, response, target, before)
    if action == 'forage':
        return _execute_forage(agent, haiku, response, before)
    _receipt(haiku, response, 'refused', before, target=target,
             stop_reason='unsupported strategic action')
    return 0
