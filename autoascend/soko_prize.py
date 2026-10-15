"""Public-evidence Sokoban reward pickup receipts, independent of command paths.

NetHack 3.6.7 dat/sokoban.des:529-536 puts one holding bag or reflection
amulet on the burned Elbereth square. pickup.c:1595 adds the picked object
to inventory. A rename, identification or equipping change is not a pickup. Every native
update is observed, so autopickup and pickup-to-inspect use the same receipt.
"""
import json
import re
from collections import Counter
import nle.nethack as nh


def mapped_reward_square(agent, position=None):
    if getattr(agent, 'blstats', None) is None:
        return False
    if agent.current_level().key() != (4, 1):
        return False
    bl = agent.blstats
    y, x = position if position is not None else (int(bl.y), int(bl.x))
    official = agent.global_logic.__dict__.get('_soko_official', {}).get((4, 1))
    if official:
        return (y, x) in official[5]
    tag = agent.global_logic.__dict__.get('_bh_tags', {}).get((4, 1))
    return (x, y + 1) in agent._SOKO_PRIZE_SQUARES.get(tag, [])


def observe(agent, observation):
    """Keep the burned inscription across LOOK/MORE pages, before parsing loses it."""
    raw = observation['blstats']
    if (int(raw[nh.NLE_BL_DNUM]), int(raw[nh.NLE_BL_DLEVEL])) != (4, 1):
        agent.__dict__.pop('_soko_previous_inventory', None)
        agent.__dict__.pop('_soko_prize_pending', None)
        return
    position = (int(raw[nh.NLE_BL_Y]), int(raw[nh.NLE_BL_X]))
    counts = inventory_counts(observation)
    previous = getattr(agent, '_soko_previous_inventory', None)
    agent._soko_previous_inventory = counts
    # Autopickup and pickup-to-look can happen before Inventory.pickup is called.
    # A native quantity increase, unlike an inventory text change, is acquisition.
    if previous is not None and not getattr(agent, '_soko_prize_pending', None) and \
            not getattr(agent, '_soko_prize_logged', False) and mapped_reward_square(agent, position) and \
            any(counts[glyph] > previous[glyph] for glyph in counts):
        agent._soko_prize_pending = dict(before=previous, position=list(position),
            t=int(raw[nh.NLE_BL_TIME]), level=[4, 1], mode='acquisition',
            provenance='native inventory quantity increase on mapped burned-Elbereth reward square')
    text = (agent.message or '') + '\n' + '\n'.join(agent.popup)
    kind = agent.__dict__.setdefault('_soko_engraving_kind', {})
    if 'Some text has been burned' in text:
        kind[position] = 'burned'
    elif 'Something is ' in text:
        kind[position] = 'burned' if 'burned' in text else 'other'
    if kind.get(position) == 'burned' and re.search(r'You read: "Elbereth"', text):
        marks = agent.__dict__.setdefault('_soko_reward_marks', set())
        if position not in marks:
            marks.add(position)
            agent.log(f'SOKO reward mark observed: burned Elbereth at {position}')


def inventory_counts(observation):
    counts = Counter()
    seen_letters = set()
    for glyph, letter, text in zip(observation['inv_glyphs'], observation['inv_letters'], observation['inv_strs']):
        if not letter or int(letter) in seen_letters:
            continue
        seen_letters.add(int(letter))
        text = bytes(text).split(b'\0')[0].decode(errors='replace')
        quantity = re.match(r'^(\d+) ', text)
        counts[int(glyph)] += int(quantity[1]) if quantity else 1
    return counts


def confirm(agent, observation):
    pending = getattr(agent, '_soko_prize_pending', None)
    if not pending or getattr(agent, '_soko_prize_logged', False):
        return
    raw = observation['blstats']
    if (int(raw[nh.NLE_BL_DNUM]), int(raw[nh.NLE_BL_DLEVEL])) != (4, 1) or \
            [int(raw[nh.NLE_BL_Y]), int(raw[nh.NLE_BL_X])] != pending['position']:
        agent.__dict__.pop('_soko_prize_pending', None)
        return
    counts = inventory_counts(observation)
    if pending.get('mode') == 'acquisition':
        position = tuple(pending['position'])
        if position not in getattr(agent, '_soko_reward_marks', ()):
            return
        candidates = {}
        for glyph, letter, category, text in zip(observation['inv_glyphs'], observation['inv_letters'],
                                                observation['inv_oclasses'], observation['inv_strs']):
            glyph = int(glyph)
            if not letter or counts[glyph] <= pending['before'][glyph]:
                continue
            text = bytes(text).split(b'\0')[0].decode(errors='replace')
            kind = 'amulet of reflection' if category == nh.AMULET_CLASS and 'amulet' in text and \
                ('amulet of ' not in text and 'amulet versus ' not in text or 'amulet of reflection' in text) else \
                'bag of holding' if category == nh.TOOL_CLASS and 'bag' in text and \
                ('bag of ' not in text or 'bag of holding' in text) else None
            if kind:
                candidates[glyph] = dict(glyph=glyph, kind=kind, text=text)
        if len(candidates) != 1:
            return
        pending.update(next(iter(candidates.values())))
    glyph = pending['glyph']
    if counts[glyph] <= pending['before'][glyph]:
        return
    evidence = {k: v for k, v in pending.items() if k != 'before'}
    evidence.update(t=int(raw[nh.NLE_BL_TIME]), before=pending['before'][glyph], after=counts[glyph])
    agent._soko_prize_logged = True
    agent._soko_prize_evidence = evidence
    agent.__dict__.pop('_soko_prize_pending', None)
    agent.log('SOKO PRIZE verified: ' + json.dumps(evidence, sort_keys=True))
