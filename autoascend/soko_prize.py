"""Public-evidence Sokoban reward pickup receipts, independent of item text changes.

NetHack 3.6.7 dat/sokoban.des:529-536 puts one holding bag or reflection
amulet on the burned Elbereth square. pickup.c:1595 adds the picked object
to inventory. A rename, identification or equipping change is not a pickup.
"""
import json
import re
from collections import Counter
import nle.nethack as nh


def observe(agent, observation):
    """Keep the burned inscription across LOOK/MORE pages, before parsing loses it."""
    raw = observation['blstats']
    if (int(raw[nh.NLE_BL_DNUM]), int(raw[nh.NLE_BL_DLEVEL])) != (4, 1):
        return
    position = (int(raw[nh.NLE_BL_Y]), int(raw[nh.NLE_BL_X]))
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


def arm(agent, items, counts):
    """Record a selected ground reward before PICKUP, including interrupted commands."""
    agent.__dict__.pop('_soko_prize_pending', None)
    if agent.current_level().key() != (4, 1) or getattr(agent, '_soko_prize_logged', False):
        return
    bl = agent.blstats
    tag = agent.global_logic.__dict__.get('_bh_tags', {}).get((4, 1))
    here = (int(bl.x), int(bl.y) + 1)
    official = agent.global_logic.__dict__.get('_soko_official', {}).get((4, 1))
    known = (int(bl.y), int(bl.x)) in official[5] if official else \
        here in agent._SOKO_PRIZE_SQUARES.get(tag, [])
    marked = (int(bl.y), int(bl.x)) in getattr(agent, '_soko_reward_marks', ())
    if not known or not marked:
        if known and getattr(agent, '_soko_receipt_missing_mark', None) != here:
            agent._soko_receipt_missing_mark = here
            agent.log(f'SOKO PRIZE receipt withheld: reward-square engraving not observed at {here}')
        return
    candidates = []
    for item, count in zip(items, counts):
        if count <= 0 or len(item.glyphs) != 1:
            continue
        names = {o.name for o in item.objs}
        kind = 'amulet of reflection' if item.category == nh.AMULET_CLASS and 'amulet of reflection' in names else \
               'bag of holding' if item.category == nh.TOOL_CLASS and 'bag of holding' in names else None
        if kind:
            candidates.append(dict(glyph=int(item.glyphs[0]), kind=kind, text=item.text))
    # More than one possible reward on the square needs explicit disambiguation.
    if len(candidates) != 1:
        return
    agent._soko_prize_pending = dict(candidates[0], before=inventory_counts(agent.last_observation),
                                    position=[int(bl.y), int(bl.x)], t=int(bl.time),
                                    level=[4, 1], provenance='selected ground item on mapped burned-Elbereth reward square')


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
    glyph = pending['glyph']
    if counts[glyph] <= pending['before'][glyph]:
        return
    evidence = {k: v for k, v in pending.items() if k != 'before'}
    evidence.update(t=int(raw[nh.NLE_BL_TIME]), before=pending['before'][glyph], after=counts[glyph])
    agent._soko_prize_logged = True
    agent._soko_prize_evidence = evidence
    agent.__dict__.pop('_soko_prize_pending', None)
    agent.log('SOKO PRIZE verified: ' + json.dumps(evidence, sort_keys=True))
