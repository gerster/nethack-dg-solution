"""Explicit optional fountain preparation; native guards and one DIP executor.

NetHack3.6.7 fountain.c:370-434,56-80. No combat/puzzle advice or new risk
threshold. Travel/investigation and an exact underfoot dip are separate choices.
"""
import hashlib
import json
from . import jf_config, utils
from .character import Character
from .glyph import G
from .level import Level
from .strategy import Strategy
from .calm_ownership import recovery_ready
from .known_item_actions import references
from .item.references import ItemReference

RULES = '''Fountain sword preparation (NetHack3.6.7 fountain.c:370-434,56-80):
A single ordinary long sword at XL5+ has a conditional 1/6 Excalibur check;
lawful success blesses, repairs and rustproofs it and removes the fountain.
An existing Excalibur elsewhere prevents this grant; global availability is
UNKNOWN unless publicly established. Native admission is not a recommendation.
After a failed grant, water damage can short-circuit further effects. Otherwise
rnd(30) includes cursing, water demon, nymph, snakes and other outcomes. These
are conditional outcomes, not unconditional 1/30 probabilities for every dip.
A released water demon can grant a wish or remain dangerous; neither is promised.
Compare weapon benefit with public HP/armor, food, prayer history and usable
resources. Unknown potions/charges do not guarantee escape. A prior prayer is
not proof of safety. Each selected dip is ONE attempt, never permission to repeat.
Approaching/investigating a fountain performs no dip and guarantees no fountain,
artifact or survival benefit. Continue does not authorize fountain preparation.
'''


def owns(logic):
    return (jf_config.DECISION1_CALM_FOUNTAIN and jf_config.DECISION1_CALM_POLICY
            and logic.__dict__.get('_calm_policy') is not None)


def continuing_seek(logic, target):
    trip = logic.__dict__.get('_shared_fountain_trip')
    return (owns(logic) and trip is not None and trip['target'] == tuple(target)
            and trip['departed'])


def selected(logic, choice):
    # A different explicit objective releases the preparation trip. A bounded
    # continuation of the SAME trip is not another legacy departure attempt.
    if not choice.startswith('fountain_seek_'):
        logic.__dict__.pop('_shared_fountain_trip', None)


def _binding(a):
    b = a.blstats
    value = [list(map(int, a.current_level().key())), int(b.y), int(b.x),
             int(a.step_count), int(b.time), int(b.hitpoints), int(b.hunger_state),
             [(ref, i.text, int(i.count)) for ref, i in references(a).items()]]
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def options(logic):
    a = logic.agent
    if (not owns(logic) or not recovery_ready(a)
            or not logic._calm_policy.boundary_ready() or not logic._safe_to_dip()
            or a.character.alignment != Character.LAWFUL
            or a.blstats.experience_level < 5):
        return []
    lv = a.current_level()
    if (lv.dungeon_number == Level.SOKOBAN or
            (lv.dungeon_number == Level.GNOMISH_MINES and
             (logic.minetown_level is None or lv.key() == logic.minetown_level))):
        return []
    swords = logic._excalibur_swords()
    if not swords:
        return []
    binding = _binding(a)
    out = []
    dis = a.bfs()
    for y, x in zip(*utils.isin(lv.objects, G.FOUNTAIN).nonzero()):
        y, x = int(y), int(x)
        if dis[y, x] < 0:
            continue
        base = dict(binding=binding, level=list(map(int, lv.key())), target=[y, x])
        if (int(a.blstats.y), int(a.blstats.x)) != (y, x):
            out.append(dict(base, kind='approach', distance=int(dis[y, x]),
                            effect='Bounded approach to this observed fountain, no dip. Reconsider at arrival.'))
            continue
        from .haiku_items import HaikuItems
        refs = references(a)
        for ref, item in refs.items():
            if item.count != 1 or not any(item is i for i in swords):
                continue
            if '.' in ref and (ref.count('.') != 1 or
                    not HaikuItems._stash_bag_safe(refs[ref.split('.')[0]])):
                continue
            bound = ItemReference.capture(ref, item)
            if logic.dip_for_excalibur(_shared=True, _target_item=bound,
                                       _fountain=(y, x)).check_condition():
                out.append(dict(base, kind='dip', ref=ref, text=item.text,
                                effect='ONE exact sword dip into the fountain underfoot. Risk and benefit are uncertain; not a repeat authorization.'))
    # Preserve all existing known cross-floor seek destinations and Oracle
    # investigation, with native path/trip/admission checks for each target.
    targets = {key for key, level in a.levels.items()
               if key[0] == Level.DUNGEONS_OF_DOOM and key != lv.key()
               and utils.isin(level.objects, G.FOUNTAIN).any()}
    if logic.oracle_level is not None:
        targets.add(logic.oracle_level)
    for target in sorted(targets):
        strategy = logic.excal_seek(_shared=True, _approach_only=True, _target_level=target)
        if strategy.check_condition():
            out.append(dict(binding=binding, kind='seek', level=list(map(int, lv.key())),
                            destination=list(map(int, target)),
                            effect='Bounded native trip/investigation toward this known fountain level. No dip; availability at arrival remains uncertain.'))
    return out


@Strategy.wrap
def execute(logic, spec):
    if spec not in options(logic):
        yield False
    yield True
    if spec not in options(logic):
        return
    a = logic.agent
    start, before = int(a.step_count), int(a.blstats.time)
    origin = tuple(a.current_level().key())
    before_position = (int(a.blstats.y), int(a.blstats.x))
    issued = False
    try:
        if spec['kind'] == 'dip':
            bound = ItemReference.capture(spec['ref'], references(a)[spec['ref']])
            prior = getattr(a, '_haiku_item_transaction', False)
            a._haiku_item_transaction = True
            try:
                issued = bool(logic.dip_for_excalibur(_shared=True, _target_item=bound,
                              _fountain=tuple(spec['target'])).run())
            finally:
                a._haiku_item_transaction = prior
        else:
            @Strategy.wrap
            def work():
                yield True
                if spec['kind'] == 'seek':
                    target = tuple(spec['destination'])
                    trip = logic.__dict__.get('_shared_fountain_trip')
                    if trip is None or trip['target'] != target:
                        logic._shared_fountain_trip = dict(target=target, departed=False)
                    logic.excal_seek(_shared=True, _approach_only=True,
                                     _target_level=target).run()
                else:
                    a.go_to(*spec['target'])
            stop = lambda: (a.step_count - start >= 12 or
                            tuple(a.current_level().key()) != origin or
                            not logic._calm_policy.boundary_ready() or
                            (jf_config.DECISION1_FOOD_DISCOVERY and
                             logic._calm_policy.pending_food_discovery()))
            work().until(a, stop).run()
    finally:
        if (spec['kind'] == 'seek' and tuple(a.current_level().key()) == origin
                and (int(a.blstats.y), int(a.blstats.x)) == before_position):
            logic.__dict__.pop('_shared_fountain_trip', None)
        a.log('CALM_FOUNTAIN receipt '+json.dumps(dict(kind=spec['kind'],
              before_turn=before, after_turn=int(a.blstats.time),
              native_inputs=int(a.step_count)-start, dip_returned=issued,
              level=list(map(int, a.current_level().key())),
              position=[int(a.blstats.y), int(a.blstats.x)], message=a.message,
              limits='Native command return/observations only; no artifact, usefulness or prize claim.'), sort_keys=True))


def candidates(logic):
    out = []
    for spec in options(logic):
        suffix = (spec['ref'].replace('.', '_') if spec['kind'] == 'dip' else
                  '_'.join(map(str, spec.get('target', spec.get('destination')))))
        out.append(('fountain_'+spec['kind']+'_'+suffix,
                    json.dumps(spec, sort_keys=True), execute(logic, spec)))
    return out
