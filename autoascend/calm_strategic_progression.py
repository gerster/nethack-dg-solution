"""Public strategy context and operation receipts, never a Python goal ranker.

Route facts: NetHack3.6.7 dat/dungeon.def:22-24 and cached Sokoban.txt:109-111.
V2 reuses native exploration and exact stair skills. The model selects which;
this module does not infer food, destinations or a preferred experience level.
"""
import json
from .strategy import Strategy
from .level import Level

RULES = '''STRATEGIC PROGRESSION V2: You own calm exploration and floor changes.
continue_milestone means bounded exploration of the CURRENT floor only, even
when the historical Python milestone says FIND_SOKOBAN. It does not execute a
training tour or automatically choose stairs. Select an offered staircase to
travel. Choose preparation/food work when useful and reconsider after its actual
receipt. Compare food income, current preparation, observed routes and progress
against the Sokoban-prize objective. No fixed XP rule chooses for you. A known
Oracle level constrains entrance location by public game mechanics; an unknown
stair destination is still unknown. Arrival does not prove food, safety or prize.
Fixed route mechanics: on the main dungeon, the Oracle appears at depth5-9.
The Sokoban entrance is an UP staircase one floor below the Oracle, at depth6-10;
further descent is not required to find this entrance. Going beyond that range
can still find resources but is not evidence of Sokoban progress. Unknown
stair destinations remain unknown; distinguish main-dungeon depth from other
branches' level numbers. Choose routes from the public stair graph, not invented
coordinates. Legacy milestone is diagnostic context, not an order. Native emergency/combat
and Sokoban puzzle execution stay outside this strategic authority. Native inventory work is an explicit separate delegation choice; exploration
does not invoke gather. Full inventory migration inside that named delegation
is not claimed. A receipt with no input, displacement or useful change is not
success. Reconsider repeated searches and travel without useful public progress.
When initial exploration declines, additional local searching is a separate
choice, not proof that travel is required. Search-current-area stays on this
square for up to five search turns, subject to native interruptions. Searching
consumes time and food; hidden features or useful encounters are not guaranteed.
Compare its actual receipts and resources against travel and preparation; there
is no Python-selected training duration or experience target.'''


def context(logic):
    a = logic.agent
    levels = []
    for key, lv in sorted(a.levels.items()):
        stairs = []
        for position, destination in sorted(lv.get_stairs(all=True).items()):
            stairs.append(dict(position=list(map(int, position)),
                               destination=(list(map(int, destination[0]))
                                            if destination is not None else None)))
        levels.append(dict(level=list(map(int, key)), stairs=stairs))
    oracle = logic.oracle_level
    return dict(schema='decision1_strategic_progression_v2',
                historical_milestone_is_not_strategy=True,
                known_oracle=(list(map(int, oracle)) if oracle is not None else None),
                observed_levels=levels[:32], observed_levels_truncated=len(levels)>32,
                last_operation=getattr(logic, '_strategic_progression_receipt', None),
                authority='Decision1 chooses current-floor work or observed staircase; Python binds and executes. No tour, XP gate or implicit floor choice inside continue.',
                limits='Observed graph only; no hidden stairs, future food or native diagnostic state.')


def record(logic, before, result):
    a = logic.agent
    after = dict(turn=int(a.blstats.time), step=int(a.step_count),
                 level=list(map(int, a.current_level().key())))
    receipt = dict(schema='decision1_strategic_operation_v2',
                   choice=result['choice'], objective=result.get('selected_objective'),
                   before=before, after=after, status=result['status'],
                   native_inputs=after['step']-before['step'],
                   elapsed_turns=after['turn']-before['turn'],
                   level_changed=before['level']!=after['level'],
                   limits='Observed execution only; no inferred food, preparation, safety or prize benefit.')
    logic._strategic_progression_receipt = receipt
    a.log('DECISION1_STRATEGIC receipt '+json.dumps(receipt,sort_keys=True))


@Strategy.wrap
def inventory_work(logic):
    a = logic.agent
    if not logic._calm_policy.boundary_ready():
        yield False
    skill = a.inventory.gather_items()
    if not skill.check_condition():
        yield False
    yield True
    start = a.step_count
    origin = tuple(a.current_level().key())
    skill.until(a, lambda: a.step_count-start >= 12 or
                tuple(a.current_level().key()) != origin or
                not logic._calm_policy.boundary_ready()).run()


@Strategy.wrap
def search_current_area(logic):
    a = logic.agent
    if a.current_level().dungeon_number == Level.SOKOBAN or not logic._calm_policy.boundary_ready():
        yield False
        return
    yield True
    # The model chose SEARCH, not a learned door route or automatic food trip.
    # Retain Agent.search's atomic native protocol and outer emergency callbacks.
    # NetHack3.6.7 detect.c:1696-1786; no success/encounter guarantee.
    a.search(max_count=5, strategic_owned=True)


def candidates(logic):
    return [('strategic_search_current_area',
             'Stay on the current square and search for up to five turns, then reconsider. This spends time and food and can be interrupted; it does not guarantee hidden features, encounters, experience, healing or food. No stair travel, inventory experiment, fixed training target or legacy route is delegated.',
             search_current_area(logic)),
            ('strategic_native_inventory_work',
             'Explicitly delegate one bounded native inventory-work segment. This legacy skill can collect items, equip gear or test an unknown wand, and may trigger a prebound native wish. It is not pure observation or exploration. Compare exact food/equipment actions and stronger expert referral first. Full migration of its internal choices is pending; native hazards and command guards remain.',
             inventory_work(logic))]
