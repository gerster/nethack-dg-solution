"""Shared bounded local exploration; no training destination or combat policy."""
import json
from .strategy import Strategy
from .level import Level
from . import jf_config

@Strategy.wrap
def local_exploration(logic):
    a = logic.agent
    if (a.current_level().dungeon_number == Level.SOKOBAN
            or not logic._calm_policy.boundary_ready()):
        yield False
    selected_exploration = None
    if jf_config.DECISION1_STRATEGIC_PROGRESSION:
        selected_exploration = a.exploration.explore1(gather_items=False)
        if not selected_exploration.check_condition():
            level = a.current_level()
            if (not jf_config.DECISION1_STRATEGIC_EXTENDED_SEARCH
                    or level.dungeon_number != Level.DUNGEONS_OF_DOOM
                    or level.get_stairs(down=True)):
                yield False
                return
            # Keep a model-selectable route to more search stances after
            # initial targets run out. SEARCH can reveal adjacent terrain
            # (NetHack 3.6.7 detect.c:1723-1747).
            selected_exploration = a.exploration.explore1(
                search_prio_limit=None, gather_items=False)
            if not selected_exploration.check_condition():
                yield False
                return
    yield True
    # Keep the current floor owned during selector cadence gaps as well as
    # during this bounded call. Explicit release restores legacy routing.
    from .calm_milestones import seeking
    route_search = seeking(logic) and not jf_config.DECISION1_STRATEGIC_PROGRESSION
    if route_search:
        logic._shared_navigation_owner().floor_objective = None
    else:
        logic._shared_navigation_owner()._own_floor()
    if route_search and jf_config.DECISION1_SOKO_BUDGET_ADMISSION:
        # Start at the unchanged XP/overshoot gate after explicit admission;
        # direct route continuations must use the same finite clock as tours.
        logic._soko_search_budget_start()
    start = a.step_count
    origin = tuple(a.current_level().key())
    before = int(a.blstats.time)
    # Strategy.until uses Agent.preempt and therefore checks between native
    # operations; it never injects an input into an open atomic command.
    stop = lambda: (a.step_count - start >= 12 or
                    tuple(a.current_level().key()) != origin or
                    not logic._calm_policy.boundary_ready() or
                    (jf_config.DECISION1_FOOD_DISCOVERY and
                     logic._calm_policy.pending_food_discovery()))
    if (route_search and jf_config.SOKO_NAV_UNKNOWN_OVERSHOT
            and logic.go_to_sokoban().check_condition()):
        # A selected native search continues its admitted route rather than
        # first running the generic tour's exploration/altar/fountain work.
        # Route legality, XP, recovery and outer emergency guards still apply.
        strategy = logic.go_to_sokoban().repeat()
    else:
        strategy = (selected_exploration if selected_exploration is not None else
                    logic.tour_strategy() if route_search else
                    Strategy(lambda: a.exploration.explore1(
                        gather_items=not jf_config.DECISION1_STRATEGIC_PROGRESSION).strategy()))
    strategy.until(a, stop).run()
    a.log('CALM_PROGRESSION receipt '+json.dumps(dict(
        kind='bounded_sokoban_search' if route_search else 'bounded_local_exploration', before_turn=before,
        after_turn=int(a.blstats.time), native_inputs=a.step_count-start,
        origin=list(map(int,origin)), after_level=list(map(int,a.current_level().key())),
        limits='Native command boundaries can complete multi-input operations; no food or exploration-success claim.'),sort_keys=True))
