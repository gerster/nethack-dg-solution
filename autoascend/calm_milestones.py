"""Explicit strategic goal selection; native routing and puzzle control remain native."""
import json
from .strategy import Strategy
from .level import Level
from . import jf_config


def seeking(logic):
    from .global_logic import Milestone
    return bool(getattr(logic,'_shared_soko_search',False)
                and logic.milestone==Milestone.FIND_SOKOBAN)


def pending_inventory(logic):
    advisor=logic.__dict__.get('_item_id_advisor')
    return bool(advisor is not None and (advisor.handoff.pending_decision
                or advisor.planning_memory.plan is not None))


def finish_changed_search(logic):
    """End this explicit route before native tour dispatches another milestone."""
    if getattr(logic,'_shared_soko_search',False) and not seeking(logic):
        logic._shared_soko_search=False
        return True
    return False


@Strategy.wrap
def seek_sokoban(logic):
    from .global_logic import Milestone
    if (not jf_config.DECISION1_CALM_POLICY
            or not jf_config.DECISION1_CALM_NAVIGATION
            or not jf_config.DECISION1_LOCAL_CONTINUATION
            or not jf_config.DECISION1_SOKO_SEARCH_GOAL
            or pending_inventory(logic)
            or not logic._calm_policy.ready()
            or logic.milestone!=Milestone.BE_ON_FIRST_LEVEL
            or logic.agent.current_level().dungeon_number!=Level.DUNGEONS_OF_DOOM):
        yield False
    yield True
    before=logic.milestone.name
    nav=logic._shared_navigation_owner()
    nav.goal=None
    nav.floor_objective=None
    logic.milestone=Milestone.FIND_SOKOBAN
    logic._shared_soko_search=True
    logic._shared_soko_budget_started=False
    logic._shared_soko_budget_wait_logged=False
    logic._milestone_since.pop(Milestone.FIND_SOKOBAN,None)
    logic._stall_anchor=None
    logic.agent.log('CALM_MILESTONE receipt '+json.dumps(dict(
        before=before,after=logic.milestone.name,status='objective_set_not_entered',
        turn=int(logic.agent.blstats.time),native_inputs=0,
        limits='Native search budget, route legality, emergency and puzzle control remain authoritative. No entrance, solved level or prize claimed.'),sort_keys=True))


def candidates(logic):
    return [('progression_seek_sokoban',
        'Make finding the Sokoban entrance the primary strategic objective instead of continuing experience training. This releases the current-floor lease and selects the existing native entrance-search route. It does not grant safe passage, food or a prize, and can encounter stronger monsters. Compare current preparation and resources. Continue then advances that route in bounded segments; native search limits and all emergency/command guards still apply. No combat or puzzle choices.',
        seek_sokoban(logic))]
