"""Declarative master arbitration table (`GLOBAL_RULES`) for `GlobalLogic.global_strategy()`.

Ordered **highest-priority first** (top-to-bottom):
  - Layer 00 (`branch_observer`) runs first and can preempt everything below it.
  - Layer 34 (`pre_tour_tasks`) runs just above the base plan (`current_strategy().repeat()`).
  - Rules inside the same `RuleLayer` are peers evaluated left-to-right (first match runs
    without peer interruption; higher layers can still preempt mid-execution).

`ORDERING_INVARIANTS` encodes explicit safety & combat priority requirements verified by
`tests/test_rule_table.py`. Existing priority inversions surfaced by our conflict audits
are explicitly listed in `KNOWN_INVERSIONS` during Pass C1 (100% bit-exact parity) and
will be eliminated cleanly one by one in Pass C2.
"""
from __future__ import annotations

import os

from .. import castle_power, jf_config
from ..combat.soko_lightning_retreat import retreat_from_lightning
from ..glyph import Hunger
from ..item_economy import (
    altar_buc_enabled as _econ_altar_en,
    current_mode as _econ_cur_mode,
    global_altar_hook_enabled as _econ_global_altar_en,
    global_read_scrolls_enabled as _econ_global_read_en,
    shop_buy_enabled as _econ_buy_en,
    use_fast_cadence as _econ_fast_cadence,
)
from ..level import Level
from ..milestone import Milestone
from ..strategy import Strategy
from .engine import OrderingInvariant, Rule, RuleLayer, RuleTable, Tier


def _branch_observer_factory(logic):
    obs = getattr(logic.agent, '_local_branch_observer', None)
    return Strategy(obs) if obs is not None else None


def _route_observer_factory(logic):
    obs = getattr(logic.agent, '_local_route_observer', None)
    return Strategy(obs) if obs is not None else None


def _read_unknown_scrolls_factory(logic):
    every_n = 25 if _econ_fast_cadence() else 50
    return (
        logic.read_unknown_scrolls()
        .condition(lambda: logic.dive.diving or _econ_global_read_en(logic.agent))
        .every(every_n)
    )


def _identify_items_on_altar_factory(logic):
    if not _econ_global_altar_en():
        return None
    every_n = 50 if _econ_cur_mode() == 'v2' else 20
    return (
        logic.identify_items_on_altar()
        .condition(
            lambda: _econ_altar_en(logic.agent)
            and bool(logic.agent.current_level().altars)
            and not logic.agent.hostile_near()
        )
        .every(every_n)
    )


def _inspect_shop_prices_factory(logic):
    return logic.agent.inventory.inspect_shop_prices().every(1 if _econ_fast_cadence() else 3)


def _excal_seek_factory(logic):
    every_n = 15 if (jf_config.MINES_ROUTE_MODE != 'main_plus_rescue') else 50
    return logic.excal_seek().every(every_n)


GLOBAL_RULES = RuleTable([
    # =========================================================================
    # TIER 0: OBSERVER (test / branch-telemetry harness)
    # =========================================================================
    RuleLayer(
        name='branch_observer',
        tier=Tier.OBSERVER,
        rules=(
            Rule(
                name='branch_observer',
                tier=Tier.OBSERVER,
                factory=_branch_observer_factory,
                tags=frozenset({'observer'}),
                summary='Optional local branch observer hook',
            ),
        ),
    ),

    # =========================================================================
    # TIER 10: CRITICAL SURVIVAL (deadly status, healing, prayers, ray cover, escapes)
    # =========================================================================
    RuleLayer(
        name='critical_survival',
        tier=Tier.CRITICAL_SURVIVAL,
        rules=(
            Rule(
                name='unihorn_deadly',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.unihorn(deadly_only=True),
                tags=frozenset({'survival', 'status'}),
                summary='Apply non-cursed unicorn horn for deadly illness (FOODPOIS/TERMILL) before spending prayer',
            ),
            Rule(
                name='critical_healing',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.critical_healing(),
                tags=frozenset({'survival', 'healing'}),
                summary='Quaff emergency healing potion at critical HP',
            ),
            Rule(
                name='emergency_critical',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.emergency_strategy(critical_only=True),
                tags=frozenset({'survival', 'prayer', 'healing', 'escape', 'status'}),
                summary='Handle deadly status, critical-HP prayer, and critical last-resort escapes',
            ),
        ),
    ),
    RuleLayer(
        name='lightning_retreat',
        tier=Tier.CRITICAL_SURVIVAL,
        rules=(
            Rule(
                name='retreat_from_lightning',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: retreat_from_lightning(logic.agent),
                tags=frozenset({'survival', 'combat', 'retreat'}),
                summary='Step off active lightning/ray zap line into cover before non-deadly status maintenance',
            ),
        ),
    ),
    RuleLayer(
        name='status_and_general_emergency',
        tier=Tier.CRITICAL_SURVIVAL,
        rules=(
            Rule(
                name='blind_combat_escape',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.blind_combat_escape(),
                tags=frozenset({'survival', 'status', 'escape'}),
                summary='Escape losing blind combat before taking unseen hits',
            ),
            Rule(
                name='unihorn',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.unihorn(deadly_only=False),
                tags=frozenset({'survival', 'status'}),
                summary='Apply unicorn horn for non-deadly ailments (blind, conf, stun, hallu)',
            ),
            Rule(
                name='emergency_strategy',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.emergency_strategy(critical_only=False),
                tags=frozenset({'survival', 'prayer', 'healing', 'escape'}),
                summary='Handle hunger prayers, early escape, <1/3 heal potions, weld prayer, PF rescue',
            ),
            Rule(
                name='unseen_threat',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.unseen_threat(),
                tags=frozenset({'survival', 'combat', 'elbereth'}),
                summary='React to invisible or unseen attackers',
            ),
            Rule(
                name='naked_combat_recovery',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.naked_combat_recovery(),
                tags=frozenset({'survival', 'equipment', 'combat'}),
                summary='Re-wield or re-equip after lycanthropy / weapon-disarm / armor removal',
            ),
            Rule(
                name='conflict_ring_off',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.conflict_ring_off(),
                tags=frozenset({'survival', 'equipment'}),
                summary='Remove ring of conflict near peacefuls/shopkeepers',
            ),
            Rule(
                name='combat_items',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.combat_items(),
                tags=frozenset({'survival', 'combat', 'equipment'}),
                summary='Use emergency combat items (potions/scrolls/wands)',
            ),
            Rule(
                name='feye_blocker',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.feye_blocker(),
                tags=frozenset({'survival', 'combat', 'feye'}),
                summary='Safely clear passive floating-eye blockers at range without melee gaze',
            ),
        ),
    ),
    RuleLayer(
        name='engulfed',
        tier=Tier.CRITICAL_SURVIVAL,
        rules=(
            Rule(
                name='engulfed_fight',
                tier=Tier.CRITICAL_SURVIVAL,
                factory=lambda logic: logic.agent.engulfed_fight(),
                tags=frozenset({'survival', 'combat'}),
                summary='Attack immediately when swallowed/engulfed by a monster',
            ),
        ),
    ),

    # =========================================================================
    # TIER 20: IMMEDIATE ATOMIC TRANSACTIONS
    # =========================================================================
    RuleLayer(
        name='meal_equipment',
        tier=Tier.IMMEDIATE_ACTION,
        rules=(
            Rule(
                name='meal_equipment',
                tier=Tier.IMMEDIATE_ACTION,
                factory=lambda logic: logic.agent.inventory.meal_equipment.strategy().repeat(),
                tags=frozenset({'equipment', 'food'}),
                summary='Complete in-progress ring/amulet meal equipment transaction',
            ),
        ),
    ),
    RuleLayer(
        name='castle_crossing',
        tier=Tier.IMMEDIATE_ACTION,
        rules=(
            Rule(
                name='castle_crossing',
                tier=Tier.IMMEDIATE_ACTION,
                factory=lambda logic: logic.dive.castle.crossing_strategy(),
                tags=frozenset({'castle', 'navigation'}),
                summary='Maintain castle moat crossing above combat/retreat layers',
            ),
        ),
    ),

    # =========================================================================
    # TIER 30: TACTICAL ESCAPE & STAIR RETREAT
    # =========================================================================
    RuleLayer(
        name='deep_poly_escape',
        tier=Tier.TACTICAL_ESCAPE,
        rules=(
            Rule(
                name='deep_poly_escape',
                tier=Tier.TACTICAL_ESCAPE,
                factory=lambda logic: castle_power.deep_poly_escape_strategy(logic.dive),
                tags=frozenset({'gehennom', 'escape', 'wand'}),
                summary='Depth 25+ self-polymorph wand escape when losing a fight',
            ),
        ),
    ),
    RuleLayer(
        name='gehennom_scare',
        tier=Tier.TACTICAL_ESCAPE,
        rules=(
            Rule(
                name='gehennom_scare',
                tier=Tier.TACTICAL_ESCAPE,
                factory=lambda logic: logic.dive.gehennom_scare(),
                tags=frozenset({'gehennom', 'escape'}),
                summary='Drop and hold on scroll of scare monster in Gehennom/Valley',
            ),
        ),
    ),
    RuleLayer(
        name='gehennom_escape',
        tier=Tier.TACTICAL_ESCAPE,
        rules=(
            Rule(
                name='gehennom_escape',
                tier=Tier.TACTICAL_ESCAPE,
                factory=lambda logic: logic.dive.gehennom_escape(),
                tags=frozenset({'gehennom', 'escape', 'wand'}),
                summary='Zap wand of digging down away from lethal Gehennom threats',
            ),
        ),
    ),
    RuleLayer(
        name='stair_retreat',
        tier=Tier.TACTICAL_ESCAPE,
        rules=(
            Rule(
                name='retreat_upstairs',
                tier=Tier.TACTICAL_ESCAPE,
                factory=lambda logic: logic.dive.retreat_upstairs(),
                tags=frozenset({'combat', 'retreat'}),
                summary='Climb upstairs at low HP or into arrival crowd/boss',
            ),
            Rule(
                name='soko_top_retreat',
                tier=Tier.TACTICAL_ESCAPE,
                factory=lambda logic: logic.soko_top_retreat(),
                tags=frozenset({'sokoban', 'combat', 'retreat'}),
                summary='Retreat from Sokoban 4:1 zoo when overwhelmed',
            ),
            Rule(
                name='valley_retreat',
                tier=Tier.TACTICAL_ESCAPE,
                factory=lambda logic: logic.dive.valley_retreat(),
                tags=frozenset({'gehennom', 'retreat'}),
                summary='Climb Valley up-stairs to heal on the castle level',
            ),
        ),
    ),

    # =========================================================================
    # TIER 40: ACTIVE COMBAT SURVIVAL (Elbereth holds, dig escape, danger wands, vigils)
    # =========================================================================
    RuleLayer(
        name='elbereth_hold',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='soko_pre_elbereth',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.soko_pre_elbereth(),
                tags=frozenset({'sokoban', 'combat', 'elbereth'}),
                summary='Engrave Elbereth proactively before fast Sokoban killer reaches melee',
            ),
            Rule(
                name='outlook_heal',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.outlook_heal(),
                tags=frozenset({'combat', 'healing'}),
                summary='Drink healing potion or heal spell when fight outlook is losing',
            ),
            Rule(
                name='elbereth_rest',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.elbereth_rest(),
                tags=frozenset({'combat', 'elbereth', 'healing'}),
                summary='Engrave and rest on Elbereth below HP threshold against respecting hostiles',
            ),
        ),
    ),
    RuleLayer(
        name='dig_escape',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='dig_first',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.dig_first(),
                tags=frozenset({'dive', 'escape', 'elbereth'}),
                summary='Finish sheltered downward dig hole instead of fighting during dive',
            ),
        ),
    ),
    RuleLayer(
        name='wand_danger',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='wand_danger',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.wand_danger(),
                tags=frozenset({'combat', 'wand'}),
                summary='Zap offensive/escape wand against immediate lethal threats or bosses (defers on intact Elbereth)',
            ),
        ),
    ),
    RuleLayer(
        name='scout_arrival',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='scout_arrival',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.scout_arrival(),
                tags=frozenset({'dive', 'combat', 'retreat'}),
                summary='Assess newly arrived level stairs for immediate crowd/boss danger',
            ),
        ),
    ),
    RuleLayer(
        name='water_demon_vigil',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='water_demon_vigil',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.water_demon_vigil(),
                tags=frozenset({'combat', 'elbereth'}),
                summary='Hold Elbereth against fountain-summoned water demon / demon lords',
            ),
        ),
    ),
    RuleLayer(
        name='minetown_hallu_exit',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='leave_minetown_hallucinating',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.leave_minetown_hallucinating(),
                tags=frozenset({'mines', 'status', 'retreat'}),
                summary='Exit Minetown while hallucinating to avoid angering watch/shopkeepers',
            ),
        ),
    ),
    RuleLayer(
        name='faint_guard',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='faint_guard',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.faint_guard(),
                tags=frozenset({'food', 'elbereth', 'survival'}),
                summary='Engrave Elbereth and hold while Fainting with hostiles nearby',
            ),
        ),
    ),
    RuleLayer(
        name='overload_and_wipe',
        tier=Tier.COMBAT_SURVIVAL,
        rules=(
            Rule(
                name='were_unload',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.agent.were_unload(),
                tags=frozenset({'survival', 'equipment'}),
                summary='Drop excess load while Overloaded in polymorphed/lycanthrope form',
            ),
            Rule(
                name='unload_to_eat',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.agent.unload_to_eat(),
                tags=frozenset({'survival', 'food'}),
                summary='Drop load when Overloaded and hungry so eating is unblocked',
            ),
            Rule(
                name='were_refetch',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.agent.were_refetch(),
                tags=frozenset({'equipment'}),
                summary='Recover gear dropped during polymorphed/lycanthrope unload',
            ),
            Rule(
                name='wipe_hold_elbereth',
                tier=Tier.COMBAT_SURVIVAL,
                factory=lambda logic: logic.dive.wipe_hold_elbereth(),
                tags=frozenset({'elbereth', 'combat'}),
                summary='Step off/wipe finished hold Elbereth once threat is gone',
            ),
        ),
    ),

    # =========================================================================
    # TIER 50: COMBAT PREPARATION, ENGAGEMENT & POSITIONAL UNSTICK
    # =========================================================================
    RuleLayer(
        name='valley_sneak',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='valley_sneak',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.dive.valley_sneak(),
                tags=frozenset({'gehennom', 'navigation'}),
                summary='Sneak past sleeping Valley of the Dead graveyard undead',
            ),
        ),
    ),
    RuleLayer(
        name='combat_prep',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='recover_food_shop_obligations',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.inventory.recover_food_shop_obligations(),
                tags=frozenset({'economy', 'food'}),
                summary='Settle unpaid shop food obligations before leaving shop',
            ),
            Rule(
                name='recover_ring_trial',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.recover_ring_trial(),
                tags=frozenset({'equipment'}),
                summary='Finish/revert in-progress unknown ring wear trial',
            ),
            Rule(
                name='recover_amulet_trial',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.recover_amulet_trial(),
                tags=frozenset({'equipment'}),
                summary='Finish/revert in-progress unknown amulet wear trial',
            ),
            Rule(
                name='assessed_inventory_work',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.assessed_inventory_work(),
                tags=frozenset({'equipment', 'food', 'sokoban'}),
                summary='Execute high-priority assessed inventory / floor recovery / earth repair work',
            ),
            Rule(
                name='excal_seek',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=_excal_seek_factory,
                tags=frozenset({'equipment', 'navigation'}),
                summary='Travel to known main-dungeon fountain to dip for Excalibur',
            ),
            Rule(
                name='doorstep_excal_seek',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.doorstep_excal_seek().every(2),
                tags=frozenset({'equipment', 'navigation'}),
                summary='Dip for Excalibur on Sokoban doorstep when fountain is nearby',
            ),
            Rule(
                name='buy_protection',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.buy_protection(),
                tags=frozenset({'economy', 'equipment'}),
                summary='Donate gold to co-aligned priest for intrinsic AC protection',
            ),
            Rule(
                name='wear_best_stuff_safe',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.inventory.wear_best_stuff().condition(
                    lambda: (
                        not getattr(logic.agent, '_haiku_item_transaction', False)
                        and not logic.agent.character.prop.polymorph
                        and not logic.agent._mobile_hostile_adjacent(radius=2)
                    )
                ).every(5),
                tags=frozenset({'equipment'}),
                summary='Re-equip best armor/weapon when no mobile hostile within radius 2',
            ),
            Rule(
                name='wear_best_stuff_naked',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.inventory.wear_best_stuff().condition(
                    lambda: (
                        not getattr(logic.agent, '_haiku_item_transaction', False)
                        and not logic.agent.character.prop.polymorph
                        and int(logic.agent.blstats.armor_class) >= 8
                        and not logic.agent._mobile_hostile_adjacent(radius=1)
                    )
                ),
                tags=frozenset({'equipment', 'survival'}),
                summary='Urgently re-wear armor when naked (AC >= 8) and no adjacent mobile hostile',
            ),
        ),
    ),
    RuleLayer(
        name='soko_zoo_commander',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='soko_zoo_commander',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.soko_zoo_commander_step(),
                tags=frozenset({'sokoban', 'combat'}),
                summary='Coordinate Sokoban 4:1 zoo clearing and doorway discipline',
            ),
        ),
    ),
    RuleLayer(
        name='gas_escape',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='gas_escape',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.gas_escape(),
                tags=frozenset({'survival', 'combat'}),
                summary='Step away from adjacent stinking cloud / poison gas before meleeing',
            ),
        ),
    ),
    RuleLayer(
        name='combat_engage',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='fight2',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.fight2(),
                tags=frozenset({'combat'}),
                summary='Tactical combat engine (melee, ranged, wands, positioning, Elbereth)',
            ),
        ),
    ),
    RuleLayer(
        name='beartrap_escape',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='escape_bear_trap',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.escape_bear_trap(),
                tags=frozenset({'trap', 'survival'}),
                summary='Escape bear trap via fast diagonal attempts (below fight2 so adjacent foes are fought first)',
            ),
        ),
    ),
    RuleLayer(
        name='follow_guard',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='follow_guard',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.follow_guard(),
                tags=frozenset({'navigation', 'economy'}),
                summary='Follow vault guard cleanly out of a vault',
            ),
        ),
    ),
    RuleLayer(
        name='positional_unstick',
        tier=Tier.COMBAT_PREP_AND_ENGAGE,
        rules=(
            Rule(
                name='unsqueeze',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.unsqueeze(),
                tags=frozenset({'navigation', 'trap'}),
                summary='Drop load to squeeze diagonally out of boulder/wall box',
            ),
            Rule(
                name='unbox_boulders',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.unbox_boulders(),
                tags=frozenset({'navigation', 'sokoban'}),
                summary='Clear blocking boulders trapping the hero',
            ),
            Rule(
                name='soko_exit_break',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.soko_exit_break(),
                tags=frozenset({'sokoban', 'navigation'}),
                summary='Break boulder obstructing Sokoban exit toward stairs',
            ),
            Rule(
                name='unstick_blindfold',
                tier=Tier.COMBAT_PREP_AND_ENGAGE,
                factory=lambda logic: logic.agent.unstick_blindfold(),
                tags=frozenset({'status', 'equipment'}),
                summary='Remove own blindfold/towel when no longer needed',
            ),
        ),
    ),

    # =========================================================================
    # TIER 60: SUSTENANCE, ITEM ECONOMY, DISEASE & ALTAR OFFERINGS
    # =========================================================================
    RuleLayer(
        name='sustenance_economy',
        tier=Tier.SUSTENANCE_AND_ECONOMY,
        continue_after_preemption=True,
        rules=(
            Rule(
                name='eat_corpse_below',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_corpses_from_ground(only_below_me=True).condition(
                    lambda: logic.agent.corpse_appetite()
                ),
                tags=frozenset({'food'}),
                summary='Eat edible corpse directly underfoot',
            ),
            Rule(
                name='claim_fresh_corpse',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_corpses_from_ground(
                    only_below_me=False,
                    max_dist=jf_config.CLAIM_DIST,
                    max_age=jf_config.CLAIM_MAX_AGE,
                ).condition(lambda: not logic.dive.diving and logic.agent.corpse_appetite()),
                tags=frozenset({'food'}),
                summary='Claim nearby fresh kill corpse before pet eats it',
            ),
            Rule(
                name='eat_power_corpse',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_corpses_from_ground(
                    only_below_me=False,
                    max_dist=8,
                    only_ids=logic.agent.power_corpse_ids,
                ).condition(lambda: bool(logic.agent.power_corpse_ids())).every(3),
                tags=frozenset({'food'}),
                summary='Walk to nearby intrinsic/strength power corpse (giant, resistance)',
            ),
            Rule(
                name='eat_nearby_corpse',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_corpses_from_ground(only_below_me=False).every(5).condition(
                    lambda: logic.agent.corpse_appetite()
                ),
                tags=frozenset({'food'}),
                summary='Eat nearby edible corpses on the current level',
            ),
            Rule(
                name='eat_corpse_after_prayer_fail',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_corpses_from_ground(only_below_me=False).every(3).condition(
                    lambda: logic.agent.prayer_failed and logic.agent.blstats.hunger_state >= Hunger.HUNGRY
                ),
                tags=frozenset({'food', 'prayer'}),
                summary='Aggressively seek corpses when hungry after a failed prayer',
            ),
            Rule(
                name='eat_staple_from_ground',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_staple_from_ground(),
                tags=frozenset({'food'}),
                summary='Eat non-perishable staple food from ground',
            ),
            Rule(
                name='eat_from_inventory',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.eat_from_inventory().every(5),
                tags=frozenset({'food'}),
                summary='Eat carried food from pack',
            ),
            Rule(
                name='sink_ring_test',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.sink_ring_test().every(25),
                tags=frozenset({'economy', 'equipment'}),
                summary='Drop-test unknown rings down sinks to identify them',
            ),
            Rule(
                name='regen_ring_manage',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.regen_ring_manage(),
                tags=frozenset({'equipment', 'food'}),
                summary='Toggle ring of regeneration based on HP and hunger',
            ),
            Rule(
                name='calm_items',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.calm_items().every(10),
                tags=frozenset({'economy', 'equipment'}),
                summary='Use/identify calm items (potions, bags, tools) when safe',
            ),
            Rule(
                name='pet_buc_test',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.pet_buc_test().every(20),
                tags=frozenset({'economy'}),
                summary='Use pet to BUC-test unknown items',
            ),
            Rule(
                name='read_unknown_scrolls',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=_read_unknown_scrolls_factory,
                tags=frozenset({'economy'}),
                summary='Read unknown scrolls during dive or when global scroll ID enabled',
            ),
            Rule(
                name='identify_items_on_altar',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=_identify_items_on_altar_factory,
                tags=frozenset({'economy'}),
                summary='BUC-test items on local altar when global altar hook is active',
            ),
            Rule(
                name='manage_lamp',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic._get_mines_prog().manage_lamp().condition(
                    lambda: logic._get_mines_prog().lamp_active_now()
                ).every(3),
                tags=frozenset({'mines', 'equipment'}),
                summary='Light/extinguish lamp during Mines progression',
            ),
            Rule(
                name='use_magic_lamp_and_holy_water',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic._get_mines_prog().use_magic_lamp_and_holy_water().condition(
                    lambda: logic._get_mines_prog().magic_lamp_active_now()
                ).every(5),
                tags=frozenset({'mines', 'economy'}),
                summary='Bless and rub magic lamp / manage holy water',
            ),
            Rule(
                name='buy_food',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.inventory.buy_food().every(3),
                tags=frozenset({'economy', 'food'}),
                summary='Purchase food rations in shops',
            ),
            Rule(
                name='buy_shop_gear',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.inventory.buy_shop_gear().condition(
                    lambda: logic._mines_prog_active() or _econ_buy_en(logic.agent)
                ).every(3),
                tags=frozenset({'economy', 'equipment'}),
                summary='Buy useful armor/weapons/tools in shops',
            ),
            Rule(
                name='inspect_shop_prices',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=_inspect_shop_prices_factory,
                tags=frozenset({'economy'}),
                summary='Inspect shop item prices for price-ID',
            ),
            Rule(
                name='buy_identify',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.inventory.buy_identify().every(3),
                tags=frozenset({'economy'}),
                summary='Buy scrolls of identify in shops',
            ),
            Rule(
                name='sell_price_identify',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.inventory.sell_price_identify().every(3),
                tags=frozenset({'economy'}),
                summary='Offer unknown items to shopkeeper to price-identify them',
            ),
        ),
    ),
    RuleLayer(
        name='cure_disease',
        tier=Tier.SUSTENANCE_AND_ECONOMY,
        rules=(
            Rule(
                name='cure_disease',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.agent.cure_disease().every(5),
                tags=frozenset({'survival', 'status'}),
                summary='Cure lycanthropy / non-immediate illness via prayer/items',
            ),
        ),
    ),
    RuleLayer(
        name='wait_unexpected',
        tier=Tier.SUSTENANCE_AND_ECONOMY,
        rules=(
            Rule(
                name='wait_out_unexpected_state',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.wait_out_unexpected_state_strategy(),
                tags=frozenset({'status'}),
                summary='Wait out temporary confusion/stun/blindness/hallucination safely',
            ),
        ),
    ),
    RuleLayer(
        name='offer_corpses',
        tier=Tier.SUSTENANCE_AND_ECONOMY,
        rules=(
            Rule(
                name='offer_corpses',
                tier=Tier.SUSTENANCE_AND_ECONOMY,
                factory=lambda logic: logic.offer_corpses().preempt(
                    logic.agent,
                    [
                        logic.agent.eat_corpses_from_ground().condition(
                            lambda: logic.agent.corpse_appetite()
                        ),
                    ],
                ),
                tags=frozenset({'economy', 'prayer'}),
                summary='Sacrifice corpses on co-aligned altar for alignment/gifts',
            ),
        ),
    ),

    # =========================================================================
    # TIER 70: BRANCH ROUTING, SOKOBAN & PRE-TOUR TASKS
    # =========================================================================
    RuleLayer(
        name='branch_transitions',
        tier=Tier.BRANCH_ROUTING,
        rules=(
            Rule(
                name='go_to_sokoban',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.go_to_sokoban(),
                tags=frozenset({'sokoban', 'navigation'}),
                summary='Route to Sokoban entrance once ready',
            ),
            Rule(
                name='climb_out_of_mines',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.climb_out_of_mines(),
                tags=frozenset({'mines', 'navigation'}),
                summary='Climb out of Gnomish Mines when Mines objective is done',
            ),
            Rule(
                name='wear_soko_prize',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.wear_soko_prize().every(10),
                tags=frozenset({'sokoban', 'equipment'}),
                summary='Equip amulet of reflection / utilize Sokoban prize',
            ),
        ),
    ),
    RuleLayer(
        name='soko_rocks',
        tier=Tier.BRANCH_ROUTING,
        rules=(
            Rule(
                name='soko_rocks',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.soko_rocks().every(2),
                tags=frozenset({'sokoban', 'equipment'}),
                summary='Drop stray rocks/heavy clutter inside Sokoban',
            ),
        ),
    ),
    RuleLayer(
        name='soko_food',
        tier=Tier.BRANCH_ROUTING,
        rules=(
            Rule(
                name='soko_food',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.soko_food().condition(
                    lambda: (
                        logic.agent.current_level().dungeon_number == Level.SOKOBAN
                        and not logic.agent.hostile_near(5)
                    )
                ).every(5),
                tags=frozenset({'sokoban', 'food'}),
                summary='Gather Sokoban floor food when quiet',
            ),
        ),
    ),
    RuleLayer(
        name='solve_sokoban',
        tier=Tier.BRANCH_ROUTING,
        rules=(
            Rule(
                name='solve_sokoban',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.solve_sokoban_strategy().condition(
                    lambda: (
                        logic.milestone == Milestone.SOLVE_SOKOBAN
                        and logic.agent.current_level().dungeon_number == Level.SOKOBAN
                        and not logic._soko_over_budget()
                    )
                ),
                tags=frozenset({'sokoban'}),
                summary='Execute Sokoban boulder-puzzle solver & prize sweep',
            ),
        ),
    ),
    RuleLayer(
        name='route_observer',
        tier=Tier.BRANCH_ROUTING,
        rules=(
            Rule(
                name='route_observer',
                tier=Tier.BRANCH_ROUTING,
                factory=_route_observer_factory,
                tags=frozenset({'observer'}),
                summary='Optional local route observer hook',
            ),
        ),
    ),
    RuleLayer(
        name='pre_tour_tasks',
        tier=Tier.BRANCH_ROUTING,
        rules=(
            Rule(
                name='hunt_strategy',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.dive.hunt_strategy(),
                tags=frozenset({'mines', 'equipment'}),
                summary='Hunt peaceful dwarf for digging tool when permitted',
            ),
            Rule(
                name='ditch_pet_strategy',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.dive.ditch_pet_strategy().repeat(),
                tags=frozenset({'navigation', 'food'}),
                summary='Leave pet on Dlvl 2 so it stops eating early-grind corpses',
            ),
            Rule(
                name='trip_branch_strategy',
                tier=Tier.BRANCH_ROUTING,
                factory=lambda logic: logic.dive.trip_branch_strategy(),
                tags=frozenset({'mines', 'navigation'}),
                summary='Execute early Mines pick-trip branch excursion',
            ),
        ),
    ),
])


# =============================================================================
# DECLARATIVE PRIORITY INVARIANTS (verified automatically by tests/test_rule_table.py)
# =============================================================================
ORDERING_INVARIANTS = (
    # --- Proven safety invariants (PASSING today) ---
    OrderingInvariant(
        id='INV_CRIT_HEAL_ABOVE_COMBAT',
        higher='critical_healing',
        lower='fight2',
        must_preempt=True,
        reason='Critical HP healing must interrupt active combat.',
    ),
    OrderingInvariant(
        id='INV_EMERGENCY_ABOVE_ELBERETH',
        higher='emergency_strategy',
        lower='elbereth_rest',
        must_preempt=True,
        reason='Deadly status and emergency prayers must interrupt Elbereth rest.',
    ),
    OrderingInvariant(
        id='INV_EMERGENCY_ABOVE_COMBAT',
        higher='emergency_strategy',
        lower='fight2',
        must_preempt=True,
        reason='Deadly status and emergency prayers must interrupt active combat.',
    ),
    OrderingInvariant(
        id='INV_EMERGENCY_ABOVE_SOKOBAN',
        higher='emergency_strategy',
        lower='solve_sokoban',
        must_preempt=True,
        reason='Emergency survival must interrupt Sokoban puzzle solving.',
    ),
    OrderingInvariant(
        id='INV_ENGULFED_ABOVE_COMBAT',
        higher='engulfed_fight',
        lower='fight2',
        must_preempt=True,
        reason='Engulfed melee escape must preempt normal fight2 and Elbereth holds.',
    ),
    OrderingInvariant(
        id='INV_ENGULFED_ABOVE_ELBERETH',
        higher='engulfed_fight',
        lower='elbereth_rest',
        must_preempt=True,
        reason='Engulfed hero cannot rest on Elbereth; must attack out immediately.',
    ),
    OrderingInvariant(
        id='INV_RETREAT_ABOVE_ELBERETH',
        higher='retreat_upstairs',
        lower='elbereth_rest',
        must_preempt=True,
        reason='Stair retreat must preempt Elbereth hold when fleeing crowds/bosses.',
    ),
    OrderingInvariant(
        id='INV_FEYE_BLOCKER_ABOVE_COMBAT',
        higher='feye_blocker',
        lower='fight2',
        must_preempt=True,
        reason='Floating-eye safe clearance must preempt fight2 (prevents melee paralysis).',
    ),
    OrderingInvariant(
        id='INV_NAKED_REWEAR_ABOVE_COMBAT',
        higher='wear_best_stuff_naked',
        lower='fight2',
        must_preempt=True,
        reason='Re-wearing armor at AC >= 8 must preempt fight2 when no hostile adjacent.',
    ),
    OrderingInvariant(
        id='INV_WERE_UNLOAD_ABOVE_COMBAT',
        higher='were_unload',
        lower='fight2',
        must_preempt=True,
        reason='Overloaded polymorphed hero must drop load before fighting.',
    ),
    OrderingInvariant(
        id='INV_COMBAT_ABOVE_SOKOBAN',
        higher='fight2',
        lower='solve_sokoban',
        must_preempt=True,
        reason='Combat engagement must interrupt Sokoban boulder pushing.',
    ),
    OrderingInvariant(
        id='INV_COMBAT_ABOVE_ECONOMY',
        higher='fight2',
        lower='eat_from_inventory',
        must_preempt=True,
        reason='Active combat must interrupt casual eating and shop/item economy.',
    ),

    # --- Priority inversions resolved in Pass C2 (all passing!) ---
    OrderingInvariant(
        id='INV_ELBERETH_HOLD_ABOVE_WAND_DANGER',
        higher='elbereth_rest',
        lower='wand_danger',
        must_preempt=True,
        reason='Write Elbereth before spending danger wands vs respecting foes; elbereth_rest yields to wand_danger for ignorers/blocked/shot_recently.',
    ),
    OrderingInvariant(
        id='INV_LIGHTNING_RETREAT_ABOVE_UNIHORN',
        higher='retreat_from_lightning',
        lower='unihorn',
        must_preempt=True,
        reason='Stepping off active ray line must preempt non-deadly unihorn (proven +1/100 in CombatArbiter).',
    ),
    OrderingInvariant(
        id='INV_EMERGENCY_ABOVE_NONDEADLY_UNIHORN',
        higher='emergency_critical',
        lower='unihorn',
        must_preempt=True,
        reason='Deadly status/critical HP prayer must preempt non-deadly unihorn maintenance.',
    ),
    OrderingInvariant(
        id='INV_DEADLY_UNIHORN_ABOVE_EMERGENCY_PRAYER',
        higher='unihorn_deadly',
        lower='emergency_critical',
        must_preempt=False,
        reason='Non-cursed unihorn clears FOODPOIS/TERMILL before spending a prayer.',
    ),
    OrderingInvariant(
        id='INV_GAS_ESCAPE_ABOVE_FIGHT2',
        higher='gas_escape',
        lower='fight2',
        must_preempt=True,
        reason='Stepping out of poison stinking cloud must preempt melee fight2.',
    ),
    # --- Intentional below-fight2 contracts (documented explicitly) ---
    OrderingInvariant(
        id='INV_FIGHT2_ABOVE_BEARTRAP',
        higher='fight2',
        lower='escape_bear_trap',
        must_preempt=True,
        reason='Adjacent attackers are fought from the bear trap before attempting diagonal escape.',
    ),
    OrderingInvariant(
        id='INV_FIGHT2_ABOVE_LYCAN_CURE',
        higher='fight2',
        lower='cure_disease',
        must_preempt=True,
        reason='cure_disease handles non-urgent lycanthropy only; deadly illness is in emergency_critical.',
    ),
)

KNOWN_INVERSIONS = frozenset()


def build_global_strategy(logic, *, trace: bool | None = None) -> Strategy:
    """Compile `GLOBAL_RULES` into the live `Strategy` tree for `logic`."""
    if trace is None:
        trace = os.environ.get('JF_RULE_TRACE') == '1'
    base = logic.current_strategy().repeat()
    return GLOBAL_RULES.compile(logic, base, trace=trace)
