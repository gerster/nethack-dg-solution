"""Public hunger facts and bounded calm-meal legality; no hidden nutrition reads."""
import nle.nethack as nh
from ..glyph import MON, Hunger
from .. import jf_config
from .item import Item

# Initial supported meals deliberately use established food types. Unknown tins,
# eggs, globs and arbitrary corpses need their own native safety contracts.
STAPLES = frozenset(('food ration', 'cram ration', 'lembas wafer', 'K-ration', 'C-ration',
                     'cream pie', 'kelp frond', 'pancake',
                     'fortune cookie', 'apple', 'orange', 'pear', 'melon', 'banana',
                     'carrot', 'candy bar', 'slime mold'))

def initial_food_refill_due(agent):
    """Experimental first refill with a ready low reserve held for the next gap.

    u_init.c:644 starts timeout at300; pray.c:1819-1824 still checks divine
    state, so keep the public prayer guards. Never override food-first for
    subsequent prayers, HP rescue, combat, or a missing/unsupported ready meal.
    BotHack mainbot.clj:57-71 likewise distinguishes low reserves from plenty.
    """
    if not jf_config.HUNGER_INITIAL_REFILL or agent.last_prayer_turn is not None or \
            agent.prayer_failed or agent.blstats.hunger_state != Hunger.WEAK or \
            agent.blstats.hitpoints != agent.blstats.max_hitpoints:
        return False
    if not agent.is_safe_to_pray(agent._hunger_prayer_gap()) or agent.hostile_near(6):
        return False
    reserve = agent.inventory.carried_nutrition()
    return 0 < reserve <= 1200 and before_hunger_prayer_meal(agent) is not None

def before_hunger_prayer_meal(agent):
    """Ready meal for full-HP hunger or the last-cure starvation bridge.

    Elapsed prayer time is not a guarantee: pray.c:1819-1824 also checks Luck,
    anger and alignment. This does not delay healing, change Hungry-state food
    conservation or open tins/containers. The last stoning cure is released only
    by last_lizard_food_due; the emergency caller still prioritizes HP rescue.
    """
    bl = agent.blstats
    last_cure_bridge = last_lizard_food_due(agent)
    if jf_config.PRAYER_MEAL_HP75_V1:
        hp_ok = (bl.hitpoints == bl.max_hitpoints) or (
            bl.hitpoints * 4 >= bl.max_hitpoints * 3 and not agent.hostile_near(1)
        )
    else:
        hp_ok = (bl.hitpoints == bl.max_hitpoints)
    if bl.hunger_state not in (Hunger.WEAK, Hunger.FAINTING) or \
            (not hp_ok and not last_cure_bridge) or bl.carrying_capacity >= 4 or \
            agent.character.prop.polymorph or any(agent._observation['misc']) or \
            bl.time < getattr(agent, '_eat_blocked_until', -1):
        return None
    meals = [i for i in agent.inventory.items if meal_refusal(agent, i) is None and
             (hp_ok or
              (i.is_corpse() and MON.permonst(i.monster_id + nh.GLYPH_MON_OFF).mname == 'lizard'))]
    if not meals:
        return None
    # Prefer a useful full meal over a cookie while a ration is available.
    # Remaining nutrition in a partly eaten item is unknown, not the full value.
    def rank(item):
        nominal = (MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).cnutrit
                   if item.is_corpse() else getattr(item.object, 'nutrition', 0))
        return ('partly eaten' not in item.text, nominal)
    return max(meals, key=rank)

def meal_type_contract_refusal(item):
    """Type support independent of hunger/readiness; no new eating authority.

    In particular tripe can induce vomiting (NetHack3.6.7 eat.c:1806-1820).
    Waiting for hunger does not give unsupported types a backend contract.
    """
    if item.category != nh.FOOD_CLASS or not item.is_unambiguous() or item.is_glob():
        return 'meal requires a known supported food type'
    if item.is_corpse():
        name = MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).mname
        if name not in ('lichen', 'lizard'):
            return 'only nonrotting lichen/lizard corpses supported'
    elif item.object.name not in STAPLES:
        return 'food has no supported calm-meal safety contract'
    return None

def _meal_type_refusal(agent, item):
    if item not in agent.inventory.items:
        return 'meal requires food already in the main pack'
    if agent.blstats.hunger_state not in (Hunger.HUNGRY, Hunger.WEAK, Hunger.FAINTING):
        return 'meal requires Hungry, Weak or awake Fainting state'
    if item.category != nh.FOOD_CLASS or not item.is_unambiguous() or item.is_glob():
        return 'meal requires a known supported food type'
    if item.status == Item.CURSED or item.shop_status == Item.UNPAID:
        return 'meal refuses known cursed or unpaid food'
    reason = meal_type_contract_refusal(item)
    if reason is not None:
        return reason
    if agent.inventory.tin_eating_blocked(item):
        return 'food is not currently edible'
    return None

def last_lizard_food_due(agent):
    """Spend the last ready cure before fainting if no ready food/prayer route.

    Prayer eligibility is the existing public policy, not proof of divine state.
    eat.c:2966-2987 can make Weak->Fainting immediately FAINTED, so do not wait
    for that transition to release the reserve. Never recurse through the shared
    edible-food list while deciding which food the list should retain.
    """
    if agent.blstats.hunger_state != Hunger.WEAK:
        return False
    lizard_id = MON.from_name('lizard') - nh.GLYPH_MON_OFF
    lizards = [i for i in agent.inventory.items if i.is_corpse() and i.monster_id == lizard_id]
    if sum(i.count for i in lizards) != 1 or _meal_type_refusal(agent, lizards[0]) is not None:
        return False
    if any(_meal_type_refusal(agent, i) is None and not (i.is_corpse() and i.monster_id == lizard_id)
           for i in agent.inventory.items):
        return False
    return bool(getattr(agent, 'prayer_failed', False)) or \
        not agent.is_safe_to_pray(agent._hunger_prayer_gap())

def meal_refusal(agent, item):
    reason = _meal_type_refusal(agent, item)
    if reason is not None:
        return reason
    if item not in agent.edible_carried_food():
        return 'food reserved as a cure or not currently edible'
    return None

def food_fact(agent, item, ref):
    nominal = None
    if item.is_corpse():
        nominal = int(MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).cnutrit)
    elif item.is_unambiguous() and item.object.name != 'tin':
        nominal = int(getattr(item.object, 'nutrition', 0))
    result = dict(ref=ref, text=item.text, count=int(item.count),
                base_nutrition_per_full_unit=nominal,
                remaining_nutrition_known=False,
                partly_eaten='partly eaten' in item.text,
                meal_type_contract_supported=meal_type_contract_refusal(item) is None,
                meal_type_contract_refusal=meal_type_contract_refusal(item),
                meal_refusal=meal_refusal(agent, item))
    if int(agent.blstats.hunger_state) == Hunger.HUNGRY and result['meal_refusal'] is None and nominal and not result['partly_eaten']:
        result['nominal_coverage_at_minimum_reconsultation'] = []
        for units in (1, 2):
            if units_refusal(item, units) is not None:
                continue
            lower = 51 + nominal*units - consultation_timing()[0]
            upper = 150 + nominal*units - consultation_timing()[0]
            result['nominal_coverage_at_minimum_reconsultation'].append(dict(
                units=units, nominal_intake=nominal*units,
                after_turns=consultation_timing()[0], nutrition_range=[lower, upper],
                bands=[hunger_band(lower), hunger_band(upper)],
                assumptions='Ordinary base drain1/turn, no extra drains or new food. Nominal full-item nutrition, not measured remaining nutrition/freshness; no guaranteed future calm consultation.'))
    return result

def hunger_band(nutrition):
    # NetHack 3.6.7 eat.c:newuhs, not a policy decision or hidden-state read.
    if nutrition > 1000:
        return 'SATIATED'
    if nutrition > 150:
        return 'NORMAL'
    if nutrition > 50:
        return 'HUNGRY'
    if nutrition > 0:
        return 'WEAK'
    return 'FAINTING'

def consultation_timing():
    """Public configured schedule, not a guarantee of a calm consultation."""
    intensive = (getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek'
                 and getattr(jf_config, 'DEEPSEEK_STRATEGIC', False)
                 and getattr(jf_config, 'DEEPSEEK_INTENSIVE', False))
    if intensive:
        return 1, int(jf_config.DEEPSEEK_IDLE_GAP)
    return int(jf_config.HAIKU_MIN_GAP), int(jf_config.HAIKU_MAX_GAP)


def knowledge(agent):
    now = int(agent.blstats.time)
    last = getattr(agent, 'last_prayer_turn', None)
    zero = getattr(agent, '_prayer_timeout_zero_turn', None)
    return dict(hunger_state=int(agent.blstats.hunger_state),
                public_burden_category=int(agent.blstats.carrying_capacity),
                last_lizard_starvation_bridge_due=last_lizard_food_due(agent),
                minimum_reconsultation_gap_turns=consultation_timing()[0],
                maximum_reconsultation_gap_turns=consultation_timing()[1],
                bot_is_diving=bool(agent.global_logic.dive.diving),
                bot_fallback='Outside a dive, Hungry-state food may be reserved. At full HP and awake Weak/Fainting, a ready supported main-pack meal precedes a hunger-only prayer. Urgent HP/deadly-condition rescue retains priority. Abstention does not schedule a future consultation.',
                last_prayer_turn=int(last) if last is not None else None,
                prayer_gap=now-int(last) if last is not None else None,
                last_prayer_failed=bool(getattr(agent, 'prayer_failed', False)),
                cooldown_observed_zero_since_last_prayer=bool(zero is not None and (last is None or zero > last)),
                exact_nutrition_and_prayer_timeout='unknown; not read from engine',
                food=[food_fact(agent, item, agent.inventory.items.get_letter(item))
                      for item in agent.inventory.items if item.category == nh.FOOD_CLASS])

def units_refusal(item, units):
    if type(units) is not int or units not in (1, 2):
        return 'meal units must be integer 1 or 2'
    if units == 1:
        return None
    if item.is_corpse():
        if MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).mname != 'lichen':
            return 'two-unit corpse meals support only nonrotting lichens'
    elif not item.is_unambiguous() or item.object.name not in ('slime mold', 'pancake', 'C-ration', 'K-ration'):
        return 'two-unit meal requires a supported full stack with at most 800 nominal nutrition'
    if item.count < 2 or 'partly eaten' in item.text:
        return 'two-unit meal requires two full food units'
    return None
