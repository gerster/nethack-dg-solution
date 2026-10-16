"""Public hunger facts and bounded calm-meal legality; no hidden nutrition reads."""
import nle.nethack as nh
from ..glyph import MON, Hunger
from .. import jf_config
from .item import Item

# Initial supported meals deliberately use established food types. Unknown tins,
# eggs, globs and arbitrary corpses need their own native safety contracts.
STAPLES = frozenset(('food ration', 'cram ration', 'lembas wafer', 'pancake',
                     'fortune cookie', 'apple', 'orange', 'pear', 'melon', 'banana',
                     'carrot', 'candy bar', 'slime mold'))

def meal_refusal(agent, item):
    if item not in agent.inventory.items:
        return 'meal requires food already in the main pack'
    if agent.blstats.hunger_state not in (Hunger.HUNGRY, Hunger.WEAK, Hunger.FAINTING):
        return 'meal requires Hungry, Weak or awake Fainting state'
    if item.category != nh.FOOD_CLASS or not item.is_unambiguous() or item.is_glob():
        return 'meal requires a known supported food type'
    if item.status == Item.CURSED or item.shop_status == Item.UNPAID:
        return 'meal refuses known cursed or unpaid food'
    if item.is_corpse():
        name = MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).mname
        if name not in ('lichen', 'lizard'):
            return 'only nonrotting lichen/lizard corpses supported'
    elif item.object.name not in STAPLES:
        return 'food has no supported calm-meal safety contract'
    if item not in agent.edible_carried_food() or agent.inventory.tin_eating_blocked(item):
        return 'food reserved as a cure or not currently edible'
    return None

def food_fact(agent, item, ref):
    nominal = None
    if item.is_corpse():
        nominal = int(MON.permonst(item.monster_id + nh.GLYPH_MON_OFF).cnutrit)
    elif item.is_unambiguous() and item.object.name != 'tin':
        nominal = int(getattr(item.object, 'nutrition', 0))
    return dict(ref=ref, text=item.text, count=int(item.count),
                base_nutrition_per_full_unit=nominal,
                remaining_nutrition_known=False,
                partly_eaten='partly eaten' in item.text,
                meal_refusal=meal_refusal(agent, item))

def knowledge(agent):
    now = int(agent.blstats.time)
    last = getattr(agent, 'last_prayer_turn', None)
    zero = getattr(agent, '_prayer_timeout_zero_turn', None)
    return dict(hunger_state=int(agent.blstats.hunger_state),
                minimum_reconsultation_gap_turns=int(jf_config.HAIKU_MIN_GAP),
                maximum_reconsultation_gap_turns=int(jf_config.HAIKU_MAX_GAP),
                bot_is_diving=bool(agent.global_logic.dive.diving),
                bot_fallback='Outside a dive, the bot can reserve carried food and hunger-pray instead. Abstention does not schedule a meal or a Weak-state consultation.',
                last_prayer_turn=int(last) if last is not None else None,
                prayer_gap=now-int(last) if last is not None else None,
                last_prayer_failed=bool(getattr(agent, 'prayer_failed', False)),
                cooldown_observed_zero_since_last_prayer=bool(zero is not None and (last is None or zero > last)),
                exact_nutrition_and_prayer_timeout='unknown; not read from engine',
                food=[food_fact(agent, item, agent.inventory.items.get_letter(item))
                      for item in agent.inventory.items if item.category == nh.FOOD_CLASS])
