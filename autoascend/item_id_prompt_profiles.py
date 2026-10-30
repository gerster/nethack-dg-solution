"""Fixed cached item-planning profiles selected by the offered capability only.

Writing mechanics: NetHack3.6.7 wield.c:806-816; write.c:234-268.
Profiles add only capability-specific cached knowledge; transport revalidates selection.
"""
import json
from functools import lru_cache
from pathlib import Path
from . import jf_config
from .item_id_knowledge_version import improved

_WRITING = Path(__file__).with_name('item_id_writing_profile.txt').read_text()
_ENCHANT = Path(__file__).with_name('item_id_enchant_profile.txt').read_text()
_FOOD_DRINK = Path(__file__).with_name('item_id_food_drink_profile.txt').read_text()
_HEALING_RESERVE = Path(__file__).with_name('item_id_healing_reserve_profile.txt').read_text()
_LEVEL_RECOVERY = Path(__file__).with_name('item_id_level_recovery_profile.txt').read_text()
_MEAL_CONTRACT = Path(__file__).with_name('item_id_meal_contract_profile.txt').read_text()
_SEE_INVISIBLE = Path(__file__).with_name('item_id_see_invisible_profile.txt').read_text()
_SHARED_PROBE = Path(__file__).with_name('item_id_shared_probe_profile.txt').read_text()
_PROBE_CHARGES = _SHARED_PROBE[_SHARED_PROBE.index('Charges remain unknown'):]
_GREASE = Path(__file__).with_name('item_id_grease_profile.txt').read_text()
_FOOD_HORN = Path(__file__).with_name('item_id_food_horn_profile.txt').read_text()
_REFLECTION_UPKEEP = Path(__file__).with_name('item_id_reflection_upkeep_profile.txt').read_text()
_ENLIGHTENMENT = Path(__file__).with_name('item_id_enlightenment_profile.txt').read_text()
_FOOD_TRADE = Path(__file__).with_name('item_id_food_trade_profile.txt').read_text()
_REAGENT = Path(__file__).with_name('item_id_reagent_profile.txt').read_text()
_WATER_STACKS = Path(__file__).with_name('item_id_water_stack_profile.txt').read_text()
_HELMET_CONTACT = Path(__file__).with_name('item_id_helmet_contact_profile.txt').read_text()

def _known_helmet(item):
    if not isinstance(item,dict) or item.get('class')!='armor' or not isinstance(item.get('known_type'),str):return False
    from . import objects as O
    import nle.nethack as nh
    try:obj=O.from_name(item['known_type'],nh.ARMOR_CLASS)
    except (KeyError,ValueError,AssertionError):return False
    return isinstance(obj,O.Armor) and obj.sub==O.ARM_HELM

@lru_cache(maxsize=2)
def _writing_system(base):
    marker='Writing allocation:'
    if marker not in base:raise ValueError('Writing profile needs preparation core')
    return base.replace(marker,_WRITING+marker,1)

def _select_system(base, packet):
    if type(jf_config.ITEM_ID_SCOPED_ENCHANT_KNOWLEDGE)is not bool:raise ValueError('Invalid enchantment profile flag')
    if type(jf_config.ITEM_ID_BOUND_CHARGING)is not bool:raise ValueError('Invalid charging flag')
    enabled=jf_config.ITEM_ID_SCOPED_WRITING_KNOWLEDGE
    if type(enabled)is not bool:raise ValueError('Invalid writing profile flag')
    if jf_config.ITEM_ID_PROVIDER!='deepseek' or jf_config.ITEM_ID_PREPARATION is not True:
        return base,'base'
    if (isinstance(packet,dict) and packet.get('scope')=='item_identification_only_v1'
            and packet.get('decision_boundary')=='native_identify_menu'
            and jf_config.ITEM_ID_PERSISTENT_PLANS is True
            and 'inventory_strategy_context' in packet.get('environment',{})):
        from .item_id_mechanics import cached_rules
        return (base+('\n'+cached_rules(native_menu=True) if improved() else '')+'\n'+Path(__file__).with_name('item_id_native_strategy_profile.txt').read_text(),
                'native_identify_shared_strategy_v1')
    if not isinstance(packet,dict) or packet.get('scope')!='inventory_preparation_v1':return base,'base'
    actions=packet.get('legal_actions')
    if not isinstance(actions,dict):return base,'base'
    public_items=packet.get('items')
    items={i.get('ref'):i for i in public_items
           if isinstance(i,dict)and isinstance(i.get('ref'),str)}if isinstance(public_items,list)else{}
    from .item_id_mechanics import cached_rules
    if improved():
        base += '\n'+cached_rules()
    if enabled and any(isinstance(a,dict) and set(a)=={'action','letter','paper','recipe'}
           and a.get('action')=='write' and a.get('recipe')=='enchant weapon'for a in actions.values()):
        base,profile=_writing_system(base),'writing_enchant_weapon_v1'
    else:profile='base'
    if any('public_mapping_context' in row for row in packet.get('decision_context', {}).get('actions', {}).values()):
        base += '\n'+Path(__file__).with_name('item_id_mapping_profile.txt').read_text()
        profile += '+public_mapping_context_v1'
    if jf_config.SHARED_ARMOR_POLICY is True:
        base = base.replace('wear/wield/put_on known noncursed main-pack equipment',
                            'wear armor through the shared public transition policy; '
                            'wield/put_on known noncursed main-pack equipment')
        base += '\n'+Path(__file__).with_name('item_id_shared_armor_profile.txt').read_text()
        profile += '+shared_public_armor_policy_v1'
        if jf_config.NONCURSED_MODEST_ARMOR is True:
            base = base.replace('A nominal one-AC improvement alone is insufficient for an uncertain replacement with no new protection.',
                                'A nominal one-AC improvement alone is insufficient for an unknown-BUC replacement with no new protection.')
            base += '\n'+Path(__file__).with_name('item_id_noncursed_modest_armor_profile.txt').read_text()
            profile += '+noncursed_modest_armor_v1'
    if jf_config.ITEM_ID_SHOP_FOOD_TRADE is True and any(isinstance(a,dict)
            and a.get('action')in ('quote_food_for_trade','sell_for_food','buy_food')for a in actions.values()):
        base=base+'\n'+_FOOD_TRADE
        profile='conditional_shop_food_trade_v1'if profile=='base'else profile+'+conditional_shop_food_trade_v1'
    if jf_config.ITEM_ID_SHOP_FOOD_BUY is True and any(
            isinstance(a,dict) and a.get('action')=='buy_food' for a in actions.values()):
        base += '\n'+Path(__file__).with_name('item_id_food_buy_profile.txt').read_text()
        profile += '+adjacent_one_unit_food_purchase_v1'
    # NetHack3.6.7 wield.c:806-834; read.c:1362-1403. Capability routing
    # changes cached knowledge only, never legality, target choice or execution.
    if any(isinstance(a,dict) and (a.get('action')=='apply_unicorn_horn'
            or (a.get('action') in ('read','buy_identify_target','quote_identify_target')
                and items.get(a.get('identify_target'),{}).get('known_type')=='unicorn horn'))
           for a in actions.values()):
        base=base+'\n'+Path(__file__).with_name('item_id_horn_profile.txt' if improved() else 'item_id_baseline_850_horn.txt').read_text()
        profile='horn_attribute_restoration_v1'if profile=='base'else profile+'+horn_attribute_restoration_v1'
        if type(jf_config.ITEM_ID_HORN_WOUND_KNOWLEDGE) is not bool:
            raise ValueError('Invalid horn wound knowledge flag')
        if improved() and jf_config.ITEM_ID_HORN_WOUND_KNOWLEDGE:
            # do.c:1966-1995 ATEMP penalty; apply.c:1987-2008 ABASE repair.
            # Same public observations/actions: this flag changes cached rules only.
            base += Path(__file__).with_name('item_id_horn_wound_profile.txt').read_text()
            profile += '+temporary_wound_dex_v1'
    if any(isinstance(a,dict) and a.get('action')=='fund_identify'for a in actions.values()):
        base=base+'\n'+Path(__file__).with_name('item_id_asset_identify_profile.txt').read_text()
        profile='local_identify_funding_v1'if profile=='base'else profile+'+local_identify_funding_v1'
    if improved() and any(isinstance(a, dict) and a.get('action') == 'quaff'
           and items.get(a.get('letter'), {}).get('known_type') == 'gain energy'
           for a in actions.values()):
        base += '\n'+Path(__file__).with_name('item_id_gain_energy_profile.txt').read_text()
        profile += '+gain_energy_mechanics_v1'
    if jf_config.ITEM_ID_FOOD_DETECTION is True and any(
            isinstance(a,dict) and a.get('action')=='read'
            and items.get(a.get('letter'),{}).get('known_type')=='food detection'
            for a in actions.values()):
        base=base+'\n'+Path(__file__).with_name('item_id_food_detection_profile.txt').read_text()
        suffix='food_detection_acquisition_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    if any(isinstance(a,dict) and a.get('action')=='dip'
           and items.get(a.get('letter'),{}).get('known_type')=='water'
           and items.get(a.get('letter'),{}).get('public_buc')in ('uncursed','cursed')
           and items.get(a.get('water'),{}).get('known_type')=='water'
           and items.get(a.get('water'),{}).get('public_buc')=='blessed'
           for a in actions.values()):
        base=base+'\n'+_WATER_STACKS
        suffix='holy_water_stack_preparation_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # mhitu.c:1142-1177: soft helmets also block AD_DRIN head contact.
    # Fixed mechanics before the cache breakpoint; no removal ranking or authority.
    if any(isinstance(a,dict) and set(a)=={'action','letter'}
           and a.get('action')in ('wear','take_off')
           and _known_helmet(items.get(a.get('letter')))
           for a in actions.values()):
        base=base+'\n'+_HELMET_CONTACT
        suffix='helmet_brain_contact_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # potion.c:1225-1268; mhitu.c:869-910. Fixed mechanics only;
    # the executor/contract still own reagent legality and exact references.
    if any(isinstance(a,dict) and set(a)=={'action','letter','water'}
           and a.get('action')=='dip'
           and items.get(a.get('water'),{}).get('class')=='potion'
           and items.get(a.get('water'),{}).get('known_type')=='water'
           and items.get(a.get('water'),{}).get('public_buc')=='blessed'
           for a in actions.values()):
        base=base+'\n'+_REAGENT
        suffix='holy_water_and_retained_mc_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    if jf_config.ITEM_ID_FOOD_HORN is True and any(isinstance(a,dict) and a.get('action') in ('probe_food_horn','use_food_horn') for a in actions.values()):
        base=base+'\n'+_FOOD_HORN
        suffix='bounded_food_horn_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    if jf_config.ITEM_ID_GREASE is True and any(isinstance(a,dict) and (a.get('action')=='grease'
            or (a.get('action')=='read' and items.get(a.get('identify_target'),{}).get('known_type')=='can of grease'))for a in actions.values()):
        base=base+'\n'+_GREASE
        suffix='bounded_grease_preparation_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # eat.c:2826-2829 / muse.c:2165-2194: amulet upkeep and binary reflection.
    if any(isinstance(a,dict) and set(a)=={'action','letter'}
           and a.get('action')=='remove'
           and items.get(a.get('letter'),{}).get('class')=='amulet'
           and items.get(a.get('letter'),{}).get('known_type')=='amulet of reflection'
           for a in actions.values()):
        base=base+'\n'+_REFLECTION_UPKEEP
        suffix='reflection_amulet_upkeep_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # potion.c:713-729: blessed enlightenment also raises Intelligence/Wisdom.
    if any(isinstance(a,dict) and set(a)=={'action','letter'}
           and a.get('action')=='quaff'
           and items.get(a.get('letter'),{}).get('class')=='potion'
           and items.get(a.get('letter'),{}).get('known_type')=='enlightenment'
           for a in actions.values()):
        base=base+'\n'+_ENLIGHTENMENT
        suffix='enlightenment_attributes_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # engrave.c:701-706,731-738: shared responses cannot discriminate these
    # public remaining types, even with the executor's prepared dust text.
    shared_groups = ({'cancellation', 'make invisible'},
                     {'opening', 'locking', 'nothing', 'undead turning', 'probing'})
    if any(isinstance(a,dict) and set(a)=={'action','letter'}
           and a.get('action')=='engrave_wand'
           and items.get(a.get('letter'),{}).get('class')=='wand'
           and isinstance(names:=items.get(a.get('letter'),{}).get('possible_types'),list)
           and all(isinstance(name,str)for name in names) and len(set(names))>1
           and any(set(names)<=group for group in shared_groups)
           for a in actions.values()):
        base=base+'\n'+_SHARED_PROBE
        suffix='shared_engraving_information_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    elif any(isinstance(a,dict) and set(a)=={'action','letter'}
             and a.get('action')=='engrave_wand'
             and items.get(a.get('letter'),{}).get('class')=='wand'
             for a in actions.values()):
        # zap.c:2134-2143: unknown charges stay unknown on informative tests
        # too. Reuse the same fixed mechanics without adding shared-clue rules.
        base=base+'\n'+_PROBE_CHARGES
        suffix='wand_engraving_charge_uncertainty_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    if jf_config.ITEM_ID_SCOPED_ENCHANT_KNOWLEDGE is True and any(
            isinstance(a,dict)and set(a)=={'action','letter'}and a.get('action')=='read'
            and items.get(a.get('letter'),{}).get('known_type')=='enchant weapon'
            for a in actions.values()):
        base=base+'\n'+_ENCHANT
        profile='enchant_prerequisite_v2'if profile=='base'else profile+'+enchant_prerequisite_v2'
    if jf_config.ITEM_ID_BOUND_CHARGING is True and any(isinstance(a,dict)and set(a)=={'action','letter','target'}and a.get('action')=='charge'for a in actions.values()):
        marker = any(a.get('action') == 'charge' and
                     items.get(a.get('target'), {}).get('known_type') == 'magic marker'
                     for a in actions.values())
        suffix = 'bound_marker_charging_v1' if marker else 'bound_charging_v1'
        base=base+'\n'+(_MARKER_CHARGING if marker else _CHARGING)
        profile=suffix if profile=='base'else profile+'+'+suffix
    # potion.c:754-771: fruit-juice nutrition differs from its catalogue price.
    # Keep fixed mechanics in SYSTEM, only for the actual offered capability.
    if any(isinstance(a,dict) and set(a)=={'action','letter'}
           and a.get('action')=='quaff'
           and items.get(a.get('letter'),{}).get('known_type')=='fruit juice'
           for a in actions.values()):
        base=base+'\n'+_FOOD_DRINK
        suffix='fruit_juice_nutrition_v1'
        profile=suffix if profile=='base' else profile+'+'+suffix
    if jf_config.ITEM_ID_HEALING_RESERVE_CONTEXT and any(
            isinstance(a, dict) and a.get('action') == 'quaff'
            and items.get(a.get('letter'), {}).get('known_type') in
            ('healing', 'extra healing', 'full healing') for a in actions.values()):
        base += '\n' + _HEALING_RESERVE
        suffix = 'healing_reserve_comparison_v1'
        profile = suffix if profile == 'base' else profile + '+' + suffix
    # potion.c:629-635: a restore potion also repairs lost experience.
    # Route fixed cached knowledge only for an actual offered recovery action.
    history=packet.get('environment',{}).get('inventory_preparation',{}).get('public_experience_level_history',{})
    current=history.get('current_observed_level')
    highest=history.get('highest_observed_level')
    if type(current)is int and type(highest)is int and current<highest and any(
            isinstance(a,dict)and set(a)=={'action','letter'}and a.get('action')=='quaff'
            and items.get(a.get('letter'),{}).get('known_type')=='restore ability'
            for a in actions.values()):
        base=base+'\n'+_LEVEL_RECOVERY
        suffix='observed_level_recovery_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # haiku_items.py:_calm and hunger.py:meal_refusal permit partial HP.
    # This is fixed cached knowledge, not a new action or live safety override.
    if any(isinstance(a,dict)and a.get('action')=='eat'
           and set(a)in ({'action','letter'},{'action','letter','units'})
           for a in actions.values()):
        base=base+'\n'+_MEAL_CONTRACT
        suffix='offered_meal_contract_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    # potion.c:754-787 and eat.c:2819-2836: permanent blessed source
    # can avoid ring upkeep; a worn cursed ring is not automatically removed.
    if any(isinstance(a,dict)and set(a)=={'action','letter'}and a.get('action')=='quaff'
           and items.get(a.get('letter'),{}).get('known_type')=='see invisible'
           for a in actions.values()):
        base=base+'\n'+_SEE_INVISIBLE
        suffix='see_invisible_source_cost_v1'
        profile=suffix if profile=='base'else profile+'+'+suffix
    from .item_id_prerequisites import enabled as prerequisite_context_enabled
    if prerequisite_context_enabled():
        base += '\n'+Path(__file__).with_name('item_id_prerequisite_retry_profile.txt').read_text()
        profile += '+typed_prerequisites_retry_v1'
    from .item_id_general_prerequisites import enabled as general_prerequisites_enabled
    if general_prerequisites_enabled():
        base += '\n'+Path(__file__).with_name('item_id_general_prerequisites_profile.txt').read_text()
        profile += '+general_preparation_prerequisites_v1'
    from .item_id_equipment_transitions import enabled as equipment_transitions_enabled
    if equipment_transitions_enabled() and any(isinstance(a, dict) and a.get('action') == 'wear'
                                             for a in actions.values()):
        base += '\n'+Path(__file__).with_name('item_id_equipment_transition_profile.txt').read_text()
        profile += '+public_armor_transition_v1'
    from .item_id_equipment_intent import ring_intents_enabled
    if jf_config.ITEM_ID_ACCESSORY_CAPABILITY_CONTEXT is True and any(
            'capability_transition' in row for row in packet.get('decision_context', {}).get('actions', {}).values()):
        base += '\n'+Path(__file__).with_name('item_id_accessory_capability_profile.txt').read_text()
        profile += '+public_accessory_capability_v1'
    if jf_config.ITEM_ID_SHOP_ARMOR_BUY is True and any(a.get('action')=='buy_armor' for a in actions.values()):
        base += '\n'+Path(__file__).with_name('item_id_armor_acquire_profile.txt').read_text()
        profile += '+bounded_armor_acquisition_v1'
    from .item_id_weapon_state import enabled as weapon_state_enabled
    if weapon_state_enabled() and any(isinstance(a, dict) and a.get('action') == 'wield'
                                      for a in actions.values()):
        base += '\n'+Path(__file__).with_name('item_id_weapon_state_profile.txt').read_text()
        profile += '+public_active_weapon_v1'
    if ring_intents_enabled():
        base += '\n'+Path(__file__).with_name('item_id_ring_intent_profile.txt').read_text()
        profile += '+routine_ring_removal_v1'
    if jf_config.ITEM_ID_PERSISTENT_PLANS:
        if packet.get('plan_ack_contract') == 'retain_revise_clear_v1':
            from .item_id_planning import EXPLICIT_PROFILE
            from .item_id_reply_contract import leading_contract
            base = leading_contract(base, packet) + '\n' + EXPLICIT_PROFILE
            profile += '+explicit_plan_ack_v2'
        else:
            from .item_id_planning import PROFILE
            base = base.replace('Return exactly JSON ', 'Return JSON with the following required fields (inventory_plan is the only optional additional field): ',1)
            base += '\n'+PROFILE
        profile = 'persistent_inventory_plans_v4'if profile=='base'else profile+'+persistent_inventory_plans_v4'
    return base,profile

def select_system(base, packet):
    system,profile=_select_system(base,packet)
    if packet.get('inventory_plan_contract', {}).get('schema') == 'shared_public_inventory_plans_v1':
        from .item_id_plan_contract import PROFILE
        system += '\n' + PROFILE
        profile += '+shared_inventory_plans_v1'
    if jf_config.ITEM_ID_MEAL_PROGRESS:
        from .meal_progress import PROFILE
        system += '\n' + PROFILE
        profile += '+public_meal_progress_v1'
    if jf_config.ITEM_ID_PROVIDER=='deepseek':
        suffix='broker_bound_reply_v2'
        profile=suffix if profile=='base'else profile+'+'+suffix
    return system,profile+'+knowledge_'+jf_config.ITEM_ID_KNOWLEDGE_VERSION


def from_messages(base, messages):
    # Only inspect the public action menu here; the complete original contract
    # subsequently validates roles, exact SYSTEM, references and all actions.
    try:packet=json.loads(messages[1]['content'])
    except (TypeError,ValueError,IndexError,KeyError):packet=None
    return select_system(base,packet)

_CHARGING = """Bound charging (NetHack3.6.7 read.c:467-520,1531-1542):
An offered charge action selects both the noncursed charging scroll (letter) and exact known empty never-recharged wand (target) in this consultation. The executor answers only that native target prompt; it does not request a second model plan. A first noncursed recharge restores positive charges, with amount depending on wand and scroll BUC, not a universal fixed count. It consumes the scroll and increases the wand recharge count. Recharging does not identify unknown properties or uncurse a cursed wand. Compare restoring a useful missing escape/offense resource against conserving the scroll; empty does not automatically make a wand valuable. Existing nonempty reserves, target BUC, and actual supported use matter. Previously recharged wands and unknown charge counts are outside this bound action. Do not invent a recharge action for other targets or another scroll follow-up.
"""

_MARKER_CHARGING = """Bound inventory charging (NetHack3.6.7 read.c:467-520,590-625,1531-1542; write.c:229-266):
Each offered charge action selects its noncursed charging scroll and exact known empty never-recharged target in this consultation. The executor answers only that target prompt; no second legacy model plan is requested. This consumes one scroll and increases the target recharge count. A first noncursed recharge of a known noncursed marker at zero ink restores 50 ink. It does not uncurse the marker, identify anything, create paper, discover recipes or write a scroll. A later separate consultation can offer existing writing actions only if noncursed blank paper and a discovered supported recipe are actually available. Compare enabling useful writing against conserving the charging scroll: no paper, no useful recipe, or no current item need can make recharging a marker premature. An unworn inferior cursed spare alone is not the same as a welded weapon blocking a better owned weapon. Never assume a marker is empty merely because it was just found. Any offered wand target follows the first-recharge rule: positive charges restored, amount depends on wand and scroll BUC, not a universal fixed count. Recharging does not uncurse a target. Do not invent other targets, automatic writing/reading, or guaranteed later item gains.
"""
