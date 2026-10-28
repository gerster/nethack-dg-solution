"""Public situation assessment before inventory work selection.

This is an initial migration boundary, not a replacement for every legacy
combat/exploration policy. Observing is pure: no commands, model calls or
hidden engine state. Existing executors retain legality and postconditions.
"""
from .command_protocol import at_command_boundary
from .glyph import Hunger
from . import jf_config


def assess_inventory_situation(agent):
    a, inv = agent, agent.inventory
    b = a.blstats
    tool = inv.tool_equipment
    owner = bool(getattr(a, '_haiku_item_transaction', False))
    input_ready = bool(not a.in_atom_operation and not any(a.last_observation['misc'])
                       and at_command_boundary(a))
    command_ready = input_ready and not owner
    valid = bool(inv.items._inventory_valid)
    threatened = bool(a._mobile_hostile_adjacent(radius=2))
    impaired = bool(a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph)
    continuing_dig = bool(tool.pending and tool.awaiting_pit_continuation()) if valid else None
    blocked = []
    if not command_ready:blocked.append('input_continuation_or_owned_operation')
    if not valid:blocked.append('inventory_not_current')
    if threatened:blocked.append('nearby_mobile_hostile')
    if impaired:blocked.append('impaired_item_binding')
    resume = bool(not blocked and tool.eligible())
    # Reuse exactly the former EAT_OVER_FIGHT admission. A meal may
    # interrupt routine ownership just as it did in the legacy survival layer.
    meal = (a.carried_meal_proposal() if input_ready and valid and jf_config.EAT_OVER_FIGHT
            and b.hunger_state >= Hunger.WEAK and not a._mobile_hostile_adjacent() else None)
    if meal is not None:
        objective, reason = 'eat_carried_food', 'Existing urgent-meal policy admits a carried meal before equipment preparation.'
    elif not command_ready:
        objective, reason = 'finish_current_input', 'Preserve the current command/operation before choosing new work.'
    elif not valid:
        objective, reason = 'refresh_public_inventory', 'Equipment evidence is stale; do not act on old references.'
    elif threatened:
        objective, reason = 'survival_response', 'Existing emergency/combat controller must resolve the visible threat.'
    elif impaired:
        objective, reason = 'defer_inventory_change', 'Current observations cannot safely bind an equipment action.'
    elif continuing_dig:
        objective, reason = 'continue_digging', 'The pit is unfinished; preserve the digging setup and reserved combat gear.'
    elif resume:
        objective, reason = 'restore_combat_equipment', 'Temporary tool use ended; restore the reserved setup before disposing of inventory.'
    elif tool.pending:
        objective, reason = 'reconcile_equipment_plan', tool.reason or 'Restoration is pending but has no currently executable step.'
    else:
        objective, reason = 'continue_current_milestone', 'No temporary equipment obligation requires intervention.'
    visible = [dict(name=m[3].mname, y=int(m[1]), x=int(m[2]),
                    peaceful=bool(a.monster_tracker.peaceful_monster_mask[m[1], m[2]]))
               for m in a.get_visible_monsters()]
    inventory = [dict(ref=inv.items.get_letter(i), text=i.text, count=int(i.count))
                 for i in inv.items] if valid else None
    main = inv.items.main_hand if valid else None
    shield = inv.items.off_hand if valid else None
    return dict(schema='public_inventory_situation_v1',
                observation_step=int(a.step_count), turn=int(b.time),
                hero=dict(hp=int(b.hitpoints), hpmax=int(b.max_hitpoints), hunger=int(b.hunger_state),
                          burden=int(b.carrying_capacity), nearby_mobile_hostile=threatened),
                milestone=getattr(a.global_logic.milestone,'name',str(a.global_logic.milestone)),
                command_ready=command_ready, inventory_current=valid,
                visible_monsters=visible, owned_inventory=inventory,
                equipment=dict(main_hand=main.text if main else None, shield=shield.text if shield else None),
                unfinished_work=dict(tool=tool.public_pending(), floor=inv.floor_recovery.public_pending()),
                considered=[dict(objective='eat_carried_food', executable=meal is not None,
                                 item_text=meal.text if meal is not None else None,
                                 admission='Existing EAT_OVER_FIGHT, Weak+, no adjacent mobile hostile, unchanged carried-meal policy.'),
                            dict(objective='restore_combat_equipment', executable=resume, blocked_by=blocked,
                                 pending=bool(tool.pending)),
                            dict(objective='continue_digging', executable=bool(command_ready and continuing_dig and not threatened)),
                            dict(objective='continue_current_milestone', executable=not blocked and not tool.pending)],
                selected_objective=objective, reason=reason,
                limits='Inventory-work arbitration only. Hunger is public ordinal, not exact nutrition. '
                       'Legacy survival/exploration selection is not migrated; omitted opportunities remain unknown.')


def assess_and_record(agent, trigger):
    result = assess_inventory_situation(agent)
    agent._inventory_situation = result
    # Log decisions when their causal basis changes, not every callback/key.
    signature = (result['selected_objective'], result['reason'],
                 result['equipment']['main_hand'], result['equipment']['shield'],
                 repr(result['unfinished_work']))
    if (result['command_ready'] and
            getattr(agent, '_last_inventory_situation_signature', None) != signature):
        agent._last_inventory_situation_signature = signature
        import json
        agent.log('SITUATION inventory decision ' + json.dumps(dict(trigger=trigger, **result), sort_keys=True))
    return result
