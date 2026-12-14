"""Public situation assessment before inventory work selection.

This is an initial migration boundary, not a replacement for every legacy
combat/exploration policy. Observing is pure: no commands, model calls or
hidden engine state. Existing executors retain legality and postconditions.
"""
import os

from .command_protocol import at_command_boundary
from .glyph import Hunger
from . import jf_config


def _food_binding(proposal):
    if proposal is None:
        return None
    # Bind the collector's full public token without leaking Python/NumPy
    # representations or repeating the entire inventory in advisor context.
    import hashlib
    import json
    item, (where, text, count, hunger, inventory) = proposal
    public_token = [list(map(int, where)), text, int(count), int(hunger),
                    [[name, int(n)] for name, n in inventory]]
    return dict(item_text=item.text, position=public_token[0], count=int(count),
                public_token_sha256=hashlib.sha256(json.dumps(public_token).encode()).hexdigest())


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
    ring_enabled = jf_config.SITUATION_KNOWN_RING_PREPARATION
    if type(ring_enabled) is not bool:
        raise ValueError('Invalid known-ring situation flag')
    ring = (a.global_logic.known_ring_proposal() if ring_enabled and not blocked
            and not continuing_dig and not tool.pending
            and (jf_config.WEAR_GOOD_RINGS or os.environ.get('JF_RINGS') == '1') else None)
    floor = inv.floor_recovery.proposal()
    food = inv._calm_underfoot_food()
    from .soko_resource_preparation import owns_discretionary_inventory
    resource_owned = owns_discretionary_inventory(a,include_earth=False)
    from .soko_earth_preparation import pending_here
    earth_owned = pending_here(a)
    # Preserve the former intervention-layer order while making the actual
    # decision visible to every consumer. Each domain retains its own guards:
    # e.g. floor recovery may safely reconcile under a passive floating eye.
    if floor is not None:
        objective, reason = 'recover_owned_floor_items', 'Resume the admitted owned-item recovery before discretionary inventory work.'
    elif food is not None:
        objective, reason = 'collect_underfoot_food', 'Existing calm-food policy admits one underfoot unit before other inventory work.'
    elif meal is not None:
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
    elif earth_owned:
        objective, reason = 'resume_earth_repair', 'Reconcile the bound earth effect before further pushes or discretionary inventory changes.'
    elif resource_owned:
        objective, reason = 'resume_blocked_task_preparation', 'Finish the bound resource prerequisite and return to the original solver before discretionary item changes.'
    elif ring is not None:
        objective, reason = 'prepare_known_ring', 'Existing known-ring policy admits a bound preparation before routine milestone work.'
    else:
        objective, reason = 'continue_current_milestone', 'No temporary equipment obligation requires intervention.'
    visible = [dict(name=m[3].mname, y=int(m[1]), x=int(m[2]),
                    peaceful=bool(a.monster_tracker.peaceful_monster_mask[m[1], m[2]]))
               for m in a.get_visible_monsters()]
    inventory = [dict(ref=inv.items.get_letter(i), text=i.text, count=int(i.count))
                 for i in inv.items] if valid else None
    main = inv.items.main_hand if valid else None
    shield = inv.items.off_hand if valid else None
    floor_binding = (dict(job_id=int(floor['id']),
                          public_job=next(j for j in inv.floor_recovery.public_pending()
                                          if j['id'] == floor['id'])) if floor is not None else None)
    bindings = dict(recover_owned_floor_items=floor_binding,
                    collect_underfoot_food=_food_binding(food),
                    eat_carried_food=dict(ref=inv.items.get_letter(meal), text=meal.text,
                                         count=int(meal.count)) if meal is not None else None,
                    restore_combat_equipment=tool.public_pending())
    if earth_owned:
        owner=a.global_logic._earth_repair
        bindings['resume_earth_repair']=dict(phase=owner.job['phase'],binding=owner.job['admission']['binding'])
    if ring_enabled:
        bindings['prepare_known_ring'] = (dict(ref=inv.items.get_letter(ring), text=ring.text,
                                             count=int(ring.count), position=[int(b.y), int(b.x)])
                                          if ring is not None else None)
    ring_considered = ([dict(objective='prepare_known_ring', executable=ring is not None,
                            binding=bindings.get('prepare_known_ring'),
                            prerequisite='Existing known-ring rank, passive redundancy, equipment access and advisor intent guards; current public input and no pending tool work.',
                            completion='Existing ring executor verifies actual equipped appearance; no intrinsic or survival gain inferred.',
                            deferral='Reassess exact ref/text/count/position and higher-priority work after yielding; no unknown-ring trials.')] if ring_enabled else [])
    unfinished = dict(tool=tool.public_pending(), floor=inv.floor_recovery.public_pending())
    preparation = getattr(a.global_logic, '_resource_preparation', None)
    if preparation is not None:
        unfinished['blocked_task_preparation'] = preparation.public()
        bindings['resume_blocked_task_preparation'] = preparation.public()['active']
    resource_considered = ([dict(objective='resume_blocked_task_preparation', executable=resource_owned,
                                binding=bindings.get('resume_blocked_task_preparation'),
                                completion='Verified resource pickup and return to the bound task; solver retains clearance and push authority.',
                                deferral='Safety, food and equipment recovery may interrupt; refresh public bindings before continuing.')]
                           if preparation is not None and preparation.enabled() else [])
    from .item_id_plan_contract import enabled, progress_context
    if enabled():
        unfinished['advisor_execution'] = progress_context(a)['last_observation']
    recent = {}
    if jf_config.ITEM_ID_MEAL_PROGRESS:
        meal_progress = inv.meal_progress.public()
        if meal_progress is not None:
            recent['last_meal_progress'] = meal_progress
    control = getattr(a, '_slow_preparation', None)
    if jf_config.SLOW_MONSTER_PREPARATION and control is not None and control.last is not None:
        from copy import deepcopy
        # Public effect/uncertainty receipt for bot and inventory-advisor
        # consumers. This records use, never hidden charges or a utility score.
        recent['last_combat_item_preparation'] = deepcopy(control.last)
    if jf_config.SUSTENANCE_PLAN:
        from .sustenance_plan import get
        unfinished['sustenance'] = get(a).context()
    return dict(schema='public_inventory_situation_v1',
                observation_step=int(a.step_count), turn=int(b.time),
                hero=dict(hp=int(b.hitpoints), hpmax=int(b.max_hitpoints), hunger=int(b.hunger_state),
                          burden=int(b.carrying_capacity), nearby_mobile_hostile=threatened),
                milestone=getattr(a.global_logic.milestone,'name',str(a.global_logic.milestone)),
                command_ready=command_ready, inventory_current=valid,
                visible_monsters=visible, owned_inventory=inventory,
                equipment=dict(main_hand=main.text if main else None, shield=shield.text if shield else None),
                unfinished_work=unfinished,
                considered=[dict(objective='recover_owned_floor_items', executable=floor is not None,
                                 binding=floor_binding,
                                 prerequisite='Same public level, current inventory, safe reachable owned pile; executor verifies route/capacity.',
                                 completion='Observed owned counts restored; diagnostic physical identity is graded separately.',
                                 deferral='Retain obligation across emergency, threat, capacity or failed route.'),
                            dict(objective='collect_underfoot_food', executable=food is not None,
                                 binding=bindings['collect_underfoot_food'],
                                 prerequisite='Unchanged existing calm-food admission and feature flag.',
                                 completion='One-unit public pickup; no claim of eating or extra lifetime food.',
                                 deferral='Refuse stale floor binding, transaction ownership, threat or changed carried food.'),
                            dict(objective='eat_carried_food', executable=meal is not None,
                                 item_text=meal.text if meal is not None else None,
                                 binding=bindings['eat_carried_food'],
                                 completion='Existing meal executor observes consumption or interruption; reassess hunger afterward.',
                                 deferral='Refuse changed item binding or lost admission; preserve existing prayer/reserve rules.',
                                 admission='Existing EAT_OVER_FIGHT, Weak+, no adjacent mobile hostile, unchanged carried-meal policy.'),
                            dict(objective='restore_combat_equipment', executable=resume, blocked_by=blocked,
                                 binding=bindings['restore_combat_equipment'],
                                 completion='Reserved public gear observed equipped, or explicit supersession reconciled.',
                                 deferral='Retain reservations during unfinished digging or unsafe/input-owned state; refuse missing bindings.',
                                 pending=bool(tool.pending)),
                            dict(objective='continue_digging', executable=bool(command_ready and continuing_dig and not threatened),
                                 completion='Existing dig executor observes completion or changed site; reassess equipment obligation.',
                                 deferral='Do not restore the tool setup midway through an unfinished pit; emergencies may interrupt.'),
                            dict(objective='continue_current_milestone', executable=not blocked and not tool.pending and not resource_owned and not earth_owned)] + ring_considered + resource_considered + ([dict(objective='resume_earth_repair',executable=True,binding=bindings['resume_earth_repair'])] if earth_owned else []),
                selected_objective=objective, selected_binding=bindings.get(objective), reason=reason, **recent,
                limits=('Recovery, calm-food, urgent-meal, temporary-equipment and opt-in known-ring intervention arbitration only. '
                        if ring_enabled else 'Recovery, calm-food, urgent-meal and temporary-equipment intervention arbitration only. ') +
                       'Candidate order preserves legacy policy; expected gameplay benefit is unproven. '
                       'Hunger is public ordinal, not exact nutrition. Legacy survival/exploration selection '
                       'is not migrated; omitted opportunities remain unknown.')


def _assess_inventory_objective_fast(agent):
    """Fast-train path computing exact (selected_objective, selected_binding) without diagnostic JSON."""
    a, inv = agent, agent.inventory
    b = a.blstats
    tool = inv.tool_equipment
    owner = bool(getattr(a, '_haiku_item_transaction', False))
    input_ready = bool(not a.in_atom_operation and not any(a.last_observation['misc'])
                       and at_command_boundary(a))
    command_ready = input_ready and not owner
    valid = bool(inv.items._inventory_valid)
    floor = inv.floor_recovery.proposal()
    if floor is not None:
        floor_binding = dict(
            job_id=int(floor['id']),
            public_job=next(j for j in inv.floor_recovery.public_pending() if j['id'] == floor['id']),
        )
        return {'selected_objective': 'recover_owned_floor_items', 'selected_binding': floor_binding}
    food = inv._calm_underfoot_food()
    if food is not None:
        return {'selected_objective': 'collect_underfoot_food', 'selected_binding': _food_binding(food)}
    meal = (a.carried_meal_proposal() if input_ready and valid and jf_config.EAT_OVER_FIGHT
            and b.hunger_state >= Hunger.WEAK and not a._mobile_hostile_adjacent() else None)
    if meal is not None:
        return {
            'selected_objective': 'eat_carried_food',
            'selected_binding': dict(ref=inv.items.get_letter(meal), text=meal.text, count=int(meal.count)),
        }
    if not command_ready:
        return {'selected_objective': 'finish_current_input', 'selected_binding': None}
    if not valid:
        return {'selected_objective': 'refresh_public_inventory', 'selected_binding': None}
    if a._mobile_hostile_adjacent(radius=2):
        return {'selected_objective': 'survival_response', 'selected_binding': None}
    if a.character.prop.blind or a.character.prop.hallu or a.character.prop.polymorph:
        return {'selected_objective': 'defer_inventory_change', 'selected_binding': None}
    if tool.pending and tool.awaiting_pit_continuation():
        return {'selected_objective': 'continue_digging', 'selected_binding': None}
    if tool.eligible():
        return {'selected_objective': 'restore_combat_equipment', 'selected_binding': tool.public_pending()}
    if tool.pending:
        return {'selected_objective': 'reconcile_equipment_plan', 'selected_binding': None}
    from .soko_earth_preparation import pending_here
    if pending_here(a):
        eo = a.global_logic._earth_repair
        return {
            'selected_objective': 'resume_earth_repair',
            'selected_binding': dict(phase=eo.job['phase'], binding=eo.job['admission']['binding']),
        }
    from .soko_resource_preparation import owns_discretionary_inventory
    if owns_discretionary_inventory(a, include_earth=False):
        prep = getattr(a.global_logic, '_resource_preparation', None)
        return {
            'selected_objective': 'resume_blocked_task_preparation',
            'selected_binding': prep.public()['active'] if prep is not None else None,
        }
    ring_enabled = jf_config.SITUATION_KNOWN_RING_PREPARATION
    if type(ring_enabled) is not bool:
        raise ValueError('Invalid known-ring situation flag')
    if ring_enabled and (jf_config.WEAR_GOOD_RINGS or os.environ.get('JF_RINGS') == '1'):
        ring = a.global_logic.known_ring_proposal()
        if ring is not None:
            return {
                'selected_objective': 'prepare_known_ring',
                'selected_binding': dict(
                    ref=inv.items.get_letter(ring), text=ring.text,
                    count=int(ring.count), position=[int(b.y), int(b.x)],
                ),
            }
    return {'selected_objective': 'continue_current_milestone', 'selected_binding': None}


def assess_and_record(agent, trigger):
    if getattr(agent, '_env_fast_train', False):
        return _assess_inventory_objective_fast(agent)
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
