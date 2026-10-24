"""Player-public consultation coverage, independent of execution authority.

A prospective menu is a capability observation, never a recommendation or a
claim of a missed useful action. Engine inventory/menu semantics remain those
of NetHack3.6.7 invent.c:2292-2312 and read.c:1482-1506. No commands, BFS,
randomness, provider calls or hidden engine state belong in this observer.
"""
import hashlib
import json
from . import jf_config


def enabled():
    return bool(jf_config.ITEM_ID_OPPORTUNITY_AUDIT and
                (jf_config.GEMINI_ITEM_ID or jf_config.ITEM_ID_OBSERVE))


def _public(agent):
    observation=agent._observation
    if observation is None:return dict(available=False)
    inventory=[dict(ref=chr(int(k)),text=bytes(v).split(b'\0')[0].decode('latin1'))
               for k,v in zip(observation['inv_letters'],observation['inv_strs']) if k]
    bl=agent.blstats;items=agent.inventory.items
    hostile=agent.monster_tracker.monster_mask & ~agent.monster_tracker.peaceful_monster_mask
    return dict(available=True,inventory=inventory,
                inventory_sha256=hashlib.sha256(json.dumps(inventory,sort_keys=True).encode()).hexdigest(),
                time=int(bl.time),step=int(agent.step_count),
                position=[int(bl.dungeon_number),int(bl.level_number),int(bl.y),int(bl.x)],
                hp=int(bl.hitpoints),hpmax=int(bl.max_hitpoints),hunger=int(bl.hunger_state),
                condition=int(bl.prop_mask),input_flags=[bool(x)for x in observation['misc']],
                visible_tracked_hostiles=int(hostile.sum()),
                inventory_valid=bool(getattr(items,'_inventory_valid',True)),
                inventory_refreshing=bool(getattr(items,'_refreshing',False)),
                atomic_operation=bool(agent.in_atom_operation),
                blind=bool(agent.character.prop.blind),
                polymorphed=bool(agent.character.prop.polymorph))


def record(agent,phase,trace, *, force=False):
    """Change records plus 100-turn heartbeats; exact invocation totals at flush.

    Audit state is private to diagnostics and never enters snapshots/prompts.
    A diagnostic failure is explicit UNKNOWN, never a false eligibility result.
    """
    if not enabled():return
    try:
        public=_public(agent)
        key_public={k:v for k,v in public.items() if k not in
                    ('inventory','time','step','position','hp','hpmax')}
        key_public['branch']=public.get('position',[None])[0]
        key_public['below_half_hp']=public.get('hp',0)<.5*public.get('hpmax',0)
        key_trace={k:v for k,v in trace.items() if k!='snapshot_id'}
        key=json.dumps([key_public,key_trace],sort_keys=True)
        state=agent.__dict__.setdefault('_inventory_opportunity_audit',{})
        entry=state.setdefault(phase,dict(total=0,since_record=0,last_turn=-10**9,key=None))
        entry['total']+=1;entry['since_record']+=1
        entry['last_public']=public;entry['last_trace']=dict(trace)
        turn=public.get('time',0)
        if not force and entry['key']==key and turn-entry['last_turn']<100:return
        row=dict(schema=1,phase=phase,trace=trace,public=public,
                 evaluations_since_previous_record=entry['since_record'],
                 suppressed_evaluations_of_previous_record=entry['since_record']-1,
                 cumulative_evaluations=entry['total'],
                 scope='Player-public capability/gate observation, not proof of usefulness or permission to execute.')
        agent.log('ITEM_ID opportunity '+json.dumps(row,sort_keys=True))
        entry.update(key=key,last_turn=turn,since_record=0)
    except Exception as exc:
        # The observer must not break a command protocol or change strategy.
        # Do not label its failure as an unavailable/empty legal menu.
        try:agent.log('ITEM_ID opportunity_error '+json.dumps(dict(phase=phase,error_type=type(exc).__name__)))
        except Exception:pass


def observe(agent):
    """Independent coherent command-boundary view, before strategy callbacks.

    It records opportunities even when the advisor strategy's timer/priority
    does not enter prepare(). Before advisor initialization capability coverage
    remains UNKNOWN; diagnostics never create the live controller early.
    """
    if not enabled():return
    advisor=agent.global_logic.__dict__.get('_item_id_advisor')
    trace={}
    try:
        items=agent.inventory.items
        if getattr(items,'_refreshing',False) or not getattr(items,'_inventory_valid',True):
            trace['outcome']='inventory_refresh_incomplete'
        elif advisor is None:trace['outcome']='controller_not_initialized'
        elif advisor.handoff.active is not None:trace['outcome']='execution_in_progress'
        else:
            # Use the same proposal construction and safety guards as the bot.
            # Counterfactual proposals never leave this diagnostic scope.
            with agent.disallow_step_calling():
                advisor._prepare(shadow=True,trace=trace,inspect_schedule=True)
        record(agent,'public_boundary',trace)
    except Exception as exc:
        record(agent,'public_boundary',dict(outcome='diagnostic_error',error_type=type(exc).__name__))


def flush(agent):
    if not enabled():return
    try:
        phases=[dict(phase=phase,cumulative_evaluations=entry['total'],
                trailing_evaluations=entry['since_record'],last_public=entry.get('last_public'),
                last_trace=entry.get('last_trace'))
                for phase,entry in agent.__dict__.get('_inventory_opportunity_audit',{}).items()]
        # One line closes every phase together; process teardown must not leave
        # only the first of several individually emitted phase summaries.
        agent.log('ITEM_ID opportunity_end '+json.dumps(dict(schema=2,phases=phases),sort_keys=True))
    except Exception as exc:
        try:agent.log('ITEM_ID opportunity_error '+json.dumps(dict(phase='flush',error_type=type(exc).__name__)))
        except Exception:pass
