"""Public acquisition facts, not engine truth or a new corpse safety policy.

Existing controller acceptance is contextual and conservative; cached object
presence and unknown native age remain unknown. No BFS/commands/cache writes.
"""
from .glyph import MON

def target_food_facts(agent,targets):
    lv=agent.current_level();now=int(agent.blstats.time);result={}
    for identity,target in targets.items():
        if target.get('kind')!='food':continue
        pos=tuple(target.get('position_yx',()))
        if len(pos)!=2 or list(target.get('level_key',()))!=list(lv.key()):continue
        histories=lv.corpses_to_eat.get(pos,{})
        records=[]
        for mid,observed in sorted(histories.items()):
            # The ordinary controller uses -10000 as missing-history sentinel.
            known=isinstance(observed,(int,float)) and 0<observed<=now
            records.append(dict(monster_id=int(mid),public_monster_name=MON.permonst(mid).mname,observation_turn=int(observed)if known else None,elapsed_since_public_record=now-int(observed)if known else None,current_controller_accepts=bool(agent._is_corpse_editable(mid,observed))if known else None))
        result[identity]=dict(cached_texts=list(target.get('public_texts',[])),presence_proved=bool(target.get('presence_proved',False)),corpse_records=records,acquisition_required=True,limits='Public position/species history only; records do not bind a unique current corpse. Controller acceptance is not proven native edibility or route safety. No record means UNKNOWN, not no corpse/food. Travel does not pick up/eat.')
    return result
