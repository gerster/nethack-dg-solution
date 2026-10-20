"""Action-conditioned public context; no outcome, seed, ID or diagnostic inputs."""
from .strategy_action_features_v2 import action_vector as previous
from .strategy_features import vectorize
VERSION='public_strategy_action_features_v3'


def action_vector(inputs,action):
    out=previous(inputs,action)
    state=vectorize(inputs)
    # Cross action identity with known public strategic context. These permit
    # opposite preferences at different hunger/health/progression states.
    tags={k:v for k,v in out.items() if k.startswith(('action=','item_action='))}
    prefixes=('hero.hunger','hero.hp_fraction','hero.hp_missing','hero.xl','level.depth','objective=','hunger.','food_accessible.','food_in_checked_bags.','unchecked_or_locked_bags.')
    for tag,value in tags.items():
        for name,context in state.items():
            if name.startswith(prefixes):out['context/'+tag+'/'+name]=value*context
    # Target identifiers are joins only. Encode declared public facts, not IDs.
    targets=inputs.get('observation',{}).get('targets') or {}
    target=targets.get(action.get('target_id'),{}) if isinstance(targets,dict) else {}
    out['target.binding_known']=float(bool(target))
    for name in ('kind','direction'):
        value=target.get(name)
        if isinstance(value,str):out['target.'+name+'='+value]=1.
    if type(target.get('hero_on_target')) is bool:out['target.hero_on_target']=float(target['hero_on_target'])
    return out
