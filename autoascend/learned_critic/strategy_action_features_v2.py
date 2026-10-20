"""v2 preserves requested meal units; v1 artifacts remain immutable."""
from .strategy_action_features import action_vector as v1_action_vector, candidates
from .strategy_features import vectorize
VERSION='public_strategy_action_features_v2'

def action_vector(inputs,action):
    out=v1_action_vector(inputs,action)
    item=action.get('item_action') if action.get('action')=='item' else None
    if item and item.get('action')=='eat':
        # Missing units means one only in the documented legacy item executor.
        units=item.get('units',1)
        valid=isinstance(units,int) and not isinstance(units,bool) and units>0
        out['meal.requested_units.known']=float(valid)
        if valid:out['meal.requested_units']=float(units)
    return out

def decision_vectors(inputs):
    return {'state':vectorize(inputs),'actions':{key:action_vector(inputs,a) for key,a in candidates(inputs)}}
