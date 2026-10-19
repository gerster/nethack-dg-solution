"""Offline-only wish scorer; explicit public facts, no default/runtime activation.

Native evidence: local_wish_armor_native_v2/v4. Mechanics: objects.c:469-471,
read.c:1269-1335, do_wear.c:1830-1837 and 2374-2379 layering. No outcome/identity features.
"""
import math
ACTIONS=('gdsm','cloak_mr','remove_curse')
FACTS=('body_cursed','cloak_cursed','replacement_available','mr_covered')
FEATURES=tuple(f'{a}:{f}'for a in ACTIONS for f in ('bias',)+FACTS)

def vector(facts,action):
    if action not in ACTIONS or any(type(facts.get(k))is not bool for k in FACTS):
        raise ValueError('unknown public fact or action')
    out=[0.]*len(FEATURES);i=ACTIONS.index(action)*(len(FACTS)+1)
    out[i:i+len(FACTS)+1]=[1.]+[float(facts[k])for k in FACTS]
    return out

def choose(model,facts):
    """Unseen context, unknown facts or tied choices abstain. Never infer unknown=False."""
    try:
        signature=[facts[k]for k in FACTS]
        if any(type(v)is not bool for v in signature):return None
        if signature not in model['supported_contexts']:return None
        if model['features']!=list(FEATURES):return None
        weights=model['weights']
        if len(weights)!=len(FEATURES)or not all(math.isfinite(w)for w in weights):return None
        scores={a:sum(x*w for x,w in zip(vector(facts,a),weights))for a in ACTIONS}
        ordered=sorted(scores,key=scores.get,reverse=True)
        if scores[ordered[0]]-scores[ordered[1]]<model['minimum_margin']:return None
        return ordered[0]
    except (KeyError,TypeError,ValueError):return None
