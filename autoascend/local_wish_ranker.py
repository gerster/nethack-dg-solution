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


def public_facts(agent):
    """Read existing public inventory only. No refresh, oracle, steps or API."""
    from . import objects as O
    from .item import Item
    if agent.character.prop.polymorph or agent.character.prop.hallu:return None
    items=list(agent.inventory.items)
    worn=[i for i in items if i.equipped]
    # Jewelry, ambiguous equipped types, and nonstandard weapons are unmodeled.
    for i in worn:
        if not i.is_unambiguous():return None
        if not i.is_armor() and i.object.name not in ('long sword','dagger'):return None
        if not i.is_armor() and ('named' in i.text or 'called' in i.text):return None
    def slot(sub):return next((i for i in worn if i.is_armor() and i.object.sub==sub),None)
    def cursed(i):
        if i is None:return False
        return True if i.status==Item.CURSED else False if i.status in (Item.UNCURSED,Item.BLESSED) else None
    body,cloak=slot(O.ARM_SUIT),slot(O.ARM_CLOAK)
    replacement=any(i.is_unambiguous() and i.object.name=='dwarvish mithril-coat' and not i.equipped for i in items)
    # Replacement BUC must be public; carried unknown/known-cursed armor is not trained support.
    if replacement:
        replacement=any(i.is_unambiguous() and i.object.name=='dwarvish mithril-coat' and not i.equipped and i.status in (Item.UNCURSED,Item.BLESSED)for i in items)
    facts=dict(body_cursed=cursed(body),cloak_cursed=cursed(cloak),replacement_available=replacement,mr_covered=any(getattr(i.object,'power',None)==O.ANTIMAGIC for i in worn))
    return facts


def wish_at_prompt(agent,path):
    """Opt-in local artifact; rederive current facts at the native prompt only."""
    import hashlib,json
    from pathlib import Path
    if 'For what do you wish?' not in (agent.single_message or '')+(agent.message or ''):return None
    facts=public_facts(agent)
    if facts is None:return None
    try:
        data=Path(path).read_bytes();model=json.loads(data);action=choose(model,facts)
    except (OSError,ValueError,TypeError):return None
    if action is None:return None
    texts=dict(gdsm='blessed greased +2 gray dragon scale mail',cloak_mr='blessed greased +2 cloak of magic resistance',remove_curse='blessed scroll of remove curse')
    agent.log('LOCAL_WISH '+json.dumps(dict(sha256=hashlib.sha256(data).hexdigest(),facts=facts,selected=action),sort_keys=True))
    return texts[action]
