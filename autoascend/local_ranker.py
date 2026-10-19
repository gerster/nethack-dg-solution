"""Dependency-free bounded scorer. No runtime hook or default activation yet."""
import math

KINDS=('continue_bot','forage','travel','take_stair','eat','wear','take_off','put_on','remove','wield','inspect_buc','read','quaff','drop')
CONTEXT=('bias','hp_fraction','hunger','xl','ac','time_10000','food_count','food_count_known','food_target_count','food_target_count_known')
FEATURES=tuple(f'{kind}:{name}' for kind in KINDS for name in CONTEXT)
VERSION=1


def vector(packet,action):
    """Public allowlist only. Outcomes/source IDs/after-state never consulted."""
    hero=packet['hero']
    kind=action.get('action')
    if kind=='item':kind=(action.get('item_action')or{}).get('action')
    if kind not in KINDS:raise ValueError('unsupported action kind')
    pc=packet.get('controller',{}).get('public_context',{})
    context=(1.,float(hero['hp'])/max(1.,float(hero['hpmax'])),float(hero['hunger']),float(hero['xl']),float(hero['armor_class']),float(hero['time'])/10000.,float(len(pc.get('food_accessible',[]))),float('food_accessible' in pc),float(sum(t.get('kind')=='food' for t in packet.get('targets',{}).values())),float('targets' in packet))
    if not all(math.isfinite(x) for x in context):raise ValueError('nonfinite context')
    result=[0.]*len(FEATURES);offset=KINDS.index(kind)*len(CONTEXT)
    result[offset:offset+len(CONTEXT)]=context
    return result


def rank(packet,current_snapshot_id,model):
    """Return a legal menu ID or abstain. Executor must still recheck native state."""
    if not current_snapshot_id or packet.get('snapshot_id')!=current_snapshot_id:return None
    ready=packet.get('readiness',{})
    if not ready.get('calm') or not ready.get('normal_input') or not ready.get('inventory_valid'):return None
    if model.get('schema')!=VERSION or model.get('features')!=list(FEATURES):return None
    weights=model.get('weights',[])
    if len(weights)!=len(FEATURES) or any(not isinstance(w,(int,float)) or not math.isfinite(w) for w in weights):return None
    menu=packet.get('legal_actions')
    if not isinstance(menu,dict) or not menu:return None
    scores=[]
    try:
        for key,action in menu.items():
            x=vector(packet,action)
            score=sum(w*v for w,v in zip(weights,x))
            if not math.isfinite(score):return None
            scores.append((score,key))
    except (KeyError,TypeError,ValueError,OverflowError):return None
    # Stable menu order breaks ties. No absent action can be manufactured.
    return max(scores,key=lambda p:p[0])[1]
