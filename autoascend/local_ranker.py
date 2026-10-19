"""Dependency-free bounded scorer. No runtime hook or default activation yet."""
import math

KINDS=('continue_bot','forage','travel','take_stair','eat','wear','take_off','put_on','remove','wield','inspect_buc','read','quaff','drop')
CONTEXT=('bias','hp_fraction','hunger','xl','ac','time_10000','food_count','food_count_known','food_target_count','food_target_count_known')
DETAILS=('nutrition_known','nutrition_1000','meal_refused','armor_delta_known','armor_ac_benefit','armor_estimated_enchantment','target_distance_known','target_distance','target_food','target_up','target_down','item_reference_known','item_worn','item_public_cursed','armor_fact_known','armor_slot','armor_mc','armor_ac_contribution','item_public_buc_known')
FEATURES=tuple(f'{kind}:{name}' for kind in KINDS for name in CONTEXT)+DETAILS
VERSION=3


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
    # Candidate-specific public facts; same-verb alternatives must not collapse.
    detail={name:0. for name in DETAILS}
    item=action.get('item_action') or {};ref=item.get('letter')
    if ref is not None:
        known=next((i for i in packet.get('inventory',[]) if i.get('ref')==ref),{})
        text=known.get('text','')
        detail['item_reference_known']=float(bool(known))
        detail['item_worn']=float(any(tag in text for tag in ('(being worn)','(on left hand)','(on right hand)')))
        detail['item_public_cursed']=float('cursed' in text.split())
        armor_fact=next((f for f in pc.get('public_armor_comparisons',[]) if f.get('ref')==ref),{})
        if armor_fact:
            detail['armor_fact_known']=1.
            detail['item_public_buc_known']=float(armor_fact.get('public_buc') in ('blessed','uncursed','cursed'))
            for feature,key in (('armor_slot','slot'),('armor_mc','armor_mc'),('armor_ac_contribution','ac_contribution')):
                if isinstance(armor_fact.get(key),(int,float)):detail[feature]=float(armor_fact[key])/10.
    if kind=='eat':
        food=next((f for f in pc.get('hunger_planning',{}).get('food',[]) if f.get('ref')==ref),{})
        nutrition=food.get('base_nutrition_per_full_unit')
        if isinstance(nutrition,(int,float)):
            detail['nutrition_known']=1.;detail['nutrition_1000']=nutrition/1000.
        detail['meal_refused']=float(bool(food.get('meal_refusal')))
    if kind=='wear':
        armor=next((f for f in pc.get('public_armor_comparisons',[]) if f.get('ref')==ref),{})
        delta=armor.get('ac_delta_if_worn')
        if isinstance(delta,(int,float)) and not armor.get('replacement_unknown',True):
            detail['armor_delta_known']=1.;detail['armor_ac_benefit']=-delta/10.
            detail['armor_estimated_enchantment']=float(bool(armor.get('ac_estimate_assumes_plus_zero')))
    if kind in ('travel','take_stair'):
        target=packet.get('targets',{}).get(action.get('target_id'),{})
        pos=target.get('position_yx');hero_pos=hero.get('position_yx')
        if isinstance(pos,list) and len(pos)==2 and isinstance(hero_pos,list) and len(hero_pos)==2:
            detail['target_distance_known']=1.
            detail['target_distance']=max(abs(pos[0]-hero_pos[0]),abs(pos[1]-hero_pos[1]))/100.
        detail['target_food']=float(target.get('kind')=='food')
        detail['target_up']=float(target.get('direction')=='<')
        detail['target_down']=float(target.get('direction')=='>')
    values=[detail[name] for name in DETAILS]
    if not all(math.isfinite(v) for v in values):raise ValueError('nonfinite candidate facts')
    result[len(KINDS)*len(CONTEXT):]=values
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
    # Ambiguous best alternatives abstain rather than hiding a representation gap.
    best=max(s for s,_ in scores)
    winners=[key for s,key in scores if abs(s-best)<=1e-12]
    return winners[0] if len(winners)==1 else None


def action_kind(action):
    return (action.get('item_action') or {}).get('action') if action.get('action')=='item' else action.get('action')


def rank_supported(packet,current_snapshot_id,model,*,decision_domain):
    """Empirical training-range guard, NOT a statistical confidence certificate.

    Caller must own the named subtask; this never authorizes an all-strategy
    override. Unsupported actions return to the ordinary controller.
    """
    support=model.get('support',{})
    if not decision_domain or decision_domain!=support.get('domain'):return None
    bounds=support.get('by_action_kind',{})
    if not isinstance(bounds,dict):return None
    eligible={}
    try:
        for key,action in packet.get('legal_actions',{}).items():
            bound=bounds.get(action_kind(action))
            if not isinstance(bound,dict):continue
            x=vector(packet,action);lo=bound['min'];hi=bound['max']
            if len(lo)!=len(x) or len(hi)!=len(x):return None
            if not all(math.isfinite(a) and math.isfinite(b) and a<=b for a,b in zip(lo,hi)):return None
            if all(a-1e-9<=v<=b+1e-9 for a,v,b in zip(lo,x,hi)):eligible[key]=action
    except (KeyError,TypeError,ValueError,OverflowError):return None
    if not eligible or not any(action_kind(a)=='continue_bot' for a in eligible.values()):return None
    return rank(dict(packet,legal_actions=eligible),current_snapshot_id,model)
