"""Support mask precedes learned ranking; legality still belongs to executor.

Supported action identities must come from measured complete-return training
records. Scores are not confidence estimates or authorization to extrapolate.
"""
import math


def action_identity(choice):
    kind=choice.get('action')
    if kind=='item':return 'item/'+str((choice.get('item_action') or {}).get('action'))
    return str(kind)


def select(menu,scores,supported):
    fallback=next((k for k,a in menu.items() if a.get('action')=='continue_bot'),None)
    if fallback is None:raise ValueError('No controller fallback in legal menu')
    if not isinstance(supported,(list,tuple,set)) or 'continue_bot' not in supported:raise ValueError('Explicit measured support required')
    allowed={k for k,a in menu.items() if action_identity(a) in supported}
    ranked=[]
    for key in allowed:
        value=scores.get(key)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            return {'selected':fallback,'reason':'missing/nonfinite supported score','masked':sorted(set(menu)-allowed)}
        ranked.append((key,value))
    # Stable ties prefer continuing, independent of menu serialization order.
    best=max(ranked,key=lambda pair:(pair[1],pair[0]==fallback,pair[0]))[0]
    return {'selected':best,'reason':'supported legal maximum','masked':sorted(set(menu)-allowed)}
