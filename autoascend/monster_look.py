"""Explicit diagnostic extension: bounded native far-look, public receipts only.
Not enabled in the live item scheduler. Source: pager.c:277-319, 397-446.
"""
import re
import nle.nethack as nh


def collect_monster_looks(agent, limit=4):
    """Query displayed monsters; retain exact text without inventing hidden state."""
    if agent.character.prop.hallu or any(agent._observation['misc']):
        return {'skipped': 'hallucination or pending native prompt', 'observations': []}
    candidates=[]
    py,px=int(agent.blstats.y),int(agent.blstats.x)
    for y,row in enumerate(agent._observation['glyphs']):
        for x,g in enumerate(row):
            if (y,x)!=(py,px) and (nh.glyph_is_monster(int(g)) or nh.glyph_is_pet(int(g))):
                candidates.append((max(abs(y-py),abs(x-px)),y,x,int(g)))
    out=[]
    def signature():
        ob=agent._observation
        return (int(agent.blstats.time),int(agent.blstats.y),int(agent.blstats.x),
                int(agent.blstats.hitpoints),int(agent.blstats.gold),
                ob['inv_letters'].tobytes(),ob['inv_strs'].tobytes())
    for _,y,x,g in sorted(candidates)[:min(max(limit,0),8)]:
        before=signature()
        text=agent.farlook(y,x)
        stable=(signature()==before and int(agent._observation['glyphs'][y,x])==g
                and not any(agent._observation['misc']))
        row={'position':[y,x],'glyph':g,'turn':int(agent.blstats.time),
             'native_text':text,'stable_public_state':stable,
             'scope':'Public description only; no exact HP, charges or sleep inference'}
        if stable:
            # Absence of a peaceful label alone is not proof of hostility.
            attitude=re.search(r'\((?:tail of (?:a )?)?(tame|peaceful) ',text)
            row['explicit_attitude']=attitude[1] if attitude else None
            row['explicit_relations']=[v for v in ('holding you','being held','swallowing you','engulfing you','leashed to you','trapped in') if v in text]
        out.append(row)
        if not stable:break
    return {'observations':out,'limit':min(max(limit,0),8)}
