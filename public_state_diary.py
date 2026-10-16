"""Sparse, lossless public inventory/state transitions; never engine truth or policy input."""
import json
from pathlib import Path

class PublicStateDiary:
    def __init__(self, directory, pid, game):
        self.path=Path(directory)/f'player-diary-{pid}-{game}.jsonl'
        self.latest=Path(directory)/f'player-state-{pid}-{game}.json'
        self.previous=None;self.last_checkpoint=-50;self.last_action=None;self.last_knowledge=None

    @staticmethod
    def text(value):
        return bytes(value).split(b'\0')[0].decode('latin-1').strip()

    def observe(self, obs, next_action, steps, intrinsics=(), knowledge=None):
        b=obs['blstats'];t=int(b[20]);normal=not any(bool(x)for x in obs['misc'])
        inv={chr(int(ref)):self.text(text)for ref,text in zip(obs['inv_letters'],obs['inv_strs'])if ref and self.text(text)}
        state=dict(t=t,x=int(b[0]),y=int(b[1]),hp=int(b[10]),hpmax=int(b[11]),depth=int(b[12]),gold=int(b[13]),ac=int(b[16]),xl=int(b[18]),hunger=int(b[21]),dnum=int(b[23]),dlevel=int(b[24]),condition=int(b[25]),carrying_capacity=int(b[22]),strength=int(b[3]),dexterity=int(b[4]),constitution=int(b[5]),intrinsics=sorted(intrinsics),normal_input=normal,input_flags=[bool(x)for x in obs['misc']],cursor=[int(x)for x in obs['tty_cursor']])
        message=self.text(obs['message']);previous=self.previous;changes=[];reasons=[]
        if previous:
            old=previous['inventory']
            changes=[dict(ref=ref,before=old.get(ref),after=inv.get(ref))for ref in sorted(old.keys()|inv.keys())if old.get(ref)!=inv.get(ref)]
            if changes:reasons.append('inventory_reference_change')
            for field in ('hp','hpmax','ac','condition','intrinsics','dnum','dlevel','xl','hunger','carrying_capacity','strength','dexterity','constitution','normal_input','input_flags'):
                if previous['state'][field]!=state[field]:reasons.append(field+'_change')
            oldhp=previous['state']['hp']/max(1,previous['state']['hpmax']);hp=state['hp']/max(1,state['hpmax'])
            if int(oldhp*4)!=int(hp*4):reasons.append('hp_quartile_change')
        else:reasons.append('initial')
        if message and (not previous or message!=previous['message']):reasons.append('public_message')
        if t>=self.last_checkpoint+50:
            reasons.append('checkpoint');self.last_checkpoint=t
        # Include explicit consequential messages even if inventory refresh comes later.
        cues=('crumbles','turns to dust','disintegrate','vanish','stole','steals','rusts','corrodes','rots','burns','break out of','armor falls','feel healthy','little sick','feel clumsy','feel cooler','feel warmer')
        if message and (not previous or message!=previous['message']) and any(cue in message for cue in cues):reasons.append('consequential_message')
        record=dict(schema=1,scope='Public observations only; refs are mutable, causes are not inferred from disappearance. Previous action is an arena action index; current observation precedes next action. normal_input means native flags clear only: unflagged getpos can still be active.',steps=steps,state=state,inventory=inv,message=message,previous_action_index=self.last_action,next_action_index=int(next_action),bot_public_knowledge=knowledge or {})
        if reasons:
            event=dict(record,reasons=reasons,inventory_changes=changes,previous_state=previous['state']if previous else None,bot_public_knowledge=knowledge or {})
            if 'checkpoint'not in reasons and 'initial'not in reasons:event.pop('inventory')
            if knowledge == self.last_knowledge:event.pop('bot_public_knowledge')
            self.last_knowledge=knowledge
            if 'checkpoint'in reasons or 'dlevel_change'in reasons or 'initial'in reasons:
                event['public_map']=[''.join(chr(int(c))for c in row)for row in obs['chars']]
            with self.path.open('a')as f:f.write(json.dumps(event)+'\n')
            temporary=self.latest.with_suffix('.tmp');temporary.write_text(json.dumps(record)+'\n');temporary.replace(self.latest)
        self.previous=record;self.last_action=int(next_action)
