"""Owned public known-stair access task, inactive unless explicitly invoked.
Uses existing BotHack-derived boundary_push executor; no preference/policy label.
"""
import numpy as np
from .glyph import G
from . import local_boundary_menu
from .meal_equipment import identity


def stairs(agent):
    return {tuple(map(int,p)) for p in np.argwhere(np.isin(agent.current_level().objects,list(G.STAIR_UP|G.STAIR_DOWN)))}


class BoundaryTask:
    def __init__(self,agent,budget=24):
        self.status='refused';self.reason='no eligible disconnected stair';self.actions=0
        self.level=agent.current_level().key();self.budget=budget
        dis=agent.bfs();known=stairs(agent)
        if not known or any(dis[p]>=0 for p in known):return
        self.targets=known
        menu=local_boundary_menu.build(agent)
        if menu is None:return
        self.rock=tuple(menu['legal_actions']['boundary_push']['proposal']['rock'])
        b=agent.blstats
        if int(b.hunger_state)>=3:return
        self.hp=int(b.hitpoints);self.hunger=int(b.hunger_state)
        item=agent.inventory.items.main_hand;self.primary=identity(item) if item else None
        self.status='active';self.reason=None

    def advance(self,agent):
        if self.status!='active':return False
        if agent.current_level().key()!=self.level:return self.stop('level changed')
        dis=agent.bfs()
        if any(p in stairs(agent) and dis[p]>=0 for p in self.targets):
            self.status='completed';self.reason='known stair reachable';return False
        b=agent.blstats;item=agent.inventory.items.main_hand
        if int(b.hitpoints)!=self.hp or int(b.hunger_state)!=self.hunger:
            return self.stop('health or hunger changed')
        if (identity(item) if item else None)!=self.primary:return self.stop('primary changed')
        if self.actions>=self.budget:return self.stop('action budget exhausted')
        menu=local_boundary_menu.build(agent)
        if menu is None:return self.stop('fresh legality refused')
        proposal=menu['legal_actions']['boundary_push']['proposal']
        if tuple(proposal['rock'])!=self.rock:return self.stop('boundary target changed')
        before=agent.step_count
        if not local_boundary_menu.execute(agent,menu,'boundary_push'):return self.stop('execution refused')
        self.actions+=1
        if agent.step_count<=before:return self.stop('no native input progress')
        position=(int(agent.blstats.y),int(agent.blstats.x))
        if proposal['origin']!=proposal['stand']:
            if position!=tuple(proposal['approach_next']):return self.stop('approach not verified')
        else:
            destination=tuple(proposal['dest'])
            if position!=self.rock or agent.glyphs[destination] not in G.BOULDER:
                return self.stop('push not verified')
            self.rock=destination
        return True

    def stop(self,reason):
        self.status='interrupted';self.reason=reason;return False
