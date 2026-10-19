"""Bounded public strategic menu; no automatic selection or advisor/API hook."""
import numpy as np
import nle.nethack as nh
from .glyph import G
from . import boundary_push

def build(agent):
    proposal=boundary_push.propose(agent)
    if proposal is None:return None
    level=agent.current_level();b=agent.blstats;origin=(int(b.y),int(b.x))
    items=list(agent.inventory.items)
    facts=dict(hp_fraction=float(b.hitpoints)/max(1,int(b.max_hitpoints)),hunger=int(b.hunger_state),xl=int(b.experience_level),ac=int(b.armor_class),reachable_cells=int((agent.bfs()>=0).sum()),approach_distance=proposal['distance'],origin_search_count=int(level.search_count[origin]),main_pack_food_units=sum(int(i.count)for i in items if i.category==nh.FOOD_CLASS),main_pack_food_known=True,stored_food_known=False,cached_corpse_positions=len(level.corpses_to_eat),cached_corpse_current_presence_known=False)
    distances=agent.bfs()
    known_stairs=np.isin(level.objects,list(G.STAIR_UP|G.STAIR_DOWN))
    facts['reachable_known_stairs']=int((known_stairs & (distances>=0)).sum())
    facts['unreachable_known_stairs']=int((known_stairs & (distances<0)).sum())
    return dict(schema=1,step=int(agent.step_count),level=proposal['level'],facts=facts,legal_actions={'continue_bot':{'kind':'continue_bot'},'boundary_push':{'kind':'boundary_push','proposal':proposal}},scope='Public observations only. Searchcount is not elapsed stationary turns; carried food not necessarily edible; cached corpses not current food; no seed/outcome/future field.')

def execute(agent,menu,selected):
    if selected!='boundary_push' or menu is None or menu.get('step')!=int(agent.step_count):return False
    current=build(agent)
    if current!=menu:return False
    return boundary_push.execute(agent,current['legal_actions']['boundary_push']['proposal'])
