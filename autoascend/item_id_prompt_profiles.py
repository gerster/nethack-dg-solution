"""Fixed cached item-planning profiles selected by the offered capability only.

Writing mechanics: NetHack3.6.7 wield.c:806-816; write.c:234-268.
No menu/ranking/authority changes; transport revalidates the selected profile.
"""
import json
from functools import lru_cache
from pathlib import Path
from . import jf_config

_WRITING = Path(__file__).with_name('item_id_writing_profile.txt').read_text()

@lru_cache(maxsize=2)
def _writing_system(base):
    marker='Writing allocation:'
    if marker not in base:raise ValueError('Writing profile needs preparation core')
    return base.replace(marker,_WRITING+marker,1)

def select_system(base, packet):
    enabled=jf_config.ITEM_ID_SCOPED_WRITING_KNOWLEDGE
    if type(enabled)is not bool:raise ValueError('Invalid writing profile flag')
    if not enabled or jf_config.ITEM_ID_PROVIDER!='deepseek' or jf_config.ITEM_ID_PREPARATION is not True:
        return base,'base'
    if not isinstance(packet,dict) or packet.get('scope')!='inventory_preparation_v1':return base,'base'
    actions=packet.get('legal_actions')
    if not isinstance(actions,dict):return base,'base'
    if any(isinstance(a,dict) and set(a)=={'action','letter','paper','recipe'}
           and a.get('action')=='write' and a.get('recipe')=='enchant weapon'for a in actions.values()):
        return _writing_system(base),'writing_enchant_weapon_v1'
    return base,'base'

def from_messages(base, messages):
    # Only inspect the public action menu here; the complete original contract
    # subsequently validates roles, exact SYSTEM, references and all actions.
    try:packet=json.loads(messages[1]['content'])
    except (TypeError,ValueError,IndexError,KeyError):packet=None
    return select_system(base,packet)
