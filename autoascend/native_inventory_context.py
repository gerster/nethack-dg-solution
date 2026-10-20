"""Fresh player-public native inventory for bounded item advice only."""
from . import jf_config

def context(agent):
    if not jf_config.ITEM_ID_NATIVE_INVENTORY:
        return None
    from native_interface.transport import decode
    from native_interface.inventory import from_observation
    observation = agent._observation
    request = decode(observation)
    if request is None or request != agent.env.native_request():
        raise ValueError('Native advisor inventory request is stale or unavailable')
    snapshot = from_observation(observation,request)
    if snapshot is None or not snapshot['available']:
        raise ValueError('Native advisor inventory is unavailable')
    return {'source':'native_player_public_v1','session':snapshot['session'],'sequence':snapshot['sequence'],
            'revision':snapshot['revision'],'items':[
                {'ref':chr(item['letter']),**{k:v for k,v in item.items() if k!='letter'}}
                for item in snapshot['items']],
            'limits':'Identity supports wand/ring/potion/scroll/amulet; charges support wands. Other identities/tool charges remain unsupported. Null means not supplied as known, never zero. Parsed candidate sets and legality remain separate public inferences.'}
