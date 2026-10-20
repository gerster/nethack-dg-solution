"""Opt-in public probe boundary records. No policy, commands, BFS or API calls."""
import json
from contextlib import contextmanager
from nle import nethack as nh
from .. import jf_config


def snapshot(inv, item, ref):
    a=inv.agent;o=a._observation;b=o['blstats']
    visible=[]
    tracker=getattr(a,'monster_tracker',None)
    if tracker is not None:
        # Cached public tracker; never call get_visible_monsters (which runs BFS).
        for y,x in zip(*tracker.monster_mask.nonzero()):
            visible.append({'position_yx':[int(y),int(x)],'public_glyph':int(o['glyphs'][y,x]),
                            'cached_peaceful':bool(tracker.peaceful_monster_mask[y,x])})
    native=None
    if 'public_native_inventory' in o:
        from native_interface.transport import decode
        from native_interface.inventory import from_observation
        native=from_observation(o,decode(o))
    return {'step':int(a.step_count),'turn':int(b[nh.NLE_BL_TIME]),
        'position_xy':[int(b[nh.NLE_BL_X]),int(b[nh.NLE_BL_Y])],
        'hp':int(b[nh.NLE_BL_HP]),'hpmax':int(b[nh.NLE_BL_HPMAX]),
        'hunger':int(b[nh.NLE_BL_HUNGER]),'condition':int(b[nh.NLE_BL_CONDITION]),
        'input_flags':list(map(bool,o['misc'])),
        'message':bytes(o['message']).split(b'\0')[0].decode('latin1'),
        'target':{'ref_at_start':ref,'text':item.text,
                  'public_possible_types':sorted(x.name for x in item.objs),
                  'appearance_glyphs':list(map(int,item.glyphs)),
                  'shop_status':int(item.shop_status),'parsed_uses':item.uses},
        'public_inventory':[{'ref':chr(int(k)),'text':bytes(v).split(b'\0')[0].decode('latin1')}
                            for k,v in zip(o['inv_letters'],o['inv_strs'])if k],
        'native_public_inventory':native,'cached_public_monster_positions':visible,
        'limits':'Tracker and parsed target may lag inside atom; raw observation/inventory is current. Public possible types are bot knowledge, not true identity. Join diary by step for intervening public messages.'}


@contextmanager
def record(inv,item):
    if not jf_config.ITEM_ID_WAND_PROBE_AUDIT:
        yield lambda value:None
        return
    a=inv.agent
    serial=getattr(a,'_wand_probe_audit_serial',0)+1;a._wand_probe_audit_serial=serial
    key=f'{int(a.step_count)}:{serial}'
    ref=inv.items.get_letter(item)
    def emit(phase,**kw):
        try:
            packet={'schema':1,'scope':'public_observations_only','boundary_id':key,
                    'phase':phase,'snapshot':snapshot(inv,item,ref),**kw}
            encoded=json.dumps(packet,sort_keys=True)
        except Exception as error:
            encoded=json.dumps({'schema':1,'boundary_id':key,'phase':phase,
                                'status':'unavailable','error_type':type(error).__name__})
        a.log('WAND_PROBE audit '+encoded)
    result={'returned':False}
    def returned(types):
        result.update(returned=True,public_result=None if types is None else sorted(x.name for x in types))
    emit('before')
    try:
        yield returned
    except BaseException as error:
        emit('error',error_type=type(error).__name__,**result)
        raise
    else:
        emit('after',**result)
