"""Opt-in review of ordinary-admitted armor, never canonical guard relaxation."""
import hashlib
import json
from . import jf_config
from .strategy import Strategy

SYSTEM = '''Review one calm NetHack3.6.7 inventory armor tradeoff. Choose exactly one offered target or continue. Use public worn equipment, conditional effects, curse/enchantment uncertainty, dressing delay and lost alternatives. Unknown BUC is not safe or known cursed. Wearing carried armor does not reduce carried weight. Armor MC is a maximum, not additive or magic resistance. A legal action is not a recommendation. Do not invent commands, future items, combat, navigation or puzzle plans. Return exactly JSON {"choice": "offered key", "reason": "explanation of at most 1200 characters"}. No persistent plan or further expert referral. Selection has no effect until fresh native execution.
Verified NetHack3.6.7 mechanics (static rules, not hidden item facts or a wear recommendation):
- Base AC bonus / armor MC: dwarvish cloak 0/1; elven cloak 1/1 plus stealth; oilskin cloak 1/2; gray dragon scale mail 9/0 plus magic resistance. Actual AC also depends on public enchantment and erosion; unknown enchantment remains unknown, and +0 is only a conditional estimate. Armor MC uses the maximum across worn armor, not a sum; magic resistance is separate.
- For slippery hug/wrap protection, the engine checks the worn cloak first, otherwise body armor, otherwise shirt. An ungreased ordinary cloak covers greased body armor for this check. Only a greased checked item or an oilskin cloak is eligible to prevent the hold. An ordinary ungreased checked cloak supplies no slippery protection, even if uncursed. For an eligible greased item or oilskin cloak, curse can make that slippery protection fail one time in three. Grease can wear off. Do not promise universal protection or a guaranteed escape.
- An oilskin cloak does not waterproof loose carried scrolls or the whole inventory. An oilskin sack is a different item whose contained contents can be protected, subject to its own curse/grease rules. Do not assign sack protection to a cloak.
Sources: objects.c:370-378,448-455; mhitu.c:830-910; trap.c:3546-3558,3669-3686.
'''


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def snapshot(logic):
    owner = logic.__dict__.get('_calm_policy')
    if not jf_config.DECISION1_SHARED_ARMOR_EXPERT or owner is None or not owner.ready():
        return None
    advisor = logic.__dict__.get('_item_id_advisor')
    if advisor is not None and (advisor.handoff.pending_decision or advisor.planning_memory.plan is not None):
        return None
    from .calm_equipment import options
    a = logic.agent
    with a.disallow_step_calling():
        armor = options(logic)
    if not armor:
        return None
    choices = {'armor_target_'+s['ref'].replace('.','_'):s for s in armor}
    b = a.blstats
    public = dict(level=list(map(int,a.current_level().key())),
        hero=dict(ac=int(b.armor_class),hp=int(b.hitpoints),hpmax=int(b.max_hitpoints),
                  hunger=int(b.hunger_state),burden=int(b.carrying_capacity)),
        inventory=[dict(ref=a.inventory.items.get_letter(i),text=i.text,count=int(i.count)) for i in a.inventory.items],
        choices=choices)
    # Movement/healing alone must not fund repeated reviews of unchanged gear.
    review_key = digest(dict(level=public['level'],inventory=public['inventory'],
                            ac=public['hero']['ac'],hunger=public['hero']['hunger'],choices=choices))
    return dict(public=public,review_key=review_key,step=int(a.step_count),turn=int(b.time),
                position=[int(b.y),int(b.x)],snapshot_id=digest(public))


def validate(value, request):
    allowed = set(request['public']['choices']) | {'continue'}
    if (not isinstance(value,dict) or set(value)!={'choice','reason'}
            or value['choice'] not in allowed or not isinstance(value['reason'],str)
            or not 1 <= len(value['reason']) <= 1200):
        raise ValueError('Invalid bound armor review')
    return value


class ArmorExpertTransport:
    def __call__(self, request):
        import urllib.error,urllib.request
        from .deepseek_advisor import _ENDPOINT,DeepSeekError
        from .decision1_expert_client import CompactInventoryExpert
        from .expert_response_framing import decode_json_object
        client = CompactInventoryExpert(model=jf_config.ITEM_ID_DECISION1_EXPERT_MODEL)
        provider = 'Anthropic' if client.model.startswith('anthropic/') else 'Relace'
        payload = dict(model=client.model,reasoning={'effort':'high'},max_tokens=16384,
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(request['public'],sort_keys=True))],
            response_format={'type':'json_object'},provider={'only':[provider],'allow_fallbacks':False,'require_parameters':True,'data_collection':'deny'})
        req = urllib.request.Request(_ENDPOINT,data=json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+client.key_loader(),'Content-Type':'application/json'})
        try:
            with client.opener(req,timeout=client.timeout) as response:data=json.load(response)
        except urllib.error.HTTPError as error:
            status=error.code;error.close();raise DeepSeekError('transport',{'http_status':status}) from None
        except (TimeoutError,urllib.error.URLError):
            raise DeepSeekError('transport') from None
        result=client._decode(data)
        if result.model!=client.model:raise DeepSeekError('model_mismatch',result.metadata)
        try:
            value,_=decode_json_object(result.content[0].text)
            validate(value,request)
        except (ValueError,TypeError):
            raise DeepSeekError('malformed',result.metadata) from None
        return dict(decision=value,metadata=result.metadata)


@Strategy.wrap
def execute(logic, request):
    owner = logic._calm_policy
    if (snapshot(logic)!=request
            or request['review_key'] in getattr(owner,'armor_expert_reviewed',set())):
        yield False
    yield True
    if (not isinstance(owner.active_snapshot,str) or len(owner.active_snapshot)!=64
            or snapshot(logic)!=request):return
    owner.__dict__.setdefault('armor_expert_reviewed',set()).add(request['review_key'])
    a=logic.agent
    transport=logic.__dict__.get('_armor_expert_transport') or ArmorExpertTransport()
    a.log('CALM_ARMOR_EXPERT request '+json.dumps(request,sort_keys=True))
    try:
        result=transport(request)
        a.log('ITEM_ID usage '+json.dumps(dict(result.get('metadata',{}),transport='shared_armor_expert'),sort_keys=True))
        decision=validate(result['decision'],request)
    except Exception as error:
        # Failed optional advice is not permission to act or stall the game.
        metadata=getattr(error,'metadata',{})
        if isinstance(metadata,dict) and metadata.get('raw_usage'):
            a.log('ITEM_ID usage '+json.dumps(dict(metadata,transport='shared_armor_expert'),sort_keys=True))
        failure=dict(status='review_failed_no_action',error_type=type(error).__name__,
                     failure_kind='UNKNOWN',review_key=request['review_key'])
        kind=getattr(error,'kind',None)
        if isinstance(kind,str) and kind in ('config','transport','malformed','empty',
                                            'model_mismatch','request_mutation'):
            failure['failure_kind']=kind
        elif isinstance(error,(ValueError,TypeError)):
            failure['failure_kind']='reply_validation'
        # Preserve classification, never exception text, HTTP bodies/headers,
        # URLs or arbitrary provider metadata (which may contain credentials).
        status=metadata.get('http_status') if isinstance(metadata,dict) else None
        if type(status) is int and 100 <= status <= 599:
            failure['http_status']=status
        a.log('CALM_ARMOR_EXPERT receipt '+json.dumps(failure))
        return
    if snapshot(logic)!=request:
        a.log('CALM_ARMOR_EXPERT receipt '+json.dumps(dict(status='stale_no_action',review_key=request['review_key'])))
        return
    choice=decision['choice']
    a.log('CALM_ARMOR_EXPERT receipt '+json.dumps(dict(status='fresh_review_returned',choice=choice,reason=decision['reason'],review_key=request['review_key'],snapshot_id=request['snapshot_id'])))
    if choice!='continue':
        from .calm_equipment import execute as wear
        wear(logic,request['public']['choices'][choice]).run()


def candidates(logic):
    request=snapshot(logic)
    if request is None or request['review_key'] in getattr(logic._calm_policy,'armor_expert_reviewed',set()):
        return []
    return [('armor_expert_review','Review these exact ordinary-admitted armor targets with the stronger inventory expert. It may choose one target or continue. Unknown BUC and dressing risks remain; review is not equipment use. No combat/puzzle advice or persistent plan. The native executor revalidates the exact public state.',execute(logic,request))]


def checkpoint_request(logic):
    """First calm admitted preparation review on an enabled public floor."""
    from .level import Level
    branch=logic.agent.current_level().dungeon_number
    enabled=((jf_config.DECISION1_SOKO_ARMOR_CHECKPOINT and branch==Level.SOKOBAN)
             or (jf_config.DECISION1_MAIN_ARMOR_CHECKPOINT and branch==Level.DUNGEONS_OF_DOOM))
    if not enabled:return None
    owner=logic.__dict__.get('_calm_policy')
    floor=tuple(map(int,logic.agent.current_level().key()))
    if (owner is None or owner.active_snapshot is not None
            or floor in getattr(owner,'armor_checkpoint_attempted',set())):
        return None
    # A newly available meal already owns an immediate shared decision window.
    # Do not spend its native lifetime dressing before Decision1 can compare it.
    if jf_config.DECISION1_FOOD_DISCOVERY and owner.pending_food_discovery():
        return None
    request=snapshot(logic)
    if request is None or request['review_key'] in getattr(owner,'armor_expert_reviewed',set()):
        return None
    return request


@Strategy.wrap
def checkpoint(logic):
    request=checkpoint_request(logic)
    if request is None:
        yield False
        return
    yield True
    if checkpoint_request(logic)!=request:return
    a=logic.agent;owner=logic._calm_policy
    owner.active_snapshot=digest(request)
    try:
        execute(logic,request).run()
    finally:
        owner.active_snapshot=None
        attempted=request['review_key'] in getattr(owner,'armor_expert_reviewed',set())
        if attempted:
            owner.__dict__.setdefault('armor_checkpoint_attempted',set()).add(tuple(request['public']['level']))
            owner.last_turn=int(a.blstats.time)
            owner.last_result=dict(choice='armor_checkpoint_review',status='checkpoint_review_attempted',
                                   turn=int(a.blstats.time),step=int(a.step_count))
        a.log('CALM_ARMOR_CHECKPOINT receipt '+json.dumps(dict(
            attempted=attempted,level=request['public']['level'],review_key=request['review_key'],
            turn=int(a.blstats.time),limits='One bounded inventory review, not a Google selection or guaranteed armor/prize benefit.')))
