"""Public action-local presentation, no ranking or additional observations.

NetHack3.6.7 potion.c935-951, youprop.h354-355. Existing cached doctrine
already contains these mechanics. Unknown timed haste/wounds remain unknown.
"""
def enrich_speed(packet):
    items={i['ref']:i for i in packet['items']}
    env=packet.get('environment',{});prep=env.get('inventory_preparation')or{}
    native=(env.get('native_inventory')or{}).get('items',[])
    boots=[i['ref']for i in native if 'boots'in i.get('slots',[])and items.get(i['ref'],{}).get('known_type')=='speed boots']
    if not native:
        boots=[i['ref']for i in packet['items']if i.get('known_type')=='speed boots'and '(being worn)'in i.get('text','')]
    for key,a in packet['legal_actions'].items():
        item=items.get(a.get('letter'),{})
        if a['action']!='quaff'or item.get('known_type')!='speed':continue
        row=packet.setdefault('decision_context',{'source':'supplied_player_public_fields_only','actions':{}})['actions'].setdefault(key,{'choice_key':key,'action':'quaff','inventory_ref':item['ref'],'target':dict(item)})
        buc=item.get('public_buc');durations={'cursed':[40,49],'uncursed':[100,109],'blessed':[160,169]}
        row['speed_potion_effect']=dict(public_buc=buc,confirmed_intrinsic_fast=True if 'intrinsic speed (Fast)'in prep.get('confirmed_passive_intrinsics',[])else None,known_worn_speed_boot_refs=boots,haste_effect='temporary Very fast, which can improve intrinsic Fast; extends timed haste if already active',haste_duration_turns_if_granted=durations.get(buc,[40,169]),current_timed_haste='unknown/not supplied',branch='If unmounted with wounded legs and potion noncursed, cures legs instead of granting haste. Wounds/mount status not inferred from omitted context.',limits='Source-derived conditional effect, not guaranteed tier change, known remaining timeout, urgency or recommendation to spend. Empty boots list means no known observed speed boots, not proof all other speed sources absent.')
    return packet
