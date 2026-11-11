"""Public, conditional item scope for remove curse; no ranking or new authority.

NetHack3.6.7 read.c:1290-1336: blessed/all carried; unblessed worn mask
with alternate/quiver qualifications, plus loadstones and attached leashes.
"""
_WORN = frozenset(('weapon', 'body', 'cloak', 'helmet', 'shield', 'gloves',
                   'boots', 'shirt', 'amulet', 'left_ring', 'right_ring', 'eyewear'))
_NON_EXCEPTION_CLASSES = frozenset(('weapon', 'armor', 'potion', 'scroll',
                                   'wand', 'ring', 'amulet', 'food'))

def _coverage(item, native, buc):
    if buc == 'cursed':
        return 'not_covered', 'cursed scroll disintegrates without uncursing items'
    if buc not in ('uncursed', 'blessed'):
        return 'unknown', 'scroll BUC is unknown'
    if buc == 'blessed':
        return 'covered', 'blessed carried main-pack scope'
    name = item.get('known_type')
    if name == 'loadstone':
        return 'covered', 'carried loadstone exception, even when unworn'
    slots = native.get('slots') if native is not None else None
    if isinstance(slots, list):
        if any(slot in _WORN for slot in slots):
            return 'covered', 'publicly worn or wielded target'
        if any(slot in ('alternate_weapon', 'quiver') for slot in slots):
            return 'unknown', 'alternate/quiver scope has additional conditions not resolved here'
        if slots:
            return 'unknown', 'unrecognized public equipment slot'
        if name == 'leash':
            return 'unknown', 'attached-leash status not supplied by equipment slots'
        if name is not None or item.get('class') in _NON_EXCEPTION_CLASSES:
            return 'not_covered', 'publicly unworn non-exception item'
        return 'unknown', 'unknown type could be a carried-item exception'
    text = item.get('text', '')
    if any(marker in text for marker in ('(being worn)', '(weapon in hand)',
                                         '(on left hand)', '(on right hand)')):
        return 'covered', 'public inventory display establishes worn/wielded state'
    return 'unknown', 'complete public equipment-slot information unavailable'


def _effect(items, rows, buc, exclude_ref=None):
    targets = []
    for ref, item in items.items():
        if item.get('public_buc') != 'cursed' or ref == exclude_ref:
            continue
        if len(ref) != 1 or not ref.isascii() or not ref.isalpha():
            coverage, basis = 'unknown', 'main-pack membership not established'
        else:
            coverage, basis = _coverage(item, rows.get(ref), buc)
        targets.append(dict(ref=ref, known_type=item.get('known_type'),
                            unconfused_scope=coverage, basis=basis))
    return dict(scroll_public_buc=buc, known_cursed_targets=targets,
        limits='Conditional on unconfused reading. Only publicly known cursed items are listed; unknown BUC is not a known curse. Scope is not a BUC-identification receipt, recommendation, or later wield/wear/drop action. Unresolved equipment/type/link facts remain unknown; non-item effects are not described here.')


def add_remove_curse_effects(packet):
    items = {i['ref']: i for i in packet['items']}
    native = (packet.get('environment', {}).get('native_inventory') or {})
    rows = {i['ref']: i for i in native.get('items', [])}
    for key, view in packet.get('decision_context', {}).get('actions', {}).items():
        view.pop('remove_curse_effect', None)
        view.pop('remove_curse_preparation', None)
        action = packet['legal_actions'].get(key, {})
        ref = action.get('letter')
        scroll = items.get(ref, {})
        if scroll.get('known_type') != 'remove curse':
            continue
        if action.get('action') == 'read':
            view['remove_curse_effect'] = _effect(items, rows, scroll.get('public_buc'))
        elif action.get('action') == 'dip':
            water = items.get(action.get('water'), {})
            if (water.get('known_type') != 'water' or water.get('public_buc') != 'blessed'
                    or action.get('water') == ref
                    or scroll.get('public_buc') not in ('uncursed', 'cursed')):
                continue
            # potion.c:1237-1251 changes the scroll's BUC, then a separate
            # unconfused read uses read.c:1290-1336. No future action is offered.
            after_buc = 'blessed' if scroll['public_buc'] == 'uncursed' else 'uncursed'
            view['remove_curse_preparation'] = dict(
                scroll_buc_if_dip_succeeds=after_buc,
                later_read_if_still_available=_effect(items, rows, after_buc, exclude_ref=ref),
                limits='One holy water prepares the scroll only. This is a conditional description of a separate later read, not execution, a recommendation, or a guarantee of another consultation. Current items may change before that read; use fresh public state.')
    return packet
