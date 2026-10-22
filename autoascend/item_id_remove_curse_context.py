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


def add_remove_curse_effects(packet):
    items = {i['ref']: i for i in packet['items']}
    native = (packet.get('environment', {}).get('native_inventory') or {})
    rows = {i['ref']: i for i in native.get('items', [])}
    for key, view in packet.get('decision_context', {}).get('actions', {}).items():
        view.pop('remove_curse_effect', None)
        action = packet['legal_actions'].get(key, {})
        scroll = items.get(action.get('letter'), {})
        if action.get('action') != 'read' or scroll.get('known_type') != 'remove curse':
            continue
        targets = []
        for ref, item in items.items():
            if item.get('public_buc') != 'cursed':
                continue
            if len(ref) != 1 or not ref.isascii() or not ref.isalpha():
                coverage, basis = 'unknown', 'main-pack membership not established'
            else:
                coverage, basis = _coverage(item, rows.get(ref), scroll.get('public_buc'))
            targets.append(dict(ref=ref, known_type=item.get('known_type'),
                                unconfused_scope=coverage, basis=basis))
        view['remove_curse_effect'] = dict(
            scroll_public_buc=scroll.get('public_buc'), known_cursed_targets=targets,
            limits='Conditional on unconfused reading. Only publicly known cursed items are listed; unknown BUC is not a known curse. Scope is not a BUC-identification receipt, recommendation, or later wield/wear/drop action. Unresolved equipment/type/link facts remain unknown; non-item effects are not described here.')
