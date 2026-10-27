"""Public branch facts for contingent inventory actions, never action ranking.

Quote protocol: item_id_acquire.py:84-125. Global type versus per-object
knowledge: NetHack3.6.7 invent.c:2266-2274; read.c:1482-1507.
"""
from . import jf_config


def enabled():
    value = jf_config.ITEM_ID_CONDITIONAL_BRANCH_CONTEXT
    if type(value) is not bool:
        raise ValueError('Invalid conditional branch context flag')
    return value


QUOTE_IDENTIFY_RULE = {
    'source': 'autoascend/item_id_acquire.py:84-125; NetHack3.6.7 invent.c:2266-2274, read.c:1482-1507',
    'benefit': 'First obtain a public quote. Only if it establishes identify, recheck the bound subject and use a freshly legal owned identify read, otherwise a guarded matching buy/read if available. Other results end quote-only.',
    'resource_cost': 'The quote itself spends no gold or scroll. A later owned read consumes one identify scroll and game time; buy/read additionally spends verified purchase gold under existing reserve guards. No purchase or read is guaranteed.',
    'prerequisites': 'Exact offered shop position/glyph and carried subject; fresh public identify evidence, unchanged subject binding, calm input, and fresh read or purchase guards before any continuation.',
    'risks_and_unknowns': 'Shared observed appearance implies the same type, not shared BUC/charges/enchantment. If the quote establishes identify, a matching carried scroll is also identify and cannot instead be remove curse. Compare the subject unknowns remaining AFTER the quote before assigning value to a later identify read. A quote may itself resolve the sole missing type. A different subject may still benefit from identifying it. Unknown or absent appearance matches do not establish equality; no future identity, purchase, uncursing or equipment change is promised.'
}


def enrich(packet):
    if not enabled():
        return
    items = {i['ref']: i for i in packet.get('items', [])}
    rows = packet.get('decision_context', {}).get('actions', {})
    for key, action in packet.get('legal_actions', {}).items():
        if action.get('action') != 'quote_identify_target' or key not in rows:
            continue
        row = rows[key]
        ref = action.get('identify_target')
        subject = items.get(ref)
        if subject is None:
            continue
        matches = row.get('same_public_appearance_inventory_refs')
        same = ref in matches if isinstance(matches, list) else None
        candidates = row.get('quoted_object_possible_types')
        supports_identify = ('identify' in candidates if isinstance(candidates, list) else None)
        known_type = subject.get('known_type')
        conflict = bool(same and (subject.get('class') != 'scroll'
                                 or known_type not in (None, 'identify')))
        missing = list(subject.get('missing', []))
        implied_type = 'identify' if same and not conflict else known_type
        remaining = (sorted(set(missing) - {'type'}) if same and not conflict
                     else None if conflict else missing)
        row['conditional_outcomes'] = {
            'schema': 'public_item_branches_v1',
            'subject_ref': ref,
            'same_observed_appearance_as_quoted_resource': same,
            'public_evidence_conflict': conflict,
            'identify_in_public_resource_candidates': supports_identify,
            'if_quote_establishes_identify': {
                'resource_type': 'identify',
                'subject_type_from_supplied_public_relation': None if conflict else implied_type,
                'subject_unknown_fields_remaining_from_supplied_relation': remaining,
                'subject_type_resolved_by_shared_appearance': bool(same and not conflict),
                'continuation': 'Only a fresh legal owned-read or guarded matching buy/read; compare remaining subject uncertainty. Quote knowledge alone is not a completed read or purchase.'
            },
            'if_quote_does_not_establish_identify': {
                'continuation': 'End quote-only; no read or purchase through this compound action.',
                'type_clue': 'May still narrow candidates or resolve another type; inspect the actual public result.'
            },
            'limits': 'Conditional public implications, not observed outcomes or a preferred action. Shared appearance does not make subject and read resource the same object or transfer individual properties. Missing match data is unknown; conflicting data needs fresh observation. Subject fields outside the supplied relation remain unknown.'
        }
