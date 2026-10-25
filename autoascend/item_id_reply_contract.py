"""One authoritative leading reply contract for explicit preparation packets.

Never infer omitted acknowledgement or coerce a malformed reply into commands.
Native-menu and frozen legacy scopes keep their own response contracts.
"""
import json

EXAMPLES = (
    {'choice': '<offered key>', 'reason': '<benefit or tradeoff>',
     'plan_ack': 'retain'},
    {'choice': '<offered key>', 'reason': '<benefit or tradeoff>',
     'plan_ack': 'revise', 'inventory_plan': {
         'objective': '<useful unresolved end condition>',
         'watch_refs': ['<current inventory ref>'],
         'next_steps': ['<conditional step, not a queued command>']}},
    {'choice': '<offered key>', 'reason': '<completion, abandonment, or no objective>',
     'plan_ack': 'clear', 'inventory_plan': None},
)

_INTRO = '''Return ONE JSON object with required choice, reason, and plan_ack. choice is an exact legal_actions key; reason is a short concrete benefit/tradeoff statement. plan_ack is a JSON STRING: exactly "retain", "revise", or "clear". It is never an object such as {"status":"clear"}, list, or null. Never omit it, including when choosing continue or when no plan exists.
Use exactly one matching form below; angle-bracket text denotes a placeholder to fill from this packet, never text to copy literally:
''' + '\n'.join(json.dumps(example, separators=(',', ':')) for example in EXAMPLES)

_TAIL = '''
retain requires an existing still-useful unresolved plan and forbids inventory_plan. revise requires the full inventory_plan object: objective(string1–{objective_max}characters), watch_refs(1–8distinct current main-pack refs), next_steps(1–6strings of1–{step_max}characters). clear requires inventory_plan:null, including when no plan exists. All item-specific future subjects must come from actual current watch_refs; describe future unavailable resources as prerequisites without inventing inventory letters. Selecting an action is not proof it completed the goal. Do not return snapshot_id, hashes, markdown, extra fields, or multiple JSON objects. Python binds and revalidates the current request. Letters and native selectors are not choice keys.'''


def reply_contract(packet=None):
    from .item_id_planning import plan_text_limits
    objective_max, step_max = plan_text_limits(packet)
    return _INTRO + _TAIL.format(objective_max=objective_max, step_max=step_max)


CONTRACT = reply_contract()  # Explicit legacy packet format, for frozen controls.


def leading_contract(base, packet=None):
    marker = 'Return exactly JSON '
    if base.count(marker) != 1:
        raise ValueError('Preparation core must have one leading reply contract')
    start = base.index(marker)
    end = base.index('\n\n', start)
    return base[:start] + reply_contract(packet) + base[end:]
