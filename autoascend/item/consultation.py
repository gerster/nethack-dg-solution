"""Public item facts, decision ownership and observed bot receipts.
No commands, hidden native flags, pathfinding or inferred success in this module.
"""
import re
import nle.nethack as nh
from .item import Item

NUMERIC_RINGS = {'protection', 'adornment', 'gain strength', 'gain constitution',
                 'increase accuracy', 'increase damage'}


def public_buc(agent, ref, item):
    # Engine-public known BUC can be omitted by doname (for example a known +0
    # weapon). Bind both request and displayed item before using this knowledge.
    from .. import jf_config
    if jf_config.ITEM_ID_NATIVE_INVENTORY and ref and '.' not in ref:
        from ..native_inventory_context import context
        try:
            native=context(agent)
        except ValueError:
            native=None  # Existing text/receipt evidence remains usable.
        if native is not None:
            row=next((row for row in native['items'] if row['ref']==ref),None)
            if row is not None and row['display']==item.text and row['buc'] is not None:
                return row['buc']
    match = re.search(r'\b(blessed|uncursed|cursed)\b', item.text or '')
    if match:
        return match[1]
    if item.is_unambiguous() and item.object.name == 'water':
        if re.search(r'\bunholy water\b', item.text or ''):
            return 'cursed'
        if re.search(r'\bholy water\b', item.text or ''):
            return 'blessed'
    turn = int(getattr(getattr(agent, 'blstats', None), 'time', -1))
    for receipt in getattr(agent, '_item_buc_receipts', ()):
        if receipt.item.address == ref:
            value = receipt.value(lambda r: next((i for i in agent.inventory.items
                                  if agent.inventory.items.get_letter(i) == r), None), turn)
            if value is not None:
                return value
    return None


def known_empty(agent, item):
    """Public zero-count or observed failed-zap knowledge, never exact hidden spe.

    zap.c:2134-2142: an empty wand can only wrest a last charge; absence of
    empty evidence is not proof that a normal charge remains.
    """
    if item.category == nh.WAND_CLASS:
        return bool(agent.inventory.is_known_empty(item) or getattr(item, 'comment', '') == 'EMPT')
    counts = Item.parse_charge_counts(item.uses)
    return bool(counts is not None and counts[1] <= 0)


def facts(agent):
    result = []
    for item in agent.inventory.items:
        ref = agent.inventory.items.get_letter(item)
        known = item.is_unambiguous()
        name = item.object.name if known else None
        counts = Item.parse_charge_counts(item.uses)
        buc = public_buc(agent, ref, item)
        missing = []
        if not known:
            missing.append('type')
        if buc is None:
            missing.append('buc')
        charged = item.category == nh.WAND_CLASS or name == 'magic marker'
        if charged and counts is None:
            missing.append('charges')
        if item.category in (nh.ARMOR_CLASS, nh.WEAPON_CLASS) or (item.category == nh.RING_CLASS and name in NUMERIC_RINGS):
            if item.modifier is None:
                missing.append('enchantment')
        result.append(dict(ref=ref, text=item.text, known_type=name,
                           possible_types=sorted({o.name for o in item.objs}) if not known else [],
                           public_buc=buc, counts=list(counts) if counts is not None else None,
                           missing=missing, known_empty=known_empty(agent, item) if charged else None))
        evidence = next((e for e in reversed(getattr(agent, '_fixed_item_inferences', ()))
                         if item.glyphs == [e['glyph']] and name == e['inferred_type']), None)
        if evidence is not None:
            result[-1]['type_inference'] = dict(
                source=evidence['source'], layout=evidence['layout'],
                position=list(evidence['position']), observation_step=evidence['observation_step'],
                native_identity_changed=False)
    return result


def refusal_kind(reason):
    if 'already worn' in reason or 'not worn' in reason:
        return 'current_state'
    if any(word in reason for word in ('unidentified', 'unknown', 'public', 'known type', 'known noncursed')):
        return 'information_or_safety'
    if any(word in reason for word in ('cursed', 'welded', 'slots occupied', 'blocks', 'not armour', 'not ring', 'not scroll', 'not potion')):
        return 'access_or_safety'
    return 'bot_policy'


def boundary(haiku, candidates):
    agent = haiku.agent
    blocked = []
    for item in agent.inventory.items:
        ref = agent.inventory.items.get_letter(item)
        acts = []
        if item.is_armor(): acts.append('wear')
        if item.category in (nh.RING_CLASS, nh.AMULET_CLASS): acts.append('put_on')
        if item.category == nh.SCROLL_CLASS: acts.append('read')
        if item.category == nh.POTION_CLASS: acts.append('quaff')
        from .. import jf_config
        if jf_config.HAIKU_HUNGER_PLANNING and item.category == nh.FOOD_CLASS: acts.append('eat')
        for action in acts:
            reason = haiku._refuse(action, item)
            if reason and 'already worn' not in reason:
                blocked.append(dict(ref=ref, action=action, category=refusal_kind(reason), reason=reason))
    opportunities = []
    markers = [(r, i) for r, i in [(agent.inventory.items.get_letter(i), i) for i in agent.inventory.items]
               if i.is_unambiguous() and i.object.name == 'magic marker']
    papers = [(agent.inventory.items.get_letter(i), i) for i in agent.inventory.items
              if i.category == nh.SCROLL_CLASS and i.is_unambiguous() and i.object.name == 'blank paper']
    recipes = getattr(agent.inventory.item_manager, 'game_discovered_scrolls', None)
    for marker_ref, marker in markers:
        ink = Item.parse_charge_counts(marker.uses)
        for paper_ref, paper in papers:
            for recipe, minimum in haiku.WRITE_COSTS.items():
                checks = dict(no_unpaid_items=marker.shop_status != Item.UNPAID and paper.shop_status != Item.UNPAID,
                              not_weak=agent.blstats.hunger_state < 3, marker_noncursed=public_buc(agent, marker_ref, marker) in ('uncursed', 'blessed'),
                              paper_noncursed=public_buc(agent, paper_ref, paper) in ('uncursed', 'blessed'),
                              ink_sufficient=ink is not None and ink[1] >= minimum,
                              recipe_discovered=recipes is not None and recipe in recipes)
                # NLE hunger comparisons can produce numpy.bool_; the actual
                # cached prompt must be JSON-serializable, not just constructible.
                checks = {key: bool(value) for key, value in checks.items()}
                opportunities.append(dict(operation='write', marker=marker_ref, paper=paper_ref, recipe=recipe,
                                          minimum_ink=minimum, prerequisite_checks=checks,
                                          unresolved=[k for k,v in checks.items() if not v],
                                          status='executable' if all(checks.values()) else 'blocked',
                                          note='Prerequisites are necessary, not a recommendation to write redundant scrolls. False means unproved or insufficient; inspect BUC cannot add ink or discover recipes.'))
    return dict(version=1, ownership=dict(bot='Public observations, native legality, emergency response, execution and observed receipts.',
                haiku='Calm item priorities and preparation plans. Choose only supported first actions.',
                automatic_bot_skills=['altar BUC testing', 'shop price identification', 'wand engraving identification',
                                      'emergency healing/escape', 'automatic calm consumables']),
                items=facts(agent), blocked_actions=blocked, preparation_opportunities=opportunities,
                recent_bot_receipts=list(getattr(agent, '_bot_item_receipts', ()))[-4:],
                automatic_policy_state={'self_speed_attempt_latch': bool(getattr(agent, '_fast_intrinsic', False)),
                                        'limits': 'An attempt latch is not confirmation of intrinsic Fast.'},
                receipt_coverage=['calm items', 'potion use tests', 'scroll read tests', 'altar BUC testing'],
                limits='Missing knowledge is not a harmful item or a failed action. A blocked action may need information or reflect bot policy. Automatic skills are not commands you may invent. Inspect BUC only reads already-known public categories; it cannot discover genuinely unknown BUC. Receipt absence does not mean a skill never ran. Replan after information changes.')


def inventory_snapshot(agent):
    return {agent.inventory.items.get_letter(i): i.text for i in agent.inventory.items}


def record_bot_receipt(agent, operation, before, message):
    after = inventory_snapshot(agent)
    changes = [dict(ref=ref, before=before.get(ref), after=after.get(ref))
               for ref in sorted(set(before) | set(after)) if before.get(ref) != after.get(ref)]
    event = dict(actor='bot', operation=operation, turn=int(agent.blstats.time),
                 message=message or None, observed_inventory_changes=changes[:8],
                 changes_truncated=len(changes)>8,
                 limits='Command/observed inventory receipt; no unobserved intrinsic or semantic success is inferred.')
    receipts = list(getattr(agent, '_bot_item_receipts', ()))
    agent._bot_item_receipts = (receipts + [event])[-6:]
    agent.log('BOT item receipt: ' + operation + '; public changes=' + str(len(changes)))


def record_bot_interruption(agent, operation, before, message, error):
    """Best-effort public receipt; never mask the executor's original exception.

    Parsed inventory may be stale mid-update. Preserve actual public rows and
    make semantic completion unknown rather than treating interruption as failure.
    """
    try:
        public = observation_state(agent)
        event = dict(actor='bot', operation=operation, turn=public.get('state', {}).get('time'),
                     message=message or None, execution_interrupted=type(error).__name__,
                     semantic_completion=None, public_after=public,
                     observed_inventory_before=dict(before),
                     limits='Interrupted automatic item use. Public rows/effect are observations, '
                            'not proof of semantic completion or a permanent benefit. '
                            'Parsed inventory can lag the native public observation.')
        agent._bot_item_receipts = (list(getattr(agent, '_bot_item_receipts', ())) + [event])[-6:]
        import json
        agent.log('BOT item interruption '+json.dumps(event,sort_keys=True))
    except Exception as recording_error:
        try:
            agent.log('BOT item interruption recording failed '+type(recording_error).__name__)
        except Exception:
            pass  # Even a broken logger must not replace the executor exception.


def observation_state(agent):
    """Actual native PUBLIC observation, separate from parsed/inferred item facts."""
    observation = getattr(agent, '_observation', None)
    if observation is None:
        return {'available': False}
    stats = observation['blstats']
    fields = ('TIME', 'X', 'Y', 'DEPTH', 'DNUM', 'DLEVEL', 'HP', 'HPMAX', 'AC',
              'HUNGER', 'CONDITION', 'CAP', 'EXP')
    inventory = []
    for letter, raw in zip(observation['inv_letters'], observation['inv_strs']):
        if int(letter):
            inventory.append(dict(ref=chr(int(letter)), text=bytes(raw).split(b'\0')[0].decode('latin-1')))
    from .references import reference_text
    from types import SimpleNamespace
    native = {row['ref']:reference_text(SimpleNamespace(text=row['text'])) for row in inventory if row['ref'] != '$'}
    parsed = {agent.inventory.items.get_letter(i):reference_text(i) for i in agent.inventory.items
              if agent.inventory.items.get_letter(i) != '$'}
    disagreements = sorted(ref for ref in set(native) | set(parsed) if native.get(ref) != parsed.get(ref))
    return dict(available=True, scope='Native public observation only; no diagnostic engine memory.',
                state={key.lower():int(stats[getattr(nh, 'NLE_BL_'+key)]) for key in fields},
                inventory=inventory, parsed_inventory_disagreements=disagreements,
                normal_input=not any(observation['misc']),
                positive_buc_category_receipts=[dict(ref=r.item.address, status=r.status, native_turn=r.native_turn)
                    for r in getattr(agent, '_item_buc_receipts', ())
                    if r.value(lambda ref: next((i for i in agent.inventory.items
                              if agent.inventory.items.get_letter(i)==ref), None),
                               int(stats[nh.NLE_BL_TIME])) is not None])


def record_action_state(agent, action, ref, before, verified):
    import json,os
    directory = os.environ.get('JF_LOG_DIR')
    if not directory:
        return
    event = dict(actor='haiku', action=action, ref=ref, before=before,
                 after=observation_state(agent), executor_verified=verified)
    with open(os.path.join(directory, f'item-states-{os.getpid()}.jsonl'), 'a') as stream:
        stream.write(json.dumps(event)+'\n')
