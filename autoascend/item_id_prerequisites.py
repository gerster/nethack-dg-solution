"""Public conditional item preparation, never executable future actions.

NetHack3.6.7 apply.c1985-2032 (attribute repair/random no-op),
do.c269-297 (altar BUC observation). No engine memory or action ranking.
"""
from copy import deepcopy
from . import jf_config

ATTRIBUTES = ('strength_3_to_125', 'dexterity', 'constitution', 'intelligence', 'wisdom', 'charisma')


def enabled():
    value = jf_config.ITEM_ID_PREREQUISITE_RETRY_CONTEXT
    if type(value) is not bool:
        raise ValueError('Invalid prerequisite/retry context flag')
    return value


def _below_observed(preparation, horn):
    current = preparation.get('public_hero_status', {})
    highs = {}
    for event in preparation.get('public_attribute_history', {}).get('observed_changes', []):
        for key, values in event.get('changes', {}).items():
            if key not in ATTRIBUTES:continue
            for value in (values.get('before'), values.get('after')):
                if type(value) is int:highs[key] = max(highs.get(key, value), value)
    result = {key: dict(current=current[key], highest_observed=value)
              for key, value in highs.items() if type(current.get(key)) is int and current[key] < value}
    # Existing normal-form public high-water observations can exceed the12-event window.
    for key, row in horn.get('current_below_observed', {}).items():
        if key in ATTRIBUTES and current.get(key) == row.get('current'):
            result[key] = deepcopy(row)
    return result


def _legacy_attempts(environment):
    rows = environment.get('inventory_preparation', {}).get('recent_executor_outcomes', [])
    return [dict(observed_turn_before=r['t'], observed_turn_after=r['t'],
                 public_attributes_before=deepcopy(r['public_attributes_before']),
                 public_attributes_after=deepcopy(r['public_attributes_after']),
                 verified_attribute_change=r.get('verified_attribute_change'),
                 timing_source='legacy_public_receipt_turn')
            for r in rows if r.get('action') == 'apply_unicorn_horn'
            and type(r.get('t')) is int and isinstance(r.get('public_attributes_before'), dict)
            and isinstance(r.get('public_attributes_after'), dict)]


def enrich_environment(environment, items, *, observed_turn, horn=None, attempt_history=None):
    """Pure public values: annotate caller-owned environment, never agent/game state."""
    if not enabled() or 'public_hero_status' not in environment.get('inventory_preparation', {}):return
    if type(observed_turn) is not int:raise ValueError('Public observed turn must be integer')
    horn = horn or environment.get('horn_restoration', {})
    preparation = environment.get('inventory_preparation', {})
    below = _below_observed(preparation, horn)
    current = {k:v for k,v in preparation.get('public_hero_status', {}).items() if k in ATTRIBUTES}
    attempts = deepcopy(_legacy_attempts(environment) if attempt_history is None else attempt_history)
    for row in attempts:
        then = row.get('observed_turn_after')
        row['elapsed_game_turns'] = observed_turn - then if type(then) is int and observed_turn >= then else None
        row['current_attributes_match_after'] = row.get('public_attributes_after') == current
        row['current_attributes_match_before'] = row.get('public_attributes_before') == current
    last_same = next((r for r in reversed(attempts) if r['current_attributes_match_before'] and r['current_attributes_match_after']), None)
    horns = []
    for item in items:
        if item.get('known_type') != 'unicorn horn':continue
        buc = item.get('public_buc')
        horns.append(dict(ref=item['ref'], known_type='unicorn horn', public_buc=buc,
            supported_public_loss_evidence=deepcopy(below),
            missing_public_prerequisites=['known_noncursed_buc'] if buc is None else
                ['uncurse_or_replace_horn'] if buc == 'cursed' else [],
            conditional_use='apply_unicorn_horn',
            limits='Public displayed loss evidence is not hidden base/max or guaranteed restorability. '
                   'Only a freshly offered action can run; calm, normal form, no sustain ability, '
                   'Satiated/Normal hunger and the existing3-attempt limit still govern. '
                   'Known BUC alone does not prove every remaining guard holds.'))
    latest_changes = {}
    for event in preparation.get('public_attribute_history', {}).get('observed_changes', []):
        for key, value in event.get('changes', {}).items():
            if key in ATTRIBUTES:
                latest_changes[key] = dict(observed_turn=event.get('turn'),
                    observed_message=event.get('observed_message'), hunger_state=event.get('hunger_state'),
                    displayed_before=value.get('before'), displayed_after=value.get('after'),
                    current_equals_recorded_after=current.get(key) == value.get('after'))
    context = dict(observed_game_turn=observed_turn, horns=horns, latest_public_attribute_changes=latest_changes,
        public_horn_attempt_history=attempts[-12:], last_no_change_attempt_at_current_attributes=deepcopy(last_same),
        attempts_at_current_attributes=horn.get('attempts_at_current_attributes'),
        limits='Historical attempts are observations, not a queued retry or proof no deficit exists. '
               'Elapsed time is game turns, never consultation wall time. A no-op alone does not '
               'trigger a new consultation. A later fresh bounded offer may remain useful. '
               'Earlier failures at different attributes do not diagnose a new loss.')
    planning = environment.setdefault('inventory_planning', {})
    planning['preparation_prerequisites'] = context
    # Correct old recorded packets too; production chooses type-specific blockers directly.
    by_ref = {i['ref']: i for i in items}
    planning['blocked_preparation_actions'] = [deepcopy(r) for r in planning.get('blocked_preparation_actions', [])
        if r.get('action') != 'rub' or by_ref.get(r.get('ref'), {}).get('known_type') == 'magic lamp']
    if 'horn_restoration' in environment:
        environment['horn_restoration']['limits'] = context['limits']


def enrich_actions(packet):
    if not enabled() or packet.get('scope') != 'inventory_preparation_v1':return
    items = {i['ref']:i for i in packet['items']}
    context = packet['environment'].get('inventory_planning', {}).get('preparation_prerequisites', {})
    horns = {h['ref']:h for h in context.get('horns', [])}
    for key, action in packet['legal_actions'].items():
        identify = action.get('action') == 'read' and bool(action.get('identify_target'))
        ref = action.get('identify_target') if identify else action.get('letter')
        item = items.get(ref, {})
        if (not identify and action['action'] != 'altar_test') or item.get('known_type') != 'unicorn horn':continue
        horn = horns.get(ref, {})
        packet.setdefault('decision_context', {}).setdefault('actions', {}).setdefault(key, {}).update(
            conditional_preparation=dict(information_action='read_identify' if identify else 'altar_test', item_ref=ref,
                observes='public_buc', later_use='apply_unicorn_horn',
                public_loss_evidence=deepcopy(horn.get('supported_public_loss_evidence', {})),
                remaining_conditions='Observed noncursed result plus all live horn guards; then a separate fresh offered action.',
                limits='This is information value to assess, not a recommendation or promise of a noncursed result. '
                       'Do not test every tool or use a horn merely because it can be tested. '
                       + ('The horn type is already known; identification does not reveal hidden attribute maxima. '
                          'No uncursing, navigation or future-command authority.' if identify else
                          'No type identification, uncursing, navigation or future-command authority.')))


def enrich_packet(packet, *, observed_turn):
    """Recorded public-case adapter; legal menu and scheduler remain untouched."""
    enrich_environment(packet['environment'], packet['items'], observed_turn=observed_turn)
    enrich_actions(packet)
