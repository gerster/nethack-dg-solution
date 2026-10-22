"""Verified public potion effects; no private native property or nutrition reads.

NetHack3.6.7 potion.c:539-561,754-787: bottle occupants bypass normal
potion effects; ordinary blessed see-invisible sets FROMOUTSIDE after taste.
"""
import copy
import json
import re
import nle.nethack as nh


def _display_kind(text):
    text = re.sub(r'^(?:\d+|an?|the)\s+', '', text).split(' (', 1)[0]
    return text.replace('potions', 'potion')


def _slot(observation, letter):
    for ref, cls, raw in zip(observation['inv_letters'], observation['inv_oclasses'], observation['inv_strs']):
        if int(ref) == ord(letter):
            text = bytes(raw).split(b'\0')[0].decode('latin1')
            match = re.match(r'^(\d+)\s', text)
            return int(cls), _display_kind(text), int(match.group(1)) if match else 1
    return None


def capture(agent, item, letter):
    """Bind known type/BUC/count before this exact main-pack drink command."""
    if (len(letter) != 1 or item.category != nh.POTION_CLASS or not item.is_unambiguous()
            or item.object.name != 'see invisible'
            or not re.search(r'\bblessed\b', item.text or '')
            or int(agent._observation['blstats'][nh.NLE_BL_CONDITION]) & nh.BL_MASK_HALLU):
        return None
    if _slot(agent._observation, letter) != (nh.POTION_CLASS, _display_kind(item.text), int(item.count)):
        return None
    return dict(letter=letter, count=int(item.count), kind=_display_kind(item.text),
                history_start=len(agent._message_history))


def observe(agent, bound):
    """Run inside the command's atomic scope, before ordinary callbacks resume."""
    obs = agent._observation
    after = _slot(obs, bound['letter'])
    if after is not None and after[:2] != (nh.POTION_CLASS, bound['kind']):
        return False
    remaining = after[2] if after is not None else 0
    if remaining != bound['count'] - 1:
        return False
    recent = list(agent._message_history[bound['history_start']:])
    # The actual command must have produced a new observation; stale current
    # text alone is not proof. Agent appends each observed command message.
    if not recent:
        return False
    messages = ' '.join(recent)
    taste = messages.find('This tastes like')
    if taste < 0:  # No inference from consumption alone (ghost/djinni/cancel).
        return False
    char = agent.character
    # Consume older passive messages before applying this new, verified grant;
    # a later normal character update must not replay an earlier loss over it.
    char._track_passive_history()
    state = char.__dict__.setdefault('observed_passive_intrinsics', {})
    state['see invisible'] = True
    # A monster can steal the intrinsic on the same turn. Respect later public
    # loss messages, including hallucinated wording, in their observed order.
    char._track_passive_intrinsics(messages[taste:])
    evidence = dict(property='see invisible', item_type='see invisible', public_buc='blessed',
                    ref=bound['letter'], turn=int(obs['blstats'][nh.NLE_BL_TIME]),
                    source='verified public blessed-potion consumption and normal taste',
                    permanent_grant=True)
    char.__dict__.setdefault('verified_public_quaff_effects', {})['see invisible'] = evidence
    agent.log('PUBLIC_INTRINSIC quaff ' + json.dumps(evidence, sort_keys=True))
    return True


def public_evidence(character):
    evidence = copy.deepcopy(getattr(character, 'verified_public_quaff_effects', {}))
    current = getattr(character, 'observed_passive_intrinsics', {})
    for name, row in evidence.items():
        row['currently_observed_active'] = current.get(name)
    return list(evidence.values())
