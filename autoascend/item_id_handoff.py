"""One transaction boundary between an inventory planner and command backends.

Backend return values are claims, not proof that an engine prompt has finished.
Only public observations and the public native request enter this controller.
"""
from copy import deepcopy


def observed_effect_changed(before, after):
    """Scheduling evidence only; elapsed time alone is not an item effect.

    Keep the original observations intact for transaction receipts and stale
    action binding. Action-specific effects absent from this public projection
    (for example horn attribute restoration) are reported by their backend.
    """
    if (not comparison_available(before, after)
            or not before.get('available') or not after.get('available')
            or after.get('parsed_inventory_disagreements')):
        return False
    def without_clock(observation):
        result = dict(observation)
        result['state'] = {key: value for key, value in observation.get('state', {}).items()
                           if key != 'time'}
        return result
    return without_clock(before) != without_clock(after)


def comparison_available(before, after):
    return all(isinstance(observation, dict)
               and observation.get('available', True)
               and isinstance(observation.get('inventory'), list)
               for observation in (before, after))


def input_kind(agent):
    if getattr(agent.env, 'native_interface_enabled', False):
        request = agent.env.native_request()
        return request['kind'] if request else 'unavailable'
    return 'pending' if any(agent.last_observation['misc']) else 'command'


class InventoryHandoff:
    def __init__(self):
        self.pending_decision = False
        self.sequence = 0
        self.active = None
        self.receipts = []
        self.history = []

    def _retain(self, receipt):
        # No-op consultations are counted, but must not evict an observed
        # preparation, rejection, interruption or ambiguous effect.
        self.history.append(deepcopy(receipt))
        self.receipts = (self.receipts + [receipt])[-4:]

    def begin(self, snapshot_id, action, before, kind):
        if self.active is not None:
            raise RuntimeError('Inventory transaction already owns execution')
        self.sequence += 1
        self.active = dict(transaction=self.sequence, snapshot_id=snapshot_id,
                           action=deepcopy(action), input_before=kind,
                           public_before=deepcopy(before))
        return kind == 'command'

    def finish(self, after, kind, backend_reported, *, error=None,
               reconsider=False, rejection=None, public_item_facts_changed=False):
        receipt = self.active
        if receipt is None:
            raise RuntimeError('Inventory transaction missing')
        changed = (receipt['public_before'] != after
                   if comparison_available(receipt['public_before'], after) else None)
        if receipt['input_before'] != 'command':
            status = 'rejected_pending_input'
        elif kind != 'command':
            status = 'protocol_pending'
        elif error is not None:
            status = 'interrupted'
        elif rejection is not None:
            status = 'rejected_' + rejection
        elif receipt['action']['action'] == 'continue':
            status = 'continued'
        elif backend_reported:
            status = 'backend_verified'
        elif changed is None:
            status = 'observation_unavailable'
        elif changed or public_item_facts_changed:
            status = 'unverified_effect'
        else:
            status = 'not_executed'
        receipt.update(status=status, input_after=kind,
                       backend_reported=backend_reported, error_type=error, rejection_reason=rejection,
                       public_item_facts_changed=bool(public_item_facts_changed),
                       public_after=deepcopy(after), public_state_changed=changed)
        # Reconsider observed progress, including a partially completed action.
        # This queues no command/retry and never runs while a prompt owns input.
        # A native child may already have witnessed information and requested
        # reconsideration. The enclosing action cannot erase that event merely
        # because its final observation is unavailable or it was interrupted.
        # Only a new consultation/explicit caller acknowledgement consumes it;
        # the caller still defers while input or public state is unavailable.
        self.pending_decision |= bool(reconsider and
            status in ('backend_verified','unverified_effect','interrupted',
                       'observation_unavailable','protocol_pending'))
        receipt['fresh_decision_pending'] = self.pending_decision
        self._retain(receipt)
        self.active = None
        return receipt

    def consume_decision(self):
        self.pending_decision = False

    def context(self):
        def summarize(receipt):
            summary = {k: deepcopy(v) for k,v in receipt.items()
                       if k not in ('public_before','public_after')}
            available = comparison_available(receipt['public_before'], receipt['public_after'])
            before = receipt['public_before'] if isinstance(receipt['public_before'], dict) else {}
            after = receipt['public_after'] if isinstance(receipt['public_after'], dict) else {}
            old = {i['ref']:i['text'] for i in before['inventory']} if available else {}
            new = {i['ref']:i['text'] for i in after['inventory']} if available else {}
            summary['inventory_comparison_available'] = available
            summary['observed_inventory_changes'] = ([
                dict(ref=ref,before=old.get(ref),after=new.get(ref))
                for ref in sorted(set(old)|set(new)) if old.get(ref)!=new.get(ref)]
                if available else None)
            summary['state_before'] = deepcopy(before.get('state'))
            summary['state_after'] = deepcopy(after.get('state'))
            return summary
        summaries = [summarize(receipt) for receipt in self.receipts]
        durable = [summarize(receipt) for receipt in self.history
                   if receipt['status'] != 'continued' or receipt['public_state_changed'] is not False]
        # Scheduling flags are deliberately absent: consuming a pending event
        # must not mutate the public snapshot between consult and execute.
        return dict(recent_transactions=summaries,
                    durable_item_transactions=durable,
                    continued_consultations=sum(r['status'] == 'continued' for r in self.history),
                    limits='Backend success is separate from completed strategy. '
                           'protocol_pending/interrupted/unverified_effect are not failed-to-consume proof. '
                           'Changed refs do not prove object identity. No action is queued or retried; '
                           'each choice needs fresh public binding.')

    def external_completion(self, snapshot_id, action, before, after, *,
                            status, input_after, reconsider=False):
        """An already-owned native menu reports at its final command boundary.

        Menu selection is not a new item-use command. Its existing session,
        row acknowledgement and observation checks remain authoritative.
        """
        if input_after != 'command':
            raise ValueError('Native menu completion requires command input')
        self.sequence += 1
        receipt = dict(transaction=self.sequence, snapshot_id=snapshot_id,
                       action=deepcopy(action), boundary='native_identify_menu',
                       parent_transaction=self.active['transaction'] if self.active else None,
                       input_before='menu', input_after='command', status=status,
                       backend_reported=1 if status=='backend_verified' else 0,
                       error_type=None, rejection_reason=None,
                       public_before=deepcopy(before), public_after=deepcopy(after),
                       public_state_changed=(before!=after if comparison_available(before, after) else None),
                       fresh_decision_pending=bool(reconsider))
        self._retain(receipt)
        self.pending_decision |= bool(reconsider)
        return receipt

    def request_decision(self):
        """A witnessed external public-information gain, never a queued action."""
        self.pending_decision = True
