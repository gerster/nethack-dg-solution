"""One transaction boundary between an inventory planner and command backends.

Backend return values are claims, not proof that an engine prompt has finished.
Only public observations and the public native request enter this controller.
"""
from copy import deepcopy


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

    def begin(self, snapshot_id, action, before, kind):
        if self.active is not None:
            raise RuntimeError('Inventory transaction already owns execution')
        self.sequence += 1
        self.active = dict(transaction=self.sequence, snapshot_id=snapshot_id,
                           action=deepcopy(action), input_before=kind,
                           public_before=deepcopy(before))
        return kind == 'command'

    def finish(self, after, kind, backend_reported, *, error=None,
               reconsider=False, rejection=None):
        receipt = self.active
        if receipt is None:
            raise RuntimeError('Inventory transaction missing')
        changed = receipt['public_before'] != after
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
        elif changed:
            status = 'unverified_effect'
        else:
            status = 'not_executed'
        receipt.update(status=status, input_after=kind,
                       backend_reported=backend_reported, error_type=error, rejection_reason=rejection,
                       public_after=deepcopy(after), public_state_changed=changed)
        # No blind action retry. A new decision is allowed only at normal
        # input after a backend's verified progress; signature guards remain.
        self.pending_decision = bool(status == 'backend_verified' and reconsider)
        receipt['fresh_decision_pending'] = self.pending_decision
        self.receipts = (self.receipts + [receipt])[-4:]
        self.active = None
        return receipt

    def consume_decision(self):
        self.pending_decision = False

    def context(self):
        summaries = []
        for receipt in self.receipts:
            summary = {k: deepcopy(v) for k,v in receipt.items()
                       if k not in ('public_before','public_after')}
            before = receipt['public_before'] or {}
            after = receipt['public_after'] or {}
            old = {i['ref']:i['text'] for i in before.get('inventory',[])}
            new = {i['ref']:i['text'] for i in after.get('inventory',[])}
            summary['observed_inventory_changes'] = [
                dict(ref=ref,before=old.get(ref),after=new.get(ref))
                for ref in sorted(set(old)|set(new)) if old.get(ref)!=new.get(ref)]
            summary['state_before'] = deepcopy(before.get('state'))
            summary['state_after'] = deepcopy(after.get('state'))
            summaries.append(summary)
        # Scheduling flags are deliberately absent: consuming a pending event
        # must not mutate the public snapshot between consult and execute.
        return dict(recent_transactions=summaries,
                    limits='Backend success is separate from completed strategy. '
                           'protocol_pending/interrupted/unverified_effect are not failed-to-consume proof. '
                           'Changed refs do not prove object identity. No action is queued or retried; '
                           'each choice needs fresh public binding.')
