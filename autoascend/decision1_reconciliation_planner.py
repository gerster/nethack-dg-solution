"""Disabled referral-specific prompt tail; retains full inventory-planner authority.

The upstream route is advisory, never a public engine observation or an order to
rebase a valid objective. Validate the original internal packet first, then add
fixed protocol guidance after dynamic public state, keeping the cache prefix.
"""
import copy
import hashlib
import json
from .deepseek_item_id import DeepSeekItemIDClient

RECONCILIATION_TAIL = '''Full-planner reconciliation referral (advisory, not an engine fact):
The preceding selector requested review of the ENTIRE existing plan, not merely the next action. Decide independently from supplied current public observations. A useful parent objective does not validate all remaining substeps. For each future resource spend, check its current subject, actual mechanical benefit and prerequisites. If a remaining substep is obsolete or unsupported, return a complete revised plan that removes it while preserving any useful unfinished objective. If the original plan is actually supported, retain it and explain that reconciliation in reason; ordinary progress or uncertain future availability alone does not require revision. Do not clear an unfinished objective merely to avoid editing a defective substep. Select only one freshly offered action. No pending action has executed and no prior success or interruption proves the whole objective complete. Follow the original JSON acknowledgement and binding contracts; do not add fields.'''


class Decision1ReconciliationPlanner(DeepSeekItemIDClient):
    def _wire(self, messages):
        endpoint, payload = super()._wire(messages)
        packet = json.loads(messages[1]['content'])
        if packet.get('decision_boundary') == 'native_identify_menu':
            return endpoint, payload
        payload = copy.deepcopy(payload)
        payload['messages'][1]['content'] += '\n\n' + RECONCILIATION_TAIL
        self.request_info['reconciliation_tail_sha256'] = hashlib.sha256(
            RECONCILIATION_TAIL.encode()).hexdigest()
        return endpoint, payload
