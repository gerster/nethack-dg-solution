"""Decision1 purpose selection, explicit revision and exact operation binding.

Journal every request/response before proceeding. The owner retains its purpose
on malformed/provider errors; errors never set a permanent 'policy disabled'
latch or silently hand strategy back to the old milestone tree.
"""
import json

from autoascend.decision1_transport import Decision1Transport, Decision1TransportError
from .purpose import Phase, PurposeBook
from .loot import scalar


RULES = '''You control calm strategy for a lawful female dwarven Valkyrie in
normal NetHack 3.6.7. The objective is to acquire the Sokoban prize while alive.
Sokoban is a four-level ascending branch reached by an up staircase on the
main-dungeon level immediately below the Oracle. A staircase with an unknown
destination remains unknown; do not treat every up stair as the entrance.
Source: NetHack3.6.7 dat/dungeon.def:24,94-101; cached wiki Sokoban.
Valkyries gain intrinsic speed at experience level7 (attrib.c:80-83; cached
wiki Valkyrie). This is a useful capability, not a mandatory entrance gate.
An offered combat-readiness purpose invests in one additional experience level;
you choose whether that marginal investment is worth its food/time/danger.
Searching does not guarantee an encounter, experience, food or survival.
Choose concrete preparation and resources when they improve the chance of that
objective; preparation itself is not victory. Python supplies public facts,
physical legality and bounded native execution. It does not choose your XP,
armor, training floor or route utility. Combat, emergencies and Sokoban puzzle
execution stay native. Never invent hidden nutrition, prayer timeout, item
identity, curse/enchantment, stock, prices, destination or resources.
Visible distant threats still matter for long dressing/removal delays.
Levitation/flying are public properties, not a reason to disable strategy.
Levitation can block floor pickup and descent; use the inventory expert for
exact reversible gear/curse work when needed, or wait out a temporary source.

An unfinished purpose persists across movements, floors, emergencies and API
errors. Continue it unless a concrete opportunity, changed risk/resource or
observed failure justifies an EXPLICIT revision. Stair reversal needs a reason
grounded in current public facts; repeatedly going back and forth or searching
consumes food without guaranteed progress. Cached loot needs arrival inspection.
Arrival, lookup, inventory consultation and a submitted command are not pickup,
wear, benefit or prize. Use actual receipts and completion conditions.

Compare conditional whole-loadout AC, MC, known properties, food/time cost and
curse uncertainty. Lower AC is better; armor MC is not magic resistance.
Unknown BUC is not safe. A glove/helmet can offer physical protection even
without a large AC change. Item effects are partial public facts. Removing
layers leaves mandatory restoration obligations. Ordinary floor acquisition
here is one unit; pickup does not authorize eating, quaffing, reading or wearing.
No useful body armor is guaranteed to exist. Unknown piles are not known food.
Static mechanics precede the dynamic public packet. Select only offered IDs.'''

from autoascend.calm_fountain import RULES as FOUNTAIN_RULES
RULES += '\n' + FOUNTAIN_RULES


class DecisionOwner:
    def __init__(self, agent, journal, *, transport=None, book=None):
        self.agent, self.journal = agent, journal
        self.book = book if book is not None else PurposeBook()
        self.transport = transport if transport is not None else Decision1Transport(
            max_service_attempts=3, recover_transient=True, agent=agent)
        self.sequence = 0

    def _choose(self, question, criteria, packet, current_binding):
        if not 1 <= len(criteria) <= 255:
            raise ValueError('Decision1 choice capacity requires explicit hierarchy')
        self.sequence += 1
        body = dict(model='gemini-decision-1',
                    input=[dict(type='text', text=RULES + '\nPUBLIC STATE\n' + json.dumps(packet, sort_keys=True, default=scalar))],
                    questions={question:dict(type='choice', instructions='Select exactly one offered ID.',
                                             criteria=criteria)})
        self.journal(dict(event='decision_request', sequence=self.sequence, question=question,
                          binding=packet['binding'], body=body))
        # A malformed request may be a payload-size problem. One compact retry
        # preserves every choice and its facts; no response/choice sampling.
        try:
            result = self.transport(body)
        except Decision1TransportError as error:
            self.journal(dict(event='decision_error', sequence=self.sequence, metadata=error.metadata))
            if error.metadata.get('http_status') != 400:
                raise
            compact = dict(binding=packet['binding'], purpose=packet.get('purpose'),
                           hero=packet.get('hero'), recent_outcomes=packet.get('recent_outcomes'),
                           limits='HTTP400 recovery: full offered choice facts retained; surrounding context compacted.')
            body['input'][0]['text'] = RULES + '\nPUBLIC STATE\n' + json.dumps(compact, sort_keys=True, default=scalar)
            self.journal(dict(event='decision_compact_retry', sequence=self.sequence, body=body))
            result = self.transport(body)
        self.journal(dict(event='decision_response', sequence=self.sequence, result=result,
                          http_attempts=getattr(self.transport, 'last_attempts', None), actual_invoice='UNKNOWN'))
        if packet['binding'] != current_binding():
            self.journal(dict(event='decision_rejected_stale', sequence=self.sequence))
            return None
        choice = result.get('answers', {}).get(question, {}).get('choice')
        if choice not in criteria:
            self.journal(dict(event='decision_rejected_unoffered', sequence=self.sequence))
            return None
        return choice

    def purpose(self, offered, packet, current_binding):
        """Each alternative to an unfinished purpose is labeled as revision."""
        active = self.book.public()
        criteria, names = {}, {}
        for index, (pid, purpose) in enumerate(sorted(offered.items())):
            key = 'p' + str(index)
            revise = (active['purpose'] is not None and active['phase'] != Phase.COMPLETED.value
                      and active['purpose']['id'] != pid)
            criteria[key] = json.dumps(dict(action='EXPLICIT_REVISION' if revise else 'CONTINUE_OR_SELECT',
                                            purpose=purpose.public()), sort_keys=True, default=scalar)
            names[key] = pid, revise
        packet = dict(packet, purpose=active)
        choice = self._choose('purpose', criteria, packet, current_binding)
        if choice is None:
            return None
        pid, revise = names[choice]
        self.book.select(pid, offered, expected_binding=packet['binding'],
                         current_binding=current_binding(), revise=revise)
        self.journal(dict(event='purpose_selected', sequence=self.sequence, book=self.book.public()))
        return pid

    def operation(self, offered, packet, current_binding):
        """Only operations serving the already selected purpose are supplied."""
        if self.book.public()['purpose'] is None or self.book.phase != Phase.ACTIVE:
            raise ValueError('no active purpose for operation')
        criteria, names = {}, {}
        for index, (oid, facts) in enumerate(sorted(offered.items())):
            key = 'o' + str(index)
            criteria[key] = json.dumps(facts, sort_keys=True, default=scalar)
            names[key] = oid
        if len(criteria) == 1:
            if packet['binding'] != current_binding():
                return None
            oid = next(iter(names.values()))
            self.journal(dict(event='only_operation_continuation', purpose=self.book.public()['purpose'],
                              operation_id=oid, facts=offered[oid], model_call=False))
            return oid
        choice = self._choose('operation', criteria, dict(packet, purpose=self.book.public()), current_binding)
        return None if choice is None else names[choice]
