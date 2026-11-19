"""Select one concrete public operation and bind it to its intent."""
import json

from autoascend.decision1_transport import Decision1Transport, Decision1TransportError
from .purpose import Phase, PurposeBook
from .loot import scalar


RULES = '''Choose the next strategic action for a lawful female dwarven Valkyrie
in normal NetHack 3.6.7. The objective is to acquire the Sokoban prize while alive.
Sokoban is a four-level ascending branch reached by an up staircase on the
main-dungeon level immediately below the Oracle. A staircase with an unknown
destination remains unknown; do not treat every up stair as the entrance.
On the expected entrance level, the known up stair back to the Oracle only
returns to the main dungeon. Explore for a separate up stair when safe.
Source: NetHack3.6.7 dat/dungeon.def:24,94-101; cached wiki Sokoban.
Valkyries gain intrinsic speed at experience level7 (attrib.c:80-83; cached
wiki Valkyrie). This is a useful capability, not a mandatory entrance gate.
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

Compare the offered concrete actions directly against the prize objective.
Compare specific food, gear and recovery work with the actual route choices.
A chosen stair approach continues in short steps while conditions hold.
Selecting the suggested Sokoban route can continue over verified stairs while
health, hunger and available resources permit. An unknown link is a probe and
needs a review before traversal. An unfinished intent is
context for the choice, and a change should be grounded in current public facts.
Repeated stair reversals or searching consume food without guaranteed progress.
Cached loot needs arrival inspection.
Arrival, lookup, inventory consultation and a submitted command are not pickup,
wear, benefit or prize. Use actual receipts and completion conditions.

Compare conditional whole-loadout AC, MC, known properties, food/time cost and
curse uncertainty. Lower AC is better; armor MC is not magic resistance.
Unknown BUC is not safe. A glove/helmet can offer physical protection even
without a large AC change. Item effects are partial public facts. Removing
layers leaves mandatory restoration obligations. Ordinary floor acquisition
here is one unit; pickup does not authorize eating, quaffing, reading or wearing.
Lichen and lizard corpses are nonrotting reserves (eat.c:52-53,1606-1611).
Lizard can also cure petrification (eat.c:708-711). Food value and
the value of carrying a cure are separate.
No useful body armor is guaranteed to exist. Unknown piles are not known food.
Static mechanics precede the dynamic public packet. Select only offered IDs.'''

from autoascend.calm_fountain import RULES as FOUNTAIN_RULES
RULES += '\n' + FOUNTAIN_RULES


def public_prompt(packet):
    # The binding belongs to Python and the journal. It is unnecessary for
    # selecting an offered action, which the response binds to this request.
    facts = {key: value for key, value in packet.items() if key != 'binding'}
    return RULES + '\nPUBLIC STATE\n' + json.dumps(
        facts, sort_keys=True, separators=(',', ':'), default=scalar)


class DecisionOwner:
    MAX_CHOICES = 255

    def __init__(self, agent, journal, *, transport=None, book=None):
        self.agent, self.journal = agent, journal
        self.book = book if book is not None else PurposeBook()
        self.transport = transport if transport is not None else Decision1Transport(
            max_service_attempts=3, recover_transient=True, agent=agent)
        self.sequence = 0

    def _choose(self, question, criteria, packet, current_binding):
        if not 1 <= len(criteria) <= self.MAX_CHOICES:
            raise ValueError('Decision1 choice count outside provider capacity')
        self.sequence += 1
        body = dict(model='gemini-decision-1',
                    input=[dict(type='text', text=public_prompt(packet))],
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
                           here=packet.get('here'), hero=packet.get('hero'),
                           visible_threats=packet.get('visible_threats'),
                           known_oracle_level=packet.get('known_oracle_level'),
                           recent_outcomes=packet.get('recent_outcomes'),
                           omitted_action_count=packet.get('omitted_action_count', 0),
                           limits='HTTP400 recovery: full offered choice facts retained; surrounding context compacted.')
            body['input'][0]['text'] = public_prompt(compact)
            self.journal(dict(event='decision_compact_retry', sequence=self.sequence, body=body))
            try:
                result = self.transport(body)
            except Decision1TransportError as retry_error:
                self.journal(dict(event='decision_error', sequence=self.sequence, metadata=retry_error.metadata))
                raise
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

    def next_action(self, offered, packet, current_binding):
        active = self.book.public()
        criteria, names = {}, {}
        for index, (action, (purpose, task)) in enumerate(sorted(offered.items())):
            key = 'a' + str(index)
            revise = (active['purpose'] is not None and active['phase'] != Phase.COMPLETED.value
                      and active['purpose']['id'] != purpose.id)
            facts = {k:v for k,v in task['facts'].items() if k != 'binding'}
            criteria[key] = json.dumps(dict(action_id=action[1], task_kind=action[0],
                operation=facts, purpose_id=purpose.id, purpose_kind=purpose.kind,
                revises_active_intent=revise), sort_keys=True, separators=(',', ':'), default=scalar)
            names[key] = action, revise
        # PurposeWorld already includes the same receipts in recent_outcomes.
        packet = dict(packet, purpose={k: v for k, v in active.items() if k != 'recent_outcomes'})
        if len(names) == 1:
            # The live endpoint rejects a choice question with one criterion.
            # A fresh sole action requires no model ranking.
            if packet['binding'] != current_binding():
                self.journal(dict(event='decision_rejected_stale', sequence=None))
                return None
            choice = next(iter(names))
            (task_kind, action_id), _ = names[choice]
            self.journal(dict(event='sole_admitted_action', action_id=action_id,
                              task_kind=task_kind, binding=packet['binding']))
            sequence = None
        else:
            choice = self._choose('next_action', criteria, packet, current_binding)
            if choice is None:
                return None
            sequence = self.sequence
        action, revise = names[choice]
        purpose, _ = offered[action]
        self.book.select(purpose.id, {purpose.id:purpose}, expected_binding=packet['binding'],
                         current_binding=current_binding(), revise=revise)
        self.journal(dict(event='purpose_selected', sequence=sequence, action_id=action[1],
                          task_kind=action[0], book=self.book.public()))
        return action
