"""Public meal receipts shared across bot and inventory advisor.

NetHack3.6.7 eat.c:2601-2616 resumes current meal before the new-meal
rotten check at2674-2687. Public evidence never proves victual.piece identity.
"""
from copy import deepcopy
from . import jf_config


def enabled():
    value = jf_config.ITEM_ID_MEAL_PROGRESS
    if type(value) is not bool:
        raise ValueError('Invalid public meal-progress flag')
    return value


class MealProgress:
    def __init__(self, agent):
        self.agent = agent
        self.active = None
        self.last = None
        self.generation = 0
        self._last_message = None

    def begin(self, item):
        if not enabled():return
        # Every food selection supersedes the previous meal, including floor
        # food and unsupported types. An older partial item cannot inherit it.
        self.generation += 1
        self.last = None
        self._last_message = self.agent.single_message or ''
        self.active = dict(generation=self.generation,
            started_turn=int(self.agent.blstats.time),
            selected_text=item.text, selected_ref=None,
            selected_count=int(item.count), signals=[])
        if item in self.agent.inventory.items:
            self.active['selected_ref'] = self.agent.inventory.items.get_letter(item)

    def observe(self):
        if not enabled() or self.active is None:return
        message = self.agent.single_message or ''
        if message == self._last_message:return
        self._last_message = message
        patterns = [('rotten_effect', 'Blecch!  Rotten'),
                    ('blackout', 'The world spins and'),
                    ('resumed', 'You resume '),
                    ('finished', 'You finish eating '),
                    ('stopped', 'You stop eating')]
        for signal, text in patterns:
            if text not in message:continue
            receipt = dict(signal=signal, turn=int(self.agent.blstats.time))
            if not any(s['signal']==signal for s in self.active['signals']):
                self.active['signals'].append(receipt)

    def finish(self):
        if not enabled() or self.active is None:return
        self.observe()
        self.last = self.active
        self.last['returned_turn'] = int(self.agent.blstats.time)
        self.last['outcome'] = ('public_finish_observed' if any(
            s['signal']=='finished' for s in self.last['signals']) else 'completion_not_observed')
        self.active = None

    def public(self):
        if not enabled() or self.last is None:return None
        result = deepcopy(self.last)
        result['resumption_uncertainty'] = dict(
            engine_current_meal='UNKNOWN', same_object_identity='UNVERIFIED',
            remaining_nutrition='UNKNOWN', guaranteed_no_new_rotten_check=False)
        # A ref is only a current address. Report current text separately;
        # neither equal text nor a partly-eaten label proves engine identity.
        inv = self.agent.inventory.items
        result['current_item_at_selected_ref'] = None
        if inv._inventory_valid and self.last['selected_ref'] is not None:
            item = next((i for i in inv if inv.get_letter(i)==self.last['selected_ref']), None)
            if item is not None:
                result['current_item_at_selected_ref'] = dict(text=item.text,count=int(item.count))
        result['limits'] = ('Historical public meal evidence, not engine meal-pointer or remaining-nutrition knowledge. '
            'Every later bot food selection supersedes this record. Mutable refs/current text do not prove identity. '
            'Only a fresh offered meal may be selected; interruption is not permanent inedibility or guaranteed safe resumption.')
        return result


PROFILE = '''Public meal progress (NetHack3.6.7 eat.c:2601-2616,2674-2687):
A rotten-food blackout can interrupt a meal without making its remainder permanently unusable.
Selecting the engine's still-current meal resumes it before the new-meal rotten check.
Selecting another food can replace that current meal; a partly eaten label alone does not prove safe resumption.
Use last_meal_progress as historical public evidence alongside the current offered actions and observations.
Its resumption_uncertainty fields are binding evidence limits: engine_current_meal UNKNOWN and
same_object_identity UNVERIFIED mean you cannot assert that any item is the engine current meal
or that selecting it will avoid a new rotten check. Even the most-recent selected ref is only a lead.
A justified choice may ATTEMPT to resume an offered meal, with uncertain remaining nutrition and
possible renewed rotten effects; explain that conditional benefit rather than claiming guaranteed resumption.
Do not declare all previously rotten food unusable forever, or promise that a ref/text match guarantees resumption.
Do not count a blackout as completed nutrition restoration. Reassess from the observed result; no future meal is queued.
'''
