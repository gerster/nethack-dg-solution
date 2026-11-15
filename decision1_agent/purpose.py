"""Public purpose lifecycle, independent of the legacy global strategy tree.

The model chooses/revises purposes. Native receipts report facts; a floor change
or emergency does not select a new goal. No private engine state is accepted.
"""
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum


class Phase(str, Enum):
    ACTIVE = 'active'
    SUSPENDED = 'suspended'
    COMPLETED = 'completed_publicly'


@dataclass(frozen=True)
class Purpose:
    id: str
    kind: str
    target: dict
    completion: dict

    def public(self):
        return deepcopy(dict(id=self.id, kind=self.kind, target=self.target,
                             completion=self.completion))


class PurposeBook:
    """Only explicit model selection can replace an unfinished purpose."""
    def __init__(self):
        self._purpose = None
        self.phase = None
        self.revision = 0
        self.history = []

    def _event(self, event):
        self.history.append(deepcopy(event))
        self.history = self.history[-16:]

    def select(self, purpose_id, offered, *, expected_binding, current_binding,
               revise=False):
        # Bind the model's choice to the actual offered public opportunities.
        # A changed item/menu is a stale decision, never an implicit replan.
        if expected_binding != current_binding:
            raise ValueError('stale purpose selection')
        if purpose_id not in offered:
            raise ValueError('unoffered purpose')
        if self._purpose is not None and self.phase != Phase.COMPLETED:
            if purpose_id == self._purpose.id:
                if revise:
                    raise ValueError('revision must identify a different purpose')
                return
            if not revise:
                raise ValueError('unfinished purpose requires explicit model revision')
        value = offered[purpose_id]
        if not isinstance(value, Purpose) or value.id != purpose_id:
            raise ValueError('invalid offered purpose')
        old = self._purpose.id if self._purpose is not None else None
        self._purpose = deepcopy(value)
        self.phase = Phase.ACTIVE
        self.revision += 1
        self._event(dict(kind='model_revised' if revise else 'model_selected',
                         previous=old, purpose=self._purpose.public(),
                         revision=self.revision))

    def suspend_for_native_emergency(self, public_reason):
        if self._purpose is not None and self.phase != Phase.COMPLETED:
            self.phase = Phase.SUSPENDED
            self._event(dict(kind='native_emergency', reason=public_reason))

    def resume_at_safe_boundary(self):
        if self.phase == Phase.SUSPENDED:
            self.phase = Phase.ACTIVE
            self._event(dict(kind='resumed_same_purpose', purpose_id=self._purpose.id))

    def operation_receipt(self, *, purpose_id, operation_id, before, after,
                          public_effects):
        if self._purpose is None or purpose_id != self._purpose.id:
            raise ValueError('receipt belongs to another purpose')
        if after['step'] < before['step']:
            raise ValueError('non-monotonic public receipt')
        # Movement does not prove the purpose succeeded. Effects are observed
        # facts supplied by the native adapter, never model assertions.
        self._event(dict(kind='operation_returned', purpose_id=purpose_id,
                         operation_id=operation_id, before=before, after=after,
                         native_inputs=after['step']-before['step'],
                         public_effects=public_effects))

    def complete_from_observation(self, *, purpose_id, criterion, public_evidence):
        if self._purpose is None or purpose_id != self._purpose.id:
            raise ValueError('wrong purpose completion')
        if criterion != self._purpose.completion or not public_evidence:
            raise ValueError('completion requires matching criterion and public evidence')
        self.phase = Phase.COMPLETED
        self._event(dict(kind='completed_publicly', purpose_id=purpose_id,
                         criterion=criterion, evidence=public_evidence))

    def public(self):
        return deepcopy(dict(purpose=None if self._purpose is None else self._purpose.public(),
                             phase=None if self.phase is None else self.phase.value,
                             revision=self.revision, recent_outcomes=self.history))
