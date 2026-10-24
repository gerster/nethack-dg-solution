"""Lossless public-history presentation; value aliases never identify objects."""
from collections import Counter
from copy import deepcopy
import json


_FIELDS = ('adopted_plan', 'watched_facts', 'before', 'after')


def _key(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def pack_history(events):
    """Intern only exactly repeated large values, retaining every event.

    Internal history stays literal. This is a deterministic presentation of
    the entire history, not semantic summarization or object tracking.
    """
    counts = Counter(_key(event[field]) for event in events for field in _FIELDS
                     if field in event and isinstance(event[field], (dict, list)))
    identifiers = {}
    values = {}
    packed = []
    for event in events:
        row = deepcopy(event)
        references = {}
        for field in _FIELDS:
            if field not in row or not isinstance(row[field], (dict, list)):
                continue
            value = row[field]
            key = _key(value)
            if counts[key] < 2 or len(key) < 100:
                continue
            if key not in identifiers:
                identifier = 'v' + str(len(identifiers) + 1)
                identifiers[key] = identifier
                values[identifier] = deepcopy(value)
            references[field] = identifiers[key]
            del row[field]
        # Event keys are controlled by InventoryPlanningMemory, not text
        # extracted from the game. Fail explicitly if this schema ever drifts.
        if 'historical_value_refs' in row:
            raise ValueError('Reserved history presentation field')
        if references:
            row['historical_value_refs'] = references
        packed.append(row)
    return dict(encoding='exact_public_values_v1', events=packed, values=values)


def unpack_history(history):
    """Exact inverse for audits and Python consumers; never infers new facts."""
    if history['encoding'] != 'exact_public_values_v1':
        raise ValueError('Unknown history encoding')
    expanded = []
    for event in history['events']:
        row = deepcopy(event)
        for field, identifier in row.pop('historical_value_refs', {}).items():
            if field not in _FIELDS or field in row or identifier not in history['values']:
                raise ValueError('Invalid history value reference')
            row[field] = deepcopy(history['values'][identifier])
        expanded.append(row)
    return expanded
