"""Decode bare JSON or exactly one JSON fence; never repair semantic fields.

Legacy Haiku uses fenced JSON (haiku_items.py:1500); this bounded expert path
accepts only the entire response as one json block, never extracts a preferred
block from prose/multiple answers. Broker validation remains unchanged.
"""
import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate expert JSON field')
        result[key] = value
    return result


def decode_json_object(raw):
    if not isinstance(raw, str):
        raise ValueError('Expert response is not text')
    text = raw.strip()
    framing = 'bare_json'
    if text.startswith('```json\n') and text.endswith('\n```') and text.count('```') == 2:
        text = text[len('```json\n'):-len('\n```')]
        framing = 'single_json_fence'
    value = json.loads(text, object_pairs_hook=_unique_object)
    if not isinstance(value, dict):
        raise ValueError('Expert response is not an object')
    return value, framing
