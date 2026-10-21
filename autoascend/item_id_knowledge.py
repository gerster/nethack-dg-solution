"""Immutable public item-mechanics references, frozen with each bot snapshot."""
import hashlib
import json
from pathlib import Path
from . import jf_config


def extend_context(base):
    enabled = jf_config.ITEM_ID_RICH_CONTEXT
    if type(enabled) is not bool:
        raise ValueError('ITEM_ID_RICH_CONTEXT must be boolean')
    if not enabled:
        return base
    root = Path(__file__).parent
    reference = (root / 'item_id_reference.txt').read_bytes()
    manifest = json.loads((root / 'item_id_reference_manifest.json').read_text())
    if hashlib.sha256(reference).hexdigest() != manifest['sha256']:
        raise ValueError('Static item reference digest mismatch')
    return base + '\n' + reference.decode()
