"""Positive public BUC observations, scoped to one native turn.

This module does not send keys, mutate Item.status, or claim full identification.
A runtime reader must verify category selection, bounded paging and return to input.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import re
from .references import ItemReference, reference_text

_BUC_CATEGORIES = {'blessed': 'B', 'uncursed': 'U', 'cursed': 'C'}


def buc_category_selector(menu_lines, status):
    """Never use a native category accelerator whose visible meaning is unverified."""
    key = _BUC_CATEGORIES.get(status)
    if key is None:
        return None
    pattern = rf'^\s*{key}\s*[-+]\s*Items known to be {status}\s*$'
    return key if any(re.fullmatch(pattern, line, re.I) for line in menu_lines) else None


def traditional_buc_selector(menu_lines, status):
    """invent.c:3200-3251: only a VISIBLE B/U/C option on the exact I prompt.

    Never select hidden U: native I can interpret it as unpaid inventory when no
    known-uncursed objects exist. Full-menu categories use their explicit labels.
    """
    key = _BUC_CATEGORIES.get(status)
    text = ' '.join(line.strip() for line in menu_lines if line.strip())
    match = re.search(r'What type of object do you want an inventory of\?\s*\[([^\]]+)\]', text)
    return key if key is not None and match is not None and key in match[1] else None


@dataclass(frozen=True)
class BUCObservation:
    item: ItemReference
    status: str
    native_turn: int

    def value(self, lookup, native_turn):
        if native_turn != self.native_turn or self.item.resolve(lookup) is None:
            return None
        return self.status


def observe_buc_rows(status, pages, *, complete, native_turn, lookup):
    """Bind positively listed items only; absence never implies BUC knowledge.

    `complete` is a reader postcondition, not inferred from missing/empty output.
    Text mismatch, conflicting letters, unfamiliar rows and wrapping give no receipt.
    """
    if status not in _BUC_CATEGORIES or not complete or not 1 <= len(pages) <= 12:
        return ()
    rows = {}
    for page in pages:
        for line in page:
            match = re.fullmatch(r'\s*([A-Za-z])\s*[-+]\s+(.+?)\s*', line)
            if match is None:
                continue
            address, text = match.groups()
            if address in rows and rows[address] != text:
                return ()
            rows[address] = text
    if len(rows) > 52:
        return ()
    observations = []
    for address, text in rows.items():
        item = lookup(address)
        if item is None:
            continue
        # Normalize only equipped suffixes, as with every other item binding.
        if reference_text(SimpleNamespace(text=text)) != reference_text(item):
            continue
        observations.append(BUCObservation(ItemReference.capture(address, item), status, int(native_turn)))
    return tuple(observations)
