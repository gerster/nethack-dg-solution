"""Public item bindings across refreshes; an inventory letter is only an address."""
from dataclasses import dataclass
import re


def reference_text(item):
    return re.sub(r' \((?:being worn|weapon in hands?|on (?:left|right) hand)\)', '', item.text or '')


@dataclass(frozen=True)
class ItemReference:
    address: str
    text: str
    public_state: tuple
    known_type: tuple | None = None

    @staticmethod
    def state(item):
        # Parsed public properties only. No native object IDs or true hidden BUC.
        values = (getattr(item, field, None) for field in
                  ('category', 'status', 'modifier', 'shop_status', 'naming', 'comment', 'uses'))
        return tuple(tuple(value) if isinstance(value, (list, tuple)) else value for value in values)

    @classmethod
    def capture(cls, address, item):
        known = (item.category, item.object.name) if (
            getattr(item, 'is_unambiguous', lambda: False)()) else None
        return cls(address, reference_text(item), cls.state(item), known)

    def matches(self, item):
        return item is not None and self.text == reference_text(item) and self.public_state == self.state(item)

    def same_stack_kind(self, item, allow_identification=False):
        from .utils import _merged_text_matches
        return item is not None and self.public_state == self.state(item) and (
            _merged_text_matches(self.text, reference_text(item)) or
            _merged_text_matches(reference_text(item), self.text) or
            (allow_identification and self.known_type is not None and
             getattr(item, 'is_unambiguous', lambda: False)() and
             self.known_type == (item.category, item.object.name)))

    def resolve(self, lookup):
        item = lookup(self.address)
        return item if self.matches(item) else None
