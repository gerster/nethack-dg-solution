"""Public owned unicorn horn admission; 3.6.7 apply.c:1919-1957."""
from .item import Item
from .item.consultation import public_buc


def _owned_horns(a):
    for item in a.inventory.items:
        ref = a.inventory.items.get_letter(item)
        if (ref and len(ref) == 1 and item.shop_status == Item.NOT_SHOP
                and item.is_unambiguous() and item.object.name == 'unicorn horn'):
            yield ref, item


def known_noncursed_owned_horns(a):
    """Shared cure-tool admission; parsed default status is not public BUC.

    apply.c:1919-1957 makes cursed use harmful; BotHack player.clj:285
    likewise requires noncursed knowledge. No hidden engine flags are read.
    """
    for ref, item in _owned_horns(a):
        if public_buc(a, ref, item) in ('uncursed', 'blessed'):
            yield ref, item
