"""(2026-10-10, David: 'Do you even have a concept of what high-value items are? ... give each a strategy score')
Strategic value of items for this bot (Valkyrie, early game to the Castle), 0-10: how much carrying/using the item
changes survival or progress. One table, used by the pack priority (ItemPriority: keep/drop order, never drop >= 8),
pickup and the item audit. Names are NetHack object names (objects.c).

10 game-changing  9 core kit  8 strong  7 useful  6 routine  3-5 nice to have  0-2 junk."""

VALUE = {
    # 10 -- game-changing
    'amulet of life saving': 10, 'amulet of reflection': 10, 'gray dragon scale mail': 10, 'silver dragon scale mail': 10,
    'cloak of magic resistance': 10, 'wishing': 10,          # wand of wishing (wand names are bare)
    # 9 -- core kit
    'unicorn horn': 9, 'bag of holding': 9, 'slow digestion': 9, 'free action': 9, 'speed boots': 9,
    'digging': 9, 'speed monster': 9,
    # 8 -- strong
    'magic lamp': 8, 'enchant armor': 8, 'levitation': 8, 'levitation boots': 8, 'sleep': 8, 'teleportation': 8,
    'full healing': 8, 'amulet of ESP': 8, 'blindfold': 8, 'towel': 8, 'cloak of protection': 8,
    'cloak of displacement': 8, 'gray dragon scales': 8, 'silver dragon scales': 8,
    # 7 -- useful
    'remove curse': 7, 'enchant weapon': 7, 'extra healing': 7, 'cold': 7, 'fire': 7, 'lightning': 7,
    'regeneration': 7, 'magic marker': 7, 'poison resistance': 7, 'gauntlets of power': 7, 'dwarvish mithril-coat': 7,
    'elven mithril-coat': 7, 'oilskin cloak': 7, 'oilskin sack': 6, 'amulet versus poison': 7, 'conflict': 7,
    'teleport control': 7, 'gain level': 7,
    # 6 -- routine
    'identify': 6, 'healing': 6, 'striking': 6, 'magic missile': 6, 'pick-axe': 6, 'dwarvish mattock': 5,
    'food ration': 6, 'lembas wafer': 6, 'cram ration': 5, 'protection': 6, 'scare monster': 6, 'speed': 6,
    'see invisible': 5, 'magic mapping': 6, 'gain ability': 6, 'increase damage': 6, 'helm of telepathy': 6,
    'elven cloak': 6, 'sack': 5, 'tin opener': 1,
    # 3-5 -- nice to have
    'dagger': 4, 'elven dagger': 4, 'silver dagger': 5, 'skeleton key': 4, 'lock pick': 4, 'credit card': 3,
    'K-ration': 5, 'C-ration': 5, 'fortune cookie': 3, 'apple': 3, 'carrot': 4, 'tin': 3, 'warning': 5,
    'fire resistance': 5, 'shock resistance': 5, 'cold resistance': 3, 'searching': 4, 'stealth': 3,
    # 0-2 -- junk for this bot
    'rock': 1, 'wax candle': 1, 'tallow candle': 1, 'iron chain': 0, 'heavy iron ball': 0, 'boulder': 0,
    'expensive camera': 2, 'mirror': 1, 'tin whistle': 1, 'leash': 1, 'saddle': 0, 'figurine': 1,
}


# same object name in several classes (scroll of fire vs wand of fire, ring vs wand/scroll of teleportation...):
# class-specific values win
import nle.nethack as _nh
CLASS_VALUE = {
    (_nh.SCROLL_CLASS, 'fire'): 2, (_nh.RING_CLASS, 'teleportation'): 2, (_nh.RING_CLASS, 'polymorph'): 1,
    (_nh.RING_CLASS, 'hunger'): 0, (_nh.RING_CLASS, 'aggravate monster'): 0, (_nh.POTION_CLASS, 'sleeping'): 2,
    (_nh.SPBOOK_CLASS, 'sleep'): 3, (_nh.SPBOOK_CLASS, 'identify'): 4, (_nh.SPBOOK_CLASS, 'remove curse'): 4,
    (_nh.SPBOOK_CLASS, 'healing'): 4, (_nh.SPBOOK_CLASS, 'extra healing'): 4, (_nh.SPBOOK_CLASS, 'teleport away'): 3,
    (_nh.POTION_CLASS, 'levitation'): 6, (_nh.SCROLL_CLASS, 'light'): 2,
}


def value(item):
    """Strategic value of an Item (autoascend.item.Item). Unidentified items take the best value among their
    possibilities only when all of them are >= 6 (an unknown wand / ring is worth carrying to identify), else 5 for
    magic classes and 3 otherwise. Corpses: lizard 8, lichen 5, others 0."""
    try:
        objs = list(item.objs or ())
    except Exception:  # noqa: BLE001
        return 3
    if not objs:
        return 3
    if item.is_corpse():
        name = getattr(item, 'text', '') or ''
        return 8 if 'lizard corpse' in name else 5 if 'lichen corpse' in name else 0
    cat = getattr(item, 'category', None)
    vals = [CLASS_VALUE.get((cat, o.name), VALUE.get(o.name, None)) for o in objs]
    if len(objs) == 1:
        v = vals[0]
        if v is not None:
            return v
        return 3
    known = [v for v in vals if v is not None]
    if known and min(known) >= 6 and len(known) == len(vals):
        return max(known)
    return 5 if cat in (_nh.WAND_CLASS, _nh.RING_CLASS, _nh.AMULET_CLASS) else 3
