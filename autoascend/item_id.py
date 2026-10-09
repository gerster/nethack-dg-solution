"""(2026-10-09, David: 'item identification is one of the major aspects of the early game ... it should be using every
spoiler in the book') Item identification knowledge, in one place.

The item manager narrows an appearance (glyph) to the object types it can still be; this module adds constraints from
evidence the bot observes, through ItemManager._glyph_to_allowed_names:

- use-test messages that NetHack does NOT turn into a formal identification (potion.c peffects 'unkn++',
  read.c seffects strange_feeling / known stays FALSE). Strings copied from the 3.6.7 source.
- (planned) sinks, pet BUC behaviour, 'Call it' naming, elimination by discoveries.

learn(agent, item, kind, message) is called after a quaff/read test; it returns the names it narrowed to (or None).
"""
import re

import nle.nethack as nh

# potion.c peffects(): messages for potions that stay unidentified
POTION_MSGS = [
    (r'This tastes like water\.', ('water',)),
    (r'Ooph!\s+This tastes like', ('booze',)),
    (r'This makes you feel (great|good|mediocre)', ('restore ability',)),
    (r'This tastes like [a-z ]*juice|Yecch!\s+This tastes rotten', ('see invisible', 'fruit juice')),
    (r'You feel lonely\.', ('monster detection',)),
    (r'Ulch!\s+That potion tasted foul', ('gain ability',)),
    (r'Your legs get new energy', ('speed',)),
    (r'What a trippy feeling', ('confusion',)),
    (r'This tastes sour|This burns', ('acid', 'water')),       # holy/unholy water burns some, acid unkn++ too
    (r'You have an uneasy feeling\.\.\.', ('enlightenment',)),   # cursed enlightenment (with the ellipsis)
    (r'It tasted bad\.', ('gain level',)),                       # cursed gain level that can't rise
]

# read.c seffects(): scrolls whose effect leaves them unidentified (strange_feeling and friends)
SCROLL_MSGS = [
    (r'Your skin glows then fades|Your skin feels warm for a moment', ('enchant armor',)),
    (r'Your bones itch|Your skin itches', ('destroy armor',)),
    (r'Your hands begin to (glow|tingle)', ('confuse monster',)),
    (r'You hear (maniacal laughter|sad wailing)', ('scare monster',)),
    (r'You feel like (someone is helping you|you need some help)', ('remove curse',)),
    (r'You feel (very )?disoriented for a moment', ('teleportation',)),
    (r'Oh, look, what a pretty fire|You feel a pleasant warmth', ('fire',)),
    (r'You feel materially poor', ('gold detection',)),
    (r'Your nose twitches', ('food detection',)),
    (r'Your hands twitch', ('enchant weapon',)),
]

# nethackwiki Price identification (3.6) scroll groups
SCROLL_SAFE = frozenset({'identify', 'light', 'enchant weapon', 'blank paper', 'enchant armor', 'remove curse', 'mail'})
SCROLL_MEDIUM = frozenset({'confuse monster', 'destroy armor', 'fire', 'food detection', 'gold detection', 'magic mapping',
                           'scare monster', 'teleportation'})
SCROLL_DANGER = frozenset({'amnesia', 'create monster', 'earth', 'taming', 'charging', 'genocide', 'punishment',
                           'stinking cloud'})

_TABLES = {nh.POTION_CLASS: POTION_MSGS, nh.SCROLL_CLASS: SCROLL_MSGS}


def learn(agent, item, message):
    """Narrow item's appearance by a use-test message. Returns the allowed names, or None."""
    table = _TABLES.get(getattr(item, 'category', None))
    if not table or not message or not item.glyphs:
        return None
    for pat, names in table:
        if re.search(pat, message):
            im = agent.inventory.item_manager
            glyph = item.glyphs[0]
            prev = im._glyph_to_allowed_names.get(glyph)
            allowed = frozenset(names) if prev is None else frozenset(names) & prev
            if not allowed:
                agent.log(f'ITEMID conflict for {item.text!r}: {sorted(names)} vs earlier {sorted(prev)}')
                return None
            im._glyph_to_allowed_names[glyph] = allowed
            try:
                left = [o.name for o in im.possible_objects_from_glyph(glyph)]
            except AssertionError:
                # a price range or engrave result contradicts the table: drop the new constraint
                if prev is None:
                    del im._glyph_to_allowed_names[glyph]
                else:
                    im._glyph_to_allowed_names[glyph] = prev
                agent.log(f'ITEMID {item.text!r}: {sorted(allowed)} contradicts other evidence, ignored')
                return None
            agent.log(f'ITEMID {item.text!r} -> {left} (from {message[:60]!r})')
            return left
    return None
