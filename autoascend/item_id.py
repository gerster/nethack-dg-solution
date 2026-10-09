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

# do.c dosinkring(): the message after 'You drop <ring> down the drain.' (docs/id_techniques.md section 2). Searching
# and slow digestion always come back; others 1/20 ('The sink backs up, leaving ...').
SINK_MSGS = [
    (r'The ring is regurgitated', ('slow digestion',)),
    (r'got lost in the sink, but there it is', ('searching',)),
    (r'sink quivers upward', ('levitation',)),
    (r'hot water faucet flashes brightly', ('fire resistance',)),
    (r'see the ring slide right down the drain', ('free action',)),
    (r'sink looks as good as new', ('regeneration',)),
    (r'sink momentarily vanishes', ('teleportation',)),
    (r'sink transforms into a', ('polymorph',)),
    (r'The sink vanishes', ('teleportation', 'polymorph')),
    (r'You smell rotten', ('poison resistance',)),
    (r'flies buzz angrily around the sink', ('aggravate monster',)),
    (r'Static electricity surrounds the sink', ('shock resistance',)),
    (r'cold water faucet flashes brightly', ('cold resistance',)),
    (r'water flow seems (stronger|weaker) now', ('gain strength',)),
    (r'water flow seems (greater|lesser) now', ('gain constitution',)),
    (r'water flow (hits|misses) the drain', ('increase accuracy',)),
    (r"water's force seems (greater|smaller) now", ('increase damage',)),
    (r"don't see anything happen to the sink", ('invisibility',)),
    (r'see some air in the sink', ('see invisible',)),
    (r'hear loud noises coming from the drain', ('conflict',)),
    (r'being beamed aboard somewhere', ('teleport control',)),
    (r'regularly erupting geyser', ('polymorph control',)),
    (r'water flow seems fixed', ('sustain ability',)),
    (r'faucets flash brightly for a moment', ('adornment',)),
    (r'sink glows [a-z]+ for a moment', ('protection',)),     # silver / black (hcolor); 'white' is warning -- checked first
    (r'sink seems to blend into the floor', ('stealth',)),
    (r'looks nothing like a fountain', ('protection from shape changers',)),
    (r'vanishes from the sink', ('hunger',)),
    # no effect message at all, straight to the naming prompt: hunger on an empty sink (do.c: hunger prints only when
    # other objects lie there). disc97: 4 of 70 sink tests ended 'down the drain. Call a steel ring:'
    (r'down the drain\.\s+Call an? ', ('hunger',)),
]
SINK_MSGS.insert(0, (r'sink glows white for a moment', ('warning',)))

# nethackwiki Price identification (3.6) scroll groups
SCROLL_SAFE = frozenset({'identify', 'light', 'enchant weapon', 'blank paper', 'enchant armor', 'remove curse', 'mail'})
SCROLL_MEDIUM = frozenset({'confuse monster', 'destroy armor', 'fire', 'food detection', 'gold detection', 'magic mapping',
                           'scare monster', 'teleportation'})
SCROLL_DANGER = frozenset({'amnesia', 'create monster', 'earth', 'taming', 'charging', 'genocide', 'punishment',
                           'stinking cloud'})

_TABLES = {nh.POTION_CLASS: POTION_MSGS, nh.SCROLL_CLASS: SCROLL_MSGS, nh.RING_CLASS: SINK_MSGS}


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
