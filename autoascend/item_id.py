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


def _refresh_items(agent, glyph, allowed):
    """Items already parsed keep their objs until the game's text changes: narrow them in place too (idsm12: a ring
    identified as regeneration by healing stayed 'unknown' to the trial timeout and got taken off)."""
    try:
        for it in agent.inventory.items.all_items:
            if it.glyphs and it.glyphs[0] == glyph:
                objs = [o for o in it.objs if o.name in allowed]
                if objs:
                    it.objs = objs
    except Exception:  # noqa: BLE001
        pass


def learn_names(agent, item, names, why):
    """Constrain item's appearance to `names` (evidence other than a message table). Returns the names left or None."""
    im = agent.inventory.item_manager
    glyph = item.glyphs[0]
    prev = im._glyph_to_allowed_names.get(glyph)
    allowed = frozenset(names) if prev is None else frozenset(names) & prev
    if not allowed:
        return None
    im._glyph_to_allowed_names[glyph] = allowed
    try:
        left = [o.name for o in im.possible_objects_from_glyph(glyph)]
    except AssertionError:
        if prev is None:
            del im._glyph_to_allowed_names[glyph]
        else:
            im._glyph_to_allowed_names[glyph] = prev
        agent.log(f'ITEMID {item.text!r}: {sorted(allowed)} contradicts other evidence, ignored ({why})')
        return None
    _refresh_items(agent, glyph, allowed)
    agent.log(f'ITEMID {item.text!r} -> {left} ({why})')
    return left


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
            _refresh_items(agent, glyph, allowed)
            agent.log(f'ITEMID {item.text!r} -> {left} (from {message[:60]!r})')
            return left
    return None


def single_potion_public_binding(agent, item, ref):
    """Confirm the parsed singleton against the current raw public inventory."""
    try:
        if item.category != nh.POTION_CLASS or item.count != 1 or len(ref) != 1:
            return False
        return any(int(key) == ord(ref) and
                   bytes(text).split(b'\0')[0].decode('latin1') == item.text
                   for key, text in zip(agent._observation['inv_letters'],
                                        agent._observation['inv_strs']))
    except Exception:
        return False


def learn_interrupted_single_consumption(agent, item, ref, before, message, *, before_bound=False):
    """Retain a public use-message deduction after a bound bottle disappears.

    potion.c:694-711 leaves booze unnamed and can trigger confused preemption.
    This is knowledge only: no retry, action, or semantic-completion inference.
    """
    try:
        if (not before_bound or item.category != nh.POTION_CLASS or item.count != 1
                or len(ref) != 1 or before.get(ref) != item.text):
            return None
        letters = agent._observation['inv_letters']
        if ord(ref) in {int(key) for key in letters if key}:
            return None  # Consumption not confirmed by the current public row.
        return learn(agent, item, message)
    except Exception:
        # Best-effort information recovery must never replace the executor error.
        return None


# ---- BUC likelihoods (mkobj.c mksobj_init, verified 3.6.7 lines 966-1047) --------------------------------------------
# P(generated cursed | type). Rings are equally likely by type (objects.c prob 0 -> uniform); amulets use objects.c probs.
BAD_RINGS = frozenset({'teleportation', 'polymorph', 'aggravate monster', 'hunger'})      # cursed 90% + 10%/9
CHARGED_RINGS = frozenset({'adornment', 'gain strength', 'gain constitution', 'increase accuracy', 'increase damage',
                           'protection'})   # blessorcurse(3), and a negative ring is cursed 4/5 -> ~0.43
BAD_AMULETS = frozenset({'amulet of strangulation', 'amulet of change', 'amulet of restful sleep'})   # 0.9 + 0.1/20
AMULET_PROB = {'amulet of ESP': 175, 'amulet of life saving': 75, 'amulet of strangulation': 135,
               'amulet of restful sleep': 135, 'amulet versus poison': 165, 'amulet of change': 130,
               'amulet of unchanging': 45, 'amulet of reflection': 75, 'amulet of magical breathing': 65}
# rings worth nothing on trial and harmful while worn without a message (wear-test risk set)
RISKY_TRIAL_RINGS = frozenset({'conflict', 'polymorph', 'hunger', 'aggravate monster'})


def p_cursed(category, name):
    if category == nh.RING_CLASS:
        if name in BAD_RINGS:
            return 0.9 + 0.1 / 9
        if name in CHARGED_RINGS:
            return 0.43
        return 0.1
    if category == nh.AMULET_CLASS:
        return 0.9 + 0.1 * 0.05 if name in BAD_AMULETS else 0.05
    return 0.125     # blessorcurse(4) and similar: no information about the type


def posterior(category, names, cursed):
    """P(type | BUC) over the still-possible names. cursed: True / False (not cursed) / None (unknown)."""
    out = {}
    for n in names:
        prior = AMULET_PROB.get(n, 100) if category == nh.AMULET_CLASS else 1.0
        pc = p_cursed(category, n)
        out[n] = prior * (1.0 if cursed is None else pc if cursed else 1.0 - pc)
    z = sum(out.values()) or 1.0
    return {n: v / z for n, v in out.items()}


def risk(category, names, cursed, bad):
    """Posterior probability that the item is one of `bad`."""
    post = posterior(category, names, cursed)
    return sum(p for n, p in post.items() if n in bad)


# armor (mkobj.c 993-1004): the four bad shuffled types are cursed if rn2(10) (+ the 1/11 for everything);
# the rest: 0.9/11 + (1 - 0.9/11) * 0.9 * blessorcurse(10)/2 ~ 0.12
BAD_ARMOR = frozenset({'fumble boots', 'levitation boots', 'gauntlets of fumbling', 'helm of opposite alignment',
                       'dunce cap', 'cornuthaum'})   # cornuthaum: -1 Cha and no clairvoyance for a non-Wizard


def armor_risk(objs, cursed):
    """P(one of BAD_ARMOR | BUC) over the possible armor objects (objects.c probabilities)."""
    w = {}
    for o in objs:
        pc = 0.9045 if o.name in BAD_ARMOR else 0.123
        w[o.name] = max(1, getattr(o, 'prob', 1)) * (pc if cursed else 1 - pc)
    z = sum(w.values()) or 1.0
    return sum(v for n, v in w.items() if n in BAD_ARMOR) / z
