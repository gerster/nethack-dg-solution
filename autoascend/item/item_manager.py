import functools
import re

import nle.nethack as nh
from nle.nethack import actions as A

from autoascend import objects as O, utils
from autoascend.character import Character
from autoascend.glyph import MON
from autoascend.item import Item


class TruncatedItemText(ValueError):
    """A native menu cut off information needed to interpret an item safely."""


class ContainerContent:
    def __init__(self):
        self.reset()

    def reset(self):
        self.items = []
        self.locked = False

    def __iter__(self):
        return iter(self.items)

    def weight(self):
        if self.locked:
            return 100000
        return sum((item.weight() for item in self.items))



_SING_ONE_OFF = {'children': 'child', 'cubi': 'cubus', 'culi': 'culus', 'djinn': 'djinni', 'erinyes': 'erinys',
                 'feet': 'foot', 'fungi': 'fungus', 'geese': 'goose', 'knives': 'knife', 'labra': 'labrum',
                 'lice': 'louse', 'mice': 'mouse', 'mumakil': 'mumak', 'nemeses': 'nemesis', 'ova': 'ovum',
                 'oxen': 'ox', 'passersby': 'passerby', 'rtices': 'rtex', 'sera': 'serum', 'staves': 'staff',
                 'teeth': 'tooth'}
_SING_AS_IS = ('boots', 'shoes', 'gloves', 'lenses', 'scales', 'eyes', 'gauntlets', 'iron bars', 'shuriken',
               'erinys', 'manes', 'aklys', 'amnesia', 'detect monsters', 'paralysis', 'shape changers', 'nemesis')


def makesingular(s):
    """port of objnam.c makesingular() (NetHack 3.6.7): '2 rubies' -> ruby, 'quarterstaves' -> quarterstaff"""
    m = re.search(r' of | labeled | called | named | from | in | on | with', s)
    head, excess = (s[:m.start()], s[m.start():]) if m else (s, '')
    for plur, sing in _SING_ONE_OFF.items():
        if head.endswith(plur):
            return head[:-len(plur)] + sing + excess
    if head.endswith(_SING_AS_IS):
        return s
    if head.endswith('s'):
        if head.endswith('es'):
            if head.endswith('ies'):
                if head.endswith(('cookies', 'mbies', 'yries')) or re.search(r'(^| )(pies|genies)$', head):
                    return head[:-1] + excess
                return head[:-3] + 'y' + excess
            if len(head) >= 4 and head.endswith('ves') and head[-4] in 'lraeiou':
                if head.endswith(('cloves', 'nerves')):
                    return head[:-1] + excess
                return head[:-3] + 'f' + excess
            if head.endswith(('eses', 'oxes', 'nxes', 'ches', 'zes', 'shes', 'uses', 'sses', 'atoes', 'dingoes', 'Aleaxes')):
                return head[:-2] + excess
        elif head.endswith('us'):
            if not head.endswith(('tengus', 'hezrous')):
                return s
        elif head.endswith('ss') or head.endswith('lens'):
            return s
        return head[:-1] + excess
    if head.endswith('men') and not head.endswith(('albumen', 'bitumen', 'lumen', 'abdomen', 'hymen')):
        return head[:-2] + 'an' + excess
    if head.endswith(('matzot', 'ae')):
        return head[:-1] + excess
    return s

class ItemManager:
    def __init__(self, agent):
        self.agent = agent
        self.object_to_glyph = {}
        self.glyph_to_object = {}
        self._last_object_glyph_mapping_update_step = None
        self._glyph_to_price_range = {}

        self._is_not_bag_of_tricks = set()

        # the container content should be edited instead of creating new one if exists.
        # Item.content keeps reference to it
        self.container_contents = {}  # container_id -> ContainerContent
        self._last_container_identifier = 0

        self._glyph_to_possible_wand_types = {}
        # (2026-10-09) item_id.py: 'this appearance is one of these object names' from use-test messages, sinks, pets...
        self._glyph_to_allowed_names = {}
        self._already_engraved_glyphs = set()
        self.game_discovered_scrolls = None
        self.discovery_observed_step = None

    def on_panic(self):
        self.update_object_glyph_mapping()

    def update(self):
        if self._last_object_glyph_mapping_update_step is None or \
                self._last_object_glyph_mapping_update_step + 200 < self.agent.step_count:
            self.update_object_glyph_mapping()

    @staticmethod
    def _scroll_recipe_names(lines):
        names = set()
        for line in lines:
            match = re.match(r'^scroll of (.+?)(?: called | \(|$)', line.lstrip('* '))
            if match:
                name = match.group(1)
                try:
                    obj = O.from_name(name, nh.SCROLL_CLASS)
                    if O.get_category(obj) == nh.SCROLL_CLASS:
                        names.add(name)
                except (KeyError, AssertionError, ValueError):
                    continue
        return names

    def update_object_glyph_mapping(self):
        with self.agent.atom_operation():
            self.agent.step(A.Command.KNOWN)
            self.game_discovered_scrolls = self._scroll_recipe_names(self.agent.popup)
            self.discovery_observed_step = self.agent.step_count
            for line in self.agent.popup:
                # o_init.c:484-486 marks only pre-discovered types with '*'.
                # Normal learned types carry the same public name/appearance.
                match = re.fullmatch(r'(.+?) \(([^()]*)\)', line.lstrip('* '))
                if match:
                    name = match[1].split(' called ', 1)[0].strip()
                    desc = match[2].strip()
                    # Unknown called appearances and artifact/heading text are
                    # not formal type discoveries (objnam.c:108-181).
                    try:
                        n_objs, n_glyphs = ItemManager.parse_name(name)
                    except (AssertionError, KeyError, ValueError):
                        continue
                    if len(n_objs) != 1:
                        continue
                    try:
                        d_glyphs = O.desc_to_glyphs(desc, O.get_category(n_objs[0]))
                    except AssertionError:
                        continue  # Not a recognized public object appearance.
                    if len(n_objs) == 1 and len(d_glyphs) == 1:
                        obj, glyph = n_objs[0], d_glyphs[0]

                        assert glyph not in self.glyph_to_object or self.glyph_to_object[glyph] == obj
                        self.glyph_to_object[glyph] = obj
                        assert obj not in self.object_to_glyph or self.object_to_glyph[obj] == glyph
                        self.object_to_glyph[obj] = glyph

            self._last_object_glyph_mapping_update_step = self.agent.step_count

    def _get_new_container_identifier(self):
        ret = self._last_container_identifier
        self._last_container_identifier += 1
        return str(ret)

    @staticmethod
    def shop_quote_text(text):
        """Recover native far-look price boundaries lost by wrapped UI lines.
        objnam.c:1273-1284 formats this suffix; accept whitespace variation only.
        """
        match = re.search(r'((?:an? |the |[0-9]+ )[^()\n]*?\(for sale,\s*(?:[0-9]+ aum,\s*)?[0-9]+\s*(?:zorkmids?|gold pieces?)\))', text)
        if match is None:
            return None
        return re.sub(r'\s*\(for sale,\s*', ' (for sale, ', match[1])

    def _buy_price_identification(self, quoted_items=None):
        if self.agent.blstats.charisma <= 5:
            charisma_multiplier = 2
        elif self.agent.blstats.charisma <= 7:
            charisma_multiplier = 1.5
        elif self.agent.blstats.charisma <= 10:
            charisma_multiplier = 1 + 1 / 3
        elif self.agent.blstats.charisma <= 15:
            charisma_multiplier = 1
        elif self.agent.blstats.charisma <= 17:
            charisma_multiplier = 3 / 4
        elif self.agent.blstats.charisma <= 18:
            charisma_multiplier = 2 / 3
        else:
            charisma_multiplier = 1 / 2

        if (self.agent.character.role == Character.TOURIST and self.agent.blstats.experience_level < 15) or \
                (self.agent.inventory.items.shirt is not None and self.agent.inventory.items.suit is None and
                 self.agent.inventory.items.cloak is None) or \
                (self.agent.inventory.items.helm is not None and self.agent.inventory.items.helm.is_unambiguous() and
                 self.agent.inventory.items.helm.object == O.from_name('dunce cap')):
            dupe_multiplier = (4 / 3, 4 / 3)
        elif self.agent.inventory.items.helm is not None and \
                any(((obj == O.from_name('dunce cap')) for obj in self.agent.inventory.items.helm.objs)):
            dupe_multiplier = (4 / 3, 1)
        else:
            dupe_multiplier = (1, 1)

        for item in (self.agent.inventory.items_below_me if quoted_items is None else quoted_items):
            if item.shop_status == Item.FOR_SALE and not item.is_unambiguous() and len(item.glyphs) == 1 and \
                    isinstance(item.objs[0], (O.Armor, O.Ring, O.Wand, O.Scroll, O.Potion, O.Tool)):
                # TODO: not an artifact
                # TODO: Base price of partly eaten food, uncursed water, and (x:-1) wands is 0.
                assert item.price % item.count == 0
                low = int(item.price / item.count / charisma_multiplier / (4 / 3) / dupe_multiplier[0])
                if isinstance(item.objs[0], (O.Weapon, O.Armor)):
                    low = 0  # +10 zorkmoids for each point of enchantment

                if low <= 5:
                    low = 0
                high = int(item.price / item.count / charisma_multiplier / dupe_multiplier[1]) + 1
                if item.glyphs[0] in self._glyph_to_price_range:
                    l, h = self._glyph_to_price_range[item.glyphs[0]]
                    low = max(low, l)
                    high = min(high, h)
                # shk.c:3410-3418: spent wands and plain water have a special
                # zero base price, quoted as5 before modifiers. A quote which
                # fits no remaining normal cost is inconclusive, not a type.
                possibilities = self.possible_objects_from_glyph(item.glyphs[0])
                if low > high or not any(low <= obj.cost <= high for obj in possibilities):
                    self.agent.log(f'SHOP price evidence inconclusive: {item.text!r}; base range {low}-{high}')
                    continue
                self._glyph_to_price_range[item.glyphs[0]] = (low, high)

                # update mapping for that object
                self.possible_objects_from_glyph(item.glyphs[0])

        from autoascend import jf_config as _jfc
        if _jfc.ITEM_ECONOMY_MODE:
            from autoascend.item_economy import get_controller as _get_econ_ctrl
            econ = _get_econ_ctrl(self.agent)
            if econ is not None and not econ.is_parity:
                lv_key = self.agent.current_level().key()
                for item in (self.agent.inventory.items_below_me if quoted_items is None else quoted_items):
                    econ.on_buy_quote(item, level_key=lv_key)

    def price_identification(self):
        if self.agent.character.prop.hallu:
            return
        if not self.agent.current_level().shop_interior[self.agent.blstats.y, self.agent.blstats.x]:
            return

        self._buy_price_identification()

    def update_possible_objects(self, item):
        possibilities_from_glyphs = set.union(*(set(self.possible_objects_from_glyph(glyph)) for glyph in item.glyphs))
        item.objs = [o for o in item.objs if o in possibilities_from_glyphs]
        assert len(item.objs)

    def get_item_from_text(self, text, category=None, glyph=None, *, position, visible_text_limit=None):
        # position acts as a container identifier if the container is not called. If the item is in inventory set it to None

        if self.agent.character.prop.hallu:
            glyph = None

        if visible_text_limit is not None and len(text) == visible_text_limit and not text.endswith(')'):
            # tty/wintty.c:3041-3046 clips the menu including its four-character
            # selector prefix, leaving fewer description columns than inv_strs.
            # Complete only an unambiguous native no-charge annotation. Never
            # strip a partial price and reinterpret merchandise as owned/free.
            suffix = re.search(r' \(([^)]*)$', text)
            cut = suffix.group(1) if suffix else ''
            if cut.startswith('no ') and 'no charge'.startswith(cut):
                text = text[:suffix.start()] + ' (no charge)'
                self.agent.log('PARSER completed clipped floor no-charge annotation')
            else:
                raise TruncatedItemText(text)

        try:
            objs, glyphs, count, status, modifier, *args = \
                self.parse_text(text, category, glyph)
            category = O.get_category(objs[0])
        except:
            # TODO: when blind, it may not work as expected, e.g. "a shield", "a gem", "a potion", etc
            if self.agent.character.prop.blind:
                obj = O.from_name('unknown')
                glyphs = O.possible_glyphs_from_object(obj)
                return Item([obj], glyphs, text=text)
            raise

        possibilities_from_glyphs = set.union(*(set(self.possible_objects_from_glyph(glyph)) for glyph in glyphs))
        if not [o for o in objs if o in possibilities_from_glyphs] and objs:
            # (2026-10-10) the game's own text contradicts what we inferred (hunt8: 'a cursed ring of hunger' on a glyph
            # we had narrowed to regeneration -> 207 asserts): the game is right. Forget our constraints on these glyphs.
            for g in glyphs:
                o = self.glyph_to_object.pop(g, None)
                if o is not None and self.object_to_glyph.get(o) == g:
                    self.object_to_glyph.pop(o, None)
                for d in (self._glyph_to_allowed_names, self._glyph_to_price_range, self._glyph_to_possible_wand_types):
                    d.pop(g, None)
            for o in objs:   # ... and the true object wrongly pinned to another appearance
                og = self.object_to_glyph.get(o)
                if og is not None and og not in glyphs:
                    self.object_to_glyph.pop(o, None)
                    if self.glyph_to_object.get(og) == o:
                        self.glyph_to_object.pop(og, None)
            try:
                self.agent.log(f'ITEMID belief corrected by the game: {text!r} '
                               f'(we had {[o.name for o in possibilities_from_glyphs]})')
            except Exception:  # noqa: BLE001
                pass
            possibilities_from_glyphs = set.union(*(set(self.possible_objects_from_glyph(glyph)) for glyph in glyphs))
        objs = [o for o in objs if o in possibilities_from_glyphs]
        assert len(objs), ([O.objects[g - nh.GLYPH_OBJ_OFF].desc for g in glyphs],
                           [o.name for o in possibilities_from_glyphs], text)

        if status == Item.UNKNOWN and (
                self.agent.character.role == Character.PRIEST or
                (modifier is not None and category not in [nh.ARMOR_CLASS, nh.RING_CLASS])):
            # TODO: amulets of yendor
            status = Item.UNCURSED

        old_objs = None
        old_glyphs = None
        while old_objs != objs or old_glyphs != glyphs:
            old_objs = objs
            old_glyphs = glyphs

            objs = [o for o in objs if o not in self.object_to_glyph or self.object_to_glyph[o] in glyphs]
            glyphs = [g for g in glyphs if g not in self.glyph_to_object or self.glyph_to_object[g] in objs]
            if len(objs) == 1 and len(glyphs) == 1:
                assert glyphs[0] not in self.glyph_to_object or self.glyph_to_object[glyphs[0]] == objs[0]
                self.glyph_to_object[glyphs[0]] = objs[0]
                assert objs[0] not in self.object_to_glyph or self.object_to_glyph[objs[0]] == glyphs[0]
                self.object_to_glyph[objs[0]] = glyphs[0]
            elif len(objs) == 1 and objs[0] in self.object_to_glyph:
                glyphs = [self.object_to_glyph[objs[0]]]
            elif len(glyphs) == 1 and glyphs[0] in self.glyph_to_object:
                objs = [self.glyph_to_object[glyphs[0]]]

        item = Item(objs, glyphs, count, status, modifier, *args, text)

        if item.is_possible_container() or item.is_container():
            if item.comment:
                identifier = item.comment
            else:
                if position is not None:
                    identifier = position
                else:
                    identifier = self._get_new_container_identifier()
            item.container_id = identifier
            if identifier in self.container_contents:
                item.content = self.container_contents[identifier]
                if len(item.glyphs) == 1 and item.glyphs[0] not in self._is_not_bag_of_tricks:
                    self._is_not_bag_of_tricks.add(item.glyphs[0])
                    self.update_possible_objects(item)

        # (2026-10-09) whether the game actually showed a BUC: the line below calls every unknown item uncursed, which
        # let wear_unknown_amulet put on a cursed strangulation as 'uncursed' (disc35 s10360). Risky put-ons check this.
        item.buc_seen = item.status != Item.UNKNOWN
        # FIXME: it gives a better score. Implement it in item equipping
        if item.status == Item.UNKNOWN:
            item.status = Item.UNCURSED

        return item

    def possible_objects_from_glyph(self, glyph):
        """ Get possible objects and update glyph_to_object and object_to_glyph when object isn't unambiguous.
        """
        assert nh.glyph_is_object(glyph)
        if glyph in self.glyph_to_object:
            return [self.glyph_to_object[glyph]]

        objs = []
        for obj in O.possibilities_from_glyph(glyph):
            if obj in self.object_to_glyph:
                continue
            if glyph in self._glyph_to_price_range and hasattr(obj, 'cost') and \
                    not self._glyph_to_price_range[glyph][0] <= obj.cost <= self._glyph_to_price_range[glyph][1]:
                continue
            if glyph in self._glyph_to_possible_wand_types and obj not in self._glyph_to_possible_wand_types[glyph]:
                continue
            if glyph in self._glyph_to_allowed_names and obj.name not in self._glyph_to_allowed_names[glyph]:
                continue
            if glyph in self._is_not_bag_of_tricks and obj.name == 'bag of tricks':
                continue
            objs.append(obj)

        if len(objs) == 1:
            self.glyph_to_object[glyph] = objs[0]
            assert objs[0] not in self.object_to_glyph
            self.object_to_glyph[objs[0]] = glyph

            # Resolve other appearances lazily when actually queried. A shuffle
            # is injective, not onto every description: objects.c:1043-1046
            # supplies surplus wand descriptions (o_init.c:71-98 shuffles them).
            # Recursing over unobserved glyphs invents a final-type mapping for
            # an unused appearance, then empties the remaining candidates.
        assert len(objs), (O.objects[glyph - nh.GLYPH_OBJ_OFF].desc,
                           self._glyph_to_price_range.get(glyph))
        return objs

    @staticmethod
    @utils.copy_result
    @functools.lru_cache(1024 * 1024)
    def parse_text(text, category=None, glyph=None):
        assert glyph is None or nh.glyph_is_normal_object(glyph), glyph

        if category is None and glyph is not None:
            category = ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)
        assert glyph is None or category is None or category == ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)

        assert category not in [nh.RANDOM_CLASS]

        matches = re.findall(
            r'^(a|an|the|\d+)'
            r'( empty)?'
            r'( (cursed|uncursed|blessed))?'
            r'( (very |thoroughly )?(rustproof|corrodeproof|fireproof|fixed|poisoned|corroded|rusty|burnt|rotted|partly eaten|partly used|diluted|unlocked|locked|moist|wet|greased))*'
            r'( ([+-]\d+))? '
            r"([a-zA-z0-9-!'# ]+)"
            r'( \((?:\d+ aum, )?([0-9]+:-?[0-9]+|no charge)\))?'   # cancelled wands show -1; objnam.c:1144
            r'( \(([a-zA-Z0-9; ]+(, flickering|, gleaming|, glimmering|, lit)?[a-zA-Z0-9; ]*)\))?'
            r'( \((for sale|unpaid), (\d+ aum, )?((\d+)[a-zA-Z- ]+|no charge)\))?'
            r'$',
            text)
        assert len(matches) <= 1, text
        if not matches and len(text) >= 78 and '(' in text and not text.endswith(')'):
            # (2026-10-09) NLE cuts inventory lines at 80 chars: '... war hammer named Mjollnir (weap' failed the regex on
            # every step (486 panics in one game, ~34/132 games hit parse asserts). Drop the cut-off parenthesis.
            # (2026-10-10) ... but complete a cut-off equip state first: 'thoroughly corroded +0 pair of iron shoes
            # (being worn' parsed as unworn and wear() asserted 'You are already wearing that!' 14147 times (disc128)
            cut = re.search(r' \(([^)]*)$', text).group(1)
            for full in ('being worn', 'weapon in hand', 'weapon in hands', 'wielded', 'on left hand', 'on right hand',
                         'in quiver', 'at the ready', 'alternate weapon; not wielded'):
                if cut and full.startswith(cut):
                    return ItemManager.parse_text(text[:len(text) - len(cut)] + full + ')', category, glyph)
            return ItemManager.parse_text(re.sub(r' \([^)]*$', '', text), category, glyph)
        assert len(matches), (text, len(text))

        (
            count,
            effects1,
            _, status,
            effects2, _, _,
            _, modifier,
            name,
            _, uses,
            _, info, _,
            _, shop_status, _, _, shop_price
        ) = matches[0]
        # TODO: effects, uses

        # rings: a foocubus puts one on (s6 dive): an unparsed '(on right hand)' blinded the whole inventory
        # (polymorphed, a ring sits 'on right foreclaw' / 'on left paw': objnam.c body_part(HAND); the assert
        # below stalled CASTLE_POLY forms, pwc-dp12 jf27-s8)
        if info in {'being worn', 'being worn; slippery', 'wielded', 'chained to you',
                    'on right hand', 'on left hand'} or info.startswith(
                'weapon in ') or \
                info.startswith('tethered weapon in ') or re.fullmatch(r'on (right|left) [a-z ]+', info):
            equipped = True
            at_ready = False
        elif info in {'being donned', 'being doffed', 'embedded in your skin'} or info.startswith('wielded in other '):
            # objnam.c doname_base(): armor mid-(un)dress, dragon scales merged into a polymorphed body, #twoweapon
            equipped = True
            at_ready = False
        elif info == 'laid by you' or info.startswith('attached to ') or re.fullmatch(
                r'(no|\d+) candles?( attached|, lit)|\d+ aum', info):
            # eggs you laid, a leash on a pet, a candelabrum's candles, a glob's weight
            equipped = False
            at_ready = False
        elif info in {'at the ready', 'in quiver', 'in quiver pouch', 'lit'}:
            equipped = False
            at_ready = True
        elif info in {'', 'alternate weapon; not wielded', 'alternate weapon; notwielded'}:
            equipped = False
            at_ready = False
        else:
            assert 0, info

        if not shop_price:
            shop_price = 0
        else:
            shop_price = int(shop_price)

        count = int({'a': 1, 'an': 1, 'the': 1}.get(count, count))
        status = {'': Item.UNKNOWN, 'cursed': Item.CURSED, 'uncursed': Item.UNCURSED, 'blessed': Item.BLESSED}[status]
        # TODO: should be uses -- but the score is better this way
        # objnam.c:1273-1284: "no charge" means owned floor goods, not known
        # wand charges or identified BUC. Numeric (recharges:charges) is separate.
        if uses == 'no charge':
            uses = ''
        if uses and status == Item.UNKNOWN:
            status = Item.UNCURSED
        modifier = None if not modifier else {'+': 1, '-': -1}[modifier[0]] * int(modifier[1:])
        monster_id = None

        if ' containing ' in name:
            # TODO: use number of items for verification
            name = name[:name.index(' containing ')]

        comment = ''
        naming = ''
        if ' called ' in name:
            # objnam.c xname(): '<appearance> called <uname>' ('a potion called #te' when blind); the call name
            # isn't part of the object name
            name = name[:name.index(' called ')]
        if ' named ' in name:
            # TODO: many of these are artifacts
            naming = name[name.index(' named ') + len(' named '):]
            name = name[:name.index(' named ')]
            if '#' in naming:
                # all given names by the bot, starts with #
                pos = naming.index('#')
                comment = naming[pos + 1:]
                naming = naming[:pos]
            else:
                comment = ''

        if shop_status == '':
            shop_status = Item.NOT_SHOP
        elif shop_status == 'for sale':
            shop_status = Item.FOR_SALE
        elif shop_status == 'unpaid':
            shop_status = Item.UNPAID
        else:
            assert 0, shop_status

        if name in ['potion of holy water', 'potions of holy water']:
            name = 'potion of water'
            status = Item.BLESSED
        elif name in ['potion of unholy water', 'potions of unholy water']:
            name = 'potion of water'
            status = Item.CURSED
        elif name in ['gold piece', 'gold pieces']:
            status = Item.UNCURSED

        # TODO: pass to Item class instance
        if name.startswith('tin of ') or name.startswith('tins of '):
            mon_name = name[len('tin of '):].strip()
            if mon_name.endswith(' meat'):
                mon_name = mon_name[:-len(' meat')]
            if mon_name.startswith('a '):
                mon_name = mon_name[2:]
            if mon_name.startswith('an '):
                mon_name = mon_name[3:]
            if mon_name == 'spinach':
                monster_id = None
            else:
                monster_id = nh.glyph_to_mon(MON.from_name(mon_name))
            name = 'tin'
        elif name.endswith(' corpse') or name.endswith(' corpses'):
            mon_name = name[:name.index('corpse')].strip()
            if mon_name.startswith('a '):
                mon_name = mon_name[2:]
            if mon_name.startswith('an '):
                mon_name = mon_name[3:]
            monster_id = nh.glyph_to_mon(MON.from_name(mon_name))
            name = 'corpse'
        elif name.startswith('statue of ') or name.startswith('statues of ') or \
                name.startswith('historic statue of ') or name.startswith('historic statues of '):
            if name.startswith('historic'):
                mon_name = name[len('historic statue of '):].strip()
            else:
                mon_name = name[len('statue of '):].strip()
            if mon_name.startswith('a '):
                mon_name = mon_name[2:]
            if mon_name.startswith('an '):
                mon_name = mon_name[3:]
            monster_id = nh.glyph_to_mon(MON.from_name(mon_name))
            name = 'statue'
        elif name.startswith('figurine of ') or name.startswith('figurines of '):
            mon_name = name[len('figurine of '):].strip()
            if mon_name.startswith('a '):
                mon_name = mon_name[2:]
            if mon_name.startswith('an '):
                mon_name = mon_name[3:]
            monster_id = nh.glyph_to_mon(MON.from_name(mon_name))
            name = 'figurine'
        elif name in ['novel', 'paperback', 'paperback book']:
            name = 'spellbook of novel'
        elif name.endswith(' egg') or name.endswith(' eggs'):
            monster_id = nh.glyph_to_mon(MON.from_name(name[:-len(' egg')].strip()))
            name = 'egg'
        elif name == 'worm teeth':
            name = 'worm tooth'

        dmg_bonus, to_hit_bonus = None, None

        pre_naming_name = name
        if naming:
            if naming in ['Hachi', 'Idefix', 'Slasher', 'Sirius']:  # pet names
                pass
            elif name == 'corpse':
                pass
            elif name == 'spellbook of novel':
                pass
            else:
                name = naming

        if name == 'Excalibur':
            name = 'long sword'
            dmg_bonus = 5.5  # 1d10
            to_hit_bonus = 3  # 1d5
        elif name == 'Mjollnir':
            name = 'war hammer'
            dmg_bonus = 12.5  # 1d24
            to_hit_bonus = 3  # 1d5
        elif name == 'Cleaver':
            name = 'battle-axe'
            dmg_bonus = 3.5  # 1d6
            to_hit_bonus = 2  # 1d3
        elif name == 'Sting':
            name = 'elven dagger'
            dmg_bonus = 2.5  # TODO: x2
            to_hit_bonus = 3  # 1d5
        elif name == 'Grimtooth':
            name = 'orcish dagger'
            dmg_bonus = 3.5  # +1d6
            to_hit_bonus = 1.5  # 1d2
        elif name in ['Sunsword', 'Frost Brand', 'Fire Brand', 'Demonbane', 'Giantslayer']:
            name = 'long sword'
            dmg_bonus = 5.5  # TODO: x2
            to_hit_bonus = 3  # 1d5
        elif name == 'Vorpal Blade':
            name = 'long sword'
            dmg_bonus = 1
            to_hit_bonus = 3  # 1d5
        elif name == 'Orcrist':
            name = 'elven broadsword'
            dmg_bonus = 6  # TODO: x2
            to_hit_bonus = 3  # 1d5
        elif name == 'Magicbane':
            name = 'athame'
            dmg_bonus = 7.25  # TODO
            to_hit_bonus = 2  # 1d3
        elif name in ['Grayswandir', 'Werebane']:
            name = 'silver saber'
            dmg_bonus = 15  # TODO: x2 + 1d20
            to_hit_bonus = 3  # 1d5
        elif name == 'Stormbringer':
            name = 'runesword'
            dmg_bonus = 6  # 1d2+1d8
            to_hit_bonus = 3  # 1d5
        elif name == 'Snickersnee':
            name = 'katana'
            dmg_bonus = 4.5  # 1d8
            to_hit_bonus = 1  # +1
        elif name == 'Trollsbane':
            name = 'morning star'
            dmg_bonus = 5.25  # TODO: x2
            to_hit_bonus = 3  # 1d5
        elif name == 'Ogresmasher':
            name = 'war hammer'
            dmg_bonus = 3  # TODO: x2
            to_hit_bonus = 3  # 1d5
        elif name == 'Dragonbane':
            name = 'broadsword'
            dmg_bonus = 4.75  # TODO: x2
            to_hit_bonus = 3  # 1d5

        objs, ret_glyphs = ItemManager.parse_name(name)
        if objs[0].name == 'unknown' and naming and pre_naming_name != name:
            # a name that isn't an artifact ('a wand named EMPT'): parse the object itself
            name = pre_naming_name
            objs, ret_glyphs = ItemManager.parse_name(name)
        if objs[0].name == 'unknown' and makesingular(name) != name:
            # plurals objnam.c makeplural() builds and the tables miss ('2 rubies', '2 quarterstaves', '2 aklyses')
            objs, ret_glyphs = ItemManager.parse_name(makesingular(name))
        if category is not None and category != O.get_category(objs[0]):
            # (bug fix 2026-09-29) 'a set of yellow dragon scales' parsed to a non-armor object first (54 panics in
            # one b22_1 game): keep the candidates of the category the inventory shows, if there are any
            keep = [i for i, o in enumerate(objs) if O.get_category(o) == category]
            if keep:
                objs = [objs[i] for i in keep]
        assert category is None or category == O.get_category(objs[0]), (text, category, O.get_category(objs[0]))

        if glyph is not None:
            assert glyph in ret_glyphs
            pos = O.possibilities_from_glyph(glyph)
            if objs[0].name not in ['elven broadsword', 'runed broadsword']:
                assert all(map(lambda o: o in pos, objs)), (objs, pos)
            ret_glyphs = [glyph]
            objs = sorted(set(objs).intersection(O.possibilities_from_glyph(glyph)))

        return (
            objs, ret_glyphs, count, status, modifier, equipped, at_ready, monster_id, shop_status, shop_price,
            dmg_bonus, to_hit_bonus, naming, comment, uses
        )

    @staticmethod
    @utils.copy_result
    @functools.lru_cache(1024 * 256)
    def parse_name(name):
        if name == 'wakizashi':
            name = 'short sword'
        elif name == 'ninja-to':
            name = 'broadsword'
        elif name == 'nunchaku':
            name = 'flail'
        elif name == 'shito':
            name = 'knife'
        elif name == 'naginata':
            name = 'glaive'
        elif name == 'gunyoki':
            name = 'food ration'
        elif name == 'osaku':
            name = 'lock pick'
        elif name == 'tanko':
            name = 'plate mail'
        elif name in ['pair of yugake', 'yugake']:
            name = 'pair of leather gloves'
        elif name == 'kabuto':
            name = 'helmet'
        elif name in ['flint stone', 'flint stones']:
            name = 'flint'
        elif name in ['unlabeled scroll', 'unlabeled scrolls', 'blank paper']:
            name = 'scroll of blank paper'
        elif name == 'eucalyptus leaves':
            name = 'eucalyptus leaf'
        elif name == 'pair of lenses':
            name = 'lenses'
        elif name.startswith('small glob'):
            name = name[len('small '):]
        elif name == 'knives':
            name = 'knife'

        obj_map, app_map = ItemManager._get_parse_name_tables()
        obj_ids = set(obj_map.get(name, ()))
        appearance_ids = list(app_map.get(name, ()))
        assert len(appearance_ids) == 0 or len({ord(nh.objclass(i).oc_class) for i in appearance_ids}), name

        # assert (len(obj_ids) > 0) ^ (len(appearance_ids) > 0), (name, obj_ids, appearance_ids)
        if (len(obj_ids) > 0) == (len(appearance_ids) > 0):
            return [O.from_name('unknown')], O.possible_glyphs_from_object(O.from_name('unknown'))

        if obj_ids:
            assert len(obj_ids) == 1, name
            obj_id = list(obj_ids)[0]
            objs = [O.objects[obj_id]]
            glyphs = [i for i in range(nh.GLYPH_OBJ_OFF, nh.NUM_OBJECTS + nh.GLYPH_OBJ_OFF)
                      if O.objects[i - nh.GLYPH_OBJ_OFF] is not None and objs[0] in O.possibilities_from_glyph(i)]
        else:
            glyphs = [obj_id + nh.GLYPH_OBJ_OFF for obj_id in appearance_ids]
            obj_id = list(appearance_ids)[0]
            glyph = obj_id + nh.GLYPH_OBJ_OFF
            objs = sorted(set.union(*[set(O.possibilities_from_glyph(i)) for i in glyphs]))
            assert name in ('runed broadsword', 'runed broadswords') or \
                   all(map(lambda i: sorted(O.possibilities_from_glyph(i + nh.GLYPH_OBJ_OFF)) == objs, appearance_ids)), \
                name

        return objs, glyphs

    @staticmethod
    @functools.lru_cache(1)
    def _get_parse_name_tables():
        """Pre-index all NetHack object names & appearances once (O(1) parse_name lookup)."""
        obj_map = {}
        app_map = {}
        id_prefixes = [
            ('scroll of ', nh.SCROLL_CLASS),
            ('scrolls of ', nh.SCROLL_CLASS),
            ('spellbook of ', nh.SPBOOK_CLASS),
            ('spellbooks of ', nh.SPBOOK_CLASS),
            ('ring of ', nh.RING_CLASS),
            ('rings of ', nh.RING_CLASS),
            ('wand of ', nh.WAND_CLASS),
            ('wands of ', nh.WAND_CLASS),
            ('', nh.AMULET_CLASS),
            ('potion of ', nh.POTION_CLASS),
            ('potions of ', nh.POTION_CLASS),
            ('', nh.GEM_CLASS),
            ('', nh.ARMOR_CLASS),
            ('pair of ', nh.ARMOR_CLASS),
            ('set of ', nh.ARMOR_CLASS),
            ('sets of ', nh.ARMOR_CLASS),
            ('', nh.WEAPON_CLASS),
            ('', nh.TOOL_CLASS),
            ('', nh.FOOD_CLASS),
            ('', nh.COIN_CLASS),
            ('', nh.ROCK_CLASS),
            ('', nh.BALL_CLASS),
            ('', nh.CHAIN_CLASS),
        ]
        id_suffixes = [
            ('s', nh.GEM_CLASS),
            ('s', nh.WEAPON_CLASS),
            ('s', nh.TOOL_CLASS),
            ('s', nh.FOOD_CLASS),
            ('s', nh.COIN_CLASS),
        ]
        app_prefixes = [
            ('scroll labeled ', nh.SCROLL_CLASS),
            ('scrolls labeled ', nh.SCROLL_CLASS),
            ('', nh.ARMOR_CLASS),
            ('pair of ', nh.ARMOR_CLASS),
            ('', nh.WEAPON_CLASS),
            ('', nh.TOOL_CLASS),
            ('', nh.FOOD_CLASS),
            ('', nh.BALL_CLASS),
        ]
        app_suffixes = [
            (' amulet', nh.AMULET_CLASS),
            (' amulets', nh.AMULET_CLASS),
            (' gem', nh.GEM_CLASS),
            (' gems', nh.GEM_CLASS),
            (' stone', nh.GEM_CLASS),
            (' stones', nh.GEM_CLASS),
            (' potion', nh.POTION_CLASS),
            (' potions', nh.POTION_CLASS),
            (' spellbook', nh.SPBOOK_CLASS),
            (' spellbooks', nh.SPBOOK_CLASS),
            (' ring', nh.RING_CLASS),
            (' rings', nh.RING_CLASS),
            (' wand', nh.WAND_CLASS),
            (' wands', nh.WAND_CLASS),
            ('s', nh.ARMOR_CLASS),
            ('s', nh.WEAPON_CLASS),
            ('s', nh.TOOL_CLASS),
            ('s', nh.FOOD_CLASS),
        ]
        for i in range(nh.NUM_OBJECTS):
            oc = ord(nh.objclass(i).oc_class)
            od = nh.objdescr.from_idx(i)
            obj_name = od.oc_name
            if obj_name:
                for pref, c in id_prefixes:
                    if oc == c:
                        obj_map.setdefault(pref + obj_name, set()).add(i)
                for suf, c in id_suffixes:
                    if oc == c:
                        obj_map.setdefault(obj_name + suf, set()).add(i)
                        if c == nh.FOOD_CLASS:
                            parts = obj_name.split()
                            obj_map.setdefault(parts[0] + suf + ' ' + ' '.join(parts[1:]), set()).add(i)
            obj_descr = od.oc_descr
            if obj_descr:
                for pref, c in app_prefixes:
                    if oc == c:
                        app_map.setdefault(pref + obj_descr, set()).add(i)
                for suf, c in app_suffixes:
                    if oc == c:
                        app_map.setdefault(obj_descr + suf, set()).add(i)
        return obj_map, app_map
