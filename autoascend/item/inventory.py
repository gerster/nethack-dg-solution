import contextlib
import math
import os
import re
from functools import partial
from itertools import chain

import collections
import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from autoascend import objects as O, utils
from autoascend import power
from autoascend.character import Character
from autoascend.exceptions import AgentPanic, RouteUnavailable
from autoascend.glyph import G, MON, Hunger
from autoascend.level import Level
from autoascend import jf_config
from autoascend.item import ItemManager, Item, ContainerContent, check_if_triggered_container_trap, \
    find_equivalent_item, flatten_items
from autoascend.item.inventory_items import InventoryItems
from autoascend.item.item_manager import TruncatedItemText
from autoascend.strategy import Strategy
from autoascend.calm_ownership import migrated, legacy_allowed, recovery_ready



def haiku_key(item):
    """an item kind for HAIKU_ITEMS memory: the object name when known, else the text without count/BUC/enchantment"""
    try:
        if item.is_unambiguous():
            return item.object.name
    except Exception:  # noqa: BLE001
        pass
    t = re.sub(r'^(an?|the|\d+) ', '', item.text or '')
    t = re.sub(r'\b(cursed|uncursed|blessed|[+-]\d+)\b ?', '', t)
    return re.sub(r' \(.*\)$', '', t).strip()


class Inventory:
    _name_to_category = {
        'Amulets': nh.AMULET_CLASS,
        'Armor': nh.ARMOR_CLASS,
        'Comestibles': nh.FOOD_CLASS,
        'Coins': nh.COIN_CLASS,
        'Gems/Stones': nh.GEM_CLASS,
        'Potions': nh.POTION_CLASS,
        'Rings': nh.RING_CLASS,
        'Scrolls': nh.SCROLL_CLASS,
        'Spellbooks': nh.SPBOOK_CLASS,
        'Tools': nh.TOOL_CLASS,
        'Weapons': nh.WEAPON_CLASS,
        'Wands': nh.WAND_CLASS,
        'Boulders/Statues': nh.ROCK_CLASS,
        'Chains': nh.CHAIN_CLASS,
        'Iron balls': nh.BALL_CLASS,
    }

    def __init__(self, agent):
        self.agent = agent
        from autoascend.meal_equipment import MealEquipment
        self.meal_equipment = MealEquipment(agent)
        from autoascend.meal_progress import MealProgress
        self.meal_progress = MealProgress(agent)
        from autoascend.tool_equipment import ToolEquipment
        self.tool_equipment = ToolEquipment(agent)
        from .floor_recovery import FloorRecovery
        self.floor_recovery = FloorRecovery(agent)
        self.last_drop_recovery = None
        self.item_manager = ItemManager(self.agent)
        self.items = InventoryItems(self.agent)

        self._previous_blstats = None
        self.items_below_me = None
        self.letters_below_me = None
        self.engraving_below_me = None

        self.skip_engrave_counter = 0
        self.scare_labels = set()     # scroll labels known to be scare monster in this game (power.note_dust_prompt)
        self.dropped_scrolls = set()  # (level key, (y, x), appearance) of scrolls we dropped: never picked up again
        self._sell_tested = set()     # (level key, glyph) already offered to this level's shopkeeper (SELL_PRICE_ID)
        self.empty_wands = set()  # inventory texts of wands that answered "Nothing happens"
        self.multi_container_squares = set()  # (dungeon, level, y, x) where #loot asks 'Loot which containers?'
        self._debt_pay_turn = -1               # SHOP_RULES: last debt payment attempt
        self._shk_low = {}                    # B17: level key -> shopkeeper pays 3/8 (True) or 1/2 (False)
        self._container_inspection_unavailable = set()  # public carried-item states with no container menu
        self._container_failures = {}         # (dungeon, level, y, x) -> failed use_container attempts
        self.unreachable_items_until = {}     # (dungeon, level, y, x) -> turn: items at a pit bottom out of reach
        self._dig_stash = None                # SHOP_DROPDIG: (dungeon, level, y, x, turn dropped)
        self._buy_food_blocked = {}           # (dungeon, level, y, x) -> (failed walks, skip until turn): BUY_FOOD_GIVEUP

    def wand_key(self, item):
        """(2026-09-30) empty wands are remembered per wand: (inventory letter, text). By text alone, one empty
        'wand of magic missile' marked a second, charged one empty too (probe replay s10324: two identified magic
        missile wands, never zapped over a boulder at a pinned rock piercer; Sokoban top level dropped)."""
        try:
            return (self.items.get_letter(item), item.text)
        except Exception:
            return item.text

    def mark_empty(self, item):
        self.empty_wands.add(self.wand_key(item))

    def is_known_empty(self, item):
        # zap.c:2134-2142: public zero charges offer only a 1/121 wrest,
        # not a normal escape. Do not require another failed zap to learn this.
        if jf_config.P35_WAVE_A_V1 and item.category == nh.WAND_CLASS:
            counts = Item.parse_charge_counts(getattr(item, 'uses', None))
            if counts is not None and counts[1] > 0:
                return False
            if getattr(item, 'comment', '') == 'EMPT':
                return True
        if item.has_known_empty_charges():
            key = self.wand_key(item)
            notices = self.__dict__.setdefault('_public_empty_notices', set())
            if key not in notices:
                notices.add(key)
                self.agent.log(f'WAND public empty charges excluded: {item.text!r}')
            return True
        return self.wand_key(item) in self.empty_wands

    # ---- scare monster (jf_config.SCARE_KEEP, power.py): picked up a second time it turns to dust

    @staticmethod
    def _scroll_key(item):
        """A scroll's appearance from its text ('labeled FOO', 'unlabeled', 'of teleportation')."""
        text = item.text or ''
        m = re.search(r'labeled ([A-Z0-9 ]+)', text)
        if m:
            return 'labeled ' + m.group(1).strip()
        if 'unlabeled' in text:
            return 'unlabeled'
        m = re.search(r'scrolls? of ([a-z ]+)', text)
        return 'of ' + m.group(1).strip() if m else text

    def _droppable(self, item):
        """arrange_items may drop it. With SCARE_KEEP a carried scroll that may be scare monster stays: a heavy
        armour swap dropped all light loot and picked it up again (base-jf26 s14: 'The scroll turns to dust')."""
        if self.tool_equipment.protects(item):
            return False
        if not item.can_be_dropped_from_inventory():
            return False
        if getattr(self.agent, '_env_arrange_fix', False) and item.equipped and \
                item.category in (nh.AMULET_CLASS, nh.RING_CLASS, nh.TOOL_CLASS):
            return False   # worn: 'You cannot drop something you are wearing.' (itr1: an endless no-time drop loop)
        if jf_config.SOKO_DROP_ELIM_V11 and item.category == nh.SCROLL_CLASS and \
                item.is_unambiguous() and item.object.name == 'earth' and \
                item.shop_status == Item.NOT_SHOP:
            gl = getattr(self.agent, 'global_logic', None)
            if gl is not None and getattr(gl, '_soko_hole_rescue', None) is not None:
                return False
        return not (power.keep_scroll(item) and item in self.items.all_items)

    def dropped_here(self, item, pos=None):
        """A scroll that may be scare monster which we dropped on this square: never pick it up again."""
        # (2026-10-10) HAIKU_ITEMS: an item kind Haiku dropped is never picked up again (the pickup rules took a spare
        # mithril-coat back 13 times in hksmoke2)
        if getattr(self.agent, '_haiku_dropped', None) and haiku_key(item) in self.agent._haiku_dropped:
            return True
        # (the set is filled only by SCARE_KEEP drops and by castle_power's arrival drill)
        if not self.dropped_scrolls or not power.is_scare_candidate(item):
            return False
        pos = pos if pos is not None else (self.agent.blstats.y, self.agent.blstats.x)
        return (self.agent.current_level().key(), (int(pos[0]), int(pos[1])), self._scroll_key(item)) in \
            self.dropped_scrolls

    def _note_dropped(self, items, counts, force=False):
        if not (jf_config.SCARE_KEEP or force):
            return
        here = (self.agent.current_level().key(), (int(self.agent.blstats.y), int(self.agent.blstats.x)))
        for item, count in zip(items, counts):
            if count and power.is_scare_candidate(item):
                self.dropped_scrolls.add(here + (self._scroll_key(item),))

    def set_unknown_below_me(self):
        """Stand-in when the square can't be parsed: pretend nothing useful is here."""
        if self.items_below_me is None:
            self.items_below_me = []
            self.letters_below_me = []
        if self.engraving_below_me is None:
            self.engraving_below_me = ''

    def on_panic(self):
        self.items_below_me = None
        self.letters_below_me = None
        self.engraving_below_me = None
        self._previous_blstats = None

        self.item_manager.on_panic()
        self.items.on_panic()

    def update(self):
        self.item_manager.update()
        self.items.update()

        if (
            self._previous_blstats is None or
            self.engraving_below_me is None or
            self.engraving_below_me.lower() == 'elbereth' or
            (self._previous_blstats.y, self._previous_blstats.x,
             self._previous_blstats.level_number, self._previous_blstats.dungeon_number) !=
            (self.agent.blstats.y, self.agent.blstats.x,
             self.agent.blstats.level_number, self.agent.blstats.dungeon_number)
        ):
            assume_appropriate_message = self._previous_blstats is not None and not self.engraving_below_me

            self._previous_blstats = self.agent.blstats
            self.items_below_me = None
            self.letters_below_me = None
            self.engraving_below_me = None

            self.get_items_below_me(assume_appropriate_message=assume_appropriate_message)

        assert self.items_below_me is not None and self.letters_below_me is not None and self.engraving_below_me is not None

    @contextlib.contextmanager
    def panic_if_items_below_me_change(self):
        old_items_below_me = self.items_below_me
        old_letters_below_me = self.letters_below_me

        def f(self):
            if (
                    [(l, i.text) for i, l in zip(old_items_below_me, old_letters_below_me)] !=
                    [(l, i.text) for i, l in zip(self.items_below_me, self.letters_below_me)]
            ):
                raise AgentPanic('items below me changed')

        fun = partial(f, self)

        self.agent.on_update.append(fun)

        try:
            yield
        finally:
            assert fun in self.agent.on_update
            self.agent.on_update.pop(self.agent.on_update.index(fun))

    ####### ACTIONS

    def wield(self, item, smart=True):
        if smart:
            if item is not None:
                item = self.move_to_inventory(item)

        if item is None:  # fists
            letter = '-'
        else:
            letter = self.items.get_letter(item)

        if item is not None and item.equipped:
            return True

        if self.agent.character.prop.polymorph:
            # TODO: depends on kind of a monster
            return False

        if (self.items.main_hand is not None and self.items.main_hand.status == Item.CURSED) or \
                (item is not None and getattr(item.objs[0], 'bi', False) and self.items.off_hand is not None):
            return False

        # Opt-in public native protocol. Preserve Agent.step accounting/recoveries;
        # never execute an independent raw-NLE task behind the agent's back.
        native_request = getattr(self.agent.env, 'native_request', None)
        native_bind = getattr(self.agent.env, 'bind_native_input', None)
        if getattr(self.agent.env, 'native_interface_enabled', False) and callable(native_request) and callable(native_bind):
            from autoascend.meal_equipment import identity
            expected_identity = identity(item) if item is not None else None
            request = native_request()
            if request['kind'] != 'command':
                raise AgentPanic('Native wield requires command boundary')
            with self.agent.atom_operation():
                native_bind(request, A.Command.WIELD)
                self.agent.step(A.Command.WIELD)
                request = native_request()
                if request['kind'] != 'question' or not request['prompt'].startswith('What do you want to wield?'):
                    raise AgentPanic('Unexpected native wield continuation')
                native_bind(request, ord(letter))
                self.agent.step(ord(letter))
            self.items.update(force=True)
            current = self.items.main_hand
            verified = (current is None if item is None else
                        current is not None and identity(current) == expected_identity)
            if native_request()['kind'] != 'command':
                raise AgentPanic('Native wield handoff incomplete')
            self.agent.log(f'NATIVE wield verified={verified}')
            return verified

        with self.agent.atom_operation():
            self.agent.step(A.Command.WIELD)
            if "Don't be ridiculous" in self.agent.message:
                return False
            assert 'What do you want to wield' in self.agent.message, self.agent.message
            self.agent.type_text(letter)
            if 'You cannot wield a two-handed sword while wearing a shield.' in self.agent.message or \
                    'You cannot wield a two-handed weapon while wearing a shield.' in self.agent.message or \
                    ' welded to your hand' in self.agent.message:
                return False
            assert re.search(r'(You secure the tether\.  )?([a-zA-z] - |welds?( itself| themselves| ) to|'
                             r'You are already wielding that|You are empty handed|You are already empty handed)', \
                             self.agent.message), (self.agent.message, self.agent.popup)

        return True

    def wear(self, item, smart=True):
        assert item is not None

        if smart:
            item = self.move_to_inventory(item)
            # TODO: smart should be more than that (taking off the armor for shirts, etc)
        letter = self.items.get_letter(item)
        main = self.items.main_hand
        if main is not None and main.status == Item.CURSED:
            self.agent.log(f'WEAR welded-compatible armor: {item.text!r}')

        if item.equipped:
            return True

        for i in self.items:
            assert not isinstance(i, O.Armor) or i.sub != item.sub or not i.equipped, (i, item)

        with self.agent.atom_operation():
            self.agent.step(A.Command.WEAR)
            if "Don't even bother." in self.agent.message:
                return False
            assert 'What do you want to wear?' in self.agent.message, self.agent.message
            self.agent.type_text(letter)
            assert 'You finish your dressing maneuver.' in self.agent.message or \
                   'You are now wearing ' in self.agent.message or \
                   'Your foot is trapped!' in self.agent.message, self.agent.message

        return True

    def takeoff(self, item):
        # TODO: smart

        assert item is not None and item.equipped, item
        letter = self.items.get_letter(item)
        assert item.status != Item.CURSED, item

        equipped_armors = [i for i in self.items if i.is_armor() and i.equipped]
        assert item in equipped_armors

        with self.agent.atom_operation():
            self.agent.step(A.Command.TAKEOFF)

            is_take_off_message = lambda: \
                'You finish taking off ' in self.agent.message or \
                'You were wearing ' in self.agent.message or \
                'You feel that monsters no longer have difficulty pinpointing your location.' in self.agent.message

            if len(equipped_armors) > 1:
                if is_take_off_message():
                    raise AgentPanic('env did not ask for the item to takeoff')
                assert 'What do you want to take off?' in self.agent.message, self.agent.message
                self.agent.type_text(letter)
            if 'It is cursed.' in self.agent.message or 'They are cursed.' in self.agent.message:
                return False
            assert is_take_off_message(), self.agent.message

        return True

    def use_container(self, container, items_to_put, items_to_take, items_to_put_counts=None,
                      items_to_take_counts=None):
        assert container in self.items.all_items or container in self.items_below_me
        assert all((item in self.items.all_items for item in items_to_put))
        assert all((item in container.content.items for item in items_to_take))
        assert container.is_container()
        assert len(items_to_take) - len(items_to_put) <= self.items.free_slots()  # TODO: take counts into consideration
        assert not container.content.locked, container
        # pickup.c:2845-2853 uses native inventory letters for putting in
        # (fixinv defaults true: options.c:130). Text alone aliases spares.
        put_letters = [self.items.get_letter(item) for item in items_to_put]
        if put_letters:
            self.agent.log('CONTAINER put-in inventory refs: ' + ' '.join(put_letters))

        def gen():
            if ' vanished!' in self.agent.message:
                # pickup.c boh_loss: only a cursed bag of holding (or tricks) loses contents
                if container.is_unambiguous() and container.object.name == 'bag of holding':
                    self.agent._boh_cursed = True
                    self.agent.log(f'BOH cursed: contents vanished ({self.agent.message[:100]!r}); abandoning the bag')
                self.item_manager.container_contents.pop(container.container_id)
                raise AgentPanic('some items from the container vanished')
            if 'You carefully open ' in self.agent.single_message or 'You open ' in self.agent.single_message:
                yield ' '
            assert 'You have no free hand.' not in self.agent.single_message, 'TODO: handle it'
            assert 'Do what with ' in self.agent.single_popup[0]
            if items_to_take and any(' is empty' in line for line in self.agent.single_popup[:1] +
                                     [self.agent.single_message]):
                # our record of its contents is stale (the menu then has no 'take out' entry and the
                # prompt loop asserted ~275 times in one run)
                self.item_manager.container_contents.pop(container.container_id, None)
                yield A.Command.ESC
                raise AgentPanic('container is empty')
            if items_to_put and items_to_take:
                yield 'r'
            elif items_to_put and not items_to_take:
                yield 'i'
            elif not items_to_put and items_to_take:
                yield 'o'
            else:
                assert 0
            if items_to_put:
                if 'Put in what type of objects?' in self.agent.single_popup[0]:
                    yield from 'a\r'
                assert 'Put in what?' in self.agent.single_popup[0], (
                    self.agent.single_message, self.agent.single_popup)
                yield from self._select_items_in_popup(items_to_put, items_to_put_counts,
                                                       inventory_letters=put_letters)
            if items_to_take:
                while not self.agent.single_popup or self.agent.single_popup[0] not in [
                    'Take out what type of objects?', 'Take out what?']:
                    assert ' inside, you are blasted by a ' not in self.agent.message, self.agent.message
                    assert self.agent.single_message or self.agent.single_popup, (self.agent.message, self.agent.popup)
                    yield ' '
                if self.agent.single_popup[0] == 'Take out what type of objects?':
                    yield from 'a\r'
                assert 'Take out what?' in self.agent.single_popup[0]
                yield from self._select_items_in_popup(items_to_take, items_to_take_counts)

                if self.agent._observation['misc'][2]:
                    yield ' '
                while 'You have ' in self.agent.single_message and ' removing ' in self.agent.single_message and \
                        'Continue? [ynq] (q)' in self.agent.single_message:
                    yield 'y'

        below = container in self.items_below_me and container not in self.items.all_items
        try:
            if below and items_to_take:
                items_to_take = self._refresh_floor_container_targets(container, items_to_take)
            self._use_container_steps(container, gen)
        except AgentPanic:
            # CONTAINER_LOOP_FIX: a floor container whose take-out menu never matches our record ('no popup, but
            # some items were not selected yet') was retried 45,453 times in one robustness guard game (457k steps,
            # then the driver's hang guard). After 3 failures on a square, leave its containers alone.
            if jf_config.CONTAINER_LOOP_FIX and below:
                here = self._here()
                self._container_failures[here] = self._container_failures.get(here, 0) + 1
                if self._container_failures[here] >= 3:
                    self.multi_container_squares.add(here)
            raise

        for item in chain(self.items.all_items, self.items_below_me):
            if item.is_container() and item.container_id == container.container_id:
                self.check_container_content(item)

    def _refresh_floor_container_targets(self, container, requested):
        """Rebind cached floor contents to a fresh public take-out listing.

        objnam.c renders global type discoveries in container menus too; the
        cached Item.text is not an object identifier. Never choose an ambiguous
        spare when the observed binding no longer identifies one item.
        """
        self.check_container_content(container)
        current = list(container.content.items)
        bound = []
        for old in requested:
            candidates = [new for new in current
                if old.category == new.category
                and set(old.glyphs).intersection(new.glyphs)
                and set(old.objs).intersection(new.objs)
                and old.count == new.count and old.shop_status == new.shop_status
                and old.naming == new.naming and old.comment == new.comment
                and (old.modifier is None or old.modifier == new.modifier)
                and (not old.uses or old.uses == new.uses)
                and (not getattr(old, 'buc_seen', False) or
                     (getattr(new, 'buc_seen', False) and old.status == new.status))]
            if len(candidates) != 1:
                raise AgentPanic('container target changed or ambiguous after public refresh; replan')
            self.agent.log(f'CONTAINER floor target refreshed {old.text!r} -> {candidates[0].text!r}')
            bound.append(candidates[0])
            current.remove(candidates[0])
        return bound

    def _use_container_steps(self, container, gen):
        with self.agent.atom_operation():
            # TODO: refactor: the same fragment is in check_container_content
            if container in self.items.all_items:
                self.agent.step(A.Command.APPLY)
                assert "You can't do that while carrying so much stuff." not in self.agent.message, self.agent.message
                self.agent.step(self.items.get_letter(container), gen())
            elif container in self.items_below_me:
                self.agent.step(A.Command.LOOT)
                while True:
                    self._escape_multi_container_menu()
                    assert 'Loot in what direction?' not in self.agent.message
                    if "You don't find anything here to loot." in self.agent.message:
                        raise AgentPanic('no container to loot')
                    r = re.findall(r'There is ([a-zA-z0-9# ]+) here\, loot it\? \[ynq\] \(q\)', self.agent.message)
                    assert len(r) == 1, self.agent.message
                    text = r[0]
                    it = self.item_manager.get_item_from_text(text,
                                                              position=(
                                                                  *self.agent.current_level().key(),
                                                                  self.agent.blstats.y,
                                                                  self.agent.blstats.x))
                    if it.container_id == container.container_id:
                        break
                    self.agent.step('n')

                self.agent.step('y', gen())
            else:
                assert 0

    def _here(self):
        return (*self.agent.current_level().key(), self.agent.blstats.y, self.agent.blstats.x)

    def _escape_multi_container_menu(self):
        """With several containers on the square #loot shows a 'Loot which containers?' menu that the
        prompt loop doesn't handle (one game hit it ~2300 times, 100k wasted steps): leave it alone."""
        if 'Loot which containers?' in self.agent.popup:
            self.multi_container_squares.add(self._here())
            self.agent.step(A.Command.ESC)
            raise AgentPanic('several containers here')

    def _container_inspection_key(self, item):
        ref = self.items.get_letter(item) if item in self.items.all_items else None
        return (ref, item.text, tuple(sorted(item.glyphs)), tuple(sorted(o.name for o in item.objs)))

    def container_inspection_available(self, item):
        return self._container_inspection_key(item) not in self._container_inspection_unavailable

    def check_container_content(self, item):
        assert item.is_possible_container() or item.is_container()
        assert item in self.items.all_items or item in self.items_below_me

        is_bag_of_tricks = False
        no_container_menu = False
        inspection_key = self._container_inspection_key(item)
        if item.content is not None:
            content = item.content
            content.reset()
        else:
            content = ContainerContent()

        def gen():
            nonlocal content, is_bag_of_tricks, no_container_menu

            if 'You carefully open ' in self.agent.single_message or 'You open ' in self.agent.single_message:
                yield ' '

            if 'It develops a huge set of teeth and bites you!' in self.agent.single_message:
                is_bag_of_tricks = True
                return

            # pickup.c:1736 and 2534-2538 use different messages for floor
            # and carried boxes. A locked carried box has no contents menu.
            if re.search(r'\b(?:is|are) locked\.', self.agent.single_message) or \
                    'turns out to be locked.' in self.agent.single_message:
                content.locked = True
                self.agent.log(f'CONTAINER locked contents unavailable: {item.text!r}')
                if self.agent.single_popup:
                    yield A.Command.ESC
                return

            if check_if_triggered_container_trap(self.agent.single_message):
                self.agent.stats_logger.log_event('triggered_undetected_trap')
                raise AgentPanic('triggered trap while looting')

            if 'You have no hands!' in self.agent.single_message or \
                    'You have no free hand.' in self.agent.single_message:
                return

            if ' vanished!' in self.agent.message:
                if jf_config.BAG_OF_HOLDING and item.is_unambiguous() and item.object.name == 'bag of holding':
                    self.agent._boh_cursed = True   # pickup.c boh_loss: only a cursed bag loses contents
                    self.agent.log(f'BOH cursed: contents vanished ({self.agent.message[:100]!r}); abandoning the bag')
                raise AgentPanic('some items from the container vanished')

            # a take-out over the weight limit asks to continue (pickup.c lift_object): go on, arrange sorts it out
            while 'You have ' in self.agent.single_message and ' removing ' in self.agent.single_message and \
                    'Continue? [ynq]' in self.agent.single_message:
                yield 'y'

            if 'cat' in self.agent.message and ' inside the box is ' in self.agent.message:
                raise AgentPanic('encountered a cat in a box')

            if item in self.items.all_items and not self.agent.single_popup and not any(self.agent._observation['misc']):
                # apply.c:3629-3630/makemon.c:2275-2317: applying an
                # unknown bag can finish without a contents menu. Silence
                # does not reveal its type or prove it empty. Do not repeatedly
                # apply the same public item state during inventory refresh.
                no_container_menu = True
                return
            assert self.agent.single_popup, (self.agent.single_message)
            if '\no - ' not in '\n'.join(self.agent.single_popup):
                # ':' sometimes doesn't display items correctly if there's >= 22 items (the first page isn't shown)
                yield ':'
                if ' is empty' in self.agent.single_message:
                    return
                # if self.agent.single_popup and 'Contents of ' in self.agent.single_popup[0]:
                #     for text in self.agent.single_popup[1:]:
                #         if not text:
                #             continue
                #         content.items.append(self.item_manager.get_item_from_text(text, position=None))
                #     return
                assert 0, (self.agent.single_message, self.agent.single_popup)

            yield from 'o'
            if ' is empty' in self.agent.single_message and not self.agent.single_popup:
                return
            if self.agent.single_popup and self.agent.single_popup[0] == 'Take out what type of objects?':
                yield from 'a\r'
            if self.agent.single_popup and 'Take out what?' in self.agent.single_popup[0]:
                category = None
                while self.agent._observation['misc'][2]:
                    yield ' '
                assert self.agent.popup.count('Take out what?') == 1, self.agent.popup
                for text in self.agent.popup[self.agent.popup.index('Take out what?') + 1:]:
                    if not text:
                        continue
                    if text in self._name_to_category:
                        category = self._name_to_category[text]
                        continue
                    assert category is not None
                    assert text[1:4] == ' - '
                    text = text[4:]
                    content.items.append(self.item_manager.get_item_from_text(text, category=category, position=None))
                return

            assert 0, (self.agent.single_message, self.agent.single_popup)

        with self.agent.atom_operation():
            # TODO: refactor: the same fragment is in use_container
            if item in self.items.all_items:
                self.agent.step(A.Command.APPLY)
                if "You can't do that while carrying so much stuff." in self.agent.message:
                    return  # TODO: is not changing the content in this case a good way to handle this?
                self.agent.step(self.items.get_letter(item), gen())
                if 'You have no hands!' in self.agent.message:
                    return
            else:
                self.agent.step(A.Command.LOOT)
                while True:
                    if "You don't find anything here to loot." in self.agent.message:
                        # a 'possible container' that isn't one: skip the square (a jf21 game retried the
                        # #loot here until the turn-inactivity guard fired, 31 times)
                        self.multi_container_squares.add(self._here())
                        raise AgentPanic('no container below me')
                    self._escape_multi_container_menu()
                    assert 'There is ' in self.agent.message and ', loot it?' in self.agent.message, self.agent.message
                    r = re.findall(r'There is ([a-zA-z0-9# ]+) here\, loot it\? \[ynq\] \(q\)', self.agent.message)
                    assert len(r) == 1, self.agent.message
                    text = r[0]
                    it = self.item_manager.get_item_from_text(text,
                                                              position=(
                                                                  *self.agent.current_level().key(),
                                                                  self.agent.blstats.y,
                                                                  self.agent.blstats.x))
                    if (item.container_id is not None and it.container_id == item.container_id) or \
                            (item.container_id is None and item.text == it.text):
                        break
                    self.agent.step('n')
                self.agent.step('y', gen())

            if no_container_menu:
                self._container_inspection_unavailable.add(inspection_key)
                self.agent.log('CONTAINER carried inspection produced no menu; public state deferred, contents unknown')
                return
            self._container_inspection_unavailable.discard(inspection_key)
            if is_bag_of_tricks:
                assert item.content is None
                raise AgentPanic('bag of tricks bites')

            if item in self.items.all_items and item.comment != item.container_id:
                self.call_item(item, item.container_id)

            if item.content is None:
                assert item.container_id is not None
                assert item.container_id not in self.item_manager.container_contents
                self.item_manager.container_contents[item.container_id] = content
                item.content = content

            # TODO: make it more elegant
            if len(item.glyphs) == 1 and item.glyphs[0] not in self.item_manager._is_not_bag_of_tricks:
                self.item_manager._is_not_bag_of_tricks.add(item.glyphs[0])
                self.item_manager.update_possible_objects(item)

    def _select_items_in_popup(self, items, counts=None, inventory_letters=None):
        assert counts is None or len(counts) == len(items)
        items = list(items)
        counts = list(counts) if counts is not None else None
        letters = list(inventory_letters) if inventory_letters is not None else None
        assert letters is None or len(letters) == len(items)
        seen_pages = set()
        while 1:
            if not self.agent.single_popup:
                raise AgentPanic('no popup, but some items were not selected yet')
            page = (tuple(self.agent.single_popup), tuple(letters or [i.text for i in items]))
            if page in seen_pages:
                yield A.Command.ESC
                raise AgentPanic('requested container selection unavailable; canceled rather than choosing a spare')
            seen_pages.add(page)
            for line_i in range(len(self.agent.single_popup)):
                line = self.agent.single_popup[line_i]
                if line[1:4] != ' - ':
                    continue

                for i, item in enumerate(items):
                    if item.text != line[4:]:
                        continue
                    letter = line[0]
                    if letters is not None and letters[i] != letter:
                        continue

                    if counts is not None and counts[i] != item.count:
                        yield from str(counts[i])
                    yield letter

                    items.pop(i)
                    if letters is not None:
                        letters.pop(i)
                    if counts is not None:
                        count = counts.pop(i)
                    else:
                        count = None
                    break

                if not items:
                    yield '\r'
                    return

            yield ' '
        assert not items

    def _look(self):
        """':' -- except blind and gloveless (look_here feels the pile: a cockatrice corpse petrifies)."""
        if jf_config.BLIND_NO_LOOK and self.agent.character.prop.blind and self.items.gloves is None:
            return
        self.agent.step(A.Command.LOOK)

    def get_items_below_me(self, assume_appropriate_message=False):
        # (bug fix 2026-09-29) blind and gloveless, LOOK feels the pile (invent.c look_here -> feel_cockatrice): near a
        # square marked for a cockatrice corpse, don't look -- rep2 s91386 was stoned feeling one
        ag = self.agent
        if ag.character.prop.blind and self.items.gloves is None:
            y0, x0 = ag.blstats.y, ag.blstats.x
            # (2026-10-10) any square: a raven blinded disc133 s22823 next to a chickatrice corpse it never saw, then
            # ':' felt it -- 'Touching the chickatrice corpse is a fatal mistake...'
            if jf_config.BLIND_NO_LOOK or \
                    (ag.current_level().petrify_until[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2] > ag.blstats.time).any():
                self.items_below_me = []
                self.letters_below_me = []
                self.engraving_below_me = ''
                return
        with self.agent.panic_if_position_changes():
            with self.agent.atom_operation():
                if not assume_appropriate_message:
                    self._look()
                elif 'Things that are here:' in self.agent.popup or \
                        re.search(r'There are (several|many) objects here\.', self.agent.message):
                    # LOOK is necessary even when 'Things that are here' popup is present for some very rare cases
                    self._look()

                # engrave.c:324-360: BURN, MARK and BLOOD have different
                # introductions from DUST/ENGRAVE. All then quote the text.
                engraving_seen = any(prefix in self.agent.message for prefix in (
                    'Something is ', 'Some text has been ',
                    "There's some graffiti on ", 'You see a message scrawled in blood here.'))
                if engraving_seen and 'You read: "' in self.agent.message:
                    index = self.agent.message.index('You read: "') + len('You read: "')
                    assert '"' in self.agent.message[index:]
                    engraving = self.agent.message[index: index + self.agent.message[index:].index('"')]
                    self.engraving_below_me = engraving
                else:
                    self.engraving_below_me = ''

                if 'Things that are here:' not in self.agent.popup and 'There is ' not in '\n'.join(self.agent.popup):
                    if 'You see no objects here.' in self.agent.message:
                        items = []
                        letters = []
                    elif 'You see here ' in self.agent.message:
                        item_str = self.agent.message[self.agent.message.index('You see here ') + len('You see here '):]
                        item_str = item_str[:item_str.index('.')]
                        items = [self.item_manager.get_item_from_text(item_str,
                                                                      position=(*self.agent.current_level().key(),
                                                                                self.agent.blstats.y,
                                                                                self.agent.blstats.x))]
                        letters = [None]
                    else:
                        items = []
                        letters = []
                elif 'Things that are here:' not in self.agent.popup and \
                        any(l.startswith('You see here ') for l in self.agent.popup):
                    # a dungeon feature plus one object: ['There is a doorway here.', 'You see here a rock.']. PICKUP
                    # would take that object at once ('R - a rock.' asserted 4122 times in t72a): parse the LOOK line
                    line = next(l for l in self.agent.popup if l.startswith('You see here '))
                    item_str = line[len('You see here '):]
                    item_str = item_str[:item_str.rindex('.')] if item_str.endswith('.') else item_str
                    items = [self.item_manager.get_item_from_text(item_str,
                                                                  position=(*self.agent.current_level().key(),
                                                                            self.agent.blstats.y,
                                                                            self.agent.blstats.x))]
                    letters = [None]
                elif jf_config.SHOP_NO_PICKUP_LOOK and 'You see here ' in self.agent.message and \
                        'Things that are here:' not in self.agent.popup:
                    # a dungeon feature in the popup ('There is a doorway here.') and the one object in the message: parse
                    # the LOOK line instead of PICKUP taking the object (in a shop: unpaid, see below)
                    item_str = self.agent.message[self.agent.message.index('You see here ') + len('You see here '):]
                    item_str = item_str[:item_str.rindex('.')] if '.' in item_str else item_str
                    items = [self.item_manager.get_item_from_text(item_str,
                                                                  position=(*self.agent.current_level().key(),
                                                                            self.agent.blstats.y,
                                                                            self.agent.blstats.x))]
                    letters = [None]
                elif jf_config.SHOP_NO_PICKUP_LOOK and \
                        self.agent.current_level().shop[self.agent.blstats.y, self.agent.blstats.x]:
                    # (fix 2026-09-29) never PICKUP-to-look in a shop: with one object here it is picked up at once, unpaid
                    # (dev11 s20022: 698 asserts on the shopkeeper's quote; with the reply parsed, dev12 went on to pick up
                    # bolts and gold, engrave-test an unpaid wand, and the shopkeeper killed it). Unknown pile: skip it.
                    items = []
                    letters = []
                else:
                    self.agent.step(A.Command.PICKUP)  # FIXME: parse LOOK output, add this fragment to pickup method
                    if 'Pick up what?' not in self.agent.popup:
                        if 'You cannot reach the bottom of the pit.' in self.agent.message or \
                                'You cannot reach the bottom of the abyss.' in self.agent.message or \
                                'You cannot reach the floor.' in self.agent.message or \
                                'There is nothing here to pick up.' in self.agent.message or \
                                ' solidly fixed to the floor.' in self.agent.message or \
                                'You read:' in self.agent.message or \
                                "You don't see anything in here to pick up." in self.agent.message or \
                                'You cannot reach the ground.' in self.agent.message or \
                                "You don't feel anything in here to pick up." in self.agent.message or \
                                'physically incapable of picking anything up' in self.agent.message:   # some poly forms
                            items = []
                            letters = []
                        elif re.search('You have [a-z ]+ lifting ', self.agent.message) and \
                                'Continue?' in self.agent.message:
                            # only one object here can be picked up (e.g. the iron chain attached to the
                            # ball is skipped), so PICKUP tries to lift it at once. It is too heavy anyway.
                            self.agent.step(A.Command.ESC)
                            items = []
                            letters = []
                        elif re.match(r'[a-zA-Z$#] - ', self.agent.message) or \
                                re.search(r'zorkmids for (this|these) [^"]*"\s+[a-zA-Z$#] - ', self.agent.message):
                            # (fix 2026-09-29) in a shop the pickup comes with the quote first: '"For you, honored lady;
                            # only 7 zorkmids for this rock." T - a rock (unpaid, 7 zorkmids).' (698 asserts in dev11
                            # s43636); the unpaid item is then paid for or dropped by pay_or_drop_unpaid
                            # pickup.c: with a single object here (the popup was a dungeon feature's 'There is a
                            # doorway here.') PICKUP takes it at once: 'N - an orcish helm.' It's in the pack now
                            # (4122 of these asserts in t72a, each one aborting the item logic)
                            items = []
                            letters = []
                        else:
                            assert 0, (self.agent.message, self.agent.popup)
                    else:
                        lines = self.agent.popup[self.agent.popup.index('Pick up what?') + 1:]
                        category = None
                        items = []
                        letters = []
                        for line in lines:
                            if line in self._name_to_category:
                                category = self._name_to_category[line]
                                continue
                            assert line[1:4] == ' - ', line
                            letter, line = line[0], line[4:]
                            try:
                                item = self.item_manager.get_item_from_text(
                                    line, category, position=(*self.agent.current_level().key(),
                                                             self.agent.blstats.y, self.agent.blstats.x),
                                    visible_text_limit=self.agent._observation['tty_chars'].shape[1] - 6)
                            except TruncatedItemText:
                                # Preserve the raw observation for diagnosis; don't
                                # invent missing ownership or price to offer pickup.
                                self.__dict__.setdefault('_clipped_floor_items', {})[
                                    (*self._here(), letter)] = line
                                self.agent.log(f'PARSER deferred clipped floor item: {line!r}')
                                continue
                            letters.append(letter)
                            items.append(item)

                self.items_below_me = items
                self.letters_below_me = letters
                return items

    def pickup(self, items, counts=None):
        # TODO: if polyphormed, sometimes 'You are physically incapable of picking anything up.'
        if isinstance(items, Item):
            items = [items]
            if counts is not None:
                counts = [counts]
        if counts is None:
            counts = [i.count for i in items]
        assert len(items) > 0
        assert all(map(lambda item: item in self.items_below_me, items))
        assert len(counts) == len(items)
        assert sum(counts) > 0 and all((0 <= c <= i.count for c, i in zip(counts, items)))

        letters = [self.letters_below_me[self.items_below_me.index(item)] for item in items]
        screens = [max(self.letters_below_me[:self.items_below_me.index(item) + 1].count('a') - 1, 0) for item in items]

        with self.panic_if_items_below_me_change():
            self.get_items_below_me()

        one_item = len(self.items_below_me) == 1
        with self.agent.atom_operation():
            if one_item:
                assert all((s in [0, None] for s in screens))
                # hack.c:2659-2675 and pickup.c:505-506,575-583 honor
                # a numeric pickup count. Do not transiently lift the whole
                # heavy pile and drop the excess after spending a turn.
                if counts[0] < items[0].count:
                    self.agent.type_text(str(counts[0]))
                self.agent.step(A.Command.PICKUP)
                drop_count = 0
            else:
                text = ' '.join((
                    ''.join([(str(count) if item.count != count else '') + letter
                             for letter, item, count, screen in zip(letters, items, counts, screens)
                             if count != 0 and screen == current_screen])
                    for current_screen in range(max(screens) + 1)))
                self.agent.step(A.Command.PICKUP, iter(list(text) + [A.MiscAction.MORE]))

            while re.search('You have [a-z ]+ lifting ', self.agent.message) and \
                    'Continue?' in self.agent.message:
                self.agent.type_text('y')
            if 'You cannot reach the bottom of the pit' in self.agent.message:
                # standing at a pit's edge: its items are out of reach until we are in it; the gatherer
                # retried without the clock moving until the 'turn inactivity' guard fired (54 times)
                self.unreachable_items_until[self._here()] = self.agent.blstats.time + 300
                raise AgentPanic('items at the bottom of a pit are out of reach')
            if one_item and drop_count:
                letter = re.search(r'([a-zA-Z$]) - ', self.agent.message)
                assert letter is not None, self.agent.message
                letter = letter[1]

        if one_item and drop_count:
            self.drop(self.items.all_items[self.items.all_letters.index(letter)], drop_count, smart=False)

        self.get_items_below_me()

        return True

    def drop(self, items, counts=None, smart=True, recovery_kind=None):
        self.last_drop_recovery = None
        if smart:
            items = self.move_to_inventory(items)

        if isinstance(items, Item):
            items = [items]
            if counts is not None:
                counts = [counts]
        if counts is None:
            counts = [i.count for i in items]
        assert all(map(lambda x: isinstance(x, (int, np.int32, np.int64)), counts)), list(map(type, counts))
        assert len(items) > 0
        assert all(map(lambda item: item in self.items.all_items, items))
        assert len(counts) == len(items)
        assert sum(counts) > 0 and all((0 <= c <= i.count for c, i in zip(counts, items)))

        letters = [self.items.all_letters[self.items.all_items.index(item)] for item in items]
        texts_to_type = [(str(count) if item.count != count else '') + letter
                         for letter, item, count in zip(letters, items, counts) if count != 0]

        if all((not i.can_be_dropped_from_inventory() for i in items)):
            return False

        def key_gen():
            if 'Drop what type of items?' in '\n'.join(self.agent.single_popup):
                yield 'a'
                yield A.MiscAction.MORE
            assert 'What would you like to drop?' in '\n'.join(self.agent.single_popup), \
                (self.agent.single_message, self.agent.single_popup)
            i = 0
            while texts_to_type:
                for text in list(texts_to_type):
                    letter = text[-1]
                    if f'{letter} - ' in '\n'.join(self.agent.single_popup):
                        yield from text
                        texts_to_type.remove(text)

                if texts_to_type:
                    yield A.TextCharacters.SPACE
                    i += 1

                assert i < 100, ('infinite loop', texts_to_type, self.agent.message)
            yield A.MiscAction.MORE

        job = self.floor_recovery.prepare(recovery_kind, items, counts) if recovery_kind else None
        self.last_drop_recovery = job
        with self.agent.atom_operation():
            try:
                self.agent.step(A.Command.DROPTYPE, key_gen())
            finally:
                if job is not None:
                    self.floor_recovery.observe_drop(job)
        self._note_dropped(items, counts)
        self.get_items_below_me()

        return True

    def move_to_inventory(self, items):
        # all items in self.items will be updated!

        if not isinstance(items, list):
            is_list = False
            items = [items]
        else:
            is_list = True

        moved_items = {item for item in items if item in self.items.all_items}

        if len(moved_items) != len(items):
            with self.agent.atom_operation():
                its = list(filter(lambda i: i in self.items_below_me, items))
                if its:
                    moved_items = moved_items.union(its)
                    self.pickup(its)
                for container in chain(self.items_below_me, self.items):
                    if container.is_container():
                        its = list(filter(lambda i: i in container.content.items, items))
                        if its:
                            moved_items = moved_items.union(its)
                            self.use_container(container, items_to_take=its, items_to_put=[])

                assert moved_items == set(items), ('TODO: nested containers', moved_items, items)

            # TODO: HACK
            self.agent.last_observation = self.agent.last_observation.copy()
            for key in ['inv_strs', 'inv_oclasses', 'inv_glyphs', 'inv_letters']:
                self.agent.last_observation[key] = self.agent._observation[key].copy()
            self.items.update(force=True)

            ret = []
            for item in items:
                current = find_equivalent_item(item, filter(lambda i: i not in ret, self.items.all_items))
                if current.text != item.text:
                    self.agent.log(f'INVENTORY merged stack reference resolved: {item.text!r} -> {current.text!r}')
                ret.append(current)
        else:
            ret = items

        if not is_list:
            assert len(ret) == 1
            return ret[0]
        return ret

    def call_item(self, item, name):
        assert item in self.items.all_items, item
        letter = self.items.get_letter(item)
        with self.agent.atom_operation():
            self.agent.step(A.Command.CALL, iter(f'i{letter}#{name}\r'))
        return True

    def quaff(self, item, smart=True):
        return self.eat(item, quaff=True, smart=smart)

    def _safe_tin_opener(self, item):
        old = self.items.main_hand
        if (item in self.items.all_items and item.is_unambiguous()
                and item.object.name == 'tin' and not self.agent.character.prop.polymorph
                and (old is None or old.status != Item.CURSED)):
            return next((i for i in self.items.all_items
                         if i.is_unambiguous() and i.object.name == 'tin opener'
                         and re.search(r'\b(?:uncursed|blessed)\b', i.text)), None)
        return None

    def tin_eating_blocked(self, item, *, report=True):
        """Preserve ambiguous tins; retry slow opening after clearing attackers."""
        if not item.is_unambiguous() or item.object.name != 'tin':
            return False
        if self.agent._tin_smell_unreliable() and 'tin of spinach' not in item.text:
            if report and not getattr(self.agent, '_tin_hallu_notice', False):
                self.agent.log('TIN preserving closed tin while hallucinating')
                self.agent._tin_hallu_notice = True
            return True  # Preserve the closed tin until smells are reliable.
        if item not in self.items.all_items:
            return False
        bl = self.agent.blstats
        where = (bl.dungeon_number, bl.level_number, bl.y, bl.x)
        failure = getattr(self.agent, '_interrupted_tin_at', None)
        # One step does not clear the occupation's nearby-hostile interruption.
        # allmain.c:392-395; eat.c:1469-1485: blessed tins/known safe openers
        # can still open immediately and must retain that option.
        tin_key = (where[:2], self.items.get_letter(item), item.text)
        tin_fails = getattr(self.agent, '_interrupted_tin_counts', {}).get(tin_key, 0)
        repeat_blocked = (
            jf_config.ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1
            and tin_fails >= 2
            and getattr(self.agent, '_interrupted_tin_turn', None) is not None
            and 0 <= bl.time - self.agent._interrupted_tin_turn < 40
            and bool(self.agent.get_visible_monsters())
        )
        blocked = (failure is not None and failure[:2] == (self.items.get_letter(item), item.text)
                and failure[2][:2] == where[:2] and item.status != Item.BLESSED
                and self._safe_tin_opener(item) is None
                and (self._tin_mobile_hostile_nearby()
                     or repeat_blocked
                     or (jf_config.TIN_INTERRUPTED_POSITION_GUARD
                         and failure[2] == where
                         and getattr(self.agent, '_interrupted_tin_turn', None) is not None
                         and 0 <= bl.time - self.agent._interrupted_tin_turn < 10
                         and getattr(self.agent, '_interrupted_tin_condition', None)
                             == int(bl.prop_mask))))
        if report and blocked and failure[2] != where:
            token = (failure[:2], where[:2])
            if getattr(self.agent, '_tin_retry_notice', None) != token:
                self.agent._tin_retry_notice = token
                self.agent.log('TIN deferred slow retry after movement: nearby attackers remain')
        return blocked

    def _tin_mobile_hostile_nearby(self):
        # Native occupations check proximity, not path reachability
        # (hack.c:2882-2901). Do not invoke BFS during food candidate checks.
        bl = self.agent.blstats
        mt = self.agent.monster_tracker
        mask = mt.monster_mask & ~mt.peaceful_monster_mask
        y0, x0 = max(0, bl.y - 2), max(0, bl.x - 2)
        for dy, dx in zip(*mask[y0:bl.y + 3, x0:bl.x + 3].nonzero()):
            gy, gx = y0 + dy, x0 + dx
            if jf_config.ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1 and max(abs(gy - bl.y), abs(gx - bl.x)) <= 1:
                return True
            glyph = self.agent.glyphs[gy, gx]
            if not MON.is_monster(glyph) or MON.permonst(glyph).mmove > 3:
                return True
        return False

    def eat(self, item, quaff=False, smart=True):
        recovery = self.meal_equipment
        if not quaff:
            self.meal_progress.begin(item)
        owner = recovery.begin() if not quaff else False
        try:
            return self._eat_with_equipment(item, quaff=quaff, smart=smart)
        finally:
            if not quaff:
                self.meal_progress.finish()
            if owner:
                recovery.finish()
                if recovery.pending:
                    self.agent.call_update_functions()
                    # A meal can be called from a higher-priority combat task,
                    # where the global lower-priority recovery callback is absent.
                    # Resume only through the same guarded recovery strategy.
                    recovery.strategy().repeat().run()

    def _eat_with_equipment(self, item, quaff=False, smart=True):
        # eat.c:1598-1635: globby food can cause fatal food poisoning.
        # No public freshness proof is bound to globs yet; do not use them as rations.
        if not quaff and item.is_glob():
            self.agent.log('FOOD SAFETY refused glob without a public freshness proof')
            return False
        if not quaff and self.tin_eating_blocked(item):
            return False
        # eat.c:1481-1502: only a wielded opener speeds tin opening. Slow
        # opening is stopped by adjacent attackers (allmain.c:374-395).
        # Use carried, publicly non-cursed gear; preserve the old weapon and
        # normal update callbacks so combat can still preempt the meal.
        old = self.items.main_hand
        opener = self._safe_tin_opener(item) if not quaff else None
        if opener is None or opener is old:
            return self._eat(item, quaff=quaff, smart=smart)

        # Inventory refresh replaces Item instances. Resolve the saved letters
        # only while their public identity (excluding equipment suffix) matches.
        from autoascend.meal_equipment import identity

        saved = [(self.items.get_letter(i), identity(i)) for i in (opener, item, old) if i is not None]

        def resolve(index):
            letter, expected = saved[index]
            return next((i for i in self.items.all_items
                         if self.items.get_letter(i) == letter and identity(i) == expected), None)

        try:
            if not self.wield(opener, smart=False):
                return False
            self.agent.log('TIN using known-safe carried opener')
            current_tin = resolve(1)
            if current_tin is None:
                return False
            return self._eat(current_tin, quaff=quaff, smart=smart)
        finally:
            current_opener = resolve(0)
            if current_opener is not None and self.items.main_hand is current_opener:
                previous = resolve(2) if old is not None else None
                if old is None or previous is not None:
                    self.wield(previous, smart=False)

    def _eat(self, item, quaff=False, smart=True):
        # Bind nutrition receipts to this public meal, not a later unrelated
        # finish message. eat.c:2674-2684 halves rotten non-corpse food.
        previous = getattr(self.agent, '_nutrition_food_transaction', None)
        self.agent._nutrition_food_transaction = dict(
            noncorpse=not quaff and not item.is_corpse(),
            full='partly eaten' not in item.text, rotten=False, credited=False)
        try:
            return self._eat_with_commands(item, quaff=quaff, smart=smart)
        finally:
            if previous is None:
                self.agent.__dict__.pop('_nutrition_food_transaction', None)
            else:
                self.agent._nutrition_food_transaction = previous

    def _eat_with_commands(self, item, quaff=False, smart=True):
        if not quaff and item.is_corpse() and self.agent.character.role == Character.MONK and \
                ord(MON.permonst(item.monster_id).mlet) not in \
                [MON.S_BLOB, MON.S_JELLY, MON.S_FUNGUS]:
            self.agent._monk_meat_meals += 1
        if smart:
            if not quaff and item in self.items_below_me:
                with self.agent.atom_operation():
                    self.agent.step(A.Command.EAT)
                    while '; eat it? [ynq]' in self.agent.message or \
                            '; eat one? [ynq]' in self.agent.message:
                        # (ours) JF_EAT_FIX: an interrupted meal leaves 'a partly eaten X corpse', which the old
                        # exact text match never offered to finish ('no such food' panics with food on the square)
                        # LOOK adds a shop accounting suffix which EAT's
                        # plain doname prompt omits (objnam.c:1273-1284;
                        # eat.c:3163-3170). Ownership was checked by the caller;
                        # normalize only this non-price suffix for matching.
                        floor_name = re.sub(r' \(no charge\)$', '', item.text)
                        names = [floor_name]
                        if os.environ.get("JF_EAT_FIX") == "1" and ' partly eaten ' not in floor_name:
                            parts = floor_name.split(' ', 1)
                            if len(parts) == 2 and parts[0] in ('a', 'an'):
                                names.append('a partly eaten ' + parts[1])
                        # (bug fix 2026-09-29) a named corpse ('a kobold corpse named #old here; eat it?' -- global_logic calls old corpses 'old') never matched:
                        # rep2 s10053 answered 'n' forever until the turn-inactivity guard ended the game at T845
                        msg = re.sub(r' named [^;]*? here;', ' here;', self.agent.message)
                        # ... and on our side too: b22_1 had 2136 'no such food' panics wanting 'a partly eaten lizard
                        # corpse named #...' after only the prompt was stripped
                        names = [re.sub(r' named .*$', '', nm) for nm in names]
                        if any(f'{nm} here; eat it? [ynq]' in msg or
                               f'{nm} here; eat one? [ynq]' in msg for nm in names):
                            self.agent.type_text('y')
                            if os.environ.get("JF_EAT_FIX") == "1":
                                # eaten (or partly): look again. Clear all three like _drop_state_after_error --
                                # only items_below_me = None failed update()'s assert (4679 panics in big72A)
                                self.items_below_me = self.letters_below_me = self.engraving_below_me = None
                                # A meal message is not a floor observation. Force
                                # LOOK instead of parsing it as an empty pile;
                                # otherwise an interrupted corpse loses its age.
                                self._previous_blstats = None
                            return True
                        self.agent.type_text('n')
                    # if "What do you want to eat?" in self.agent.message or \
                    #         "You don't have anything to eat." in self.agent.message:
                    said = (self.agent.message or '')[:80]
                    if os.environ.get("JF_EAT_FIX") == "1":
                        self.items_below_me = self.letters_below_me = self.engraving_below_me = None  # stale: look again
                        self._previous_blstats = None
                    if os.environ.get("JF_FOOD_DEBUG") == "1":
                        self.agent.step(A.Command.ESC)
                        self._look()
                        here = (self.agent.message or '') + ' | ' + ' / '.join(self.agent.popup or [])[:200]
                        self.agent.log(f'FOODDBG at {(self.agent.blstats.y, self.agent.blstats.x)} wanted {item.text!r} '
                                       f'below_me={[i.text for i in self.items_below_me]} game_eat={said!r} '
                                       f'look={here[:260]!r}')
                    raise AgentPanic(f'no such food is lying here: wanted {item.text!r}, game said {said!r}')
                    assert 0, self.agent.message

            # TODO: eat directly from ground if possible
            item = self.move_to_inventory(item)

        assert item in self.items.all_items, item or item in self.items_below_me
        letter = self.items.get_letter(item)
        from .public_quaff_knowledge import capture, observe
        quaff_evidence = capture(self.agent, item, letter) if quaff else None
        with self.agent.atom_operation():
            if quaff:
                def text_gen():
                    if self.agent.message.startswith('Drink from the fountain?'):
                        yield 'n'

                self.agent.step(A.Command.QUAFF, text_gen())
            else:
                self.agent.step(A.Command.EAT)
            if item in self.items.all_items:
                # (bug fix 2026-09-29) any name: 'a kobold corpse named #old' has a '#', the old class [a-zA-Z0-9- ] didn't
                # match, the letter went into the y/n prompt and rep2 s10053 looped until the game ended at T845
                while re.search(r'There (is|are) .* here; eat (it|one)\?', self.agent.message):
                    self.agent.type_text('n')
                self.agent.type_text(letter)
                if quaff_evidence is not None:
                    observe(self.agent, quaff_evidence)
                if not quaff and item.is_unambiguous() and item.object.name == 'tin' \
                        and 'You stop opening the tin.' in self.agent.message:
                    # allmain.c:392-395: nearby attackers stop the occupation.
                    # Do not let repeated doomed opening preempt survival forever.
                    bl = self.agent.blstats
                    self.agent._interrupted_tin_at = (
                        letter, item.text, (bl.dungeon_number, bl.level_number, bl.y, bl.x))
                    # monmove.c:110-129 also stops occupations on newly noticed
                    # threats beyond the adjacent-monster check. An observed
                    # failure is stronger evidence than an empty local tracker.
                    self.agent._interrupted_tin_condition = int(bl.prop_mask)
                    self.agent._interrupted_tin_turn = int(bl.time)
                    if jf_config.ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1:
                        tkey = ((bl.dungeon_number, bl.level_number), letter, item.text)
                        counts = self.agent.__dict__.setdefault('_interrupted_tin_counts', {})
                        counts[tkey] = counts.get(tkey, 0) + 1
                    self.agent.log('TIN interrupted opening; wait for clear space or safe opener')
                    return False
                return True

            elif item in self.items_below_me:
                while ' eat it? [ynq]' in self.agent.message or \
                        ' eat one? [ynq]' in self.agent.message:
                    # (bug fix 2026-09-29) names stripped on both sides, and 'n' to anything else (this loop never
                    # answered a non-matching prompt: an endless loop)
                    want = re.sub(r' named .*$', '', item.text)
                    if want in re.sub(r' named [^;]*? here;', ' here;', self.agent.message):
                        self.agent.type_text('y')
                        return True
                    self.agent.type_text('n')
                if "What do you want to eat?" in self.agent.message or \
                        "You don't have anything to eat." in self.agent.message:
                    raise AgentPanic('no food is lying here')

                assert 0, self.agent.message

        assert 0

    ######## STRATEGIES helpers

    def _combat_cache_key(self):
        ag = getattr(self, 'agent', None)
        if ag is None:
            return None
        in_cycle = getattr(ag, '_in_update_cycle', False)
        cid = getattr(ag, '_update_cycle_id', 0) if in_cycle else 0
        if cid and getattr(self, '_combat_sig_cid', -1) == cid:
            return self._combat_sig_val
        bl = getattr(ag, 'blstats', None)
        it = getattr(self, 'items', None)
        ch = getattr(ag, 'character', None)
        me = getattr(self, 'meal_equipment', None)
        if bl is None or it is None or ch is None or not hasattr(it, 'all_items'):
            return None
        flat = flatten_items(it)
        sk = getattr(ch, 'skill_levels', None)
        sk_b = sk.tobytes() if hasattr(sk, 'tobytes') else (tuple(sk) if sk is not None else None)
        sig = (
            ch.role,
            int(bl.strength),
            int(bl.strength_percentage),
            int(bl.dexterity),
            int(bl.experience_level),
            sk_b,
            id(getattr(it, 'main_hand', None)),
            getattr(it, 'suit', None) is not None,
            getattr(it, 'off_hand', None) is not None,
            bool(getattr(me, 'active', False)),
            bool(getattr(me, 'pending', False)),
            getattr(me, 'expected', None),
            bool(jf_config.UNARMED_FALLBACK_WIELD_V1),
            tuple(
                (id(x), x.status, x.equipped, x.shop_status, x.count, x.modifier, x.text,
                 x.dmg_bonus, x.to_hit_bonus, tuple(x.objs))
                for x in flat
            ),
        )
        if cid:
            self._combat_sig_cid = cid
            self._combat_sig_val = sig
        return sig

    def _armor_cache_key(self):
        ag = getattr(self, 'agent', None)
        if ag is None:
            return None
        in_cycle = getattr(ag, '_in_update_cycle', False)
        cid = getattr(ag, '_update_cycle_id', 0) if in_cycle else 0
        if cid and getattr(self, '_armor_sig_cid', -1) == cid:
            return self._armor_sig_val
        bl = getattr(ag, 'blstats', None)
        it = getattr(self, 'items', None)
        ch = getattr(ag, 'character', None)
        if bl is None or it is None or ch is None or not hasattr(it, 'all_items'):
            return None
        from .. import equipment_policy
        ep_on = equipment_policy.enabled()
        flat = flatten_items(it)
        pet_ok = getattr(ag, '_pet_ok', None)
        buc_r = getattr(ag, '_item_buc_receipts', None)
        intr = None
        if ep_on:
            getter = getattr(ch, 'known_passive_intrinsics', None)
            intr = frozenset(getter()) if callable(getter) else None
        sig = (
            ch.role,
            ep_on,
            int(bl.carrying_capacity) == 0,
            os.environ.get("JF_ARMOR_RISK") == "1",
            bool(jf_config.ARMOR_WEAR_ID),
            bool(jf_config.KEEP_MAGIC_BOOTS),
            bool(jf_config.SHOP_RULES),
            bool(jf_config.P35_WAVE_A_V1),
            bool(jf_config.P35_AUTOPSY_FIXES_V1),
            bool(jf_config.P35_MUMMY_WRAP_GUARD_V1),
            bool(jf_config.ARMOR_RISK_PLUS2_V1),
            bool(jf_config.NONCURSED_MODEST_ARMOR),
            id(getattr(it, 'main_hand', None)),
            id(getattr(it, 'suit', None)),
            id(getattr(it, 'cloak', None)),
            tuple(getattr(it, 'all_letters', ())),
            frozenset(pet_ok) if pet_ok else (),
            (len(buc_r), int(bl.time)) if buc_r else None,
            intr,
            tuple(
                (id(x), x.status, x.equipped, x.shop_status, x.modifier, x.text,
                 tuple(x.objs), getattr(x, 'buc_seen', False),
                 x.glyphs[0] if x.glyphs else None)
                for x in flat
            ),
        )
        if cid:
            self._armor_sig_cid = cid
            self._armor_sig_val = sig
        return sig

    def get_best_melee_weapon(self, items=None, *, return_dps=False, allow_unknown_status=False):
        if self.agent.character.role == Character.MONK:
            return None

        ck = None
        if items is None:
            ck = self._combat_cache_key()
            if ck is not None:
                c = getattr(self, '_melee_cache_map', None)
                if c is not None and c[0] == ck:
                    hit = c[1].get(allow_unknown_status)
                    if hit is not None:
                        return (hit[0], hit[1]) if return_dps else hit[0]
            items = self.items
        # select the best
        best_item = None
        best_dps = utils.calc_dps(*self.agent.character.get_melee_bonus(None, large_monster=False))
        for item in flatten_items(items):
            if item.is_weapon() and \
                    (item.status in (Item.UNCURSED, Item.BLESSED) or
                     (allow_unknown_status and item.status == Item.UNKNOWN)):
                to_hit, dmg = self.agent.character.get_melee_bonus(item, large_monster=False)
                dps = utils.calc_dps(to_hit, dmg)
                # dps = item.get_dps(large_monster=False)  # TODO: what about monster size
                if best_dps < dps:
                    best_dps = dps
                    best_item = item
        if jf_config.UNARMED_FALLBACK_WIELD_V1 and not allow_unknown_status and (best_item is None or best_dps < 6.5):
            _HEAVY_FALLBACK = frozenset((
                'long sword', 'broadsword', 'katana', 'silver saber', 'war hammer',
                'morning star', 'battle-axe', 'axe', 'dwarvish broadsword',
                'elven broadsword', 'runed broadsword', 'scimitar', 'short sword',
                'dwarvish short sword', 'elven short sword', 'spear', 'dwarvish spear',
                'elven spear', 'trident', 'mace', 'flail',
            ))
            for item in flatten_items(items):
                if (item.is_weapon() and item.status == Item.UNKNOWN
                        and item.is_unambiguous() and item.object.name in _HEAVY_FALLBACK
                        and item.shop_status != Item.UNPAID):
                    to_hit, dmg = self.agent.character.get_melee_bonus(item, large_monster=False)
                    dps = utils.calc_dps(to_hit, dmg)
                    if best_dps < dps:
                        best_dps = dps
                        best_item = item
        if ck is not None:
            c = getattr(self, '_melee_cache_map', None)
            if c is None or c[0] != ck:
                self._melee_cache_map = (ck, {allow_unknown_status: (best_item, best_dps)})
            else:
                c[1][allow_unknown_status] = (best_item, best_dps)
        if return_dps:
            return best_item, best_dps
        return best_item

    def get_ranged_combinations(self, items=None, throwing=True, allow_best_melee=False, allow_wielded_melee=False,
                                allow_unknown_status=False, additional_ammo=[], *, _already_flat=False):
        ck = None
        args_k = None
        if items is None and not additional_ammo:
            ck = self._combat_cache_key()
            if ck is not None:
                args_k = (throwing, allow_best_melee, allow_wielded_melee, allow_unknown_status)
                c = getattr(self, '_rcomb_cache_map', None)
                if c is not None and c[0] == ck:
                    hit = c[1].get(args_k)
                    if hit is not None:
                        return hit.copy()
        if items is None:
            items = self.items
        if not _already_flat:
            items = flatten_items(items)
        launchers = [i for i in items if i.is_launcher()]
        valid_combinations = []

        if launchers:
            ammo_list = [i for i in items if i.is_fired_projectile()]
            # TODO: should this condition be used here
            if any(l.equipped and l.status == Item.CURSED for l in launchers):
                launchers = [l for l in launchers if l.equipped]

            for launcher in launchers:
                for ammo in (ammo_list + additional_ammo if additional_ammo else ammo_list):
                    if not self.meal_equipment.protects(ammo) and ammo.is_fired_projectile(launcher):
                        if launcher.status in (Item.UNCURSED, Item.BLESSED) or \
                                (allow_unknown_status and launcher.status == Item.UNKNOWN):
                            valid_combinations.append((launcher, ammo))

        if throwing:
            thrown_cands = [i for i in items if i.is_thrown_projectile() and not self.meal_equipment.protects(i)]
            if thrown_cands:
                best_melee_weapon = None
                if not allow_best_melee:
                    best_melee_weapon = self.get_best_melee_weapon()
                wielded_melee_weapon = None
                if not allow_wielded_melee:
                    wielded_melee_weapon = self.items.main_hand
                for i in thrown_cands:
                    if i != best_melee_weapon and i != wielded_melee_weapon:
                        valid_combinations.append((None, i))

        if ck is not None:
            c = getattr(self, '_rcomb_cache_map', None)
            if c is None or c[0] != ck:
                self._rcomb_cache_map = (ck, {args_k: valid_combinations})
            else:
                c[1][args_k] = valid_combinations
            return valid_combinations.copy()
        return valid_combinations

    def get_best_ranged_set(self, items=None, *, throwing=True, allow_best_melee=False,
                            allow_wielded_melee=False,
                            return_dps=False, allow_unknown_status=False, additional_ammo=[]):
        ck = None
        args_k = None
        if items is None and not additional_ammo:
            ck = self._combat_cache_key()
            if ck is not None:
                args_k = (throwing, allow_best_melee, allow_wielded_melee, allow_unknown_status)
                c = getattr(self, '_rbest_cache_map', None)
                if c is not None and c[0] == ck:
                    hit = c[1].get(args_k)
                    if hit is not None:
                        return (hit[0], hit[1], hit[2]) if return_dps else (hit[0], hit[1])
        if items is None:
            items = self.items
        # never throw unpaid goods (you owe for them, and a shopkeeper kills a thief)
        items = [i for i in flatten_items(items) if i.shop_status != Item.UNPAID]

        best_launcher, best_ammo = None, None
        best_dps = -float('inf')
        for launcher, ammo in self.get_ranged_combinations(items, throwing, allow_best_melee, allow_wielded_melee,
                                                           allow_unknown_status, additional_ammo, _already_flat=True):
            to_hit, dmg = self.agent.character.get_ranged_bonus(launcher, ammo)
            dps = utils.calc_dps(to_hit, dmg)
            if dps > best_dps:
                best_launcher, best_ammo, best_dps = launcher, ammo, dps
        if ck is not None:
            c = getattr(self, '_rbest_cache_map', None)
            if c is None or c[0] != ck:
                self._rbest_cache_map = (ck, {args_k: (best_launcher, best_ammo, best_dps)})
            else:
                c[1][args_k] = (best_launcher, best_ammo, best_dps)
        if return_dps:
            return best_launcher, best_ammo, best_dps
        return best_launcher, best_ammo

    def _armor_wear_ok(self, item):
        if item.status == Item.CURSED or len({o.sub for o in item.objs}) != 1:
            return False
        known_ok = (getattr(item, 'buc_seen', False) and item.status in (Item.UNCURSED, Item.BLESSED)) or \
            (item.glyphs and (item.glyphs[0], self.items.get_letter(item) if item in self.items.all_items else None)
             in getattr(self.agent, '_pet_ok', ()))
        if not known_ok and not item.equipped:
            return False
        from .. import item_id
        return item.equipped or item_id.armor_risk(item.objs, False) <= 0.05

    def get_best_armorset(self, items=None, *, return_ac=False, allow_unknown_status=False):
        ak = None
        if items is None:
            ak = self._armor_cache_key()
            if ak is not None:
                c = getattr(self, '_armor_cache_map', None)
                if c is not None and c[0] == ak:
                    hit = c[1].get(allow_unknown_status)
                    if hit is not None:
                        return (hit[0].copy(), hit[1].copy()) if return_ac else hit[0].copy()
            items = self.items
        items = flatten_items(items)

        from .. import equipment_policy
        if equipment_policy.enabled() and not allow_unknown_status:
            # Collection's explicit unknown-status forecast is not permission
            # to equip. Actual ordinary/advisor wear uses the shared boundary.
            best, scores = equipment_policy.select_armorset(self, items)
            if ak is not None:
                c = getattr(self, '_armor_cache_map', None)
                if c is None or c[0] != ak:
                    self._armor_cache_map = (ak, {allow_unknown_status: (best, scores)})
                else:
                    c[1][allow_unknown_status] = (best, scores)
            return (best.copy(), scores.copy()) if return_ac else best.copy()

        best_items = [None] * O.ARM_NUM
        best_ac = [None] * O.ARM_NUM
        for item in items:
            if not item.is_armor():
                continue
            if jf_config.P35_WAVE_A_V1 and jf_config.SHOP_RULES and item.shop_status == Item.UNPAID and not item.equipped:
                continue
            if not item.is_unambiguous():
                # (2026-10-09, doctrine audit gap 1) ARMOR_WEAR_ID: an unidentified glove/boot/helm/cloak known not to be
                # cursed (altar, pet test) is almost never a bad one (mkobj.c curses those 90%) -- wear it; worst-case AC
                if not (jf_config.ARMOR_WEAR_ID and self._armor_wear_ok(item)):
                    continue
                slot = item.objs[0].sub
                ac = max(item.ac_for_object(o) for o in item.objs)
                if best_ac[slot] is None or best_ac[slot] > ac:
                    best_ac[slot] = ac
                    best_items[slot] = item
                continue
            # SHOP_RULES: never put on unpaid armour -- worn, it can't be dropped when we can't pay (disc18: 'could not pay
            # for a +0 scale mail (being worn) (unpaid)' 9541 times, a stall on Dlvl 2)
            if jf_config.SHOP_RULES and item.shop_status == Item.UNPAID and not item.equipped:
                continue
            if jf_config.P35_WAVE_A_V1 and not item.equipped:
                from .. import item_id as _item_id_mod
                if item.object.name in _item_id_mod.BAD_ARMOR:
                    continue
            if jf_config.KEEP_MAGIC_BOOTS and power.never_wear(item):
                continue  # kept for the Castle; cursed levitation boots would end the dig-dive
            if (jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_MUMMY_WRAP_GUARD_V1) \
                    and not allow_unknown_status and not item.equipped \
                    and item.object.name == 'mummy wrapping' \
                    and self.items.suit is None:
                from ..equipment_policy import _noncursed
                if not _noncursed(self.agent, item):
                    continue

            # TODO: consider other always allowed items than dragon hide
            is_dragonscale_armor = item.object.metal == O.DRAGON_HIDE

            allowed_statuses = [Item.UNCURSED, Item.BLESSED] + ([Item.UNKNOWN] if allow_unknown_status else [])
            # (ours) JF_ARMOR_RISK: plain (non-magic) armor of unknown curse status is worth wearing when it beats
            # the slot by >= 2 AC: mkobj.c curses ~10% of armor with -rne(3), stuck on but still ahead. Magic
            # appearances (levitation/fumbling boots, dunce cap, opposite alignment) stay excluded.
            risky = os.environ.get("JF_ARMOR_RISK") == "1" and item.status == Item.UNKNOWN and \
                not allow_unknown_status and getattr(item.object, 'mgc', 1) == 0
            if item.status not in allowed_statuses and not is_dragonscale_armor and not risky:
                continue

            slot = item.object.sub
            ac = item.get_ac() + ((1 if jf_config.ARMOR_RISK_PLUS2_V1 else 2) if risky else 0)
            if risky and jf_config.GEAR_RECOVERY_MODE:
                from ..gear_recovery import allow_empty_slot_risky_armor
                if not allow_empty_slot_risky_armor(ac):
                    continue

            if self.agent.character.role == Character.MONK and slot == O.ARM_SUIT:
                continue

            if best_ac[slot] is None or best_ac[slot] > ac:
                best_ac[slot] = ac
                best_items[slot] = item

        if ak is not None:
            c = getattr(self, '_armor_cache_map', None)
            if c is None or c[0] != ak:
                self._armor_cache_map = (ak, {allow_unknown_status: (best_items, best_ac)})
            else:
                c[1][allow_unknown_status] = (best_items, best_ac)
        if return_ac:
            return best_items.copy(), best_ac.copy()
        return best_items.copy()

    ######## LOW-LEVEL STRATEGIES

    def gather_items(self):
        return (
            self.pickup_and_drop_items()
                .before(self.check_containers())
                .before(self.wear_best_stuff())
                .before(self.wand_engrave_identify())
                .before(self.use_spare_wishes())
                .before(self.wear_life_saving())
                .before(self.go_to_unchecked_containers())
                .before(self.check_items()
                        .before(self.go_to_item_to_pickup()).repeat().every(5)
                        .preempt(self.agent, [
                self.pickup_and_drop_items(),
                self.check_containers(),
            ])).repeat()
        )

    @utils.debug_log('inventory.arrange_items')
    @Strategy.wrap
    def arrange_items(self):
        yielded = False
        if self.tool_equipment.pending:
            from ..situation import assess_and_record
            situation = assess_and_record(self.agent, 'before_packing')
            if situation['selected_objective'] in ('eat_carried_food', 'restore_combat_equipment'):
                yielded = True
                yield True
                situation = assess_and_record(self.agent, 'revalidate_before_packing')
                if situation['selected_objective'] in ('eat_carried_food', 'restore_combat_equipment'):
                    self.agent.global_logic.assessed_inventory_work().run()
        # Reservations remain protected if survival/input/unfinished digging
        # prevents restoration. Packing never silently discards that work.

        if self.agent.character.prop.polymorph:
            # TODO: only handless
            yield False

        while 1:
            if os.environ.get("JF_ARRANGE_FIX") == "1":
                # (ours) itr0: drop the food ration / pick it up again, forever, without the turn advancing (the
                # Sokoban zoo's 4000 gold pushed the weight plan over) -- 6 moves in one turn is a loop: stop
                # arranging until the turn moves on (kept across calls: arrange_items is re-entered every step)
                g = self.__dict__.setdefault('_arr_guard', [None, 0])
                if g[0] == self.agent.blstats.time:
                    g[1] += 1
                    if g[1] >= 6:
                        if g[1] == 6:
                            self.agent.log(f'ARRANGE loop broken at turn {g[0]}')
                        if not yielded:
                            yield False
                        return
                else:
                    g[0], g[1] = self.agent.blstats.time, 0
            if jf_config.EARLY_MECH_FIXES_V1 and self.unreachable_items_until.get(self._here(), -1) > self.agent.blstats.time:
                below = []
            elif jf_config.CONTAINER_LOOP_FIX and self._here() in self.multi_container_squares:
                # containers here are left alone (their contents aren't ours to plan with)
                below = list(self.items_below_me)
            else:
                below = flatten_items(self.items_below_me)
            items_below_me = list(filter(lambda i: i.shop_status == Item.NOT_SHOP and not self.dropped_here(i),
                                         below))
            forced_items = list(filter(lambda i: not self._droppable(i), flatten_items(self.items)))
            assert all((item in self.items.all_items for item in forced_items))
            free_items = list(filter(lambda i: self._droppable(i),
                                     flatten_items(sorted(self.items, key=lambda x: x.text))))
            all_items = free_items + items_below_me

            weight_capacity = self.agent.character.carrying_capacity
            item_split = self.agent.global_logic.item_priority.split(
                all_items, forced_items, weight_capacity)
            if os.environ.get('JF_PACK_FOOD_TRACE') == '1':
                from .pack_trace import record_food_loss
                record_food_loss(self.agent, all_items, forced_items, len(free_items),
                                 item_split, weight_capacity)

            assert all((container is None or container in self.items_below_me or container in self.items.all_items or \
                        (sum(item_split[container]) == 0 and not container.content.items)
                        for container in item_split)), 'TODO: nested containers'

            cont = False

            # put into containers
            for container in item_split:
                if container is not None:
                    counts = item_split[container]
                    indices = [i for i, item in enumerate(all_items) if item in self.items.all_items and counts[i] > 0]
                    if not indices:
                        continue
                    if not yielded:
                        yielded = True
                        yield True

                    self.use_container(container, [all_items[i] for i in indices], [],
                                       items_to_put_counts=[counts[i] for i in indices])
                    cont = True
                    break
            if cont:
                continue

            # drop on ground
            counts = item_split[None]
            indices = [i for i, item in enumerate(free_items) if
                       item in self.items.all_items and counts[i] != item.count]
            if indices:
                if not yielded:
                    yielded = True
                    yield True
                assert self.drop([free_items[i] for i in indices], [free_items[i].count - counts[i] for i in indices],
                                 smart=False)
                continue

            # take from container
            for container in all_items:
                if not container.is_container():
                    continue

                if container in item_split:
                    counts = item_split[container]
                    indices = [i for i, item in enumerate(all_items) if
                               item in container.content.items and counts[i] != item.count]
                    items_to_take_counts = [all_items[i].count - counts[i] for i in indices]
                else:
                    counts = np.array(list(item_split.values())).sum(0)
                    indices = [i for i, item in enumerate(all_items) if
                               item in container.content.items and counts[i] != 0]
                    items_to_take_counts = [counts[i] for i in indices]

                # HAIKU_ITEMS: what Haiku stashed stays in the bag (bagsmoke5: this took Haiku's scrolls out within 100 steps)
                stashed = getattr(self.agent, '_haiku_stashed', None)
                if stashed:
                    keep = [k for k, i in enumerate(indices) if haiku_key(all_items[i]) not in stashed]
                    indices = [indices[k] for k in keep]
                    items_to_take_counts = [items_to_take_counts[k] for k in keep]
                if not indices:
                    continue
                if not yielded:
                    yielded = True
                    yield True

                assert self.items.free_slots() > 0
                indices = indices[:self.items.free_slots()]

                self.use_container(container, [], [all_items[i] for i in indices],
                                   items_to_take_counts=items_to_take_counts)
                cont = True
                break
            if cont:
                continue

            # pick up from ground
            to_pickup = np.array([counts[len(free_items):] for counts in item_split.values()]).sum(0)
            assert len(to_pickup) == len(items_below_me)
            indices = [i for i, item in enumerate(items_below_me) if to_pickup[i] > 0 and item in self.items_below_me]
            if len(indices) > 0:
                assert self.items.free_slots() > 0
                indices = indices[:self.items.free_slots()]
                if not yielded:
                    yielded = True
                    yield True
                assert self.pickup([items_below_me[i] for i in indices], [to_pickup[i] for i in indices])
                continue

            break

        stashed = getattr(self.agent, '_haiku_stashed', None) or ()
        for container in item_split:
            for item, count in zip(all_items, item_split[container]):
                if stashed and haiku_key(item) in stashed:
                    continue     # HAIKU_ITEMS: left in its bag on purpose (the plan above wanted it out)
                assert count == 0 or count == item.count
                assert count == 0 or item in (
                    container.content.items if container is not None else self.items.all_items)

        if not yielded:
            yield False

    def _determine_possible_wands(self, message, item):

        wand_regex = '[a-zA-Z ]+'
        floor_regex = '[a-zA-Z]+'
        mapping = {
            f"The engraving on the {floor_regex} vanishes!": ['cancellation', 'teleportation', 'make invisible'],
            # TODO?: cold,  # (if the existing engraving is a burned one)

            "A few ice cubes drop from the wand.": ['cold'],
            f"The bugs on the {floor_regex} stop moving": ['death', 'sleep'],
            f"This {wand_regex} is a wand of digging!": ['digging'],
            "Gravel flies up from the floor!": ['digging'],
            f"This {wand_regex} is a wand of fire!": ['fire'],
            "Lightning arcs from the wand. You are blinded by the flash!": ['lightning'],
            f"This {wand_regex} is a wand of lightning!": ['lightning'],
            f"The {floor_regex} is riddled by bullet holes!": ['magic missile'],
            f'The engraving now reads:': ['polymorph'],
            f"The bugs on the {floor_regex} slow down!": ['slow monster'],
            f"The bugs on the {floor_regex} speed up!": ['speed monster'],
            "The wand unsuccessfully fights your attempt to write!": ['striking'],

            # activated effects:
            "A lit field surrounds you!": ['light'],
            "You may wish for an object.": ['wishing'],
            "You feel self-knowledgeable...": ['enlightenment']  # TODO: parse the effect
            # TODO: "The wand is too worn out to engrave.": [None],  # wand is exhausted
        }

        for msg, wand_types in mapping.items():
            res = re.findall(msg, message)
            if len(res) > 0:
                assert len(res) == 1
                return [O.from_name(w, nh.WAND_CLASS) for w in wand_types]

        # TODO: "wand is cancelled (x:-1)" ?
        # TODO: "secret door detection self-identifies if secrets are detected" ?

        res = re.findall(f'Your {wand_regex} suddenly explodes!', self.agent.message)
        if len(res) > 0:
            assert len(res) == 1
            return None

        res = re.findall('The wand is too worn out to engrave.', self.agent.message)
        if len(res) > 0:
            assert len(res) == 1
            self.agent.inventory.call_item(item, 'EMPT')
            return None

        res = re.findall(f'{wand_regex} glows, then fades.', self.agent.message)
        if len(res) > 0:
            assert len(res) == 1
            return [p for p in O.possibilities_from_glyph(item.glyphs[0])
                    if p.name not in ['light', 'wishing']]
            # TODO: wiki says this:
            # return [O.from_name('opening', nh.WAND_CLASS),
            #         O.from_name('probing', nh.WAND_CLASS),
            #         O.from_name('undead turning', nh.WAND_CLASS),
            #         O.from_name('nothing', nh.WAND_CLASS),
            #         O.from_name('secret door detection', nh.WAND_CLASS),
            #         ]

        assert 0, message

    # engrave.c: no message at all (after the 'x' in the dust, so cancellation/teleportation/make invisible
    # would have made it vanish and polymorph would have changed it; light/enlightenment/wishing announce themselves)
    _ENGRAVE_SILENT = ('secret door detection', 'create monster', 'nothing', 'undead turning', 'opening', 'locking',
                       'probing')

    def _engrave_wand_written(self, item, letter):
        """(ours) JF_ENGRAVE_FIX: engrave.c prints the messages of cold, magic missile, sleep/death, striking,
        slow/speed monster (post_engr_text) only after the text is written; answering the text prompt with ESC gave
        'The wand glows, then fades' and no information (xl7/skill logs: 35 of 70 tests came back with all 22
        types). Write an 'x' and read what follows."""
        smsg = lambda: self.agent.single_message or ''
        seen = []
        state = {'skip': False, 'wrote': False}

        def gen():
            assert smsg().startswith('What do you want to write with?'), smsg()
            yield letter
            for _ in range(8):
                m = smsg()
                seen.append(m)
                if re.search(r'What do you want to (write|engrave|burn|add|melt|scrawl|scribble)[a-z ]* here\?', m):
                    yield 'x'
                    yield '\r'
                    state['wrote'] = True
                    return
                if 'Do you want to add to the current engraving' in m:
                    yield 'y'
                elif 'You cannot wipe out the message that is burned' in m or 'suddenly explodes' in m or \
                        'too worn out to engrave' in m or 'wish' in m.lower() or 'Create what' in m:
                    state['skip'] = 'suddenly explodes' in m or 'too worn out' in m or 'burned' in m
                    return
                else:
                    yield ' '

        self.agent.step(A.Command.ENGRAVE, additional_action_iterator=iter(gen()))
        seen.append(self.agent.message or '')
        # engrave.c:660-663 grants the wish before the existing-engraving
        # question at 946-950. The wish handler can exhaust gen() while that
        # question remains active; quit it before handing control to planning.
        native_request = getattr(self.agent.env, 'native_request', None)
        native_bind = getattr(self.agent.env, 'bind_native_input', None)
        if (not state['wrote'] and 'wish' in (self.agent.message or '').lower()
                and getattr(self.agent.env, 'native_interface_enabled', False)
                and callable(native_request) and callable(native_bind)):
            request = native_request()
            if (request['kind'] == 'question'
                    and request['prompt'] == 'Do you want to add to the current engraving?'):
                native_bind(request, ord('q'))
                self.agent.step(ord('q'))
                if native_request()['kind'] != 'command':
                    raise AgentPanic('Engraving wish handoff incomplete')
                self.agent.log('WAND completed post-wish engraving question')
        seen.append(self.agent.message or '')
        text = ' '.join(seen)
        if 'too worn out to engrave' in text:
            self.agent.inventory.call_item(item, 'EMPT')
            return None
        if state['skip'] or 'suddenly explodes' in text:
            return None
        # each distinct message on its own: the parser asserts exactly one match, and a message seen twice (the
        # prompt loop records it again) made it fail -- a self-identified digging/light wand then got the silent
        # set, contradicting the game's name (etest: thousands of item-manager AssertionErrors)
        r = False
        for m in dict.fromkeys(x.strip() for x in seen if x and x.strip()):
            try:
                rr = self._determine_possible_wands(m, item)
            except AssertionError:
                continue
            if rr is None:
                return None
            if len(rr) <= 3:
                r = rr
                break
        if r is False and item.is_unambiguous():
            r = [item.object]   # the game named it (fire, digging, lightning, light...)
        glyph_poss = O.possibilities_from_glyph(item.glyphs[0])
        if r is None:
            return None
        if r is False or (len(r) > 3 and state['wrote']):
            # nothing recognisable although the text was written: one of the silent wands
            r = [p for p in glyph_poss if p.name in self._ENGRAVE_SILENT] if state['wrote'] else \
                [p for p in glyph_poss if p.name not in ('light', 'wishing')]
        self.agent.log(f'WAND engrave text: wrote={state["wrote"]} msgs={text[:220]!r}')
        return r

    @utils.debug_log('inventory.wand_engrave_identify')
    @Strategy.wrap
    def wand_engrave_identify(self):
        from ..calm_wands import owns
        if owns(self.agent.global_logic):
            yield False
            return
        if self.agent.character.prop.polymorph:
            yield False  # TODO: only for handless monsters (which cannot write)

        self.skip_engrave_counter -= 1
        if self.agent.character.prop.blind or self.skip_engrave_counter > 0 or self.agent.hands_welded():
            yield False
            return
        # SHOP_RULES (shk.c check_unpaid_usage): engraving with an unpaid wand costs a usage fee -- debt that makes leaving
        # a robbery (dev12 s20022: 'Ahem.  Usage fee, 66 zorkmids.', later killed by the shopkeeper). Not in a shop at all.
        lv = self.agent.current_level()
        if jf_config.SHOP_RULES and lv.shop[self.agent.blstats.y, self.agent.blstats.x]:
            yield False
            return
        yielded = False
        for item in self.agent.inventory.items:
            if not isinstance(item.objs[0], O.Wand):
                continue
            if item.is_unambiguous() or item.shop_status == Item.UNPAID:
                continue
            if self.agent.current_level().objects[self.agent.blstats.y, self.agent.blstats.x] not in (G.FLOOR | G.STAIR_UP | G.STAIR_DOWN):
                continue
            if item.glyphs[0] in self.item_manager._already_engraved_glyphs:
                continue
            if len(item.glyphs) > 1:
                continue
            if item.comment == 'EMPT':
                continue

            if not yielded:
                yield True
            yielded = True
            self.skip_engrave_counter = 8

            from .wand_probe_audit import record
            with record(self,item) as recorded_result:
                with self.agent.atom_operation():
                    wand_types = self._engrave_single_wand(item)
                    recorded_result(wand_types)

                    if wand_types is None:
                        # there is a problem with engraving on this tile
                        continue

                    self.item_manager._glyph_to_possible_wand_types[item.glyphs[0]] = wand_types
                    self.item_manager._already_engraved_glyphs.add(item.glyphs[0])
                    self.item_manager.possible_objects_from_glyph(item.glyphs[0])
                    self.agent.log(f'WAND engrave-tested {item.text!r}: {[o.name for o in wand_types]}')
            # uncomment for debugging (stopping when there is a new wand being identified)
            # print(len(self.item_manager.possible_objects_from_glyph(item.glyphs[0])))
            # print(self.item_manager._glyph_to_possible_wand_types)
            # input('==================3')

        if yielded:
            self.agent.inventory.items.update(force=True)

        if not yielded:
            yield False

    @utils.debug_log('inventory.use_spare_wishes')
    @Strategy.wrap
    def use_spare_wishes(self):
        """SPARE_WISHES: a wand of wishing keeps rnd(3) - 1 charges after the engrave-test wish (51 of 3158 games
        in our runs had one). Zap it until it's empty; power.wish_text picks the wish (the Castle passage ring,
        then speed boots)."""
        from ..calm_wands import owns
        if owns(self.agent.global_logic):
            yield False
            return
        if not jf_config.SPARE_WISHES or self.agent.character.prop.polymorph or self.agent.hands_welded():
            yield False
            return
        wand = next((i for i in self.items if i.is_unambiguous() and i.object == power.WISH_WAND and
                     not power._empty(self.agent, i)), None)
        if wand is None:
            yield False
            return
        yield True
        self.agent.log(f'POWER zapping {wand.text!r} for {power.wish_text(self.agent)!r}')
        self.agent.zap(wand, None)
        if 'Nothing happens' in self.agent.message:
            self.mark_empty(wand)
        self.items.update(force=True)

    @utils.debug_log('inventory.wear_life_saving')
    @Strategy.wrap
    def wear_life_saving(self):
        """SPARE_WISHES: put on a known amulet of life saving (a wish) when no amulet is worn."""
        if not jf_config.SPARE_WISHES or self.agent.character.prop.polymorph or \
                any(i.category == nh.AMULET_CLASS and i.equipped for i in self.items):
            yield False
            return
        amulet = next((i for i in self.items if i.is_unambiguous() and i.object == power.LS_AMULET), None)
        if amulet is None:
            yield False
            return
        yield True
        letter = self.items.get_letter(amulet)

        def gen():
            if 'What do you want to put on?' in self.agent.single_message:
                yield letter

        self.agent.log(f'POWER putting on {amulet.text!r}')
        with self.agent.atom_operation():
            self.agent.step(A.Command.PUTON, gen())
        self.items.update(force=True)

    def _engrave_single_wand(self, item):
        """ Returns possible objects or None if current tile not suitable for identification."""

        def msg():
            return self.agent.message

        def smsg():
            return self.agent.single_message

        self._look()
        terrain = self.agent.current_level().objects[self.agent.blstats.y, self.agent.blstats.x]
        clean_stairs = (terrain in (G.STAIR_UP | G.STAIR_DOWN) and msg() in {
            'There is a staircase up here.', 'There is a staircase down here.',
            'There is a ladder up here.', 'There is a ladder down here.'})
        # invent.c:3369-3377,3489-3497: an empty stair square reports its
        # feature instead of "no objects". Extra pile/engraving text stays refused.
        if msg() != 'You see no objects here.' and not clean_stairs:
            return None
        # if 'written' in msg() or 'engraved' in msg() or 'see' not in msg() or 'read' in msg():
        #     return None

        skip_engraving = [False]

        def action_generator():
            assert smsg().startswith('What do you want to write with?'), smsg()
            yield '-'
            # if 'Do you want to add to the current engraving' in smsg():
            #     yield 'q'
            #     assert smsg().strip() == 'Never mind.', smsg()
            #     skip_engraving[0] = True
            #     return
            if smsg().startswith('You wipe out the message that was written'):
                yield ' '
                skip_engraving[0] = True
                return
            if smsg().startswith('You cannot wipe out the message that is burned into the floor here.'):
                skip_engraving[0] = True
                return
            assert smsg().startswith('You write in the dust with your fingertip.'), smsg()
            yield ' '
            assert smsg().startswith('What do you want to write in the dust here?'), smsg()
            yield 'x'
            assert smsg().startswith('What do you want to write in the dust here?'), smsg()
            yield '\r'

        for _ in range(5):
            # write 'x' with finger in the dust
            self.agent.step(A.Command.ENGRAVE, additional_action_iterator=iter(action_generator()))

            if skip_engraving[0]:
                assert msg().strip().endswith('Never mind.') \
                       or 'You cannot wipe out the message that is burned into the floor here.' in msg(), msg()
                return None

            # this is usually true, but something unrelated like: "You hear crashing rock." may happen
            # assert msg().strip() in '', msg()

            # check if the written 'x' is visible when looking
            self._look()
            if 'Something is written here in the dust.' in msg() \
                    and 'You read: "x"' in msg():
                break
            else:
                # this is usually true, but something unrelated like:
                #   "There is a doorway here.  Something is written here in the dust. You read: "4".
                #    You see here a giant rat corpse."
                # may happen
                # assert "You see no objects here" in msg(), msg()
                return None
        else:
            assert 0, msg()

        # try engraving with the wand
        letter = self.agent.inventory.items.get_letter(item)
        possible_wand_types = []
        if os.environ.get("JF_ENGRAVE_FIX") == "1":
            return self._engrave_wand_written(item, letter)

        def action_generator():
            assert smsg().startswith('What do you want to write with?'), smsg()
            yield letter
            if 'Do you want to add to the current engraving' in smsg():
                self.agent.type_text('y')
                # assert 'You add to the writing in the dust with' in smsg(), smsg()
                # self.agent.type_text(' ')
            r = self._determine_possible_wands(smsg(), item)
            if r is not None:
                possible_wand_types.extend(r)
            else:
                # wand exploded
                skip_engraving[0] = True

        self.agent.step(A.Command.ENGRAVE, additional_action_iterator=iter(action_generator()))

        if skip_engraving[0]:
            return None

        if 'Do you want to add to the current engraving' in smsg():
            self.agent.type_text('q')
            assert smsg().strip() == 'Never mind.', smsg()

        return possible_wand_types

    @utils.debug_log('inventory.wear_best_stuff')
    @Strategy.wrap
    def wear_best_stuff(self, *, _target_ref=None):
        from ..known_item_actions import references, reserve_restoration
        from .references import ItemReference
        if _target_ref is None and not legacy_allowed(self.agent,'wear_best_stuff'):
            yield False
        target_binding = None
        if _target_ref is not None:
            target = references(self.agent).get(_target_ref)
            if target is None or not target.is_armor() or target.equipped:
                yield False
            target_binding = ItemReference.capture(_target_ref,target)
        yielded = False
        while 1:
            candidates = self.items
            if target_binding is not None:
                target = target_binding.resolve(references(self.agent).get)
                if target is None or target.equipped:break
                # Compare every offered target with the currently worn set,
                # without ranking it against another unworn candidate.
                candidates = [target]+[i for i in self.items if i.is_armor() and i.equipped]
            if jf_config.ITEM_ID_PERSISTENT_PLANS:
                from ..item_id_equipment_intent import defer_auto_wear
                candidates = [item for item in candidates
                              if not defer_auto_wear(self.agent, item)]
            best_armorset = self.get_best_armorset(candidates)

            # TODO: twoweapon
            for slot, name in [(O.ARM_SHIELD, 'off_hand'), (O.ARM_HELM, 'helm'), (O.ARM_GLOVES, 'gloves'),
                               (O.ARM_BOOTS, 'boots'), (O.ARM_SHIRT, 'shirt'), (O.ARM_SUIT, 'suit'),
                               (O.ARM_CLOAK, 'cloak')]:
                if best_armorset[slot] == getattr(self.items, name) or \
                        (getattr(self.items, name) is not None and getattr(self.items, name).status == Item.CURSED):
                    continue
                # HAIKU_ITEMS: a piece Haiku chose stays on (its own swaps go through haiku_items)
                worn = getattr(self.items, name)
                if _target_ref is None and worn is not None and haiku_key(worn) in getattr(self.agent, '_haiku_worn', ()):
                    continue
                additional_cond = True
                if slot == O.ARM_SHIELD:
                    additional_cond &= self.items.main_hand is None or not self.items.main_hand.objs[0].bi
                if slot == O.ARM_GLOVES:
                    additional_cond &= self.items.main_hand is None or self.items.main_hand.status != Item.CURSED
                if slot == O.ARM_SHIRT or slot == O.ARM_SUIT:
                    additional_cond &= self.items.cloak is None or self.items.cloak.status != Item.CURSED
                    main = self.items.main_hand
                    additional_cond &= not (main is not None and main.status == Item.CURSED and
                                            getattr(main.objs[0], 'bi', False))
                if slot == O.ARM_SHIRT:
                    additional_cond &= self.items.suit is None or self.items.suit.status != Item.CURSED

                if additional_cond:
                    if jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1:
                        from ..combat.nhsim.macro_supervisor import nhsim_safe_armor_swap
                        if (slot == O.ARM_SHIRT or slot == O.ARM_SUIT) and self.items.cloak is not None:
                            _swap_item, _swap_off = self.items.cloak, True
                        elif slot == O.ARM_SHIRT and self.items.suit is not None:
                            _swap_item, _swap_off = self.items.suit, True
                        elif getattr(self.items, name) is not None:
                            _swap_item, _swap_off = getattr(self.items, name), True
                        else:
                            _swap_item, _swap_off = best_armorset[slot], False
                        if not nhsim_safe_armor_swap(self.agent, _swap_item, is_takeoff=_swap_off):
                            break
                    if not yielded:
                        yielded = True
                        yield True
                    if (slot == O.ARM_SHIRT or slot == O.ARM_SUIT) and self.items.cloak is not None:
                        reserve_restoration(self.agent.global_logic,self.items.cloak)
                        self.takeoff(self.items.cloak)
                        break
                    if slot == O.ARM_SHIRT and self.items.suit is not None:
                        reserve_restoration(self.agent.global_logic,self.items.suit)
                        self.takeoff(self.items.suit)
                        break
                    if getattr(self.items, name) is not None:
                        reserve_restoration(self.agent.global_logic,getattr(self.items,name))
                        self.takeoff(getattr(self.items, name))
                        break
                    assert best_armorset[slot] is not None
                    self.agent.log(f'WEAR putting on {best_armorset[slot].text!r} (slot {slot}, AC {self.agent.blstats.armor_class})')
                    self.wear(best_armorset[slot])
                    break
            else:
                break

        if not yielded:
            yield False

    def _defer_blocked_collection(self, error, operation):
        if (not str(error).startswith('Monster on a next tile when moving:')
                and 'end point is no longer accessible' not in str(error)):
            return False
        # Discovery and known-item fetching share the same physical routes.
        # Yield both collectors, not combat/solver or pickup at our feet.
        self._collection_retry_after = self.agent.blstats.time + 10
        self.agent.log(f'COLLECTION blocker handoff: {operation}; fetch tasks deferred for 10 turns')
        return True

    @utils.debug_log('inventory.check_items')
    @Strategy.wrap
    def check_items(self):
        # A newly revealed blocker can obstruct several unknown piles. Yield
        # this inspection task briefly instead of cycling through those targets;
        # collection partners share this cooldown; combat and the solver do not.
        if self.agent.blstats.time < getattr(self, '_collection_retry_after', -1):
            yield False
        mask = utils.isin(self.agent.glyphs, G.OBJECTS, G.BODIES, G.STATUES)
        if not mask.any():
            yield False

        dis = self.agent.bfs()

        mask &= self.agent.current_level().item_count == 0
        if not mask.any():
            yield False

        mask &= dis > 0
        # (2026-10-10) a square whose route vanished mid-walk is skipped for 500 turns: disc128 s92079 retried one
        # every ~7 turns for 17000 turns on Dlvl 8 ('end point is no longer accessible', 1655 times)
        failed = self.__dict__.setdefault('_check_failed', {})
        key = self.agent.current_level().key()
        now = self.agent.blstats.time
        for (k, fy, fx), t in list(failed.items()):
            if k == key and now < t:
                mask[fy, fx] = False
        if not mask.any():
            yield False
        yield True

        nonzero_y, nonzero_x = (mask & (dis == dis[mask].min())).nonzero()
        i = self.agent.rng.randint(len(nonzero_y))
        target_y, target_x = nonzero_y[i], nonzero_x[i]

        with self.agent.env.debug_tiles(mask, color=(255, 0, 0, 128)):
            try:
                self.agent.go_to(target_y, target_x, debug_tiles_args=dict(color=(255, 0, 255), is_path=True))
            except AgentPanic as e:
                if 'no longer accessible' in str(e):
                    failed[(key, int(target_y), int(target_x))] = self.agent.blstats.time + 500
                    self._defer_blocked_collection(e, 'inspect inaccessible route')
                elif self._defer_blocked_collection(e, 'inspect'):
                    # A revealed blocker invalidates this fetch, not every use
                    # of the corridor. Keep the guard and let combat/the solver
                    # proceed; retry this item target after a short delay.
                    # vision.c:703-728; monst.c:308,1696 (slow is not stationary).
                    failed[(key, int(target_y), int(target_x))] = self.agent.blstats.time + 10
                raise

    @utils.debug_log('inventory.go_to_unchecked_containers')
    @Strategy.wrap
    def go_to_unchecked_containers(self):
        if self.agent.blstats.time < getattr(self, '_collection_retry_after', -1):
            yield False
        mask = self.agent.current_level().item_count != 0
        if not mask.any():
            yield False

        dis = self.agent.bfs()
        mask &= dis > 0
        if not mask.any():
            yield False

        key = self.agent.current_level().key()
        for y, x in zip(*mask.nonzero()):
            # squares whose containers are left alone (several containers; CONTAINER_LOOP_FIX failures): check_containers
            # skips them, so walking there only ping-pongs with the exploration
            if jf_config.CONTAINER_LOOP_FIX and (*key, int(y), int(x)) in self.multi_container_squares:
                mask[y, x] = False
                continue
            for item in self.agent.current_level().items[y, x]:
                if not item.is_possible_container():
                    mask[y, x] = False

        if not mask.any():
            yield False
        yield True

        nonzero_y, nonzero_x = (mask & (dis == dis[mask].min())).nonzero()
        i = self.agent.rng.randint(len(nonzero_y))
        target_y, target_x = nonzero_y[i], nonzero_x[i]

        with self.agent.env.debug_tiles(mask, color=(255, 0, 0, 128)):
            try:
                self.agent.go_to(target_y, target_x, debug_tiles_args=dict(color=(255, 0, 255), is_path=True))
            except AgentPanic as error:
                self._defer_blocked_collection(error, 'container inspect')
                raise

    def _container_opening_tool(self, box):
        a = self.agent
        if not box.is_container() or not box.content.locked or box not in (self.items_below_me or []) or \
                box.shop_status != Item.NOT_SHOP or not box.is_chest() or \
                a.character.prop.polymorph or a.character.prop.blind or a.character.prop.hallu or \
                a.get_visible_monsters() or a.blstats.hitpoints < max(15, a.blstats.max_hitpoints // 2):
            return None
        if any(a._observation['misc']) or int(a._observation['blstats'][nh.NLE_BL_CONDITION]) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_LEV):
            return None
        main = self.items.main_hand
        if main is not None and main.status == Item.CURSED and getattr(main.objs[0], 'bi', False):
            return None
        boxes = [i for i in self.items_below_me if (i.is_container() or i.is_possible_container()) and i.is_chest()]
        if len(boxes) != 1 or self._here() in self.multi_container_squares:
            return None
        tool = next((i for i in self.items if i.is_unambiguous() and
                     i.object.name in ('skeleton key', 'lock pick', 'credit card') and
                     i.status != Item.CURSED and i.shop_status == Item.NOT_SHOP), None)
        if tool is not None:
            key = (self._here(), box.container_id or box.text, tool.glyphs[0])
            count, until = self.__dict__.get('_box_unlock_retries', {}).get(key, (0, -1))
            if count >= 3 and a.blstats.time < until:
                return None
        return tool

    def _unlock_known_container(self, box):
        tool = self._container_opening_tool(box)
        if tool is None:
            return False
        # lock.c:380-445 applies a key/pick/card at the player's floor square.
        # Never answer yes to locking an already open box; no forcing or kicking.
        key = (self._here(), box.container_id or box.text, tool.glyphs[0])
        retries = self.__dict__.setdefault('_box_unlock_retries', {})
        count, until = retries.get(key, (0, -1))
        if count >= 3 and self.agent.blstats.time < until:
            return False
        retries[key] = (count + 1 if self.agent.blstats.time < until else 1, self.agent.blstats.time + 300)
        history = len(self.agent._message_history)
        letter = self.items.get_letter(tool)
        already_open = False
        def gen():
            nonlocal already_open
            if 'What do you want to use or apply?' in self.agent.single_message or 'What do you want to apply?' in self.agent.single_message:
                yield letter
            if 'direction' in self.agent.single_message:
                yield '.'
            message = self.agent.single_message.lower()
            if '; unlock it?' in message or '; pick its lock?' in message:
                yield 'y'
            elif '; lock it?' in message:
                already_open = True
                yield 'n'
            elif '; fix ' in message:
                yield 'n'
        with self.agent.atom_operation():
            self.agent.step(A.Command.APPLY, gen())
        messages = ' '.join(self.agent._message_history[history:] + [self.agent.message or ''])
        if check_if_triggered_container_trap(messages):
            raise AgentPanic('triggered trap while unlocking container')
        success = already_open or any(text in messages for text in ('succeed in unlocking the box', 'succeed in unlocking the chest',
                                                   'succeed in picking the lock'))
        self.agent.log(f'CONTAINER unlock verified={success}: {box.text!r} with {tool.text!r}: {messages[-160:]!r}')
        if not success:
            return False
        box.content.reset()
        return True

    def _rebind_unlocked_floor_container(self, box, origin):
        """Reobserve the same single public floor box after APPLY invalidates it.

        lock.c:380-445; pickup.c:2534-2538: unlocking and looting are
        separate commands. A positional container_id is not physical identity.
        """
        if self._here() != origin:
            return None
        self.get_items_below_me()
        if self._here() != origin:
            return None
        candidates = [i for i in self.items_below_me or []
                      if i.is_container() or i.is_possible_container()]
        if len(candidates) != 1:
            return None
        fresh = candidates[0]
        # The successful unlock may change the displayed lock adjective.
        public_text = lambda i: re.sub(r'^(?:a|an) ', '', re.sub(r'\b(?:un)?locked ', '', i.text))
        if (fresh.container_id != box.container_id or public_text(fresh) != public_text(box)
                or set(fresh.glyphs) != set(box.glyphs)
                or {o.name for o in fresh.objs} != {o.name for o in box.objs}):
            return None
        return fresh

    @utils.debug_log('inventory.check_containers')
    @Strategy.wrap
    def check_containers(self):
        # a welded two-hander (a cursed dwarvish mattock the dive dug with) leaves no free hand for
        # #untrap or #loot: 450 'Your hands seem to be too busy' panics in the s10-s13 runs
        main = self.items.main_hand
        if main is not None and main.status == Item.CURSED and getattr(main.objs[0], 'bi', False):
            yield False
        if self._here() in self.multi_container_squares:
            yield False
        bl = self.agent.blstats
        hurt = bl.hitpoints < max(15, bl.max_hitpoints // 2)

        def needs_inspection(item):
            locked = item.is_container() and item.content.locked
            if not (item.is_possible_container() or
                    (locked and self._container_opening_tool(item) is not None)):
                return False
            # Preserve the existing low-HP bag-of-tricks refusal.
            return not (hurt and any(o.name == 'bag of tricks' for o in item.objs))

        if not any(needs_inspection(item) for item in self.items_below_me):
            yield False
            return
        yield True
        # A movement message can describe a pile that is no longer at the
        # final player position. LOOK binds the floor to this square before
        # #untrap/#loot (invent.c:3369-3377; trap.c:4411-4420,4509-4516).
        # Keep BLIND_NO_LOOK/petrification and position-change guards intact.
        self.get_items_below_me()
        self.agent.log('CONTAINER floor inspection refreshed: '
                       f'{sum(needs_inspection(item) for item in self.items_below_me)} candidate(s)')
        for item in list(self.agent.inventory.items_below_me):
            # checking one container re-reads the pile: a later item of the old list is stale (25 asserts in disc12)
            if item not in self.agent.inventory.items_below_me:
                continue
            locked = item.is_container() and item.content.locked
            if needs_inspection(item):
                if item.is_chest() and not (item.is_unambiguous() and item.object.name == 'ice box'):
                    fail_msg = self.agent.untrap_container_below_me()
                    if fail_msg is not None and check_if_triggered_container_trap(fail_msg):
                        raise AgentPanic('triggered trap while looting')
                    if item not in self.agent.inventory.items_below_me:
                        continue
                if locked:
                    origin = self._here()
                    if not self._unlock_known_container(item):
                        continue
                    item = self._rebind_unlocked_floor_container(item, origin)
                    if item is None:
                        continue
                self.check_container_content(item)
                # The first inspection can discover the lock. Reuse the same
                # trap-checked floor box, then read actual contents only on success.
                if item.content is not None and item.content.locked:
                    origin = self._here()
                    if self._unlock_known_container(item):
                        item = self._rebind_unlocked_floor_container(item, origin)
                        if item is not None:
                            self.check_container_content(item)

    # jf: buying food. AutoAscend never shopped, but a hunger prayer costs the prayer an HP emergency needs
    # (33 of 37 tour deaths came under 1000 turns after the last prayer; 14 of them fainting) and fails
    # 1.5-2.6% of the time. The tour reaches Minetown with ~240 gold (median): 3-4 food rations.
    # Keep the purchase safety whitelist, but derive nominal full-unit nutrition
    # from objects.c:756-782 via NLE's object table, not a second handwritten table.
    BUY_FOOD_NUTRITION = {name: O.from_name(name).nutrition for name in (
        'food ration', 'cram ration', 'lembas wafer', 'K-ration', 'C-ration',
        'pancake', 'candy bar', 'cream pie', 'fortune cookie', 'apple', 'orange',
        'pear', 'melon', 'banana', 'carrot', 'slime mold', 'kelp frond')}

    def carried_nutrition(self):
        # The purchase whitelist must not erase carried corpse nutrition:
        # monst.c:1297-1300 gives a lichen 200, although its object type is corpse.
        return self.agent.carried_food_nutrition()

    def _food_shop_busy(self):
        """Public threats to a non-melee food purchase or tool-stash sequence.

        Port the existing meal-equipment floating-eye boundary. NetHack3.6.7
        monst.c:308-313 gives the eye only AT_NONE passive paralysis; looking,
        walking around it, paying and picking up food do not melee it. Keep
        every other hostile conservative, including unknown/hallucinated foes.
        """
        a = self.agent
        monsters = a.get_visible_monsters()
        if not jf_config.BUY_FOOD_PEACEFUL_OK:
            return bool(monsters)
        b = a.blstats
        for m in monsters:
            if (max(abs(m[1] - b.y), abs(m[2] - b.x)) > 6
                    or a.monster_tracker.peaceful_monster_mask[m[1], m[2]]):
                continue
            if (jf_config.FOOD_SHOP_PASSIVE_EYE is True
                    and not a.character.prop.hallu and not a.character.prop.blind
                    and m[3].mname == 'floating eye'):
                continue
            return True
        return False

    def _calm_underfoot_food(self, *, _index=None):
        """Public, stationary collection; no eating or navigation authority."""
        if _index is None and not legacy_allowed(self.agent,'collect_calm_underfoot_food'):
            return None
        a, b = self.agent, self.agent.blstats
        if (jf_config.CALM_FOOD_PICKUP is not True or a.in_atom_operation
                or getattr(a, '_haiku_item_transaction', False)
                or any(a.last_observation['misc']) or not self.items._inventory_valid
                or self.items_below_me is None or self.letters_below_me is None
                or a.character.prop.polymorph or a.character.prop.blind or a.character.prop.hallu
                or b.hunger_state >= Hunger.FAINTING or b.carrying_capacity != 0
                or int(a.last_observation['blstats'][nh.NLE_BL_CONDITION]) & nh.BL_MASK_LEV
                or self.items.free_slots() <= 0 or (_index is None and self.carried_nutrition() > 0)
                or a.current_level().shop[b.y, b.x]
                or self.unreachable_items_until.get(self._here(), -1) > b.time):
            return None
        from ..command_protocol import at_command_boundary
        if not at_command_boundary(a):
            return None  # Includes unflagged look/travel cursors.
        # Only positively known passive eyes may remain nearby. Slow mimics,
        # lichens and unknown species are not made safe by low movement speed.
        if any(max(abs(m[1]-b.y), abs(m[2]-b.x)) <= 6
               and not a.monster_tracker.peaceful_monster_mask[m[1], m[2]]
               and m[3].mname != 'floating eye' for m in a.get_visible_monsters()):
            return None
        from .hunger import STAPLES
        meals = STAPLES | {'tripe ration'}
        candidates = [i for index,i in enumerate(self.items_below_me)
                      if (_index is None or index==_index) and i.category == nh.FOOD_CLASS and i.is_unambiguous()
                      and i.object.name in meals and i.status != Item.CURSED
                      and i.shop_status == Item.NOT_SHOP and 'rotten' not in i.text
                      and not self.dropped_here(i)
                      and self.items.total_weight + i.unit_weight() <= a.character.carrying_capacity]
        if not candidates:
            return None
        item = max(candidates, key=lambda i: i.nutrition_per_weight())
        token = (self._here(), item.text, item.count, int(b.hunger_state),
                 tuple((i.text, i.count) for i in self.items))
        if token in self.__dict__.get('_calm_food_attempts', set()):
            return None
        return item, token

    @Strategy.wrap
    def collect_calm_underfoot_food(self, *, _index=None):
        proposal = self._calm_underfoot_food(_index=_index)
        if proposal is None:
            yield False
        yield True
        if self._calm_underfoot_food(_index=_index) != proposal:
            return
        item, token = proposal
        self.__dict__.setdefault('_calm_food_attempts', set()).add(token)
        self.agent.log(f'FOOD collect underfoot before discretionary activity: {item.text!r}')
        # pickup.c:505-506,575-583: bind a single unit, never transiently lift
        # a large stack. The ordinary collector still owns general pack policy.
        previous=getattr(self.agent,'_haiku_item_transaction',False)
        self.agent._haiku_item_transaction=True
        try:self.pickup([item], [1])
        finally:self.agent._haiku_item_transaction=previous

    def _food_shop_preparation_meal(self):
        """One owned, known-safe meal before an already selected purchase.

        shk.c:3398-3407 scales food prices with observable hunger. Never assume
        the result/discount: eat through the normal executor, refresh public
        stock, and let the next shopping pass re-evaluate the actual offer.
        """
        a = self.agent
        b = a.blstats
        if (jf_config.FOOD_SHOP_PREPARE_MEAL is not True
                or not Hunger.HUNGRY <= b.hunger_state < Hunger.FAINTING
                or a.in_atom_operation or any(a.last_observation['misc'])
                or a.character.prop.polymorph or a.character.prop.blind or a.character.prop.hallu
                or not a.current_level().shop_interior[b.y, b.x]
                or any(i.shop_status == Item.UNPAID for i in self.items)
                or self._food_shop_busy()):
            return None
        # No corpses, tins, unidentified foods, bag retrieval or risky BUC tests.
        meals = ('food ration', 'cram ration', 'lembas wafer', 'K-ration', 'C-ration')
        for item in self.items:
            if (item.category != nh.FOOD_CLASS or not item.is_unambiguous()
                    or item.object.name not in meals or item.status not in (Item.UNCURSED, Item.BLESSED)
                    or item.shop_status != Item.NOT_SHOP or 'rotten' in item.text):
                continue
            token = (a.current_level().key(), self.items.get_letter(item), item.text,
                     int(b.hunger_state))
            if token not in self.__dict__.get('_food_shop_meal_attempts', set()):
                return item, token
        return None

    def _look_at_shop_food(self, y, x):
        agent = self.agent
        level = agent.current_level()
        inspected = False
        try:
            # pager.c:224-252: adjacent far-look sees the top object's
            # appearance and can quote its price without stepping onto it.
            # Reuse the existing same-glyph/type/count quote binding; an
            # unavailable or ambiguous quote keeps the arrival fallback.
            if not agent.character.prop.blind and not agent.character.prop.hallu:
                glyph = int(agent.glyphs[y, x])
                key = (level.key(), int(y), int(x), glyph,
                       int(agent.blstats.hunger_state), int(agent.blstats.charisma))
                if self._refresh_food_quote((y, x, glyph, key)):
                    level.__dict__.setdefault('shop_food_looked', set()).add((y, x))
                    agent.log(f'SHOP food price inspected remotely at {(y, x)}')
                    inspected = True
                    return True
            agent.go_to(y, x)
            if agent.current_level() is not level or (agent.blstats.y, agent.blstats.x) != (y, x):
                return False
            self.get_items_below_me()
            level.__dict__.setdefault('shop_food_looked', set()).add((y, x))
            agent.log(f'SHOP food price inspected at {(y, x)} after arrival')
            inspected = True
            return True
        except (AgentPanic, AssertionError):
            agent.log(f'SHOP food inspection interrupted at {(y, x)}: remains available to retry')
            return False
        finally:
            if not inspected:
                level.__dict__.setdefault('shop_food_retry_after', {})[(y, x)] = agent.blstats.time + 50

    def _food_quote_refresh_target(self, dis):
        """A nearby unaffordable quote may predate our current hunger/Charisma.

        shk.c:3390-3408 multiplies food prices by the current hunger band.
        Select only here; eligibility checks must not send native UI commands.
        """
        a = self.agent
        bl = a.blstats
        level = a.current_level()
        if a.character.prop.blind or a.character.prop.hallu or not level.shop_interior[bl.y, bl.x]:
            return None
        attempts = self.__dict__.get('_food_quote_refreshes', {})
        for y, x in a.neighbors(bl.y, bl.x, shuffle=False):
            if dis[y, x] < 0 or not level.shop_interior[y, x]:
                continue
            glyph = int(a.glyphs[y, x])
            items = [i for i in (level.items[y, x] or [])
                     if i.category == nh.FOOD_CLASS and i.glyphs and glyph in i.glyphs]
            if len(items) != 1:
                continue  # far-look exposes the top item, not an entire pile
            item = items[0]
            if (item.shop_status != Item.FOR_SALE or not item.is_unambiguous()
                    or item.object.name not in self.BUY_FOOD_NUTRITION or not item.price
                    or item.price / max(1, item.count or 1) <= bl.gold):
                continue
            key = (level.key(), int(y), int(x), glyph, int(bl.hunger_state), int(bl.charisma))
            if attempts.get(key, -1000) + 100 > bl.time:
                continue
            return int(y), int(x), glyph, key
        return None

    def _refresh_food_quote(self, target):
        """Use an actual adjacent public quote; never estimate a discount."""
        a = self.agent
        level = a.current_level()
        y, x, glyph, key = target
        self.__dict__.setdefault('_food_quote_refreshes', {})[key] = int(a.blstats.time)
        # pager.c:224-235 and shk.c:2008-2013 allow a same-shop adjacent quote.
        text = self.item_manager.shop_quote_text(a.farlook(y, x))
        if text is None or a.current_level() is not level or int(a.glyphs[y, x]) != glyph:
            return False
        try:
            quoted = self.item_manager.get_item_from_text(text, glyph=glyph, position=(y, x))
        except (TruncatedItemText, ValueError):
            return False
        items = [i for i in (level.items[y, x] or [])
                 if i.category == nh.FOOD_CLASS and i.glyphs and glyph in i.glyphs]
        if (len(items) != 1 or not quoted.is_unambiguous() or quoted.shop_status != Item.FOR_SALE
                or not quoted.price or not items[0].is_unambiguous()
                or quoted.object.name != items[0].object.name or quoted.count != items[0].count):
            return False
        item = items[0]
        old_price = item.price
        item.price, item.text = quoted.price, quoted.text
        a.log(f'SHOP food quote refreshed at {(y, x)}: {old_price}->{item.price} '
              f'hunger={int(a.blstats.hunger_state)}; {text!r}')
        return True

    def _food_for_sale(self, dis, *, _all=False):
        level = self.agent.current_level()
        gold = self.agent.blstats.gold
        def deferred(y, x):
            # Apply route backoff before ranking. Otherwise the best-priced
            # blocked offer suppresses every reachable alternative in buy_food.
            key = (level.dungeon_number, level.level_number, int(y), int(x))
            return (jf_config.BUY_FOOD_GIVEUP
                    and self._buy_food_blocked.get(key, (0, -1))[1] > self.agent.blstats.time)
        best = None
        offers = []
        for y, x in zip(*(level.shop_interior & (level.item_count > 0)).nonzero()):
            if dis[y, x] == -1 or deferred(y, x):
                continue
            for item in level.items[y, x]:
                if item.shop_status != Item.FOR_SALE or not item.is_unambiguous():
                    continue
                nutrition = self.BUY_FOOD_NUTRITION.get(item.object.name)
                # (2026-09-30) the shown price is for the whole stack ('2 food rations (for sale, 120 zorkmids)'); we
                # buy one, so compare the unit price with our gold
                unit = item.price / max(1, item.count or 1) if item.price else None
                if nutrition is None or not unit or unit > gold:
                    continue
                score = nutrition / unit - dis[y, x] / 1000
                offers.append((score,int(y),int(x),item.object.name,unit))
                if best is None or score > best[0]:
                    best = (score, int(y), int(x), item.object.name, unit)
        # A far-look describes the visible top item, not the complete pile.
        # Keep these offers separate from level.items, which is an underfoot
        # pile cache (pager.c:224-235; shk.c:2008-2016).
        bl = self.agent.blstats
        for (key, y, x), offer in self.__dict__.get('_shop_food_offers', {}).items():
            if (key != level.key() or dis[y, x] < 0 or not level.shop_interior[y, x]
                    or deferred(y, x)
                    or int(self.agent.glyphs[y, x]) != offer['glyph']
                    or offer['context'] != (int(bl.hunger_state), int(bl.charisma))
                    or not 0 <= int(bl.time) - offer['t'] < 100):
                continue
            item = offer['item']
            unit = item.price / max(1, item.count or 1)
            if unit > gold:
                continue
            score = self.BUY_FOOD_NUTRITION[item.object.name] / unit - dis[y, x] / 1000
            offers.append((score,int(y),int(x),item.object.name,unit))
            if best is None or score > best[0]:
                best = (score, int(y), int(x), item.object.name, unit)
        return list(dict.fromkeys(offers)) if _all else best

    def _food_shop_survey_target(self, dis, purchase):
        """Inspect a visible better meal before spending a limited food budget.

        pager.c:224-252 withholds prices for unexamined distant stock. Reuse
        the existing bounded shop inspection executor, not a guessed price.
        """
        a, level = self.agent, self.agent.current_level()
        if (jf_config.FOOD_SHOP_PREPARE_MEAL is not True or purchase is None
                or self.carried_nutrition() >= 1500 or a.blstats.gold < 20
                or a.character.prop.blind or a.character.prop.hallu
                or not level.shop[a.blstats.y, a.blstats.x]):
            return None
        current_nutrition = self.BUY_FOOD_NUTRITION.get(purchase[3], 0)
        looked = level.__dict__.get('shop_food_looked', set())
        if len(looked) >= 30:
            return None
        meals = ('food ration', 'cram ration', 'lembas wafer', 'K-ration', 'C-ration')
        candidates = []
        for y, x in zip(*level.shop_interior.nonzero()):
            glyph = int(a.glyphs[y, x])
            if (glyph not in G.NORMAL_OBJECTS or dis[y, x] < 0
                    or max(abs(y-a.blstats.y), abs(x-a.blstats.x)) > 6
                    or int(level.shop_type[y, x]) not in self._FOOD_SHOPS
                    or (y, x) in looked
                    or level.__dict__.get('shop_food_retry_after', {}).get((y, x), -1) > a.blstats.time):
                continue
            name = nh.OBJ_NAME(nh.objclass(nh.glyph_to_obj(glyph)))
            if name not in meals or self.BUY_FOOD_NUTRITION[name] <= current_nutrition:
                continue
            offer = self.__dict__.get('_shop_food_offers', {}).get((level.key(), int(y), int(x)))
            if (offer is not None and offer['glyph'] == glyph
                    and offer['context'] == (int(a.blstats.hunger_state), int(a.blstats.charisma))
                    and 0 <= int(a.blstats.time)-offer['t'] < 100):
                continue  # A current actual quote already participates in ranking.
            if any(i.price and i.glyphs and glyph in i.glyphs for i in (level.items[y, x] or [])):
                continue
            candidates.append((int(dis[y, x]), int(y), int(x)))
        return min(candidates)[1:] if candidates else None

    def _unvisited_shop_food_target(self, dis):
        """Select public food to quote before spending the shopping budget."""
        a = self.agent
        bl, level = a.blstats, a.current_level()
        planning = jf_config.FOOD_SHOP_PREPARE_MEAL is True
        # Public price lookup is safe from the known entrance/checkout strip;
        # requiring interior membership spends the budget before looking.
        origin = level.shop if planning else level.shop_interior
        if (a.character.prop.blind or a.character.prop.hallu
                or not origin[bl.y, bl.x]):
            return None
        attempts = self.__dict__.get('_shop_food_offer_attempts', {})
        if planning:
            # Same-shop public far-look quotes also work beyond adjacency
            # (pager.c:224-252). Inspect the local visible stock before spending
            # the budget on a worse offer; repeat after a hunger-price change.
            candidates = sorted((int(dis[y, x]), int(y), int(x))
                                for y, x in zip(*level.shop_interior.nonzero())
                                if dis[y, x] >= 0 and max(abs(y-bl.y), abs(x-bl.x)) <= 6)
            positions = [(y, x) for _, y, x in candidates]
        else:
            positions = a.neighbors(bl.y, bl.x, shuffle=False)
        for y, x in positions:
            glyph = int(a.glyphs[y, x])
            if (glyph not in G.NORMAL_OBJECTS or dis[y, x] < 0
                    or not level.shop_interior[y, x]
                    or int(level.shop_type[y, x]) not in self._FOOD_SHOPS
                    or ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class) != nh.FOOD_CLASS):
                continue
            if not planning and any(i.glyphs and glyph in i.glyphs and i.price
                   for i in (level.items[y, x] or [])):
                continue
            key = (level.key(), int(y), int(x), glyph,
                   int(bl.hunger_state), int(bl.charisma))
            if attempts.get(key, -1000) + 100 > bl.time:
                continue
            return int(y), int(x), glyph, key
        return None

    def _inspect_shop_food_offer(self, target):
        """Bind a public top-item quote; never walk or fill the pile cache."""
        a, level = self.agent, self.agent.current_level()
        y, x, glyph, key = target
        planning = jf_config.FOOD_SHOP_PREPARE_MEAL is True
        radius = 6 if planning else 1
        origin = level.shop if planning else level.shop_interior
        if (level.key() != key[0] or max(abs(y - a.blstats.y), abs(x - a.blstats.x)) > radius
                or a.character.prop.blind or a.character.prop.hallu
                or not origin[a.blstats.y, a.blstats.x]
                or not level.shop_interior[y, x] or int(a.glyphs[y, x]) != glyph):
            return False
        self.__dict__.setdefault('_shop_food_offer_attempts', {})[key] = int(a.blstats.time)
        quote = self.item_manager.shop_quote_text(a.farlook(y, x))
        if (quote is None or a.current_level() is not level
                or int(a.glyphs[y, x]) != glyph):
            return False
        try:
            item = self.item_manager.get_item_from_text(quote, glyph=glyph, position=(y, x))
        except (TruncatedItemText, ValueError):
            return False
        if (not item.is_unambiguous() or glyph not in item.glyphs or item.shop_status != Item.FOR_SALE
                or item.object.name not in self.BUY_FOOD_NUTRITION or not item.price):
            return False
        context = (int(a.blstats.hunger_state), int(a.blstats.charisma))
        if context != key[-2:]:
            return False
        self.__dict__.setdefault('_shop_food_offers', {})[(level.key(), y, x)] = dict(
            item=item, glyph=glyph, context=context, t=int(a.blstats.time))
        a.log(f'SHOP food offer inspected remotely at {(y, x)}: {quote!r}; pile remains uninspected')
        return True

    def pay_or_drop_unpaid(self, max_total=None):
        """Never walk off with unpaid goods: pay (one item on the bill: '... for N zorkmids.  Pay? [yn]',
        answered 'y'), and drop whatever is still unpaid (not enough gold)."""
        if max_total is not None and (type(max_total) is not int or max_total <= 0):
            raise ValueError('payment ceiling must be a positive integer')
        if self.agent.blstats.time < getattr(self, '_unpaid_stuck_until', -1):
            return   # nothing we can do about it for now (don't spin: 9541 retries in disc18)
        debt = jf_config.SHOP_RULES and getattr(self.agent, '_shop_debt', False)
        if not debt and not any(i.shop_status == Item.UNPAID for i in flatten_items(self.items)):
            return

        def answers():
            remaining = max_total
            # (ours) shk.c dopay(): with more than one bill entry (e.g. something used up) it first asks
            # 'Itemized billing? [ynq]' -- unanswered, the pay failed and the bot dropped the item again (425 times
            # in one clean72 game with 121 gold for a 60 zm ration). 'n' pays the whole bill at once.
            for _ in range(8):
                msg = self.agent.single_message or ''
                if remaining is not None:
                    if not self.agent._observation['misc'][0]:
                        return  # Never answer stale wrapped text at command input.
                    # A long food description can wrap the price/Pay query.
                    msg = ' '.join(bytes(row).decode('latin-1').rstrip()
                                   for row in self.agent._observation['tty_chars'][:4])
                    if '--More--' in msg:
                        yield A.MiscAction.MORE
                        continue
                if 'Itemized billing?' in msg:
                    yield 'n'
                elif 'Pay?' in msg or 'pay?' in msg:
                    if remaining is None:
                        yield 'y'
                    else:
                        # shk.c:1623: bind the current public bill, not an
                        # earlier food quote whose hunger price can change.
                        amount = re.search(r'\bfor (\d+) (?:zorkmids?|gold pieces?)\b', msg)
                        if amount and int(amount[1]) <= remaining:
                            remaining -= int(amount[1])
                            yield 'y'
                        else:
                            yield 'n'
                else:
                    return
        self.agent.step(A.Command.PAY, answers())
        # Explicit native ownership refresh also works inside an atomic purchase.
        # Otherwise a paid item can remain cached as UNPAID and be dropped back.
        self.items.update(force=True)
        unpaid = [i for i in flatten_items(self.items) if i.shop_status == Item.UNPAID]
        if debt and ("don't have enough gold" in (self.agent.message or '') or
                     "don't seem to have enough" in (self.agent.message or '')):
            self.agent.log(f'SHOP cannot pay the debt: {(self.agent.message or "")[:90]!r}')
            if jf_config.PRE_SOKO_STALL_AND_LYCAN_V1 and not unpaid:
                # Consumed-merchandise debt with no unpaid items left to drop: sell 1 non-essential owned
                # item in the shop (shk.c credits our bill), or back off 300t to stop infinite PAY loops (s975200180).
                lv_ = self.agent.current_level()
                in_shop = bool(lv_.shop_interior[self.agent.blstats.y, self.agent.blstats.x])
                keep_names = frozenset(('bag of holding', 'amulet of reflection', 'pick-axe', 'dwarvish mattock',
                                        'unicorn horn', 'luckstone', 'lizard corpse'))
                sellable = [
                    i for i in flatten_items(self.items)
                    if not i.equipped and i.shop_status == Item.NOT_SHOP and i.objs
                    and i.category in (nh.RING_CLASS, nh.GEM_CLASS, nh.SCROLL_CLASS, nh.WAND_CLASS,
                                       nh.POTION_CLASS, nh.ARMOR_CLASS, nh.TOOL_CLASS, nh.WEAPON_CLASS)
                    and not any(o.name in keep_names for o in i.objs)
                    and 'Excalibur' not in (i.text or '') and 'Mjollnir' not in (i.text or '')
                ] if in_shop else []
                if sellable:
                    self.agent.log(f'SHOP selling {sellable[0].text!r} to pay consumed-item debt')
                    try:
                        self.drop([sellable[0]], smart=False)
                        return
                    except (AgentPanic, AssertionError):
                        pass
                self._unpaid_stuck_until = self.agent.blstats.time + 300
                return
        if unpaid:
            self.agent.log(f'SHOP could not pay for {[i.text for i in unpaid]}: dropping')
            worn = [i for i in unpaid if i.equipped and i.is_armor()]
            if jf_config.SHOP_RULES and worn:
                # worn unpaid armour can't be dropped: take it off first (one per call; the next call drops it)
                try:
                    self.takeoff(worn[0])
                except (AgentPanic, AssertionError) as e:   # cursed, or a suit under a cloak
                    self.agent.log(f'SHOP cannot take off {worn[0].text!r}: {str(e)[:60]}')
                    self._unpaid_stuck_until = self.agent.blstats.time + 300
                return
            self.drop(unpaid)

    def item_id_shop_quote_context(self):
        """Public factors that can change these non-food shop quotes."""
        a=self.agent;items=self.items;helm=items.helm
        return {'charisma':int(a.blstats.charisma),
                'low_tourist':bool(a.character.role==Character.TOURIST and a.blstats.experience_level<15),
                'exposed_shirt':bool(items.shirt is not None and items.suit is None and items.cloak is None),
                'helm_types':sorted(o.name for o in helm.objs) if helm is not None else []}

    def item_id_shop_quote_candidates(self):
        """Public adjacent quote capabilities; no native commands or travel."""
        a = self.agent
        level = a.current_level()
        bl = a.blstats
        if os.environ.get('JF_PACK_FOOD_TRACE')=='1' and level.shop.any():
            import json
            from autoascend.exploration_trace import capture_shop_quote_guard
            a.log('SHOP_QUOTE guard '+json.dumps(capture_shop_quote_guard(a),sort_keys=True))
        if (a.character.prop.blind or a.character.prop.hallu or
                not level.shop_interior[bl.y, bl.x] or
                (a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask).any()):
            return []
        tried = self.__dict__.setdefault('_shop_quote_attempts', {})
        candidates = []
        refresh = None
        if jf_config.ITEM_ID_KNOWN_ID_QUOTE_REFRESH is True:
            refresh = self._identify_local_stock_offer(for_quote_refresh=True)
        for y, x in a.neighbors(bl.y, bl.x, shuffle=False):
            glyph = int(a.glyphs[y, x])
            if glyph not in G.NORMAL_OBJECTS or not level.shop_interior[y, x]:
                continue
            category = ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)
            if category not in (nh.SCROLL_CLASS, nh.POTION_CLASS, nh.RING_CLASS,
                                nh.WAND_CLASS):
                continue
            price_refresh = refresh is not None and refresh[1:] == (int(y), int(x), glyph)
            if len(self.item_manager.possible_objects_from_glyph(glyph)) <= 1 and not price_refresh:
                continue
            cached = self.__dict__.get('_shop_quotes', {}).get((level.key(), int(y), int(x)))
            if (cached is not None and cached['glyph'] == glyph
                    and cached.get('context') == self.item_id_shop_quote_context()
                    and not price_refresh):
                continue  # Shared evidence: neither automatic bot nor paid planner re-quotes unchanged knowledge.
            key = (level.key(), int(y), int(x), glyph, int(bl.charisma))
            unavailable=self.__dict__.get('_shop_quote_unavailable', {}).get(key)
            if (unavailable is not None and unavailable['context']==self.item_id_shop_quote_context()
                    and unavailable['until']>bl.time):
                continue
            if tried.get(key, -1000) + 100 > bl.time:
                continue
            candidates.append((category != nh.SCROLL_CLASS, int(y), int(x), glyph, key))
        return candidates

    def item_id_quote_shop(self, y, x, glyph):
        """Reuse native far-look and existing price inference for one bound tile."""
        candidates = [c for c in self.item_id_shop_quote_candidates()
                      if c[1:4] == (y, x, glyph)]
        if not candidates:
            return False
        a = self.agent; level = a.current_level(); bl = a.blstats
        _, y, x, glyph, key = candidates[0]
        self.__dict__.setdefault('_shop_quote_attempts', {})[key] = int(bl.time)
        before = sorted(o.name for o in self.item_manager.possible_objects_from_glyph(glyph))
        text = a.farlook(y, x)
        # Far-look prefixes a symbol/explanation and can repeat the message.
        # Accept only a complete native quoted object, not an inferred price.
        quote = self.item_manager.shop_quote_text(text)
        if quote is None:
            # A shop-interior glyph does not prove this particular object is for sale.
            # Do not repeatedly sell the same unavailable observation to the advisor.
            self.__dict__.setdefault('_shop_quote_unavailable', {})[key] = dict(
                glyph=glyph, position_yx=[y,x], turn=int(bl.time), until=int(bl.time)+1000,
                context=self.item_id_shop_quote_context(), reason='no_public_sale_price')
            a.log(f'SHOP remote price unavailable at {(y, x)}: {text[:120]!r}')
            return
        quoted = self.item_manager.get_item_from_text(quote, glyph=glyph, position=(y, x))
        self.item_manager._buy_price_identification((quoted,))
        after = sorted(o.name for o in self.item_manager.possible_objects_from_glyph(glyph))
        self.__dict__.setdefault('_shop_quotes', {})[(level.key(), y, x)] = dict(
            glyph=glyph, text=quote, turn=int(a.blstats.time), context=self.item_id_shop_quote_context())
        for item in self.items:
            if item.glyphs and glyph in item.glyphs:
                self.item_manager.update_possible_objects(item)
        a.log(f'SHOP remote price at {(y, x)}: {quote!r}; types {before} -> {after}')

        # A fresh purchase price is useful even when identity was already known.
        # NetHack3.6.7 shk.c:get_cost supplies public context-dependent prices.
        offer = (self._identify_local_stock_offer()
                 if jf_config.ITEM_ID_KNOWN_ID_QUOTE_REFRESH is True else None)
        return len(after) < len(before) or (offer is not None and offer[1:] == (y, x, glyph))

    @utils.debug_log('inventory.inspect_shop_prices')
    @Strategy.wrap
    @migrated('inspect_shop_prices')
    def inspect_shop_prices(self):
        econ_passive = None
        econ_passive_standalone = False
        if jf_config.ITEM_ECONOMY_MODE:
            from ..item_economy import (
                farlook_sweep_enabled,
                get_controller as _get_econ_ctrl,
                passive_farlook_enabled,
                passive_farlook_standalone,
            )
            if farlook_sweep_enabled(self.agent):
                econ = _get_econ_ctrl(self.agent)
                cands = econ.shop_quote_candidates() if econ is not None else []
                if not cands:
                    yield False
                    return
                yield True
                econ.quote_all_adjacent_shop_tiles()
                return
            if passive_farlook_enabled(self.agent):
                econ_passive = _get_econ_ctrl(self.agent)
                econ_passive_standalone = passive_farlook_standalone()
        candidates = self.item_id_shop_quote_candidates()
        has_passive = bool(econ_passive is not None and econ_passive.has_passive_shop_targets())
        if not candidates and not (econ_passive_standalone and has_passive):
            yield False
            return
        yield True
        if candidates:
            _, y, x, glyph, _ = min(candidates)
            self.item_id_quote_shop(y, x, glyph)
        if has_passive:
            econ_passive.passive_observe_adjacent_shop_tiles()

    def _identify_local_stock_offer(self, *, ignore_retry=None, for_quote_refresh=False):
        """One adjacent publicly known identify scroll, with a useful owned target.
        Reuse read.c:1482-1510 doctrine: even a cursed identify works when calm.
        No blind reads, unknown wares, routing to distant shops, or debt funding.
        """
        from .consultation import NUMERIC_RINGS
        a = self.agent
        bl = a.blstats
        level = a.current_level()
        if (not level.shop_interior[bl.y, bl.x] or
                (a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask).any() or
                int(a.last_observation["blstats"][nh.NLE_BL_CONDITION]) &
                (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU) or
                a.character.prop.blind or a.character.prop.hallu or
                a.character.prop.polymorph or bl.hunger_state >= Hunger.WEAK or
                bl.hitpoints < 0.9 * bl.max_hitpoints or getattr(a, '_shop_debt', False)):
            return None
        owned = list(flatten_items(self.items))
        if any(i.shop_status == Item.UNPAID for i in owned) or any(
                i.category == nh.SCROLL_CLASS and i.is_unambiguous() and
                i.object.name == 'identify' for i in owned):
            return None
        # BUC-only gaps are not a reason to buy; altars/category menus can help.
        targets = [i for i in self.items if i.category in
                   (nh.RING_CLASS, nh.AMULET_CLASS, nh.WAND_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS)
                   and i.shop_status == Item.NOT_SHOP and
                   (not i.is_unambiguous() or
                    (i.category == nh.WAND_CLASS and Item.parse_charge_counts(i.uses) is None) or
                    (i.category == nh.RING_CLASS and i.object.name in NUMERIC_RINGS and i.modifier is None))]
        if not targets:
            return None
        offers = []
        context = self.item_id_shop_quote_context()
        for (key, y, x), receipt in self.__dict__.get('_shop_quotes', {}).items():
            fresh = (0 <= bl.time-receipt['turn'] <= 100 and receipt.get('context') == context)
            if jf_config.ITEM_ID_KNOWN_ID_QUOTE_REFRESH is True:
                if for_quote_refresh == fresh:
                    continue

            if (key != level.key() or max(abs(y-bl.y), abs(x-bl.x)) > 1 or
                    (not for_quote_refresh and bl.time-receipt['turn'] > 100) or
                    (int(a.glyphs[y, x]) != receipt['glyph'] and not
                     ((y,x)==(bl.y,bl.x) and any(i.glyphs==[receipt['glyph']] for i in (self.items_below_me or [])))) or
                    not level.shop_interior[y, x] or
                    (ignore_retry != (key,y,x) and
                     self.__dict__.get('_identify_purchase_retry', {}).get((key,y,x), -1) > bl.time)):
                continue
            item = self.item_manager.get_item_from_text(receipt['text'], glyph=receipt['glyph'], position=(y,x))
            if (item.category != nh.SCROLL_CLASS or not item.is_unambiguous() or
                    item.object.name != 'identify' or item.price is None or item.count < 1 or
                    item.price % item.count):
                continue
            price = item.price // item.count
            if 0 < price <= 60:
                offers.append((price, y, x, receipt['glyph']))
        return min(offers) if offers else None

    def _identify_purchase_offer(self, *, ignore_retry=None):
        # Stock discovery is not purchase authority; keep the original actual
        # cash reserve gate for every ordinary/explicit purchase caller.
        offer = self._identify_local_stock_offer(ignore_retry=ignore_retry)
        return offer if offer is not None and self.agent.blstats.gold-offer[0] >= 60 else None

    @utils.debug_log('inventory.buy_identify')
    @Strategy.wrap
    @migrated('buy_identify')
    def buy_identify(self):
        yield from self._execute_identify_purchase().strategy()

    @Strategy.wrap
    def _execute_identify_purchase(self):
        # Native executor, also called by a freshly bound advisor purchase.
        # Autonomous admission stays in buy_identify above.
        offer = self._identify_purchase_offer()
        if offer is None:
            yield False
            return
        yield True
        a = self.agent
        level = a.current_level()
        price, y, x, glyph = offer
        self.__dict__.setdefault('_identify_purchase_retry', {})[(level.key(),y,x)] = int(a.blstats.time)+100
        if (a.blstats.y, a.blstats.x) != (y,x):
            a.go_to(y,x)
        if a.current_level() is not level or (a.blstats.y,a.blstats.x) != (y,x):
            return
        self.get_items_below_me()
        # Re-observe actual goods and price on arrival. Never trust a cached pile.
        stock = [i for i in self.items_below_me if i.shop_status == Item.FOR_SALE and
                 i.category == nh.SCROLL_CLASS and i.is_unambiguous() and
                 i.object.name == 'identify' and i.glyphs == [glyph]]
        # shk.c:2078-2126: formal discovery can remove the unknown-type
        # surcharge without a charisma/equipment change. Arrival is new public
        # evidence, not permission to spend at a different bound price.
        if (len(stock) == 1 and stock[0].count > 0 and stock[0].price is not None
                and stock[0].price > 0 and stock[0].price % stock[0].count == 0
                and stock[0].price != price * stock[0].count):
            item = stock[0]
            key = (level.key(), y, x)
            self.__dict__.setdefault('_shop_quotes', {})[key] = dict(
                glyph=glyph, text=item.text, turn=int(a.blstats.time),
                context=self.item_id_shop_quote_context())
            self.__dict__.get('_identify_purchase_retry', {}).pop(key, None)
            a.log(f'SHOP identify purchase repriced: {price} -> {item.price // item.count}; fresh decision required')
            return
        goods = [i for i in stock if i.price == price*i.count]
        if not goods or self._identify_purchase_offer(ignore_retry=(level.key(),y,x)) != offer:
            return
        from .consultation import inventory_snapshot, record_bot_receipt
        before_public = inventory_snapshot(a)
        gold = int(a.blstats.gold)
        a.log(f'SHOP identify purchase start: price {price}, gold {gold}, square {(y,x)}')
        # Complete ownership before another item consultation can act on it.
        with a.atom_operation():
            self.pickup(goods[0], 1)
            # Atomic command queues suppress automatic state refresh callbacks.
            self.items.update(force=True)
            self.pay_or_drop_unpaid()
            self.items.update(force=True)
        paid = [i for i in self.items if i.category == nh.SCROLL_CLASS and
                i.is_unambiguous() and i.object.name == 'identify' and i.shop_status == Item.NOT_SHOP]
        verified = bool(paid) and gold-int(a.blstats.gold) == price and not any(
            i.shop_status == Item.UNPAID for i in flatten_items(self.items))
        a.log(f'SHOP identify purchase verified={verified}: price {price}, gold {gold}->{a.blstats.gold}, owned {[i.text for i in paid]}')
        record_bot_receipt(a, 'shop identify purchase', before_public, a.message or '')

    # ---- Smart Gear-Up 2D (SHOP_GEAR_BUY_V1): pure-Python shop armor & survival consumable buying
    _SHOP_GEAR_SCROLLS = {
        'enchant armor': (250, 95.0, 99),
        'enchant weapon': (250, 90.0, 99),
        'remove curse': (200, 85.0, 2),
        'scare monster': (200, 80.0, 2),
        'earth': (300, 85.0, 2),
        'teleportation': (200, 75.0, 2),
    }
    _SHOP_GEAR_POTIONS = {
        'full healing': (450, 110.0, 99),
        'extra healing': (300, 95.0, 99),
        'healing': (180, 75.0, 3),
        'gain level': (450, 100.0, 99),
    }
    _SHOP_GEAR_WANDS = {
        'death': (800, 120.0, 99),
        'fire': (450, 90.0, 3),
        'cold': (450, 90.0, 3),
        'lightning': (450, 90.0, 3),
        'sleep': (450, 90.0, 3),
        'digging': (400, 85.0, 2),
        'teleportation': (400, 85.0, 2),
        'striking': (350, 75.0, 2),
    }
    _SHOP_GEAR_TOOLS = {
        'unicorn horn': (300, 100.0, 1),
        'magic lamp': (600, 115.0, 2),
        'bag of holding': (500, 105.0, 1),
    }

    def _shop_gear_weight_cap(self):
        bl = self.agent.blstats
        cap = max(0, min(1000, (int(bl.strength_percentage) + int(bl.constitution)) * 25 + 50) - 180)
        bound = getattr(self.agent, '_cap_bound', None)
        if bound is not None and bl.time < bound[1]:
            cap = min(cap, int(bound[0]))
        if bl.time < getattr(self.agent, '_squeeze_cap_until', -1):
            cap = min(cap, 550)
        return cap

    def _shop_gear_item_score(self, item, best_ac, budget, cap, owned_counts):
        """Return (score, max_price, reason) if `item` is a worthwhile public shop purchase, else None."""
        if not item.is_unambiguous() or item.status == Item.CURSED:
            return None
        if self.items.total_weight + item.unit_weight() > cap:
            return None
        name = item.object.name
        cat = item.category
        if item.is_armor():
            if item.count != 1:
                return None
            from .. import power as gear_power
            if jf_config.KEEP_MAGIC_BOOTS and gear_power.never_wear(item):
                return None
            slot = item.object.sub
            if self.agent.character.role == Character.MONK and slot == O.ARM_SUIT:
                return None
            main = self.items.main_hand
            if slot == O.ARM_SHIELD and main and getattr(main.objs[0], 'bi', False):
                return None
            if main and main.status == Item.CURSED:
                if slot == O.ARM_GLOVES or (slot in (O.ARM_SUIT, O.ARM_SHIRT) and getattr(main.objs[0], 'bi', False)):
                    return None
            if slot in (O.ARM_SUIT, O.ARM_SHIRT) and self.items.cloak and self.items.cloak.status == Item.CURSED:
                return None
            if slot == O.ARM_SHIRT and self.items.suit and self.items.suit.status == Item.CURSED:
                return None
            worn_slot = next((i for i in self.items if i.is_armor() and i.equipped and i.objs[0].sub == slot), None)
            if worn_slot is not None and worn_slot.status == Item.CURSED:
                return None
            risky = (os.environ.get('JF_ARMOR_RISK') == '1' and item.status == Item.UNKNOWN
                     and getattr(item.object, 'mgc', 1) == 0)
            if item.status == Item.UNKNOWN and not risky:
                return None
            if getattr(item.object, 'mgc', 0) and item.status not in (Item.UNCURSED, Item.BLESSED):
                return None
            eff_ac = item.get_ac() + (2 if risky else 0)
            cur_ac = best_ac[slot] if 0 <= slot < len(best_ac) else None
            hard_helm = (slot == O.ARM_HELM and O.IRON <= item.object.metal <= O.MITHRIL)
            worn_hard_helm = bool(worn_slot and all(o.sub == O.ARM_HELM and O.IRON <= o.metal <= O.MITHRIL for o in worn_slot.objs))
            base_cur = 0 if cur_ac is None else cur_ac
            ac_gain = base_cur - item.get_ac()
            if cur_ac is None:
                v2_empty = bool((jf_config.SHOP_GEAR_BUY_V2 or jf_config.MINETOWN_EARLY_PROG_V1) and ac_gain >= 1 and getattr(item.object, 'mgc', 1) == 0)
                if not (ac_gain >= 2 or (hard_helm and not worn_hard_helm) or (ac_gain >= 1 and not risky) or v2_empty):
                    return None
            else:
                if eff_ac >= cur_ac and not (hard_helm and not worn_hard_helm and eff_ac <= cur_ac):
                    return None
            max_p = min(budget, 500 if ac_gain >= 3 else 250 if ac_gain >= 2 else (75 if cur_ac is None and risky else 100))
            return (100.0 + 30.0 * max(1, ac_gain), max_p, f'armor({name},ac_gain={ac_gain})')
        if cat == nh.SCROLL_CLASS and name in self._SHOP_GEAR_SCROLLS:
            max_p, sc, lim = self._SHOP_GEAR_SCROLLS[name]
            if owned_counts.get((cat, name), 0) < lim:
                return (sc, min(budget, max_p), f'scroll({name})')
        elif cat == nh.POTION_CLASS and name in self._SHOP_GEAR_POTIONS:
            max_p, sc, lim = self._SHOP_GEAR_POTIONS[name]
            if owned_counts.get((cat, name), 0) < lim:
                return (sc, min(budget, max_p), f'potion({name})')
        elif cat == nh.WAND_CLASS and name in self._SHOP_GEAR_WANDS:
            if ':0)' in (item.text or ''):
                return None
            max_p, sc, lim = self._SHOP_GEAR_WANDS[name]
            if owned_counts.get((cat, name), 0) < lim:
                return (sc, min(budget, max_p), f'wand({name})')
        elif cat == nh.TOOL_CLASS and name in self._SHOP_GEAR_TOOLS:
            max_p, sc, lim = self._SHOP_GEAR_TOOLS[name]
            if owned_counts.get((cat, name), 0) < lim:
                return (sc, min(budget, max_p), f'tool({name})')
        elif jf_config.MINETOWN_EARLY_PROG_V1 and cat == nh.TOOL_CLASS and name in ('oil lamp', 'brass lantern'):
            from ..mines_progression import is_lamp_item
            has_any_lamp = any(is_lamp_item(i) and i.shop_status == Item.NOT_SHOP and i.status != Item.CURSED
                               for i in flatten_items(self.items))
            if not has_any_lamp:
                return (80.0, min(budget, 50), f'tool({name})')
        return None

    def _shop_gear_owned_counts(self):
        counts = {}
        for it in flatten_items(self.items):
            if it.shop_status == Item.NOT_SHOP and it.is_unambiguous():
                k = (it.category, it.object.name)
                counts[k] = counts.get(k, 0) + max(1, int(it.count or 1))
        return counts

    def _shop_gear_safe(self):
        agent = self.agent
        bl = agent.blstats
        level = agent.current_level()
        _mp_act = bool(jf_config.MINETOWN_EARLY_PROG_V1 and getattr(agent, 'global_logic', None) is not None and agent.global_logic._mines_prog_active())
        if (not (jf_config.SHOP_GEAR_BUY_V1 or jf_config.SHOP_GEAR_BUY_V2 or _mp_act) or bl.gold < 40
                or level.dungeon_number == Level.SOKOBAN
                or not level.shop_interior.any()
                or bl.hunger_state >= Hunger.WEAK
                or bl.hitpoints < 0.7 * bl.max_hitpoints
                or int(bl.carrying_capacity) != 0
                or self.items.free_slots() < 2
                or agent.in_atom_operation
                or agent.character.prop.blind or agent.character.prop.hallu or agent.character.prop.polymorph
                or (int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION])
                    & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_LEV))
                or (agent.character.teleportitis and not agent.character.teleport_control)
                or getattr(agent, '_shop_debt', False)
                or (agent._carries_digging_tool() and not _mp_act)
                or self._food_shop_busy()
                or any(i.shop_status == Item.UNPAID for i in flatten_items(self.items))):
            return False
        if self.__dict__.get('_buy_gear_count', {}).get(level.key(), 0) >= 8:
            return False
        return True

    @utils.debug_log('inventory.buy_shop_gear')
    @Strategy.wrap
    def buy_shop_gear(self):
        if jf_config.ITEM_ECONOMY_MODE:
            from ..item_economy import get_controller as _get_econ_ctrl, shop_buy_enabled
            if shop_buy_enabled(self.agent):
                econ = _get_econ_ctrl(self.agent)
                plan = econ.select_shop_purchase() if econ is not None else None
                if plan is not None:
                    yield True
                    econ.execute_shop_purchase(plan)
                    return
                # Under MINETOWN_EARLY_PROG_V1, fall through to Pass-2 inspection in Minetown shops
                # so Izchak's unpriced 'lamp' (oil vs magic lamp) & unpriced armor/tools get inspected!
                _gl_mp = getattr(self.agent, 'global_logic', None)
                _in_mt_shop = (
                    jf_config.MINETOWN_EARLY_PROG_V1
                    and _gl_mp is not None
                    and self.agent.current_level().key() == _gl_mp.minetown_level
                    and bool(self.agent.current_level().shop_interior[self.agent.blstats.y, self.agent.blstats.x])
                )
                if not _in_mt_shop:
                    yield False
                    return
        if not self._shop_gear_safe():
            yield False
            return
        agent = self.agent
        bl = agent.blstats
        level = agent.current_level()
        if jf_config.MINETOWN_EARLY_PROG_V1 and jf_config.SHOP_DROPDIG and agent._carries_digging_tool():
            if self._dig_stash is None:
                spot = self._dig_stash_spot()
                if spot is not None:
                    yield True
                    self._drop_dig_tools(*spot)
                    return
            yield False
            return
        if jf_config.MINETOWN_EARLY_PROG_V1:
            food_reserve = 0 if self.carried_nutrition() >= 450 else 35
        else:
            food_reserve = 0 if self.carried_nutrition() >= 1000 else 80
        budget = int(bl.gold) - food_reserve
        if budget < (20 if jf_config.MINETOWN_EARLY_PROG_V1 else 30):
            yield False
            return
        dis = agent.bfs()
        blocked = self.__dict__.setdefault('_buy_gear_blocked', {})
        _, best_ac = self.get_best_armorset(return_ac=True)
        cap = self._shop_gear_weight_cap()
        owned_counts = self._shop_gear_owned_counts()

        # Pass 1: known priced FOR_SALE gear in level.items
        best_buy = None
        for y, x in zip(*(level.shop_interior & (level.item_count > 0)).nonzero()):
            y, x = int(y), int(x)
            if dis[y, x] < 0 or blocked.get((*level.key(), y, x), (0, -1))[1] > bl.time:
                continue
            for item in (level.items[y, x] or ()):
                if item.shop_status != Item.FOR_SALE or not item.price:
                    continue
                unit = math.ceil(item.price / max(1, int(item.count or 1)))
                if unit <= 0 or unit > budget:
                    continue
                val = self._shop_gear_item_score(item, best_ac, budget, cap, owned_counts)
                if val is None:
                    continue
                base_score, max_p, reason = val
                if unit > max_p:
                    continue
                score = base_score - unit / 50.0 - float(dis[y, x]) / 20.0
                if best_buy is None or score > best_buy[0]:
                    best_buy = (score, y, x, item.object.name, item.category, unit, reason)

        # Pass 2: if no priced buy yet and budget >= 80 (35 under MINETOWN_EARLY_PROG_V1), inspect one visible upgrade square
        inspect_target = None
        if best_buy is None and budget >= (35 if jf_config.MINETOWN_EARLY_PROG_V1 else 80):
            looked = level.__dict__.setdefault('shop_gear_looked', set())
            if len(looked) < 10:
                best_insp = None
                for y, x in zip(*level.shop_interior.nonzero()):
                    y, x = int(y), int(x)
                    if (y, x) in looked or dis[y, x] < 0 or blocked.get((*level.key(), y, x), (0, -1))[1] > bl.time:
                        continue
                    # Inspect unpriced armor upgrades (and under V2, empty-slot plain armor + known valuable consumables)
                    glyph = int(agent.glyphs[y, x])
                    if glyph not in G.NORMAL_OBJECTS:
                        continue
                    cat = ord(nh.objclass(nh.glyph_to_obj(glyph)).oc_class)
                    objs = self.item_manager.possible_objects_from_glyph(glyph)
                    _v2_or_mp = bool(jf_config.SHOP_GEAR_BUY_V2 or jf_config.MINETOWN_EARLY_PROG_V1)
                    if len(objs) != 1:
                        if (jf_config.MINETOWN_EARLY_PROG_V1 and cat == nh.TOOL_CLASS
                                and {o.name for o in objs} == {'oil lamp', 'magic lamp'}):
                            if best_insp is None or dis[y, x] < best_insp[0]:
                                best_insp = (int(dis[y, x]), y, x)
                        continue
                    obj = objs[0]
                    if cat == nh.ARMOR_CLASS:
                        if getattr(obj, 'mgc', 1) != 0:
                            continue
                        slot = obj.sub
                        cur_ac = best_ac[slot] if 0 <= slot < len(best_ac) else None
                        obj_ac = int(getattr(obj, 'ac', 0))
                        hard_helm = (slot == O.ARM_HELM and O.IRON <= obj.metal <= O.MITHRIL)
                        cur_val = 0 if cur_ac is None else cur_ac
                        need_gain = 1 if (_v2_or_mp and cur_ac is None) else 2
                        if cur_val - obj_ac < need_gain and not hard_helm:
                            continue
                    elif _v2_or_mp:
                        oname = obj.name
                        want = (
                            (cat == nh.SCROLL_CLASS and oname in self._SHOP_GEAR_SCROLLS
                             and owned_counts.get((cat, oname), 0) < self._SHOP_GEAR_SCROLLS[oname][2])
                            or (cat == nh.POTION_CLASS and oname in self._SHOP_GEAR_POTIONS
                                and owned_counts.get((cat, oname), 0) < self._SHOP_GEAR_POTIONS[oname][2])
                            or (cat == nh.WAND_CLASS and oname in self._SHOP_GEAR_WANDS
                                and owned_counts.get((cat, oname), 0) < self._SHOP_GEAR_WANDS[oname][2])
                            or (cat == nh.TOOL_CLASS and oname in self._SHOP_GEAR_TOOLS
                                and owned_counts.get((cat, oname), 0) < self._SHOP_GEAR_TOOLS[oname][2])
                            or (jf_config.MINETOWN_EARLY_PROG_V1 and cat == nh.TOOL_CLASS
                                and oname in ('oil lamp', 'brass lantern'))
                        )
                        if not want:
                            continue
                    else:
                        continue
                    if best_insp is None or dis[y, x] < best_insp[0]:
                        best_insp = (int(dis[y, x]), y, x)
                if best_insp is not None:
                    inspect_target = best_insp[1:]

        if best_buy is None and inspect_target is None:
            yield False
            return

        yield True
        if inspect_target is not None:
            iy, ix = inspect_target
            level.__dict__.setdefault('shop_gear_looked', set()).add((iy, ix))
            key = (*level.key(), iy, ix)
            agent.log(f'SHOP_GEAR_INSPECT checking armor at {(iy, ix)} (gold {agent.blstats.gold})')
            if (agent.blstats.y, agent.blstats.x) != (iy, ix):
                try:
                    agent.go_to(iy, ix)
                except RouteUnavailable:
                    fails = blocked.get(key, (0, -1))[0] + 1
                    blocked[key] = (fails, agent.blstats.time + 2000 if fails >= 2 else -1)
                    return
                if (agent.blstats.y, agent.blstats.x) != (iy, ix):
                    fails = blocked.get(key, (0, -1))[0] + 1
                    blocked[key] = (fails, agent.blstats.time + 2000 if fails >= 2 else -1)
                    return
            self.get_items_below_me()
            return

        _, y, x, name, cat, quoted_unit, reason = best_buy
        key = (*level.key(), y, x)
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            try:
                agent.go_to(y, x)
            except RouteUnavailable:
                fails = blocked.get(key, (0, -1))[0] + 1
                blocked[key] = (fails, agent.blstats.time + 2000 if fails >= 2 else -1)
                return
            if agent.current_level() is not level or (agent.blstats.y, agent.blstats.x) != (y, x):
                fails = blocked.get(key, (0, -1))[0] + 1
                blocked[key] = (fails, agent.blstats.time + 2000 if fails >= 2 else -1)
                return
        self.get_items_below_me()
        matches = [i for i in (self.items_below_me or ())
                   if i.shop_status == Item.FOR_SALE and i.is_unambiguous()
                   and i.category == cat and i.object.name == name and i.price]
        if not matches:
            blocked[key] = (2, agent.blstats.time + 1000)
            return
        target = matches[0]
        unit = math.ceil(target.price / max(1, int(target.count or 1)))
        _res_buy = (0 if self.carried_nutrition() >= 450 else 35) if jf_config.MINETOWN_EARLY_PROG_V1 else (0 if self.carried_nutrition() >= 1000 else 80)
        cur_budget = int(agent.blstats.gold) - _res_buy
        if unit <= 0 or unit > cur_budget:
            blocked[key] = (2, agent.blstats.time + 500)
            return
        gold_before = int(agent.blstats.gold)
        agent.log(f'SHOP_GEAR_BUY buying {reason} for {unit} (gold {gold_before}) at {(y, x)}')
        with agent.atom_operation():
            self.pickup(target, 1)
            self.items.update(force=True)
            self.pay_or_drop_unpaid(max_total=int(unit))
            self.items.update(force=True)
        spent = gold_before - int(agent.blstats.gold)
        if spent > 0:
            cnt = self.__dict__.setdefault('_buy_gear_count', {})
            cnt[level.key()] = cnt.get(level.key(), 0) + 1
        else:
            fails = blocked.get(key, (0, -1))[0] + 1
            blocked[key] = (fails, agent.blstats.time + 2000 if fails >= 2 else -1)

    # ---- sell-offer price identification (jf_config.SELL_PRICE_ID)
    # Dropping an item in a shop that buys its class makes the shopkeeper offer its base price / 2, or 3/8 of it
    # from a quarter of the shopkeepers (shk.c set_cost, unidentified items). Declining leaves it ours
    # ('no charge') to pick up again. A potion's price narrows levitation to the 200 zm group (speed,
    # levitation, enlightenment, full healing, polymorph): castle_logic then quaffs one or two potions instead
    # of six, most of them paralysis/sleeping/blindness risks next to the moat. 21 of 90 base games entered a
    # general store or liquor emporium after the dive started, carrying 6-9 potion types.
    _SELL_BUYERS = {nh.POTION_CLASS: (1, 4), nh.RING_CLASS: (1, 7), nh.ARMOR_CLASS: (1, 2), nh.AMULET_CLASS: (1, 7),
                    # (2026-10-09) scrolls (89% unidentified at death) and wands: shk.c shtypes -- bookstore 3, quality
                    # apparel 8 (sells wands), general store 1
                    nh.SCROLL_CLASS: (1, 3), nh.WAND_CLASS: (1, 8),
                    # (2026-10-10) bags (sack 2 vs bag of holding / oilskin 100: 49/396 disc128 games carried an
                    # unrecognised bag of holding 'an empty bag') and lamps (oil 10 vs magic 500): general store,
                    # hardware store, lighting store (Izchak in Minetown)
                    nh.TOOL_CLASS: (1, 9, 12)}
    _SELL_OFFER = re.compile(r'offers( only)? (\d+) gold pieces? for (?:your|the) ')

    @staticmethod
    def _sell_offers(cost):
        """Possible per-unit offers for an unidentified item of this base price."""
        normal = (cost * 10 // 2 + 5) // 10
        reduced = (cost * 3 * 10 // 8 + 5) // 10
        return {max(normal, 1), max(reduced, 1)}

    def _sell_candidates(self, shop_type):
        key = self.agent.current_level().key()
        out = []
        for item in self.items:
            # PRICE_ID_ALL (B17): every unknown ring/potion/amulet, not only the Castle's levitation candidates
            if item.equipped or item.is_unambiguous() or item.category not in self._SELL_BUYERS or \
                    shop_type not in self._SELL_BUYERS[item.category] or item.shop_status != Item.NOT_SHOP or \
                    (not jf_config.PRICE_ID_ALL and not power.is_passage_candidate(item)):
                continue
            if (key, item.glyphs[0]) in self._sell_tested or len({getattr(o, 'cost', None) for o in item.objs}) <= 1:   # Amulet has no .cost (all 150 zm)
                continue
            # a container is sold with its contents: only an empty one
            if item.category == nh.TOOL_CLASS and item.is_possible_container() and ' empty ' not in f' {item.text} ':
                continue
            out.append(item)
        # the levitation carriers first: potions, rings, boots
        out.sort(key=lambda i: (i.category != nh.POTION_CLASS, i.category != nh.RING_CLASS))
        return out

    def _spare_for_gold(self):
        """Unused weapons (not missiles, not the best melee weapon) and unworn armor we could sell, heaviest first."""
        best = self.get_best_melee_weapon()
        keep = ('dagger', 'dart', 'knife', 'shuriken', 'arrow', 'crossbow bolt')
        # (2026-10-10) only armour that is no better than what we wear in its slot: hunt8 sold an uncursed elven
        # mithril-coat (AC 5) for food money while wearing nothing better
        prot = lambda a: -a.get_ac()
        worn = {}
        for a in self.items:
            if a.equipped and a.category == nh.ARMOR_CLASS and a.is_unambiguous():
                worn[a.object.sub] = max(worn.get(a.object.sub, -99), prot(a))
        def spare_armor(i):
            from .. import item_values
            return item_values.value(i) < 7 and prot(i) <= worn.get(i.object.sub, -99)
        out = [i for i in self.items if not i.equipped and i is not best and i.shop_status == Item.NOT_SHOP and
               i.is_unambiguous() and i.status != Item.CURSED and
               not (jf_config.SOKO_DOORSTEP_EXCAL_V1 and ('Excalibur' in (i.text or '') or 'Mjollnir' in (i.text or ''))) and
               ((i.category == nh.WEAPON_CLASS and not any(k in i.object.name for k in keep)) or
                (i.category == nh.ARMOR_CLASS and spare_armor(i)))]
        return sorted(out, key=lambda i: -i.unit_weight())

    def _sell_test(self, item, accept=False, min_offer=None):
        """Drop one unit, decline the shopkeeper's offer (accept=True: take it -- SELL_FOR_FOOD). Returns the
        offer prompts seen."""
        if min_offer is not None and (type(min_offer) is not int or min_offer <= 0):
            raise ValueError('sale floor must be a positive integer')
        letter = self.items.get_letter(item)
        prompts = []

        def gen():
            if item.count > 1:
                yield '1'
            yield letter
            for _ in range(8):
                obs = self.agent._observation
                top = bytes(obs['tty_chars'][0]).decode('latin-1').rstrip()
                # shk.c:3221-3237 offers can wrap after a long keeper/item
                # name. The first row may contain neither "Sell" nor [ynaq].
                # Resolve that question before atomic inventory refresh can
                # issue APPLY ('a', which means sell-all at this prompt).
                prompt = ' '.join(bytes(row).decode('latin-1').rstrip()
                                  for row in obs['tty_chars'][:4])
                if os.environ.get('JF_SELL_DEBUG') == '1':
                    self.agent.log(f'SELLDBG misc={list(obs["misc"])} top={top!r}')
                # (fix B17) 'You drop a ruby ring.--More--' comes first and the misc flags also read as a question: the old
                # loop answered 'n' to the --More-- 8 times and never saw the offer behind it
                if '--More--' in prompt:
                    yield A.MiscAction.MORE
                elif obs['misc'][0] and ('Sell ' in prompt or ' credit ' in prompt or '[ynaq]' in prompt or '[yn]' in prompt):
                    if 'Sell ' in prompt and 'Sell ' not in top:
                        self.agent.log('SHOP wrapped sale prompt resolved before inventory refresh')
                    prompts.append(prompt)       # sale offer or credit: decline unless explicitly selling
                    offer = self._SELL_OFFER.search(prompt)
                    price_ok = min_offer is None or (offer is not None and int(offer[2]) >= min_offer)
                    yield 'y' if accept and price_ok and 'Sell ' in prompt and ' credit ' not in prompt else 'n'
                elif obs['misc'][2]:
                    yield A.MiscAction.MORE
                else:
                    return

        with self.agent.atom_operation():
            self.agent.step(A.Command.DROP, gen())
        return prompts

    def _sell_record(self, item, prompts):
        g = item.glyphs[0]
        offer = None
        for p in prompts:
            m = self._SELL_OFFER.search(p)
            if m and not m.group(1):
                offer = int(m.group(2))
        if offer is None:
            self.agent.log(f'POWER sell-test {item.text!r}: no clean offer ({prompts!r})')
            return
        # armour prices include 10 per point of enchantment (getprice): allow +0..+2
        spes = (0, 1, 2) if item.category == nh.ARMOR_CLASS else (0,)
        # shk.c set_cost: a shopkeeper with m_id % 4 == 0 pays 3/8 instead of 1/2 for every unidentified item -- one
        # formula per shopkeeper, so an offer only one formula explains settles the ambiguous ones (a ring's 75)
        key = self.agent.current_level().key()
        low = self._shk_low.get(key)
        half = lambda c: max((c * 10 // 2 + 5) // 10, 1)
        three8 = lambda c: max((c * 3 * 10 // 8 + 5) // 10, 1)
        fit_h = [o for o in item.objs if any(offer == half(o.cost + 10 * s) for s in spes)]
        fit_l = [o for o in item.objs if any(offer == three8(o.cost + 10 * s) for s in spes)]
        if low is None and bool(fit_h) != bool(fit_l):
            low = bool(fit_l)
            self._shk_low[key] = low
            self.agent.log(f'POWER shopkeeper here pays {"3/8" if low else "1/2"}')
        fits = fit_l if low else fit_h if low is not None else fit_h + [o for o in fit_l if o not in fit_h]
        if not fits:
            self.agent.log(f'POWER sell-test {item.text!r}: offer {offer} fits nothing in {[o.name for o in item.objs]}')
            return
        lo, hi = min(o.cost for o in fits), max(o.cost for o in fits)
        old = self.item_manager._glyph_to_price_range.get(g)
        if old is not None:
            lo, hi = max(lo, old[0]), min(hi, old[1])
        if lo > hi or not any(lo <= o.cost <= hi for o in item.objs):
            return
        self.item_manager._glyph_to_price_range[g] = (lo, hi)
        self.item_manager.possible_objects_from_glyph(g)
        self.agent.log(f'POWER sell-test {item.text!r}: offer {offer} -> base {lo}-{hi}: '
                       f'{sorted({o.name for o in fits})}')

    @utils.debug_log('inventory.sell_price_identify')
    @Strategy.wrap
    def sell_price_identify(self):
        agent = self.agent
        if not (jf_config.SELL_PRICE_ID or jf_config.SELL_FOR_FOOD) or agent.character.prop.hallu or agent.character.prop.blind or \
                agent.character.prop.polymorph or agent.hands_welded():
            yield False
            return
        level = agent.current_level()
        bl = agent.blstats
        in_shop = bool(level.shop_interior[bl.y, bl.x])
        if bl.hunger_state >= Hunger.WEAK or bl.hitpoints < 0.5 * bl.max_hitpoints or \
                (agent.hostile_near() if jf_config.BUY_FOOD_PEACEFUL_OK else agent.get_visible_monsters()):
            yield False
            return
        walk_in_food_sell = False
        if not in_shop:
            if (jf_config.SHOP_FOOD_REVISIT_V1 and jf_config.SELL_FOR_FOOD
                    and bl.gold < 60 and self.carried_nutrition() < 800
                    and (level.key(), 'sold') not in self._sell_tested
                    and not agent._carries_digging_tool()
                    and not any(i.shop_status == Item.UNPAID for i in flatten_items(self.items))
                    and level.shop_interior.any()
                    and (level.shop_interior & np.isin(level.shop_type, (1, 6))).any()):
                # Only walk into a known general store / deli if it holds unaffordable/unpriced food.
                has_needed_food = False
                for fy, fx in zip(*(level.shop_interior & np.isin(level.shop_type, (1, 6)) & (level.item_count > 0)).nonzero()):
                    for it in (level.items[fy, fx] or ()):
                        if it.category == nh.FOOD_CLASS and (not it.price or int(it.price) > bl.gold):
                            has_needed_food = True
                            break
                    if has_needed_food:
                        break
                if has_needed_food:
                    walk_in_food_sell = True
            if not walk_in_food_sell:
                if jf_config.ITEM_ECONOMY_MODE:
                    from ..item_economy import get_controller as _get_econ_ctrl, walk_in_shop_sell_id_enabled
                    if walk_in_shop_sell_id_enabled():
                        econ = _get_econ_ctrl(agent)
                        walk_target = econ.select_walk_in_sell_shop() if econ is not None else None
                        if walk_target is not None:
                            yield True
                            econ.execute_walk_in_shop_visit(walk_target)
                            return
                yield False
                return
        elif not utils.isin(agent.glyphs, G.SHOPKEEPER).any():
            yield False
            return
        # a dunce cap or a bare shirt changes the offers (divisor 3)
        items = self.items
        if (items.helm is not None and any(o.name == 'dunce cap' for o in items.helm.objs)) or \
                (items.shirt is not None and items.suit is None and items.cloak is None):
            yield False
            return
        # (2026-10-09) loop guard (the prototype once looped 4114 times): at most 30 entries per level
        tries = self.__dict__.setdefault('_sell_entries', {})
        if tries.get(level.key(), 0) >= 30:
            yield False
            return
        # (2026-10-09) SELL_AFTER_SOKO: selling for price-ID cost Sokoban prizes (disc87/92: 16 vs 21-23) -- keep the ID,
        # move it after Sokoban (prize taken or Sokoban milestone passed)
        from ..global_logic import Milestone
        gl = getattr(agent, 'global_logic', None)
        soko_pending = gl is not None and gl.milestone <= Milestone.SOLVE_SOKOBAN and \
            not getattr(agent, '_soko_prize_logged', False)
        econ_sell_plan = None
        if jf_config.ITEM_ECONOMY_MODE and in_shop and not getattr(agent, '_shop_debt', False) \
                and not any(i.shop_status == Item.UNPAID for i in flatten_items(self.items)):
            from ..item_economy import get_controller as _get_econ_ctrl, sell_price_id_enabled
            if sell_price_id_enabled(agent):
                econ = _get_econ_ctrl(agent)
                if econ is not None:
                    econ_cands = econ.sell_price_id_candidates(int(level.shop_type[bl.y, bl.x]))
                    if econ_cands:
                        econ_sell_plan = (econ, econ_cands[0])
        candidates = [econ_sell_plan[1][0]] if econ_sell_plan is not None else (
            self._sell_candidates(int(level.shop_type[bl.y, bl.x]))
            if in_shop and jf_config.SELL_PRICE_ID and not (jf_config.SELL_AFTER_SOKO and soko_pending) else []
        )
        sell_gold = False
        sell_gold_key = 'sold'
        sell_gold_target = 60
        if not candidates and jf_config.SELL_FOR_FOOD and bl.gold < 60 and self.carried_nutrition() < 800 and \
                (walk_in_food_sell or int(level.shop_type[bl.y, bl.x]) in (1, 6)) and \
                (level.key(), 'sold') not in self._sell_tested:
            # (2026-09-30) hunger loop q08food: the bot stood next to 60-zm food rations with 27-44 gold. Sell one
            # spare item (a general store / deli buys it) to afford food; never what we wear or wield, never missiles
            candidates = self._spare_for_gold()
            sell_gold = bool(candidates)
        elif (not candidates and jf_config.MINETOWN_EARLY_PROG_V1 and in_shop
                and gl is not None and level.key() == gl.minetown_level
                and bl.gold < 650
                and (level.key(), 'sold_mt') not in self._sell_tested):
            st_cur = int(level.shop_type[bl.y, bl.x])
            # shk.c: general store (1) buys weapons/armor; armor shop (2) buys armor; weapon shop (5) buys weapons
            if st_cur in (1, 2, 5):
                spares = self._spare_for_gold()
                if st_cur == 2:
                    spares = [i for i in spares if i.category == nh.ARMOR_CLASS]
                elif st_cur == 5:
                    spares = [i for i in spares if i.category == nh.WEAPON_CLASS]
                if spares:
                    candidates = spares
                    sell_gold = True
                    sell_gold_key = 'sold_mt'
                    sell_gold_target = 650
        if not candidates:
            yield False
            return
        # an empty square of the shop floor, so the pickup can only take our own item back
        dis = agent.bfs()
        shop_mask = (level.shop_interior & np.isin(level.shop_type, (1, 6))) if walk_in_food_sell else level.shop_interior
        free = shop_mask & (level.item_count == 0) & (dis != -1)
        if jf_config.SELL_FOR_FOOD:
            # (2026-09-30) shk.c costly_spot: the shopkeeper's own square just inside the door buys nothing -- replay
            # s10289: 'You drop a pair of iron shoes.' and no offer (the nearest free square was that one)
            doors = utils.isin(level.objects, G.DOORS) | level.intact_doors
            near_door = np.zeros_like(free)
            for dy, dx in zip(*doors.nonzero()):
                near_door[max(0, dy - 1):dy + 2, max(0, dx - 1):dx + 2] = True
            free &= ~near_door
        if not free.any():
            yield False
            return
        yield True
        tries[level.key()] = tries.get(level.key(), 0) + 1
        if not free[bl.y, bl.x]:
            ty, tx = min(zip(*free.nonzero()), key=lambda p: dis[p])
            agent.go_to(ty, tx)
            return
        item = candidates[0]
        if sell_gold:
            g0 = bl.gold
            prompts = self._sell_test(item, accept=True)
            self.items.update(force=True)
            agent.log(f'SHOP sold {item.text!r} ({sell_gold_key}): gold {g0} -> {agent.blstats.gold} (offer {prompts[:1]})')
            if agent.blstats.gold <= g0:
                # no sale (no offer, or credit only): take it back
                self.get_items_below_me()
                mine = [i for i in self.items_below_me if i.shop_status == Item.NOT_SHOP]
                if mine:
                    self.pickup(mine)
                self._sell_tested.add((level.key(), sell_gold_key))
                return
            if agent.blstats.gold >= sell_gold_target or not self._spare_for_gold():
                self._sell_tested.add((level.key(), sell_gold_key))
            return
        if econ_sell_plan is not None:
            econ_ctrl, (econ_item, econ_tkey, econ_inst_key) = econ_sell_plan
            prompts = self._sell_test(econ_item)
            econ_ctrl.record_sell_test_result(
                econ_item, prompts, int(level.shop_type[bl.y, bl.x]),
                tkey=econ_tkey, inst_key=econ_inst_key,
            )
        else:
            self._sell_tested.add((level.key(), item.glyphs[0]))
            prompts = self._sell_test(item)
            self._sell_record(item, prompts)
        self.get_items_below_me()
        mine = [i for i in self.items_below_me if i.shop_status == Item.NOT_SHOP]
        if mine:
            self.pickup(mine)
        self.items.update(force=True)

    @Strategy.wrap
    def recover_food_shop_obligations(self):
        if not recovery_ready(self.agent):
            yield False
        agent = self.agent
        bl = agent.blstats
        if jf_config.SHOP_DROPDIG and self._dig_stash is not None:
            fetch = self._dig_stash_fetch()
            if fetch:
                yield True
                self._fetch_dig_stash()
                return
        # SHOP_RULES: a debt (usage fee, shop gold picked up) is paid before anything else, whatever our gold
        if jf_config.SHOP_RULES and getattr(agent, '_shop_debt', False) and bl.gold > 0 and \
                agent.current_level().shop[bl.y, bl.x] and self._debt_pay_turn != bl.time:
            yield True
            self._debt_pay_turn = bl.time
            self.pay_or_drop_unpaid()
            return
        if (jf_config.BUY_FOOD and bl.gold>0 and bl.hunger_state<Hunger.FAINTING
                and agent.current_level().shop_interior.any()
                and any(i.shop_status==Item.UNPAID for i in flatten_items(self.items))):
            yield True
            self.pay_or_drop_unpaid()
            return
        yield False

    @utils.debug_log('inventory.buy_food')
    @Strategy.wrap
    def buy_food(self):
        recovery=self.recover_food_shop_obligations()
        if recovery.check_condition():
            yield True
            recovery.run()
            return
        if not legacy_allowed(self.agent,'buy_food'):
            yield False
        agent=self.agent
        bl=agent.blstats
        level_ = agent.current_level()
        def _trace(why):
            # (2026-09-30) JF_SHOP_TRACE: why no food is bought on a level with a shop (every 200 turns per reason)
            if os.environ.get('JF_SHOP_TRACE') == '1' and level_.shop_interior.any():
                k = (level_.key(), why)
                tt = self.__dict__.setdefault('_shop_trace_t', {})
                if bl.time - tt.get(k, -999) >= 200:
                    tt[k] = bl.time
                    agent.log(f'SHOPTRACE {level_.key()} no purchase: {why} (gold {bl.gold}, nutrition '
                              f'{self.carried_nutrition()}, hunger {bl.hunger_state}, in shop {bool(level_.shop[bl.y, bl.x])})')
        # Cheap produce can cost less than 20 (objects.c:757-766;
        # shk.c:3394ff derives the quote from object cost). Let the existing
        # quoted unit-price check decide affordability, not a blanket cash floor.
        if not jf_config.BUY_FOOD or bl.gold <= 0 or bl.hunger_state >= Hunger.FAINTING:
            _trace('disabled, no gold or fainting')
            yield False
        level = agent.current_level()
        if jf_config.SHOP_DROPDIG and self._dig_stash is None and agent._carries_digging_tool():
            spot = self._dig_stash_spot()
            if spot is not None:
                yield True
                self._drop_dig_tools(*spot)
                return
        if not level.shop_interior.any():
            yield False
        if any(i.shop_status == Item.UNPAID for i in flatten_items(self.items)):
            yield True
            self.pay_or_drop_unpaid()
            return
        busy = self._food_shop_busy()
        if self.carried_nutrition() >= jf_config.BUY_FOOD_UNTIL or agent._carries_digging_tool() or busy:
            _trace('enough food' if self.carried_nutrition() >= jf_config.BUY_FOOD_UNTIL else
                   'carrying a digging tool' if agent._carries_digging_tool() else 'hostile near')
            yield False
        if jf_config.SHOP_GUARD and agent.character.teleportitis and not agent.character.teleport_control:
            # a random teleport between the pickup and the payment takes the goods out unpaid: Kops and an
            # angry shopkeeper (base4-jf14 s10, dead)
            yield False
        dis = agent.bfs()
        if jf_config.FOOD_SHOP_PREPARE_MEAL is True and jf_config.SHOP_FOOD_LOOK:
            discovery = self._unvisited_shop_food_target(dis)
            if discovery is not None:
                yield True
                self._inspect_shop_food_offer(discovery)
                return
        target = self._food_for_sale(dis)
        if jf_config.FOOD_SHOP_PREPARE_MEAL is True and jf_config.SHOP_FOOD_LOOK:
            survey = self._food_shop_survey_target(dis, target)
            if survey is not None:
                yield True
                # Rebind route, public identity and current value after yielding.
                if agent.current_level() is not level or self._food_shop_busy():
                    return
                fresh = agent.bfs()
                if self._food_shop_survey_target(fresh, self._food_for_sale(fresh)) != survey:
                    return
                agent.log(f'SHOP food survey before purchase target={survey}')
                self._look_at_shop_food(*survey)
                return
        if target is None:
            refresh = self._food_quote_refresh_target(dis)
            if refresh is not None:
                yield True
                self._refresh_food_quote(refresh)
                return  # reconsider purchase with fresh evidence on the next strategy pass
        if target is None and jf_config.SHOP_FOOD_LOOK:
            discovery = self._unvisited_shop_food_target(dis)
            if discovery is not None:
                yield True
                self._inspect_shop_food_offer(discovery)
                return
        if target is None and jf_config.SHOP_FOOD_LOOK and self.carried_nutrition() < 1500 and bl.gold >= 20:
            # Inspect the nearest known unpriced food (30 squares per level at most).
            # Try a bound public far-look quote before walking onto merchandise.
            looked = level.__dict__.setdefault('shop_food_looked', set())
            cands = []
            for y, x in zip(*(level.shop_interior & (level.item_count > 0)).nonzero()):
                if (y, x) in looked or dis[y, x] == -1 or int(level.shop_type[y, x]) not in self._FOOD_SHOPS or \
                        level.__dict__.get('shop_food_retry_after', {}).get((y, x), -1) > bl.time:
                    continue
                if any(i.category == nh.FOOD_CLASS and not i.price for i in (level.items[y, x] or [])):
                    cands.append((int(dis[y, x]), int(y), int(x)))
            if cands and len(looked) < 30:
                _, y, x = min(cands)
                yield True
                if not looked:
                    agent.log(f'SHOP looking at the food for sale ({len(cands)} unpriced food squares, gold {bl.gold})')
                self._look_at_shop_food(y, x)
                return
        if target is None:
            si = level.shop_interior
            _trace(f'no food for sale seen/reachable [interior {int(si.sum())} sq, with items '
                   f'{int((si & (level.item_count > 0)).sum())}, reachable {int((si & (dis >= 0)).sum())}, types '
                   f'{sorted(set(int(t) for t in level.shop_type[si]))}, items '
                   f'{[(i.text[:30], i.price, int(dis[y, x]), i.is_unambiguous()) for y, x in zip(*(si & (level.item_count > 0)).nonzero()) for i in (level.items[y, x] or []) if i.category == nh.FOOD_CLASS][:5]}]')
            yield False
        _, y, x, name, price = target
        key = (level.dungeon_number, level.level_number, y, x)
        if jf_config.BUY_FOOD_GIVEUP and self._buy_food_blocked.get(key, (0, -1))[1] > bl.time:
            yield False
        preparation = self._food_shop_preparation_meal()
        if preparation is not None:
            meal, token = preparation
            yield True
            # Rebind after the strategy boundary; a ref alone is not identity.
            if (agent.current_level() is not level
                    or self._food_shop_preparation_meal() != preparation
                    or self._food_for_sale(agent.bfs()) is None):
                return
            self.__dict__.setdefault('_food_shop_meal_attempts', set()).add(token)
            hunger_before = int(agent.blstats.hunger_state)
            agent.log(f'SHOP food preparation meal={meal.text!r} target={(int(y), int(x))}')
            self.eat(meal)
            if (agent.current_level() is level and not any(agent.last_observation['misc'])
                    and not agent.character.prop.blind and not agent.character.prop.hallu):
                self.items_below_me = self.letters_below_me = self.engraving_below_me = None
                self.get_items_below_me()
            agent.log(f'SHOP food preparation result hunger={hunger_before}->'
                      f'{int(agent.blstats.hunger_state)}; purchase requires fresh evaluation')
            return  # Do not execute the pre-meal price/route/ownership decision.
        yield True
        self._purchase_food_target(target,level)

    def _purchase_food_target(self,target,level,*,max_price=None):
        agent=self.agent
        bl=agent.blstats
        _,y,x,name,price=target
        key=(level.dungeon_number,level.level_number,y,x)
        if jf_config.FOOD_SHOP_PASSIVE_EYE is True:
            eyes = [(int(m[1]), int(m[2])) for m in agent.get_visible_monsters()
                    if m[3].mname == 'floating eye'
                    and max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 6
                    and not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            if eyes:
                agent.log(f'SHOP food passive-eye target={(int(y), int(x))} eyes={sorted(eyes)}')
        if jf_config.BUY_FOOD_GIVEUP:
            deferred = [(int(k[2]), int(k[3])) for k, (_, until) in self._buy_food_blocked.items()
                        if k[:2] == level.key() and until > bl.time]
            if deferred:
                agent.log(f'SHOP food alternative target={(int(y), int(x))} '
                          f'route_backoffs={sorted(deferred)}')
        if (bl.y, bl.x) != (y, x):
            # walk there and buy in one go (between every(3) turns check_items walked us off the square again)
            try:
                agent.go_to(y, x)
            except RouteUnavailable:
                # Route invalidation is a deferred approach, never purchase
                # success. Only finish at a proven ordinary command boundary;
                # all protocol/ownership failures retain native panic recovery.
                from ..command_protocol import at_command_boundary
                if (agent.in_atom_operation or not self.items._inventory_valid
                        or agent.last_observation is None
                        or any(agent.last_observation['misc'])
                        or not at_command_boundary(agent)):
                    raise
                return 'deferred_route_unavailable'
            finally:
                # BUY_FOOD_GIVEUP: a shopkeeper standing in the path panicked every go_to ('Monster on a next
                # tile'), and the tour walked back between two tries: base4-jf14 s6 went N/S ~660 times per
                # 500 turns for 1500 turns on its Dlvl-2 grind. After 3 failed walks, leave that item alone.
                if jf_config.BUY_FOOD_GIVEUP and (agent.blstats.y, agent.blstats.x) != (y, x):
                    fails = self._buy_food_blocked.get(key, (0, -1))[0] + 1
                    self._buy_food_blocked[key] = (fails, agent.blstats.time + 2000 if fails >= 3 else -1)
            if (agent.blstats.y, agent.blstats.x) != (y, x):
                return
        items = [i for i in self.items_below_me
                 if i.shop_status == Item.FOR_SALE and i.is_unambiguous() and i.object.name == name]
        if agent.current_level() is not level or not items:
            return
        # Arrival may cross a hunger/price boundary. Buy only what the current
        # underfoot quote says we can pay for, not the earlier remote offer.
        price = items[0].price / max(1, items[0].count or 1) if items[0].price else None
        if not price or price > agent.blstats.gold or (max_price is not None and price>max_price):
            return
        agent.log(f'SHOP buying {name} for {price} (gold {bl.gold})')
        self.pickup(items[0], 1)
        self.pay_or_drop_unpaid()

    _DIG_TOOLS = ('pick-axe', 'dwarvish mattock')
    _FOOD_SHOPS = (0, 1, 6, 11)   # unknown, general store, delicatessen, health food store

    def _dig_stash_spot(self):
        """SHOP_DROPDIG: the reachable square just outside a door whose shopkeeper refused our digging tool,
        or (under SHOP_FOOD_REVISIT_V1) just outside an open door of a known food shop holding buyable/unpriced food."""
        agent = self.agent
        bl = agent.blstats
        level = agent.current_level()
        if bl.hunger_state >= Hunger.WEAK or \
                self.carried_nutrition() >= jf_config.BUY_FOOD_UNTIL or \
                self._food_shop_busy() or \
                getattr(level, 'dig_stash_done', False) or \
                level.key() in self.__dict__.get('_stash_failed_levels', ()):
            return None
        has_refused = bool(
            bl.gold >= 30 and level.refused_doors and level.dig_tool_refused is not None
            and bl.time - level.dig_tool_refused <= 5000
        )
        dis = agent.bfs()
        best = None
        _gl_ds = getattr(agent, 'global_logic', None)
        _is_mt_ds = bool(
            jf_config.MINETOWN_EARLY_PROG_V1
            and _gl_ds is not None
            and callable(getattr(_gl_ds, '_mines_prog_active', None))
            and _gl_ds._mines_prog_active()
            and level.key() == getattr(_gl_ds, 'minetown_level', None)
        )
        if has_refused:
            for (dy, dx), (iy, ix) in level.refused_doors.items():
                sy, sx = dy + iy, dx + ix
                oy, ox = dy - iy, dx - ix
                if not (0 <= oy < dis.shape[0] and 0 <= ox < dis.shape[1]) or dis[oy, ox] == -1 or \
                        level.shop_interior[oy, ox]:
                    continue
                if not _is_mt_ds and int(level.shop_type[sy, sx]) not in self._FOOD_SHOPS:
                    continue
                if best is None or dis[oy, ox] < best[0]:
                    best = (dis[oy, ox], int(oy), int(ox))
            if best is not None:
                return best[1:]
        if not (jf_config.SHOP_FOOD_REVISIT_V1 and bl.gold >= 20 and level.shop_interior.any()):
            return None
        # Only stash digging tools on revisit when the known food shop actually holds buyable or unpriced food.
        has_shop_food = self._food_for_sale(dis) is not None
        if not has_shop_food and jf_config.SHOP_FOOD_LOOK and self.carried_nutrition() < 1500:
            looked = level.__dict__.get('shop_food_looked', set())
            for fy, fx in zip(*(level.shop_interior & (level.item_count > 0)).nonzero()):
                if (int(fy), int(fx)) in looked or int(level.shop_type[fy, fx]) not in self._FOOD_SHOPS:
                    continue
                if any(i.category == nh.FOOD_CLASS and not i.price for i in (level.items[fy, fx] or ())):
                    has_shop_food = True
                    break
        if not has_shop_food:
            return None
        doors = (utils.isin(level.objects, G.DOORS) | level.intact_doors) & ~utils.isin(level.objects, G.DOOR_CLOSED)
        hh, ww = dis.shape
        avoid_objs = G.STAIR_UP | G.STAIR_DOWN | G.TRAPS
        for dy, dx in zip(*doors.nonzero()):
            dy, dx = int(dy), int(dx)
            for iy, ix in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                sy, sx = dy + iy, dx + ix
                oy, ox = dy - iy, dx - ix
                if not (0 <= sy < hh and 0 <= sx < ww and 0 <= oy < hh and 0 <= ox < ww):
                    continue
                if not level.shop_interior[sy, sx] or int(level.shop_type[sy, sx]) not in self._FOOD_SHOPS:
                    continue
                if level.shop_interior[oy, ox] or dis[oy, ox] == -1 or level.objects[oy, ox] in avoid_objs:
                    continue
                if best is None or dis[oy, ox] < best[0]:
                    best = (dis[oy, ox], int(oy), int(ox))
        return None if best is None else best[1:]

    def _drop_dig_tools(self, y, x):
        agent = self.agent
        level = agent.current_level()
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            if (agent.blstats.y, agent.blstats.x) != (y, x):
                return
        tools = [i for i in self.items.all_items if i.objs and i.objs[0].name in self._DIG_TOOLS]
        if not tools:
            return
        agent.log(f'SHOP_DROPDIG dropping {len(tools)} digging tool(s) at ({y}, {x}) (gold {agent.blstats.gold}, '
                  f'nutr {self.carried_nutrition()})')
        self.drop(tools)
        if agent._carries_digging_tool():
            agent.log('SHOP_DROPDIG drop failed')
            level.dig_stash_done = True
            return
        key = (*level.key(), y, x)
        self._dig_stash = (*key, agent.blstats.time)
        self._dig_stash_entered = False
        self.unreachable_items_until[key] = agent.blstats.time + 100000

    def _dig_stash_fetch(self):
        """SHOP_DROPDIG: time to walk back to the tools? (never with unpaid goods)"""
        agent = self.agent
        bl = agent.blstats
        dn, ln, y, x, t0 = self._dig_stash
        level = agent.current_level()
        if level.key() != (dn, ln):
            agent.log(f'SHOP_DROPDIG left the level without the tools (dropped at t{t0})')
            self.__dict__.setdefault('_stash_failed_levels', set()).add((dn, ln))
            self.unreachable_items_until.pop((dn, ln, y, x), None)
            self._dig_stash = None
            return False
        if any(i.shop_status == Item.UNPAID for i in flatten_items(self.items)):
            return False
        if (bl.y, bl.x) != (y, x) and agent.bfs()[y, x] == -1:
            return False     # not reachable right now (b21_0 s43100: 1200 go_to asserts): try again later
        # fetch as soon as we've been in the shop and walked out again (sdd0: 4 of 7 stashes were left behind --
        # the tour walked to the stairs while blocked or unaffordable food kept the browse timer running)
        inside = bool(level.shop_interior[bl.y, bl.x])
        _mp_stash = bool(
            jf_config.MINETOWN_EARLY_PROG_V1
            and getattr(agent, 'global_logic', None) is not None
            and agent.global_logic._mines_prog_active()
        )
        if inside:
            self._dig_stash_entered = True
        elif getattr(self, '_dig_stash_entered', False) or bl.time - t0 > (30 if _mp_stash else 10):
            # (bug fix 2026-09-29) not in the shop 10 turns after the drop: the dive took over (smoke0: 5 of 7 stashes
            # were left behind within ~30 turns, then re-dropped on the way back) -- fetch at once
            return True
        if bl.time - t0 > jf_config.SHOP_DROPDIG_MAX or bl.gold < 20 or bl.hunger_state >= Hunger.WEAK or \
                self.carried_nutrition() >= jf_config.BUY_FOOD_UNTIL:
            return True
        return bl.time - t0 > jf_config.SHOP_DROPDIG_BROWSE and self._food_for_sale(agent.bfs()) is None

    def _fetch_dig_stash(self):
        agent = self.agent
        dn, ln, y, x, t0 = self._dig_stash
        level = agent.current_level()
        level.dig_stash_done = True
        self.unreachable_items_until.pop((dn, ln, y, x), None)
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            if (agent.blstats.y, agent.blstats.x) != (y, x):
                return
        self._dig_stash = None
        self.get_items_below_me()
        tools = [i for i in self.items_below_me if i.objs and i.objs[0].name in self._DIG_TOOLS]
        agent.log(f'SHOP_DROPDIG fetching {len(tools)} digging tool(s) after {agent.blstats.time - t0} turns '
                  f'(gold {agent.blstats.gold}, nutr {self.carried_nutrition()})')
        if tools:
            self.pickup(tools)

    @utils.debug_log('inventory.go_to_item_to_pickup')
    @Strategy.wrap
    def go_to_item_to_pickup(self):
        if self.agent.blstats.time < getattr(self, '_collection_retry_after', -1):
            yield False
        level = self.agent.current_level()
        dis = self.agent.bfs()

        # TODO: free (no charge) items
        mask = ~level.shop_interior & (dis > 0)
        if not mask.any():
            yield False

        mask[mask] = self.agent.current_level().item_count[mask] != 0
        for (dn, ln, uy, ux), until in self.unreachable_items_until.items():
            if (dn, ln) == level.key() and until > self.agent.blstats.time:
                mask[uy, ux] = False

        items = {}
        for y, x in sorted(zip(*mask.nonzero()), key=lambda p: dis[p]):
            for i in level.items[y, x]:
                assert i not in items
                if self.dropped_here(i, (y, x)):
                    continue
                items[i] = (y, x)

        if not items:
            yield False

        def expand(item, pos):
            # a container left alone (CONTAINER_LOOP_FIX) offers only itself: its contents can't be taken out, and
            # walking to them ping-ponged with the exploration for 3000 turns (base3-jf14 s0, dead there at 0.075)
            if jf_config.CONTAINER_LOOP_FIX and item.is_container() and \
                    (*level.key(), int(pos[0]), int(pos[1])) in self.multi_container_squares:
                return [item]
            return flatten_items([item])

        items = {i: pos for item, pos in items.items() for i in expand(item, pos)}

        free_items = []
        forced_items = []
        for i in flatten_items(self.items):
            if self._droppable(i):
                free_items.append(i)
            else:
                forced_items.append(i)
        item_split = self.agent.global_logic.item_priority.split(
            free_items + list(items.keys()), forced_items,
            self.agent.character.carrying_capacity)
        svals = list(item_split.values())
        if len(svals) == 1:
            counts = svals[0]
        elif len(svals) == 2:
            v0, v1 = svals
            counts = [a + b for a, b in zip(v0, v1)]
        else:
            counts = [sum(col) for col in zip(*svals)]

        counts = counts[len(free_items):]
        assert len(counts) == len(items)
        if not any(counts):
            yield False
        yield True

        for (i, _), c in sorted(zip(items.items(), counts), key=lambda x: dis[x[0][1]]):
            if c != 0:
                target_y, target_x = items[i]
                break
        else:
            assert 0

        with self.agent.env.debug_tiles([(y, x) for _, (y, x) in items.items()], color=(255, 0, 0, 128)):
            try:
                self.agent.go_to(target_y, target_x, debug_tiles_args=dict(color=(255, 0, 255), is_path=True))
            except AgentPanic as error:
                self._defer_blocked_collection(error, 'known pickup')
                raise

    @utils.debug_log('inventory.pickup_and_drop_items')
    @Strategy.wrap
    def pickup_and_drop_items(self):
        # TODO: free (no charge) items
        self.item_manager.price_identification()
        if self.agent.current_level().shop_interior[self.agent.blstats.y, self.agent.blstats.x]:
            yield False
        if self.unreachable_items_until.get(self._here(), -1) > self.agent.blstats.time:
            yield False
        if len(self.items_below_me) == 0:
            yield False

        yield from self.arrange_items().strategy()
