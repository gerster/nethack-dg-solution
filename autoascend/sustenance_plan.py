"""Persistent urgent-food objective, reassessed after each public action.

Reuse existing corpse/meal legality and movement. No hidden identity/nutrition.
Mechanics: NetHack3.6.7 eat.c:2977-3003 (fainting), zap.c:151-179
(striking), zap.c:3047 (bolt reach), eat.c:1606-1624 (corpse age).
"""
import json
from . import jf_config, utils
from .command_protocol import at_command_boundary
from .glyph import G, MON, Hunger
from .level import Level
from .item import Item
from .strategy import Strategy
from nle import nethack as nh


def get(a):
    if not hasattr(a, '_sustenance_plan'):
        a._sustenance_plan = SustenancePlan(a)
    return a._sustenance_plan


class SustenancePlan:
    def __init__(self, a):
        self.a = a
        self.target = None
        self.active = False
        self.executing = False
        self.strikes = set()
        self.failed_ward = None
        self.level = None
        self.protection_attempts = {}
        self.last_stage = None

    def log(self, stage, **details):
        a = self.a
        self.last_stage = stage
        a.log('SUSTENANCE ' + json.dumps(dict(stage=stage, turn=int(a.blstats.time),
              hunger=int(a.blstats.hunger_state), target=self.target, **details), sort_keys=True))

    def context(self):
        return dict(objective='restore_usable_food_supply', active=self.active,
                    target=self.target, last_stage=self.last_stage,
                    item_actions_attempted=len(self.strikes), executing=self.executing,
                    completion='Public hunger below Weak, not travel or a kill alone.',
                    limits='Public corpse age/species and item bindings only; revalidate after every action. Native nutrition/physical IDs are never plan inputs.')

    def note_ward(self, before):
        a = self.a
        level, y, x, hp = before
        if (a.current_level().key() == level and (int(a.blstats.y), int(a.blstats.x)) == (y, x)
                and a.blstats.hitpoints < hp
                and (a.inventory.engraving_below_me or '').lower() != 'elbereth'):
            self.failed_ward = (level, y, x, int(a.blstats.time))

    def ready(self):
        a = self.a
        if not jf_config.SUSTENANCE_PLAN or self.executing:
            return False
        if (a.in_atom_operation or getattr(a, '_haiku_item_transaction', False)
                or not at_command_boundary(a) or any(a.last_observation['misc'])
                or not a.inventory.items._inventory_valid):
            return False
        lv = a.current_level()
        if self.level != lv.key():
            self.level = lv.key(); self.target = None; self.strikes.clear(); self.failed_ward = None; self.active = False; self.protection_attempts.clear()
        if a.blstats.hunger_state < Hunger.WEAK:
            if self.active:self.log('hunger_relieved')
            self.active = False; self.target = None; self.strikes.clear(); self.failed_ward = None
            return False
        if (lv.dungeon_number == Level.SOKOBAN or lv.shop[a.blstats.y, a.blstats.x]
                or any(getattr(a.character.prop, k) for k in ('blind', 'hallu', 'confusion', 'stun', 'polymorph'))):
            return False
        return True

    def corpses(self):
        a = self.a; lv = a.current_level(); rows = []
        for (y, x), memories in lv.corpses_to_eat.items():
            if max(abs(y-a.blstats.y), abs(x-a.blstats.x)) > 3 or lv.shop[y, x]:continue
            for species, born in memories.items():
                if a.blstats.time-born > 30 or a.reserve_corpse(species) or not a._is_corpse_editable(species, born):continue
                rows.append(dict(y=int(y), x=int(x), species=int(species), born=int(born)))
        # Retain a bound opportunity instead of alternating between food and gear.
        rows.sort(key=lambda r: (r != self.target, max(abs(r['y']-a.blstats.y), abs(r['x']-a.blstats.x)), r['born']))
        return rows

    def meal_exposure_ok(self, y, x, hostiles):
        a = self.a
        near = [m for m in hostiles if max(abs(m[1]-y), abs(m[2]-x)) <= 1]
        if any(a.global_logic.dive._ignores_elbereth(m[3]) for m in near):return False
        import escalation
        # Reserve room for approaching and securing the meal square. This is
        # public expected damage, not a guarantee against fainting or bursts.
        damage = sum(escalation.their_dpt(m[3].mname, a.blstats.armor_class) for m in near)
        return 3 * damage < 0.25 * a.blstats.hitpoints

    def safe_path(self, target, hostiles):
        a = self.a
        y, x = target['y'], target['x']
        dis = a.bfs()
        if dis[y, x] < 0 or dis[y, x] > 3:return None
        path = a.path(a.blstats.y, a.blstats.x, y, x)
        lv = a.current_level()
        for py, px in path[1:]:
            if lv.shop[py, px] or lv.objects[py, px] in G.TRAPS:return None
            if not self.meal_exposure_ok(py, px, hostiles):return None
        return path

    def proposal(self):
        if not self.ready():return None
        a = self.a
        if a.edible_carried_food():
            return ('carried_meal', None) if not a._mobile_hostile_adjacent() else None
        hostiles = [m for m in a.get_visible_monsters()
                    if getattr(m[3], 'mmove', 12) > 3 and not a.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        food = self.corpses()
        for target in food:
            path = self.safe_path(target, hostiles)
            if path is not None:
                if len(path) > 1:return ('approach_food', target)
                adjacent = [m for m in hostiles if utils.adjacent((m[1],m[2]),(a.blstats.y,a.blstats.x))]
                if adjacent:
                    if any(a.global_logic.dive._ignores_elbereth(m[3]) for m in adjacent):continue
                    if (a.inventory.engraving_below_me or '').lower() != 'elbereth':
                        key=(target['y'],target['x'],target['born'])
                        if (self.protection_attempts.get(key,0)<2 and a.can_engrave()
                                and self.meal_exposure_ok(target['y'],target['x'],hostiles)):
                            return ('secure_meal_square',target)
                        continue
                return ('floor_meal', target)
        # A failed dust ward must not endlessly displace an urgent food objective.
        # Only one safe immediate bolt at a bound target; no ray/self-hit gamble.
        ward = self.failed_ward
        failed_here = bool(ward and ward[:3] == (a.current_level().key(), int(a.blstats.y), int(a.blstats.x))
                           and 0 <= a.blstats.time-ward[3] <= 3)
        if (a.blstats.hunger_state < Hunger.FAINTING or not (failed_here or (self.active and food))
                or len(self.strikes) >= 2 or a.hands_welded()):return None
        from .combat.wand_safety import safe_striking_path, striking_affects_species
        wand = next((i for i in a.inventory.items if i.category == nh.WAND_CLASS and i.is_unambiguous()
                     and i.object.name == 'striking' and i.shop_status == Item.NOT_SHOP
                     and not a.inventory.is_known_empty(i)), None)
        if wand is None:return None
        for m in sorted(hostiles, key=lambda m: getattr(m[3], 'mlevel', 0), reverse=True):
            key = (int(m[1]), int(m[2]), m[3].mname)
            if key in self.strikes or not utils.adjacent((m[1],m[2]), (a.blstats.y,a.blstats.x)):continue
            species = MON.id_from_name(m[3].mname)
            if (not food and (getattr(m[3], 'cnutrit', 0) <= 0 or a.reserve_corpse(species)
                              or not a._is_corpse_editable(species, int(a.blstats.time)))):continue
            dy, dx = int(m[1]-a.blstats.y), int(m[2]-a.blstats.x)
            if striking_affects_species(m[3]) and safe_striking_path(a, dy, dx):
                return ('clear_food_access', dict(y=key[0], x=key[1], name=key[2], letter=a.inventory.items.get_letter(wand)))
        return None

    @Strategy.wrap
    def strategy(self):
        proposed = self.proposal()
        if proposed is None:yield False
        yield True
        if self.proposal() != proposed:return
        stage, bound = proposed; a = self.a
        self.active = True; self.executing = True
        try:
            self.log(stage, binding=bound)
            if stage == 'carried_meal':
                a.eat_from_inventory().run()
            elif stage == 'clear_food_access':
                self.strikes.add((bound['y'], bound['x'], bound['name']))
                wand = next(i for i in a.inventory.items if a.inventory.items.get_letter(i) == bound['letter'])
                a.zap(wand, a.calc_direction(a.blstats.y, a.blstats.x, bound['y'], bound['x']))
            else:
                self.target = bound
                if stage == 'secure_meal_square':
                    key=(bound['y'],bound['x'],bound['born'])
                    self.protection_attempts[key]=self.protection_attempts.get(key,0)+1
                    a.engrave('Elbereth')
                elif stage == 'approach_food':
                    a.go_to(bound['y'], bound['x'], max_steps=1)
                else:
                    a.eat_corpses_from_ground(only_below_me=True, max_age=30, only_ids={bound['species']},
                        _target=(tuple(a.current_level().key()),bound['y'],bound['x'],bound['species'],bound['born'])).run()
                    if (bound['species'] not in a.current_level().corpses_to_eat.get((bound['y'],bound['x']), {})):
                        self.log('meal_returned'); self.target = None
        finally:
            self.executing = False
