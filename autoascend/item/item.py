import re
import nle.nethack as nh

from autoascend import objects as O
from autoascend.glyph import MON, WEA
from autoascend import jf_config


_GLOB_OBJS = None
_CORPSE_OBJ = None
_STATUE_OBJ = None
_EROSION_RE = re.compile(r'\b(thoroughly |very )?(?:rusty|corroded|burnt|rotted)\b')


def _text_erosion(text):
    if not text:
        return 0
    if 'rusty' not in text and 'corroded' not in text and 'burnt' not in text and 'rotted' not in text:
        return 0
    return max((3 if m.group(1) == 'thoroughly ' else 2 if m.group(1) == 'very ' else 1
                for m in _EROSION_RE.finditer(text)), default=0)


def _get_glob_objs():
    global _GLOB_OBJS, _CORPSE_OBJ, _STATUE_OBJ
    if _GLOB_OBJS is None:
        _GLOB_OBJS = frozenset((
            O.from_name("glob of gray ooze"),
            O.from_name("glob of brown pudding"),
            O.from_name("glob of green slime"),
            O.from_name("glob of black pudding"),
        ))
        _CORPSE_OBJ = O.from_name('corpse')
        _STATUE_OBJ = O.from_name('statue')
    return _GLOB_OBJS


class Item:
    # beatitude
    UNKNOWN = 0
    CURSED = 1
    UNCURSED = 2
    BLESSED = 3

    # shop status
    NOT_SHOP = 0
    FOR_SALE = 1
    UNPAID = 2

    def __init__(self, objs, glyphs, count=1, status=UNKNOWN, modifier=None, equipped=False, at_ready=False,
                 monster_id=None, shop_status=NOT_SHOP, price=0, dmg_bonus=None, to_hit_bonus=None,
                 naming='', comment='', uses=None, text=None):
        assert isinstance(objs, list) and len(objs) >= 1
        assert isinstance(glyphs, list) and len(glyphs) >= 1 and all((nh.glyph_is_object(g) for g in glyphs))
        assert isinstance(count, int)

        self.objs = objs
        self.glyphs = glyphs
        self.count = count
        self.status = status
        self.modifier = modifier
        self.equipped = equipped
        self.uses = uses
        self.at_ready = at_ready
        self.monster_id = monster_id
        self.shop_status = shop_status
        self.price = price
        self.dmg_bonus = dmg_bonus
        self.to_hit_bonus = to_hit_bonus
        self.naming = naming
        self.comment = comment
        self.text = text

        self.content = None  # for checked containers it will be set after the constructor
        self.container_id = None  # for containers and possible containers it will be set after the constructor

        self.category = O.get_category(self.objs[0])
        assert all((ord(nh.objclass(nh.glyph_to_obj(g)).oc_class) == self.category for g in self.glyphs))

    def display_glyphs(self):
        if self.is_corpse():
            assert self.monster_id is not None
            return [nh.GLYPH_BODY_OFF + self.monster_id]
        if self.is_statue():
            assert self.monster_id is not None
            return [nh.GLYPH_STATUE_OFF + self.monster_id]
        return self.glyphs

    def is_unambiguous(self):
        return len(self.objs) == 1

    def can_be_dropped_from_inventory(self):
        # NetHack3.6.7 do.c:567-571 refuses worn accessories as well as
        # armor. An accessory merely wielded as a weapon is not worn.
        worn_accessory = (self.equipped and
                          self.category in (nh.AMULET_CLASS, nh.RING_CLASS) and
                          not re.search(r'\((?:weapon in |tethered weapon in |wielded)', self.text or ''))
        return not (
                worn_accessory or
                (isinstance(self.objs[0], (O.Weapon, O.WepTool)) and self.status == Item.CURSED and self.equipped) or
                (isinstance(self.objs[0], O.Armor) and self.equipped) or
                (self.is_unambiguous() and self.object == O.from_name('loadstone') and self.status == Item.CURSED) or
                (self.category == nh.BALL_CLASS and self.equipped)
        )

    def weight(self, with_content=True):
        if self.category == nh.COIN_CLASS:
            # hack.c inv_weight() / mkobj.c weight(): gold weighs (quan + 50) / 100, not 1 per coin
            return (self.count + 50) // 100
        return self.count * self.unit_weight(with_content=with_content)

    def unit_weight(self, with_content=True):
        if self.is_corpse():
            return MON.permonst(self.monster_id).cwt

        if self.is_possible_container():
            return 100000

        objs = self.objs
        o0 = objs[0]
        globs = _GLOB_OBJS
        if globs is None:
            globs = _get_glob_objs()
        if o0 in globs:
            assert self.is_unambiguous()
            return 10000  # weight is unknown

        weight = o0.wt if len(objs) == 1 else max((obj.wt for obj in objs))

        if self.is_container() and with_content:
            cwt = self.content.weight()
            if jf_config.BAG_OF_HOLDING and len(objs) == 1 and o0.name == 'bag of holding':
                # mkobj.c weight(): cursed 2x, blessed (x+3)/4, otherwise (x+1)/2
                cwt = cwt * 2 if self.status == Item.CURSED else \
                    (cwt + 3) // 4 if self.status == Item.BLESSED else (cwt + 1) // 2
            weight += cwt

        return weight

    @property
    def object(self):
        objs = self.objs
        if len(objs) != 1:
            raise AssertionError
        return objs[0]

    ######## WEAPON

    def is_weapon(self):
        return self.category == nh.WEAPON_CLASS

    def get_weapon_bonus(self, large_monster):
        assert self.is_weapon()

        hits = []
        dmgs = []
        for weapon in self.objs:
            formula = weapon.damage_large if large_monster else weapon.damage_small
            to_hit = 1 + weapon.hitbon
            if jf_config.SOURCE_WEAPON_DAMAGE:
                # Same public text erosion parser as armor below; greatest of
                # rust/corrosion, not their sum. NetHack3.6.7 obj.h:83-86 and
                # weapon.c:293-297,340-348. Artifact estimates stay separate.
                erosion = _text_erosion(self.text)
                dmg=WEA.expected_weapon_component(formula,self.modifier or 0,erosion)
                jf_config._source_weapon_component_uses=getattr(jf_config,'_source_weapon_component_uses',0)+1
                if erosion:jf_config._source_weapon_eroded_component_uses=getattr(jf_config,'_source_weapon_eroded_component_uses',0)+1
            else:
                dmg=WEA.expected_damage(formula)
                if self.modifier is not None:dmg+=max(0,self.modifier)
            if self.modifier is not None:to_hit+=self.modifier

            dmg += 0 if self.dmg_bonus is None else self.dmg_bonus
            to_hit += 0 if self.to_hit_bonus is None else self.to_hit_bonus

            dmgs.append(dmg)
            hits.append(to_hit)

        # assume the worse
        return min(hits), min(dmgs)

    def is_launcher(self):
        if not self.is_weapon() or not self.is_unambiguous():
            return False

        return self.object.name in ['bow', 'elven bow', 'orcish bow', 'yumi', 'crossbow', 'sling']

    def is_fired_projectile(self, launcher=None):
        if not self.is_weapon() or not self.is_unambiguous():
            return False

        arrows = ['arrow', 'elven arrow', 'orcish arrow', 'silver arrow', 'ya']

        if launcher is None:
            return self.object.name in (arrows + ['crossbow bolt'])  # TODO: sling ammo
        else:
            launcher_name = launcher.object.name
            if launcher_name == 'crossbow':
                return self.object.name == 'crossbow bolt'
            elif launcher_name == 'sling':
                # TODO: sling ammo
                return False
            else:  # any bow
                assert launcher_name in ['bow', 'elven bow', 'orcish bow', 'yumi'], launcher_name
                return self.object.name in arrows

    def is_thrown_projectile(self):
        if not self.is_weapon() or not self.is_unambiguous():
            return False

        # TODO: boomerang
        # TODO: aklys, Mjollnir
        return self.object.name in \
               ['dagger', 'orcish dagger', 'silver dagger', 'athame', 'elven dagger',   # (audit: real object names)
                'worm tooth', 'knife', 'stiletto', 'scalpel', 'crysknife',
                'dart', 'shuriken']

    def __str__(self):
        if self.text is not None:
            return self.text
        return (f'{self.count}_'
                f'{self.status if self.status is not None else ""}_'
                f'{self.modifier if self.modifier is not None else ""}_'
                f'{",".join(list(map(lambda x: x.name, self.objs)))}'
                )

    def __repr__(self):
        return str(self)

    ######## ARMOR

    def is_armor(self):
        return self.category == nh.ARMOR_CLASS

    def get_ac(self):
        assert self.is_armor()
        # NetHack3.6.7 hack.h:489-491 ARM_BONUS: greatest erosion, capped at
        # base protection, never subtracts enchantment and never stacks channels.
        return self.ac_for_object(self.object)

    def ac_for_object(self, obj):
        damage = _text_erosion(self.text)
        return obj.ac - (self.modifier if self.modifier is not None else 0) + min(damage, -obj.ac)

    ######## WAND

    def is_wand(self):
        return isinstance(self.objs[0], O.Wand)

    def is_beam_wand(self):
        if not self.is_wand():
            return False
        beam_wand_types = ['cancellation', 'locking', 'make invisible',
                           'nothing', 'opening', 'polymorph', 'probing', 'slow monster',
                           'speed monster', 'striking', 'teleportation', 'undead turning']
        beam_wand_types = [O.from_name(w, nh.WAND_CLASS) for w in beam_wand_types]
        for obj in self.objs:
            if obj not in beam_wand_types:
                return False
        return True

    def is_ray_wand(self):
        if not self.is_wand():
            return False
        ray_wand_types = ['cold', 'death', 'digging', 'fire', 'lightning', 'magic missile', 'sleep']
        ray_wand_types = [O.from_name(w, nh.WAND_CLASS) for w in ray_wand_types]
        for obj in self.objs:
            if obj not in ray_wand_types:
                return False
        return True

    def wand_charges_left(self, item):
        assert item.is_wand()

    @staticmethod
    def parse_charge_counts(uses):
        """Decode public counts; parser absence is '', not necessarily None."""
        if isinstance(uses, str) and re.fullmatch(r'\d+:-?\d+', uses):
            return tuple(map(int, uses.split(':')))
        if isinstance(uses, (tuple, list)) and len(uses) == 2 and all(type(v) is int for v in uses):
            return tuple(uses)
        return None

    def has_known_empty_charges(self):
        """Public (recharges:charges), including cancelled wands at -1."""
        counts = self.parse_charge_counts(self.uses)
        return self.category == nh.WAND_CLASS and counts is not None and counts[1] <= 0

    def is_offensive_usable_wand(self):
        if len(self.objs) != 1:
            return False
        if not self.is_ray_wand():
            return False
        if self.has_known_empty_charges():
            return False  # "(n:0)" -- known to be empty (the old 'no charges' test never matched)
        if self.objs[0] == O.from_name('sleep', nh.WAND_CLASS):
            return False
        if self.objs[0] == O.from_name('digging', nh.WAND_CLASS):
            return False
        return True

    ######## FOOD

    def is_food(self):
        if isinstance(self.objs[0], O.Food):
            assert self.is_unambiguous()
            return True

    def is_glob(self):
        # Public object type; globs use corpse spoilage, not ration handling.
        return self.category == nh.FOOD_CLASS and any(o.name.startswith('glob of ') for o in self.objs)

    def nutrition_per_weight(self):
        # TODO: corpses/tins
        assert self.is_food()
        return self.object.nutrition / max(self.unit_weight(), 1)

    def is_corpse(self):
        if self.category != nh.FOOD_CLASS:
            return False
        co = _CORPSE_OBJ
        if co is None:
            _get_glob_objs()
            co = _CORPSE_OBJ
        if self.objs[0] == co:
            assert self.is_unambiguous()
            return True
        return False

    ######## STATUE

    def is_statue(self):
        if self.category != nh.ROCK_CLASS:
            return False
        so = _STATUE_OBJ
        if so is None:
            _get_glob_objs()
            so = _STATUE_OBJ
        if self.objs[0] == so:
            assert self.is_unambiguous()
            return True
        return False

    ######## CONTAINER

    def is_chest(self):
        if self.is_unambiguous() and self.object.name == 'bag of tricks':
            return False
        assert self.is_possible_container() or self.is_container(), self.objs
        assert isinstance(self.objs[0], O.Container), self.objs
        return self.objs[0].desc != 'bag'

    def is_container(self):
        # don't consider bag of tricks as a container.
        # If the identifier doesn't exist yet, it's not consider a container
        return self.content is not None

    def is_possible_container(self):
        if self.category != nh.TOOL_CLASS or self.content is not None:
            return False
        objs = self.objs
        if len(objs) == 1 and objs[0].name == 'bag of tricks':
            return False
        for obj in objs:
            if isinstance(obj, O.Container):
                return True
        return False

    def content(self):
        assert self.is_container()
        return self.content
