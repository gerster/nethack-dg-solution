import re

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from .kernels import figure_out_monster_movement
from .. import utils
from ..exceptions import AgentPanic
from ..glyph import C, G, MON


class MonsterTracker:
    _UNSEEN_ATTACK = re.compile(r"\bIt (?:hits|bites|misses|just misses|stings|touches|butts|kicks|claws|"
                                r"thrusts|swings|lashes|squeezes|gores|pummels|scratches|stabs|zaps|casts|spits)")
    _ATTACKER_RE = re.compile(r'The ([a-z][a-z -]*?) (?:bites|hits|kicks|claws|stings|butts|touches|'
                              r'smites|scratches|lashes)!')

    def __init__(self, agent):
        self.agent = agent
        self._unseen_attack_turn = -10 ** 6
        self._shk_seen = {}   # (level key, y, x) -> last turn a shopkeeper stood there
        self.on_panic()

    def on_panic(self):
        self.agent.last_bfs_step = -1
        self._last_glyphs = None
        self.peaceful_monster_mask = np.zeros((C.SIZE_Y, C.SIZE_X), bool)
        self.monster_mask = np.zeros((C.SIZE_Y, C.SIZE_X), bool)

    def take_all_monsters(self):
        from ..command_protocol import at_command_boundary
        if not at_command_boundary(self.agent):
            raise AgentPanic('Monster query refused: another native prompt owns input')
        if utils.any_in(self.agent.glyphs, G.SWALLOW):
            return {}
        with self.agent.atom_operation():
            self.agent.step(A.Command.WHATIS, iter(['M']))
            if 'No monsters are currently shown on the map.' in self.agent.message:
                return {}
            # (bug fix 2026-09-29) list.index raises ValueError, not IndexError, and pager.c also says 'Monsters currently
            # shown near you:' -- take any header line, else a normal panic (6 uncaught ValueErrors in disc6/7)
            index = next((i for i, l in enumerate(self.agent.popup) if 'currently shown' in l), None)
            if index is None:
                raise AgentPanic(f'monster list not found: {self.agent.message[:60]!r} {self.agent.popup[:2]!r}')
            regex = re.compile(r"^<(\d+),(\d+)>  ([\x00-\x7F])  ([a-zA-z-,' ]+)$")

            monsters = {}
            # Retain exact public query rows for exceptional-path diagnosis.
            self._last_public_monster_rows = tuple(self.agent.popup[index + 1:])
            for line in self.agent.popup[index + 1:]:
                r = regex.search(line)
                assert r is not None, line
                x, y, char, name = r.groups()
                y, x = int(y), int(x) - 1

                # char_on_map = self.agent.last_observation['chars'][y, x]
                # assert ord(char) == char_on_map, (char, chr(char_on_map))

                monsters[y, x] = name
        return monsters

    def _get_current_masks(self):
        new_monster_mask = utils.isin(self.agent.glyphs, G.MONS, G.INVISIBLE_MON)
        new_monster_mask[self.agent.blstats.y, self.agent.blstats.x] = 0
        pet_mask = utils.isin(self.agent.glyphs, G.PETS)

        return new_monster_mask, pet_mask

    def update(self):
        fg = utils._FG
        ag = self.agent
        glyphs = ag.glyphs
        if (fg is not None and glyphs.flags.c_contiguous
                and self.monster_mask.flags.c_contiguous and self.peaceful_monster_mask.flags.c_contiguous
                and (self._last_glyphs is None or self._last_glyphs.flags.c_contiguous)):
            mon_mi, mon_ma, mon_lut = utils._resolve_isin_mask((G.MONS, G.INVISIBLE_MON))
            shk_mi, shk_ma, shk_lut = utils._resolve_isin_mask((G.SHOPKEEPER,))
            bl = ag.blstats
            new_mm, new_pm, shk_coords, any_unseen, mm_changed, pm_changed, any_new_pm = fg.monster_tracker_step(
                glyphs, self._last_glyphs, self.monster_mask, self.peaceful_monster_mask,
                int(bl.y), int(bl.x), mon_mi, mon_ma, mon_lut, shk_mi, shk_ma, shk_lut,
                int(nh.GLYPH_INVISIBLE),
            )
            hallu = ag.character.prop.hallu
            if new_pm is not None and not hallu and not any_unseen and not (any_new_pm and ag.message):
                # Ultra-fast common path (~99% of steps): zero extra copies, zero Python grid scans
                self.monster_mask = new_mm
                self.peaceful_monster_mask = new_pm
                t = bl.time
                if shk_coords:
                    key = ag.current_level().key()
                    for sy, sx in shk_coords:
                        self._shk_seen[(key, sy, sx)] = t
                if ag.message and self._UNSEEN_ATTACK.search(ag.message):
                    self._unseen_attack_turn = t
                if mm_changed or pm_changed:
                    ag.last_bfs_step = -1
                if self._last_glyphs is None:
                    self._last_glyphs = glyphs.copy()
                else:
                    np.copyto(self._last_glyphs, glyphs)
                return

            # Rare branch (hallu, ambiguous movement -> take_all_monsters, unseen 'I', or attacker message)
            previous_monsters = self.monster_mask.copy()
            previous_peaceful = self.peaceful_monster_mask.copy()
            self.monster_mask = new_mm
            self.peaceful_monster_mask.fill(0)
            if not hallu:
                if new_pm is None:
                    all_monsters = self.take_all_monsters()
                    self.monster_mask, pet_mask = self._get_current_masks()
                    for (y, x), name in all_monsters.items():
                        if not (self.monster_mask[y, x] or pet_mask[y, x] or (y, x) == (
                                ag.blstats.y, ag.blstats.x)):
                            import json
                            ag.log('MONSTER list mismatch public ' + json.dumps({
                                'scope': 'public observations only',
                                'level': list(map(int, ag.current_level().key())),
                                'position': [int(ag.blstats.y), int(ag.blstats.x)],
                                'condition': int(ag.last_observation['blstats'][nh.NLE_BL_CONDITION]),
                                'mismatch_yx': [int(y), int(x)],
                                'listed_name': name, 'observed_glyph': int(ag.glyphs[y, x]),
                                'public_list_rows': list(getattr(self, '_last_public_monster_rows', ())),
                                'listed_observations': [{'position': [int(yy), int(xx)], 'name': label,
                                                        'glyph': int(ag.glyphs[yy, xx])}
                                                       for (yy, xx), label in all_monsters.items()]}, sort_keys=True))
                            raise AgentPanic('monsters differs between list and glyphs')
                        if 'peaceful' in name and not pet_mask[y, x]:
                            self.peaceful_monster_mask[y, x] = 1
                else:
                    self.peaceful_monster_mask = new_pm
            t = ag.blstats.time
            key = ag.current_level().key()
            for sy, sx in shk_coords:
                self._shk_seen[(key, sy, sx)] = t
            if ag.message and self._UNSEEN_ATTACK.search(ag.message):
                self._unseen_attack_turn = t
            if any_unseen:
                unseen = ag.glyphs == nh.GLYPH_INVISIBLE
                if t - self._unseen_attack_turn <= 20:
                    self.peaceful_monster_mask &= ~unseen
                else:
                    for (k, sy, sx), st in self._shk_seen.items():
                        if k == key and t - st <= 30:
                            near = np.s_[max(sy - 1, 0):sy + 2, max(sx - 1, 0):sx + 2]
                            self.peaceful_monster_mask[near] |= unseen[near] & self.monster_mask[near]
            m = ag.message or ''
            if m and self.peaceful_monster_mask.any():
                attackers = set(self._ATTACKER_RE.findall(m))
                if attackers:
                    y0, x0 = ag.blstats.y, ag.blstats.x
                    for y in range(max(y0 - 1, 0), min(y0 + 2, self.peaceful_monster_mask.shape[0])):
                        for x in range(max(x0 - 1, 0), min(x0 + 2, self.peaceful_monster_mask.shape[1])):
                            if self.peaceful_monster_mask[y, x] and MON.is_monster(ag.glyphs[y, x]) and \
                                    MON.permonst(ag.glyphs[y, x]).mname in attackers:
                                self.peaceful_monster_mask[y, x] = False
            assert (~self.peaceful_monster_mask | self.monster_mask).all()
            if not np.array_equal(previous_monsters, self.monster_mask) or \
                    not np.array_equal(previous_peaceful, self.peaceful_monster_mask):
                ag.last_bfs_step = -1
            if self._last_glyphs is None:
                self._last_glyphs = ag.glyphs.copy()
            else:
                np.copyto(self._last_glyphs, ag.glyphs)
            return

        previous_monsters = self.monster_mask.copy()
        previous_peaceful = self.peaceful_monster_mask.copy()
        new_monster_mask, _ = self._get_current_masks()

        if self._last_glyphs is None:
            new_peaceful_mons = None
        else:
            pea_mon = self._last_glyphs.copy()
            pea_mon[~self.peaceful_monster_mask] = -1
            agr_mon = self._last_glyphs.copy()
            agr_mon[~self.monster_mask | self.peaceful_monster_mask] = -1
            new_mon = self.agent.glyphs.copy()
            new_mon[~new_monster_mask] = -1
            new_peaceful_mons = figure_out_monster_movement(pea_mon, agr_mon, new_mon, max_radius=2)

        self.monster_mask = new_monster_mask
        self.peaceful_monster_mask.fill(0)
        if not self.agent.character.prop.hallu:
            if new_peaceful_mons is None:
                all_monsters = self.take_all_monsters()
                self.monster_mask, pet_mask = self._get_current_masks()  # glyphs can change sometimes after calling `take_all_monsters`
                for (y, x), name in all_monsters.items():
                    if not (self.monster_mask[y, x] or pet_mask[y, x] or (y, x) == (
                    self.agent.blstats.y, self.agent.blstats.x)):
                        import json
                        self.agent.log('MONSTER list mismatch public ' + json.dumps({
                            'scope': 'public observations only',
                            'level': list(map(int, self.agent.current_level().key())),
                            'position': [int(self.agent.blstats.y), int(self.agent.blstats.x)],
                            'condition': int(self.agent.last_observation['blstats'][nh.NLE_BL_CONDITION]),
                            'mismatch_yx': [int(y), int(x)],
                            'listed_name': name, 'observed_glyph': int(self.agent.glyphs[y, x]),
                            'public_list_rows': list(getattr(self, '_last_public_monster_rows', ())),
                            'listed_observations': [{'position': [int(yy), int(xx)], 'name': label,
                                                    'glyph': int(self.agent.glyphs[yy, xx])}
                                                   for (yy, xx), label in all_monsters.items()]}, sort_keys=True))
                        raise AgentPanic('monsters differs between list and glyphs')
                    if 'peaceful' in name and not pet_mask[y, x]:
                        self.peaceful_monster_mask[y, x] = 1
            else:
                self.peaceful_monster_mask = new_peaceful_mons
        # TODO: on hallu no monsters are peaceful

        # an unseen monster ('I': felt while blind, or an invisible one) next to where a shopkeeper stood in
        # the last 30 turns is presumed to be him -- neither attacked nor walked into (a move into an 'I'
        # attacks it). A yellow light blinded an XL8 in a shop doorway; it swung at the 'I' next to it:
        # 'It gets angry!', and the shopkeeper's magic missiles killed it. Never once an unseen monster
        # attacks us: presuming every 'I' near a recently seen peaceful (Mines gnomes are everywhere) left
        # five of 60 games answering 'It hits!' / 'It bites!' with nothing (invisible centaurs, blinding ravens).
        t = self.agent.blstats.time
        key = self.agent.current_level().key()
        for y, x in zip(*utils.isin(self.agent.glyphs, G.SHOPKEEPER).nonzero()):
            self._shk_seen[(key, int(y), int(x))] = t
        unseen = self.agent.glyphs == nh.GLYPH_INVISIBLE
        if self._UNSEEN_ATTACK.search(self.agent.message):
            self._unseen_attack_turn = t
        if t - self._unseen_attack_turn <= 20:
            self.peaceful_monster_mask &= ~unseen
        elif unseen.any():
            for (k, sy, sx), st in self._shk_seen.items():
                if k == key and t - st <= 30:
                    near = np.s_[max(sy - 1, 0):sy + 2, max(sx - 1, 0):sx + 2]
                    self.peaceful_monster_mask[near] |= unseen[near] & self.monster_mask[near]

        # (2026-10-10) a monster that attacks us is not peaceful, whatever we inferred before: hunt15 s10991's own
        # housecat went feral and bit it to death on Dlvl 1 while the bot, treating it as friendly, kept searching
        m = self.agent.message or ''
        if self.peaceful_monster_mask.any() and m:
            import re as _re
            # 'The X hits!' is an attack on us; 'The X hits the jackal.' is not (hunt16: a peaceful gnome lord lost its
            # mark and 'Really attack?' looped)
            attackers = set(_re.findall(r'The ([a-z][a-z -]*?) (?:bites|hits|kicks|claws|stings|butts|touches|'
                                        r'smites|scratches|lashes)!', m))
            if attackers:
                y0, x0 = self.agent.blstats.y, self.agent.blstats.x
                for y in range(max(y0 - 1, 0), min(y0 + 2, self.peaceful_monster_mask.shape[0])):
                    for x in range(max(x0 - 1, 0), min(x0 + 2, self.peaceful_monster_mask.shape[1])):
                        if self.peaceful_monster_mask[y, x] and MON.is_monster(self.agent.glyphs[y, x]) and \
                                MON.permonst(self.agent.glyphs[y, x]).mname in attackers:
                            self.peaceful_monster_mask[y, x] = False
        assert (~self.peaceful_monster_mask | self.monster_mask).all()
        # Monster-list inspection can build a BFS during this same input step.
        # Its result must not survive a changed blocker classification.
        if not np.array_equal(previous_monsters, self.monster_mask) or \
                not np.array_equal(previous_peaceful, self.peaceful_monster_mask):
            self.agent.last_bfs_step = -1
        self._last_glyphs = self.agent.glyphs.copy()
