"""Depth-first plan for the BALROG progression score.

The episode score is the best milestone ever reached (death costs nothing):
depth dominates (Dlvl 12 = 0.21, Dlvl 20 = 0.38, Dlvl 25 = 0.47) and stepping
into the Quest home through the magic portal on Dlvl 11-16 is worth 0.366 on
its own. So instead of AutoAscend's Mines/Sokoban tour, this plan:

  * explores the first levels fully while under-levelled (items, XP),
  * then dives the Dungeons of Doom by the nearest '>' / trap door / hole,
  * on the Quest portal level (announced by a telepathic message) sweeps the
    candidate rooms until the hidden portal fires, then walks back out,
  * and keeps diving afterwards.

The plan is a restartable loop of short tasks: fights, eating, prayer etc.
preempt it at any step, so all decisions are re-derived from game state.
"""

import functools
import contextlib
import json
from .tool_equipment import temporary_equipment
import os
import re

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A
from scipy import ndimage

from . import objects as O

_PICK_AXE_OBJ = None
_MATTOCK_OBJ = None


def _init_dig_objs():
    global _PICK_AXE_OBJ, _MATTOCK_OBJ
    if _PICK_AXE_OBJ is None:
        _PICK_AXE_OBJ = O.from_name('pick-axe')
        _MATTOCK_OBJ = O.from_name('dwarvish mattock')
    return _PICK_AXE_OBJ, _MATTOCK_OBJ

from . import jf_config, jf_log, power, utils, valley
from .castle_logic import CastlePassage
from .character import Character
from .exceptions import AgentChangeStrategy, AgentFinished, AgentPanic
from .glyph import C, G, MON, SS, Hunger
from .level import Level
from .item import Item, flatten_items, find_equivalent_item
from .strategy import Strategy

ROOM_FLOOR = frozenset({SS.S_room, SS.S_darkroom})
PLAIN_FLOOR = frozenset({SS.S_room, SS.S_darkroom, SS.S_corr, SS.S_litcorr})
WET = frozenset({SS.S_pool, SS.S_water, SS.S_lava})
CORRIDORS = frozenset({SS.S_corr, SS.S_litcorr})
DOORWAYS = frozenset({SS.S_ndoor}) | G.DOORS
FALL_TRAPS = frozenset({SS.S_trap_door, SS.S_hole})
PORTAL = frozenset({SS.S_magic_portal})

GEHENNOM = 1
MAIN_LINE = (Level.DUNGEONS_OF_DOOM, GEHENNOM)

PORTAL_MESSAGES = ('telepathic message', 'pleading for help', 'demanding your attendance')

# XP gate: while XL < REQUIRED_XL[depth of the next level], the current level is explored
# fully first (items + XP), within FULL_EXPLORE_TURNS. Dlvl 1-4 are always explored fully.
# Deeper than the table: the last entry applies.
REQUIRED_XL = {2: 99, 3: 99, 4: 99, 5: 99, 6: 6, 7: 7, 8: 8, 9: 8, 10: 9, 11: 9, 12: 10}
# trap doors and holes can drop several levels at once
TRAPDOOR_LOOKAHEAD = 3
# rest (search) to this fraction of max HP before taking a way down (astra: 95-100%)
REST_BEFORE_DESCEND = 0.95   # astra left a level at >= 95% HP on 97% of descents
# rest (search) whenever below this and nothing hostile is in view (astra guard.py: 2/3)
REST_BELOW = 0.66
# Dwarves and gnomes find nearly every Mines inhabitant peaceful: bank Mines' End depth
# (Dlvl 10-13, up to 0.26) safely before the main-dungeon dive.
MINES_ROUTE = True
MINES_BRANCH_MAX_DEPTH = 4     # the Mines branch staircase is on Dlvl 2-4
MINES_MIN_LEVELS = 8           # dungeon.def: the Mines have 8-9 levels, Mines' End is the last
# XP gate inside the Mines: before going to Mines level k, explore the current level fully while
# XL < MINES_REQUIRED_XL[k] (hostile orcs/ants there are the XP). Empty = no gate.
MINES_REQUIRED_XL = {}
# astra: retreat onto Elbereth at 45-65% HP, rest there with searches, never attack from it
# hand-over from AutoAscend's levelling tour to the dive
DIVE_XL = int(os.environ.get("JF_DIVE_XL", 8))   # (ours) env switch
DIVE_TURN = int(os.environ.get("JF_DIVE_TURN", 10 ** 9))   # (ours) env switch: dive at this turn whatever the XL
ELBERETH_REST_BELOW = 0.4
ELBERETH_REST_UNTIL = 0.85
# breathers, spitters and casters: Elbereth doesn't stop them hurting you from a distance
# monmove.c onscary(): never scared by Elbereth (besides @, minotaurs, shopkeepers/guards/priests at home, peacefuls)
ONSCARY_IMMUNE = frozenset({'Wizard of Yendor', 'Angel', 'Death', 'Famine', 'Pestilence'})
# monmove.c:142 and mondata.h:30-31 exempt lawful minion species, not just
# Angels. An omitted Aleax attacked while we waited on Elbereth.
LAWFUL_WARD_IMMUNE = frozenset({'Aleax', 'Archon', 'couatl', 'ki-rin'})
RANGED_MONSTERS = frozenset((
    'winter wolf cub', 'winter wolf', 'hell hound pup', 'hell hound', 'red naga', 'black naga',
    'golden naga', 'guardian naga', 'cobra', 'lich', 'demilich', 'master lich', 'arch-lich',
    'kobold shaman', 'orc shaman', 'gnomish wizard', 'energy vortex', 'yellow light', 'black light',
    'mind flayer', 'master mind flayer', 'titan', 'couatl', 'ki-rin', 'Aleax', 'Angel',
    'nalfeshnee', 'pit fiend', 'balrog', 'djinni', 'storm giant'))
# monst.c: the AT_GAZE attackers (a gaze reaches us on Elbereth; the floating eye's is passive only)
STALL_DIG_TURNS = int(os.environ.get('JF_STALL_DIG_TURNS', 1500))   # 0 = off (overnight test: 1500)
_GAZE_MONSTERS = frozenset(('pyrolisk', 'beholder', 'Archon', 'umber hulk', 'Medusa', 'Baalzebub'))
# XP farm: under-levelled on a fully explored level, wait on the up staircase (escape route)
# for random spawns instead of descending. 0 disables.
FARM_TURNS = 0
# retreat: below this HP fraction, with prayer/Elbereth unavailable, climb the up stairs if close
RETREAT_BELOW = 0.35
RETREAT_MAX_DISTANCE = 12
ARRIVAL_WATCH_TURNS = 30       # how long after arriving a crowd still sends us back up
# ...or when this fraction of max HP was lost within RETREAT_WINDOW turns
RETREAT_FAST_LOSS = 0.3
RETREAT_WINDOW = 3
# arrival check: back up the stairs at once into a crowd (a b1 dive died 12 turns after walking
# onto Dlvl 12 among a leocrotta, ogre king, soldier ants, killer bee, Woodland-elf, ...)
CROWD_SIZE = 3
CROWD_RADIUS = 6
SCOUT_RADIUS = 12   # (ours) JF_SCOUT
BOSS_MONSTERS = ('minotaur', 'ettin', 'titan', 'lich', 'demilich', 'master lich', 'arch-lich',
                 'purple worm', 'green slime', 'cockatrice', 'Olog-hai', 'ogre king', 'soldier',
                 'sergeant', 'lieutenant', 'captain', 'mind flayer', 'master mind flayer',
                 'energy vortex', 'black dragon', 'red dragon', 'white dragon', 'blue dragon',
                 'green dragon', 'yellow dragon', 'orange dragon', 'silver dragon', 'gray dragon')
ARRIVAL_RETREAT_REST = 150     # turns to wait upstairs before trying that staircase again
# ARRIVAL_FIX: the crowded-arrival retreat almost never fired (31 retreats in 2678 dive stairs descents over
# base/base2/base3/dsafe runs). descend() recorded the arrival AFTER agent.move('>'), but move() ends an atomic
# operation whose update_state() runs the preempt checks, so anything preempting on arrival (fight2 with monsters
# in view: exactly a crowd) raised AgentChangeStrategy out of move() and the arrival was never recorded
# (base3-jf14 s7: down the stairs to Dlvl 10 into Green-elves, a Grey-elf and a straw golem, dead 3 turns later,
# no retreat). And the '<' we arrive on shows us, not the stairs, so the retreat found no up staircase either.
# With the fix: the arrival is recorded by update() from a pending note taken before the move, and the square
# we arrived on counts as the up staircase.
# ON (train 3): castle A034 v3 (74ed55b), bug B005: the crowded-arrival retreat fired 31 times in 2678 stair descents
ARRIVAL_FIX = True
FULL_EXPLORE_TURNS = 2500      # per level, while under-levelled
PORTAL_SWEEP_TURNS = 3000      # per portal level visit
STUCK_EXPLORE_TURNS = 4000     # searching for a hidden way down before trying other things
# Digging down (pick-axe, or a wand of digging): a few turns per level instead of hundreds spent
# finding the '>', and the only way past Medusa's island without levitation (4 of 8 s4 dives ended
# on her level, walking into the water). A '>' this close is still taken (it keeps an up staircase
# under us on arrival).
DIG_STAIRS_RADIUS = 8
# Dig before fighting: fight2 engages anything within 7 squares, but a hole takes a dwarf only 3-4 dig
# steps and a monster interrupts the dig only once it attacks or first comes into view (monmove.c
# disturb, mhitu.c): with no hostile within DIG_FIRST_RADIUS, keep digging out instead.
DIG_FIRST = True
DIG_FIRST_RADIUS = 2
DIG_FIRST_MIN_HP = 0.35
# Elbereth before each dig step when hostiles are in view: a monster that respects it neither attacks
# nor, on first sight, interrupts the dig (monmove.c disturb() checks onscary). Digging the pit wipes it
# (dig.c del_engr_at), so it is engraved again from inside the pit (can_reach_floor allows it there).
# The early dig-dive deaths are crowd landings: ogre lord + owlbear, titan + warhorse, soldier ants...
ELBERETH_DIG = False
# dig under Elbereth: engrave before digging when an Elbereth-respecting hostile is within ELBERETH_DIG_RADIUS,
# and keep digging (not fighting) while every monster within DIG_FIRST_RADIUS respects it; after
# SHELTERED_DIG_STUCK turns on one level (and nothing hurting us) dig regardless
SHELTERED_DIG = True
SHELTERED_DIG_STUCK = 200
# engrave Elbereth before every hole, monsters in view or not (CleverShovel's Archeologist dig-dive, 0.41):
# whatever arrives during the ~4 dig turns then can't melee us
ELBERETH_ALWAYS = False
ELBERETH_DIG_RADIUS = 6
# DIG_ESCAPE: with a digging tool, the hole is the way out of nearly every fight above the castle. In the 90
# HEAD baseline games (base-*), 20 of the 34 tool dives whose castle depth is known died above it. Most of
# them fought instead of digging:
#  * ravens on Medusa-3 (7 games). Every square of its arrival island borders water, and dig_first
#    accepted only dry squares, so fight2 took over; the ravens blind you and swarm.
#  * snakes and cobras on Medusa-4. The cobra counted as 'ranged', which blocked sheltered digging.
#  * the titan on Medusa-2. Titans cast only in melee range (buzzmu() does nothing for AD_SPEL), and
#    there Elbereth stops them.
#  * a treasure zoo, and landing in a crowd.
# With DIG_ESCAPE:
#  * dig_first judges our square by the level's driest square, like try_dig_down;
#  * only an ADJACENT @ or minotaur (onscary() ignores Elbereth for them) makes us fight instead;
#  * there is no HP floor (emergency prayers preempt dig_first anyway);
#  * Elbereth is engraved before every dig step on Medusa's level (hidden snakes, 30 fast ravens);
#  * digging the pit erases the engraving (maketrap -> unearth_objs -> del_engr_at), so the engrave cap is
#    counted separately before and after the pit. A dust Elbereth gets a typo 28% of the time (engrave.c:
#    1 in 25 per letter), so 3 tries per square left about 1 hole in 5 finished with no Elbereth
#    (base-jf25 s0: bitten to death in its pit on Medusa-4).
# ON (train 2): dive-safety A2, 45 games divergence +0.65; Medusa-4 3-4/7 vs 1/7, Medusa-3 2/7 vs 0/7
DIG_ESCAPE = True
ELBERETH_TRIES_ESCAPE = 4      # engravings per square and dig phase (before / after the pit)
ELBERETH_TRIES_BLIND = 6       # the same while blind, each after being hurt since the last one
# DIVE_REST: a digger rests only below DIG_REST_BELOW, never to 95% before stairs, never while its pit is
# half dug, and on Elbereth. At XL 8 HP comes back at 1 per 5 turns (allmain.c), and the deep rests were
# fatal:
#  * base-jf25 s3 rested at 61% in its pit, 4 dig turns from the hole, and met a dwarf mummy and a xorn;
#  * base-jf25 s13 rested 180 turns at a '>' on Dlvl 14 (soldier ant, yellow light, fire vortex);
#  * base-public s12 rested at 62% on Medusa's level (pit viper).
# ON (train 2): dive-safety A2
DIVE_REST = True
# Medusa's level: the first Dungeons-of-Doom level at depth >= 21 showing this many pool/water squares
# (Medusa's maps are ~70% moat; the castle comes later and is found undiggable). Shared with the castle work.
MEDUSA_MIN_DEPTH = 21
MEDUSA_WET_SQUARES = 30
# DIG_TRY_FIX: DIG_MAX_TRIES counts only applies that weren't interrupted. On jf27 s3 Dlvl 9 a bat interrupted
# all 20 applies ("You stop digging"), and a diggable level was marked undiggable.
# ON (train 2): dive-safety A2
DIG_TRY_FIX = True
DIG_MAX_APPLIES = 80           # hard cap on all applies on one level (interrupted ones included)
DIG_WALK_RADIUS = 6            # DIG_ESCAPE walks this far (BFS steps) to a square it can dig
MEDUSA_WALK_RADIUS = 30        # ... and this far on Medusa's level (ESCAPE_V2)
# ESCAPE_V2 (with DIG_ESCAPE): the refinements found after A2 (train 2):
#  * dig_first keeps acting while the escape applies. Returning after one action let one step of the strategy
#    underneath leak in before this hook fired again: fight2's swing from our fresh Elbereth (grind-combat's
#    HOLD_LOOP finding);
#  * an eel/kraken that wraps us drowns us with its next hit: Elbereth at once (monflee releases the hero);
#  * with monsters adjacent, engrave before walking to a dig square (a scared monster flees, not attacks);
#  * on Medusa's level walk up to MEDUSA_WALK_RADIUS to a dry dig square rather than gamble on a flood.
# ON (train 3): dive-safety A3, +0.233 pooled over 45 arm64 games vs base3arm, no new failure mode
ESCAPE_V2 = True
DIG_ESCAPE_ACTIONS = 40        # dig_first's escape acts at most this often per activation (see dig_first)
MEDUSA_REROLL_WET = 2          # stranded where every square has this many moat neighbours: climb and re-fall
MEDUSA_REROLLS = 3
# MEDUSA_SKIP (with DIG_ESCAPE): reroll from Medusa's level (also Medusa-3) once a dig there has flooded
# MEDUSA_SKIP_FLOODS times or the best square has MEDUSA_REROLL_WET moat neighbours; each hole dug from the level
# above skips Medusa's level 1 time in 4 (see _medusa_reroll_stairs)
MEDUSA_SKIP = False
MEDUSA_SKIP_FLOODS = 1
MEDUSA_SKIP_REROLLS = 8
MEDUSA_SKIP_FIRST = False      # on Medusa-3 (ravens) reroll at once, before any dig, while the '<' is close
MEDUSA_SKIP_FIRST_STEPS = 4
# DROWN_GUARD (with DIG_ESCAPE): a hole that fills with water drops us into it, and we crawl out only to a free
# adjacent land square (trap.c drown -> hack.c crawl_destination: no monster on it, no diagonal squeeze); with none
# we drown on the spot. base3 lost 7 Medusa digs this way ('You sink like a rock', no 'try to crawl out'). Dig a
# wet square only with DROWN_GUARD_EXITS such squares around it: walk to one if the ground is the problem, wait
# on Elbereth up to DROWN_GUARD_WAIT turns if monsters are.
DROWN_GUARD = False
DROWN_GUARD_EXITS = 2
DROWN_GUARD_WAIT = 15
# DIG_WAND_ESCAPE (with DIG_ESCAPE): a known wand of digging, zapped down, holes the floor at once (zap.c
# zap_dig -> dighole: one flood roll, no pit phase). Used where the pick-axe can't work -- an adjacent @, or
# bitten with no Elbereth to be had -- and on Medusa's wet islands. (power: 4% of XL-8 castle arrivals carry
# one, 13% at XL 10; try_dig_down only ever zapped it with no pick-axe in the pack.)
# ON (train 2): dive-safety A2
DIG_WAND_ESCAPE = True
# WAND_FIRST (with DIG_WAND_ESCAPE): with hostiles in view, zap a known wand of digging down on a dry square
# before digging with the pick (instant hole), and as the escape of a dive that has only the wand
# ON (train 3): harness Big Room with a wand only 7/7 vs 5/7; inert without a known wand of digging
WAND_FIRST = True
# Resting to 95% on a deep level lets its monsters come to us (an s7 dig-dive rested for 150 turns on
# Dlvl 15 until a leocrotta took it to 2 HP): with a digging tool, rest only below this.
# arc-early-dig (daglar c131c7c EARLY_DIG_XL 3; Komershan/DT6A 5): an Archeologist starts with a pick-axe
# and leaves the Dlvl-1 grind for the dig-dive at this XL, keeping the pick through the tour. Random
# monsters are capped at difficulty (level_difficulty() + u.ulevel) / 2 (makemon.c mkclass/rndmonst), so a
# low-XL digger meets weaker ones; a sheltered hole costs a few turns per level. None: DIG_DIVE_XL.
ARC_DIG_DIVE_XL = 3
DIG_REST_BELOW = float(os.environ.get("JF_DIG_REST", 0.6))   # (ours) env switch
DIG_MAX_TRIES = 20             # applies on one level without falling through: floor can't be holed
# A cursed pick-axe digs like any other (dig.c: the curse only matters on the Plane of Earth); applied, it
# welds to the hand, which a dig-dive can live with. Without this, the first apply of an unidentified cursed
# pick welded it, digging_tool() then rejected it as CURSED and the dive went looking for another tool
# (eg-trip5 public seed 3: 'The pick-axe welds itself to your hand!' -> 'no digging tool at depth 1: early
# detour to the Mines' -> killed at XL 6 on Mines 1, 0.037; the same seed without the trip scored 0.507).
# A known-cursed mattock is still refused unless it is already welded: it takes both hands, leaving none
# to engrave Elbereth with (agent.hands_welded).
# ON (train 2): 56 of 74 games that welded a pick never dug again (0.163 vs 0.411)
CURSED_PICK_OK = True
# A dig try leaves a pit (dig.c: effort > 50 makes it and ends the occupation; the next apply digs on from
# inside it to a hole). Once a #terrain check had shown that pit on our square, the square no longer counted
# as plain floor and try_dig_down walked off to dig a fresh pit next door -- 'You are still in a pit', a
# panic, another forced #terrain that recorded the new pit... A jf25 s12 digger marched pit by pit across
# Dlvl 4-11, 20 tries per level, marked each one undiggable and took the stairs (~1000 turns a level; dead
# on Dlvl 12 at T29790). A pit under us is where the hole gets finished.
DIG_IN_PITS = True
PITS = frozenset({SS.S_pit, SS.S_spiked_pit})
# The budgets and task checks in plan_step (FULL_EXPLORE_TURNS, DWARF_SEARCH_TURNS, STUCK_EXPLORE_TURNS, the
# tool quest's stuck test...) only run between tasks, and one exploration run can last thousands of turns (public
# s9: a 2500-turn 'explore fully' budget overrun by 800). With EXPLORE_BUDGETS a dive exploration hands control
# back once its budget is spent, and at least every EXPLORE_REPLAN_TURNS turns.
# ON (train 2): robustness b2 guard 0.3480 vs 0.3479; +0.38 over the 4 games it fired in (b1)
EXPLORE_BUDGETS = True
EXPLORE_REPLAN_TURNS = 500
# standing on a known trap door that didn't trigger, press '>' (the dive asserted in a loop there before)
TRAPDOOR_PLUNGE = True
FETCH_TOOL_TURNS = 3000        # budget for walking back to a pick-axe the tour dropped
# Dwarves carry a pick-axe or a mattock 37.5% of the time (makemon.c) and are peaceful to a dwarf:
# with no digging tool yet, the dive kills the peaceful dwarves it meets in the Mines (never in
# Minetown: the Watch). Each kill costs Luck -1 half of the time, so prayer waits 600 turns per kill.
DWARF_HUNT = True
DWARF_HUNT_MAX_KILLS = 6
HUNT_IN_TOUR = False           # the tour hunts too (in the Mines) from HUNT_MIN_XL
HUNT_MIN_XL = 8
# With a digging tool the dive is a few turns per level and XL matters much less (s7 public seed 10:
# Dlvl 4 -> 26 in ~200 turns of digging, past Medusa): dive as soon as one is in hand from this XL,
# and keep one during the tour (it drops them for lighter loot).
# train 3 (early-game A027): a tool holder dives at XL 7 (public +0.056; 45 games neutral; grind losses 10 -> 5)
DIG_DIVE_XL = 7
KEEP_TOOL_IN_TOUR = False
# A planned dive (the XL or tool trigger, never a rescue) waits until this many turns have passed since the last
# prayer (0: off), so the emergency HP prayer is there on the way down: it needs the prayer timeout <= 200
# (pray.c), and the timeout is rnz(350) right after a prayer. eg-t2glh7 XL-7 tool dives whose first dig came
# < 800 turns after a prayer: 4 of 12 died above Dlvl 20 (Dlvl 10-17 crowds: soldiers and killer bees, elves, a
# centaur's wand of fire), mean 0.414; >= 800 turns: 0 of 13, mean 0.513. base/base2 XL-8 dives: 28% vs 14%.
# ON (train 3.1, early-game A044/A049): a tool holder digs only >= 800 turns after its last prayer; A049 0.399 vs base4 0.378, mid-dive deaths 1/32 vs 4/37
DIVE_PRAYER_GAP = 800
# ...and (DIVE_PRAYER_FOOD) not Hungry or carrying DIVE_PRAYER_FOOD_MIN nutrition: an HP prayer made while only
# Hungry fixes the HP but not the hunger (pray.c fix_worst_trouble: Hungry is a minor trouble) and restarts the
# clock, so the next hunger prayer is ~1100 turns away (rescue, ledger F032: 20-35 faints). The wait is capped at
# DIVE_PRAYER_MAX_WAIT turns (a Hungry grinder with no food would otherwise wait through every prayer cycle).
DIVE_PRAYER_FOOD = False
# ...only when a digging tool is already in hand (the dive digs at once). A tool-less dive heads for the Mines camp
# for thousands of turns, so its wait only reshuffles the hunt: eg-dpg lost 3 XL-8 tool-less dives that way.
# ON (train 3.1): the wait only with a digging tool in hand (A044)
DIVE_PRAYER_TOOL_ONLY = True
DIVE_PRAYER_FOOD_MIN = 400
DIVE_PRAYER_MAX_WAIT = 2500
# DIVE_START_HP: a planned dive (the XL or tool trigger, never a rescue) starts with at least this fraction of max HP
# (0: off); below it the grind goes on (and rests as usual) for up to DIVE_START_HP_WAIT turns. base5-8 dives that
# started below 50% HP all died within 300 turns (3 of 3: base6-8 jf14 s8 dove at 32/74 right after a hunger prayer
# and died on Dlvl 3 116 turns later), 50-80% scored 0.397 (13 dives), 95%+ 0.475 (269)
# t35: jf16 s1 0.507 -> 0.075 -- the 'wait' is the grind, which fought on from 66/84 to 11/84 and prayed at gap 607;
# a version would have to rest -- off
DIVE_START_HP = 0
DIVE_START_HP_WAIT = 300
# The portal sweep (Home 1 = 0.366) costs ~1500 turns of exploring the level; digging reaches
# Dlvl 20+ (0.38+) within a few hundred turns, so no sweep while holding a digging tool.
SWEEP_WITH_TOOL = False
# Tool run (off: None): end the tour's Dlvl 1 grind at this XL instead of XL 8 and head for the Mines
# to take a dwarf's pick-axe (HUNT_MIN_XL / DIG_DIVE_XL follow it). The XL 5-8 grind is where unseen
# games starve (9 of 30 died on Dlvl 1 at XL 3-7).
TOOL_RUN_XL = None
# Rescue dive: a failed prayer during the Dlvl 1 grind leaves the god angry and the game starving (92
# past games: median survival ~1,050 turns after the first failure, 24 of 40 first failures on Dlvl 1).
# Such a game dives at once: down the Mines (peaceful to a dwarf; Mines' End is Dlvl 10-13, 0.13-0.26),
# hunting dwarves on the way, digging in the main dungeon if it gets a pick-axe. Fires only in games
# that are otherwise lost.
RESCUE_DIVE = True
# The same later in the tour: a prayer failed (the god is angry or Luck < 0, so no more hunger prayers)
# and the character is Weak with nothing to eat. The tour would starve on the spot (a clock-jf6 XL8
# starved in the Mines 1700 turns after an unlucky prayer); the dive at least banks depth on the way.
LATE_RESCUE = True
# rescue dives take the main-dungeon stairs (not the Mines route): see should_dive
RESCUE_MAIN_DUNGEON = True
# Experiment: skip the Dlvl 1 grind altogether (38% of unseen games are lost there: prayer failures,
# fainting deaths) and dive from EARLY_DIVE_TURN on the rescue route -- down the Mines (peaceful to a
# dwarf), hunting dwarves for a pick-axe, digging the main dungeon once one is in hand. Even a failed
# early dive that reaches Dlvl 10-12 scores 0.13-0.21, above a grind death (0.02-0.07).
EARLY_DIVE = False
EARLY_DIVE_TURN = 1
# planned early dive from this XL (0: off): see should_dive
EARLY_DIVE_XL = 0
# Ditch the pet for the Dlvl 1 grind (off: experiment). On 15 unseen grinds the pet ate ~40% of the
# corpses (497 meals vs our 732) and made ~10% of the kills (no XP for us); food is what the grind runs
# out of (hunger prayers, their failures, starvation). Take it down to Dlvl 2 and come back up alone
# (a pet only follows when adjacent, and can't climb stairs on its own).
DITCH_PET = jf_config.DITCH_PET
DITCH_PET_AFTER = 300          # turns into the game (Dlvl 1 explored, its '>' known)
DITCH_PET_BUDGET = 300
DWARF_HUNT_TURNS = 400         # per level
# a dive leaving the Mines without a digging tool explores each Mines level (not Minetown) this long
# looking for dwarves before climbing on (about 2 dwarves per Mines filler level, 37.5% armed with one)
DWARF_SEARCH_TURNS = 300
# Tool quest: a tool-less dive stuck this deep with no way down (Medusa's water, half of all dives)
# has banked its depth, so the long trip back to the Mines for a dwarf's pick-axe can only add.
TOOL_QUEST_DEPTH = 18
TOOL_QUEST_STUCK_TURNS = 800
TOOL_QUEST_TURNS = 12000
# Early detour: a dive with no digging tool that is still shallow (it started in Sokoban or the main
# dungeon, never climbing out through the Mines) first visits Mines levels 1-3 for a dwarf's pick-axe:
# ~50% find one, and a digger's dive is worth ~+0.1 over a stairs dive.
EARLY_DETOUR = True
EARLY_DETOUR_DEPTH = 12
EARLY_DETOUR_MINES_LEVELS = 3
EARLY_DETOUR_TURNS = 2500
DWARF_NAMES = ('dwarf', 'dwarf lord', 'dwarf king')
# Gehennom (jf_config.GEHENNOM_DIVE): with neither prayer nor Elbereth there, a wand of digging zapped down is
# the one-turn escape from a monster we can't outfight, and it banks the next level. Which monsters count:
# the maze fillers' minotaurs (0-2 per level; 116 of 550 games that reached Dlvl 25+ in our runs died to one)
# and anything of level >= GEHENNOM_THREAT_LEVEL, plus the instadeath/brain/digestion attackers.
GEHENNOM_THREAT_LEVEL = 10
# Valley walk: attack only what blocks the next step while nothing hurts us (valley_sneak). At XL 10 (15
# valley-x10 seeds) it walked into the crowds and died after 116 turns on average, vs 537 fighting them
# (fight2) where they come, and neither variant got out; but with a strong kit (power agent: XL 14, gray
# dragon scale mail, speed boots) 4 of 12 got past the '>' with it and 0 of 5 without.
VALLEY_SNEAK = True
# The Valley's '<' is the lifeline: below VALLEY_RETREAT_BELOW of max HP (or VALLEY_CROWD_BELOW with
# CROWD_SIZE hostiles close) with a hostile near and the '<' within VALLEY_RETREAT_REACH steps, climb up to
# the castle's east edge, where Elbereth and prayer work; the castle mode (castle agent) rests there and
# comes back down through the trap door behind the castle's back door (dive.valley_retreats / _turn tell
# it we came up to heal). 15 of 15 valley-x10 seeds (XL 10, 99 HP, AC -2) died in the Valley without it,
# 3 of them swarmed at the landing spot (vampire bats, vampire lords in bat form, mummies, ghosts).
VALLEY_RETREAT = True
VALLEY_RETREAT_BELOW = 0.5
VALLEY_CROWD_BELOW = 0.75
VALLEY_RETREAT_REACH = 15
# below REST_BELOW in the Valley, rest on the '<' when within VALLEY_REST_REACH steps, up to VALLEY_REST_UNTIL
VALLEY_REST_REACH = 25
VALLEY_REST_UNTIL = 0.9
# Below the Valley a digger rests only under this HP fraction (DIG_REST_BELOW elsewhere, and no 2/3-HP rest):
# a hole is ~5 turns and banks a level, while resting in place brings the level to us (a valley+1 dig-dive
# rested at 47% on Juiblex's level and was engulfed: 'You feel deathly sick' -- no prayer to cure it there)
GEHENNOM_DIG_REST_BELOW = 0.3
GEHENNOM_THREATS = frozenset(('minotaur', 'mind flayer', 'master mind flayer', 'cockatrice', 'chickatrice',
                              'green slime'))   # stoning and sliming: only prayer (none in Gehennom) cures them
# Gehennom: a scroll of scare monster on our square scares every monster but the temple priest, lawful minions,
# Riders and Rodney (monmove.c onscary: 'the scare monster scroll doesn't have any of the below restrictions'),
# so unlike Elbereth also in Gehennom and against @ and minotaurs; a scared monster neither attacks (dochug:
# !scared) nor stops our dig occupation (allmain monster_nearby: !onscary). When a fight goes badly (below
# GEHENNOM_SCARE_BELOW with a hostile adjacent, or GEHENNOM_SCARE_CROWD adjacent below GEHENNOM_SCARE_CROWD_BELOW)
# drop one (power.scare_scrolls) and hold on it: dig down from it, or in the Valley rest on it to
# GEHENNOM_SCARE_UNTIL. It stays behind (picked up again it turns to dust, pickup.c).
GEHENNOM_SCARE = False
GEHENNOM_SCARE_BELOW = 0.5
GEHENNOM_SCARE_CROWD = 2
GEHENNOM_SCARE_CROWD_BELOW = 0.8
GEHENNOM_SCARE_UNTIL = 0.9
# with no known scroll, drop every carried unknown scroll that may be scare monster (a gamble: ~35/1000 of
# random scrolls; power: a castle arrival carries 6-8 unknown types, ~25% that one is scare monster)
GEHENNOM_SCARE_GAMBLE = False
# SOKO_SCARE (2026-09-29, David): the same drop-and-hold in Sokoban, with KNOWN scare monster scrolls only (the label
# is learned from the prize square, sokoban.des, or a scroll that turned to dust). monmove.c onscary: only Rodney,
# minions, Angels, Riders and in-shop shopkeepers / in-temple priests ignore it; a scared monster doesn't melee
# (dochug !scared). Sokoban deaths it answers: leocrotta x2 (dev27), mumak, pony, pit viper (dev28).
SOKO_SCARE = True
# Valley camp: first stand on the '<' (1-13 steps from every landing square) and take the wanderers there, one
# group at a time, with the retreat up the '<' at hand; leave for the doors once no hostile has been in view for
# VALLEY_CAMP_QUIET turns and HP >= VALLEY_REST_UNTIL, or after VALLEY_CAMP_MAX turns.
VALLEY_CAMP = False
VALLEY_CAMP_QUIET = 60
VALLEY_CAMP_MAX = 800
# The Valley's graveyards (valley.GRAVEYARD, 122 squares) hold a sleeping undead on every square, and a
# Valkyrie's stealth keeps them asleep as we pass (monmove.c disturb: !Stealth). fight2 took on every one that came
# into view (sneak or not, once anything hurt us): a monster standing on a graveyard square counts for the fight
# only when it attacked us in the last VALLEY_ATTACKER_TURNS turns (its name in a hit/miss message); path
# blockers are the sneak's business. gg1 deaths clustered at the graveyards' columns (21-26, 39-48).
VALLEY_GRAVE_FILTER = False
VALLEY_ATTACKER_TURNS = 5
# --- dwarf hunt mechanics (pick-hunt) ---
# Every dwarf death is a pile to check, whoever killed it (us, the pet, fight2 finishing an angry witness), and
# at once: only the hunted target's pile was checked, 50 turns late (the fetch scan interval) -- base-jf26/14
# killed a dwarf in its tunnel on Mines 2, walked down to Mines 3, came back and found the pile 'unreachable'.
DWARF_PILES = False
# Prefer dwarves seen digging: standing on known rock or wall, or on a '#' in the Mines (the Mines have no
# corridors of their own: a '#' there is a dwarf's tunnel), or right after 'The dwarf wields a pick-axe!'.
# makemon gives a dwarf a pick 25% / a mattock 12.5% of the time; a digger has one for sure.
DIGGER_FIRST = False
# 'You hear crashing rock.' (a digging dwarf went through a wall on this level): search this level longer
CRASH_SEARCH_BONUS = 300
CRASH_SEARCH_MAX = 1500
# Alignment budget instead of a flat kill cap (3.6.6 source): hmon_hitmon wakes the dwarf -> setmangry
# (mpeaceful = 0, alignment -1) before any damage, so xkilled never takes the 'peaceful: Luck -1' branch;
# the kill costs adjalign(malign) = -12 (a coaligned peaceful's malign). Other peaceful humanoids in view
# turn hostile (-1 each; an angered dwarf we then kill costs its -12 too). A Valkyrie starts at alignment 0
# and it is capped at ALIGNLIM = 10 + turns/200 (hostile kills keep a grind near the cap); prayer fails
# below 0. So: ~7 kills at turn 20000, ~3 at 9000, 1 at 3000.
ALIGN_BUDGET = False
ALIGN_MARGIN = 5
# turns prayers wait after each dwarf we kill (assumed Luck -1; the Luck loss doesn't happen, see above)
KILL_PRAYER_HOLD = 600
# the Dlvl-1 grind (and the rest of the tour) hunts peaceful dwarves from this XL (0: off) and keeps the tool:
# dwarves spawn on Dlvl 1 from XL 7 (difficulty 4 <= (1 + XL) / 2); 51 of 90 baseline grinds heard one
# digging there ('You hear crashing rock.') and 5 of those dives still never got a tool
# train 3 (A027): the grind hunts dwarves from XL 5 on its Dlvl 2-3 grind levels
GRIND_HUNT_XL = 5
GRIND_HUNT_DIGGERS_ONLY = False
# the tool-less dive's Mines route explores Dlvl 2-4 only until the branch '>' is known (see _search_branch);
# the tour-mode pick trip (jf_config.PICK_TRIP_XL) too, through trip_branch_strategy
FAST_BRANCH = False
BRANCH_HIDDEN_TURNS = 500          # per level (0: off), see _search_branch
BRANCH_SEARCH_TURNS = 1500         # exploring one of Dlvl 2-4 for the branch before moving on (was FULL_EXPLORE_TURNS)
BRANCH_CLIMB_MAX = 3               # climb back from at most this many levels below Dlvl 4 (see _climb_back_for_branch)
BRANCH_CLIMB_TURNS = 1500          # per level, finding and taking its '<'
# BRANCH_FIX2 (off): climb back up to 3 levels from below Dlvl 4 while the branch search there isn't done (trap
# doors, holes, a candidate that was the main '>'), a 1500-turn branch search per level, and replanning
# ON (train 3): pick-fix2arm +0.017 over 45 arm64 games, no-tool dives 6 -> 4
BRANCH_FIX2 = True
# CLIMB_FIX (off): the branch climb takes only a '<' that leads (or may lead) to the level above -- never one known
# to go elsewhere: base4-jf14 s1 climbed Sokoban's '<' from Dlvl 7 and came straight back down, every turn -- and
# each staircase at most BRANCH_STAIRS_CAP times; a branch '>' known on a level above with no known stairs there
# (we came down a hole) is climbed to: base4-jf14 s14 took the main '>' of Dlvl 4 instead and the climb back from
# Dlvl 5 brought it up again, 4 <-> 5 every turn
# ON (train 3.1, pick-hunt 7e4ac3f, B012): no climb-back ping-pong (Dlvl 7<->Sokoban, 4<->5); replays jf14 s1/s14
CLIMB_FIX = True
BRANCH_STAIRS_CAP = 3
# WAND_WAITS2 (off): WAND_FIRST's zap at any hostile in view waits too while the Mines route is pending (see
# _wand_waits); the zaps against an adjacent @ or when bitten with no Elbereth to be had stay
# ON (train 3.1): WAND_FIRST holds the digging-wand zap while the Mines route is pending (7 of 90 base4 tool-less dives zapped it at a distant hostile)
WAND_WAITS2 = True
# HIDDEN_SEARCH2 (off): the hidden-branch search searches from the squares next to the widest never-seen parts of
# the map first (see _search_toward_void), HIDDEN_SEARCH2_TURNS per level
HIDDEN_SEARCH2 = False
HIDDEN_SEARCH2_TURNS = 800
# Walk up to peaceful dwarves we see but can't reach: a digger inside its fresh tunnel (dark corridor squares
# aren't on our map) was dropped as unreachable. Crash-heard Mines levels gave 9 tools in 30 baseline visits,
# the rest 6 in 179, yet jf27/14 heard 53 crashes on Mines 2 in 3840 turns without one attack. Seeing the
# dwarf along a straight line proves the squares between aren't rock: they are marked walkable.
APPROACH_DWARVES = False
APPROACH_STEPS = 60                # approach moves per APPROACH_WINDOW turns on a level
APPROACH_WINDOW = 500
# LURE_DWARVES (off): throw at a peaceful dwarf in line but out of reach (see _lure)
LURE_DWARVES = False
LURE_RANGE = 7
# Minetown is Mines level 3 or 4 (dungeon.def minetn @ (3, 2)) and was only recognised by a shopkeeper in
# view: a hunt-v2 smoke replay (jf16/9) attacked a dwarf there first -- 'Halt! You're under arrest!', three
# watchmen killed ('You murderer!' x3: prayers held 3600 turns), fainted, killed by a fox. On Mines levels
# 3-4 hunt only once the other one is known to be the town, or this one looks like a filler: 500+ squares
# seen without a door, altar, fountain, shopkeeper, watchman or priest (500 squares: dropped, see _hunt_level_ok).
MINETOWN_GUARD = False
# A wand of digging doesn't fire on Dlvl 1-4 while the Mines route (a dwarf's pick) is pending: baseline jf27/4
# zapped from Dlvl 1 at dive start, fell past the branch level, gave the Mines up at Dlvl 5 and died tool-less
# on Dlvl 7 (4 of 62 regular dives zapped a wand early and dove without a pick: mean 0.18)
WAND_WAITS = False
# a tool-less dive gives the Mines route up after MINES_STUCK_TURNS on one level with its '>' cut off, instead of
# STUCK_EXPLORE_TURNS (4000) (walking through traps to it is robustness's TRAP_LAST_RESORT); and in the Mines a
# sleeping peaceful gnome boxing us in is attacked (see _clear_blocker)
MINES_UNSTUCK = False
MINES_STUCK_TURNS = 1500
# Mines camp: a tool-less dive doesn't leave the Mines. It sweeps Mines levels 1..MINES_CAMP_MAX_LEVEL (not
# Minetown) down and up, searching each visit CAMP_VISIT_TURNS for dwarves, for MINES_CAMP_TURNS in all; a
# failed prayer or the end of the budget sends it on down the Mines as before. Early-game measured the tool-less
# XL-8 phase: no deaths in 50k Mines turns, ~7% loss per 1000 turns back in the main dungeon without a tool,
# 0.3-0.7 tools per 1000 Mines turns; base2 had 15 tool-less dives in 75 games (mean 0.14).
# ON (train 2): with HUNT_V2 (pick-camp1); the camp ran in 12 dives and ended with a tool in 10
MINES_CAMP = True
MINES_CAMP_TURNS = 8000
# RETURN_FIX (off): return_to_main_dungeon also knows the up stairs by their recorded destination, and a dive
# boxed in with a digging tool digs sideways out (see _dig_out)
RETURN_FIX = False
DIG_OUT_REACH = 30                 # 'boxed in': the BFS reaches fewer squares than this ...
DIG_OUT_TURNS = 20                 # ... for this many turns
# The dive's first job on the level it starts from: a tool-less dive whose grind level held a digging dwarf
# (seen in rock, or 'You hear crashing rock.', within HOME_DIGGER_WINDOW turns) searches that level for it first,
# HOME_DIGGER_TURNS at most (0: off). Dwarves spawn on Dlvl 1 from XL 7; 51 of 90 baseline grinds heard one
# there, and base2-public s1/s8/s14 (tool-less dives) all had one on Dlvl 1 in the old base; hunt-v2 jf16/12
# watched a digger on Dlvl 1 for 2000 turns, then dove without a tool. Unlike GRIND_HUNT_XL it leaves the tour alone.
# ON (train 3): 600 turns; +0.035 over 45 arm64 games vs base3arm, no-tool dives 6 -> 4
HOME_DIGGER_TURNS = 600
# train 3.1: only fresh digger evidence (B012: stale 2000-4800-turn evidence on the GRIND_LEVELS level cost 5 tool-less dives in base4)
HOME_DIGGER_WINDOW = 300
MINES_CAMP_MAX_LEVEL = 4
CAMP_VISIT_TURNS = 400
CAMP_STAIRS_TURNS = 1000         # looking for the way on to the next camp level before turning around
# CAMP_FIX (off): town levels only on Mines 3-4 and not from a stair follower; camp stair timers reset per visit
# ON (train 3): with BRANCH_FIX2 (pick-fix2arm)
CAMP_FIX = True
# master switch for the hunt mechanics above (individual flags stay for ablations)
# ON (train 2): pick-camp1 45 games 0.393 vs 0.348, tool dives 85% vs 74%, no-tool dives 9 -> 5
HUNT_V2 = True


def _apply_dev_overrides():
    """Dev experiments only: JF_CFG='{"REQUIRED_XL": {...}, ...}' overrides the constants above.
    The arena never sets it, so submissions always run the defaults."""
    import json
    import os
    raw = os.environ.get('JF_CFG')
    if not raw:
        return
    for name, value in json.loads(raw).items():
        if name in ('REQUIRED_XL', 'MINES_REQUIRED_XL'):
            value = {int(k): int(v) for k, v in value.items()}
        if name in globals():
            globals()[name] = value


_apply_dev_overrides()
if HUNT_V2:
    DWARF_PILES = DIGGER_FIRST = ALIGN_BUDGET = FAST_BRANCH = APPROACH_DWARVES = MINETOWN_GUARD = WAND_WAITS = \
        MINES_UNSTUCK = True
    KILL_PRAYER_HOLD = 0


def _only_ranged_monsters():
    """Monsters fight2 never melees (passive damage): not the rest's to fight either."""
    from .combat.monster_utils import ONLY_RANGED_SLOW_MONSTERS
    return ONLY_RANGED_SLOW_MONSTERS


def _hold_loop(func):
    """HOLD_LOOP for one-action 'hold' strategies (Elbereth rest, demon vigil, faint guard).

    agent.preempt() re-runs the underlying strategy after a preempting body returns, and the upper hooks
    fire only on the next step's update: one step of a lower strategy always ran between two hold actions --
    an exploration move off the Elbereth (the IDLE guard re-engraved on a new square every turn, gc-idle
    public T10183-10185), or fight2's attack/throw from the square. With the flag the body repeats while the
    strategy's own condition holds, like fight2's loop; higher-priority preempts still interrupt it through
    their update hooks. Apply below @Strategy.wrap."""
    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        gen = func(self, *args, **kwargs)
        if not next(gen):
            yield False
            return
        yield True
        agent = self.agent
        while True:
            steps = agent.step_count
            try:
                next(gen)
            except StopIteration:
                pass
            # no step taken (e.g. an engrave that was refused): never spin
            # HOLD_LOOP_RESCUE: the loop only once a prayer has failed (the rescue dive), the tour unchanged
            looping = jf_config.HOLD_LOOP or ((jf_config.HOLD_LOOP_RESCUE or jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or jf_config.PF_PURE_RESCUE_V1) and agent.prayer_failed)
            if not looping or agent.step_count == steps:
                return
            gen = func(self, *args, **kwargs)
            if not next(gen):
                return
    return wrapper


class DiveLogic:
    def __init__(self, agent):
        self.agent = agent
        self.portal_level = None       # (dnum, lnum) of the Quest portal level
        self.visited_quest = False
        self.quest_arrival = None      # (y, x) of the portal on the Quest home level
        self.level_first_turn = {}     # level key -> turn first seen
        self.fully_explored = set()    # level keys explored to exhaustion
        self.sweep_started = None      # turn the current portal sweep began
        self.sweep_given_up = set()    # portal level keys whose sweep ran out of budget
        self._last_key = None
        self._last_task = None
        self.mines_done = False        # reached the bottom of the Mines, or gave the route up
        self._elbereth_resting = False
        self.diving = False
        self.dive_start_turn = None     # DIVE_TOOL_HUNGER_GAP: the turn the dive phase began (None: set by a scenario)
        self.rescue = False                # the dive began as a rescue from a failed Dlvl 1 grind
        self.pick_trip = False             # the grind's detour to the Mines for a pick-axe (PICK_TRIP_XL)
        self.undiggable = set()            # level keys where the floor is too hard to dig
        self._hp_history = []              # (turn, hp) of the last few turns
        self._status_logged = -1
        self._murder_turn = -1
        self._demon_vigil_until = -1       # turn until which a released water demon is kept off with Elbereth
        self._faint_start = None           # turn the current faint began (last awake observation)
        self._guard_weak_since = None      # turn the current Weak spell began (FAINT_GUARD_IDLE)
        self._guard_hold_until = -1        # keep holding the faint guard's Elbereth until this turn (IDLE)
        self._ranged_hit_turn = -10 ** 9   # last turn a missile, wand or ray hit us (RANGED_ON_ELB)
        self._hold_squares = set()         # (level key, y, x) where a hold (faint guard, Elbereth rest) stood
        self._last_update_turn = 0
        self.pet_seen = {}                 # level key -> last turn a pet glyph was in view
        self._last_pos = None              # (level key, (y, x)) at the previous update
        self._arrived = None               # (level key, turn) of the last stairs arrival
        self._arrival_pending = None       # ARRIVAL_FIX: (level key, '>' position, turn) of a stairs descent
        self._arrival_square = None        # ARRIVAL_FIX: (level key, position) of the '<' we arrived on
        self._crowd_retreats = {}          # ARRIVAL_FIX: (level key, '>' position) above -> crowd retreats taken
        self._avoid_stairs_until = {}      # (level key, (y, x)) -> turn: don't take this '>' before
        self._retreat_blocked_until = -1   # turn until which a failed retreat isn't retried
        self._dig_tries = {}               # level key -> pick-axe applies without falling through
        self._dig_blocked_until = -1       # turn until which applying the pick-axe isn't retried
        self._fetch = None                 # (level key, (y, x), turn started) of a known pick-axe
        self._fetch_given_up = set()       # (level key, (y, x)) of pick-axes not worth another trip
        self._fetch_scan_turn = -10 ** 9   # last turn the levels were scanned for pick-axes
        self._bad_dig_spots = set()        # (level key, (y, x)) where a boulder etc. blocks digging
        self._dead_traps = set()           # (level key, (y, x)) trap doors '>' didn't take us through
        self.tool_spots = set()            # (level key, (y, x)) where a pick-axe was dropped or seen
        self._dwarves_killed = 0
        self._spot_visits = {}             # (level key, (y, x)) -> go_to attempts
        self._climb_trap_tries = {}        # level key -> times traps were opened for a climb
        self._ditch_state = 0              # pet ditch: 0 idle, 1 down with it, 2 up without it, 3 over
        self._ditch_started = None
        self._hunting = False              # our last attack was on a peaceful dwarf
        self._hunt_started = {}            # level key -> turn the hunt began there
        self._search_started = {}          # level key -> turn the dwarf search began there
        self._quest_started = None         # turn the tool quest began
        self._quest_over = False
        self._quest_early = False          # the running quest is the early (shallow) Mines detour
        self._early_done = False
        self._valley_arrival = None        # turn we first stood in the Valley of the Dead
        self._valley_misplaced = False     # the Valley's '>' wasn't where valley.py puts it: search the usual way
        self._valley_undiggable_doors = set()  # door squares a pick-axe refused (dig them no more: search, kick)
        # climbs up the Valley's '<' to heal on the castle level (read by the castle mode: rest before coming back)
        self.valley_retreats = 0
        self.valley_retreat_turn = None
        self._valley_west = None           # westmost column reached in the Valley (progress log)
        self._valley_resting = False       # resting in the Valley until VALLEY_REST_UNTIL
        self._scare_spot = None            # (level key, (y, x)) where we dropped a scroll of scare monster
        self._scare_drop_turn = None       # turn of that drop (CASTLE_SCARE hold cap)
        self._not_scare_keys = set()       # scroll appearances a fake pile proved not to be scare monster
        self._scare_drops = 0
        self._hostile_seen_turn = -1       # last turn a hostile was in view (Valley camp)
        self._valley_camp_start = None     # turn the Valley camp on the '<' began
        self._valley_camp_done = False
        self._valley_attackers = {}        # monster name -> last turn it attacked us (Valley)
        self.castle = CastlePassage(self)  # castle_logic.py (jf_config.CASTLE_PASSAGE)
        self._dwarf_seen = (None, [])      # (level key, [(y, x)]) of dwarf glyphs at the last update
        self._diggers = {}                 # level key -> {(y, x): turn} where a dwarf was seen digging
        self._crash_turn = {}              # level key -> last turn 'You hear crashing rock.'
        self._align_est = None             # estimated alignment record (ALIGN_BUDGET)
        self._approach_count = {}          # level key -> (window start turn, approach moves in that window)
        self._town_levels = set()          # Mines level keys where the Watch, a shopkeeper or a priest was seen
        self._visit_start = (None, 0)      # (level key, turn) we arrived on the current level
        self._branch_hidden = False        # FAST_BRANCH: Dlvl 2-4 explored without the branch, searching walls
        self._branch_search_start = {}     # level key -> turn the wall search for the hidden branch began there
        self._branch_trap_walk = set()     # level keys explored once more past their known traps
        self._branch_skip = set()          # (level key, (y, x)) candidate branch '>' we could not reach
        self._branch_reach = {}            # (level key, (y, x)) -> turn we began trying to reach it
        self._climb_start = {}             # level key -> turn we began climbing back from it for the branch
        self._climb_count = {}             # CLIMB_FIX: (level key, (y, x)) -> times the branch climb took that '<'
        self._camp_start = None            # MINES_CAMP: turn the camp began
        self._camp_over = False
        self._camp_dir = 1                 # sweep direction: +1 down, -1 up
        self._camp_visit = None            # (level key, turn we arrived) of the current camp visit
        self._camp_moves = {}              # (level key, direction) -> turn we began trying to leave that way
        self._boxed_since = None           # (level key, turn) we have been boxed in by peacefuls since
        self._boxed_dig = None             # (level key, turn) boxed in with a digging tool since (RETURN_FIX dig-out)
        self._dig_out_bad = set()          # (level key, (y, x)) squares too hard to dig
        self._dig_out_block = -1           # turn until which the dig-out isn't retried (no direction to dig)
        self._home_search = {}             # level key -> turn the dive began searching it for its digger
        self.medusa_level = None           # level key of Medusa's level once seen (see MEDUSA_WET_SQUARES)
        self._pit_at = None                # (level key, (y, x)) of the pit we dug and still stand in
        self._dig_applies = {}             # level key -> all pick-axe applies (DIG_TRY_FIX)
        self._max_wet_cache = None         # (turn, level key, max_wet) for _dig_max_wet
        self._hurt_on_elbereth = -1        # last turn HP fell while we stood on an intact Elbereth
        self._medusa_rerolls = 0           # climbs off a wet Medusa islet to fall in again elsewhere
        self._dig_walk_blocked_until = -1  # turn until which DIG_ESCAPE doesn't walk to a dig square
        self._medusa_reroll_blocked_until = -1
        self._raven_levels = set()         # Medusa's level key once ravens were seen there (Medusa-3)
        self._medusa_floods = 0            # holes that flooded on Medusa's level (MEDUSA_SKIP)
        self._eel_hold_turn = -10          # last turn an eel/kraken grabbed us (or we failed to break free)
        self._eel_engraved = -10           # last turn we engraved Elbereth against such a hold
        self._fed_wait_start = None     # DIVE_FED: turn the grind first reached its end XL
        self._prayer_wait_start = None  # DIVE_PRAYER_GAP: turn the dive first had to wait for the prayer
        self._hp_wait_start = None      # DIVE_START_HP: turn the dive first had to wait for its HP
        self._hp_wait_over = False      # ... and the wait hit DIVE_START_HP_WAIT (logged once)
        self._fed_wait_logged = False

    # ------------------------------------------------------------------ state

    def _apply_faint_measure(self, turn, uncertain):
        agent = self.agent
        # moves per turn: a Valkyrie is intrinsically Fast from XL 7 (16 speed on average, 4/3), not before
        # (counting 4/3 at XL 1-6 read hunger 1.3x too low and fired deadline prayers ~800 turns early)
        speed = 4 / 3 if agent.blstats.experience_level >= 7 else 1
        moves = (turn - self._faint_start) * speed
        if not uncertain:
            measured_uhunger = (10 - moves) * 10
            agent._faint_measure = (turn, measured_uhunger)
            if jf_config.FOOD_NUTRITION_ACCOUNTING_V1 and '_nut' in agent.__dict__:
                agent._nut['est'] = float(measured_uhunger)
                agent._nut['t'] = turn
        elif agent._fainting_since == turn:
            # the spell's first faint: eat.c faints at once on the Weak->Fainting transition, at uhunger ~0
            # (a Weak hold's 3-turn search made its start uncertain; without a value the unmeasured-spell
            # rule prayed at the start of every such spell)
            agent._faint_measure = (turn, 0.0)
            if jf_config.FOOD_NUTRITION_ACCOUNTING_V1 and '_nut' in agent.__dict__:
                agent._nut['est'] = min(agent._nut['est'], 0.0)
        self._faint_start = None

    def update(self):
        agent = self.agent
        level = agent.current_level()
        key = level.key()
        turn = agent.blstats.time
        if not self._hp_history or self._hp_history[-1][0] != turn:
            if self._hp_history and agent.blstats.hitpoints < self._hp_history[-1][1] and \
                    (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
                # hurt while standing on an intact Elbereth: whatever did it ignores the engraving
                self._hurt_on_elbereth = turn
            self._hp_history.append((turn, agent.blstats.hitpoints))
            self._hp_history = self._hp_history[-12:]
        if self._pit_at is not None and self._pit_at != (key, (agent.blstats.y, agent.blstats.x)):
            self._pit_at = None
        if self.medusa_level is None and level.dungeon_number == Level.DUNGEONS_OF_DOOM and \
                agent.blstats.depth >= MEDUSA_MIN_DEPTH and key not in self.undiggable and \
                utils.isin(level.objects, WET).sum() >= MEDUSA_WET_SQUARES:
            self.medusa_level = key
            agent.log(f'DIVE Medusa level detected: {key} depth {agent.blstats.depth}')
        if key == self.medusa_level and key not in self._raven_levels:
            if DiveLogic.RAVEN is None:
                DiveLogic.RAVEN = MON.from_name('raven')
            if utils.isin(agent.glyphs, [DiveLogic.RAVEN]).any():
                self._raven_levels.add(key)   # Medusa-3 (medusa.des: 30 hostile ravens)
                agent.log('DIVE Medusa-3 (ravens)')
        if agent.blstats.hunger_state >= Hunger.FAINTING:
            if agent._fainting_since is None:
                agent._fainting_since = turn
        else:
            agent._fainting_since = None
        if jf_config.RANGED_ON_ELB:
            # every message since the last update: volleys and zaps arrive inside other atomic operations
            hist = agent._message_history
            start = getattr(self, '_ranged_seen', 0)
            if start > len(hist):
                start = 0
            self._ranged_seen = len(hist)
            pattern = self._RANGED_HIT_GAZE if jf_config.ELBERETH_BREAK_NONADJ_DAMAGE else self._RANGED_HIT
            m = pattern.search(' '.join(hist[start:] + [agent.message]))
            if m:
                if turn - self._ranged_hit_turn > jf_config.RANGED_BREAK_TURNS:
                    agent.log(f'RANGED hit: holds and Elbereth waits off for {jf_config.RANGED_BREAK_TURNS} turns')
                self._ranged_hit_turn = turn
        if agent.blstats.hunger_state == Hunger.WEAK:
            if agent._weak_since is None:
                agent._weak_since = turn
            if self._guard_weak_since is None:
                self._guard_weak_since = turn
        else:
            agent._weak_since = None
            self._guard_weak_since = None
        # faint length -> hunger: the faint began after the last awake observation and ends with 'You
        # regain consciousness' (often both messages arrive together after the faint)
        msg = agent.message
        if jf_config.EARLY_WATER_DEMON_FIX_V1:
            wd_lvls = self.__dict__.setdefault('_water_demon_levels', set())
            recent_txt = ' '.join((agent._message_history[-3:] if getattr(agent, '_message_history', None) else []) + [msg or ''])
            if 'You unleash a water demon' in recent_txt:
                wd_lvls.add(key)
                self._demon_vigil_until = max(
                    self._demon_vigil_until,
                    turn + (jf_config.DEMON_VIGIL_TURNS if jf_config.DEMON_FIX else 400),
                )
            if level.dungeon_number == Level.DUNGEONS_OF_DOOM and not agent.character.prop.hallu:
                pm_wd = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
                y0_u, x0_u = int(agent.blstats.y), int(agent.blstats.x)
                for _, my_u, mx_u, mon_u, _ in agent.get_visible_monsters():
                    if pm_wd is not None and pm_wd[my_u, mx_u]:
                        continue
                    mn_u = getattr(mon_u, 'mname', '')
                    if mn_u in ('water demon', 'Juiblex', 'Yeenoghu'):
                        wd_lvls.add(key)
                        if max(abs(int(my_u) - y0_u), abs(int(mx_u) - x0_u)) <= 5:
                            self._demon_vigil_until = max(self._demon_vigil_until, turn + 120)
        uncertain = False
        if 'You faint from lack of food' in msg and self._faint_start is None:
            self._faint_start = self._last_update_turn
            if jf_config.FAINT_MEASURE_FIX:
                # the faint's own --More-- screen (agent._faint_msg_turn) marks its start; else the start is the
                # last update -- unknown if a counted search/occupation ran since ('You stop searching.  You faint':
                # the measured length then includes the search). t31-jf16 s5: start taken 5 turns early -> est
                # -207 instead of ~-140, a deadline prayer at gap 924 failed; t31-jf14 s8: a deadline prayer at
                # gap 124 after 'You stop searching.  You faint'.
                seen = getattr(agent, '_faint_msg_turn', None)
                if seen is not None and self._last_update_turn < seen < turn:
                    self._faint_start = seen
                elif 'You stop ' in msg:
                    uncertain = True
        if 'You regain consciousness' in msg and self._faint_start is not None:
            self._apply_faint_measure(turn, uncertain)
        self._last_update_turn = turn
        if turn // 500 != self._status_logged:
            # a heartbeat for stall diagnoses (a jf8 game idled 4850 turns on Dlvl 2 after its grind)
            self._status_logged = turn // 500
            top = agent._hb_gotos.most_common(1)
            if top and top[0][1] >= 50 and top[0][0][:2] == (agent.blstats.y, agent.blstats.x):
                # the same go_to target (our own square) all along: log what the BFS sees around us
                dis = agent.bfs()
                lv = agent.current_level()
                y0, x0 = agent.blstats.y, agent.blstats.x
                nb = [(int(y), int(x), int(lv.walkable[y, x]), int(lv.objects[y, x]), int(agent.glyphs[y, x]),
                       int(lv.shop[y, x]), int(lv.forbidden[y, x]))
                      for y, x in agent.neighbors(y0, x0, shuffle=False)]
                agent.log(f'STALL reachable={(dis != -1).sum()} here_obj={int(lv.objects[y0, x0])} '
                          f'shop_here={int(lv.shop[y0, x0])} refused={lv.dig_tool_refused} nb={nb}')
            acts = ' '.join(f'{a}:{n}' for a, n in agent._hb_actions.most_common(5))
            gotos = ' '.join(f'{c}{(int(y), int(x))}:{n}' for (y, x, c), n in agent._hb_gotos.most_common(3))
            agent._hb_actions.clear()
            agent._hb_gotos.clear()
            agent.log(f'STATUS milestone={agent.global_logic.milestone.name} diving={self.diving} '
                      f'hunger={agent.blstats.hunger_state} pos={(agent.blstats.y, agent.blstats.x)} '
                      f'acts=[{acts}] gotos=[{gotos}]')
        # A fall is instant, so the trap door's glyph is never seen and the map forgets it: a dive
        # climbing out of the Mines fell through the same trap door twice. Remember where we fell.
        pos = (agent.blstats.y, agent.blstats.x)
        prev = self._last_pos
        if prev is not None and prev[0] != key and (self.diving or jf_config.LATE_FIXES):
            msg_all = agent.message
            if 'trap door opens up under you' in msg_all or 'hole under you' in msg_all or \
                    'You fall through' in msg_all:
                old_level = agent.levels.get(prev[0])
                # (bug fix 2026-09-29) prev[1] is the square BEFORE the fall, not the hole: never in Sokoban, where
                # the holes show and a phantom 'trap door' on floor made a finished level look unsolvable (dev27rec)
                if old_level is not None and old_level.dungeon_number != Level.SOKOBAN:
                    old_level.objects[prev[1]] = SS.S_trap_door
                    agent.log(f'DIVE fell through a trap door at {prev[1]} on {prev[0]}; remembered')
        self._last_pos = (key, pos)
        self.castle.note_level()
        self._note_digging_tools(key, pos)
        if utils.any_in(agent.glyphs, G.PETS):
            self.pet_seen[key] = turn
        if 'You murderer!' in agent.message and self._murder_turn != turn:
            # mon.c: killing a peaceful human (even a watchman the Watch set hostile) is Luck -2, and a
            # prayer with Luck < 0 fails; Luck recovers 1 per 600 turns
            self._murder_turn = turn
            agent.prayer_hold_until = max(getattr(agent, 'prayer_hold_until', -1), turn) + 1200
            agent.log('MURDER: Luck -2, prayers held 1200 turns')
        if self._hunting and self._DWARF_KILLED.search(agent.message):
            self._hunting = False
            self._dwarves_killed += 1
            if KILL_PRAYER_HOLD > 0:
                agent.prayer_hold_until = max(getattr(agent, 'prayer_hold_until', -1), turn) + KILL_PRAYER_HOLD
            # its things lie under its corpse (so the pile shows a corpse glyph), and fight2 may have
            # killed it with a thrown dagger: check every pile within 2 squares
            y0, x0 = pos
            area = agent.glyphs[max(y0 - 2, 0):y0 + 3, max(x0 - 2, 0):x0 + 3]
            piles = [(int(py) + max(y0 - 2, 0), int(px) + max(x0 - 2, 0))
                     for py, px in zip(*utils.isin(area, G.OBJECTS, G.BODIES).nonzero())]
            for p in piles:
                self.tool_spots.add((key, p))
            if DWARF_PILES and piles:
                self._fetch_scan_turn = -10 ** 9   # check them now, not at the next 50-turn scan
            agent.log(f'DIVE killed a dwarf ({self._dwarves_killed}); piles to check: {piles}')
        if DWARF_PILES or DIGGER_FIRST or ALIGN_BUDGET or GRIND_HUNT_DIGGERS_ONLY:
            self._observe_dwarves(key, level, turn)
        if self._visit_start[0] != key:
            pk, pt = self._visit_start
            if pk is not None:
                spent = self.__dict__.setdefault('_level_spent', {})
                spent[pk] = spent.get(pk, 0) + max(0, turn - pt)
            self._visit_start = (key, turn)
        if MINETOWN_GUARD and level.dungeon_number == Level.GNOMISH_MINES and key not in self._town_levels and \
                utils.isin(agent.glyphs, self._town_glyphs()).any() and \
                (not CAMP_FIX or self._town_sighting(level, key, turn)):
            self._town_levels.add(key)
            agent.log(f'MINETOWN people in view on {key}: no dwarf hunting here')
        if key not in self.level_first_turn:
            self.level_first_turn[key] = turn
        if ARRIVAL_FIX and self._arrival_pending is not None:
            pkey, ppos, pturn = self._arrival_pending
            if key != pkey:
                # recorded here, before the preempt checks of this update run (see ARRIVAL_FIX)
                self._arrived = (key, turn, (pkey, ppos))
                self._arrival_square = (key, pos)
                self._arrival_pending = None
            elif turn - pturn > 3:
                self._arrival_pending = None
        if key != self._last_key:
            if os.environ.get("JF_SCOUT") == "1" and self.diving and agent.blstats.depth >= 10:
                self._scout_due = key          # (ours) scout_arrival: blindfold + telepathy look at this level
            agent.log(f'DIVE level {key} depth {agent.blstats.depth}')
            self._last_key = key
            # diagnostics (power.py): what the character would bring to the Castle
            mark = 20 if agent.blstats.depth >= 20 else 10 if agent.blstats.depth >= 10 else None
            if mark is not None and mark not in getattr(self, '_kit_logged', set()):
                self._kit_logged = getattr(self, '_kit_logged', set()) | {mark}
                try:
                    agent.log(f'POWER kit at depth {agent.blstats.depth} XL {agent.blstats.experience_level} '
                              f'AC {agent.blstats.armor_class}: {power.kit_summary(agent)}')
                except Exception as e:   # diagnostics only
                    agent.log(f'POWER kit summary failed: {e!r}')
        if self.in_valley():
            # every step, not just when the plan runs: the retreat and fight2 need the '<' and the layout from
            # the first turn (three valley-x10 games were swarmed at the landing spot and never planned a step)
            self._valley_know_map(level)
            self.valley_progress()
            if VALLEY_CAMP and agent.get_visible_monsters():
                self._hostile_seen_turn = turn
            if VALLEY_GRAVE_FILTER:
                for m in self._ATTACK_MSG.finditer(agent.message):
                    self._valley_attackers[m.group(1) or m.group(2)] = turn

        msg = agent.message
        if level.dungeon_number == Level.DUNGEONS_OF_DOOM and any(m in msg for m in PORTAL_MESSAGES):
            if self.portal_level != key:
                agent.log(f'DIVE quest portal level detected: {key}')
            self.portal_level = key

        if level.dungeon_number == Level.QUEST and not self.visited_quest:
            self.visited_quest = True
            self.quest_arrival = (agent.blstats.y, agent.blstats.x)
            agent.log(f'DIVE entered the Quest home at {self.quest_arrival}')

    _DWARF_KILLED = re.compile(r"You kill (the|a|an) (poor )?dwarf( lord| king)?!")
    _TOOL_PICKED_UP = re.compile(r"\b[a-zA-Z] - (an?|\d+) [^.]*(pick-axe|dwarvish mattock)")

    def _note_digging_tools(self, key, pos):
        """Remember where pick-axes lie. The tour picks them up and drops them again for lighter loot
        (s4 public seed 9: 7 times), and the level item memory doesn't keep a big drop reliably.
        Drops happen inside atomic operations, so read every message since the last update."""
        history = self.agent._message_history
        start = getattr(self, '_history_seen', 0)
        if start > len(history):   # a fresh agent after a driver restart
            start = 0
        self._history_seen = len(history)
        msg = ' '.join(history[start:] + [self.agent.message])
        if 'pick-axe' not in msg and 'dwarvish mattock' not in msg:
            return
        picked = max((m.start() for m in self._TOOL_PICKED_UP.finditer(msg)), default=-1)
        dropped = max((msg.rfind(f'{verb} {tool}') for verb in ('You drop a', 'You see here a')
                       for tool in ('pick-axe', 'dwarvish mattock')), default=-1)
        if picked > dropped:
            self.tool_spots.discard((key, pos))
        elif dropped > picked and not self.agent.current_level().shop_interior[pos]:
            self.tool_spots.add((key, pos))

    # 'You kill the dwarf!' (us, also by a thrown weapon), 'The dwarf is killed!' (the pet, another monster)
    _DWARF_DEATH = re.compile(r"You kill (?:the |an? )?(?:poor )?dwarf(?: lord| king)?!|"
                              r"\b[Tt]he dwarf(?: lord| king)? is killed!")
    _KILL = re.compile(r"You (?:kill|destroy) (?:the |an? )?(?:poor )?([^!.]+?)!")
    _WIELDS_PICK = re.compile(r"dwarf(?: lord| king)? wields an? (?:[a-z ]+ )?(?:pick-axe|dwarvish mattock)!")
    _DWARF_GLYPHS = None
    # usually peaceful to a dwarf (killed only after they turned on us: malign 0 or worse, no alignment gain)
    _PEACEFUL_KIN = frozenset(('gnome', 'gnome lord', 'gnomish wizard', 'gnome king', 'hobbit', 'dwarf zombie'))

    def _dwarf_glyphs(self):
        if DiveLogic._DWARF_GLYPHS is None:
            DiveLogic._DWARF_GLYPHS = frozenset(MON.from_name(n) for n in DWARF_NAMES)
        return DiveLogic._DWARF_GLYPHS

    def _observe_dwarves(self, key, level, turn):
        """Dwarf deaths -> piles to check (DWARF_PILES), digging dwarves (DIGGER_FIRST), 'crashing rock', and
        the alignment estimate (ALIGN_BUDGET). Reads every message since the last update: kills and wields
        happen inside atomic operations."""
        agent = self.agent
        history = agent._message_history
        start = getattr(self, '_history_seen2', 0)
        if start > len(history):   # a fresh agent after a driver restart
            start = 0
        self._history_seen2 = len(history)
        msg = ' '.join(history[start:])
        glyphs = self._dwarf_glyphs()
        now = [(int(y), int(x)) for y, x in zip(*utils.isin(agent.glyphs, glyphs).nonzero())]

        if ALIGN_BUDGET:
            cap = 10 + turn // 200
            if self._align_est is None:
                # the grind's hostile kills keep the record near the cap; a Valkyrie starts at 0
                self._align_est = 0 if turn < 200 else cap - 10
            gain = loss = 0
            for m in self._KILL.finditer(msg):
                name = m.group(1)
                if name in DWARF_NAMES:
                    loss += {'dwarf': 12, 'dwarf lord': 15, 'dwarf king': 18}[name]
                elif name != 'it' and name not in self._PEACEFUL_KIN:
                    if jf_config.ALIGN_BUDGET_FIX_V1:
                        # NetHack 3.6.7 mon.c: only chaotic monsters grant lawful alignment (+1);
                        # unaligned animals/bugs/ants/rothe/molds grant 0.
                        _nl = name.lower()
                        if any(k in _nl for k in (
                            'orc', 'goblin', 'kobold', 'imp', 'homunculus', 'quasit', 'tengu',
                            'zombie', 'mummy', 'vampire', 'wight', 'wraith', 'lich', 'ghoul',
                            'ogre', 'troll', 'ettin', 'giant', 'were', 'gargoyle', 'demon',
                            'gremlin', 'leocrotta', 'black unicorn', 'naga', 'elf', 'uruk',
                            'bugbear', 'gnoll', 'manes', 'lemure', 'mimic', 'mind flayer',
                        )):
                            gain += 1
                    else:
                        # conservative: an always-hostile monster gives max(5, |alignment|), an angered peaceful
                        # gnome 0 (its malign was computed while peaceful)
                        gain += 2
            loss += msg.count('gets angry!')
            if jf_config.PRAYER_INTEGRITY_V1:
                # NetHack 3.6.7 mon.c:2895-2908: attacking an Elbereth-respecting or peaceful monster
                # while standing on Elbereth deducts -5 alignment ("You feel like a hypocrite.").
                loss += 5 * msg.count('feel like a hypocrite')
            if gain or loss:
                self._align_est = min(cap, self._align_est + gain) - loss
                if loss:
                    agent.log(f'ALIGN estimate {self._align_est} (cap {cap}) after -{loss}')
            if self._align_est < 0 and agent.blstats.hunger_state < Hunger.FAINTING:
                # prayer fails below alignment 0 (pray.c p_type 1): wait for hostile kills to restore it
                # (not while fainting: starving to death is no better than an angry god)
                agent.prayer_hold_until = max(getattr(agent, 'prayer_hold_until', -1), turn + 20)

        prev_key, prev = self._dwarf_seen
        if DWARF_PILES and prev_key == key and self._DWARF_DEATH.search(msg):
            spots = set()
            for y, x in prev:
                if agent.glyphs[y, x] in glyphs:
                    continue
                for yy in range(max(y - 1, 0), min(y + 2, agent.glyphs.shape[0])):
                    for xx in range(max(x - 1, 0), min(x + 2, agent.glyphs.shape[1])):
                        g = agent.glyphs[yy, xx]
                        if g in G.OBJECTS or g in G.BODIES:
                            spots.add((yy, xx))
            spots = {p for p in spots if (key, p) not in self._fetch_given_up}
            if spots:
                for p in spots:
                    self.tool_spots.add((key, p))
                self._fetch_scan_turn = -10 ** 9
                agent.log(f'DWARF died near {sorted(spots)}: piles to check')
        self._dwarf_seen = (key, now)

        if 'You hear crashing rock' in msg:
            self._crash_turn[key] = turn
        if (DIGGER_FIRST or GRIND_HUNT_DIGGERS_ONLY) and now:
            marks = self._diggers.setdefault(key, {})
            if len(marks) > 60:
                for q in [q for q, t in marks.items() if turn - t > 200]:
                    del marks[q]
            mines = level.dungeon_number == Level.GNOMISH_MINES
            for p in now:
                terrain = level.objects[p]
                if terrain in G.STONE or terrain in G.WALL or (mines and terrain in CORRIDORS):
                    if p not in marks:
                        agent.log(f'DIGGER dwarf in rock/tunnel at {p}')
                    marks[p] = turn
            if self._WIELDS_PICK.search(msg):
                y0, x0 = agent.blstats.y, agent.blstats.x
                p = min(now, key=lambda q: max(abs(q[0] - y0), abs(q[1] - x0)))
                marks[p] = turn
                agent.log(f'DIGGER dwarf wields a digging tool at {p}')

    _TOWN_GLYPHS = None

    def _town_glyphs(self):
        if DiveLogic._TOWN_GLYPHS is None:
            DiveLogic._TOWN_GLYPHS = frozenset(MON.from_name(n) for n in ('watchman', 'watch captain',
                                                                          'shopkeeper', 'aligned priest'))
        return DiveLogic._TOWN_GLYPHS

    def _town_sighting(self, level, key, turn):
        """CAMP_FIX: town people seen on this level mean Minetown only on Mines levels 3-4 (dungeon.def minetn
        @ (3, 2)), and not a watchman who followed us up or down the stairs (he arrives next to us): base3-public
        s13 marked Mines 2 and 4 as towns that way and its camp had one huntable level left."""
        if level.level_number not in (3, 4):
            return False
        visit = self._visit_start if self._visit_start[0] == key else (key, turn)
        if turn - visit[1] > 10:
            return True
        y0, x0 = self.agent.blstats.y, self.agent.blstats.x
        town = utils.isin(self.agent.glyphs, self._town_glyphs())
        return any(max(abs(int(y) - y0), abs(int(x) - x0)) > 1 for y, x in zip(*town.nonzero()))

    def _hunt_level_ok(self, level):
        """Dwarves may be attacked here: never in Minetown (the Watch), see MINETOWN_GUARD."""
        key = level.key()
        minetown = self.agent.global_logic.minetown_level
        if key == minetown:
            return False
        # (bug fix 2026-09-29) a watchman in view anywhere (they follow us up the stairs): rep1 s91757 killed a peaceful
        # dwarf king on Mines 2 next to a watch captain, then the angry captain (MURDER: Luck -2)
        from .combat.fight_heur import WATCH_GLYPHS
        if utils.any_in(self.agent.glyphs, WATCH_GLYPHS):
            return False
        if not MINETOWN_GUARD or level.dungeon_number != Level.GNOMISH_MINES:
            return True
        if key in self._town_levels:
            return False
        if level.level_number not in (3, 4):
            return True
        other = (Level.GNOMISH_MINES, 7 - level.level_number)
        if minetown == other or other in self._town_levels:
            return True
        # Mines fillers have no doors, altars or fountains; only a watchman that sees the attack arrests us, and
        # one in view is recorded in _town_levels (hunt-v2 jf16/14 waited ~8000 turns for a Mines-3 filler to
        # show 500 squares while base took its pick there in 183 turns)
        return not utils.isin(level.objects, G.DOORS, G.ALTAR, G.FOUNTAIN).any()

    def _is_digger(self, key, p, recent=40):
        marks = self._diggers.get(key)
        if not marks:
            return False
        turn = self.agent.blstats.time
        return any(turn - t <= recent and max(abs(q[0] - p[0]), abs(q[1] - p[1])) <= 2 for q, t in marks.items())

    def _may_kill_dwarf(self, witnesses=0):
        """The alignment budget (ALIGN_BUDGET) or the flat kill cap allows one more dwarf kill."""
        if jf_config.PRESOKO_MACRO_RL_V1 and not self.diving and self.agent.current_level().dungeon_number != Level.SOKOBAN:
            from .presoko_rl.controller import get_presoko_rl_controller
            ctrl = get_presoko_rl_controller(self.agent)
            if ctrl is not None:
                return ctrl.allow_dwarf_hunt(self, witnesses=witnesses)
        if self._dwarves_killed >= DWARF_HUNT_MAX_KILLS and not ALIGN_BUDGET:
            return False
        if not ALIGN_BUDGET:
            return True
        if self._align_est is None:
            return False
        margin = ALIGN_MARGIN
        if jf_config.DWARF_GEAR_HUNT_V1 and self.carried_digging_tool() is not None and self._needs_dwarf_armor():
            margin = max(margin, 18)
        # this kill (-13) plus every peaceful dwarf in view that turns hostile and has to be killed (-13 each)
        return self._align_est - 13 * (1 + witnesses) >= margin

    def should_dive(self):
        if self.diving:
            return True
        agent = self.agent
        gl = agent.global_logic
        from .global_logic import Milestone
        xl = agent.blstats.experience_level
        rescue = RESCUE_DIVE and agent.prayer_failed and gl.milestone == Milestone.BE_ON_FIRST_LEVEL
        if rescue and getattr(agent, '_public_divine_anger', False) and agent.last_prayer_turn is None:
            # hack.c:1876-1886: pet-displacement guilt establishes anger without a prayer.
            # That blocks safe prayer, but is not itself a food emergency. Use the existing
            # late-rescue food gate until an actual prayer has failed; preserve that path.
            rescue = agent.blstats.hunger_state >= Hunger.WEAK and not agent.edible_carried_food()
        late_rescue = LATE_RESCUE and agent.prayer_failed and gl.milestone != Milestone.BE_ON_FIRST_LEVEL and \
            agent.blstats.hunger_state >= Hunger.WEAK and not agent.edible_carried_food()
        rescue = rescue or (EARLY_DIVE and gl.milestone == Milestone.BE_ON_FIRST_LEVEL and
                            agent.blstats.time >= EARLY_DIVE_TURN)
        if (os.environ.get("JF_NO_RESCUE_DIVE") == "1"
                or ((jf_config.NO_RESCUE_DIVE_SOKO_V1
                     or jf_config.PF_PURE_RESCUE_V1
                     or (jf_config.PRE_SOKO_RESCUE_V2 and int(agent.blstats.time) < 30000))
                    and os.environ.get("JF_SOKO_ROUTE") == "1"
                    and gl.milestone < Milestone.FIND_MINES_END)) and agent.prayer_failed:
            # (ours) after a failed hunger prayer (pray.c p_type 0: timeout +rnz(250), Luck -3, god upset -- no more
            # prayers) the rescue dive took a starving, fainting bot down to harder levels: 12 of 14 clean72
            # failures never ate again, 9 died within 23-314 turns. Stay on this level and eat what is there
            rescue = late_rescue = False
        if os.environ.get("JF_SOKO_ROUTE") == "1" and gl.milestone < Milestone.FIND_MINES_END and \
                not (rescue or late_rescue):
            return False   # (ours) the route: Mines -> Minetown -> Sokoban (solved) -> Mines' End before any dive
        # planned early dive: leave the grind at EARLY_DIVE_XL, take a dwarf's pick-axe in the Mines and dig
        # the main dungeon under Elbereth. Random monsters are capped at difficulty (depth + XL) / 2, so a
        # low-XL digger meets weaker ones (our XL-10 dives died at Dlvl 10-12 to air elementals, Elvenkings
        # and flesh golems -- difficulty 10-11, impossible below XL ~8 there)
        planned = bool(EARLY_DIVE_XL) and gl.milestone == Milestone.BE_ON_FIRST_LEVEL and xl >= EARLY_DIVE_XL \
            and not agent.prayer_failed
        xl_trigger = xl >= DIVE_XL or (xl >= self._dig_dive_xl() and self.digging_tool() is not None)
        if xl_trigger and gl.milestone == Milestone.BE_ON_FIRST_LEVEL and not self.fed_for_dive():
            xl_trigger = False   # DIVE_FED: finish the hunger cycle on Dlvl 1 first
        if xl_trigger and gl.milestone == Milestone.BE_ON_FIRST_LEVEL and not self.prayer_ready_for_dive():
            xl_trigger = False   # DIVE_PRAYER_GAP: go on grinding until an emergency prayer would work
        if xl_trigger and gl.milestone == Milestone.BE_ON_FIRST_LEVEL and not self.hp_ready_for_dive():
            xl_trigger = False   # DIVE_START_HP: go on grinding (and resting) until the HP is back
        if xl_trigger or gl.milestone >= Milestone.GO_DOWN or agent.blstats.time >= DIVE_TURN or \
                rescue or late_rescue or planned:
            tag = ', rescue' if rescue else ', late rescue' if late_rescue else ', early' if planned else ''
            agent.log(f'DIVE phase starts (milestone {gl.milestone.name}{tag})')
            self.diving = True
            self.dive_start_turn = agent.blstats.time
            self.rescue = rescue or late_rescue
            # the tour handled the Mines; from here it's the main dungeon. A rescue used to take the Mines
            # route, but none of 21 rescue dives (abP/abPF) ever reached the Mines: they searched Dlvl 2
            # for the branch while fainting (11-72 faints) and died on Dlvl 1-2, while the two that took
            # the main stairs reached Dlvl 12 and 28. The Mines are peaceful to a dwarf: no corpses to eat.
            if rescue or late_rescue:
                self.mines_done = RESCUE_MAIN_DUNGEON
            else:
                # the Mines route (a dwarf's pick-axe) unless the tour has been through the Mines already: a
                # dive straight from the Dlvl 1 grind (DIVE_XL 8) otherwise only met dwarves by chance in
                # the main dungeon -- 7 of 33 such dives never got a digging tool
                self.mines_done = gl.milestone > Milestone.FIND_GNOMISH_MINES and not planned
        return self.diving

    def edible_corpse_within(self, radius):
        """DIVE_EAT's condition: a known corpse on this level that eat_corpses_from_ground would eat, at most
        radius BFS steps away (cheap: the BFS is cached per step)."""
        agent = self.agent
        level = agent.current_level()
        if not level.corpses_to_eat:
            return False
        dis = agent.bfs()
        for (y, x), corpses in level.corpses_to_eat.items():
            if not 0 <= dis[y, x] <= radius or level.shop[y, x]:
                continue
            if any(agent._is_corpse_editable(mid, age) for mid, age in corpses.items()):
                return True
        return False

    def climbing(self):
        """Leaving a side branch upwards, or climbing on the tool quest: a fall through a trap door undoes it."""
        if not self.diving:
            return False
        level = self.agent.current_level()
        return (level.dungeon_number == Level.GNOMISH_MINES and not self.use_mines()) or self._quest_started is not None

    def turns_on_level(self):
        # (2026-10-10) turns actually spent on this level (all visits), not turns since it was first seen: a dive that
        # walked back onto Dlvl 2 found it 'stuck for 30000 turns' at once (STUCK quit in 29/396 disc128 games; trap-walk
        # resorts and explore budgets fired the moment a level was revisited)
        key = self.agent.current_level().key()
        if not jf_config.TURNS_ON_LEVEL_FIX:
            return self.agent.blstats.time - self.level_first_turn.get(key, self.agent.blstats.time)
        cur = self.agent.blstats.time - self._visit_start[1] if self._visit_start[0] == key else 0
        return self.__dict__.get('_level_spent', {}).get(key, 0) + max(0, cur)

    # ------------------------------------------------------------- targets

    def _stairs_ok(self, level, y, x):
        """A '>' is worth taking unless it is known to lead off the main line (e.g. the Mines)."""
        dest = level.stair_destination.get((y, x))
        if dest is None:
            return True
        return dest[0][0] in MAIN_LINE

    def planned_stair_available(self, level, y, x):
        """One public avoidance ledger for discretionary staircase owners."""
        return self._avoid_stairs_until.get((level.key(), (y, x)), -1) <= self.agent.blstats.time

    @contextlib.contextmanager
    def stair_transition(self, origin, position, direction):
        """Capture confirmed descents regardless of which strategy owns them.

        do.c:1488-1511,1561-1564: destination level and hero landing are
        observed separately from reciprocal stair identity/collision binding.
        Failed commands restore the previous pending observation.
        """
        if (not jf_config.SHARED_STAIR_RETREAT_STATE or direction != '>'
                or origin.objects[position] not in G.STAIR_DOWN):
            yield
            return
        agent = self.agent
        previous = self._arrival_pending
        self._arrival_pending = (origin.key(), position, agent.blstats.time)
        try:
            yield
        finally:
            if agent.current_level().key() != origin.key():
                self._arrived = (agent.current_level().key(), agent.blstats.time, (origin.key(), position))
                self._arrival_square = (agent.current_level().key(), (agent.blstats.y, agent.blstats.x))
                self._arrival_pending = None
                agent.log('STAIR shared_arrival ' + json.dumps(dict(
                    origin_level=list(map(int, origin.key())), origin_yx=list(map(int, position)),
                    destination_level=list(map(int, agent.current_level().key())),
                    landing_yx=[int(agent.blstats.y), int(agent.blstats.x)], turn=int(agent.blstats.time))))
            else:
                self._arrival_pending = previous

    def down_targets(self):
        """Reachable ways down on this level: [(distance, y, x, kind)], nearest first."""
        agent = self.agent
        level = agent.current_level()
        if level.dungeon_number not in MAIN_LINE:
            return []
        dis = agent.bfs()
        targets = []
        for y, x in zip(*utils.isin(level.objects, G.STAIR_DOWN).nonzero()):
            if dis[y, x] != -1 and self._stairs_ok(level, y, x) and \
                    self.planned_stair_available(level, y, x):
                targets.append((dis[y, x], y, x, 'stairs'))
        # trap doors and holes are not walkable for bfs: reach a neighbour, then step in
        strong = agent.blstats.experience_level >= self.required_xl(agent.blstats.depth + TRAPDOOR_LOOKAHEAD)
        for y, x in zip(*utils.isin(level.objects, FALL_TRAPS).nonzero()):
            if not strong:
                break
            if (level.key(), (y, x)) in self._dead_traps:
                continue
            d = self._neighbour_distance(dis, y, x)
            if d is not None:
                targets.append((d + 1, y, x, 'trap'))
        targets.sort()
        return targets

    def _neighbour_distance(self, dis, y, x):
        best = None
        for ny, nx in self.agent.neighbors(y, x, shuffle=False):
            if dis[ny, nx] != -1 and (best is None or dis[ny, nx] < best):
                best = dis[ny, nx]
        return best

    # ------------------------------------------------------------ strategy

    def exploration(self, search_prio_limit):
        return self.agent.global_logic.exploration_strategy(search_prio_limit)

    def _budgeted(self, condition, budget_over=None):
        """EXPLORE_BUDGETS: an exploration's until-condition that also ends the run once `budget_over()` holds
        or after EXPLORE_REPLAN_TURNS turns, handing control back to plan_step."""
        if not EXPLORE_BUDGETS:
            return condition
        t0 = self.agent.blstats.time
        task = self._last_task

        def until():
            if condition():
                return True
            if budget_over is not None and budget_over():
                self.agent.log(f'DIVE budget spent in task {task!r} after {self.agent.blstats.time - t0} turns')
                return True
            if self.agent.blstats.time - t0 > EXPLORE_REPLAN_TURNS:
                self.agent.log(f'DIVE replanning task {task!r} after {EXPLORE_REPLAN_TURNS} turns of exploring')
                return True
            return False
        return until

    @Strategy.wrap
    def strategy(self):
        yield True
        idle = 0
        while True:
            before = self.agent.step_count
            self.plan_step()
            if self.agent.step_count != before:
                idle = 0
                continue
            # a task that returns without acting would spin forever: let a turn pass
            idle += 1
            if idle >= 3:
                self.agent.log(f'DIVE no progress in task {self._last_task!r}: '
                               f'targets={self.down_targets()[:3]} -> searching')
                self.agent.search()
                idle = 0

    def _task(self, name):
        if name != self._last_task:
            self.agent.log(f'DIVE task {name}')
            self._last_task = name
        # diagnostics: a task stuck on one level for long -> dump the screen once per 1000 turns
        if jf_log.enabled() and self.turns_on_level() > 1000:
            mark = self.turns_on_level() // 1000
            if mark != getattr(self, '_last_dump_mark', None):
                self._last_dump_mark = mark
                screen = '\n'.join(bytes(row).decode('latin-1').rstrip()
                                   for row in self.agent.last_observation['tty_chars'])
                dis = self.agent.bfs()
                ups = [(int(y), int(x), int(dis[y, x])) for y, x in
                       zip(*utils.isin(self.agent.current_level().objects, G.STAIR_UP).nonzero())]
                self.agent.log(f'DIVE stuck in task {name!r} on level {self.agent.current_level().key()} '
                               f'for {self.turns_on_level()} turns; up stairs (y,x,dist)={ups}\n{screen}')

    def plan_step(self):
        agent = self.agent
        agent.global_logic._stuck_quit()
        level = agent.current_level()
        dnum = level.dungeon_number

        # the Valley rests on its '<' (valley_step), one step from the castle
        if self.in_valley() and not self._valley_misplaced:
            self._task('valley')
            return self.valley_step()

        # astra guard.py: don't walk on below 2/3 HP; rest while nothing hostile is in view
        # (not a Gehennom digger: see GEHENNOM_DIG_REST_BELOW)
        bl = agent.blstats
        digger = DIVE_REST and self._digger_here()
        rest_below = DIG_REST_BELOW if digger else REST_BELOW
        if bl.hitpoints < rest_below * bl.max_hitpoints and not agent.get_visible_monsters() and \
                bl.hunger_state < Hunger.WEAK and not (digger and self._in_own_pit()) and \
                not self._gehennom_digger():
            self._task('rest')
            if digger and self._rest_elbereth():
                return
            agent.search(20)
            return

        # (2026-10-09) STALL_DIG: 166/396 disc111 games spent 3000+ turns in one dive task on a level, some 23k turns on
        # Dlvl 27 starving; with a known wand of digging the way down is one zap (dig.c zap_dig down)
        if STALL_DIG_TURNS and self.turns_on_level() > STALL_DIG_TURNS and self._last_task == 'descend' and \
                not agent.get_visible_monsters() and dnum != Level.SOKOBAN and agent._dig_down_possible() and \
                not (level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]):
            wand = next((i for i in agent.inventory.items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                         i.object.name == 'digging' and not agent.inventory.is_known_empty(i) and
                         i.comment != 'EMPT'), None)
            if wand is not None and getattr(self, '_stall_dig_level', None) != level.key():
                self._stall_dig_level = level.key()
                self._task('stall dig')
                agent.log(f'STALL dig: {self.turns_on_level()} turns on {level.key()} without a way down -- zapping down')
                agent.zap(wand, '>')
                return

        if dnum == Level.QUEST:
            self._task('leave quest')
            return self.leave_quest()

        # the castle level (the dig-dive's floor): try to get round the moat to the back door's trap door
        if self.castle.active():
            self._task('castle passage')
            if self.castle.plan_step():
                return
        if MINES_UNSTUCK and self._clear_blocker():
            return

        if RETURN_FIX and self._dig_out():
            return

        if self.should_fetch_digging_tool():
            self._task('fetch digging tool')
            return self.fetch_digging_tool()

        if self.should_hunt_dwarf():
            self._task('hunt dwarf')
            return self.hunt_dwarf()

        if self.should_approach_dwarf():
            self._task('approach dwarf')
            if self._approach_dwarf():
                return
            if self.should_hunt_dwarf():   # the line to it is open now
                self._task('hunt dwarf')
                return self.hunt_dwarf()

        if self.should_camp():
            return self.camp_step()

        if self.should_search_home_digger():
            return self.search_home_digger()

        if self.should_search_dwarves():
            self._task('search for dwarves')
            started = self._search_started.get(level.key(), bl.time)
            if DWARF_PILES or DIGGER_FIRST or ALIGN_BUDGET:
                # stop for a dwarf we may attack, and for a fresh pile to check (DWARF_PILES resets the scan);
                # the search budget (longer on crash levels) is should_search_dwarves' own
                self.exploration(None).until(agent, self._budgeted(
                    lambda: (self._hunt_level_ok(agent.current_level()) and bool(self._hunt_targets())) or
                    self.carried_digging_tool() is not None or self._fetch_scan_turn < 0,
                    lambda: not self.should_search_dwarves())).run()
                return
            self.exploration(None).until(agent, self._budgeted(
                lambda: bool(self._peaceful_dwarves()) or self.carried_digging_tool() is not None,
                lambda: agent.blstats.time - started > DWARF_SEARCH_TURNS)).run()
            return

        if self.should_tool_quest():
            self._task('tool quest')
            return self.tool_quest()

        if dnum == Level.GNOMISH_MINES and self.use_mines():
            self._task('mines descent')
            return self.mines_step()

        if dnum not in MAIN_LINE:
            self._task('return to main dungeon')
            return self.return_to_main_dungeon()

        if self.should_sweep_portal():
            self._task('portal sweep')
            return self.portal_sweep()

        if self.should_explore_fully():
            self._task('explore fully')
            if EXPLORE_BUDGETS:
                explored = self.exploration(0).until(agent, self._budgeted(
                    lambda: False, lambda: self.turns_on_level() > FULL_EXPLORE_TURNS)).run(return_condition=True)
            else:
                explored = self.exploration(0).run(return_condition=True)
            if not explored:
                self.fully_explored.add(level.key())
            return

        if self.should_farm():
            self._task('farm xp')
            return self.farm_xp()

        if self.use_mines():
            if self.go_to_mines():
                return
            if agent.blstats.depth > MINES_BRANCH_MAX_DEPTH:
                if FAST_BRANCH and dnum == Level.DUNGEONS_OF_DOOM:
                    if BRANCH_FIX2:
                        if self._climb_back_for_branch():
                            return
                    else:
                        # train 2: back up only from Dlvl 5, and only to a candidate or an open hidden search
                        ups = set(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))
                        ups |= {p for p, d in level.stair_destination.items()
                                if d is not None and d[0] == (Level.DUNGEONS_OF_DOOM, level.level_number - 1)}
                        if agent.blstats.depth == MINES_BRANCH_MAX_DEPTH + 1 and ups and \
                                (self._branch_search_open() or self._mines_branch_target() is not None) and \
                                self._take_stairs([(int(y), int(x)) for y, x in ups], '<'):
                            return
                agent.log('DIVE mines branch not found above; giving the Mines route up')
                self.mines_done = True

        self._task('descend')
        return self.descend()

    # ------------------------------------------------------------- elbereth

    def _ignores_elbereth(self, mon):
        # monmove.c onscary(): @ humans and elves (incl. shopkeepers, guards, priests), minotaurs,
        # peacefuls and blind monsters are not scared; nothing is in Gehennom. permonst.mlet is the
        # monster class as a character (ord() == class number), not the display symbol.
        # Also useless: monsters that hurt from range (breath, spit, spells) -- a b3a dive rested on
        # Elbereth at Dlvl 25 next to a yellow dragon and died to its acid breath.
        mlet = getattr(mon, 'mlet', '')
        cls = ord(mlet) if isinstance(mlet, str) and len(mlet) == 1 else -1
        name = getattr(mon, 'mname', '')
        if (os.environ.get("JF_GAZE_RANGED") == "1" or jf_config.PYROLISK_GAZE_COVER_V1) and name in _GAZE_MONSTERS:
            return True   # (ours) a gaze needs no contact: monst.c AT_GAZE, mhitu.c:2286-2309 (pyrolisk ignores Elbereth)
        if (jf_config.ELB_ALLOW_UNKNOWN_V1
                or (jf_config.SOKO_ELB_ALLOW_UNKNOWN_V1
                    and self.agent.current_level().dungeon_number == Level.SOKOBAN)) and name == 'unknown':
            return self.agent.blstats.time - self._hurt_on_elbereth <= 3
        # (port 2026-09-29) monmove.c onscary() also exempts Rodney, Angels, the Riders and (lawful minions)
        return cls in (MON.S_HUMAN, MON.S_DRAGON) or name in ('minotaur', 'unknown') or name in RANGED_MONSTERS or \
            name in ONSCARY_IMMUNE or (jf_config.ELBERETH_LAWFUL_MINIONS and name in LAWFUL_WARD_IMMUNE)

    def _melee_ignores_elbereth(self, mon):
        """onscary() for melee only: @ humans and elves (also shopkeepers, guards, priests) and minotaurs
        fight on through Elbereth. Breathers, spitters and casters don't melee a hero standing on it
        (dochug: no mattacku while scared) -- they are no reason to fight instead of digging out. An
        unseen attacker counts only once something hurt us while we stood on an intact Elbereth."""
        mlet = getattr(mon, 'mlet', '')
        cls = ord(mlet) if isinstance(mlet, str) and len(mlet) == 1 else -1
        name = getattr(mon, 'mname', '')
        if name == 'unknown':
            return self.agent.blstats.time - self._hurt_on_elbereth <= 3
        lawful = jf_config.ELBERETH_LAWFUL_MINIONS and name in LAWFUL_WARD_IMMUNE
        if lawful and (self.agent.inventory.engraving_below_me or '').lower() == 'elbereth' and                 getattr(self, '_lawful_ward_notice_t', None) != self.agent.blstats.time:
            self._lawful_ward_notice_t = self.agent.blstats.time
            logger = getattr(self.agent, 'log', None)
            if logger is not None:
                logger(f'WARD lawful-minion immunity: {name}; protected waiting is not valid')
        return cls == MON.S_HUMAN or name == 'minotaur' or name in ONSCARY_IMMUNE or lawful

    def on_medusa_level(self):
        return self.medusa_level is not None and self.agent.current_level().key() == self.medusa_level

    def below_medusa(self):
        """Deeper than Medusa's level in the Dungeons of Doom (None: Medusa's level not seen yet -- a fall can
        skip it)."""
        if self.medusa_level is None:
            return None
        level = self.agent.current_level()
        return level.dungeon_number == Level.DUNGEONS_OF_DOOM and level.level_number > self.medusa_level[1]

    def _in_own_pit(self):
        """Standing in the pit we dug here: the hole is 4 dig turns away (dig.c: effort 0 -> 250, doubling)."""
        agent = self.agent
        return self._pit_at == (agent.current_level().key(), (agent.blstats.y, agent.blstats.x))

    def _dig_max_wet(self):
        """Wet neighbours accepted for a dig square on this level: 0 if any reachable dry floor exists, else
        the fewest any reachable floor square has (Medusa's islands: a hole floods with probability n/(n+1)
        per dig phase for n moat neighbours, fillholetyp); None if no reachable square can be dug at all
        (every one flooded or refused -- stranded)."""
        agent = self.agent
        level = agent.current_level()
        key = level.key()
        turn = agent.blstats.time
        if self._max_wet_cache is not None and self._max_wet_cache[:2] == (turn, key):
            return self._max_wet_cache[2]
        dis = agent.bfs()
        candidates = utils.isin(level.objects, PLAIN_FLOOR) | ((level.objects == -1) & level.walkable)
        if DIG_IN_PITS:
            candidates |= utils.isin(level.objects, PITS)
        floor = [p for p in zip(*candidates.nonzero()) if dis[p] >= 0]
        max_wet = 0
        if not any(self._diggable_spot(*p) for p in floor):
            wet = [self._wet_neighbours(*p) for p in floor if self._diggable_spot(*p, max_wet=8)]
            max_wet = min(wet) if wet else None
        self._max_wet_cache = (turn, key, max_wet)
        return max_wet

    def pyrolisk_gaze_exposed(self):
        """True if a visible hostile pyrolisk has clear NetHack 3.6.7 couldsee() LOS to hero.

        NetHack 3.6.7 mhitu.c:2286-2309: pyrolisk fiery gaze checks couldsee() at any
        visible distance with no Elbereth check; util/makedefs.c:3275-3345 & vision.c:156-184
        define sight blockers (walls, stone, closed doors, boulders).
        """
        if not jf_config.PYROLISK_GAZE_COVER_V1:
            return False
        agent = self.agent
        prop = agent.character.prop
        if prop.blind or prop.hallu:
            return False
        if jf_config.P35_WAVE_A_V1 and callable(getattr(agent.character, 'known_passive_intrinsics', None)):
            if 'fire resistance' in agent.character.known_passive_intrinsics():
                return False
        elif getattr(prop, 'observed_passive_intrinsics', {}).get('fire resistance'):
            return False
        pyros = [m for m in agent.get_visible_monsters() if getattr(m[3], 'mname', '') == 'pyrolisk']
        if not pyros:
            return False
        from .combat.public_threat import couldsee_clear_path
        lv = agent.current_level()
        bl = agent.blstats
        objs = np.asarray(lv.objects, dtype=np.int16)
        glyphs = np.asarray(getattr(agent, 'glyphs', objs), dtype=np.int16)
        opaque = (
            (~lv.walkable & ~utils.isin(objs, G.FLOOR | G.STAIR_UP | G.STAIR_DOWN | G.TRAPS))
            | utils.isin(objs, G.DOOR_CLOSED)
            | utils.isin(glyphs, G.BOULDER)
        )
        src = (int(bl.y), int(bl.x))
        return any(couldsee_clear_path(opaque, src, (int(m[1]), int(m[2]))) for m in pyros)

    def _near_hostiles(self, radius=2):
        agent = self.agent
        y0, x0 = agent.blstats.y, agent.blstats.x
        return [m for m in agent.get_visible_monsters()
                if max(abs(m[1] - y0), abs(m[2] - x0)) <= radius]

    # mthrowu.c thitu: 'You are hit by <missile>'; buzz()/mbhitm: 'The bolt of lightning hits you!', 'The wand
    # hits you!'. Melee hits read 'The <monster> hits!' (no 'you').
    _RANGED_HIT = re.compile(r"You are hit by |\bhits you[!.]")
    # NetHack 3.6.7 mhitu.c:2286-2309: pyrolisk fiery gaze checks couldsee() with no Elbereth check.
    _RANGED_HIT_GAZE = re.compile(r"You are hit by |\bhits you[!.]|\battacks you with a fiery gaze!")

    # Pure-melee monster classes in NetHack 3.6.7 (monst.c): animals/beasts that cannot wield/throw weapons
    # or zap wands (ranged/breath/spit species in these classes are already in RANGED_MONSTERS / _GAZE_MONSTERS).
    _PURE_MELEE_CLASSES = frozenset((
        MON.S_ANT, MON.S_BAT, MON.S_BLOB, MON.S_DOG, MON.S_FELINE,
        MON.S_JELLY, MON.S_PIERCER, MON.S_PUDDING, MON.S_QUADRUPED,
        MON.S_RODENT, MON.S_RUSTMONST, MON.S_SNAKE, MON.S_SPIDER,
        MON.S_TRAPPER, MON.S_WORM, MON.S_WORM_TAIL, MON.S_XAN, MON.S_XORN,
    ))

    def shot_recently(self):
        """RANGED_ON_ELB: a missile, wand or ray hit us within RANGED_BREAK_TURNS. Elbereth stops only melee
        (monmove.c: a scared monster doesn't melee, but m_move then 'shoot on same turn'), so a hold that
        keeps standing on its square just takes the volleys: base6-public s5 rested on Elbereth at 11/59 HP
        while hill orcs threw daggers and zapped a wand of striking at it until it died (T8806)."""
        # (2026-09-30) not with a fast Elbereth-respecting hitter about: leaving the engraving to it is worse than the
        # volleys (dev148 s10336: shot at 14/88 HP on the Sokoban top level, Elbereth left, the tiger killed it)
        fk = getattr(self, '_fast_hostile_seen', None)
        if fk is not None and self.agent.blstats.time - fk[0] <= 10 and fk[1] in jf_config.WIPE_FAST_NAMES:
            return False
        return jf_config.RANGED_ON_ELB and \
            self.agent.blstats.time - self._ranged_hit_turn <= jf_config.RANGED_BREAK_TURNS


    def _ttd_low(self, below=5.0):
        """(ours) JF_TRIP_ESCAPE: turns-to-death from the adjacent monsters (mhitu.c to-hit, monst.c attacks) below
        `below`. Trip deaths Minetown -> Sokoban went from half HP to dead in a median 12 turns (owlbear, ogre,
        soldier ants, killer bees), too fast for the 40% HP Elbereth rule."""
        if not getattr(self.agent, '_env_trip_escape', False):
            return False
        try:
            import escalation
        except Exception:  # noqa: BLE001
            return False
        bl = self.agent.blstats
        adj = [m for m in self.agent.get_visible_monsters() if utils.adjacent((bl.y, bl.x), (m[1], m[2]))]
        dpt = sum(escalation.their_dpt(getattr(m[3], 'mname', ''), bl.armor_class) for m in adj)
        return dpt > 0 and bl.hitpoints / dpt < below

    @Strategy.wrap
    def soko_pre_elbereth(self):
        """(2026-10-09, review #1) SOKO_PRE_ELBERETH: 19/132 disc73 deaths were inside Sokoban -- XL 10, AC -1, trolls,
        leocrottas, mumaks, fire ants; the final fight lasted a median of 3 turns from 62% HP, too fast to react once in
        contact. All of these respect Elbereth. In Sokoban, when a monster we'd lose to alone (agent.fight_outlook)
        comes within 6, engrave Elbereth before contact and let elbereth_rest hold the square."""
        agent = self.agent
        bl = agent.blstats
        lv = agent.current_level()
        v2 = bool(jf_config.PRE_ELBERETH_V2)
        turbo = bool(jf_config.SOKO_PRE_ELBERETH_TURBO_V1 or jf_config.SOKO_PRE_ELBERETH_MAX_V2)
        max_v2 = bool(jf_config.SOKO_PRE_ELBERETH_MAX_V2)
        global_v3 = bool(jf_config.PRE_ELBERETH_GLOBAL_V3 or jf_config.PRE_ELBERETH_GLOBAL_V3B)
        d4_heavy = bool(jf_config.D4_HEAVY_PRE_ELBERETH_V1)
        in_soko = lv.dungeon_number == Level.SOKOBAN
        in_main_v3 = global_v3 and lv.dungeon_number == Level.DUNGEONS_OF_DOOM and not (lv.shop[bl.y, bl.x] or lv.shop_interior[bl.y, bl.x])
        in_d4_heavy = (
            d4_heavy
            and lv.dungeon_number == Level.DUNGEONS_OF_DOOM
            and int(bl.depth) >= 4
            and not (lv.shop[bl.y, bl.x] or lv.shop_interior[bl.y, bl.x])
        )
        in_find_soko_xl8 = (
            jf_config.FIND_SOKO_PRE_ELB_V1
            and lv.dungeon_number == Level.DUNGEONS_OF_DOOM
            and int(bl.depth) >= 4
            and int(bl.experience_level) >= 8
            and getattr(getattr(agent.global_logic, 'milestone', None), 'name', '') == 'FIND_SOKOBAN'
            and not (lv.shop[bl.y, bl.x] or lv.shop_interior[bl.y, bl.x])
        )
        in_scope = in_soko or (v2 and lv.dungeon_number == Level.DUNGEONS_OF_DOOM and int(bl.depth) >= 4) or in_main_v3 or in_d4_heavy or in_find_soko_xl8
        if not (jf_config.SOKO_PRE_ELBERETH or v2 or turbo or global_v3 or d4_heavy or jf_config.FIND_SOKO_PRE_ELB_V1) or not in_scope or agent.character.prop.polymorph or \
                not agent.can_engrave() or (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
            yield False
        last_e = getattr(self, '_soko_pre_e_t', -99)
        last_pos = getattr(self, '_soko_pre_e_pos', None)
        cur_pos = (lv.key(), int(bl.y), int(bl.x))
        if max_v2 or (not in_soko and (global_v3 or d4_heavy)):
            cooldown = 3 if last_pos != cur_pos else 10
        else:
            cooldown = 10
        if bl.time - last_e < cooldown:
            yield False
        if (v2 or turbo or global_v3 or d4_heavy) and (agent.elbereth_blocked() or agent.character.prop.blind or agent.character.prop.hallu or
                                           self.shot_recently() or self.pyrolisk_gaze_exposed() or
                                           lv.objects[bl.y, bl.x] in (G.ALTAR | G.FOUNTAIN)):
            yield False
        if (turbo or global_v3 or d4_heavy) and lv.objects[bl.y, bl.x] in (G.STAIR_UP | G.STAIR_DOWN):
            yield False
        pm = agent.monster_tracker.peaceful_monster_mask
        threats = []
        near_respect = []
        ignores_near = False
        if in_soko or in_find_soko_xl8:
            max_d = 6
            if max_v2:
                single_thr = 0.65 if not agent.is_safe_to_pray(500) else 0.55
                group_thr = 0.45
                group_dist = 5
            elif turbo:
                single_thr = 0.50 if not agent.is_safe_to_pray(500) else 0.40
                group_thr = 0.35
                group_dist = 5
            else:
                single_thr = jf_config.FIGHT_OUTLOOK_BELOW
                group_thr = jf_config.FIGHT_OUTLOOK_BELOW
                group_dist = 4
        elif in_main_v3:
            max_d = 3
            if jf_config.PRE_ELBERETH_GLOBAL_V3B:
                single_thr = 0.45 if not agent.is_safe_to_pray(500) else 0.35
                group_thr = 0.30
            else:
                single_thr = 0.35 if not agent.is_safe_to_pray(500) else 0.25
                group_thr = 0.20
            group_dist = 3
        elif in_d4_heavy:
            max_d = 4
            single_thr = 0.25 if not agent.is_safe_to_pray(500) else 0.15
            group_thr = 0.15
            group_dist = 3
        else:
            max_d = 6
            single_thr = jf_config.FIGHT_OUTLOOK_BELOW
            group_thr = jf_config.FIGHT_OUTLOOK_BELOW
            group_dist = 4
        _D4_HEAVY_NAMES = frozenset({
            'leocrotta', 'soldier ant', 'fire ant', 'owlbear', 'mumak',
            'troll', 'rock troll', 'ice troll', 'ogre', 'ogre lord', 'ogre king',
            'hill giant', 'stone giant', 'frost giant', 'fire giant', 'ettin',
            'winter wolf', 'warg', 'tiger', 'jaguar', 'yeti', 'warhorse',
            'water demon', 'minotaur', 'zruty', 'flesh golem',
            'forest centaur', 'plains centaur', 'mountain centaur',
        })
        _SOKO_APEX_NAMES = frozenset({
            'leocrotta', 'mumak', 'troll', 'rock troll', 'ice troll',
            'ogre lord', 'ogre king', 'zruty', 'flesh golem', 'winged gargoyle',
            'jabberwock', 'minotaur', 'titan', 'black unicorn', 'warhorse',
            'forest centaur', 'plains centaur', 'mountain centaur',
            'soldier ant', 'fire ant', 'owlbear', 'carnivorous ape',
            'fire elemental', 'air elemental', 'water elemental', 'earth elemental',
        })
        for m in agent.get_visible_monsters():
            d = max(abs(m[1] - bl.y), abs(m[2] - bl.x))
            if pm[m[1], m[2]]:
                continue
            if (v2 or turbo or global_v3 or d4_heavy) and d <= 2 and self._ignores_elbereth(m[3]):
                ignores_near = True
            if 2 <= d <= max_d and getattr(m[3], 'mmove', 12) > 3 and not self._ignores_elbereth(m[3]):
                if (v2 or turbo or global_v3 or d4_heavy) and d <= group_dist:
                    near_respect.append(m)
                o = agent.fight_outlook([m])
                if in_soko and jf_config.SOKO_DOMINATION_V1 and d <= 5 and m[3].mname in _SOKO_APEX_NAMES and (o is None or o < 0.85):
                    threats.append((d, m[3].mname, o if o is not None else 0.0))
                elif in_d4_heavy and not in_soko and not in_main_v3:
                    if (m[3].mname in _D4_HEAVY_NAMES and (o is None or o < 0.60)) or (o is not None and o < single_thr):
                        threats.append((d, m[3].mname, o if o is not None else 0.0))
                elif o is not None and o < single_thr:
                    threats.append((d, m[3].mname, o))
        if (v2 or turbo or global_v3 or d4_heavy) and ignores_near:
            yield False
        if (v2 or turbo or global_v3 or d4_heavy) and not threats and len(near_respect) >= 2:
            o_grp = agent.fight_outlook(near_respect)
            if o_grp is not None and o_grp < group_thr:
                threats.append((min(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) for m in near_respect),
                                '+'.join(m[3].mname for m in near_respect[:2]), o_grp))
        if not threats:
            yield False
        yield True
        self._soko_pre_e_t = bl.time
        self._soko_pre_e_pos = cur_pos
        agent.log(f'SOKO_PRE_ELBERETH {threats[:3]}: engraving before contact')
        agent.engrave('Elbereth')
        max_rewrites = 2 if (max_v2 or (not in_soko and (global_v3 or d4_heavy)) or (in_soko and jf_config.SOKO_DOMINATION_V1)) else (1 if turbo else 0)
        for _ in range(max_rewrites):
            if (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
                break
            if (not agent.can_engrave() or agent.elbereth_blocked()
                    or agent.character.prop.blind or agent.character.prop.hallu
                    or any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1
                           and not pm[m[1], m[2]] for m in agent.get_visible_monsters())):
                break
            agent.log(f'SOKO_PRE_ELBERETH_TURBO rewriting garbled {agent.inventory.engraving_below_me!r} before contact')
            agent.engrave('Elbereth')
        self._elbereth_resting = True

    @Strategy.wrap
    def outlook_heal(self):
        """(2026-10-09, priority redesign step 2) OUTLOOK_HEAL: the fight is predicted lost (agent.losing_fight) and HP is
        below 60%: quaff a known healing potion now instead of waiting for the critical-HP rules."""
        agent = self.agent
        bl = agent.blstats
        if not jf_config.OUTLOOK_HEAL or agent.character.prop.polymorph or bl.hitpoints >= 0.6 * bl.max_hitpoints or \
                not agent.losing_fight():
            yield False
        pot = None
        for name in ('full healing', 'extra healing', 'healing'):
            pot = next((i for i in agent.inventory.items if i.category == nh.POTION_CLASS and i.is_unambiguous() and
                        i.object.name == name), None)
            if pot is not None:
                break
        if pot is None and jf_config.SOKO_RESCUE_AND_COMBAT_V3 and bl.hitpoints >= 0.25 * bl.max_hitpoints:
            for name in ('full healing', 'extra healing', 'healing'):
                pot = next((i for i in flatten_items(agent.inventory.items)
                            if i.category == nh.POTION_CLASS and i.is_unambiguous() and i.object.name == name), None)
                if pot is not None:
                    break
        if pot is None:
            yield False
        yield True
        if jf_config.SOKO_RESCUE_AND_COMBAT_V3:
            pot = agent.inventory.move_to_inventory(pot)
        agent.log(f'OUTLOOK_HEAL quaffing {pot.text!r} at {bl.hitpoints}/{bl.max_hitpoints}')
        agent.inventory.quaff(pot)

    def _elbereth_rest_damage_blocked(self, near, mode='rest'):
        """Apply the existing failed-rest budget to every rest branch.

        monmove.c:175-181: an intact word does not protect against blind
        monsters. Public HP changes can disprove shelter without knowing
        a monster's hidden blindness or guessing its individual identity.
        """
        agent, bl = self.agent, self.agent.blstats
        if agent.elbereth_blocked():
            self._elbereth_resting = False
            self._rest_hp_prev = None
            if mode != 'rest' and getattr(self, '_ward_handoff_logged', None) != bl.time:
                self._ward_handoff_logged = bl.time
                agent.log(f'ELBERETH shared failed-rest handoff: {mode} respects active backoff')
            return True
        if not jf_config.ELBERETH_RETRY_CAP:
            return False
        here = (agent.current_level().key(), bl.y, bl.x)
        prev = getattr(self, '_rest_hp_prev', None)
        adj_h = [m for m in near if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1]
        # NetHack 3.6.7 monmove.c:164-184, mhitu.c:2286-2309: Elbereth does not stop
        # non-adjacent gaze, ranged, or unseen damage. When ELBERETH_BREAK_NONADJ_DAMAGE
        # is enabled, repeated HP drops on the same square trigger the backoff even with no adjacent hostile.
        has_source = bool(adj_h) or jf_config.ELBERETH_BREAK_NONADJ_DAMAGE
        inv_ = getattr(agent, 'inventory', None)
        hp_low_typo = bl.hitpoints * 5 < bl.max_hitpoints * 2
        if (not hp_low_typo and jf_config.SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1
                and adj_h and bl.hitpoints * 5 < bl.max_hitpoints * 3):
            try:
                import escalation
                adj_dpt = sum(escalation.their_dpt(m[3].mname, bl.armor_class) for m in adj_h)
                hp_low_typo = adj_dpt > 0 and (bl.hitpoints / adj_dpt) < 3.0
            except Exception:  # noqa: BLE001
                hp_low_typo = False
        typo_retry_window = (
            jf_config.SOKO_BUGFIX_QUARTET_V1
            and bool(adj_h)
            and inv_ is not None
            and (inv_.engraving_below_me or '').lower() != 'elbereth'
            and not any(self._melee_ignores_elbereth(m[3]) for m in adj_h)
            and not agent.character.prop.blind and not agent.character.prop.hallu
            and hp_low_typo
            and agent.losing_fight()
        )
        if (not typo_retry_window
                and jf_config.EARLY_WATER_DEMON_FIX_V1
                and bool(adj_h)
                and inv_ is not None
                and (inv_.engraving_below_me or '').lower() != 'elbereth'
                and not any(self._melee_ignores_elbereth(m[3]) for m in adj_h)
                and not agent.character.prop.blind and not agent.character.prop.hallu
                and any(getattr(m[3], 'mname', '') in ('water demon', 'Juiblex', 'Yeenoghu')
                        for m in adj_h)):
            typo_retry_window = True
        if not typo_retry_window and prev is not None and prev[0] == here and bl.hitpoints < prev[1] and \
                has_source and bl.time - prev[2] <= 3:
            hits = [t for t in self.__dict__.setdefault('_rest_hits', []) if bl.time - t <= 10] + [bl.time]
            self._rest_hits = hits
            if len(hits) >= 2:
                agent._elbereth_block = (here, bl.time + 20)
                self._rest_hits = []
                self._elbereth_resting = False
                self._rest_hp_prev = None
                names = [m[3].mname for m in (adj_h or near)]
                agent.log(f'ELBERETH not protecting us ({len(hits)} hits in 10 turns at {bl.hitpoints}/'
                          f'{bl.max_hitpoints} HP, {names}): fighting instead')
                agent.log(f'ELBERETH shared failed-rest handoff: {mode} yields to survival control')
                return True
        self._rest_hp_prev = (here, bl.hitpoints, bl.time)
        return False

    @Strategy.wrap
    @_hold_loop
    def elbereth_rest(self):
        agent = self.agent
        bl = agent.blstats
        if self.shot_recently():
            self._elbereth_resting = False
            yield False
        resting = self._elbereth_resting
        threshold = ELBERETH_REST_UNTIL if resting else ELBERETH_REST_BELOW
        if not resting and jf_config.SOKO_TOP_REST and agent.current_level().key() == (Level.SOKOBAN, 1):
            # (2026-09-30) the top level's zoo pours out while we fight in its doorway: rest on Elbereth from 60% HP
            # there, not 40% (dev80 s10290: 38/86 = 44% entering the zoo -> engulfed by an ochre jelly, dead)
            top_thr = 0.70 if jf_config.SOKO_PRE_ELBERETH_MAX_V2 else jf_config.SOKO_TOP_REST
            threshold = max(threshold, top_thr)
        elif (not resting and jf_config.FIND_SOKO_PRE_ELB_V1
              and agent.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM
              and int(bl.depth) >= 4 and int(bl.experience_level) >= 8
              and getattr(getattr(agent.global_logic, 'milestone', None), 'name', '') == 'FIND_SOKOBAN'):
            threshold = max(threshold, 0.55)
        elif (not resting and jf_config.SOKO_LOWER_COMBAT_V1
              and agent.current_level().key()[0] == Level.SOKOBAN
              and agent.current_level().key()[1] in (2, 3, 4)
              and (jf_config.SOKO_PRE_ELBERETH_MAX_V2 or not agent.is_safe_to_pray(500))):
            threshold = max(threshold, 0.55)
        # (2026-10-10) DRAINER_ELBERETH: a level drainer next to us (barrow wight's sword, vampires' bite: AD_DRLI) costs
        # levels for good -- hunt11 s10968 went XL 9 -> 5 trading blows with a barrow wight, then died. They respect
        # Elbereth: rest on it from 90% HP. (Not wraiths: their corpse is a level back.)
        if jf_config.DRAINER_ELBERETH and any(
                getattr(m[3], 'mname', '') in ('barrow wight', 'vampire', 'vampire lord', 'nalfeshnee') and
                max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 2 for m in agent.get_visible_monsters()):
            threshold = max(threshold, 0.9)
        # (2026-09-30) FAST_KILLER_VIGIL: a fast hitter that respects Elbereth (a leocrotta: speed 18, 3 attacks) flees
        # off the rest radius and is back before we can react -- dev64 s10313 walked off its Elbereth at 50/74 HP two
        # turns after 'The leocrotta turns to flee', re-engraved next to it and took 31+19 in one turn (dead). 17 of 44
        # Sokoban deaths today were leocrottas. While one was seen within 20 turns, stay on the engraving (searching
        # keeps it) until HP is 90%+.
        vigil = False
        if jf_config.FAST_KILLER_VIGIL:
            try:
                import escalation
                for m in agent.get_visible_monsters():
                    pm = m[3]
                    if getattr(pm, 'mmove', 0) > 12 and not self._ignores_elbereth(pm) and \
                            max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 8 and \
                            not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]:
                        self._fast_hostile_seen = (bl.time, getattr(pm, 'mname', '?'))   # for wipe_hold_elbereth
                    if getattr(pm, 'mmove', 0) > 12 and not self._ignores_elbereth(pm) and \
                            max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 8 and \
                            2 * escalation.their_dpt(getattr(pm, 'mname', ''), bl.armor_class) >= bl.hitpoints:
                        self._fast_killer_seen = (bl.time, getattr(pm, 'mname', '?'))
            except Exception:  # noqa: BLE001
                pass
            seen = getattr(self, '_fast_killer_seen', None)
            vigil = seen is not None and bl.time - seen[0] <= 20 and bl.hitpoints < 0.9 * bl.max_hitpoints and \
                (agent.inventory.engraving_below_me or '').lower() == 'elbereth' and not agent.character.prop.blind
            # (2026-10-10) never hold the engraving against something that ignores it (disc134 s10348: 'staying on the
            # engraving' for a panther seen earlier while a Grey-elf -- an @ -- cut it down), nor on hallucinated names
            # (s10352 re-engraved next to 'Dispater')
            ignorer_adj = any(self._ignores_elbereth(m[3]) and max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1
                              for m in agent.get_visible_monsters())
            if ignorer_adj or agent.character.prop.hallu or self.pyrolisk_gaze_exposed():
                vigil = False
            # (2026-10-10) the engraving got smudged ('[l erc?h' after an ochre jelly engulfed us) with the fast killer
            # next to us: write it again instead of trading blows (hunt4 s10920: 48 -> 0 HP vs a leocrotta in 2 turns)
            fh = getattr(self, '_fast_hostile_seen', None)
            try:
                import escalation as _esc
                # only a fast hitter that can kill us within ~3 turns (hunt6: re-engraved next to a kitten / giant ant
                # it should simply kill, taking hits while writing)
                fk_adj = fh is not None and bl.time - fh[0] <= 2 and any(
                    getattr(m[3], 'mname', '') == fh[1] and utils.adjacent((m[1], m[2]), (bl.y, bl.x)) and
                    3 * _esc.their_dpt(fh[1], bl.armor_class) >= bl.hitpoints
                    for m in agent.get_visible_monsters())
            except Exception:  # noqa: BLE001
                fk_adj = False
            # at most 3 re-engraves per 50 turns, then a 100-turn pause (hunt7: 600 turns re-engraving next to a gray
            # unicorn while HP kept falling -- if writing doesn't stop the damage, fight)
            rh = [t for t in self.__dict__.setdefault('_reengrave_t', []) if bl.time - t <= 50]
            self._reengrave_t = rh
            if len(rh) >= 3:
                self._reengrave_off = bl.time + 100
                self._reengrave_t = []
            if bl.time < getattr(self, '_reengrave_off', -1):
                fk_adj = False
            if jf_config.VIGIL_REENGRAVE and fk_adj and not vigil and not ignorer_adj and not agent.character.prop.hallu and \
                    bl.hitpoints < 0.6 * bl.max_hitpoints and \
                    (agent.inventory.engraving_below_me or '').lower() != 'elbereth' and \
                    not agent.elbereth_blocked() and agent.can_engrave() and not agent.character.prop.blind:
                if (jf_config.P30_CRITICAL_PREEMPT_V1
                        and agent.current_level().dungeon_number != Level.SOKOBAN
                        and agent._critically_low_hp()
                        and (agent.is_safe_to_pray(500) or agent._critical_healing_potion() is not None)):
                    yield False
                if self._elbereth_rest_damage_blocked(self._near_hostiles(), 'reengrave'):
                    yield False
                yield True
                self._elbereth_resting = True
                agent.log(f'ELBERETH vigil: re-engraving next to the {fh[1]} '
                          f'(engraving {(agent.inventory.engraving_below_me or "")!r}, HP {bl.hitpoints}/{bl.max_hitpoints})')
                self._reengrave_t.append(bl.time)
                agent.engrave('Elbereth')
                return
        if vigil:
            if self._elbereth_rest_damage_blocked(self._near_hostiles(), 'vigil'):
                yield False
            if not getattr(self, '_vigil_logged', None) == (seen[1], seen[0] // 20):
                self._vigil_logged = (seen[1], seen[0] // 20)
                agent.log(f'ELBERETH vigil: a {seen[1]} was near {bl.time - seen[0]} turns ago, HP '
                          f'{bl.hitpoints}/{bl.max_hitpoints}: staying on the engraving')
            yield True
            self._elbereth_resting = True
            agent.search()
            return
        # a fast hitter (a leocrotta took a dive from 100 to 14 HP in 6 turns) can't be outrun: hide
        # behind Elbereth as soon as HP falls fast, not only below 40%
        falling = not resting and (self._fast_hp_loss() or self._ttd_low() or agent.losing_fight()) and \
            bl.time >= getattr(self, '_rest_off_until', -1)
        if (bl.hitpoints >= threshold * bl.max_hitpoints and not falling) or \
                agent.current_level().dungeon_number == GEHENNOM:
            self._elbereth_resting = False
            yield False
        if (jf_config.P30_CRITICAL_PREEMPT_V1
                and agent.current_level().dungeon_number != Level.SOKOBAN
                and agent._critically_low_hp()
                and (agent.is_safe_to_pray(500) or agent._critical_healing_potion() is not None)):
            self._elbereth_resting = False
            yield False
        if DIG_ESCAPE and self._dig_escape_action() is not None:
            # a digger digs on its Elbereth instead of resting on it: the hole leaves this level's monsters
            # behind (base-public s0 rested among Medusa-4's snakes, then fought them from the square)
            self._elbereth_resting = False
            yield False
        near = self._near_hostiles()
        # a lone weak monster is better killed than hidden from (engraving gives it a free hit)
        if len(near) == 1 and getattr(near[0][3], 'mlevel', 99) <= 2 and bl.hitpoints >= 6:
            self._elbereth_resting = False
            yield False
        # REST_FIGHT_WEAK: ... at any HP when one blow kills it (makemon difficulty <= 2, not faster than us): the
        # engraving is a sure free attack and a dust typo (1 in 25 letters, 28% per word) another; our swing kills
        # ~3 times in 4. With HOLD_LOOP the rest really holds, and an XL2 at 5/20 HP died engraving twice next to a
        # goblin that the leaked attack used to kill (gc-h3smoke public s4 vs base3)
        if jf_config.REST_FIGHT_WEAK and len(near) == 1 and getattr(near[0][3], 'difficulty', 99) <= 2 and \
                getattr(near[0][3], 'mmove', 99) <= 12 and \
                getattr(near[0][3], 'mname', '') not in _only_ranged_monsters():
            self._elbereth_resting = False
            yield False
        # (2026-09-30) blind is fine on our own BURNED Elbereth (lightning blinds; monsters still see the engraving)
        burned_here = getattr(agent, '_burned_elbereth', None) == (agent.current_level().key(), bl.y, bl.x)
        impaired_engrave = False
        if (jf_config.L1_COMBAT_WAND_FIX_V1
                or jf_config.GLOBAL_HALLU_FIX_V1
                or (jf_config.SOKO_HALLU_FIX_V1 and agent.current_level().dungeon_number == Level.SOKOBAN)) and not burned_here:
            # engrave.c:1055-1057: dust Elbereth fails 99.6% while hallu, 90% while stunned, 71% while confused.
            pmask = int(getattr(bl, 'prop_mask', 0))
            if jf_config.L1_COMBAT_WAND_FIX_V1:
                impaired_engrave = bool(agent.character.prop.hallu) or bool(
                    pmask & (nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN)
                )
            else:
                impaired_engrave = bool(agent.character.prop.hallu) or bool(pmask & nh.BL_MASK_HALLU)
        if not near or any(self._ignores_elbereth(m[3]) for m in near) or self.pyrolisk_gaze_exposed() or \
                (agent.character.prop.blind and not burned_here) or impaired_engrave or agent.character.prop.polymorph:
            self._elbereth_resting = False
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if burned_here and agent.character.prop.blind:
            engraving = 'elbereth'   # can't read it blind (engrave.c: sensed only by touch), but we burned it
        if agent.elbereth_blocked() or (engraving != 'elbereth' and not agent.can_engrave()):
            _free_elb = (
                agent.has_free_hand()
                if ((jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_FREEHAND_DEMON_FIX_V1)
                    and callable(getattr(agent, 'has_free_hand', None)))
                else not agent.hands_welded()
            )
            if jf_config.ELB_STEP_BLOCKED_V1 and not agent.character.prop.polymorph and _free_elb:
                from .combat.fight_heur import _engravable_neighbour
                sq = _engravable_neighbour(agent, near)
                if sq is not None and not self._elbereth_rest_damage_blocked(near):
                    yield True
                    agent.log(f'ELB_STEP_BLOCKED_V1 stepping off blocked/un-engravable {(bl.y, bl.x)} -> {sq} '
                              f'vs {[m[3].mname for m in near]}')
                    try:
                        agent.move(*sq)
                    except AgentPanic:
                        pass
                    return
            self._elbereth_resting = False
            yield False
        # (bug fix 2026-09-29) Elbereth stalemate: a crowd that respects it waits around us while we're at full HP, and
        # the fast-loss / ttd trigger restarts the rest every step (b22_1 s57657: 7618 restarts over ~6000 turns, then
        # Fainting; rep 10/216 games). After 100 turns of resting at >= 90% HP on one square, that trigger is off for
        # 150 turns: fight from here or walk away (a real HP drop still rests).
        if jf_config.REST_STALEMATE:
            here = (agent.current_level().key(), bl.y, bl.x)
            st = getattr(self, '_full_rest', None)
            if bl.hitpoints >= 0.9 * bl.max_hitpoints:
                if st is None or st[0] != here or bl.time - st[2] > 20:
                    st = self._full_rest = [here, bl.time, bl.time]
                st[2] = bl.time
                stalemate_lim = 100
                if (jf_config.SOKO_ZOO_HOLE_AND_LEO_V1
                        and agent.current_level().dungeon_number == Level.SOKOBAN
                        and agent.losing_fight()
                        and any(getattr(m[3], 'mmove', 0) > 12 and not self._ignores_elbereth(m[3]) for m in near)):
                    stalemate_lim = 250
                if bl.time - st[1] >= stalemate_lim:
                    self._full_rest = None
                    self._rest_off_until = bl.time + 150
                    self._elbereth_resting = False
                    agent.log(f'ELBERETH stalemate: {bl.time - st[1]} turns resting at full HP among '
                              f'{[m[3].mname for m in near][:6]}: no rest trigger for 150 turns')
                    yield False
            else:
                self._full_rest = None
        yield True
        if os.environ.get("JF_REST_TRACE") == "1":
            cond = int(agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) if agent.last_observation is not None else 0
            flags = [n for n, m in (('conf', nh.BL_MASK_CONF), ('stun', nh.BL_MASK_STUN), ('hallu', nh.BL_MASK_HALLU),
                                    ('blind', nh.BL_MASK_BLIND)) if cond & m]
            agent.log(f'REST step: cond={flags} hp={bl.hitpoints}/{bl.max_hitpoints} engr={engraving!r} '
                      f'near={[(m[3].mname, int(m[0])) for m in near]} msg={(agent.message or "")[:90]!r}')
        if self._elbereth_rest_damage_blocked(near):
            yield False
        if not self._elbereth_resting:
            agent.log(f'ELBERETH rest start: {[m[3].mname for m in near]}')
        self._elbereth_resting = True
        self._hold_squares.add((agent.current_level().key(), bl.y, bl.x))
        if engraving != 'elbereth':
            agent.engrave('Elbereth')
            return
        if os.environ.get("JF_EAT_WHEN_HUNGRY") == "1" and bl.hunger_state >= Hunger.HUNGRY:
            # (ours) resting on Elbereth is the safe moment to eat; the rest loop never let the (lower-priority) eating
            # strategy run, and bots fainted on their Elbereth square with food rations in the pack
            food = [i for i in agent.edible_carried_food()
                    if not agent.inventory.tin_eating_blocked(i)]
            if food:
                agent.log(f'ELBERETH rest: eating {food[0].text!r} while the monsters keep away')
                agent.inventory.eat(food[0])
                return
            # An eligible corpse under the ward cannot reach the lower-priority
            # floor-eating strategy while this rest holds. Reuse its age, shop,
            # cure-reserve and identity checks, without leaving this square.
            # NetHack 3.6.7: monmove.c:164-184; eat.c:52-53,1606-1624.
            if agent.eat_corpses_from_ground(only_below_me=True).run(return_condition=True):
                agent.log('ELBERETH rest: underfoot corpse handoff completed')
                return
        agent.search()

    WATER_DEMON = None
    RAVEN = None

    @Strategy.wrap
    @_hold_loop
    def water_demon_vigil(self):
        """A water demon released by a fountain dip summons other demons whenever it attacks in melee
        (mhitu.c, 1 in 13): one fetched Yeenoghu within two turns. Demons respect Elbereth and a scared
        monster doesn't melee, so stand on Elbereth (never attacking from it) while one is close."""
        agent = self.agent
        turn = agent.blstats.time
        if 'You unleash a water demon' in agent.message:
            self._demon_vigil_until = turn + (jf_config.DEMON_VIGIL_TURNS if jf_config.DEMON_FIX else 150)
        if self.shot_recently():
            yield False
        level = agent.current_level()
        if level.dungeon_number == GEHENNOM:
            yield False
        if DiveLogic.WATER_DEMON is None:
            DiveLogic.WATER_DEMON = MON.from_name('water demon')
        y0, x0 = agent.blstats.y, agent.blstats.x
        # DEMON_FIX: hold while a demon is anywhere close, not just within 2 -- at 3+ fight2 threw daggers
        # at it from the Elbereth square, which erases the engraving (jf14 s11: 'Olbereth', then melee)
        radius = jf_config.DEMON_VIGIL_RADIUS if jf_config.DEMON_FIX else 2
        all_demons = list(zip(*utils.isin(agent.glyphs, [DiveLogic.WATER_DEMON]).nonzero()))
        if jf_config.EARLY_WATER_DEMON_FIX_V1 and not agent.character.prop.hallu and callable(getattr(agent, 'get_visible_monsters', None)):
            pm_e = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
            all_demons = [
                (int(my_d), int(mx_d))
                for _, my_d, mx_d, mon_d, _ in agent.get_visible_monsters()
                if (pm_e is None or not pm_e[my_d, mx_d])
                and getattr(mon_d, 'mname', '') in ('water demon', 'Juiblex', 'Yeenoghu')
            ]
        if jf_config.COMBAT_SURVIVAL_V1:
            if getattr(agent.blstats, 'hunger_state', 0) >= Hunger.WEAK:
                yield False
            pm = getattr(getattr(agent, 'monster_tracker', None), 'peaceful_monster_mask', None)
            all_demons = [p for p in all_demons if pm is None or not pm[p[0], p[1]]]
            if all_demons and int(agent.blstats.depth) <= 8:
                if any(max(abs(p[0] - y0), abs(p[1] - x0)) <= max(radius, 5) for p in all_demons):
                    vcap = self.__dict__.setdefault('_demon_vigil_cap', {})
                    lk = level.key()
                    if lk not in vcap:
                        vcap[lk] = turn + 150
                    if turn <= vcap[lk] or (
                        jf_config.EARLY_WATER_DEMON_FIX_V1
                        and any(max(abs(p[0] - y0), abs(p[1] - x0)) <= 2 for p in all_demons)
                    ):
                        self._demon_vigil_until = max(
                            self._demon_vigil_until,
                            turn + 30 if jf_config.EARLY_WATER_DEMON_FIX_V1 else min(turn + 30, vcap[lk]),
                        )
        if turn > self._demon_vigil_until:
            yield False
        demons = [p for p in all_demons if max(abs(p[0] - y0), abs(p[1] - x0)) <= radius]
        if not demons:
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        # DEMON_FIX: the dip leaves us standing on the fountain, where 'You can't write on the fountain!':
        # the old vigil gave up there and fought -- the demon summoned three more in three turns and an
        # XL7 died at T14764 (jf16 s8). Step off to the free square farthest from the demons first.
        if jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_FREEHAND_DEMON_FIX_V1:
            # Never step off in a ping-pong loop when hero-state (polymorph or !freehand()) prevents engraving on every square.
            free_fn = getattr(agent, 'has_free_hand', None)
            hero_can_write = (not getattr(agent.character.prop, 'polymorph', False)) and (
                free_fn() if callable(free_fn)
                else not (callable(getattr(agent, 'hands_welded', None)) and agent.hands_welded())
            )
            if not hero_can_write and engraving != 'elbereth':
                yield False
        if jf_config.DEMON_FIX and engraving != 'elbereth' and \
                (level.objects[y0, x0] in G.FOUNTAIN or not agent.can_engrave()):
            spot = self._demon_step_off(all_demons)
            if spot is None:
                yield False
            yield True
            agent.log(f'DEMON vigil: stepping off the fountain to {spot} to engrave')
            agent.move(*spot)
            return
        if engraving != 'elbereth' and not agent.can_engrave():
            yield False
        yield True
        if engraving != 'elbereth':
            agent.log('DEMON vigil: Elbereth against the water demon')
            agent.engrave('Elbereth')
            if ((jf_config.COMBAT_SURVIVAL_V1 or jf_config.COMBAT_ELBERETH_LOSING_V1 or jf_config.D4_HEAVY_PRE_ELBERETH_V1
                 or jf_config.EXCAL_XL5_V1 or jf_config.PROTECT_EXCALIBUR_JUNK_V1
                 or jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_FREEHAND_DEMON_FIX_V1
                 or ((jf_config.SOKO_DOORSTEP_EXCAL_V2 or jf_config.EXCAL_DOORSTEP_FIX_V1) and getattr(agent.global_logic, '_doorstep_excal_active', False)))
                    and not agent.character.prop.blind and not agent.character.prop.hallu
                    and (agent.inventory.engraving_below_me or '').lower() != 'elbereth'):
                agent.log(f'DEMON vigil: dust typo {agent.inventory.engraving_below_me!r}, rewriting Elbereth')
                agent.engrave('Elbereth')
            return
        agent.search(1)

    def _demon_step_off(self, demons):
        """An adjacent square we can walk to and engrave on: known floor/corridor (not a fountain, trap,
        door or water), no monster on it; the one farthest from the demons."""
        agent = self.agent
        level = agent.current_level()
        y0, x0 = agent.blstats.y, agent.blstats.x
        best = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = y0 + dy, x0 + dx
                if (dy, dx) == (0, 0) or not (0 <= y < level.walkable.shape[0] and 0 <= x < level.walkable.shape[1]):
                    continue
                terrain = level.objects[y, x]
                _strict = jf_config.D4_HEAVY_PRE_ELBERETH_V1 or jf_config.EXCAL_XL5_V1
                if not level.walkable[y, x] or not (terrain in PLAIN_FLOOR or (not _strict and terrain == -1)) or \
                        (_strict and (y, x) == getattr(agent, '_forbidden_engrave_position', None)) or \
                        agent.monster_tracker.monster_mask[y, x] or level.intact_doors[y0, x0] and dy and dx:
                    continue
                far = min((max(abs(p[0] - y), abs(p[1] - x)) for p in demons), default=9)
                if best is None or far > best[0]:
                    best = (far, (y, x))
        return None if best is None else best[1]

    @Strategy.wrap
    def leave_minetown_hallucinating(self):
        """Hallucinating in Minetown every monster looks random, so any fight may hit a peaceful and bring
        the Watch (killing even an angry watchman is murder: Luck -2). Take the nearest stairs out."""
        agent = self.agent
        level = agent.current_level()
        # (bug fix 2026-09-29) Minetown may not be identified yet (disc5 s10106: 3 murders on Mines 3 while hallucinating):
        # dungeon.def puts it on Mines level 3 or 4; a known shop or altar also means town-like peacefuls
        # (fix 2026-09-29) a Mines 3/4 level counts only with town features (doors, fountains, an altar -- Mines fillers have
        # none, see _hunt_level_ok): otherwise hallucinating bots ping-ponged 3 <-> 4 (id2, 130 stair trips)
        town_features = utils.isin(level.objects, G.DOORS, G.FOUNTAIN, G.ALTAR).any()
        maybe_town = level.key() == agent.global_logic.minetown_level or \
            (level.dungeon_number == Level.GNOMISH_MINES and level.level_number in (3, 4) and town_features) or \
            level.shop.any() or bool(level.altars)
        if not agent.character.prop.hallu:
            if jf_config.EARLY_MECH_FIXES_V1 and getattr(self, '_hallu_left_levels', None):
                self._hallu_left_levels.clear()
            yield False
        if not maybe_town:
            yield False
        if jf_config.EARLY_MECH_FIXES_V1 and level.dungeon_number == Level.DUNGEONS_OF_DOOM:
            by_h, bx_h = int(agent.blstats.y), int(agent.blstats.x)
            sh_int = getattr(level, 'shop_interior', None)
            in_shop_h = bool(level.shop[by_h, bx_h] or (sh_int is not None and sh_int[by_h, bx_h]))
            inv_h = getattr(agent, 'inventory', None)
            if not in_shop_h and (getattr(inv_h, 'engraving_below_me', None) or '').lower() == 'elbereth':
                yield False
            if level.key() in getattr(self, '_hallu_left_levels', ()):
                yield False
        if (jf_config.SOKO_BUGFIX_QUARTET_V1
                and level.dungeon_number != Level.GNOMISH_MINES
                and (agent.blstats.hitpoints * 3 < agent.blstats.max_hitpoints or agent.blstats.hitpoints < 20)):
            yield False
        dis = agent.bfs()
        if level.key() == (Level.DUNGEONS_OF_DOOM, 1) and \
                utils.isin(level.objects, G.STAIR_UP).any() and \
                getattr(self, '_surface_shop_exit_logged', None) != agent.blstats.time:
            self._surface_shop_exit_logged = agent.blstats.time
            agent.log('HALLU shop escape: exclude surface exit; retain normal survival control')
        _hallu_arr = getattr(self, '_hallu_arrival_stair', None) if (jf_config.P35_WAVE_A_V1 or jf_config.EARLY_MECH_FIXES_V1) else None
        _hallu_arr_cd = 120 if jf_config.EARLY_MECH_FIXES_V1 else 20
        stairs = [(dis[y, x], y, x) for y, x in zip(*utils.isin(level.objects, G.STAIR_UP, G.STAIR_DOWN).nonzero())
                  if dis[y, x] != -1 and (not jf_config.SHARED_STAIR_RETREAT_STATE or
                      self.planned_stair_available(level, y, x)) and not (
                      level.key() == (Level.DUNGEONS_OF_DOOM, 1) and
                      level.objects[y, x] in G.STAIR_UP) and not (
                      _hallu_arr is not None and _hallu_arr[0] == level.key()
                      and (_hallu_arr[1], _hallu_arr[2]) == (int(y), int(x))
                      and int(agent.blstats.time) - _hallu_arr[3] <= _hallu_arr_cd)]
        # do.c:1124-1136: the surface upstairs exits the dungeon, rather
        # than escaping a shop. Declining its prompt leaves us here; selecting
        # it again starved the scheduler of actual turns in disc194.
        if not stairs:
            if jf_config.SHARED_STAIR_RETREAT_STATE:
                blocked = [(int(y), int(x), int(self._avoid_stairs_until[(level.key(), (y, x))]))
                           for y, x in zip(*utils.isin(level.objects, G.STAIR_UP, G.STAIR_DOWN).nonzero())
                           if dis[y, x] != -1 and not self.planned_stair_available(level, y, x)]
                marker = (level.key(), tuple(blocked))
                if blocked and getattr(self, '_stair_deferral_logged', None) != marker:
                    self._stair_deferral_logged = marker
                    agent.log('STAIR escape_deferred ' + json.dumps(dict(
                        level=list(map(int, level.key())), blocked_yx_until=blocked,
                        reason='existing retreat avoidance', turn=int(agent.blstats.time))))
            yield False
        yield True
        _, y, x = min(stairs)
        if jf_config.SHARED_STAIR_RETREAT_STATE and (
                agent.current_level().key() != level.key()
                or level.objects[y, x] not in G.STAIR_UP | G.STAIR_DOWN
                or not self.planned_stair_available(level, y, x)):
            return  # A survival preemption may have changed the planned edge.
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        agent.log('HALLU leaving Minetown')
        _left_key = level.key()
        agent.move('<' if level.objects[y, x] in G.STAIR_UP else '>')
        if jf_config.P35_WAVE_A_V1 or jf_config.EARLY_MECH_FIXES_V1:
            if agent.current_level().key() != _left_key:
                self.__dict__.setdefault('_hallu_left_levels', set()).add(_left_key)
            self._hallu_arrival_stair = (
                agent.current_level().key(),
                int(agent.blstats.y),
                int(agent.blstats.x),
                int(agent.blstats.time),
            )

    @Strategy.wrap
    @_hold_loop
    def faint_shelter(self):
        """Starving (Weak or worse), no food carried, prayer not yet safe: wait on Elbereth."""
        agent = self.agent
        bl = agent.blstats
        if self.shot_recently():
            yield False
        # after a failed prayer no prayer is coming (the god stays angry): waiting only starves, and it
        # blocked the rescue dive (two replays sat on Elbereth until 'died of starvation')
        # a vault guard (we were teleported into a vault) must be answered and followed out, and guards
        # ignore Elbereth: a sheltering XL7 ignored "Please drop that gold and follow me" and was killed
        if utils.isin(agent.glyphs, G.GUARD).any():
            yield False
        if not jf_config.FAINT_SHELTER or bl.hunger_state < Hunger.WEAK or agent.prayer_failed or \
                agent.current_level().dungeon_number == GEHENNOM or agent.character.prop.blind or \
                agent.edible_carried_food():
            yield False   # (carried food the bot won't eat, e.g. wolfsbane or a sacrifice corpse, doesn't count)
        if bl.hunger_state >= Hunger.FAINTING:
            prayer_due = agent.fainting_prayer_due()
        else:
            prayer_due = agent.is_safe_to_pray(agent.SAFE_HUNGER_PRAYER_GAP)
        near = self._near_hostiles()
        # the prayer comes next; a monster Elbereth can't stop is the fight's business
        if prayer_due or any(self._ignores_elbereth(m[3]) for m in near):
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if engraving != 'elbereth' and not agent.can_engrave():
            yield False
        # This runs above fight2: fighting while Fainting is what kills (each faint is several helpless
        # turns; a pony killed a fainting XL8 that kept trading blows). With everything near respecting
        # Elbereth, engrave even next to a monster (one free hit) and then just wait on it.
        yield True
        if engraving != 'elbereth':
            agent.log(f'FAINT shelter: Elbereth while starving {[m[3].mname for m in near]}')
            agent.engrave('Elbereth')
            return
        agent.search(1 if near else 5)

    _PASSIVE_SESSILE = frozenset(('brown mold', 'yellow mold', 'green mold', 'red mold', 'shrieker', 'floating eye',
                                  'acid blob', 'gas spore', 'lichen'))

    @Strategy.wrap
    @_hold_loop
    def faint_guard(self):
        """Weak or Fainting, no prayer due yet, and a monster close: stand on Elbereth instead of fighting.

        eat.c newuhs(): the Weak->Fainting transition always faints at once (u.uhs <= WEAK), and every
        later turn faints with rn2(20 - uhunger/10) >= 19 (10%/turn at uhunger -10, 37% at -100), each
        faint lasting 10 - uhunger/10 turns. With no prayer before the 1100-turn gap, 8 of the 18 Dlvl-1
        grind deaths in the HEAD baselines were fainted melee deaths at 63-84 HP (hill orcs public s3/s7,
        a single bat jf14 s6, rothes jf14 s12/jf26 s9, werejackal pack jf25 s14). Scared monsters don't
        melee (monmove.c distfleeck/onscary), so a faint on an Elbereth square is safe from them. Unlike
        FAINT_SHELTER this only holds while a monster is close, so the grind still hunts and eats the rest
        of the time (a lone newt/rat/jackal is still fought: it is food and can't kill us)."""
        agent = self.agent
        bl = agent.blstats
        # FAINT_GUARD_RESCUE: after a failed prayer (the rescue dive) no prayer is coming, but a faint next to a
        # monster still kills before starvation does (base2-jf25 s0/s3: fainted on Dlvl 2-3 of the rescue among
        # a wererat pack / a dwarf zombie and kobold mummy); hold only while the threat is close (no idle hold)
        rescue_guard = (jf_config.FAINT_GUARD_RESCUE and agent.prayer_failed and self.rescue) or (
            (jf_config.NO_RESCUE_DIVE_SOKO_V1 or jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or jf_config.PF_PURE_RESCUE_V1)
            and agent.prayer_failed
            and os.environ.get("JF_SOKO_ROUTE") == "1"
            and not self.diving
        )
        # CAMP_GUARD: a tool-less planned dive (the Mines camp) is guarded like the grind, idle hold included
        camp_guard = jf_config.CAMP_GUARD and self.diving and not self.rescue and not agent.prayer_failed and \
            self.digging_tool() is None
        _no_prayer_unluck = (
            jf_config.SHOP_SAFE_LYCAN_V1
            and getattr(agent, '_friday13_unluck', False)
            and not (jf_config.EARLY_MECH_FIXES_V1
                     and int(bl.time) < getattr(agent, '_friday13_luck_safe_until', -1))
            and not any(
                i.is_unambiguous() and i.object.name == 'luckstone' and i.status != Item.CURSED
                for i in flatten_items(agent.inventory.items)
            )
        )
        if not jf_config.FAINT_GUARD or (self.diving and not rescue_guard and not camp_guard) or \
                bl.hunger_state < Hunger.WEAK or \
                ((agent.prayer_failed or _no_prayer_unluck) and not rescue_guard) or \
                agent.current_level().dungeon_number == GEHENNOM or agent.character.prop.blind or \
                agent.edible_carried_food():
            yield False
        # a vault guard must be answered and followed (see faint_shelter)
        if utils.isin(agent.glyphs, G.GUARD).any():
            yield False
        if self.shot_recently():
            yield False
        fainting = bl.hunger_state >= Hunger.FAINTING
        # emergency_strategy (above us) prays when the prayer is due; don't hold when it is about to
        if fainting:
            if agent.fainting_prayer_due():
                yield False
        elif agent.is_safe_to_pray(agent._hunger_prayer_gap()) and not agent._eat_before_praying():
            yield False
        y0, x0 = bl.y, bl.x

        def relevant(m):
            # what can't come to us is no threat unless already adjacent, and a passive one not even then
            # (the first version held against a red mold and a floating eye: public s8)
            if getattr(m[3], 'mmove', 12) <= 3:
                return max(abs(m[1] - y0), abs(m[2] - x0)) <= 1 and \
                    getattr(m[3], 'mname', '') not in self._PASSIVE_SESSILE
            return True

        near = [m for m in self._near_hostiles(radius=jf_config.FAINT_GUARD_RADIUS) if relevant(m)]
        # FAINT_GUARD_IDLE: wait out the faints on Elbereth even with nothing in view -- a bat arrived during a
        # faint and killed a 60-HP XL5 before the bot had a conscious turn to react (jf14 s6: 'You stop
        # searching.  The bat misses!  You faint from lack of food.'). From ~30 turns into Weak (the Weak->
        # Fainting faint comes at nutrition 0, ~35-50 turns after Weak begins) until the prayer is due.
        weak_long = self._guard_weak_since is not None and \
            bl.time - self._guard_weak_since >= jf_config.FAINT_GUARD_IDLE_WEAK
        # ... and for a while after holding against a monster: the reactive guard let go when a werejackal
        # fled out of range, the bot walked off its Elbereth and fainted 10 turns later (gc-lf2 public s4)
        idle = jf_config.FAINT_GUARD_IDLE and (fainting or weak_long or bl.time < self._guard_hold_until) and \
            not rescue_guard
        if idle:
            level = agent.current_level()
            here = level.corpses_to_eat.get((y0, x0), {})
            if any(agent._is_corpse_editable(mid, age) for mid, age in here.items()):
                idle = False   # a meal underfoot: let its existing strategy have it
            elif agent.eat_staple_from_ground().check_condition():
                agent.log('FAINT hold yields to existing underfoot staple meal')
                idle = False
        if (not near and not idle) or any(self._ignores_elbereth(m[3]) for m in near):
            yield False

        def difficulty(m):
            return getattr(m[3], 'difficulty', 99)

        def trivial(m):
            # can't hurt a fainted 50+ HP Valkyrie much and is a meal: newt, jackal, sewer rat, goblin, kobold
            # (makemon difficulty 1, not faster than us)
            return difficulty(m) <= 1 and getattr(m[3], 'mmove', 99) <= 12

        if idle:
            threat = True
        elif fainting:
            # a rescue's faints only get longer (no prayer is coming): a lone newt bit a fainted 44-HP XL5 to death
            # in ~100 turns (rescue agent's SIM jf14 s8), so there a lone trivial monster is fought only above 70%
            fight_above = 0.7 if rescue_guard else 0.5
            threat = not (len(near) == 1 and trivial(near[0]) and bl.hitpoints >= fight_above * bl.max_hitpoints)
        else:
            # Weak: the faint is still up to ~50 turns away; hold only against what a single faint can't
            # afford: a real fighter (difficulty >= 4: hill orc, rothe, giant ant, dwarf, werejackal), a
            # fast biter (bat, giant bat, little dog), or two monsters above difficulty 1. The first version
            # (monster level >= 2) also held against lone iguanas and kobold lords, which a faint survives.
            threat = any(difficulty(m) >= 4 or (difficulty(m) >= 2 and getattr(m[3], 'mmove', 0) > 12)
                         for m in near) or sum(1 for m in near if not trivial(m)) >= 2
            fx = jf_config.FAINT_GUARD_FIGHT_XL
            if threat and fx and bl.experience_level >= fx and bl.hitpoints >= 0.7 * bl.max_hitpoints and \
                    all(difficulty(m) <= bl.experience_level - 3 for m in near):
                # (2026-09-30) hunger loop q11base s97704: Weak at 73/75 HP, XL8, it hid on Elbereth from a rothe, an
                # ape and a raven (all edible, all far below its level) until it fainted -- and died fainted. A strong
                # Weak hero kills its next meal instead of hiding from it
                threat = False
        if not threat:
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if engraving != 'elbereth' and (not agent.can_engrave() or agent.elbereth_blocked()):
            yield False
        yield True
        if near:
            self._guard_hold_until = bl.time + 20
        self._hold_squares.add((agent.current_level().key(), bl.y, bl.x))
        if engraving != 'elbereth':
            agent.log(f'FAINT guard ({"Fainting" if fainting else "Weak"}{", idle" if idle else ""}): Elbereth vs '
                      f'{[m[3].mname for m in near]} hp={bl.hitpoints}/{bl.max_hitpoints}')
            agent.log(f'FAINT food: carried nutrition {agent.inventory.carried_nutrition()}, edible carried '
                      f'{[x.text for x in (agent.edible_carried_food() or [])][:3]}')
            agent.engrave('Elbereth')
            return
        # one turn at a time while Fainting: a faint interrupting a counted search is read as a longer faint by
        # the faint-length hunger estimate (dive.update), ~30 nutrition too low at XL 7 (grind-food)
        agent.search(1 if near or fainting else 3)

    @Strategy.wrap
    def wipe_hold_elbereth(self):
        """HOLD_LOOP: once a hold is over (fed and healthy), don't stay on its Elbereth. A scared monster never
        comes to blows and fight2 won't attack from the square (-100), so the grind's search-in-place there
        farmed nothing: grind-food's g15h-public s10 stood on one square from T20000 to T130000 at XL 6, 97
        prayers, then a failed one. Engraving 'x' over it wipes the dust (1 turn); the tour only."""
        agent = self.agent
        bl = agent.blstats
        if not jf_config.HOLD_LOOP or self.diving or not self._hold_squares:
            yield False
        here = (agent.current_level().key(), bl.y, bl.x)
        if here not in self._hold_squares:
            yield False
        engraving = (agent.inventory.engraving_below_me or '').lower()
        if engraving != 'elbereth':
            self._hold_squares.discard(here)
            if getattr(self, '_durable_hold_square', None) == here:
                self._durable_hold_square = None
            yield False
        # the holds themselves run above us; don't undo a shelter that is about to be needed again
        if bl.hunger_state >= Hunger.WEAK or bl.hitpoints < ELBERETH_REST_UNTIL * bl.max_hitpoints or \
                agent.character.prop.blind or not agent.can_engrave():
            yield False
        if agent.hostile_near(3):
            # (2026-09-30) Luna autopsy q19 s10306: wiped with a gray unicorn, large cat, vampire bat and gnome mummy
            # around -- the shelter is still needed while they are here
            yield False
        fk = getattr(self, '_fast_hostile_seen', None)
        if fk is not None and bl.time - fk[0] <= 40 and fk[1] in jf_config.WIPE_FAST_NAMES:
            # (bug fix 2026-09-30) not with a fast killer about (dbg127 s10307: wiped at 80/89 = 90%, the vigil's cap,
            # 11 turns later the leocrotta took 71 -> 0 in two turns)
            yield False
        durable = getattr(self, '_durable_hold_square', None) == here
        if durable and self._hold_exit_square() is None:
            # Let ordinary exploration choose its next action rather than
            # repeatedly try an impossible dust overwrite or claim release.
            yield False
        yield True
        if not durable:
            agent.log(f'HOLD over: wiping our Elbereth at {here[1:]}')
            agent.engrave('x')
            if (agent.current_level().key(), agent.blstats.y, agent.blstats.x) != here:
                self._hold_squares.discard(here)
                return
            if agent.character.prop.blind or any(agent.last_observation['misc']):
                return  # deferred/unfinished floor verification is UNKNOWN
            if (agent.inventory.engraving_below_me or '').lower() != 'elbereth':
                self._hold_squares.discard(here)
                return
            if getattr(agent, '_last_engrave_material_refusal', None) != here:
                return
            self._durable_hold_square = here
        # Recheck protection needs after the failed overwrite's actual turn.
        bl = agent.blstats
        if bl.hunger_state >= Hunger.WEAK or bl.hitpoints < ELBERETH_REST_UNTIL * bl.max_hitpoints or \
                agent.hostile_near(3):
            return
        fk = getattr(self, '_fast_hostile_seen', None)
        if fk is not None and bl.time - fk[0] <= 40 and fk[1] in jf_config.WIPE_FAST_NAMES:
            return
        step = self._hold_exit_square()
        if step is None:
            return
        agent.log(f'HOLD over: leaving durable Elbereth at {here[1:]} via {step}')
        agent.move(*step)
        if agent.current_level().key() == here[0] and (agent.blstats.y, agent.blstats.x) == step:
            self._hold_squares.discard(here)
            self._durable_hold_square = None

    def _hold_exit_square(self):
        """One existing BFS edge onto previously visited, currently clear floor."""
        agent = self.agent
        if any(agent.last_observation['misc']) or int(agent.blstats.prop_mask) & (
                nh.BL_MASK_BLIND | nh.BL_MASK_STUN | nh.BL_MASK_CONF | nh.BL_MASK_HALLU):
            return None
        level = agent.current_level()
        distances = agent.bfs()
        floor = G.FLOOR | G.STAIR_UP | G.STAIR_DOWN
        for step in agent.neighbors(agent.blstats.y, agent.blstats.x, shuffle=False):
            if distances[step] == 1 and level.was_on[step] and not level.shop_interior[step] and \
                    agent.glyphs[step] in floor and level.objects[step] not in G.TRAPS:
                return step
        return None

    def _fast_hp_loss(self):
        bl = self.agent.blstats
        recent = [hp for t, hp in self._hp_history if t >= bl.time - RETREAT_WINDOW]
        return bool(recent) and max(recent) - bl.hitpoints >= RETREAT_FAST_LOSS * bl.max_hitpoints

    _DANGER_WANDS = ('teleportation', 'sleep', 'death', 'cold', 'fire', 'lightning', 'striking', 'magic missile',
                     'slow monster')

    @Strategy.wrap
    def wand_danger(self):
        """(ours) JF_WAND_DANGER: when turns-to-death < 4, zap the best identified wand at the most dangerous
        adjacent monster: teleportation first for an Elbereth-ignorer or boss (a minotaur lands elsewhere on the
        level), then sleep, the attack rays, striking (not a ray, so fight_heur's zap never used it), magic
        missile, slow monster. Known-empty wands are skipped. At most once per 3 turns."""
        agent = self.agent
        bl = agent.blstats
        if bl.time - getattr(self, '_wand_last', -99) < 3 or agent.character.prop.polymorph:
            yield False
        # (2026-10-10) hallucinating, monster names are random: hunt3 s1091x zapped its wand of digging down 3 levels in
        # a row (Dlvl 7 -> 9 at XL 8, mid-tour) to 'escape' a yellow dragon, a Grand Master and a winged gargoyle at full HP
        if agent.character.prop.hallu and bl.hitpoints >= bl.max_hitpoints / 2:
            yield False
        try:
            import escalation
        except Exception:  # noqa: BLE001
            yield False
        adj = [m for m in agent.get_visible_monsters() if utils.adjacent((bl.y, bl.x), (m[1], m[2]))]
        if not adj:
            yield False
        # (bug fix 2026-09-29) below the emergency's quaff line with a known healing potion, drink first: rep0 s90627
        # zapped striking at a captain at 7/96 HP and died with a potion of healing in the pack
        if jf_config.HEAL_BEFORE_WAND and (bl.hitpoints < bl.max_hitpoints / 3 or bl.hitpoints < 8) and any(
                i.is_unambiguous() and i.category == nh.POTION_CLASS and
                i.object.name in ('healing', 'extra healing', 'full healing')
                for i in flatten_items(agent.inventory.items)):
            yield False
        if (((jf_config.SOKO_41_COMBAT_SURVIVAL_V1 and agent.current_level().dungeon_number == Level.SOKOBAN)
             or (jf_config.P30_CRITICAL_PREEMPT_V1 and agent.current_level().dungeon_number != Level.SOKOBAN))
                and hasattr(agent, 'prayer_hold_until')
                and agent._critically_low_hp() and agent.is_safe_to_pray(500)):
            yield False
        dpts = [(escalation.their_dpt(getattr(m[3], 'mname', ''), bl.armor_class), m) for m in adj]
        total = sum(d for d, _ in dpts)
        # (ours) JF_WAND_EARLY: zap attack wands well before the last moment (72-game baseline: 28 danger zaps, 1
        # on Dlvl 1-3; 7 deaths at XL<=9 carried an identified attack wand) -- turns-to-death < 8 instead of < 4,
        # and in that early window only the attack wands (no dig-down escape, no teleporting the monster away)
        early_only = False
        _wand_early = (os.environ.get("JF_WAND_EARLY") == "1"
                       or (jf_config.SOKO_DOMINATION_V1 and agent.current_level().dungeon_number == Level.SOKOBAN)
                       or (jf_config.PRESOKO_KILLER_WAND_AND_EARLY_V1 and agent.current_level().dungeon_number != Level.SOKOBAN))
        if total > 0 and _wand_early and 4 <= bl.hitpoints / total < 8:
            early_only = True
        elif total <= 0 or bl.hitpoints / total >= 4:
            yield False
        dpt, target = max(dpts, key=lambda x: x[0])
        tname = getattr(target[3], 'mname', '')
        boss = self._ignores_elbereth(target[3]) or tname in BOSS_MONSTERS
        wands = {}
        for i in agent.inventory.items:
            if i.category != nh.WAND_CLASS or agent.inventory.is_known_empty(i):
                continue
            if i.is_unambiguous():
                wands.setdefault(i.object.name, i)
            elif {o.name for o in i.objs} <= {'death', 'sleep'}:
                # engrave-ID's 'The bugs on the floor stop moving!' group: either one stops the attacker
                wands.setdefault('sleep', i)
        order = [w for w in self._DANGER_WANDS if w in wands and (w != 'teleportation' or boss)]
        if os.environ.get("JF_WAND_BOUNCE") == "1":
            # (ours) fight_heur's ray simulation (bounces off walls, zap.c buzz): skip a ray that would come back into
            # us -- sleep (no resistance: rnd(50) turns asleep), death, fire, lightning; a Valkyrie resists cold
            from .combat.fight_heur import simulate_wand_path
            ty, tx = int(target[1]), int(target[2])
            ddy, ddx = int(np.sign(ty - bl.y)), int(np.sign(tx - bl.x))
            vis = agent.get_visible_monsters()

            def _self_hits(w):
                wi = wands[w]
                if (not wi.is_ray_wand()
                        or (w == 'cold' and agent.character.role == Character.VALKYRIE)
                        or (jf_config.SOKO_COMBAT_WAND_V1 and callable(getattr(agent, 'has_reflection', None)) and agent.has_reflection())):
                    return 0.0
                try:
                    path_hits = list(simulate_wand_path(agent, wi, vis, ddy, ddx))
                    if jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1:
                        if any(isinstance(h, tuple) and p > 0 and h[3].mname in ('silver dragon', 'baby silver dragon')
                               for _, _, h, p in path_hits):
                            return 1.0
                    self_p = sum(p for _, _, h, p in path_hits if h == 'self')
                    if jf_config.SOKO_H2H_BUGFIX_V1 and w in ('death', 'sleep'):
                        empty_reach = 15 if jf_config.SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1 else None
                        empty_hits = list(simulate_wand_path(agent, wi, [], ddy, ddx, reach=empty_reach))
                        self_p = max(self_p, sum(p for _, _, h, p in empty_hits if h == 'self'))
                    return self_p
                except Exception:  # noqa: BLE001
                    return 1.0
            if jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1:
                order = [w for w in order if _self_hits(w) < (1e-9 if w in ('death', 'sleep') else 0.05)]
            else:
                order = [w for w in order if _self_hits(w) < 0.05]
        if os.environ.get("JF_WAND_NOSLEEP") == "1":
            # (ours) zap.c buzz(): a ray passes the adjacent monster and bounces off walls -- in a corridor it comes
            # straight back. A sleep ray sleeps a hero without sleep resistance for rnd(50) turns (a death ray kills).
            # Once engrave-ID worked (JF_ENGRAVE_FIX) sleep zaps went 1 -> 13-23 per 72 games and deaths in Sokoban
            # (corridors) 9 -> 10-17.
            order = [w for w in order if w not in ('sleep', 'death')]
        if early_only:
            # never sleep early: a bounced sleep ray puts a Valkyrie (no sleep resistance) to sleep
            order = [w for w in order if w in ('cold', 'fire', 'lightning', 'striking', 'magic missile')]
            if not order:
                yield False
        if jf_config.TRACK_A_SAFETY_V1 and order and bl.hitpoints > max(12, int(0.20 * bl.max_hitpoints)):
            from .combat.wand_safety import wand_ray_endangers_shop
            _ty_s, _tx_s = int(target[1]), int(target[2])
            _dy_s, _dx_s = int(np.sign(_ty_s - bl.y)), int(np.sign(_tx_s - bl.x))
            _vis_s = agent.get_visible_monsters()
            order = [
                w for w in order
                if not wand_ray_endangers_shop(agent, w, _dy_s, _dx_s, item=wands.get(w), monsters=_vis_s)
            ]
            if not order:
                yield False
        level = agent.current_level()
        solved_soko_top = (
            (jf_config.L1_COMBAT_WAND_FIX_V1 or jf_config.SOKO_TELEPORT_WAND_RESCUE_V1)
            and level.key() == (Level.SOKOBAN, 1)
            and hasattr(agent, '_soko_top_solved')
            and bool(agent._soko_top_solved())
        )
        if solved_soko_top and not early_only and 'teleportation' in wands and 'teleportation' not in order:
            # On solved 4:1 zoo (zero holes left), allow teleportation wand against lethal crowds/hitters.
            if (total > 0 and bl.hitpoints / total < 2.5) or len(adj) >= 2:
                order = ['teleportation'] + order
        if jf_config.L1_COMBAT_WAND_FIX_V1 or jf_config.SOKO_COMBAT_WAND_V1:
            from .combat.wand_safety import wand_affects_species
            order = [w for w in order if wand_affects_species(w, target[3])]
            if not order and not jf_config.SOKO_COMBAT_WAND_V1:
                yield False
        if os.environ.get("JF_WAND_SMART") == "1" and level.dungeon_number == Level.SOKOBAN:
            # (ours) zap.c bhit(): an IMMEDIATE bolt doesn't stop at the monster (range -= 3) and bhitpile() applies
            # it to every object on its path -- striking fractures a boulder, polymorph/teleportation/make
            # invisible change or move it. Rays (dobuzz) pass boulders untouched. Round 4b: diedInSoko 9 -> 15.
            from .combat.wand_safety import safe_striking_path, striking_affects_species
            dy, dx = target[1] - bl.y, target[2] - bl.x
            safe_striking = safe_striking_path(agent, dy, dx) and striking_affects_species(target[3])
            allow_soko_tp = solved_soko_top and (safe_striking_path(agent, dy, dx) or bl.hitpoints < 0.5 * bl.max_hitpoints)
            order = [w for w in order if (w not in ('teleportation', 'polymorph', 'make invisible') or (w == 'teleportation' and allow_soko_tp))
                     and (w != 'striking' or safe_striking)]
            if jf_config.SOKO_41_COMBAT_SURVIVAL_V1 and 'slow monster' in order:
                # Never waste a lethal turn zapping slow-monster when surrounded by 2+ hostiles or when
                # Elbereth can stop every adjacent monster (975200186); keep slow-monster if shot_recently
                # or elbereth_blocked prevents Elbereth (975200140).
                can_eng = (hasattr(agent.inventory.items, 'main_hand') and agent.can_engrave()
                           and not self.shot_recently() and not agent.elbereth_blocked())
                if len(adj) >= 2 or (total > 0 and bl.hitpoints / total < 2.5 and can_eng
                                     and not any(self._ignores_elbereth(m[3]) for m in adj)):
                    order = [w for w in order if w != 'slow monster']
            if not order:
                yield False
        elif jf_config.EARLY_MECH_FIXES_V1 and 'slow monster' in order:
            # Outside Sokoban: also avoid wasting a lethal turn on slow-monster when surrounded
            # by 2+ hostiles or when Elbereth can stop every adjacent monster (979000099).
            can_eng = (hasattr(agent.inventory.items, 'main_hand') and agent.can_engrave()
                       and not self.shot_recently() and not agent.elbereth_blocked())
            if len(adj) >= 2 or (total > 0 and bl.hitpoints / total < 2.5 and can_eng
                                 and not any(self._ignores_elbereth(m[3]) for m in adj)):
                order = [w for w in order if w != 'slow monster']
        # (ours) a wand of digging zapped down is the one escape that works even when held (owlbear): a hole to the
        # next level, instantly. Not in Sokoban (its floors can't be dug) or a shop (the shopkeeper grabs the pack).
        dig_ok = 'digging' in wands and level.dungeon_number != Level.SOKOBAN and \
            not (level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]) and not self.in_valley()
        if dig_ok and (jf_config.COMBAT_SURVIVAL_V1 or jf_config.EARLY_MECH_FIXES_V1):
            # NetHack 3.6.7 zap.c:2958: downward digging ray bounces off stairs/altars/thrones and drops a rock
            # on the hero's head (975200041).
            if not agent._dig_down_possible():
                dig_ok = False
        if dig_ok and jf_config.EARLY_MECH_FIXES_V1:
            ms_w = getattr(getattr(agent, 'global_logic', None), 'milestone', None)
            if (getattr(ms_w, 'name', '') == 'FIND_SOKOBAN'
                    and level.dungeon_number == Level.DUNGEONS_OF_DOOM
                    and int(bl.depth) >= 11
                    and bl.hitpoints * 3 >= bl.max_hitpoints):
                dig_ok = False
        if dig_ok and not early_only and not (boss and 'teleportation' in wands):
            _has_atk_wand = any(w in ('cold', 'fire', 'lightning', 'striking', 'magic missile') for w in order)
            if (jf_config.EARLY_MECH_FIXES_V1 and len(adj) == 1 and not boss
                    and _has_atk_wand and bl.hitpoints * 3 >= bl.max_hitpoints):
                order = order + ['digging']
            else:
                order = ['digging'] + order
        if not order:
            yield False
        if order[0] != 'digging':
            # mon.c:2895-2913: attacking an Elbereth-respecting monster while standing
            # on Elbereth erases the engraving immediately ("You feel like a hypocrite.").
            from .combat.fight_heur import preserve_critical_elbereth
            zero_dmg_on_elb = (
                jf_config.SOKO_ZOO_HOLE_AND_LEO_V1
                and order[0] in ('slow monster', 'cancellation', 'opening')
                and (agent.inventory.engraving_below_me or '').lower() == 'elbereth'
                and not agent.character.prop.blind
                and adj
                and not any(self._ignores_elbereth(m[3]) for m in adj)
            )
            if zero_dmg_on_elb or preserve_critical_elbereth(agent, losing=True):
                if getattr(self, '_wand_elbereth_notice', None) != bl.time:
                    self._wand_elbereth_notice = bl.time
                    agent.log('WAND danger deferred offensive wand: intact Elbereth during critical or losing fight')
                yield False
                return
        yield True
        self._wand_last = bl.time
        wand = wands[order[0]]
        if order[0] == 'digging':
            agent.log(f'WAND danger: zapping {wand.text!r} down to escape {tname} (ttd {bl.hitpoints / total:.1f})')
            agent.zap(wand, '>')
            return
        agent.log(f'WAND danger: zapping {wand.text!r} at {tname} (ttd {bl.hitpoints / total:.1f})')
        jf_log.log(f'WAND danger depth={bl.depth} wand={order[0]} target={tname}')
        agent.zap(wand, agent.calc_direction(bl.y, bl.x, target[1], target[2]))

    @Strategy.wrap
    def gemini_items(self):
        """(2026-09-30, David: the bot is dumb about item use) JF_GEMINI_ITEMS: on each new level and every 1000 turns,
        when it is quiet (no hostile within 8, HP >= 70%), Gemini reviews the inventory with the game journal and
        playbooks and picks up to 3 item actions this code can execute (engrave-test, put on, remove, read, quaff,
        wear, take off, drop). 'done' ends the review; any failure leaves the normal logic in charge."""
        agent = self.agent
        bl = agent.blstats
        lv = agent.current_level()
        rev = self.__dict__.setdefault('_gem_item_review', {'levels': set(), 't': -10000})
        due = lv.key() not in rev['levels'] or bl.time - rev['t'] >= 1000
        if not due or bl.hitpoints < 0.7 * bl.max_hitpoints or agent.character.prop.polymorph or \
                agent.character.prop.blind or agent.character.prop.hallu:
            yield False
        try:
            if lv.shop_interior[bl.y, bl.x]:
                yield False
        except Exception:  # noqa: BLE001
            pass
        hostile = [m for m in agent.get_visible_monsters()
                   if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 8 and
                   not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        if hostile:
            yield False
        rev['levels'].add(lv.key())
        rev['t'] = bl.time
        yield True
        from . import gemini_consult
        from .glyph import G as _G
        from .global_logic import Milestone as _MS
        gl = agent.global_logic
        soko_done = int(gl.milestone) > int(_MS.SOLVE_SOKOBAN)
        in_soko = lv.dungeon_number == Level.SOKOBAN
        etested = self.__dict__.setdefault('_gem_item_etested', set())
        dropped = self.__dict__.setdefault('_gem_item_dropped', set())   # dev174: the bot re-picked a dropped whistle 4x
        lpt = agent.last_prayer_turn
        can_pray = (agent.blstats.time > 300 if lpt is None else agent.blstats.time - lpt >= 1000) and not agent.prayer_failed
        for step_i in range(3):
            agent.inventory.items.update(force=True)
            opts = {'done: nothing more worth doing now': ('done', None)}
            for i in agent.inventory.items:
                try:
                    L = agent.inventory.items.get_letter(i)
                except Exception:  # noqa: BLE001
                    continue
                t = f'{L} ({i.text[:50]})'
                cat = i.category
                if cat == nh.WAND_CLASS and not i.is_unambiguous() and i.glyphs[0] not in etested and \
                        i.glyphs[0] not in agent.inventory.item_manager._already_engraved_glyphs and agent.can_engrave():
                    opts[f'engrave-test {t}'] = ('etest', i)
                elif cat in (nh.RING_CLASS, nh.AMULET_CLASS) and (i.equipped or i.is_unambiguous() or can_pray):
                    # dev174: an unknown ring put on with prayer on cooldown was cursed; off the menu until prayer is safe
                    opts[f'{"remove" if i.equipped else "put on"} {t}'] = ('remove' if i.equipped else 'puton', i)
                elif cat == nh.SCROLL_CLASS and not i.is_unambiguous() and soko_done and not in_soko:
                    opts[f'read {t}'] = ('read', i)
                elif cat == nh.POTION_CLASS and not i.is_unambiguous():
                    opts[f'quaff {t}'] = ('quaff', i)
                elif cat == nh.ARMOR_CLASS:
                    opts[f'{"take off" if i.equipped else "wear"} {t}'] = ('takeoff' if i.equipped else 'wear', i)
                if not i.equipped and i.can_be_dropped_from_inventory() and len(opts) < 40 and i.text not in dropped:
                    opts.setdefault(f'drop {t}', ('drop', i))
            goals = ('Sokoban is not done yet: keep missiles (daggers, darts, knives) and wands for monsters pinned '
                     'behind boulders; never read-test scrolls before it is done.' if not soko_done else
                     'Sokoban is done. Next: Mines End, then diving toward Medusa and the Castle.')
            situation = (f'Quiet moment on level {int(lv.dungeon_number)}:{int(lv.level_number)} (review {step_i + 1} of '
                         f'at most 3). Decide the single most valuable item action now, or "done". {goals} The code '
                         f'already wears the best known armour and wields Excalibur; prefer actions that identify or '
                         f'use items it never uses. Never put on an unknown amulet unless prayer is available.')
            choice, _ = gemini_consult.consult(agent, situation, ['items', 'danger'], list(opts), tag='items',
                                               refs=['Identification.txt', 'Prayer.txt'])
            if choice is None:
                return
            verb, item = opts[choice]
            if verb == 'done':
                return
            try:
                # the prompt refreshed the inventory (state_text), so re-find the item by its menu letter
                letter = choice.split(' (', 1)[0].split()[-1]
                agent.inventory.items.update(force=True)
                item = next(i for i in agent.inventory.items if agent.inventory.items.get_letter(i) == letter)
                if verb == 'etest':
                    etested.add(item.glyphs[0])
                    im = agent.inventory.item_manager
                    with agent.atom_operation():
                        types = agent.inventory._engrave_single_wand(item)
                    if types is not None:
                        im._glyph_to_possible_wand_types[item.glyphs[0]] = types
                        im._already_engraved_glyphs.add(item.glyphs[0])
                        im.possible_objects_from_glyph(item.glyphs[0])
                elif verb == 'puton':
                    def _put():
                        m = agent.single_message or ''
                        if 'What do you want to put on' in m:
                            yield letter
                        m = agent.single_message or ''
                        if 'Which ring-finger' in m or 'right or left' in m:
                            yield 'r'
                    agent.step(A.Command.PUTON, _put())
                elif verb == 'remove':
                    def _rem():
                        if 'What do you want to remove' in (agent.single_message or ''):
                            yield letter
                    agent.step(A.Command.REMOVE, _rem())
                elif verb == 'read':
                    with agent.atom_operation():
                        agent.step(A.Command.READ)
                        agent.type_text(letter)
                elif verb == 'quaff':
                    agent.inventory.quaff(item)
                elif verb == 'wear':
                    agent.inventory.wear(item)
                elif verb == 'takeoff':
                    agent.inventory.takeoff(item)
                elif verb == 'drop':
                    dropped.add(item.text)
                    agent.inventory.drop(item)
                agent.log(f'GEMINI items result: {(agent.message or "")[:120]!r}')
            except (AgentPanic, AgentChangeStrategy, AgentFinished):
                raise
            except Exception as e:  # noqa: BLE001
                agent.log(f'GEMINI items action failed: {type(e).__name__}: {str(e)[:100]}')
                return

    @Strategy.wrap
    def gemini_danger(self):
        """(ours) JF_GEMINI_DANGER: when turns-to-death < 3 (HP / expected damage per turn of adjacent monsters,
        escalation.their_dpt), ask Gemini to choose from actions this code can execute with what we carry.
        At most once per 20 turns, 12 s timeout, 'code' (the normal strategies) on any failure."""
        agent = self.agent
        bl = agent.blstats
        if bl.time - getattr(self, '_gem_last', -99) < 20 or agent.character.prop.polymorph:
            yield False
        try:
            import escalation
        except Exception:  # noqa: BLE001
            yield False
        adj = [m for m in agent.get_visible_monsters() if utils.adjacent((bl.y, bl.x), (m[1], m[2]))]
        dpt = sum(escalation.their_dpt(getattr(m[3], 'mname', ''), bl.armor_class) for m in adj)
        if dpt <= 0 or bl.hitpoints / dpt >= 3:
            yield False
        self._gem_last = bl.time
        items = list(flatten_items(agent.inventory.items))
        opts = {'code': None}
        opts['pray'] = ('pray', None)
        if agent.can_engrave() and not any(self._melee_ignores_elbereth(m[3]) for m in adj):
            opts['elbereth'] = ('elbereth', None)
        here = agent.current_level().objects[bl.y, bl.x]
        if here in G.STAIR_UP:
            opts['upstairs'] = ('up', None)
        for i in items:
            if i.is_unambiguous() or i.category not in (nh.WAND_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS):
                continue   # unknown wands/potions/scrolls first; identified wands/potions below
            verb = {nh.WAND_CLASS: 'zap', nh.POTION_CLASS: 'quaff', nh.SCROLL_CLASS: 'read'}[i.category]
            opts.setdefault(f'{verb} {i.text[:40]}', (verb, i))
            if len(opts) > 12:
                break
        for i in items:
            if i.category in (nh.WAND_CLASS, nh.POTION_CLASS) and i.is_unambiguous() and len(opts) <= 14:
                verb = 'zap' if i.category == nh.WAND_CLASS else 'quaff'
                opts.setdefault(f'{verb} {i.text[:40]}', (verb, i))
        names = [getattr(m[3], 'mname', '?') for m in adj]
        prompt = (f"NetHack 3.6, lawful dwarven Valkyrie bot about to die: HP {bl.hitpoints}/{bl.max_hitpoints}, "
                  f"AC {bl.armor_class}, XL {bl.experience_level}, Dlvl {bl.depth}, turn {bl.time}. Adjacent: {names}. "
                  f"Expected damage/turn {dpt:.1f} (~{bl.hitpoints / dpt:.1f} turns to live). Prayer: the bot last "
                  f"prayed at turn {getattr(agent, 'last_prayer_turn', None)}. Message: {(agent.message or '')[:120]!r}. "
                  f"Pick the single best action. 'code' = let the normal fighting logic continue. Options: {list(opts)}")
        choice = 'code'
        from . import gemini_consult
        situation = (f"About to die: {bl.hitpoints}/{bl.max_hitpoints} HP, adjacent {names}, expected damage per turn "
                     f"{dpt:.1f} (~{bl.hitpoints / dpt:.1f} turns to live). Pick the single best action; 'code' = let the "
                     f"normal fighting logic continue.")
        ch, _ = gemini_consult.consult(agent, situation, ['danger', 'items'], list(opts), tag='danger',
                                       refs=['Prayer.txt'])
        if ch is not None:
            choice = ch
            jf_log.log(f"GEMINI danger depth={bl.depth} adj={names} choice={choice}")
        if choice == 'code':
            yield False
        yield True
        verb, item = opts[choice]
        # never at a peaceful (dev89luna zapped a polymorph wand at an adjacent shopkeeper)
        adj = [m for m in adj if not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        target = min(adj, key=lambda m: m[0]) if adj else None
        if verb == 'pray':
            agent.pray()
        elif verb == 'elbereth':
            agent.engrave('Elbereth')
        elif verb == 'up':
            agent.move('<')
        elif verb == 'zap' and target is not None:
            agent.zap(item, agent.calc_direction(bl.y, bl.x, target[1], target[2]))
        elif verb == 'quaff':
            agent.inventory.quaff(item)
        elif verb == 'read':
            with agent.atom_operation():
                agent.step(A.Command.READ)
                agent.type_text(agent.inventory.items.get_letter(item))
        else:
            agent.search()

    # (2026-10-09) monsters that killed us in disc30/disc31 (44+44 games); seen within 7 -> one TACTICS consult
    TACTICS_KILLERS = frozenset(('fire ant', 'black unicorn', 'gray unicorn', 'white unicorn', 'hill orc', 'homunculus',
                                 'minotaur', 'troll', 'ice troll', 'warg', 'wolf', 'leocrotta', 'mumak', 'snake',
                                 'giant spider', 'soldier ant', 'yeti', 'owlbear', 'gold golem', 'water demon',
                                 'giant mummy', 'werejackal', 'wererat', 'Green-elf', 'horse', 'invisible stalker'))
    TACTICS_HEAL = ('full healing', 'extra healing', 'healing')
    TACTICS_WANDS = ('sleep', 'striking', 'cold', 'fire', 'lightning', 'magic missile', 'slow monster', 'teleportation',
                     'death', 'digging')

    @Strategy.wrap
    def tactics(self):
        """(2026-10-09, David) JF_TACTICS: an LLM (JF_LLM_TACTICS, e.g. sonnet) picks one action in a dangerous fight.
        disc30 autopsy: 21 of 32 HP deaths spent 4+ turns below half HP, so a call there still has options (the old
        JF_GEMINI_DANGER fired at turns-to-death < 3, too late). Triggers: (1) a known killer or a monster whose
        expected damage over 4 turns is >= our HP comes within 7 (once per kind per level); (2) HP < 50% with a hostile
        within 2 (re-armed after HP >= 70% or a further drop below 30%); (3) turns-to-death < 3. Menu = only actions this
        code executes with IDENTIFIED items; pray only at low HP (pray.c: uhp < 1/7 max or <= 5) when is_safe_to_pray.
        Irreversible picks (pray, read teleportation, zap digging/teleportation/death) need 2 of 3 calls to agree.
        At most one call per 3 turns; 'fight' hands control back to the normal code."""
        agent = self.agent
        bl = agent.blstats
        st = self.__dict__.setdefault('_tac', {'t': -99, 'seen': set(), 'low_armed': True, 'crit_armed': True})
        if bl.time - st['t'] < 3 or agent.character.prop.polymorph or agent.character.prop.hallu:
            yield False
        try:
            import escalation
        except Exception:  # noqa: BLE001
            yield False
        lv = agent.current_level()
        if lv.dungeon_number == Level.SOKOBAN:      # Sokoban has its own fight/zap logic (boulders, no Elbereth digging)
            yield False
        pm = agent.monster_tracker.peaceful_monster_mask
        hostile = []
        for m in agent.get_visible_monsters():
            d = max(abs(m[1] - bl.y), abs(m[2] - bl.x))
            name = getattr(m[3], 'mname', '?')
            if d <= 7 and not pm[m[1], m[2]] and name not in ('shopkeeper', 'watchman', 'priest'):
                hostile.append((d, name, escalation.their_dpt(name, bl.armor_class), m))
        if not hostile:
            if bl.hitpoints >= 0.7 * bl.max_hitpoints:
                st['low_armed'] = st['crit_armed'] = True
            yield False
        close_dpt = sum(h[2] for h in hostile if h[0] <= 2)
        frac = bl.hitpoints / max(1, bl.max_hitpoints)
        if frac >= 0.7:
            st['low_armed'] = st['crit_armed'] = True
        trig = None
        if close_dpt > 0 and bl.hitpoints / close_dpt < 3:
            trig = f'about to die (~{bl.hitpoints / close_dpt:.1f} turns to live)'
        elif frac < 0.3 and st['crit_armed'] and any(h[0] <= 2 for h in hostile):
            trig, st['crit_armed'], st['low_armed'] = 'HP below 30% in a fight', False, False
        elif frac < 0.5 and st['low_armed'] and any(h[0] <= 2 for h in hostile):
            trig, st['low_armed'] = 'HP below 50% in a fight', False
        else:
            for d, name, dpt, m in hostile:
                key = (lv.key(), name)
                if key in st['seen']:
                    continue
                if name in self.TACTICS_KILLERS or dpt * 4 >= bl.hitpoints:
                    st['seen'].add(key)
                    trig = f'dangerous monster in view: {name} at distance {d}'
                    break
        if trig is None:
            yield False
        st['t'] = bl.time

        agent.inventory.items.update(force=True)
        adj = [h for h in hostile if h[0] <= 1]
        opts = {'fight: let the normal combat code continue': ('code', None)}
        if agent.can_engrave() and not any(self._melee_ignores_elbereth(h[3][3]) for h in hostile if h[0] <= 2):
            opts['elbereth: engrave Elbereth here and stand on it (scares most melee monsters)'] = ('elbereth', None)
        here = lv.objects[bl.y, bl.x]
        if here in G.STAIR_UP and not (lv.dungeon_number == 0 and lv.level_number == 1):
            opts['upstairs: climb the up staircase we stand on (monsters only follow if adjacent)'] = ('up', None)
        if here in G.STAIR_DOWN:
            opts['downstairs: descend the staircase we stand on (adjacent monsters follow)'] = ('down', None)
        low_hp = bl.hitpoints * 7 <= bl.max_hitpoints or bl.hitpoints <= 5
        if low_hp and agent.is_safe_to_pray(limit=1000):
            opts['pray: low HP is major trouble; the god restores full HP if prayer is safe'] = ('pray', None)
        for i in flatten_items(agent.inventory.items):
            if not i.is_unambiguous():
                continue
            try:
                L = agent.inventory.items.get_letter(i)
            except Exception:  # noqa: BLE001
                continue
            t = i.text
            if i.category == nh.POTION_CLASS and any(f'potion of {h}' in t or f'potions of {h}' in t for h in self.TACTICS_HEAL):
                opts.setdefault(f'quaff {L} ({t[:40]})', ('quaff', L))
            elif i.category == nh.SCROLL_CLASS and 'teleportation' in t:
                opts.setdefault(f'read {L} ({t[:40]}): random teleport on this level', ('read', L))
            elif i.category == nh.WAND_CLASS and not agent.inventory.is_known_empty(i):
                w = next((w for w in self.TACTICS_WANDS if f'wand of {w}' in t), None)
                if w == 'digging':
                    if here not in G.STAIR_UP and here not in G.STAIR_DOWN:
                        opts.setdefault(f'zap {L} ({t[:40]}) down: dig a hole and fall to the next level', ('zapdown', L))
                elif w and adj:
                    opts.setdefault(f'zap {L} ({t[:40]}) at the nearest adjacent hostile', ('zap', L))
        if len(opts) == 1:
            agent.log(f'TACTICS {trig}: no options beyond fighting')
            yield False

        from . import gemini_consult
        lpt = agent.last_prayer_turn
        mons = '; '.join(f'{name} at distance {d} (expected {dpt:.1f} damage/turn to us, speed '
                         f'{escalation._DPT.get(name, (0, 0, 12))[2]})' for d, name, dpt, m in sorted(hostile, key=lambda h: h[0]))
        situation = (f'Fight on Dlvl {bl.depth}. Trigger: {trig}. HP {bl.hitpoints}/{bl.max_hitpoints}, AC {bl.armor_class}, '
                     f'XL {bl.experience_level}, turn {bl.time}. Hostiles within 7: {mons}. Last prayer: '
                     f'{"never" if lpt is None else f"turn {lpt} ({bl.time - lpt} turns ago)"}. Standing on: '
                     f'{"up stairs" if here in G.STAIR_UP else "down stairs" if here in G.STAIR_DOWN else "floor"}. '
                     f'Last message: {(agent.message or "")[:120]!r}. Pick the single action that best keeps the bot alive; '
                     f'"fight" when the normal combat code is likely to win.')
        options = list(opts)
        choice, reason = gemini_consult.consult(agent, situation, ['danger', 'items'], options, tag='tactics',
                                                refs=['Prayer.txt'])
        if choice is None or opts[choice][0] == 'code':
            jf_log.log(f'TACTICS depth={bl.depth} trig={trig!r} choice=fight')
            yield False
        verb, letter = opts[choice]
        if verb in ('pray', 'read', 'zapdown') or (verb == 'zap' and any(w in choice for w in ('teleportation', 'death'))):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(2) as ex:
                more = list(ex.map(lambda _: gemini_consult.consult(agent, situation, ['danger', 'items'], options,
                                                                     tag='tactics', refs=['Prayer.txt'])[0], range(2)))
            votes = [choice] + more
            if votes.count(choice) < 2:
                agent.log(f'TACTICS vote split {votes}: fight')
                jf_log.log(f'TACTICS depth={bl.depth} trig={trig!r} choice=split')
                yield False
        jf_log.log(f'TACTICS depth={bl.depth} trig={trig!r} choice={verb}')
        yield True
        try:
            agent.inventory.items.update(force=True)
            item = None
            if letter is not None:
                item = next(i for i in agent.inventory.items if agent.inventory.items.get_letter(i) == letter)
            adj_now = [m for m in agent.get_visible_monsters()
                       if utils.adjacent((bl.y, bl.x), (m[1], m[2])) and not pm[m[1], m[2]]]
            if verb == 'elbereth':
                agent.engrave('Elbereth')
                # dev177: engraved at 67% HP, then the fight code walked off it (elbereth_rest only starts below 40%);
                # resting mode keeps us on the square until ELBERETH_REST_UNTIL
                self._elbereth_resting = True
            elif verb == 'up':
                agent.move('<')
            elif verb == 'down':
                agent.move('>')
            elif verb == 'pray':
                agent.pray()
            elif verb == 'quaff':
                agent.inventory.quaff(item)
            elif verb == 'read':
                with agent.atom_operation():
                    agent.step(A.Command.READ)
                    agent.type_text(letter)
            elif verb == 'zapdown':
                agent.zap(item, '>')
            elif verb == 'zap' and adj_now:
                tgt = adj_now[0]
                agent.zap(item, agent.calc_direction(bl.y, bl.x, tgt[1], tgt[2]))
            agent.log(f'TACTICS result: {(agent.message or "")[:120]!r}')
        except (AgentPanic, AgentChangeStrategy, AgentFinished):
            raise   # disc32: catching these broke strategy switches and game end
        except Exception as e:  # noqa: BLE001
            agent.log(f'TACTICS action failed: {type(e).__name__}: {str(e)[:100]}')

    @Strategy.wrap
    def scout_arrival(self):
        """(ours) JF_SCOUT: on arriving at Dlvl 10+ while diving, a telepathic hero with a blindfold/towel puts it
        on for a turn: blind + telepathy shows every monster with a mind on the level (display.c: sensemon).
        An Elbereth-ignorer, a boss or a raven flock within SCOUT_RADIUS makes the arrival 'crowded' (retreat up
        the stairs we came down, when we did) and is logged either way."""
        agent = self.agent
        key = agent.current_level().key()
        if getattr(self, '_scout_due', None) != key:
            yield False
        self._scout_due = None
        if not getattr(agent.character, 'telepathic', False) or agent.character.prop.blind or \
                getattr(agent, '_feye_blindfold_stuck', False) or agent.character.prop.polymorph:
            yield False
        tool = next((i for i in agent.inventory.items if i.objs[0].name in ('blindfold', 'towel') and
                     not i.equipped and i.status != i.CURSED), None)
        if tool is None:
            yield False
        yield True
        letter = agent.inventory.items.get_letter(tool)

        def put_on():
            if 'What do you want to put on?' in agent.single_message:
                yield letter

        with agent.atom_operation():
            agent.step(A.Command.PUTON, put_on())
            seen = []
            blind_now = bool(agent.last_observation['blstats'][nh.NLE_BL_CONDITION] & nh.BL_MASK_BLIND)
            put_msg = (agent.message or '')[:80]
            if blind_now:
                # raw map glyphs: get_visible_monsters() keeps only monsters we can path to, and a level we just
                # arrived on is almost unmapped, so every telepathically sensed monster was filtered out
                bl = agent.blstats
                g = agent.last_observation['glyphs']
                for yy, xx in zip(*((g >= nh.GLYPH_MON_OFF) & (g < nh.GLYPH_PET_OFF)).nonzero()):
                    if (int(yy), int(xx)) == (bl.y, bl.x):
                        continue
                    mon = MON.permonst(int(g[yy, xx]))
                    seen.append((max(abs(int(yy) - bl.y), abs(int(xx) - bl.x)), mon.mname, mon))
            agent.inventory.items.update(force=True)
            worn = next((i for i in agent.inventory.items if i.objs[0].name in ('blindfold', 'towel') and i.equipped),
                        None)
            if worn is not None:
                wletter = agent.inventory.items.get_letter(worn)

                def remove():
                    if 'What do you want to remove?' in agent.single_message:
                        yield wletter

                agent.step(A.Command.REMOVE, remove())
            if agent.character.prop.blind:
                agent.log('SCOUT blindfold stuck')
                agent._feye_blindfold_stuck = True
            agent.inventory.items.update(force=True)
        ravens = sum(1 for dist, name, _ in seen if name == 'raven' and dist <= SCOUT_RADIUS)
        danger = [(dist, name) for dist, name, mon in seen if dist <= SCOUT_RADIUS and
                  (self._ignores_elbereth(mon) or name in BOSS_MONSTERS)]
        if ravens >= 3:
            danger.append((0, f'{ravens} ravens'))
        self._scout_danger = (key, danger) if danger else None
        agent.log(f'SCOUT {key}: blind={blind_now} ({put_msg!r}) {len(seen)} minds; danger within {SCOUT_RADIUS}: '
                  f'{sorted(danger)[:6]}')
        jf_log.log(f'SCOUT depth={agent.blstats.depth} minds={len(seen)} danger={sorted(danger)[:6]}')

    def _crowded_arrival(self):
        """Just walked down into a crowd or next to a boss: (level key, stairs above) to retreat to."""
        agent = self.agent
        if self._arrived is None:
            return None
        key, turn, above = self._arrived
        if agent.current_level().key() != key or agent.blstats.time - turn > ARRIVAL_WATCH_TURNS:
            return None
        near = self._near_hostiles(radius=CROWD_RADIUS)
        if ARRIVAL_FIX:
            # once the retreat works it must not loop: arm64 jf16 s3 came back down onto four giant ants and a
            # leprechaun at the foot of the Dlvl 3 stairs 14 times (every ~160 turns, T19785-T21991); and trivial
            # monsters (newts) don't make a crowd. One retreat per staircase; count monsters of level >= 2.
            if self._crowd_retreats.get(above, 0) >= 1:
                return None
            near = [m for m in near if getattr(m[3], 'mlevel', 99) >= 2 or
                    getattr(m[3], 'mname', '') in BOSS_MONSTERS]
        if len(near) >= CROWD_SIZE or any(getattr(m[3], 'mname', '') in BOSS_MONSTERS for m in near):
            return above
        sd = getattr(self, '_scout_danger', None)
        if sd is not None and sd[0] == key:
            return above               # (ours) JF_SCOUT: the blindfold look found something we don't fight here
        return None

    @Strategy.wrap
    def retreat_upstairs(self):
        """Low or fast-falling HP (or a crowded arrival): take the up stairs if they are close."""
        agent = self.agent
        bl = agent.blstats
        # a retreat that can't move (a Grey-elf in the way) must not keep pre-empting the fight: an
        # s4 dive 'retreated' 9 times in 2 turns without fighting back and died
        if bl.time < self._retreat_blocked_until:
            yield False
        # the Valley's '<' leads to the castle's east edge, outside the moat, with no way back down but the
        # castle's trap doors
        if self.in_valley():
            yield False
        # the castle's '<' leads onto the level above -- Medusa's, next to her, when she is castle-1 (2 of 61 real
        # castle kits 'petrified by Medusa' in pwc-dp1); the castle depth is banked, the passage needs us here
        if jf_config.CASTLE_NO_RETREAT and self.castle.castle_key is not None and \
                agent.current_level().key() == self.castle.castle_key:
            yield False   # (also after the castle mode gave up: pwc-dp3 jf27-s0 retreated onto Medusa's level)
        crowd = self._crowded_arrival()
        rb = jf_config.RETREAT_BELOW if jf_config.RETREAT_BELOW is not None else RETREAT_BELOW
        in_trouble = bl.hitpoints < rb * bl.max_hitpoints or self._fast_hp_loss() or self._ttd_low(4.0) or \
            self.agent.losing_fight()
        escape = os.environ.get("JF_POST_PRAY_ESCAPE") == "1" and bl.time < getattr(agent, '_escape_until', 0) and \
            any(m[3].mname in getattr(agent, '_escape_threats', ()) for m in self._near_hostiles(radius=3))
        in_trouble = in_trouble or escape
        commit_on = jf_config.RETREAT_COMMIT or (
            jf_config.PRE_SOKO_AND_LOWER_DESP_PRAY_V1
            and bl.hitpoints * 10 < bl.max_hitpoints * 3
            and (not agent.can_engrave() or agent.losing_fight())
        )
        pending = getattr(self, '_retreat_commit', None) if (jf_config.RETREAT_COMMIT or jf_config.PRE_SOKO_AND_LOWER_DESP_PRAY_V1) else None
        if pending is not None:
            key, target, until = pending
            _arr_ok = (
                jf_config.P35_WAVE_A_V1 and ARRIVAL_FIX
                and self._arrival_square is not None
                and self._arrival_square[0] == key
                and self._arrival_square[1] == target
            )
            if key != agent.current_level().key() or bl.time > until or \
                    bl.hitpoints >= rb * bl.max_hitpoints or \
                    (agent.current_level().objects[target] not in G.STAIR_UP and not _arr_ok):
                self._retreat_commit = pending = None
        if crowd is None and pending is None:
            # Preserve short-circuit evaluation and native behavior; expose why a
            # recently active retreat releases ownership before reaching stairs.
            trigger = rb > 0 and in_trouble
            nearby = self._near_hostiles(radius=3) if trigger else []
            if not trigger or not nearby:
                if bl.time - getattr(agent, '_last_retreat_t', -999) <= 20:
                    agent.log(f'RETREAT release: reason={"no_near_hostiles" if trigger else "not_in_trouble"} '
                              f'pos={(bl.y, bl.x)} hp={bl.hitpoints}/{bl.max_hitpoints}')
                yield False
        if DIG_ESCAPE and crowd is None and self._dig_escape_action() is not None:
            # digging out under Elbereth beats walking to a '<' with the monsters following (base-jf14 s3 ping-
            # ponged between Medusa-3's ravens and a fire giant upstairs until it died)
            yield False
        if crowd is not None:
            self._avoid_stairs_until[crowd] = bl.time + ARRIVAL_RETREAT_REST
            self._crowd_retreats[crowd] = self._crowd_retreats.get(crowd, 0) + 1
            self._arrived = None
            agent.log(f'RETREAT crowded arrival: {[m[3].mname for m in self._near_hostiles(CROWD_RADIUS)]}')
        level = agent.current_level()
        if level.dungeon_number == Level.SOKOBAN or bl.depth <= 1 or (jf_config.P35_WAVE_A_V1 and bl.carrying_capacity >= 2):
            yield False
        dis = agent.bfs()
        # fleeing across the level from a faster monster only hands it free hits: on fast HP loss
        # (without low HP) take the stairs only if they are a step or two away
        reach = RETREAT_MAX_DISTANCE if (crowd is not None or escape or
                                         bl.hitpoints < RETREAT_BELOW * bl.max_hitpoints) else 2
        if ARRIVAL_FIX and crowd is not None and bl.hitpoints >= RETREAT_BELOW * bl.max_hitpoints:
            # a crowd retreat only from (or next to) the '<' we came down: walking back to it through the
            # crowd is what kills (dive-safety, Medusa-3 harness: walking among the ravens)
            reach = 1
        ups = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero())
               if 0 <= dis[p] <= reach]
        if ARRIVAL_FIX and self._arrival_square is not None and self._arrival_square[0] == level.key():
            # the '<' we came down onto: the map shows us there, not the stairs (see ARRIVAL_FIX)
            p = self._arrival_square[1]
            if 0 <= dis[p] <= reach and p not in ups:
                ups.append(p)
        if pending is not None:
            if 0 <= dis[pending[1]] <= RETREAT_MAX_DISTANCE:
                ups = [pending[1]]
            else:
                self._retreat_commit = None
                yield False
        if not ups:
            yield False
        yield True
        y, x = min(ups, key=lambda p: dis[p])
        if (jf_config.RETREAT_COMMIT and bl.hitpoints < rb * bl.max_hitpoints) or commit_on:
            until = pending[2] if pending is not None else bl.time + 2 * int(dis[y, x]) + 4
            self._retreat_commit = (level.key(), (y, x), until)
            agent.log(f'RETREAT committed: target={(int(y), int(x))} distance={int(dis[y,x])} until={until}')
        agent.log(f'RETREAT upstairs at hp {bl.hitpoints}/{bl.max_hitpoints}' + (' (post-prayer escape)' if escape else ''))
        agent._last_retreat_t = bl.time
        agent._last_retreat_lv = level.key()
        # don't come straight back down the same staircase into the same fight
        if self._arrived is not None and self._arrived[0] == level.key():
            self._avoid_stairs_until[self._arrived[2]] = bl.time + ARRIVAL_RETREAT_REST
        start = (bl.y, bl.x, level.key())
        try:
            if (bl.y, bl.x) != (y, x):
                agent.go_to(y, x, max_steps=1)
            if (agent.blstats.y, agent.blstats.x) == (y, x):
                agent.move('<')
        finally:
            if (agent.blstats.y, agent.blstats.x, agent.current_level().key()) == start:
                self._retreat_blocked_until = agent.blstats.time + 15
                self._retreat_commit = None
            elif agent.current_level().key() != start[2]:
                self._retreat_commit = None

    # ---------------------------------------------------------------- mines

    def use_mines(self):
        # with a pick-axe, digging the main dungeon beats banking Mines' End
        return MINES_ROUTE and not self.mines_done and \
            self.agent.character.race in (Character.DWARF, Character.GNOME) and \
            (not self.diving or self.digging_tool() is None)

    def _stairs_down(self, level):
        return list(zip(*utils.isin(level.objects, G.STAIR_DOWN).nonzero()))

    def _mines_branch_target(self):
        """(level key, (y, x)) of the Mines branch '>': a known one, else an untried '>' on a level with two."""
        target = None
        for key, level in self.agent.levels.items():
            if level.dungeon_number != Level.DUNGEONS_OF_DOOM:
                continue
            downs = self._stairs_down(level)
            for p in downs:
                dest = level.stair_destination.get(p)
                if dest is not None and dest[0][0] == Level.GNOMISH_MINES:
                    target = (key, p)
            if target is None and len(downs) >= 2:
                untried = [p for p in downs if level.stair_destination.get(p) is None and
                           (key, (int(p[0]), int(p[1]))) not in self._branch_skip]
                if untried:
                    target = (key, untried[0])
            if target is not None:
                break
        return target

    def _search_branch(self):
        """FAST_BRANCH: on Dlvl 2-4 explore only until the branch '>' shows up (a second '>'), instead of the
        XP gate's full exploration of each level first (jf16/4: 1599 turns on Dlvl 2, 2633 on Dlvl 3, before
        even looking for the branch). An exhausted level without it: on down the main '>'. When Dlvl 4 is
        exhausted too, the branch room hides behind a secret door or corridor, or on a level we fell past
        (hunt-v2 jf14/0 zapped a digging wand past its landing on Dlvl 3 and missed the branch base took by
        luck): search walls for BRANCH_HIDDEN_TURNS per level, climbing from Dlvl 4 to 2, then give up."""
        agent = self.agent
        level = agent.current_level()
        depth = agent.blstats.depth
        if level.dungeon_number != Level.DUNGEONS_OF_DOOM or not 2 <= depth <= MINES_BRANCH_MAX_DEPTH:
            return False
        found = lambda: self._mines_branch_target() is not None
        budget = BRANCH_SEARCH_TURNS if BRANCH_FIX2 else FULL_EXPLORE_TURNS
        if level.key() not in self.fully_explored and self.turns_on_level() <= budget:
            self._task('search mines branch')
            # BRANCH_FIX2: replanned every EXPLORE_REPLAN_TURNS (EXPLORE_BUDGETS): base3-jf14 s0 oscillated between
            # an item pickup and an exploration target on Dlvl 4 for 2500 turns inside this run
            cond = self._budgeted(found) if BRANCH_FIX2 else found
            if self.exploration(0).until(agent, cond).run(return_condition=True):
                return True
            if found():
                return False
            # AutoAscend's BFS treats known traps as walls: part of the level can lie beyond one (hunt-v2
            # jf16/4 took a teleport trap on Dlvl 4 and never saw the branch '>' base reached in 80 turns)
            if level.key() not in self._branch_trap_walk and utils.isin(level.objects, G.TRAPS).any():
                self._branch_trap_walk.add(level.key())
                agent.log(f'DIVE no Mines branch on {level.key()} yet: exploring past the known traps')
                agent._allow_walking_through_traps_turn = agent._last_turn
                agent.last_bfs_step = -1
                return True
            agent.log(f'DIVE no Mines branch on {level.key()} (explored)')
            self.fully_explored.add(level.key())
        if not BRANCH_HIDDEN_TURNS or (depth < MINES_BRANCH_MAX_DEPTH and not self._branch_hidden):
            return False   # on down the main '>'
        if BRANCH_FIX2 and not self._branch_hidden and \
                any(level.stair_destination.get(p) is None for p in self._stairs_down(level)):
            # the only '>' seen here may be the branch itself (the main one unseen): take it before searching walls
            # -- base3arm-jf25 s9 explored Dlvl 4, saw one '>' (the branch, base2 took it) and searched walls for
            # 1500 turns instead; a main '>' leads to Dlvl 5, and _climb_back_for_branch brings us back
            agent.log(f'DIVE the untried down stairs on {level.key()} may be the branch: taking them')
            return False
        # every candidate level is explored and none showed the branch
        if not self._branch_hidden:
            agent.log('DIVE Mines branch hidden: searching Dlvl 4-2 for it')
            self._branch_hidden = True
        t0 = self._branch_search_start.setdefault(level.key(), agent.blstats.time)
        budget = HIDDEN_SEARCH2_TURNS if HIDDEN_SEARCH2 else BRANCH_HIDDEN_TURNS
        if agent.blstats.time - t0 < budget:
            self._task('search hidden mines branch')
            if HIDDEN_SEARCH2 and self._search_toward_void(found, t0, budget):
                return True
            self.exploration(None).until(agent, lambda: found() or
                                         agent.blstats.time - t0 >= budget).run()
            return True
        if depth > 2:
            ups = list(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))
            if ups and self._take_stairs(ups, '<'):
                return True
            self._task('search hidden mines branch: up stairs')
            if self.exploration(None).until(agent, lambda: any(
                    agent.bfs()[p] != -1 for p in zip(*utils.isin(agent.current_level().objects,
                                                                   G.STAIR_UP).nonzero()))).run(return_condition=True):
                return True
        agent.log('DIVE hidden Mines branch not found on Dlvl 2-4; giving the Mines route up')
        self.mines_done = True
        return False

    def _search_toward_void(self, found, t0, budget):
        """HIDDEN_SEARCH2: the branch room of an 'explored' Dlvl 2-4 hides behind a secret door or corridor.
        Rooms fill the 80 columns, so a wide never-seen region is where it lies (arm jf14 s0: Dlvl 3 blank in
        columns 0-22, Dlvl 2 in 0-28 and 70-79, while AutoAscend's wall search went nearest-first around the
        known rooms and ran out of budget). Search from the reachable square next to the most unseen ground,
        each square once (search_count), 15 turns a time; False when there is no such square."""
        agent = self.agent
        level = agent.current_level()
        dis = agent.bfs()
        unseen = (~level.seen).astype(np.float32)
        unseen[0, :] = 0
        unseen[-1, :] = 0
        void = ndimage.uniform_filter(unseen, size=(7, 15), mode='constant')
        # a search covers the 8 squares around us: skip spots next to one already searched
        covered = ndimage.maximum_filter(level.search_count, size=3, mode='constant') >= 15
        cand = (dis >= 0) & level.walkable & ~covered
        if not cand.any():
            return False
        # stand next to the void: the best void score within 2 squares of the spot
        near_void = ndimage.maximum_filter(void, size=5, mode='constant')
        score = near_void - 0.004 * np.maximum(dis, 0)
        score[~cand] = -np.inf
        y, x = np.unravel_index(int(np.argmax(score)), score.shape)
        if near_void[y, x] < 0.35:
            return False   # no big blank region left next to anything we can reach
        if (agent.blstats.y, agent.blstats.x) != (int(y), int(x)):
            agent.go_to(int(y), int(x), max_steps=20)
            return True
        agent.log(f'HIDDEN branch search at {(int(y), int(x))} toward the void ({near_void[y, x]:.2f})')
        agent.search(15)
        return True

    @Strategy.wrap
    def trip_branch_strategy(self):
        """FAST_BRANCH for the tour-mode pick trip (jf_config.PICK_TRIP_XL, dive.pick_trip): the tour's
        go_to_level_strategy explores Dlvl 2-4 round-robin with wall searching until the branch turns up (old
        trips: only 16 of 55 reached the Mines within 2500 turns, median 1775 turns). Instead: take a known
        branch '>' (go_to_mines), else explore this level only until a second '>' shows up, else go down the
        main '>'. Yields once the trip is in the Mines: the tour goes on to its target level from there."""
        agent = self.agent
        if not FAST_BRANCH or not self.pick_trip or self.diving:
            yield False
        level = agent.current_level()
        if level.dungeon_number != Level.DUNGEONS_OF_DOOM or agent.blstats.depth > MINES_BRANCH_MAX_DEPTH:
            yield False
        yield True
        if self._mines_branch_target() is not None:
            if self.go_to_mines():
                return
        elif self._search_branch():
            return
        self._trip_descend()

    def _trip_descend(self):
        """The trip goes down the main '>' of this level, with the pet if it is close (the tour's stairs
        routine waits for it: 0 deaths in 145k old trip turns)."""
        agent = self.agent
        level = agent.current_level()
        dis = agent.bfs()
        downs = [p for p in self._stairs_down(level) if dis[p] != -1 and self._stairs_ok(level, *p)]
        if not downs:
            reachable = lambda: any(agent.bfs()[p] != -1 for p in self._stairs_down(agent.current_level()))
            self._task('trip: look for the stairs down')
            if not self.exploration(None).until(agent, reachable).run(return_condition=True):
                agent.search()
            return
        y, x = min(downs, key=lambda p: dis[p])
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            self._task('trip: to the stairs down')
            agent.go_to(y, x)
            return
        if self.rest_if_hurt():
            return
        waited = self.__dict__.setdefault('_trip_pet_wait', {})
        k = (level.key(), (y, x))
        if agent.has_pet and waited.get(k, 0) < 20 and not utils.any_in(
                agent.glyphs[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2], G.PETS):
            waited[k] = waited.get(k, 0) + 1
            agent.search()   # let the pet catch up
            return
        agent.log(f'TRIP going down the main stairs at {(y, x)}')
        agent.move('>')

    def go_to_mines(self):
        """Head for the Mines branch '>': a known one, else an untried '>' on a level with two."""
        agent = self.agent
        target = self._mines_branch_target()
        if target is None:
            return FAST_BRANCH and (self.diving or self.pick_trip) and self._search_branch()
        key, (y, x) = target
        if self._last_task != 'go to mines branch':
            lv = agent.levels[key]
            agent.log(f'DIVE mines branch candidate {(int(y), int(x))} on {key}; down stairs there: '
                      f'{[((int(a), int(b)), lv.stair_destination.get((a, b))) for a, b in self._stairs_down(lv)]}')
        self._task('go to mines branch')
        if agent.current_level().key() != key:
            path = agent.exploration.get_path_to_level(*key)
            if path is None:
                here = agent.current_level()
                if CLIMB_FIX and self.diving and here.dungeon_number == Level.DUNGEONS_OF_DOOM and \
                        key[1] < here.level_number:
                    # the branch '>' is on a level above and no stairs we know lead there (we came down a hole or
                    # a trap door): climb, don't go down the main '>' (see CLIMB_FIX)
                    return self._climb_back_for_branch()
                return False
            agent.exploration.follow_level_path_strategy(path, agent.exploration.go_to_strategy).run()
            return True
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            if agent.bfs()[y, x] == -1:
                if not FAST_BRANCH:
                    return False
                # seen but cut off: returning False sent plan_step down the main '>' and the next plan_step
                # back up to it -- hunt-v2 public/13 ping-ponged Dlvl 3 <-> 4 for thousands of turns. Work at
                # it (neighbours, known traps, then exploring) for a while, then skip that '>'.
                k = (key, (int(y), int(x)))
                t0 = self._branch_reach.setdefault(k, agent.blstats.time)
                if agent.blstats.time - t0 > 600:
                    agent.log(f'DIVE candidate branch stairs at {(y, x)} on {key} unreachable: skipped')
                    self._branch_skip.add(k)
                    return True   # replan
                if self._take_stairs([(y, x)], '>'):
                    return True
                self.exploration(None).until(agent, self._budgeted(
                    lambda: agent.bfs()[y, x] != -1 or agent.blstats.time - t0 > 600)).run()
                return True
            agent.go_to(y, x)
            return True
        if self.rest_if_hurt():
            return True
        agent.move('>')
        return True

    def _branch_levels_pending(self):
        """Some of Dlvl 2-4 still owes the branch search: never seen, not explored, a candidate '>' untried, or the
        hidden-branch search has budget left."""
        if self._mines_branch_target() is not None or self._branch_search_open():
            return True
        if self._branch_hidden:
            return False
        # an unexplored candidate level, or all explored but the hidden-branch search not yet begun
        return BRANCH_HIDDEN_TURNS > 0 or any((Level.DUNGEONS_OF_DOOM, d) not in self.fully_explored
                                              for d in range(2, MINES_BRANCH_MAX_DEPTH + 1))

    def _climb_back_for_branch(self):
        """Below Dlvl 4 with the branch search unfinished: climb back (BRANCH_CLIMB_MAX levels at most).
        base3-public s10 fell through a trap door 3 turns after reaching Dlvl 4 and gave the Mines route up on
        Dlvl 5 (no pick all game); a candidate '>' that was the main one did the same (smoke public/0). The '<' we
        arrived on isn't on our map until we step off it; its recorded destination finds it."""
        agent = self.agent
        level = agent.current_level()
        depth = agent.blstats.depth
        if depth > MINES_BRANCH_MAX_DEPTH + BRANCH_CLIMB_MAX or not self._branch_levels_pending():
            return False
        t0 = self._climb_start.setdefault(level.key(), agent.blstats.time)
        if agent.blstats.time - t0 > BRANCH_CLIMB_TURNS:
            return False
        if CLIMB_FIX:
            ups, capped = self._climb_ups(level)
            if capped and not ups:
                agent.log(f'DIVE climb back: the stairs up at {capped} on {level.key()} taken {BRANCH_STAIRS_CAP} '
                          f'times already; no more climbing from here')
                return False
            here = (int(agent.blstats.y), int(agent.blstats.x))
            if here in ups:   # _take_stairs climbs them now
                self._climb_count[(level.key(), here)] = self._climb_count.get((level.key(), here), 0) + 1
        else:
            ups = set(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))
            ups |= {p for p, d in level.stair_destination.items()
                    if d is not None and d[0] == (Level.DUNGEONS_OF_DOOM, level.level_number - 1)}
        if t0 == agent.blstats.time:
            agent.log(f'DIVE below the Mines branch levels with their search unfinished: climbing back from {depth}')
        self._task('climb back for the Mines branch')
        if ups and self._take_stairs([(int(y), int(x)) for y, x in ups], '<'):
            return True
        if CLIMB_FIX:
            reachable = lambda: any(agent.bfs()[p] != -1 for p in self._climb_ups(agent.current_level())[0])
        else:
            reachable = lambda: any(agent.bfs()[p] != -1 for p in zip(*utils.isin(agent.current_level().objects,
                                                                               G.STAIR_UP).nonzero()))
        if not self.exploration(None).until(agent, self._budgeted(reachable)).run(return_condition=True):
            agent.search()
        return True

    def _climb_ups(self, level):
        """CLIMB_FIX: the '<' of a main-dungeon level that lead, or may lead, to the level above -- not one known to
        go elsewhere (Sokoban's, on the level below the Oracle), nor one the branch climb took BRANCH_STAIRS_CAP
        times already. Returns (usable, capped)."""
        above = (Level.DUNGEONS_OF_DOOM, level.level_number - 1)
        dest_key = lambda d: (int(d[0][0]), int(d[0][1]))
        ups = {(int(y), int(x)) for y, x in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero())}
        ups |= {(int(p[0]), int(p[1])) for p, d in level.stair_destination.items()
                if d is not None and dest_key(d) == above}
        usable, capped = [], []
        for p in sorted(ups):
            d = level.stair_destination.get(p)
            if d is not None and dest_key(d) != above:
                continue
            (capped if self._climb_count.get((level.key(), p), 0) >= BRANCH_STAIRS_CAP else usable).append(p)
        return usable, capped

    def _wand_waits(self):
        """WAND_WAITS2: WAND_FIRST's zap at any hostile in view waits while the Mines route (a dwarf's pick) is
        pending: on Dlvl 1-4, or climbing back to them. base4-jf14 s1 zapped its wand of digging at a goblin 4
        squares away on Dlvl 2, then at a giant rat, a giant beetle and three homunculi, and landed tool-less on
        Dlvl 7; s14 zapped at a floating eye on Dlvl 2 and at a leprechaun on Dlvl 3, and never reached the
        branch it had seen (A027 without WAND_FIRST: pick-axe from Mines 1 at T11667, same seed)."""
        if not WAND_WAITS2 or not self.use_mines():
            return False
        limit = MINES_BRANCH_MAX_DEPTH + (BRANCH_CLIMB_MAX if BRANCH_FIX2 else 0)
        return self.agent.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM and \
            self.agent.blstats.depth <= limit

    def _branch_search_open(self):
        """FAST_BRANCH's hidden-branch search still has budget on some of Dlvl 2-4."""
        if not self._branch_hidden:
            return False
        t = self.agent.blstats.time
        for depth in range(2, MINES_BRANCH_MAX_DEPTH + 1):
            start = self._branch_search_start.get((Level.DUNGEONS_OF_DOOM, depth))
            if start is None or t - start < BRANCH_HIDDEN_TURNS:
                return True
        return False

    def mines_step(self):
        """Stairs-first descent to Mines' End; the bottom is the level without a '>'."""
        agent = self.agent
        level = agent.current_level()
        need_xl = MINES_REQUIRED_XL.get(level.level_number + 1, 0)
        if agent.blstats.experience_level < need_xl and level.key() not in self.fully_explored and \
                self.turns_on_level() < FULL_EXPLORE_TURNS:
            self._task('mines level-up')
            if not self.exploration(0).run(return_condition=True):
                self.fully_explored.add(level.key())
            return
        dis = agent.bfs()
        seen = self._stairs_down(level)
        downs = [p for p in seen if dis[p] != -1]
        if not downs:
            # a '>' in view but cut off by known traps: walk through (the safe kinds of) them, as descend() does in
            # the main dungeon -- a robustness replay (public s6) fell through a trap door into a Mines level 4
            # pocket whose only way out was a trap and searched it for 4000 turns with the '>' in view
            if seen and jf_config.TRAP_LAST_RESORT > 0 and self._walk_through_traps():
                return
            reachable = lambda: any(agent.bfs()[p] != -1 for p in self._stairs_down(agent.current_level()))
            if self.exploration(0).until(agent, reachable).run(return_condition=True):
                return
            if not seen and level.level_number >= MINES_MIN_LEVELS:
                agent.log(f'DIVE Mines bottom reached at depth {agent.blstats.depth}')
                self.mines_done = True
                return
            # MINES_UNSTUCK: a tool-less dive gives the route up sooner when the '>' is cut off (base2-public s8
            # and s14 stood 4000-6000 turns on Mines 1 first; the levels above are searched already)
            stuck = MINES_STUCK_TURNS if (MINES_UNSTUCK and self.digging_tool() is None) else STUCK_EXPLORE_TURNS
            # a '>' is known but cut off: search for another way, within a budget
            if self.turns_on_level() > stuck:
                agent.log('DIVE Mines stairs unreachable; giving the Mines route up')
                self.mines_done = True
                return
            self.exploration(None).until(agent, self._budgeted(
                reachable, lambda: self.turns_on_level() > stuck)).run()
            return
        y, x = min(downs, key=lambda p: dis[p])
        if (agent.blstats.y, agent.blstats.x) != (y, x):
            agent.go_to(y, x)
            return
        if self.rest_if_hurt():
            return
        agent.move('>')

    def rest_if_hurt(self):
        """Never take a way down while hurt. With nothing around, rest; with monsters around, wait a
        turn and let the fight logic deal with them (b4 stair-danced into a gargoyle: retreat up,
        the gargoyle followed, 'nothing to rest from' was false, so it went straight back down)."""
        agent = self.agent
        digger = DIVE_REST and self.diving and self.digging_tool() is not None
        # a digger takes stairs like a hole: a deep rest to 95% at XL 8 (1 HP per 5 turns) lets the level's
        # monsters come (base-jf25 s13 rested 180 turns at a Dlvl 14 '>' and died there)
        threshold = DIG_REST_BELOW if digger else REST_BEFORE_DESCEND
        if agent.blstats.hitpoints >= threshold * agent.blstats.max_hitpoints:
            return False
        if digger and agent._hurt_recently(3):
            # something is hurting us right here (base-jf16 s7 rested on a '>' Elbereth while a rock troll's
            # partisan reached it from two squares away, 17 -> 10 HP): the stairs are the escape
            return False
        # starving with no prayer left: resting only faints the time away (rescue dives rested at the stairs
        # of Dlvl 1-2 until they starved); go on unless badly hurt
        if self.starving() and agent.blstats.hitpoints >= 0.4 * agent.blstats.max_hitpoints:
            return False
        self._task('rest before descending')
        if digger and self._rest_elbereth():
            return True
        agent.search(1 if agent.get_visible_monsters() else 20)
        return True

    def _digger_here(self):
        """Diving with a usable digging tool on a level we can still dig through."""
        agent = self.agent
        level = agent.current_level()
        return self.diving and level.dungeon_number in MAIN_LINE and level.dungeon_number != GEHENNOM and \
            level.key() not in self.undiggable and self.digging_tool() is not None

    def _rest_elbereth(self):
        """DIVE_REST: engrave Elbereth before resting, so that what arrives meanwhile can't melee us (the
        deep rests that killed diggers were on bare floor). Capped per square; not while blind (unreadable)."""
        agent = self.agent
        if agent.current_level().dungeon_number == GEHENNOM or agent.character.prop.blind or \
                agent.character.prop.polymorph or not agent.can_engrave() or \
                (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
            return False
        spot = (agent.current_level().key(), agent.blstats.y, agent.blstats.x, 'rest')
        tries = self.__dict__.setdefault('_elbereth_tries', {})
        if tries.get(spot, 0) >= ELBERETH_TRIES_ESCAPE:
            return False
        tries[spot] = tries.get(spot, 0) + 1
        agent.log('DIVE Elbereth before resting')
        agent.engrave('Elbereth')
        return True

    # ------------------------------------------------------------- descend

    def starving(self):
        """Weak or worse after a failed prayer (the god stays angry) with nothing edible carried."""
        agent = self.agent
        return agent.prayer_failed and agent.blstats.hunger_state >= Hunger.WEAK and not agent.edible_carried_food()

    def required_xl(self, depth):
        return REQUIRED_XL.get(depth, REQUIRED_XL[max(REQUIRED_XL)])

    def should_explore_fully(self):
        agent = self.agent
        key = agent.current_level().key()
        if key in self.fully_explored:
            return False
        # the XP gate is for the stairs dive: a digger spends a few turns per level (an XL9 s7 dig-dive
        # explored Dlvl 16 'to level up' and met an umber hulk); a rescue has no time for it
        if self.digging_tool() is not None or self.rescue:
            return False
        # no XP gate in Gehennom: every turn spent there brings a spawn from its nastier pool (1 in 50 per turn)
        if self.in_gehennom():
            return False
        if FAST_BRANCH and self.use_mines() and agent.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM \
                and agent.blstats.depth <= MINES_BRANCH_MAX_DEPTH:
            return False  # the Mines route needs only the branch '>' here: go_to_mines looks for it
        if agent.blstats.hunger_state >= Hunger.HUNGRY and agent.inventory.items.total_nutrition() == 0:
            return False  # corpses and food are deeper
        if self.turns_on_level() > FULL_EXPLORE_TURNS:
            return False
        return agent.blstats.experience_level < self.required_xl(agent.blstats.depth + 1)

    def should_farm(self):
        agent = self.agent
        if FARM_TURNS <= 0 or agent.current_level().key() not in self.fully_explored:
            return False
        if agent.blstats.hunger_state >= Hunger.WEAK and not agent.is_safe_to_pray(1000):
            return False  # nothing left to fix hunger here
        if self.turns_on_level() > FULL_EXPLORE_TURNS + FARM_TURNS:
            return False
        return agent.blstats.experience_level < self.required_xl(agent.blstats.depth + 1)

    def farm_xp(self):
        agent = self.agent
        level = agent.current_level()
        dis = agent.bfs()
        ups = [p for p in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()) if dis[p] != -1]
        if ups:
            y, x = min(ups, key=lambda p: dis[p])
            if (agent.blstats.y, agent.blstats.x) != (y, x):
                agent.go_to(y, x)
                return
        agent.search(20)

    def _medusa_dig_ok(self):
        """(bug fix 2026-09-29) MEDUSA_DIG: strategic digging (David: fine) past Medusa's water when no crossing is found:
        medusa.des levels are noteleport but not hardfloor (dig.c Can_dig_down); games searched them for up to 15000 turns."""
        # STRATEGIC_DIG (David 2026-09-29: 'not a stairs-only run -- the bot should dig strategically'): also while diving,
        # after STRATEGIC_DIG_TURNS on one level without getting down (stairs hidden, cut off, or a dull maze)
        try:
            if jf_config.MEDUSA_DIG and self.on_medusa_level() and self.turns_on_level() > 800:
                return True
            level = self.agent.current_level()
            # (fix 2026-09-29) time since THIS arrival (turns_on_level counts from the first visit: sok2 ping-ponged Dlvl 7
            # <-> 8, digging again on every return) and only while the task is to go down (not 'return to main dungeon')
            arr = getattr(self, '_arrival', None)
            if arr is None or arr[0] != level.key():
                self._arrival = (level.key(), self.agent.blstats.time)
                return False
            going_down = (self._last_task or '') in ('descend', 'rest before descending') or \
                str(self._last_task or '').startswith('descend')
            return bool(jf_config.STRATEGIC_DIG_TURNS) and self.diving and going_down and \
                level.dungeon_number in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) and \
                self.agent.blstats.time - arr[1] > jf_config.STRATEGIC_DIG_TURNS
        except Exception:  # noqa: BLE001
            return False

    def digging_wand(self):
        if os.environ.get("JF_NO_DIG") == "1" and not self._medusa_dig_ok():   # (ours) normal play: never dig
            return None
        for item in flatten_items(self.agent.inventory.items):
            if item.is_wand() and item.is_unambiguous() and \
                    item.object == O.from_name('digging', nh.WAND_CLASS) and \
                    not self.agent.inventory.is_known_empty(item):
                return item
        return None

    @staticmethod
    def is_digging_tool(item, shield_stuck):
        """A pick-axe, or a dwarvish mattock (both hands: the shield comes off first, so not with a
        cursed shield). A third of the dwarves' digging tools are mattocks."""
        cat = item.category
        if cat != nh.TOOL_CLASS and cat != nh.WEAPON_CLASS:
            return False
        objs = item.objs
        if len(objs) != 1:
            return False
        obj = objs[0]
        pick = _PICK_AXE_OBJ
        if pick is None:
            pick = _init_dig_objs()[0]
        if obj == pick:
            return item.status != Item.CURSED or bool(CURSED_PICK_OK)
        if shield_stuck:
            return False
        if obj == _MATTOCK_OBJ:
            return item.status != Item.CURSED or bool(CURSED_PICK_OK and item.equipped)
        return False

    def _shield_stuck(self):
        shield = self.agent.inventory.items.off_hand
        return shield is not None and shield.status == Item.CURSED

    def best_digging_tool(self, items):
        shield_stuck = self._shield_stuck()
        pick = _PICK_AXE_OBJ
        if pick is None:
            pick = _init_dig_objs()[0]
        mattock = _MATTOCK_OBJ
        first_mattock = None
        for i in flatten_items(items):
            cat = i.category
            if cat != nh.TOOL_CLASS and cat != nh.WEAPON_CLASS:
                continue
            objs = i.objs
            if len(objs) != 1:
                continue
            obj = objs[0]
            if obj == pick:
                if i.status != Item.CURSED or CURSED_PICK_OK:
                    return i
            elif (not shield_stuck) and first_mattock is None and obj == mattock:
                if i.status != Item.CURSED or (CURSED_PICK_OK and i.equipped):
                    first_mattock = i
        return first_mattock

    @Strategy.wrap
    def dig_first(self):
        """Preempts fight2 while diving with a digging tool: finish the hole rather than walk to a fight."""
        agent = self.agent
        if not DIG_FIRST or not self.diving or not self.dig_gate_open():
            yield False
        level = agent.current_level()
        if level.key() in self.undiggable or level.dungeon_number not in MAIN_LINE or \
                agent.blstats.time < self._dig_blocked_until:
            yield False
        # hardfloor: a pick-axe only digs a pit in the Valley (and a pit holds us for 2-7 turns)
        if self.in_valley():
            yield False
        monsters = agent.get_visible_monsters()
        # (ours) JF_BLIND_DIG: blind, attackers are invisible to get_visible_monsters(), so this escape never fired
        # and fight2 swung at unseen ravens (Medusa's flocks blind us with their claws: 30/300 dig-dives died so,
        # from full HP over ~60 moves). Being hit while blind counts as something to run from.
        blind_hit = os.environ.get("JF_BLIND_DIG") == "1" and agent.character.prop.blind and \
            re.search(r"\b(bites|hits|butts|stings|claws|touches)!", agent.message or "") is not None
        if not monsters and not blind_hit:
            yield False   # nothing to run from: the dive plan digs as usual
        if DIG_ESCAPE and level.dungeon_number != GEHENNOM:
            action = self._escape_next()
            if action is None:
                yield False
            yield True
            # Keep acting while the escape still applies. Returning after one action let one step of the
            # strategy underneath run before this hook fired again (agent.preempt re-runs the chain and checks
            # the hooks only on the next update): fight2's swing from our fresh Elbereth wipes it (uhitm.c
            # u_wipe_engr), its 'wait' wastes a turn (found by grind-combat, HOLD_LOOP). Higher-priority hooks
            # (prayer, retreat, engulfed) still interrupt us on any step.
            key = level.key()
            if not ESCAPE_V2:
                self._escape_act(action)
                return
            for _ in range(DIG_ESCAPE_ACTIONS):
                before = agent.step_count
                self._escape_act(action)
                if agent.step_count == before or agent.current_level().key() != key or \
                        not agent.get_visible_monsters():
                    return
                action = self._escape_next()
                if action is None:
                    return
            return
        bl = agent.blstats
        near = [m for m in monsters if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= DIG_FIRST_RADIUS]
        if bl.hitpoints < DIG_FIRST_MIN_HP * bl.max_hitpoints:
            yield False
        if near and not self._sheltered_dig_ok(near):
            yield False
        tool = self.digging_tool()
        if tool is None or not self._diggable_spot(bl.y, bl.x) or \
                (tool.object == O.from_name('dwarvish mattock') and agent.inventory.items.off_hand is not None):
            yield False
        # a '>' a few steps away is the plan's business, and so is the portal level
        if self.should_sweep_portal():
            yield False
        if self._tool_dig_blocked_by_hostile():
            agent.log('DIVE tool escape ineligible: adjacent Elbereth-ignorer; retain combat control')
            yield False
        yield True
        agent.log(f'DIVE digging out, hostiles at {[(m[3].mname, int(m[0])) for m in monsters[:3]]}')
        self.dig_with_tool(tool)

    def _escape_next(self):
        """dig_first's next DIG_ESCAPE action: ('eel',) first, then _dig_escape_action(); None: not ours."""
        if ESCAPE_V2 and self._eel_hold_escape_due():
            # an eel has wrapped itself around us: its next hit drowns us (mhitu.c AD_WRAP with u.ustuck). An
            # Elbereth makes it flee, and monflee() releases the hero -- the one action that saves us (harness
            # ds-med3 seed 9: crawled out of a flooded hole, grabbed, swung its sword, drowned)
            return ('eel', None)
        action = self._dig_escape_action()
        # the portal level is the plan's business
        if action is None or self.should_sweep_portal():
            return None
        if action[0] in ('dig', 'zap') and self._wet_dig_forbidden(self.agent.blstats.y, self.agent.blstats.x):
            return None
        if action[0] == 'dig' and self._tool_dig_blocked_by_hostile():
            return None
        return action

    def _escape_act(self, action):
        agent = self.agent
        level = agent.current_level()
        what, arg = action
        if what in ('dig', 'zap') and self._wet_dig_forbidden(agent.blstats.y, agent.blstats.x):
            agent.log('DIVE escape dig refused: adjacent liquid or unresolved wet terrain')
            return
        monsters = agent.get_visible_monsters()
        if what == 'eel':
            agent.log('DIVE held by an eel: Elbereth to make it let go')
            self._eel_engraved = agent.blstats.time
            agent.engrave('Elbereth')
            return
        if what == 'scare':
            tries = self.__dict__.setdefault('_elbereth_tries', {})
            tries[arg] = tries.get(arg, 0) + 1
            agent.log(f'DIVE Elbereth to scare {[m[3].mname for m in monsters[:3]]} before walking to a dig square')
            agent.engrave('Elbereth')
            return
        if what == 'wait':
            # DROWN_GUARD: monsters stand on the squares a flooded digger would crawl out to; on Elbereth they flee
            if not agent.character.prop.blind and (agent.inventory.engraving_below_me or '').lower() != 'elbereth' \
                    and self._elbereth_before_digging_escape():
                return
            agent.log(f'DIVE waiting for a way out of a possible flood: {[m[3].mname for m in monsters[:3]]}')
            agent.search(1)
            return
        if what == 'reroll':
            self._medusa_reroll(arg)
            return
        if what == 'zap':
            key = level.key()
            spot = (agent.blstats.y, agent.blstats.x)
            agent.log(f'DIVE zapping {arg.text!r} down to escape, hostiles at '
                      f'{[(m[3].mname, int(m[0])) for m in monsters[:3]]}')
            agent.zap(arg, '>')
            if agent.current_level().key() == key:
                if 'here is too hard to dig' in agent.message:
                    self.undiggable.add(key)
                elif 'too hard to' in agent.message or 'fills with' in agent.message:
                    self._bad_dig_spots.add((key, spot))
                    if 'fills with' in agent.message and key == self.medusa_level:
                        self._medusa_floods += 1
            return
        if what == 'step':
            agent.log(f'DIVE walking to dig at {arg}, hostiles at {[(m[3].mname, int(m[0])) for m in monsters[:3]]}')
            start = (agent.blstats.y, agent.blstats.x)
            try:
                agent.go_to(*arg, max_steps=1)
            finally:
                # a monster in the way (the move panics): let the fight clear it for a few turns, as
                # retreat_upstairs does
                if (agent.blstats.y, agent.blstats.x) == start:
                    self._dig_walk_blocked_until = agent.blstats.time + 5
            return
        agent.log(f'DIVE digging out, hostiles at {[(m[3].mname, int(m[0])) for m in monsters[:3]]}')
        self.dig_with_tool(arg)

    def _dig_escape_action(self):
        """DIG_ESCAPE: what digging out would do right now -- ('dig', tool), ('step', (y, x)) onto a diggable
        neighbour -- or None (no tool, level not diggable, or an adjacent monster that melees through
        Elbereth: that one is fought). No HP floor: prayer and the other emergencies preempt digging."""
        agent = self.agent
        if not (DIG_ESCAPE and DIG_FIRST and self.diving):
            return None
        level = agent.current_level()
        if level.dungeon_number == GEHENNOM or level.key() in self.undiggable or \
                level.dungeon_number not in MAIN_LINE or agent.blstats.time < self._dig_blocked_until or \
                utils.any_in(agent.glyphs, G.SWALLOW):
            return None   # (engulfed: engulfed_fight's business, and an engrave attempt in there forbids the square)
        bl = agent.blstats
        monsters = agent.get_visible_monsters()
        adjacent = [m for m in monsters if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1]
        # a known wand of digging zapped down holes the floor at once (zap.c zap_dig -> dighole): the escape
        # where the pick-axe can't work, and one flood roll instead of the pick's two on Medusa's islands
        # (top-level only: a wand inside a bag has no letter to zap it by)
        wand = next((i for i in agent.inventory.items if i.is_wand() and i.is_unambiguous() and
                     i.object == O.from_name('digging', nh.WAND_CLASS) and
                     not agent.inventory.is_known_empty(i)), None) if DIG_WAND_ESCAPE else None
        # AT_ELBERETH_FIX + AT_DIG_RADIUS 2: one step further out too -- it is next to us after its move, before the
        # dig's first turn (at3 harness seed 0: a Grey-elf pair and a soldier 2 steps away; four digs started, each
        # stopped by their first attack, with a wield of Excalibur in between each time: 72 -> 11 HP, no pit)
        radius = jf_config.AT_DIG_RADIUS if jf_config.AT_ELBERETH_FIX else 1
        close = adjacent + [m for m in monsters if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) == 2 and 0 < m[0] <= 2] \
            if radius >= 2 else adjacent
        if any(self._melee_ignores_elbereth(m[3]) for m in close):
            # an @ next to us: fight it. Digging beside it is futile: any attack, hit or miss, stops the dig
            # occupation before its next turn (mhitu.c hitmsg/missmu -> stop_occupation; allmain.c runs the
            # occupation only after the monsters' move), so a monster attacking every turn blocks all progress.
            # (dsafe-A jf16 s11 dug on in its pit beside a Grey-elf and a werewolf: 90 -> 12 HP, no hole.)
            return self._wand_escape(wand)
        if adjacent and agent._hurt_recently(2) and not self._elbereth_possible():
            # bitten while digging with no Elbereth under us and none to be had here (engrave cap, forbidden
            # square): every attack stops the dig, so a hole takes ~12 turns of free hits -- fight instead
            # (dsafe-t2 jf25 s11 dug on under a soldier ant and a large dog, 58 -> 16 HP in 5 turns)
            return self._wand_escape(wand)
        if WAND_FIRST and wand is not None and not self._in_own_pit() and not self._wand_waits():
            # with hostiles in view the wand's instant hole beats the pick's ~8 turns under attack (and a pit
            # that wipes our Elbereth); it is also the only escape of a dive without a pick-axe (base3arm-jf16
            # s4 zapped its wand of digging on Dlvl 9, then fought the Big Room's crowd on Dlvl 10 until a
            # Green-elf's wand of fire killed it)
            zap = self._wand_escape(wand)
            if zap is not None and self._wet_neighbours(bl.y, bl.x) == 0:
                return zap
        tool = self.digging_tool()
        if tool is None:
            return None
        max_wet = self._dig_max_wet()
        up = self._medusa_reroll_stairs(max_wet)
        if up is not None:
            return ('reroll', up)
        if max_wet is None:
            max_wet = 0   # stranded: nothing to dig here but our own pit, if any
        # our own pit is the best square of all (4 dig turns to the hole), even when the map shows the pit
        # there (#terrain or invisibility write S_pit at our square). A staircase we just took shows us, not
        # the stairs, so the map doesn't know it (base-public s6 wasted its first turn on Medusa-3 on "The
        # stairs are too hard to dig in")
        on_stairs = (bl.y, bl.x) in level.stair_destination
        if not self._wet_dig_forbidden(bl.y, bl.x) and (self._in_own_pit() or (not on_stairs and self._diggable_spot(bl.y, bl.x, max_wet)) or \
                (level.objects[bl.y, bl.x] in (SS.S_pit, SS.S_spiked_pit) and
                 self._wet_neighbours(bl.y, bl.x) <= max_wet)):
            if max_wet > 0 and wand is not None:
                return ('zap', wand)
            if DROWN_GUARD and self._wet_neighbours(bl.y, bl.x) > 0:
                # a flood here drowns us unless a free land square is next to us (drown -> crawl_destination):
                # base3 lost 7 Medusa digs that way ('You sink like a rock', no crawl). Wait on Elbereth for the
                # monsters standing on our way out to flee; if the ground itself is the problem, dig elsewhere.
                if self._crawl_exits(bl.y, bl.x, count_monsters=False) < DROWN_GUARD_EXITS:
                    target = self._dig_walk_target(max_wet, min_exits=DROWN_GUARD_EXITS)
                    if target is not None and agent.blstats.time >= self._dig_walk_blocked_until:
                        return ('step', target)
                elif self._crawl_exits(bl.y, bl.x) < DROWN_GUARD_EXITS and \
                        agent.blstats.time - self._drown_wait_since(bl.y, bl.x) < DROWN_GUARD_WAIT:
                    return ('wait', None)
            return ('dig', tool)
        # standing on stairs, in a doorway, on a wetter square (Medusa-3's island): walk to the nearest
        # square we can dig, a few steps at most
        if agent.blstats.time < self._dig_walk_blocked_until:
            return None
        target = self._dig_walk_target(max_wet)
        if target is None:
            return None
        # monsters next to us would get free hits all the way (dsafe-A2 jf14 s11 walked 3 squares of Medusa-4's
        # north islet among snakes, a cobra and black naga hatchlings: 86 -> 14 HP). Scare them first: an
        # Elbereth makes them flee for rnd(10) turns (monflee), and a fleeing monster moves away, not attacks.
        if ESCAPE_V2 and adjacent and not agent.character.prop.blind and \
                (agent.inventory.engraving_below_me or '').lower() != 'elbereth' and \
                not agent.character.prop.polymorph and agent.can_engrave():
            spot = (level.key(), bl.y, bl.x, 'scare')
            if self.__dict__.get('_elbereth_tries', {}).get(spot, 0) < 2:
                return ('scare', spot)   # (counted when done: this also runs as a mere condition check)
        return ('step', target)

    _EEL_GRAB = re.compile(r'(eel|kraken) swings itself around you|You cannot escape from the [a-z ]*(eel|kraken)')

    def _eel_hold_escape_due(self):
        """Held by an eel (or kraken) and not yet on an Elbereth written since the grab (a typo'd one is
        rewritten: the drowning comes with the eel's next hit)."""
        agent = self.agent
        turn = agent.blstats.time
        if self._EEL_GRAB.search(agent.message):
            self._eel_hold_turn = turn
        if 'You get released' in agent.message:
            self._eel_hold_turn = -10
        if turn - self._eel_hold_turn > 3 or agent.character.prop.polymorph or not agent.can_engrave():
            return False
        if (agent.inventory.engraving_below_me or '').lower() == 'elbereth' and not agent.character.prop.blind \
                and self._eel_engraved >= self._eel_hold_turn:
            return False
        return self._eel_engraved < turn   # at most one engraving per turn

    def _wand_escape(self, wand):
        """('zap', wand) when a known wand of digging can hole the floor right here, else None (fight)."""
        if wand is None:
            return None
        agent = self.agent
        level = agent.current_level()
        y, x = agent.blstats.y, agent.blstats.x
        if (y, x) in level.stair_destination or level.shop[y, x] or level.shop_interior[y, x] or \
                (level.key(), (y, x)) in self._bad_dig_spots:
            return None
        if self._wet_dig_forbidden(y, x):
            return None
        terrain = level.objects[y, x]
        if not (terrain in PLAIN_FLOOR or terrain == -1 or terrain in (SS.S_pit, SS.S_spiked_pit)):
            return None
        return ('zap', wand)

    def _elbereth_possible(self):
        """An intact Elbereth under us, or one we may still engrave on this square in this dig phase."""
        agent = self.agent
        blind = agent.character.prop.blind
        if not blind and (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
            return True
        if agent.character.prop.polymorph or not agent.can_engrave():
            return False
        spot = (agent.current_level().key(), agent.blstats.y, agent.blstats.x, self._in_own_pit())
        # blind: fighting blind is no better than engraving again (ravens)
        cap = ELBERETH_TRIES_BLIND if blind else ELBERETH_TRIES_ESCAPE
        return self.__dict__.get('_elbereth_tries', {}).get(spot, 0) < cap

    def _hurt_since(self, turn):
        """HP fell at some point since `turn` (within the last 12 turns of history)."""
        hist = [hp for t, hp in self._hp_history if t >= turn]
        return bool(hist) and max(hist) > self.agent.blstats.hitpoints

    def _medusa_reroll_stairs(self, max_wet):
        """DIG_ESCAPE on Medusa's level, stranded where every reachable square has >= MEDUSA_REROLL_WET moat
        neighbours: a hole there floods with odds n/(n+1) at the pit and again at the hole (dig.c fillholetyp:
        1 success in 9 at n = 2), and each flood makes the islet wetter until we drown (dsafe-t1 public s9
        took the stairs onto a Medusa-4 islet and drowned on its 7th hole). The '<' on the islet re-rolls the
        landing: climb, dig down beside the '>' above, and fall at a random spot of the level's arrival region
        (u_on_rndspot; Medusa-4's holds dry squares in its north part). Returns the '<' (y, x) or None."""
        # (max_wet None: every reachable square flooded or refused -- base-jf27 s5 then sat 3000 turns on the '<'
        # of a Medusa-3 island, searching, until an invisible stalker killed it)
        if not (DIG_ESCAPE and self.on_medusa_level()) or self.agent.blstats.time < self._medusa_reroll_blocked_until:
            return None
        if MEDUSA_SKIP:
            # A hole or trap door drops an extra level 1 time in 4 (trap.c fall_through: newlevel++ while
            # !rn2(4)), so every hole dug from the level above skips Medusa's level outright a quarter of the time,
            # and the 3 in 4 that land here come down on a fresh random square of the arrival region. That beats
            # a pick-axe hole beside n moat squares (1/(n+1)^2: 11% at n = 2) and doesn't flood the island any
            # further. So climb once a dig here has flooded or the best square is that wet -- on Medusa-3 too
            # (base3: 10 of 17 Medusa deaths there, after 2-6 floods and no reroll).
            wet_enough = max_wet is None or max_wet >= MEDUSA_REROLL_WET or \
                (max_wet >= 1 and self._medusa_floods >= MEDUSA_SKIP_FLOODS)
            # Medusa-3: every island square is wet anyway, and each dig leaves us exposed to 30 fast ravens when the
            # pit wipes our Elbereth (a raven's claw blinds; a blind dust Elbereth holds only ~1 time in 3): go
            # straight back up while the '<' is close, before they gather
            skip_first = MEDUSA_SKIP_FIRST and self.medusa_level in self._raven_levels and \
                max_wet is not None and max_wet >= 1
            if not (wet_enough or skip_first) or self._medusa_rerolls >= MEDUSA_SKIP_REROLLS:
                return None
        else:
            if (max_wet is not None and max_wet < MEDUSA_REROLL_WET) or self._medusa_rerolls >= MEDUSA_REROLLS:
                return None
            # not on Medusa-3 (its 30 ravens): its '<' and its fall region are the same island, so a reroll only
            # ping-pongs between the ravens and the level above (dsafe-A jf14 s3 met a leocrotta up there, blind)
            if self.medusa_level in self._raven_levels:
                return None
        agent = self.agent
        level = agent.current_level()
        dis = agent.bfs()
        ups = {(int(y), int(x)) for y, x in zip(*utils.isin(level.objects, G.STAIR_UP).nonzero())}
        # the '<' we came down by shows us, not the stairs: the stair memory knows it
        ups |= {(int(p[0]), int(p[1])) for p, dest in level.stair_destination.items()
                if dest[0][0] == level.dungeon_number and dest[0][1] < level.level_number}
        reachable = [(dis[p], p) for p in ups if dis[p] != -1]
        if MEDUSA_SKIP and MEDUSA_SKIP_FIRST and self.medusa_level in self._raven_levels and \
                not (max_wet is None or max_wet >= MEDUSA_REROLL_WET or self._medusa_floods >= MEDUSA_SKIP_FLOODS):
            reachable = [r for r in reachable if r[0] <= MEDUSA_SKIP_FIRST_STEPS]   # only while it's close
        return min(reachable)[1] if reachable else None

    def _medusa_reroll(self, up):
        agent = self.agent
        if (agent.blstats.y, agent.blstats.x) != up:
            agent.log(f'DIVE Medusa islet too wet (max_wet {self._dig_max_wet()}): walking to the < at {up}')
            start = (agent.blstats.y, agent.blstats.x)
            try:
                agent.go_to(*up, max_steps=1)
            finally:
                if (agent.blstats.y, agent.blstats.x) == start:
                    self._medusa_reroll_blocked_until = agent.blstats.time + 5
            return
        self._medusa_rerolls += 1
        agent.log(f'DIVE Medusa islet too wet: up the stairs to dig down again (reroll {self._medusa_rerolls})')
        agent.move('<')
        # the '>' we stand on now would lead straight back to the islet
        self._avoid_stairs_until[(agent.current_level().key(), (agent.blstats.y, agent.blstats.x))] = 10 ** 9

    def _drown_wait_since(self, y, x):
        """First turn of the current DROWN_GUARD wait on this square."""
        waits = self.__dict__.setdefault('_drown_wait', {})
        k = (self.agent.current_level().key(), int(y), int(x))
        return waits.setdefault(k, self.agent.blstats.time)

    def _dig_walk_target(self, max_wet, min_exits=0):
        """The nearest free diggable square within DIG_WALK_RADIUS steps (DIG_ESCAPE), the driest first among
        equally near ones (with min_exits: only squares a flooded digger could crawl out of, DROWN_GUARD)."""
        agent = self.agent
        level = agent.current_level()
        dis = agent.bfs()
        best = None
        # on Medusa's level a dry square is worth a long walk: the alternative is a flood gamble (Medusa-4's
        # dry squares are in the NE hut, often 10+ steps from where the fall put us)
        radius = MEDUSA_WALK_RADIUS if (ESCAPE_V2 and self.on_medusa_level()) else DIG_WALK_RADIUS
        ys, xs = ((dis > 0) & (dis <= radius)).nonzero()
        for y, x in zip(ys, xs):
            if agent.monster_tracker.monster_mask[y, x] or level.objects[y, x] in FALL_TRAPS or \
                    not self._diggable_spot(y, x, max_wet) or \
                    (level.key(), (int(y), int(x))) in self._bad_dig_spots:
                continue
            if min_exits and self._wet_neighbours(y, x) > 0 and \
                    self._crawl_exits(y, x, count_monsters=False) < min_exits:
                continue
            k = (int(dis[y, x]), self._wet_neighbours(y, x))
            if best is None or k < best[0]:
                best = (k, (int(y), int(x)))
        return None if best is None else best[1]

    def _sheltered_dig_ok(self, near):
        """SHELTERED_DIG: keep digging with monsters close by when they can't hurt us in melee -- all of
        them respect Elbereth and we stand on it (or will engrave it first) -- or when the dive has been
        stuck on this level for long (a sleeping zoo held a public-seed dig-diver for 6700 turns: fight2
        danced beside it while dig_first refused to dig with monsters within 2)."""
        if not SHELTERED_DIG:
            return False
        agent = self.agent
        if self.turns_on_level() >= SHELTERED_DIG_STUCK and not agent._hurt_recently(20):
            return True
        if self.on_scare_scroll():
            return True   # everything near is scared (GEHENNOM_SCARE)
        if agent.current_level().dungeon_number == GEHENNOM or any(self._ignores_elbereth(m[3]) for m in near):
            return False
        on_elbereth = (agent.inventory.engraving_below_me or '').lower() == 'elbereth'
        return on_elbereth or (agent.can_engrave() and not agent.character.prop.blind)

    def mattock_digger(self):
        """Diving with a mattock and no pick-axe: shields are left behind (the mattock needs both hands)."""
        if not self.diving:
            return False
        tool = self.best_digging_tool(self.agent.inventory.items)
        return tool is not None and tool.object == O.from_name('dwarvish mattock')

    def digging_tool(self):
        if os.environ.get("JF_NO_DIG") == "1" and not self._medusa_dig_ok():   # (ours) normal play: never dig
            return None
        return self.carried_digging_tool()

    def carried_digging_tool(self):
        """A usable tool already carried, independent of whether digging is wanted now.

        Tool acquisition must not interpret the normal-play digging policy as a
        missing pick and keep camping/hunting with one in the pack. Native
        wielding constraints still apply (dig.c:960-971, apply.c:3640-3642).
        """
        inv = self.agent.inventory.items
        tool = self.best_digging_tool(inv)
        if tool is None:
            return None
        # a cursed weapon welded to the hand can't be swapped for the pick-axe
        main = inv.main_hand
        if main is not None and main is not tool and main.status == Item.CURSED:
            # CURSED_PICK_OK: unless the welded weapon is itself a digging tool: dig with that one
            if CURSED_PICK_OK and self.is_digging_tool(main, False):
                return main
            return None
        return tool

    def _known_digging_tools(self):
        """Pick-axes lying where we have seen them (the tour picks them up and drops them again)."""
        found = []
        shield_worn = self._shield_stuck()
        for key, level in self.agent.levels.items():
            if key[0] not in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES):
                continue
            for y, x in zip(*(level.item_count > 0).nonzero()):
                if (key, (y, x)) in self._fetch_given_up or level.shop_interior[y, x]:
                    continue
                if any(self.is_digging_tool(i, shield_worn) for i in flatten_items(level.items[y, x])):
                    found.append((key, (int(y), int(x))))
        for key, (y, x) in self.tool_spots:
            if jf_config.SHOP_GUARD and key in self.agent.levels and self.agent.levels[key].shop[y, x]:
                continue   # a dwarf dying in a shop leaves its pick to the shopkeeper (and pickups skip shop floors)
            if (key, (y, x)) not in self._fetch_given_up and (key, (int(y), int(x))) not in found and \
                    (key[0] in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES)):
                found.append((key, (int(y), int(x))))
        return found

    def should_fetch_digging_tool(self):
        # Gehennom has no way back up to the Dungeons of Doom except the Valley's '<' to the castle's east edge
        if self.in_gehennom():
            return False
        tool = self.carried_digging_tool()
        if tool is not None:
            if getattr(self, '_carried_tool_receipt', None) != tool.text:
                self._carried_tool_receipt = tool.text
                self.agent.log(f'DIVE tool acquisition satisfied by carried {tool.text!r}')
            self._fetch = None
            return False
        if self._fetch is not None:
            return True
        agent = self.agent
        if agent.blstats.time - self._fetch_scan_turn < 50:
            return False
        self._fetch_scan_turn = agent.blstats.time
        here = agent.current_level().key()
        best = None
        for key, pos in self._known_digging_tools():
            if key == here:
                dis = agent.bfs()
                if dis[pos] == -1 and self._neighbour_distance(dis, *pos) is None:
                    continue
                cost = 0
            else:
                path = agent.exploration.get_path_to_level(*key)
                if path is None:
                    continue
                cost = len(path)
            if best is None or cost < best[0]:
                best = (cost, key, pos)
        if best is None:
            return False
        _, key, pos = best
        agent.log(f'DIVE fetching the digging tool at {pos} on {key}')
        self._fetch = (key, pos, agent.blstats.time)
        return True

    def fetch_digging_tool(self):
        agent = self.agent
        key, (y, x), started = self._fetch
        if agent.blstats.time - started > FETCH_TOOL_TURNS:
            agent.log(f'DIVE digging tool at {(y, x)} on {key}: out of time')
            self._fetch_given_up.add((key, (y, x)))
            self._fetch = None
            return
        if agent.current_level().key() != key:
            # one staircase at a time: follow_level_path_strategy asserts when a peaceful blocks the
            # stairs (an s7 dive panicked on a Mines '<' for turns); _take_stairs waits it out
            path = agent.exploration.get_path_to_level(*key)
            if not path:
                agent.log(f'DIVE digging tool at {(y, x)} on {key}: no way there')
                self._fetch_given_up.add((key, (y, x)))
                self._fetch = None
                return
            (sy, sx), _, direction = path[0]
            if not self._take_stairs([(sy, sx)], direction):
                # cut off (peacefuls, boulders): explore for a way to it, within FETCH_TOOL_TURNS
                self.exploration(None).until(agent, self._budgeted(
                    lambda: agent.bfs()[sy, sx] != -1,
                    lambda: agent.blstats.time - started > FETCH_TOOL_TURNS)).run()
            return
        pos = (agent.blstats.y, agent.blstats.x)
        if pos != (y, x):
            dis = agent.bfs()
            if dis[y, x] != -1:
                agent.go_to(y, x)
                return
            # a dwarf's fresh tunnel isn't on our map: reach a neighbour, then step in
            tries = self._spot_visits.get((key, (y, x)), 0) + 1
            self._spot_visits[(key, (y, x))] = tries
            if self._neighbour_distance(dis, y, x) is None or tries > 6:
                agent.log(f'DIVE digging tool at {(y, x)} on {key}: unreachable')
                self._fetch_given_up.add((key, (y, x)))
                self._fetch = None
                return
            if not utils.adjacent(pos, (y, x)):
                agent.go_to(y, x, stop_one_before=True)
                return
            agent.move(agent.calc_direction(pos[0], pos[1], y, x))
            return
        agent.inventory.pickup_and_drop_items().run()
        if self.carried_digging_tool() is None:
            agent.log(f'DIVE no usable digging tool at {(y, x)} on {key}')
        else:
            agent.log(f'DIVE picked up {self.carried_digging_tool().text!r}')
        self._fetch_given_up.add((key, (y, x)))
        self.tool_spots.discard((key, (y, x)))
        self._fetch = None

    def _peaceful_dwarves(self):
        agent = self.agent
        glyphs = [MON.from_name(n) for n in DWARF_NAMES]
        mask = agent.monster_tracker.peaceful_monster_mask & utils.isin(agent.glyphs, glyphs)
        if not mask.any():
            return []
        dis = agent.bfs()
        found = []
        for y, x in zip(*mask.nonzero()):
            d = self._neighbour_distance(dis, y, x)
            if d is not None:
                found.append((d, int(y), int(x)))
        if DIGGER_FIRST:
            # a dwarf seen digging carries a pick-axe or mattock for sure: go for it first
            key = agent.current_level().key()
            return sorted(found, key=lambda f: (not self._is_digger(key, (f[1], f[2])), f[0]))
        return sorted(found)

    def keep_digging_tool(self):
        return self.diving or KEEP_TOOL_IN_TOUR or bool(jf_config.PICK_TRIP_XL) or bool(GRIND_HUNT_XL) or \
            self._arc_early_dig()

    def _arc_early_dig(self):
        """ARC_DIG_DIVE_XL applies: the character is an Archeologist."""
        try:
            return ARC_DIG_DIVE_XL is not None and self.agent.character.role == Character.ARCHEOLOGIST
        except Exception:
            return False

    def _dig_dive_xl(self):
        """The XL from which a digging-tool holder leaves the tour for the dig-dive."""
        if self._arc_early_dig():
            return min(ARC_DIG_DIVE_XL, self._min_xl(DIG_DIVE_XL))
        return self._min_xl(DIG_DIVE_XL)

    def _grind_hunting(self):
        """GRIND_HUNT_XL: the tour hunts dwarves too (the Dlvl-1 grind meets them from XL 7)."""
        min_xl = max(GRIND_HUNT_XL, 7) if jf_config.ALIGN_BUDGET_FIX_V1 else GRIND_HUNT_XL
        if jf_config.ALIGN_BUDGET_FIX_V1:
            bl = self.agent.blstats
            if bl.hunger_state >= Hunger.HUNGRY and self.agent.last_prayer_turn is not None and bl.time - self.agent.last_prayer_turn > 600:
                return False
        return bool(GRIND_HUNT_XL) and not self.diving and self.agent.blstats.experience_level >= min_xl

    def _needs_dwarf_armor(self):
        """DWARF_GEAR_HUNT_V1: safe alignment-verified Pre-Sokoban dwarf armor farming.

        NetHack 3.6.7 makemon.c:367-387: every dwarf spawns with 6/7 dwarvish cloak (MC2),
        6/7 iron shoes (AC 2), 1/4 dwarvish iron helm (AC 1), 1/8 dwarvish roundshield (AC 2),
        and 1/12 dwarvish mithril-coat (AC 6). Per uhitm.c:703 -> mon.c:3041 -> mon.c:2921,
        attacking a peaceful dwarf sets mpeaceful=0 before damage so killing it costs zero Luck
        (only -13 alignment). Continue safely hunting peaceful dwarves after acquiring a digging
        tool when still lacking mithril/AC and alignment & health are high.
        """
        if not jf_config.DWARF_GEAR_HUNT_V1 or self.diving:
            return False
        agent = self.agent
        bl = agent.blstats
        if (bl.experience_level < 6
                or bl.hitpoints * 5 < bl.max_hitpoints * 4
                or bl.hunger_state >= Hunger.HUNGRY
                or getattr(agent, 'prayer_failed', False)
                or self._dwarves_killed >= 5):
            return False
        cur = agent.current_level()
        if cur.dungeon_number != Level.DUNGEONS_OF_DOOM:
            return False
        from .global_logic import Milestone
        gl = getattr(agent, 'global_logic', None)
        if gl is not None and gl.milestone >= Milestone.SOLVE_SOKOBAN:
            return False
        if agent.hostile_near(5):
            return False
        inv_items = getattr(getattr(agent, 'inventory', None), 'items', None)
        has_mithril = False
        if inv_items is not None:
            for it in flatten_items(inv_items):
                if 'mithril-coat' in str(getattr(it, 'text', '') or '').lower():
                    has_mithril = True
                    break
        ac = int(bl.armor_class)
        return (not has_mithril and ac > -3) or ac > -1

    @Strategy.wrap
    def hunt_strategy(self):
        """The tour's Mines visit hunts too, and checks the piles a killed dwarf left (the dive does
        both from plan_step)."""
        # (2026-10-09) jf_config.DWARF_HUNT_PEACEFUL: overridable switch (B36: 4/88 disc48 fight deaths had prayer held
        # after a peaceful-dwarf kill)
        if self.diving or not DWARF_HUNT or not jf_config.DWARF_HUNT_PEACEFUL or \
                not (HUNT_IN_TOUR or self.pick_trip or self._grind_hunting()):
            yield False
        want_armor = self._needs_dwarf_armor()
        spot = self._local_tool_spot() if (self.carried_digging_tool() is None or want_armor) else None
        hunt = spot is None and self.should_hunt_dwarf()
        approach = spot is None and not hunt and self.should_approach_dwarf()
        if spot is None and not hunt and not approach:
            yield False
        yield True
        if spot is not None:
            self._visit_tool_spot(spot)
        elif hunt:
            self.hunt_dwarf()
        elif not self._approach_dwarf():
            if self.should_hunt_dwarf():   # the line to it is open now
                self.hunt_dwarf()
            else:
                self.agent.search()        # must act: a preempting strategy that doesn't loops

    def _local_tool_spot(self):
        agent = self.agent
        here = agent.current_level().key()
        dis = agent.bfs()
        spots = [(dis[p], p) for k, p in self.tool_spots
                 if k == here and (k, p) not in self._fetch_given_up and dis[p] != -1]
        return min(spots)[1] if spots else None

    def _visit_tool_spot(self, spot):
        agent = self.agent
        key = agent.current_level().key()
        if (agent.blstats.y, agent.blstats.x) != spot:
            tries = self._spot_visits.get((key, spot), 0) + 1
            self._spot_visits[(key, spot)] = tries
            if tries > 20:
                self._fetch_given_up.add((key, spot))
                return
            agent.go_to(*spot)
            return
        agent.inventory.pickup_and_drop_items().run()
        agent.log(f'DIVE checked the pile at {spot}: tool {self.carried_digging_tool()!r}')
        self._fetch_given_up.add((key, spot))
        self.tool_spots.discard((key, spot))

    def first_level_done(self):
        """The tour's Dlvl 1 grind ends at XL 8 (DT6A), or earlier for a tool run."""
        xl = self.agent.blstats.experience_level
        target_xl = min(int(jf_config.GRIND_END_XL), 7) if jf_config.P30_GRIND_XL7_EXIT_V1 else int(jf_config.GRIND_END_XL)
        # Controlled macro exploration during self-play data generation (0% when unset).
        mexp_raw = os.environ.get('JF_MACRO_EXPLORE_P', '')
        if mexp_raw:
            exp_xl = getattr(self, '_macro_exp_target_xl', None)
            if exp_xl is None:
                try:
                    mexp_p = float(mexp_raw)
                except ValueError:
                    mexp_p = 0.0
                rng_m = np.random.default_rng((os.getpid() * 2654435761) & 0xFFFFFFFF)
                if mexp_p > 0.0 and rng_m.random() < mexp_p:
                    exp_xl = int(rng_m.choice([6, 7, 8, 9], p=[0.25, 0.35, 0.25, 0.15]))
                else:
                    exp_xl = target_xl
                self._macro_exp_target_xl = exp_xl
                self.agent.log(f'MACRO_EXPLORE grind target_xl={exp_xl} (default={target_xl})')
            target_xl = exp_xl
        stagnant_xl7 = False
        if (jf_config.PRE_SOKO_SURVIVAL_V1 or jf_config.PRE_SOKO_STAG_LUCK_V1 or jf_config.PRE_SOKO_XL7_EXIT_V1 or jf_config.GRIND_STAGNANT_ALL_XL_V1) and xl == target_xl - 1 and target_xl >= 8:
            t = int(self.agent.blstats.time)
            since = getattr(self, '_grind_xl7_since', None)
            thresh = 2500 if jf_config.PRE_SOKO_XL7_EXIT_V1 else (3500 if jf_config.GRIND_STAGNANT_ALL_XL_V1 else (6500 if jf_config.PRE_SOKO_STAG_LUCK_V1 else 4000))
            if since is None:
                self._grind_xl7_since = t
            elif t - since >= thresh or (jf_config.PRE_SOKO_XL7_EXIT_V1 and t >= 8000) or (jf_config.GRIND_STAGNANT_ALL_XL_V1 and t >= 11000):
                stagnant_xl7 = True
        if ((jf_config.PRE_SOKO_RESCUE_V2 or jf_config.PF_PURE_RESCUE_V1)
                and os.environ.get("JF_SOKO_ROUTE") == "1"
                and getattr(self.agent, 'prayer_failed', False)):
            if not getattr(self, '_grind_exit_logged', False):
                self._grind_exit_logged = True
                self.agent.log(f'PRE_SOKO_RESCUE_V2 exiting BE_ON_FIRST_LEVEL -> FIND_SOKOBAN on prayer_failed (xl={xl}, t={int(self.agent.blstats.time)})')
            self._grind_exited = True
            return True
        if (jf_config.PRAYER_INTEGRITY_V1
                and os.environ.get("JF_SOKO_ROUTE") == "1"
                and getattr(self.agent, '_friday13_unluck', False)
                and xl >= 3
                and (self.agent.blstats.hunger_state >= Hunger.HUNGRY or int(self.agent.blstats.time) >= 1500)):
            if not getattr(self, '_grind_exit_logged', False):
                self._grind_exit_logged = True
                self.agent.log(f'PRAYER_INTEGRITY_V1 exiting BE_ON_FIRST_LEVEL -> FIND_SOKOBAN on Friday 13th (xl={xl}, t={int(self.agent.blstats.time)})')
            self._grind_exited = True
            return True
        stagnant_low = False
        if jf_config.PRE_SOKO_STAG_LUCK_V1 and 5 <= xl <= target_xl - 2 and int(self.agent.blstats.time) >= 11000:
            stagnant_low = True
        if jf_config.PRE_SOKO_RESCUE_V2 and 4 <= xl <= target_xl - 2 and int(self.agent.blstats.time) >= 13000:
            stagnant_low = True
        gates_ok = self.fed_for_dive() and self.prayer_ready_for_dive() and self.hp_ready_for_dive()
        smart_gear_exit = False
        if jf_config.PRE_SOKO_UNBLOCK_V1 and gates_ok:
            if xl == target_xl - 1 and int(self.agent.blstats.armor_class) <= 2:
                from .item import flatten_items
                from . import objects as O_
                has_excal = any(
                    i.is_unambiguous() and i.object == O_.from_name('long sword') and i.dmg_bonus is not None
                    for i in flatten_items(self.agent.inventory.items)
                )
                if has_excal:
                    smart_gear_exit = True
                    if not getattr(self, '_smart_exit_logged', False):
                        self._smart_exit_logged = True
                        self.agent.log(f'PRE_SOKO_UNBLOCK_V1 exiting grind early at XL {xl} with Excalibur & AC {int(self.agent.blstats.armor_class)}')
        if jf_config.P33_NHSIM_GRIND_READY_V1 and gates_ok and xl == target_xl - 1 and target_xl >= 8:
            from .combat.nhsim.macro_supervisor import nhsim_ready_to_exit_grind
            if nhsim_ready_to_exit_grind(self.agent):
                smart_gear_exit = True
                self._nhsim_grind_ready = True
                if not getattr(self, '_nhsim_ready_logged', False):
                    self._nhsim_ready_logged = True
                    self.agent.log(f'NHSIM_GRIND_READY exiting grind at XL {xl} t={int(self.agent.blstats.time)} AC={int(self.agent.blstats.armor_class)}')
        # Optional counterfactual Macro Value Ensemble for XL 6..9 grind-exit timing.
        macro_exit = False
        macro_hold = False
        if (jf_config.MACRO_VALUE_ENSEMBLE_V1 and jf_config.MACRO_VALUE_ENSEMBLE_PATH
                and gates_ok and 6 <= xl <= 9):
            mcache_k = (xl, int(self.agent.blstats.time) // 50)
            mcache = getattr(self, '_macro_eval_cache', None)
            if mcache is not None and mcache[0] == mcache_k:
                macro_exit, macro_hold = mcache[1]
            else:
                from .macro_value import extract_macro_features, get_cached_macro_model
                mmodel = get_cached_macro_model(jf_config.MACRO_VALUE_ENSEMBLE_PATH)
                if mmodel is not None:
                    s_adv = extract_macro_features(self.agent, action_advance_soko=1.0)
                    s_stay = extract_macro_features(self.agent, action_advance_soko=0.0)
                    dv = mmodel.counterfactual_delta(s_adv, s_stay)
                    heur = 0.08 * (xl - target_xl)
                    score = heur + float(jf_config.MACRO_VALUE_ENSEMBLE_SCALE) * dv
                    if score >= 0.0:
                        macro_exit = True
                    elif xl == target_xl and score < -0.05:
                        macro_hold = True
                self._macro_eval_cache = (mcache_k, (macro_exit, macro_hold))
        # DIVE_FED / DIVE_PRAYER_GAP hold the grind (the milestone would otherwise move on to the Mines tour)
        ready = (
            (macro_exit or smart_gear_exit or (not macro_hold and (xl >= target_xl or stagnant_xl7 or stagnant_low or (TOOL_RUN_XL is not None and xl >= TOOL_RUN_XL))))
            and gates_ok
        )
        if ready:
            self._grind_exited = True
        # Log macro decision snapshot at grind-exit boundary when tactical logger is active.
        tlog = getattr(self.agent, '_tactical_logger', None)
        if tlog is not None and gates_ok and 6 <= xl <= 9:
            mdec_key = (xl, int(ready))
            if getattr(self, '_macro_dec_logged', None) != mdec_key:
                self._macro_dec_logged = mdec_key
                tlog.record_macro_snapshot(self.agent, action_advance_soko=(1.0 if ready else 0.0), kind=(2 if ready else 1))
        if ready and not getattr(self, '_grind_exit_logged', False):
            self._grind_exit_logged = True
            if stagnant_xl7:
                note = f' (stagnant {int(self.agent.blstats.time) - self._grind_xl7_since}t at XL {xl})'
            elif stagnant_low:
                note = f' (stagnant t={int(self.agent.blstats.time)} at XL {xl})'
            else:
                note = ''
            self.agent.log(f'TOUR grind exit ready: XL {xl}, target {jf_config.GRIND_END_XL}{note}; food/prayer/HP gates passed')
        return ready

    def hp_ready_for_dive(self):
        """DIVE_START_HP: at least that fraction of max HP, or DIVE_START_HP_WAIT turns spent waiting. Logs the wait."""
        if not DIVE_START_HP:
            return True
        bl = self.agent.blstats
        if bl.hitpoints >= DIVE_START_HP * bl.max_hitpoints:
            if self._hp_wait_start is not None:
                self.agent.log(f'DIVE_START_HP waited {bl.time - self._hp_wait_start} turns '
                               f'(hp {bl.hitpoints}/{bl.max_hitpoints})')
                self._hp_wait_start = None
            return True
        if self._hp_wait_start is None:
            self._hp_wait_start = bl.time
            self.agent.log(f'DIVE_START_HP waiting: hp {bl.hitpoints}/{bl.max_hitpoints}')
        # past the cap the wait stays over (both callers, first_level_done and should_dive, see the same answer)
        if bl.time - self._hp_wait_start > DIVE_START_HP_WAIT:
            if not self._hp_wait_over:
                self._hp_wait_over = True
                self.agent.log(f'DIVE_START_HP gave up waiting after {bl.time - self._hp_wait_start} turns')
            return True
        return False

    def prayer_ready_for_dive(self):
        """DIVE_PRAYER_GAP: at least that many turns since the last prayer (see the flag). Logs the wait."""
        if not DIVE_PRAYER_GAP:
            return True
        if DIVE_PRAYER_TOOL_ONLY and self.digging_tool() is None:
            return True
        agent = self.agent
        bl = agent.blstats
        last = agent.last_prayer_turn
        gap = None if last is None else bl.time - last
        ready = gap is None or gap >= DIVE_PRAYER_GAP or agent.prayer_failed
        if ready and DIVE_PRAYER_FOOD and not agent.prayer_failed:
            ready = bl.hunger_state < Hunger.HUNGRY or agent.carried_food_nutrition() >= DIVE_PRAYER_FOOD_MIN
        if not ready and self._prayer_wait_start is None:
            self._prayer_wait_start = bl.time
            agent.log(f'DIVE_PRAYER_GAP waiting: {gap} turns since the last prayer, hunger {bl.hunger_state}, '
                      f'food {agent.carried_food_nutrition()}')
        if not ready and bl.time - self._prayer_wait_start > DIVE_PRAYER_MAX_WAIT:
            agent.log(f'DIVE_PRAYER_GAP gave up waiting after {bl.time - self._prayer_wait_start} turns')
            ready = True
        if ready and self._prayer_wait_start is not None:
            agent.log(f'DIVE_PRAYER_GAP waited {bl.time - self._prayer_wait_start} turns (gap {gap}, '
                      f'hunger {bl.hunger_state})')
            self._prayer_wait_start = None
        return ready

    def fed_for_dive(self):
        """jf_config.DIVE_FED: the grind ends fed -- Not Hungry within DIVE_FED_GAP turns of the last hunger prayer
        (>= ~400 nutrition left), or >= DIVE_FED_FOOD nutrition of food carried; otherwise it goes on on Dlvl 1
        until the next hunger prayer (at most DIVE_FED_MAX_WAIT turns). Most base dives started 300-1000 turns
        after the last prayer with no food: Weak/Fainting came 100-700 turns in, on Dlvl 10-26 (4 of 48 tool
        dives died fainted), or during the dwarf kill's prayer hold (jf16 s13: fainting at Dlvl 9, dead)."""
        if not jf_config.DIVE_FED:
            return True
        agent = self.agent
        bl = agent.blstats
        if self._fed_wait_start is None:
            self._fed_wait_start = bl.time
        if bl.time - self._fed_wait_start > jf_config.DIVE_FED_MAX_WAIT or agent.prayer_failed:
            return True
        if agent.carried_food_nutrition() >= jf_config.DIVE_FED_FOOD:
            return True
        fed = bl.hunger_state == Hunger.SATIATED or \
            (bl.hunger_state == Hunger.NOT_HUNGRY and agent.last_prayer_turn is not None and
             bl.time - agent.last_prayer_turn <= jf_config.DIVE_FED_GAP)
        if not fed and not self._fed_wait_logged:
            self._fed_wait_logged = True
            agent.log(f'DIVE_FED waiting: hunger={bl.hunger_state} gap={None if agent.last_prayer_turn is None else bl.time - agent.last_prayer_turn} '
                      f'food={agent.carried_food_nutrition()}')
        return fed

    def _min_xl(self, default):
        return default if TOOL_RUN_XL is None else min(default, TOOL_RUN_XL)

    @Strategy.wrap
    def ditch_pet_strategy(self):
        agent = self.agent
        from .global_logic import Milestone
        if not DITCH_PET or self._ditch_state == 3 or self.diving or \
                agent.global_logic.milestone != Milestone.BE_ON_FIRST_LEVEL:
            yield False
        bl = agent.blstats
        level = agent.current_level()
        first = (Level.DUNGEONS_OF_DOOM, 1)
        if self._ditch_state == 0:
            if level.key() != first or not agent.has_pet or bl.time < DITCH_PET_AFTER or \
                    agent.get_visible_monsters() or bl.hitpoints < 0.8 * bl.max_hitpoints:
                yield False
            dis = agent.bfs()
            if not any(dis[p] != -1 for p in self._stairs_down(level)):
                yield False
            agent.log('DITCH pet: taking it down to Dlvl 2')
            self._ditch_state = 1
            self._ditch_started = bl.time
        if bl.time - self._ditch_started > DITCH_PET_BUDGET:
            agent.log(f'DITCH pet: out of time (state {self._ditch_state})')
            self._ditch_state = 3
            yield False
        yield True
        pos = (bl.y, bl.x)
        pet_adjacent = any(utils.adjacent(pos, (int(y), int(x)))
                           for y, x in zip(*utils.isin(agent.glyphs, G.PETS).nonzero()))
        key = level.key()
        if self._ditch_state == 1:
            if key == (Level.DUNGEONS_OF_DOOM, 2):
                self._ditch_state = 2
                return
            if key != first:
                self._ditch_state = 3
                return
            dis = agent.bfs()
            downs = [p for p in self._stairs_down(level) if dis[p] != -1]
            if not downs:
                self._ditch_state = 3
                return
            y, x = min(downs, key=lambda p: dis[p])
            if pos != (y, x):
                agent.go_to(y, x)
            elif pet_adjacent:
                agent.move('>')
            else:
                agent.search()   # wait for the pet to come close enough to follow
            return
        # state 2: on Dlvl 2 with the pet; climb back when it is not adjacent
        if key == first:
            visible_pet = bool(utils.isin(agent.glyphs, G.PETS).any())
            agent.log(f'DITCH pet: back on Dlvl 1, visible_pet={visible_pet}, '
                      f'recent_pet={agent.has_pet}; abandonment UNKNOWN')
            self._ditch_state = 3
            return
        # Actual public stair use binds both endpoints even when the hero or pet
        # hides the return stair glyph. NetHack3.6.7 dog.c:590-619 determines
        # whether a nearby pet follows; recent sighting is not a return receipt.
        ups = list(dict.fromkeys(
            [p for p, destination in level.stair_destination.items()
             if destination[0] == first] +
            list(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))))
        if not ups:
            agent.log('DITCH pet: stopped without a public return stair')
            self._ditch_state = 3
            return
        y, x = ups[0]
        if pos != (y, x):
            if agent.bfs()[y, x] == -1:
                # A pet on the remembered stair can temporarily block its path.
                # Keep the bounded task alive instead of asserting in go_to.
                agent.search()
            else:
                agent.go_to(y, x)
        elif not pet_adjacent:
            agent.move('<')
        else:
            agent.search()   # let it wander off

    def should_hunt_dwarf(self):
        if os.environ.get("JF_NO_DIG") == "1" and os.environ.get("JF_NODIG_NO_HUNT") == "1":
            return False   # (ours) no digging -> no pick-axe hunts/camps/tool quests
        return self._hunt_allowed() and bool(self._hunt_targets())

    def should_approach_dwarf(self):
        if not APPROACH_DWARVES or not self._hunt_allowed():
            return False
        key = self.agent.current_level().key()
        start, n = self._approach_count.get(key, (0, 0))
        # APPROACH_STEPS moves per APPROACH_WINDOW turns: a grind level is home for thousands of turns
        # (eg-glh public: a Dlvl-2 digger seen in rock 15+ times over 700 turns, never attacked, once a flat
        # per-level budget ran out)
        if n >= APPROACH_STEPS and self.agent.blstats.time - start < APPROACH_WINDOW:
            return False
        return bool(self._unreachable_dwarves())

    def _unreachable_dwarves(self):
        """Peaceful dwarves in view with no reachable neighbour square (a digger inside its tunnel), diggers
        first, then the nearest."""
        agent = self.agent
        if agent.character.prop.blind or agent.character.prop.hallu:
            return []
        mask = agent.monster_tracker.peaceful_monster_mask & utils.isin(agent.glyphs, self._dwarf_glyphs())
        if not mask.any():
            return []
        dis = agent.bfs()
        out = [(int(y), int(x)) for y, x in zip(*mask.nonzero()) if self._neighbour_distance(dis, y, x) is None]
        if not out:
            return out
        if ALIGN_BUDGET and not self._may_kill_dwarf(witnesses=max(int(mask.sum()) - 1, 0)):
            return []
        key = agent.current_level().key()
        y0, x0 = agent.blstats.y, agent.blstats.x
        return sorted(out, key=lambda p: (not self._is_digger(key, p), max(abs(p[0] - y0), abs(p[1] - x0))))

    def _lure(self, ty, tx):
        """LURE_DWARVES: a peaceful dwarf we see along a straight line (8 directions) within LURE_RANGE but can't
        reach, a digger in its tunnel above all: throw a missile at it. hmon wakes and angers it before any damage
        (uhitm.c hmon_hitmon, also for thrown objects), and a hostile dwarf digs its own way to us; fight2 finishes
        it next to us and DWARF_PILES checks its pile. The same alignment cost as a melee kill, no Luck.
        base3arm-jf14 s2 saw diggers 41 times on the dive's first levels and never got to attack one."""
        agent = self.agent
        y0, x0 = agent.blstats.y, agent.blstats.x
        dy, dx = ty - y0, tx - x0
        n = max(abs(dy), abs(dx))
        if n < 2 or n > LURE_RANGE or not (dy == 0 or dx == 0 or abs(dy) == abs(dx)):
            return False
        if agent.character.prop.polymorph or agent.character.prop.blind or agent.character.prop.hallu:
            return False
        # every peaceful humanoid that sees the hit turns hostile (mon.c setmangry): gnome lords shoot crossbows
        # (F020); only lure a dwarf with no other peaceful in view
        if int(agent.monster_tracker.peaceful_monster_mask.sum()) > 1:
            return False
        sy, sx = int(np.sign(dy)), int(np.sign(dx))
        for i in range(1, n):
            p = (y0 + sy * i, x0 + sx * i)
            if agent.monster_tracker.monster_mask[p] or agent.glyphs[p] in G.BOULDER or \
                    agent.glyphs[p] in G.PETS:
                return False   # the missile would hit something else first
        ammo = self._lure_ammo()
        if ammo is None:
            return False
        dir = agent.calc_direction(y0, x0, ty, tx, allow_nonunit_distance=True)
        agent.log(f'LURE throwing {ammo.text!r} at the peaceful dwarf at {(ty, tx)} '
                  f'(digger={self._is_digger(agent.current_level().key(), (ty, tx))}, align~{self._align_est})')
        self._hunting = True
        agent.fire(ammo, dir)
        agent.monster_tracker.on_panic()
        return True

    def _lure_ammo(self):
        """Something to throw by hand: a thrown weapon (daggers, darts...), else a spare weapon or a gem/glass --
        any object that hits angers it (hmon), and the smoke games had thrown their daggers away by the dive.
        Never the wielded or best melee weapon, anything worn or quivered in a launcher, nor a gray stone (a
        cursed loadstone can't leave the hand)."""
        inv = self.agent.inventory
        launcher, ammo = inv.get_best_ranged_set(throwing=True)
        if ammo is not None and launcher is None:
            return ammo
        best = inv.get_best_melee_weapon()
        main = inv.items.main_hand
        spare = []
        for item in flatten_items(inv.items):
            if item is best or item is main or item.equipped or item.shop_status == Item.UNPAID:
                continue
            if item.status == Item.CURSED:
                continue
            names = {getattr(o, 'name', '') for o in item.objs}
            if item.category == nh.WEAPON_CLASS and not item.is_launcher() and item.unit_weight() <= 60:
                spare.append((0, item.unit_weight(), item))
            elif item.category == nh.GEM_CLASS and not any('gray stone' in n or n in ('loadstone', 'luckstone',
                                                                                     'touchstone', 'flint')
                                                            for n in names):
                spare.append((1, item.unit_weight(), item))
        return min(spare, key=lambda t: t[:2])[2] if spare else None

    def _open_line_to(self, ty, tx):
        """A displayed dwarf is not evidence that intervening rock is floor.

        display.h:30-42,93-105 permits sensed monsters through opaque terrain.
        Even a straight screen alignment is not an observed, walkable tunnel.
        Keep terrain owned by the public map reader; the ordinary approach can
        use already reachable squares without manufacturing a corridor.
        """
        agent = self.agent
        key = (agent.current_level().key(), int(ty), int(tx))
        if getattr(self, '_unproven_dwarf_line_logged', None) != key:
            self._unproven_dwarf_line_logged = key
            agent.log(f'APPROACH preserves observed terrain toward dwarf at {(ty, tx)}; '
                      'monster visibility does not establish a corridor')
        return False

    def _approach_dwarf(self):
        """One move toward a peaceful dwarf we can't reach yet; False if nothing was done."""
        agent = self.agent
        key = agent.current_level().key()
        targets = self._unreachable_dwarves()
        if not targets:
            return False
        ty, tx = targets[0]
        start, n = self._approach_count.get(key, (0, 0))
        t = agent.blstats.time
        self._approach_count[key] = (start, n + 1) if t - start < APPROACH_WINDOW else (t, 1)
        if LURE_DWARVES and self._lure(ty, tx):
            return True
        if self._open_line_to(ty, tx):
            return False   # no move: the caller hunts it now
        dis = agent.bfs()
        ys, xs = np.nonzero(dis >= 0)
        if len(ys) == 0:
            return False
        cheb = np.maximum(np.abs(ys - ty), np.abs(xs - tx))
        inline = (ys == ty) | (xs == tx) | (np.abs(ys - ty) == np.abs(xs - tx))
        lure = LURE_DWARVES and self._lure_ammo() is not None
        if lure:
            # a throwing position first (in line, 2..LURE_RANGE away), the nearest one; else as below
            spot = inline & (cheb >= 2) & (cheb <= LURE_RANGE)
            order = np.lexsort((dis[ys, xs], cheb, ~spot))
        else:
            # closest to it, a square in line with it (to see down its tunnel) breaking ties, then the nearest
            order = np.lexsort((dis[ys, xs], ~inline, cheb))
        i = order[0]
        y0, x0 = agent.blstats.y, agent.blstats.x
        throw_spot = lure and bool(spot[i])
        if (ys[i], xs[i]) == (y0, x0) or (cheb[i] > max(abs(ty - y0), abs(tx - x0)) and not throw_spot):
            return False
        agent.log(f'APPROACH dwarf at {(ty, tx)} via {(int(ys[i]), int(xs[i]))}')
        agent.go_to(int(ys[i]), int(xs[i]), max_steps=3)
        return True

    def _hunt_fit(self):
        """The health gate for hunting and searching dwarves (the one place for phase exceptions, e.g. a rescue)."""
        bl = self.agent.blstats
        if jf_config.PRE_SOKO_SURVIVAL_V1 and not self.diving:
            # NetHack 3.6.7 mon.c:2473-2474: killing a peaceful monster has a 50% chance of
            # change_luck(-1), which angers Tyr on #pray until the next moves % 600 == 0 timeout.
            # Never hunt a peaceful dwarf when already Hungry or low on nutrition.
            est = self.agent.nutrition() if hasattr(self.agent, 'nutrition') else None
            if bl.hunger_state >= Hunger.HUNGRY or (est is not None and est < 300):
                return False
        return bl.hitpoints >= 0.7 * bl.max_hitpoints and bl.hunger_state < Hunger.WEAK

    def _tool_blocked(self):
        """A digging tool is carried but can't be used: the wielded weapon is cursed (welded). Another dwarf's pick
        would be just as unusable (early-game eg-glh public/6: an Excalibur dip cursed the long sword, and the hunt
        killed two more dwarves for nothing)."""
        inv = self.agent.inventory.items
        tool = self.best_digging_tool(inv)
        main = inv.main_hand
        return tool is not None and main is not None and main is not tool and main.status == Item.CURSED

    def _hunt_allowed(self):
        """Everything but a target: the phase, the level, health, the kill budget."""
        agent = self.agent
        if not DWARF_HUNT or not self._may_kill_dwarf():
            return False
        if (DWARF_PILES or ALIGN_BUDGET) and self._tool_blocked():
            return False
        grind = self._grind_hunting()
        if not self.diving and not self.pick_trip and not grind and \
                (not HUNT_IN_TOUR or agent.blstats.experience_level < self._min_xl(HUNT_MIN_XL)):
            return False
        want_armor = self._needs_dwarf_armor()
        if (self.carried_digging_tool() is not None and not want_armor) or self._fetch is not None:
            return False
        level = agent.current_level()
        # dwarves wander the main dungeon too; never in Minetown (the Watch defends peacefuls)
        if level.dungeon_number not in (Level.GNOMISH_MINES, Level.DUNGEONS_OF_DOOM) or \
                not self._hunt_level_ok(level):
            return False
        if level.dungeon_number == Level.DUNGEONS_OF_DOOM and not self.diving and not grind:
            return False
        bl = agent.blstats
        if not self._hunt_fit():
            return False
        started = self._hunt_started.setdefault(level.key(), bl.time)
        # the grind meets dwarves over thousands of turns, and a tour-mode pick trip explores a Mines level for
        # 1000-1500 turns (the clock starts at the first check on the level): no per-level hunt budget there.
        # Nor in the Mines for hunt-v2 (the search budget decides how long we stay): a hunt-v2 replay of jf27/14
        # saw four digging dwarves on Mines 2 after the 400 turns and attacked none.
        v2 = DWARF_PILES or DIGGER_FIRST or ALIGN_BUDGET
        if bl.time - started > DWARF_HUNT_TURNS and not grind and not (self.pick_trip and v2) and \
                not (v2 and level.dungeon_number == Level.GNOMISH_MINES):
            return False
        return True

    def _hunt_targets(self):
        """Peaceful dwarves worth attacking now: diggers only in a GRIND_HUNT_DIGGERS_ONLY grind, and (ALIGN_BUDGET)
        only while the budget also covers the other peaceful dwarves in view, which turn hostile at the attack."""
        targets = self._peaceful_dwarves()
        if not targets:
            return targets
        key = self.agent.current_level().key()
        if self._grind_hunting() and GRIND_HUNT_DIGGERS_ONLY:
            targets = [t for t in targets if self._is_digger(key, (t[1], t[2]))]
        if jf_config.DWARF_GEAR_HUNT_V1 and self.carried_digging_tool() is not None and self._needs_dwarf_armor():
            # makemon.c:367-387: regular dwarf (LVL 2, -12 align) has identical armor probabilities
            # to dwarf lord/king (-15/-18 align); never hunt dwarf kings for armor, and require
            # XL>=7 + Excalibur for dwarf lords.
            _g_dw = MON.from_name('dwarf')
            _g_dl = MON.from_name('dwarf lord')
            _bl_t = self.agent.blstats
            _inv_t = getattr(getattr(self.agent, 'inventory', None), 'items', None)
            _has_ex_t = _inv_t is not None and any(
                'Excalibur' in str(getattr(i, 'text', '') or '') for i in flatten_items(_inv_t)
            )
            _ok_g = {_g_dw} | ({_g_dl} if (_bl_t.experience_level >= 7 and _has_ex_t) else set())
            targets = [t for t in targets if int(self.agent.glyphs[t[1], t[2]]) in _ok_g]
        if ALIGN_BUDGET and targets:
            glyphs = self._dwarf_glyphs()
            n_peaceful = int((self.agent.monster_tracker.peaceful_monster_mask &
                              utils.isin(self.agent.glyphs, glyphs)).sum())
            if not self._may_kill_dwarf(witnesses=max(n_peaceful - 1, 0)):
                return []
        return targets

    def should_search_dwarves(self):
        if os.environ.get("JF_NO_DIG") == "1" and os.environ.get("JF_NODIG_NO_HUNT") == "1":
            return False   # (ours) no digging -> no pick-axe hunts/camps/tool quests
        agent = self.agent
        if not DWARF_HUNT or not self.diving or not self._may_kill_dwarf():
            return False
        if self.carried_digging_tool() is not None or self._fetch is not None:
            return False
        level = agent.current_level()
        if level.dungeon_number != Level.GNOMISH_MINES or level.key() == agent.global_logic.minetown_level or \
                (MINETOWN_GUARD and level.key() in self._town_levels):
            return False
        bl = agent.blstats
        if not self._hunt_fit():
            return False
        started = self._search_started.setdefault(level.key(), bl.time)
        budget = DWARF_SEARCH_TURNS
        key = level.key()
        if DIGGER_FIRST and key in self._crash_turn:
            budget += CRASH_SEARCH_BONUS   # a dwarf with a pick digs somewhere on this level
            # ...and while it keeps digging (heard or seen lately), stay on, up to CRASH_SEARCH_MAX
            marks = self._diggers.get(key, {})
            last = max([self._crash_turn[key]] + list(marks.values()))
            if bl.time - last <= 150:
                budget = max(budget, min(bl.time - started + 1, CRASH_SEARCH_MAX))
        return bl.time - started <= budget

    _BLOCKER_NAMES = frozenset(('gnome', 'gnome lord', 'gnomish wizard', 'gnome king'))

    def _clear_blocker(self):
        """MINES_UNSTUCK, Mines only (not Minetown): boxed in by peaceful gnomes for 30+ turns (the BFS takes
        peacefuls for walls; a Valkyrie is stealthy, so monmove.c disturb() never wakes sleeping ones): attack
        an adjacent one. A gnome's malign is 0 for us: -1 alignment for the anger (and each witness), nothing
        for the kill. base2-public s8 stood 4000+ turns on Mines 1 ringed by gnomes in a narrow passage."""
        agent = self.agent
        level = agent.current_level()
        if level.dungeon_number != Level.GNOMISH_MINES or not self._hunt_level_ok(level) or \
                agent.character.prop.hallu or agent.character.prop.blind:
            self._boxed_since = None
            return False
        dis = agent.bfs()
        if int((dis != -1).sum()) >= 40:
            self._boxed_since = None
            return False
        t = agent.blstats.time
        if self._boxed_since is None or self._boxed_since[0] != level.key():
            self._boxed_since = (level.key(), t)
            return False
        if t - self._boxed_since[1] < 30:
            return False
        y0, x0 = agent.blstats.y, agent.blstats.x
        for y, x in agent.neighbors(y0, x0, shuffle=False):
            if not agent.monster_tracker.peaceful_monster_mask[y, x] or not MON.is_monster(agent.glyphs[y, x]):
                continue
            name = MON.permonst(agent.glyphs[y, x]).mname
            if name not in self._BLOCKER_NAMES:
                continue
            if y != y0 and x != x0 and (level.intact_doors[y0, x0] or level.intact_doors[y, x]):
                continue
            agent.log(f'BLOCKER boxed in {t - self._boxed_since[1]} turns: attacking the peaceful {name} at {(y, x)}')
            self._boxed_since = (level.key(), t)
            with agent.atom_operation():
                agent.step(A.Command.FIGHT)
                agent.direction(agent.calc_direction(y0, x0, y, x))
            agent.monster_tracker.on_panic()
            return True
        return False

    def should_search_home_digger(self):
        if os.environ.get("JF_NO_DIG") == "1" and os.environ.get("JF_NODIG_NO_HUNT") == "1":
            return False   # (ours) no digging -> no pick-axe hunts/camps/tool quests
        agent = self.agent
        if not HOME_DIGGER_TURNS or not self.diving or self.rescue or self.carried_digging_tool() is not None:
            return False
        level = agent.current_level()
        if level.dungeon_number != Level.DUNGEONS_OF_DOOM or not self._may_kill_dwarf():
            return False
        key = level.key()
        t = agent.blstats.time
        seen = [self._crash_turn.get(key, -10 ** 9)] + list(self._diggers.get(key, {}).values())
        if t - max(seen) > HOME_DIGGER_WINDOW:
            return False
        started = self._home_search.setdefault(key, t)
        if started == t:
            agent.log(f'HOME digger heard/seen here {t - max(seen)} turns ago: searching {key} for it first')
        bl = agent.blstats
        return t - started < HOME_DIGGER_TURNS and bl.hitpoints >= 0.7 * bl.max_hitpoints and \
            bl.hunger_state < Hunger.WEAK

    def search_home_digger(self):
        agent = self.agent
        key = agent.current_level().key()
        started = self._home_search[key]
        stop = lambda: bool(self._hunt_targets()) or (APPROACH_DWARVES and bool(self._unreachable_dwarves())) or \
            self.carried_digging_tool() is not None or self._fetch_scan_turn < 0 or \
            agent.blstats.time - started >= HOME_DIGGER_TURNS
        self._task('home level: search for its digger')
        if self.exploration(0).until(agent, stop).run(return_condition=True):
            return
        self._task('home level: patrol for its digger')
        if not agent.exploration.patrol().until(agent, stop).run(return_condition=True):
            agent.search(5)

    _VI_KEYS = {'y': (-1, -1), 'k': (-1, 0), 'u': (-1, 1), 'h': (0, -1), 'l': (0, 1), 'b': (1, -1), 'j': (1, 0),
                'n': (1, 1)}

    def _dig_out(self):
        """RETURN_FIX, dive only: boxed in (the BFS reaches fewer than DIG_OUT_REACH squares for DIG_OUT_TURNS turns)
        with a usable digging tool: dig sideways toward the nearest known square outside the pocket. base3-jf16 s14
        picked up a pick-axe in a Mines-3 pocket and sat there ~3000 turns (reachable=2): the pick's 100 weight put
        the pack over 600, and NetHack refuses a diagonal squeeze with more. Never in Minetown (digging walls there
        brings the Watch), never a shop wall; a wall 'too hard to dig' is not tried again."""
        agent = self.agent
        if not self.diving or agent.blstats.time < self._dig_out_block:
            return False
        level = agent.current_level()
        key = level.key()
        if level.dungeon_number not in (Level.GNOMISH_MINES, Level.DUNGEONS_OF_DOOM) or \
                key == agent.global_logic.minetown_level or key in self._town_levels:
            return False
        dis = agent.bfs()
        reach = dis != -1
        n = int(reach.sum())
        t = agent.blstats.time
        if n >= DIG_OUT_REACH:
            self._boxed_dig = None
            return False
        tool = self.digging_tool()
        if tool is None or agent.character.prop.polymorph:
            return False
        if self._boxed_dig is None or self._boxed_dig[0] != key:
            self._boxed_dig = (key, t)
            return False
        if t - self._boxed_dig[1] < DIG_OUT_TURNS:
            return False
        y0, x0 = agent.blstats.y, agent.blstats.x
        outside = level.walkable & ~reach & ~level.shop & ~level.shop_interior
        if outside.any():
            ys, xs = outside.nonzero()
            i = int(np.argmin(np.maximum(np.abs(ys - y0), np.abs(xs - x0))))
            ty, tx = int(ys[i]), int(xs[i])
        else:
            ty, tx = C.SIZE_Y // 2, C.SIZE_X // 2
        # dig from the square of the pocket nearest the target
        ry, rx = reach.nonzero()
        j = int(np.argmin(np.maximum(np.abs(ry - ty), np.abs(rx - tx)) * 100 + dis[ry, rx]))
        sy, sx = int(ry[j]), int(rx[j])
        if (sy, sx) != (y0, x0) and max(abs(sy - ty), abs(sx - tx)) < max(abs(y0 - ty), abs(x0 - tx)):
            agent.go_to(sy, sx)
            return True
        with agent.atom_operation():
            tool = agent.inventory.move_to_inventory(tool)
            agent.step(A.Command.APPLY)
            agent.type_text(agent.inventory.items.get_letter(tool))
            msg = agent.single_message
            m = re.search(r'In what direction do you want to dig\? \[([^\]]*)\]', msg)
            best = None
            for c in (m.group(1) if m else ''):
                if c not in self._VI_KEYS:
                    continue
                dy, dx = self._VI_KEYS[c]
                py, px = y0 + dy, x0 + dx
                if not (0 <= py < C.SIZE_Y and 0 <= px < C.SIZE_X) or (key, (py, px)) in self._dig_out_bad or \
                        level.shop[py, px] or level.shop_interior[py, px]:
                    continue
                score = max(abs(ty - py), abs(tx - px))
                if best is None or score < best[0]:
                    best = (score, py, px)
            if best is None:
                if msg.startswith('In what direction'):
                    agent.step(A.Command.ESC)
                agent.log(f'DIG OUT boxed ({n} squares) but no way to dig: {msg!r}')
                self._dig_out_block = t + 200
                return True
            _, py, px = best
            agent.direction(py, px)
        msg = agent.message
        if 'too hard to' in msg:
            self._dig_out_bad.add((key, (py, px)))
        agent.log(f'DIG OUT boxed ({n} squares reachable) toward {(ty, tx)}: dug at {(py, px)}: {msg[:90]!r}')
        agent.last_bfs_step = -1
        return True

    def should_camp(self):
        if os.environ.get("JF_NO_DIG") == "1" and os.environ.get("JF_NODIG_NO_HUNT") == "1":
            return False   # (ours) no digging -> no pick-axe hunts/camps/tool quests
        agent = self.agent
        if not MINES_CAMP or self._camp_over or not self.diving or self.rescue or self._tool_blocked():
            return False
        if self.carried_digging_tool() is not None or agent.prayer_failed:
            return False
        if agent.current_level().dungeon_number != Level.GNOMISH_MINES:
            return False
        t = agent.blstats.time
        if self._camp_start is None:
            self._camp_start = t
            agent.log(f'CAMP: the tool-less dive stays in the Mines (levels 1-{MINES_CAMP_MAX_LEVEL}, '
                      f'{MINES_CAMP_TURNS} turns)')
        if t - self._camp_start > MINES_CAMP_TURNS:
            self._camp_over = True
            agent.log('CAMP: budget spent, on down the Mines')
            return False
        return True

    def _camp_stairs(self, level, direction):
        if direction == '>':
            return self._stairs_down(level)
        return list(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))

    def camp_step(self):
        """MINES_CAMP: search this camp level for dwarves (hunts, approaches and piles come first in plan_step),
        then move on to the next level of the sweep."""
        agent = self.agent
        level = agent.current_level()
        key = level.key()
        t = agent.blstats.time
        if self._camp_visit is None or self._camp_visit[0] != key:
            self._camp_visit = (key, t)
            if CAMP_FIX:
                # a fresh visit: the timers for leaving this level start over (a stale one from an earlier visit
                # turned the sweep around at once: base3-public s13 ping-ponged Mines 2 <-> 3 every turn)
                for d in ('<', '>'):
                    self._camp_moves.pop((key, d), None)
        started = self._camp_visit[1]
        budget = CAMP_VISIT_TURNS
        if key in self._crash_turn and t - self._crash_turn[key] < 2000:
            budget += CRASH_SEARCH_BONUS   # a digger was heard here lately
        ok = self._hunt_level_ok(level) and level.level_number <= MINES_CAMP_MAX_LEVEL
        bl = agent.blstats
        if ok and t - started < budget and bl.hitpoints >= 0.5 * bl.max_hitpoints:
            stop = lambda: bool(self._hunt_targets()) or (APPROACH_DWARVES and bool(self._unreachable_dwarves())) or \
                self.carried_digging_tool() is not None or self._fetch_scan_turn < 0 or agent.blstats.time - started >= budget
            # the unexplored parts first; an explored level is patrolled (wandering dwarves come into view; the
            # exploration's wall searching would stand still)
            self._task('camp: search for dwarves')
            if self.exploration(0).until(agent, stop).run(return_condition=True):
                return
            self._task('camp: patrol')
            if not agent.exploration.patrol().until(agent, stop).run(return_condition=True):
                agent.search(5)
            return
        # the next level of the sweep: down to MINES_CAMP_MAX_LEVEL, then back up to Mines 1, and so on
        n = level.level_number
        below = (Level.GNOMISH_MINES, n + 1)
        town_below = agent.global_logic.minetown_level == below or below in self._town_levels
        if n >= MINES_CAMP_MAX_LEVEL or (town_below and n + 1 >= MINES_CAMP_MAX_LEVEL):
            self._camp_dir = -1   # (no point walking into a Minetown that ends the sweep)
        elif n <= 1:
            self._camp_dir = 1
        direction = '>' if self._camp_dir > 0 else '<'
        k = (key, direction)
        self._camp_moves.setdefault(k, t)
        if t - self._camp_moves[k] > CAMP_STAIRS_TURNS:
            # that way is cut off (a '>' we can't find or reach): turn around
            self._camp_moves.pop(k, None)
            self._camp_dir = -self._camp_dir
            self._camp_visit = (key, t)
            agent.log(f'CAMP: no way {direction} from {key}, turning around')
            return
        self._task(f'camp: next level {direction}')
        stairs = self._camp_stairs(level, direction)
        if stairs and self._take_stairs(stairs, direction):
            if agent.current_level().key() != key:
                self._camp_moves.pop(k, None)
            return
        reachable = lambda: any(agent.bfs()[p] != -1 for p in self._camp_stairs(agent.current_level(), direction))
        if not self.exploration(None).until(agent, self._budgeted(reachable)).run(return_condition=True):
            agent.search()

    def should_tool_quest(self):
        if os.environ.get("JF_NO_DIG") == "1" and os.environ.get("JF_NODIG_NO_HUNT") == "1":
            return False   # (ours) no digging -> no pick-axe hunts/camps/tool quests
        agent = self.agent
        if not DWARF_HUNT or self._quest_over or not self.diving:
            return False
        if self.carried_digging_tool() is not None:
            if self._quest_started is not None:
                agent.log('DIVE tool quest done: got a digging tool')
                self._quest_started = None
            return False
        bl = agent.blstats
        if self._quest_started is not None:
            budget = EARLY_DETOUR_TURNS if self._quest_early else TOOL_QUEST_TURNS
            if bl.time - self._quest_started > budget or self._quest_target() is None:
                agent.log('DIVE tool quest given up' + (' (early detour)' if self._quest_early else ''))
                if self._quest_early:
                    self._early_done = True
                else:
                    self._quest_over = True
                self._quest_started = None
                self._quest_early = False
                return False
            return True
        level = agent.current_level()
        if EARLY_DETOUR and not self._early_done and level.dungeon_number == Level.DUNGEONS_OF_DOOM and \
                bl.depth <= EARLY_DETOUR_DEPTH:
            self._quest_early = True
            if self._quest_target() is not None:
                agent.log(f'DIVE no digging tool at depth {bl.depth}: early detour to the Mines')
                self._quest_started = bl.time
                return True
            self._quest_early = False
            self._early_done = True
        if level.dungeon_number != Level.DUNGEONS_OF_DOOM or bl.depth < TOOL_QUEST_DEPTH or \
                self.turns_on_level() < TOOL_QUEST_STUCK_TURNS or self.down_targets() or \
                self._quest_target() is None:
            return False
        agent.log(f'DIVE stuck on {level.key()} with no way down: tool quest to the Mines')
        self._quest_started = bl.time
        return True

    def _quest_target(self):
        """The shallowest known Mines level (not Minetown) whose dwarf search isn't used up."""
        agent = self.agent
        now = agent.blstats.time
        minetown = agent.global_logic.minetown_level
        keys = sorted(k for k in agent.levels if k[0] == Level.GNOMISH_MINES and k != minetown and
                      (not self._quest_early or k[1] <= EARLY_DETOUR_MINES_LEVELS))
        for key in keys:
            started = self._search_started.get(key)
            if started is None or now - started <= DWARF_SEARCH_TURNS:
                return key
        return None

    def tool_quest(self):
        agent = self.agent
        target = self._quest_target()
        if agent.current_level().key() == target:
            # should_search_dwarves / should_hunt_dwarf run first; nothing left here but to wait a turn
            agent.search()
            return
        path = agent.exploration.get_path_to_level(*target)
        if not path:
            # levels we fell into have no known stairs: climb one level at a time until the levels the
            # tour walked (and their stairs) connect us to the Mines
            level = agent.current_level()
            if level.dungeon_number != Level.DUNGEONS_OF_DOOM or agent.blstats.depth <= 1:
                agent.log(f'DIVE tool quest: no way to {target}')
                self._search_started[target] = -10 ** 9   # skip it
                return
            ups = list(zip(*utils.isin(level.objects, G.STAIR_UP).nonzero()))
            if ups and self._take_stairs(ups, '<'):
                return
            self.exploration(None).until(agent, self._budgeted(lambda: any(
                agent.bfs()[p] != -1 for p in zip(*utils.isin(agent.current_level().objects,
                                                               G.STAIR_UP).nonzero())))).run()
            return
        (sy, sx), _, direction = path[0]
        if not self._take_stairs([(sy, sx)], direction):
            self.exploration(None).until(agent, self._budgeted(lambda: agent.bfs()[sy, sx] != -1)).run()

    def hunt_dwarf(self):
        agent = self.agent
        targets = self._hunt_targets()
        if not targets:
            return
        _, y, x = targets[0]
        pos = (agent.blstats.y, agent.blstats.x)
        if not utils.adjacent(pos, (y, x)):
            agent.go_to(y, x, stop_one_before=True, max_steps=2)
            return
        digger = self._is_digger(agent.current_level().key(), (y, x)) if DIGGER_FIRST else None
        agent.log(f'DIVE attacking a peaceful dwarf at {(y, x)} for its digging tool'
                  + (f' (digger={digger}, align~{self._align_est})' if (DIGGER_FIRST or ALIGN_BUDGET) else ''))
        if jf_config.PRE_SOKO_SURVIVAL_V1 or jf_config.PRE_SOKO_STAG_LUCK_V1:
            # NetHack 3.6.7 mon.c:2473-2474: 50% chance of -1 Luck if slain while peaceful;
            # hold prayers until the next timeout.c moves % 600 == 0 boundary.
            t0 = int(agent.blstats.time)
            agent._luck_penalty_until = max(getattr(agent, '_luck_penalty_until', -1), (t0 // 600 + 1) * 600 + 2)
        self._hunting = True
        with agent.atom_operation():
            agent.step(A.Command.FIGHT)
            agent.direction(agent.calc_direction(pos[0], pos[1], y, x))
        # it is hostile now: re-list the monsters so the fight logic takes over
        agent.monster_tracker.on_panic()

    def _crawl_exits(self, py, px, count_monsters=True):
        """Adjacent squares a flooded digger could crawl out to (hack.c crawl_destination: goodpos -- land, no
        monster -- and no diagonal squeeze between two rock squares). With none, a hole that fills with water
        drowns us on the spot: 'You fall into the water! You sink like a rock.' and no 'try to crawl out'."""
        agent = self.agent
        level = agent.current_level()
        h, w = level.objects.shape
        n = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = py + dy, px + dx
                if (dy, dx) == (0, 0) or not (0 <= y < h and 0 <= x < w):
                    continue
                terrain = level.objects[y, x]
                if agent.glyphs[y, x] in WET or terrain in WET or terrain == SS.S_tree or \
                        not level.walkable[y, x] or terrain in G.DOORS:
                    continue
                if count_monsters and agent.monster_tracker.monster_mask[y, x]:
                    continue
                if dy and dx:
                    def rock(yy, xx):
                        return not level.walkable[yy, xx] and level.objects[yy, xx] not in WET
                    if rock(py + dy, px) and rock(py, px + dx):
                        continue
                n += 1
        return n

    def _wet_neighbours(self, py, px):
        agent = self.agent
        level = agent.current_level()
        around = agent.glyphs[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2]
        around_known = level.objects[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2]
        wet = utils.isin(around, WET) | utils.isin(around_known, WET)
        if jf_config.WET_UNKNOWN and utils.isin(level.objects, WET).any():
            # (2026-10-09, review) disc73: the escape dig ('DIVE digging out') on Dlvl 25 still drowned -- dig.c fillholetyp
            # looks at the real 3x3, and an unseen neighbour on a level with water may be water: count it as wet
            unk = around_known == -1
            cy, cx = py - max(py - 1, 0), px - max(px - 1, 0)
            unk[cy, cx] = False    # our own square reads -1 under the '@'
            wet |= unk
        return int(wet.sum())

    def _wet_dig_forbidden(self, py, px):
        # dig.c:504-538,867-875: a pit is not protection against flooding.
        # Enforce the existing NO_WET_DIG contract in escape/retry paths too.
        return jf_config.NO_WET_DIG and self._wet_neighbours(py, px) > 0

    def _diggable_spot(self, py, px, max_wet=0):
        agent = self.agent
        level = agent.current_level()
        # a square always covered by objects (a leprechaun hall is gold wall to wall) never shows its
        # floor: an s12 digger found no 'floor' there and explored the hall until it starved
        terrain = level.objects[py, px]
        if not (terrain in PLAIN_FLOOR or (terrain == -1 and level.walkable[py, px]) or
                (DIG_IN_PITS and terrain in PITS)) or \
                level.shop[py, px] or level.shop_interior[py, px] or (level.key(), (py, px)) in self._bad_dig_spots:
            return False
        # the square we arrived on by stairs was never seen ('@' covers it: terrain -1), but it is a staircase
        # (rescue agent, 78a30e1: 'The beam bounces off the stairs' emptied wands of digging in 6 of 90 games)
        if jf_config.WAND_STAIRS_FIX and (py, px) in level.stair_destination:
            return False
        # a hole next to water or lava fills with it (dig.c fillholetyp: n moat squares around fill it
        # with probability n/(n+1)); only islands with no dry square (Medusa variants) accept the risk
        wet = self._wet_neighbours(py, px)
        if wet > max_wet:
            return False
        if wet and os.environ.get("JF_DRY_EXIT") == "1":
            # (ours) trap.c drown(): out of a flooded hole we only crawl onto an adjacent dry square with no
            # monster on it -- 11/300 dig-dives drowned on Medusa's islands ('As you dig, the hole fills with
            # water!'), often with a raven on the one dry neighbour. Keep two free dry exits.
            exits = 0
            for y in range(py - 1, py + 2):
                for x in range(px - 1, px + 2):
                    if (y, x) == (py, px) or not (0 <= y < level.walkable.shape[0] and 0 <= x < level.walkable.shape[1]):
                        continue
                    g = int(agent.glyphs[y, x])
                    if level.walkable[y, x] and not utils.isin(np.array([g]), WET)[0] and \
                            not utils.isin(np.array([level.objects[y, x]]), WET)[0] and not nh.glyph_is_monster(g):
                        exits += 1
            return exits >= 2
        return True

    def dig_gate_open(self):
        """(ours) 'earn the dive': digging down to descend is allowed only once the character is strong --
        AC <= JF_DIG_GATE_AC and (Excalibur in the pack or XL >= JF_DIG_GATE_XL). Until then the dive takes the
        stairs; escape digging is not gated. Latches once open. Off (always open) when JF_DIG_GATE_AC is unset."""
        if getattr(self, "_gate_open", False):
            return True
        ac_max = os.environ.get("JF_DIG_GATE_AC")
        if ac_max is None:
            return True
        agent = self.agent
        xl_min = int(os.environ.get("JF_DIG_GATE_XL", 99))
        excal = any("Excalibur" in (it.text or "") for it in flatten_items(agent.inventory.items))
        if agent.blstats.armor_class <= int(ac_max) and (excal or agent.blstats.experience_level >= xl_min):
            self._gate_open = True
            agent.log(f"DIG GATE open at turn {agent.blstats.time}: AC {agent.blstats.armor_class} "
                      f"XL {agent.blstats.experience_level} excalibur={excal} depth {agent.blstats.depth}")
            jf_log.log(f"DIG GATE open t={agent.blstats.time} ac={agent.blstats.armor_class} "
                       f"xl={agent.blstats.experience_level} excal={excal} depth={agent.blstats.depth}")
        return getattr(self, "_gate_open", False)

    def try_dig_down(self):
        """Dig down with a pick-axe (or zap a wand of digging down): one level per hole, and on
        Medusa's level it skips the water. Dig from plain floor with no water around (a hole beside
        water floods) and outside shops (the shopkeeper grabs the pack of a customer falling through)."""
        agent = self.agent
        if not self.dig_gate_open():
            return False
        level = agent.current_level()
        key = level.key()
        if key in self.undiggable or level.dungeon_number not in MAIN_LINE:
            return False
        if self.in_valley():
            self.undiggable.add(key)   # hardfloor (gehennom.des): the pick-axe would only dig a pit
            return False
        if self.in_gehennom() and self.levitating():
            # "You can't reach the floor": every such try would count towards DIG_MAX_TRIES and could mark a
            # diggable level undiggable; a potion's levitation (the castle crossing) ends within ~150 turns
            self._task('wait for levitation to end')
            agent.search(5)
            return True
        tool = self.digging_tool() if agent.blstats.time >= self._dig_blocked_until else None
        wand = self.digging_wand() if tool is None else None
        if tool is not None and (self.on_medusa_level() or any(
                max(abs(my - agent.blstats.y), abs(mx - agent.blstats.x)) <= 3
                for _, my, mx, mon, _ in agent.get_visible_monsters()
                if not agent.monster_tracker.peaceful_monster_mask[my, mx])):
            # (2026-09-29) a pick-axe takes 5+ uninterrupted turns; with hostiles close (or on Medusa's island, where
            # eels and bees interrupt every try) a wand of digging makes the hole now. disc14 s10233 died on Medusa's
            # level after 6 interrupted pick-axe tries with a wand of digging in the pack
            w = self.digging_wand()
            if w is not None:
                tool, wand = None, w
        if WAND_WAITS and wand is not None and self.use_mines() and \
                level.dungeon_number == Level.DUNGEONS_OF_DOOM and agent.blstats.depth <= MINES_BRANCH_MAX_DEPTH:
            wand = None   # the Mines route (a pick-axe) first; the wand's 4-8 holes are the fallback
        if tool is None and wand is None:
            return False
        # a '>' a few steps away is as fast, and arriving on the up stairs keeps a way back -- but not from the
        # pit we dug: climbing out takes turns, the hole only 4 more (dsafe-A jf14 s5 thrashed between its pit
        # and a '>' 3 squares away under a centaur's crossbow bolts: 'You are still in a pit' x6)
        dis = agent.bfs()
        if not (DIG_ESCAPE and tool is not None and self._in_own_pit()):
            for d, _, _, kind in self.down_targets():
                if kind == 'stairs' and d <= DIG_STAIRS_RADIUS:
                    return False
        y, x = agent.blstats.y, agent.blstats.x
        candidates = utils.isin(level.objects, PLAIN_FLOOR) | ((level.objects == -1) & level.walkable)
        floor = [p for p in zip(*candidates.nonzero()) if dis[p] >= 0]
        max_wet = 0
        if not any(self._diggable_spot(*p) for p in floor):
            # all reachable floor borders water: take the square with the fewest wet neighbours
            wet = [self._wet_neighbours(*p) for p in floor if self._diggable_spot(*p, max_wet=8)]
            up = self._medusa_reroll_stairs(min(wet) if wet else None) if tool is not None else None
            if up is not None:
                self._medusa_reroll(up)
                return True
            if not wet:
                return False
            if jf_config.NO_WET_DIG:
                # (2026-10-09) disc33 s10356/s10362 (Dlvl 24/21, the dive's best games): dug at the least-wet square
                # anyway, 'As you dig, the hole fills with water!' (dig.c fillholetyp: any pool/moat/lava in the 3x3),
                # 'You sink like a rock', drowned (trap.c drown: no crawl while overloaded or unable to move)
                if not getattr(self, '_wet_dig_logged', None) == key:
                    self._wet_dig_logged = key
                    agent.log(f'DIVE dig: every reachable floor square borders water (min {min(wet)} wet), not digging')
                return False
            max_wet = min(wet)
        # DIG_ESCAPE: the staircase we just came down by shows us, not the stairs (see _dig_escape_action)
        on_stairs = DIG_ESCAPE and (y, x) in level.stair_destination
        if DROWN_GUARD and max_wet > 0 and not self._in_own_pit() and \
                self._crawl_exits(y, x, count_monsters=False) < DROWN_GUARD_EXITS:
            # (see DROWN_GUARD) a square a flooded digger can crawl out of, if there is one
            safe = [(dis[p], p) for p in floor if dis[p] > 0 and self._diggable_spot(*p, max_wet) and
                    self._crawl_exits(*p, count_monsters=False) >= DROWN_GUARD_EXITS]
            if safe:
                agent.go_to(*min(safe)[1])
                return True
        if (on_stairs or not self._diggable_spot(y, x, max_wet)) and not (DIG_ESCAPE and self._in_own_pit()):
            spots = [(dis[p], p) for p in floor if dis[p] > 0 and self._diggable_spot(*p, max_wet)]
            if not spots:
                return False
            agent.go_to(*min(spots)[1])
            return True
        if tool is not None:
            rest_below = GEHENNOM_DIG_REST_BELOW if self.in_gehennom() else DIG_REST_BELOW
            if agent.blstats.hitpoints < rest_below * agent.blstats.max_hitpoints and \
                    not (DIVE_REST and self._in_own_pit()):
                self._task('rest before digging')
                if DIVE_REST and self._rest_elbereth():
                    return True
                agent.search(1 if agent.get_visible_monsters() else 20)
                return True
            self.dig_with_tool(tool)
            return True
        if self.rest_if_hurt():
            return True
        agent.log(f'DIVE zapping {wand.text!r} down')
        agent.zap(wand, '>')
        if agent.current_level().key() == key and ('too hard to dig' in agent.message or
                                                    'here is too hard' in agent.message):
            self.undiggable.add(key)
        if jf_config.WAND_STAIRS_FIX and agent.current_level().key() == key and \
                'beam bounces off the' in agent.message:
            # zap.c zap_dig: on stairs or a ladder the beam hits the ceiling instead (a charge and a rock on
            # the head); whatever the map thought this square was, never zap here again
            agent.log(f'DIVE the digging beam bounced off stairs at {(y, x)}')
            self._bad_dig_spots.add((key, (y, x)))
        return True

    def _elbereth_before_digging(self):
        agent = self.agent
        if DIG_ESCAPE and agent.current_level().dungeon_number != GEHENNOM:
            return self._elbereth_before_digging_escape()
        if not (ELBERETH_DIG or SHELTERED_DIG) or agent.current_level().dungeon_number == GEHENNOM or \
                agent.character.prop.blind or agent.character.prop.polymorph:
            return False
        if (agent.inventory.engraving_below_me or '').lower() == 'elbereth' or not agent.can_engrave():
            return False
        bl = agent.blstats
        near = [m for m in agent.get_visible_monsters()
                if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= ELBERETH_DIG_RADIUS]
        if SHELTERED_DIG:
            near = [m for m in near if not self._ignores_elbereth(m[3])]
            if not near and not ELBERETH_ALWAYS:
                return False
        elif not near or any(self._ignores_elbereth(m[3]) for m in near):
            return False
        spot = (agent.current_level().key(), bl.y, bl.x)
        tries = self.__dict__.setdefault('_elbereth_tries', {})
        if tries.get(spot, 0) >= 3:   # an engraving that won't take (CleverShovel: 4 per square)
            return False
        tries[spot] = tries.get(spot, 0) + 1
        agent.log(f'DIVE Elbereth before digging: {[m[3].mname for m in near]}')
        agent.engrave('Elbereth')
        return True

    def _elbereth_before_digging_escape(self):
        """DIG_ESCAPE's engraving before a dig step: against every monster whose melee Elbereth stops (breathers
        and casters included), always on Medusa's level, capped per square and dig phase (the pit erases it).
        Blind (a raven's claw), the engraving can't be read back: engrave once per phase (a blind dust
        Elbereth survives its letters only ~1 time in 3, engrave.c) and dig on."""
        agent = self.agent
        if agent.character.prop.polymorph or not agent.can_engrave() or utils.any_in(agent.glyphs, G.SWALLOW):
            return False
        blind = agent.character.prop.blind
        if not blind and (agent.inventory.engraving_below_me or '').lower() == 'elbereth':
            return False
        bl = agent.blstats
        near = [m for m in agent.get_visible_monsters()
                if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= ELBERETH_DIG_RADIUS and
                not self._melee_ignores_elbereth(m[3])]
        # Weak or Fainting: a faint leaves us helpless for turns in the middle of a dig (base-jf14 s8: a troll,
        # base-jf16 s13: a giant ant, base-jf16 s9: a panther -- all Elbereth-respecting -- killed fainted
        # diggers); the engraving holds them off while we're out
        spot = (agent.current_level().key(), bl.y, bl.x, self._in_own_pit())
        tries = self.__dict__.setdefault('_elbereth_tries', {})
        # the pit erased the Elbereth we needed before it: the monsters that made us engrave are still around
        # even if out of sight now (base-public s14: an invisible ogre king hit us in the fresh pit; s1: a
        # chameleon)
        rewrite = spot[3] and tries.get(spot[:3] + (False,), 0) > 0
        if not near and not (ELBERETH_ALWAYS or self.on_medusa_level() or bl.hunger_state >= Hunger.WEAK or
                             rewrite):
            return False
        if blind:
            # can't read it back: the only sign it didn't take (a blind dust Elbereth keeps all 8 letters ~1 time
            # in 3) is being hurt since we wrote it -- then write it again. Digging under constant attack makes
            # no progress at all: every hit stops the occupation before its next turn (mhitu stop_occupation),
            # which is how Medusa-3's ravens killed every harness digger (ds-med3-A: blinded in the pit,
            # 'It bites!', 7 applies without a single dig turn)
            last = self.__dict__.setdefault('_engrave_turn', {}).get(spot)
            if tries.get(spot, 0) >= ELBERETH_TRIES_BLIND or (last is not None and not self._hurt_since(last)):
                return False
        elif tries.get(spot, 0) >= ELBERETH_TRIES_ESCAPE:
            return False
        tries[spot] = tries.get(spot, 0) + 1
        self.__dict__.setdefault('_engrave_turn', {})[spot] = bl.time
        agent.log(f'DIVE Elbereth before digging{" (blind)" if blind else ""}'
                  f'{" in the pit" if spot[3] else ""}: {[m[3].mname for m in near]}')
        agent.engrave('Elbereth')
        return True

    def _tool_dig_blocked_by_hostile(self):
        """Use the executor's safety refusal before a dig hook claims control.
        mhitu.c attacks interrupt occupations; monmove.c onscary exemptions mean
        a multi-turn pick dig cannot rely on Elbereth against these attackers.
        """
        a = self.agent
        return jf_config.NO_DIG_UNDER_ATTACK and any(
            self._ignores_elbereth(m[3]) and
            utils.adjacent((m[1], m[2]), (a.blstats.y, a.blstats.x)) and
            not a.monster_tracker.peaceful_monster_mask[m[1], m[2]]
            for m in a.get_visible_monsters())

    @temporary_equipment
    def dig_with_tool(self, tool):
        agent = self.agent
        key = agent.current_level().key()
        spot = (agent.blstats.y, agent.blstats.x)
        if self._wet_dig_forbidden(*spot):
            agent.log('DIVE tool dig refused: adjacent liquid or unresolved wet terrain')
            return
        # (2026-10-10) a pick dig takes several uninterrupted turns and every hit stops it: never start one next to a
        # hostile that ignores Elbereth (disc138 s43008: 'You dig a pit in the floor. The minotaur hits!', dead)
        if self._tool_dig_blocked_by_hostile():
            agent.log('DIVE not digging: an Elbereth-ignorer is next to us')
            return
        if self._elbereth_before_digging():
            return
        shield = agent.inventory.items.off_hand
        if tool.object == O.from_name('dwarvish mattock') and shield is not None:
            # a mattock needs both hands; a digger falls through the floor anyway, so leave the shield
            if jf_config.MATTOCK_KEEP_SHIELD and shield.status != Item.CURSED:
                # (2026-10-10) keep it: take it off and dig in this same call (REWEAR puts it back on once a one-handed
                # weapon is wielded again) -- disc128 s92079 threw away an uncursed +3 small shield (4 AC) here
                agent.log(f'DIVE taking off {shield.text!r} to dig with a mattock (kept)')
                agent.inventory.takeoff(shield)
                agent.inventory.items.update(force=True)
                if agent.inventory.items.off_hand is not None:
                    return
            else:
                agent.log(f'DIVE dropping {shield.text!r} to dig with a mattock')
                agent.inventory.takeoff(shield)
                shield = next((i for i in agent.inventory.items if i.is_armor() and not i.equipped and
                               i.text.split(' (')[0] == shield.text.split(' (')[0]), None)
                if shield is not None:
                    agent.inventory.drop(shield)
                return
        for _ in range(3):
            # Shield removal and interrupted retries can change position/terrain.
            if (agent.current_level().key() != key
                    or (agent.blstats.y, agent.blstats.x) != spot
                    or self._wet_dig_forbidden(agent.blstats.y, agent.blstats.x)):
                agent.log('DIVE tool dig invalidated before apply')
                return
            tries = self._dig_tries.get(key, 0) + 1
            self._dig_tries[key] = tries
            agent.log(f'DIVE digging down with {tool.text!r} (try {tries})')
            with agent.atom_operation():
                # Shield removal and previous dig attempts refresh inventory identities.
                current = find_equivalent_item(tool, flatten_items(agent.inventory.items))
                if current is not tool:
                    agent.log('DIVE refreshed digging tool reference before extraction')
                tool = agent.inventory.move_to_inventory(current)
                letter = agent.inventory.items.get_letter(tool)
                agent.step(A.Command.APPLY)
                agent.type_text(letter)
                prompted = 'In what direction do you want to dig?' in agent.single_message
                if prompted:
                    agent.direction('>')
                elif agent.single_message.startswith('In what direction'):
                    agent.step(A.Command.ESC)
            msg = agent.message
            if agent.current_level().key() != key:
                return
            # Waking from a faint: the deafness that came with it ends right after, and its 'You can hear
            # again' stops the new dig before any progress (a starving rescue dive spent ~300 turns and
            # 15 tries on one level, close to DIG_MAX_TRIES marking it undiggable). Not the floor's
            # fault: don't count it, dig on at once.
            if prompted and 'You stop digging' in msg and \
                    any(s in msg for s in ('You can hear again', 'You regain consciousness', 'You faint')):
                self._dig_tries[key] = tries - 1
                if agent.blstats.hunger_state <= Hunger.FAINTING:   # not passed out again
                    continue
            break
        if prompted and 'dig a pit in the' in msg:
            self._pit_at = (key, spot)
        if 'hole fills with' in msg and key == self.medusa_level:
            self._medusa_floods += 1
        if DIG_TRY_FIX and prompted:
            applies = self._dig_applies.get(key, 0) + 1
            self._dig_applies[key] = applies
            if 'You stop digging' in msg and 'dig a pit in the' not in msg:
                # a monster's attack or arrival cut the dig short: no evidence against the floor
                self._dig_tries[key] = tries = tries - 1
            if applies >= DIG_MAX_APPLIES:
                tries = DIG_MAX_TRIES
        if not prompted:
            # can't swap weapons (welded), stuck in a web, ...: try again later
            agent.log(f'DIVE could not dig: {msg!r}')
            self._dig_blocked_until = agent.blstats.time + 100
        elif "isn't enough room to dig" in msg or 'hole fills with' in msg or \
                ('too hard to' in msg and 'here is too hard to dig' not in msg):
            # a flooded hole (we crawled out elsewhere), a boulder, or stairs/altar/throne under objects
            self._bad_dig_spots.add((key, spot))
            self._dig_tries[key] = tries - 1
        elif 'here is too hard to dig' in msg or tries >= DIG_MAX_TRIES:
            agent.log(f'DIVE floor here cannot be dug through ({msg!r})')
            self.undiggable.add(key)
            if self.medusa_level == key:
                # a moat level that can't be dug is the castle (we fell past Medusa), not Medusa's level
                self.medusa_level = None
            if agent.blstats.depth >= 20:
                # the Castle (or another bottom level): what could still get us further?
                inv = '; '.join(f'{agent.inventory.items.get_letter(i)} - {i.text}'
                                for i in agent.inventory.items.all_items)
                agent.log(f'DIVE bottom reached at depth {agent.blstats.depth}; inventory: {inv}')
                try:
                    plan = '; '.join(f'{a} {i.text} ({why})' for a, i, why in power.passage_plan(agent))
                    agent.log(f'POWER passage plan at depth {agent.blstats.depth} AC {agent.blstats.armor_class}: '
                              f'{plan or "nothing"}')
                except Exception as e:   # diagnostics only
                    agent.log(f'POWER passage plan failed: {e!r}')
            if 'here is too hard to dig' in msg and agent.blstats.depth >= 25 and \
                    agent.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM:
                self.castle.on_bottom(key)

    def descend(self):
        agent = self.agent
        if self.try_dig_down():
            return
        targets = self.down_targets()
        if not targets and utils.isin(agent.current_level().objects, G.STAIR_DOWN).any() and \
                self._walk_through_traps():
            targets = self.down_targets()
        if not targets:
            self.exploration(None).until(agent, self._budgeted(lambda: bool(self.down_targets()))).run()
            return

        _, y, x, kind = targets[0]
        if kind == 'stairs':
            if (agent.blstats.y, agent.blstats.x) != (y, x):
                agent.go_to(y, x)
                return
            if self.rest_if_hurt():
                return
            agent.log(f'DIVE going down stairs at {(y, x)}')
            above = (agent.current_level().key(), (y, x))
            if ARRIVAL_FIX:
                self._arrival_pending = (above[0], above[1], agent.blstats.time)
            agent.move('>')
            self._arrived = (agent.current_level().key(), agent.blstats.time, above)
            return

        # trap door / hole: stand next to it, then step in
        if TRAPDOOR_PLUNGE and (agent.blstats.y, agent.blstats.x) == (y, x):
            # standing on it ('You escape a trap door.'): go_to(stop_one_before) asserted on our own square, 25
            # times at the end of a jf26 s10 dive and 10 in jf27 s0; '>' plunges in (do.c dodown: uescaped_shaft)
            if self.rest_if_hurt():
                return
            key = agent.current_level().key()
            agent.log(f'DIVE plunging into the trap door under us at {(y, x)}')
            with agent.atom_operation():
                agent.direction('>')
            if agent.current_level().key() == key:
                self._dead_traps.add((key, (y, x)))   # can't go down here (levitating...): don't retry it
            return
        if not utils.adjacent((agent.blstats.y, agent.blstats.x), (y, x)):
            agent.go_to(y, x, stop_one_before=True)
            return
        if self.rest_if_hurt():
            return
        self.step_onto(y, x, 'trap door')

    def step_onto(self, y, x, what):
        agent = self.agent
        key = agent.current_level().key()
        level = agent.current_level()
        y0, x0 = agent.blstats.y, agent.blstats.x
        if y != y0 and x != x0 and level.intact_doors[y0, x0]:
            # no diagonal step out of a doorway: sidestep to a square orthogonal to both first
            for my, mx in ((y0, x), (y, x0)):
                if level.walkable[my, mx] and not level.intact_doors[my, mx] and \
                        level.objects[my, mx] not in G.DOORS and level.objects[my, mx] not in FALL_TRAPS:
                    agent.move(my, mx)
                    return
        agent.log(f'DIVE stepping onto {what} at {(y, x)}')
        with agent.atom_operation():
            agent.direction(agent.calc_direction(y0, x0, y, x))
        if y != y0 and x != x0 and ('carrying too much to get through' in agent.message or
                                    'You are not able to squeeze' in agent.message or
                                    'squeeze' in agent.message and 'through' in agent.message):
            # (bug fix 2026-09-29) a diagonal squeeze with > 600 carried (hack.c cant_squeeze_thru): rep1 s10069 retried
            # the same step 139571 times. Step to an orthogonal neighbour of the trap instead, else give it up.
            for my, mx in ((y0, x), (y, x0)):
                if level.walkable[my, mx] and level.objects[my, mx] not in FALL_TRAPS:
                    agent.move(my, mx)
                    return
            self._dead_traps.add((key, (y, x)))
            raise AgentPanic(f'{what}: diagonal squeeze with too much carried')
        if 'diagonally out of an intact doorway' in agent.message:
            # the portal sweep looped on this 51 times without the clock moving
            level.intact_doors[y0, x0] = True
            raise AgentPanic('diagonal step out of a doorway')
        if agent.current_level().key() == key and (agent.blstats.y, agent.blstats.x) == (y, x):
            # didn't fall (e.g. "You escape a trap door."): step off so the next try steps on again
            agent.log(f'DIVE {what} did not trigger')
            raise AgentPanic(f'{what} did not trigger')

    # ------------------------------------------------------------- gehennom

    def in_gehennom(self):
        """GEHENNOM_DIVE on and on a Gehennom level (dnum 1: the Valley of the Dead and below)."""
        return jf_config.GEHENNOM_DIVE and self.agent.current_level().dungeon_number == GEHENNOM

    def in_valley(self):
        level = self.agent.current_level()
        return jf_config.GEHENNOM_DIVE and level.dungeon_number == GEHENNOM and level.level_number == 1

    def levitating(self):
        return bool(int(self.agent.last_observation['blstats'][nh.NLE_BL_CONDITION]) &
                    getattr(nh, 'BL_MASK_LEV', 0))

    def _gehennom_digger(self):
        """Below the Valley with a way to dig down: the dig-dive's own rest rule (GEHENNOM_DIG_REST_BELOW)."""
        return self.in_gehennom() and not self.in_valley() and \
            self.agent.current_level().key() not in self.undiggable and \
            (self.digging_tool() is not None or self.digging_wand() is not None)

    def _valley_know_map(self, level):
        """The Valley is dark and fixed: unseen squares that are floor in some variant of the level file count
        as walkable, so the BFS plans the whole walk; whatever we actually see overrides it (update_level)."""
        floor = getattr(level, 'valley_floor', None)
        if floor is None:
            floor = level.valley_floor = valley.floor_mask(level.walkable.shape)
        unseen = floor & ~level.seen
        if (unseen & ~level.walkable).any():
            level.walkable[unseen] = True
            self.agent.last_bfs_step = -1   # the BFS cache doesn't know about the change

    def _valley_next_door(self, level):
        """The first door along the route that isn't open yet: the doors are in a chain (each one's far side is
        only reachable through the one before), so it is the one to work on. None: all three are open."""
        return next(((door, stands) for door, stands in valley.DOORS if not level.walkable[door]), None)

    def _valley_route_open(self):
        agent = self.agent
        level = agent.current_level()
        dis = agent.bfs()
        pos = (agent.blstats.y, agent.blstats.x)
        if dis[valley.DOWN_STAIRS] != -1 or pos == valley.DOWN_STAIRS:
            return True
        nxt = self._valley_next_door(level)
        return nxt is not None and any(s == pos or dis[s] != -1 for s in nxt[1])

    def valley_step(self):
        """The Valley of the Dead: hardfloor, so walk to its '>' in the far north-west (valley.py). The way
        crosses Moloch's temple (peaceful priest) and three locked secret doors, which a pick-axe breaks
        through in ~3 turns each (dig.c may_dig() ignores NON_DIGGABLE for SDOOR); without one, search and
        kick. Retreats up the Valley's '<' are off (they lead to the castle's east edge)."""
        agent = self.agent
        level = agent.current_level()
        bl = agent.blstats
        pos = (bl.y, bl.x)
        self.undiggable.add(level.key())
        self._valley_know_map(level)
        if self._valley_arrival is None:
            self._valley_arrival = bl.time
            inv = '; '.join(f'{agent.inventory.items.get_letter(i)} - {i.text}' for i in agent.inventory.items.all_items)
            agent.log(f'VALLEY arrived at {pos} turn {bl.time} xl {bl.experience_level} hp {bl.hitpoints}/'
                      f'{bl.max_hitpoints} ac {bl.armor_class} hunger {bl.hunger_state}; inventory: {inv}')
        prop = agent.character.prop
        if prop.stun or prop.confusion:
            # a stunned or confused dig swings in a random direction (dig.c confdir) and steps stagger
            self._task('valley: wait out stun or confusion')
            agent.search(3)
            return
        down = valley.DOWN_STAIRS
        if level.seen[down] and level.objects[down] != -1 and level.objects[down] not in G.STAIR_DOWN and \
                pos != down:
            agent.log(f'VALLEY no down stairs at {down} (glyph {int(level.objects[down])}): searching the usual way')
            self._valley_misplaced = True
            return
        dis = agent.bfs()
        if pos == down or dis[down] != -1:
            return self._valley_descend(down)
        # hurt: rest, on the '<' if it is close (valley_retreat climbs from there as soon as a fight goes
        # badly), until VALLEY_REST_UNTIL -- the walk west leaves that lifeline behind
        threshold = VALLEY_REST_UNTIL if self._valley_resting else REST_BELOW
        self._valley_resting = bl.hitpoints < threshold * bl.max_hitpoints and bl.hunger_state < Hunger.WEAK
        if self._valley_resting:
            up = valley.UP_STAIRS
            if pos != up and 0 <= dis[up] <= VALLEY_REST_REACH:
                self._task('valley: to the up stairs to rest')
                agent.go_to(*up)
                return
            self._task('valley: rest')
            agent.search(1 if agent.get_visible_monsters() else 20)
            return
        if VALLEY_CAMP and not self._valley_camp_done:
            up = valley.UP_STAIRS
            if self._valley_camp_start is None:
                self._valley_camp_start = bl.time
            quiet = bl.time - max(self._hostile_seen_turn, self._valley_camp_start)
            if (quiet >= VALLEY_CAMP_QUIET and bl.hitpoints >= VALLEY_REST_UNTIL * bl.max_hitpoints) or \
                    bl.time - self._valley_camp_start >= VALLEY_CAMP_MAX or dis[up] == -1 and pos != up:
                self._valley_camp_done = True
                agent.log(f'VALLEY camp over after {bl.time - self._valley_camp_start} turns (quiet {quiet})')
            elif pos != up:
                self._task('valley: camp on the up stairs')
                agent.go_to(*up)
                return
            else:
                self._task('valley: camp on the up stairs')
                agent.search(1 if agent.get_visible_monsters() else 10)
                return
        nxt = self._valley_next_door(level)
        if nxt is not None:
            door, stands = nxt
            here = pos in stands
            free = [s for s in stands if s != pos and dis[s] != -1]
            # the priest of Moloch wanders his temple and may stand on a square we want
            taken = [s for s in stands if s != pos and agent.monster_tracker.monster_mask[s] and
                     self._neighbour_distance(dis, *s) is not None]
            if (here or free or taken) and door == valley.DOORS[0][0] and prop.hallu and not self._in_temple(pos):
                # hallucinating, the peaceful priest of Moloch looks like any monster (farlook drops
                # 'peaceful'), and fight2 hits back at whatever is next to us once hurt: stay out of his temple
                self._task('valley: wait out hallucination before the temple')
                agent.search(5)
                return
            if here:
                return self._valley_open_door(door)
            if free:
                self._task('valley: to a secret door')
                agent.go_to(*min(free, key=lambda s: dis[s]))
                return
            if taken:
                self._task('valley: wait for the door square to clear')
                s = taken[0]
                if not utils.adjacent(pos, s):
                    agent.go_to(*s, stop_one_before=True)
                    return
                agent.search(2)
                return
        # the next door (or the '>') isn't reachable: a known trap (the fixed spiked pits) may be what walls us
        # off, else walls of the level's variant we haven't seen yet
        if self._walk_through_traps() and self._valley_route_open():
            return
        self._task('valley: explore')
        self.exploration(None).until(agent, self._valley_route_open).run()

    @staticmethod
    def _in_temple(pos):
        (y1, x1), (y2, x2) = valley.TEMPLE
        return y1 <= pos[0] <= y2 and x1 <= pos[1] <= x2

    def _valley_target(self, level, dis):
        """Where valley_step is walking to: the '>' once reachable, else the nearest free square to work the
        next door from. None when standing there already or nothing is reachable."""
        pos = (self.agent.blstats.y, self.agent.blstats.x)
        if dis[valley.DOWN_STAIRS] != -1:
            return valley.DOWN_STAIRS if pos != valley.DOWN_STAIRS else None
        up = valley.UP_STAIRS
        if (self._valley_resting and 0 <= dis[up] <= VALLEY_REST_REACH) or \
                (VALLEY_CAMP and not self._valley_camp_done and dis[up] != -1):
            return up if pos != up else None
        nxt = self._valley_next_door(level)
        if nxt is None or pos in nxt[1]:
            return None
        free = [s for s in nxt[1] if dis[s] != -1]
        return min(free, key=lambda s: dis[s]) if free else None

    # monsters never to melee on the way (paralysis, passive acid/stun/fire, explosions): fight2 decides
    VALLEY_NO_MELEE = frozenset(('floating eye', 'gelatinous cube', 'acid blob', 'yellow mold', 'green mold',
                                 'brown mold', 'red mold', 'lichen', 'spotted jelly', 'blue jelly', 'ochre jelly',
                                 'cockatrice', 'chickatrice', 'gas spore', 'unknown'))

    @Strategy.wrap
    def valley_sneak(self):
        """Preempts fight2 in the Valley: its three graveyards hold a sleeping undead on every square (mkroom.c
        fill_zoo, MM_ASLEEP) and a Valkyrie's intrinsic stealth keeps them asleep as we pass (monmove.c
        disturb()); fight2 would take on each one that comes into view. While nothing hurts us, only attack
        what stands on the next square of the way and walk past the rest (graveyard monsters and zombies
        are slow; whatever does bite brings fight2 back)."""
        agent = self.agent
        if not VALLEY_SNEAK or not self.in_valley() or self._valley_misplaced:
            yield False
        bl = agent.blstats
        prop = agent.character.prop
        if prop.hallu or prop.stun or prop.confusion or prop.blind or \
                (bl.hitpoints < 0.5 * bl.max_hitpoints and not VALLEY_GRAVE_FILTER):
            yield False
        monsters = agent.get_visible_monsters()
        if not monsters:
            yield False   # the plan walks on by itself
        if VALLEY_GRAVE_FILTER:
            # graveyard sleepers never count as a fight: awake monsters next to us go to fight2
            awake = [m for m in monsters if not self._valley_sleeper(m)]
            if any(utils.adjacent((m[1], m[2]), (bl.y, bl.x)) for m in awake):
                yield False
            hurt = bool(awake) and agent._hurt_recently(3)
        else:
            if agent._hurt_recently(3):
                yield False
            hurt = False
        level = agent.current_level()
        dis = agent.bfs()
        target = self._valley_target(level, dis)
        if target is None:
            yield False
        path = agent.path(bl.y, bl.x, *target, dis=dis)
        if len(path) < 2:
            yield False
        ny, nx = path[1]
        blocker = next((m for m in monsters if (m[1], m[2]) == (ny, nx)), None)
        if blocker is not None and getattr(blocker[3], 'mname', '') in self.VALLEY_NO_MELEE:
            yield False
        # (a sleeper on the next square is attacked even while something else hurts us from afar, or at low HP on
        # the way to rest: fight2 leaves sleepers alone, and the plan's move into it would only panic)
        if blocker is None and (hurt or bl.hitpoints < 0.5 * bl.max_hitpoints):
            yield False   # something awake hurts us (fight2), or too weak to walk on (the plan rests)
        if blocker is None and agent.monster_tracker.monster_mask[ny, nx]:
            yield False   # a peaceful or unlisted monster there: fight2 / the plan sort it out
        yield True
        if blocker is None:
            agent.move(ny, nx)
            return
        if agent.wield_best_melee_weapon():
            return
        agent.log(f'VALLEY attacking the {blocker[3].mname} on the way at {(ny, nx)}')
        agent.melee_attack(ny, nx)

    @Strategy.wrap
    def valley_retreat(self):
        """Up the Valley's '<' when a fight goes badly (VALLEY_RETREAT): the castle's east edge has Elbereth and
        prayer, and whatever was adjacent follows us up to fight there; the castle mode rests and drops back in
        through the trap door behind the castle's back door, to a new random landing spot."""
        agent = self.agent
        if not VALLEY_RETREAT or not self.in_valley():
            yield False
        bl = agent.blstats
        near = self._near_hostiles(radius=4)
        if not near:
            yield False
        low = bl.hitpoints < VALLEY_RETREAT_BELOW * bl.max_hitpoints
        crowded = bl.hitpoints < VALLEY_CROWD_BELOW * bl.max_hitpoints and \
            len(self._near_hostiles(radius=CROWD_RADIUS)) >= CROWD_SIZE
        if not (low or crowded) or bl.time < self._retreat_blocked_until:
            yield False
        up = valley.UP_STAIRS
        pos = (bl.y, bl.x)
        dis = agent.bfs()
        if pos != up and not 0 <= dis[up] <= VALLEY_RETREAT_REACH:
            yield False
        yield True
        if pos != up:
            self._task('valley: retreat to the up stairs')
            start = (pos, agent.current_level().key())
            try:
                agent.go_to(*up, max_steps=1)
            finally:
                if ((agent.blstats.y, agent.blstats.x), agent.current_level().key()) == start:
                    self._retreat_blocked_until = agent.blstats.time + 5   # blocked: fight a few turns
            return
        self.valley_retreats += 1
        self.valley_retreat_turn = bl.time
        agent.log(f'VALLEY retreat {self.valley_retreats} up to the castle at hp {bl.hitpoints}/{bl.max_hitpoints}, '
                  f'turn {bl.time}, near {[m[3].mname for m in near]}')
        agent.move('<')

    def valley_progress(self):
        """Log how far west the Valley walk got (for the scenario analyses)."""
        bl = self.agent.blstats
        if self._valley_west is None or bl.x <= self._valley_west - 5:
            self._valley_west = bl.x
            self.agent.log(f'VALLEY at {(bl.y, bl.x)} turn {bl.time} hp {bl.hitpoints}/{bl.max_hitpoints} '
                           f'xl {bl.experience_level}')

    def _valley_descend(self, down):
        agent = self.agent
        bl = agent.blstats
        if (bl.y, bl.x) != down:
            self._task('valley: to the down stairs')
            agent.go_to(*down)
            return
        if self.levitating():
            # "You are floating high above the stairs": a levitation ring comes off, a potion's effect ends soon
            self._task('valley: levitating over the stairs')
            ring = next((i for i in agent.inventory.items if i.category == nh.RING_CLASS and i.equipped and
                         'levitation' in i.text and i.status != Item.CURSED), None)
            if ring is not None:
                agent.log(f'VALLEY removing {ring.text!r} to take the stairs')
                with agent.atom_operation():
                    agent.step(A.Command.REMOVE)
                    if 'What do you want to remove?' in agent.message:
                        agent.type_text(agent.inventory.items.get_letter(ring))
                return
            agent.search(5)
            return
        if self.rest_if_hurt():
            return
        level = agent.current_level()
        agent.log(f'VALLEY down the stairs at turn {bl.time} ({bl.time - self._valley_arrival} turns in the '
                  f'Valley), hp {bl.hitpoints}/{bl.max_hitpoints}')
        agent.move('>')
        self._arrived = (agent.current_level().key(), agent.blstats.time, (level.key(), down))

    def _valley_open_door(self, door):
        """Standing next to a Valley secret door: dig through it (pick-axe or mattock), else search for it
        and kick it open (locked; kicking wakes everything within ~14 squares, dokick.c wake_nearby)."""
        agent = self.agent
        tool = self.digging_tool()
        if tool is not None and door not in self._valley_undiggable_doors and \
                agent.blstats.time >= self._dig_blocked_until:
            self._task('valley: dig through a secret door')
            return self.dig_toward(tool, *door)
        if agent.glyphs[door] in G.DOOR_CLOSED or agent.current_level().objects[door] in G.DOOR_CLOSED:
            self._task('valley: kick a locked door')
            agent.kick(*door)
            return
        self._task('valley: search for a secret door')
        agent.search(5)

    @temporary_equipment
    def dig_toward(self, tool, y, x):
        """Apply the digging tool sideways into (y, x): a (secret or locked) door breaks in a few turns."""
        agent = self.agent
        shield = agent.inventory.items.off_hand
        if tool.object == O.from_name('dwarvish mattock') and shield is not None:
            if jf_config.MATTOCK_KEEP_SHIELD and shield.status != Item.CURSED:
                # (2026-10-10) keep it: take it off and dig in this same call (REWEAR puts it back on once a one-handed
                # weapon is wielded again) -- disc128 s92079 threw away an uncursed +3 small shield (4 AC) here
                agent.log(f'DIVE taking off {shield.text!r} to dig with a mattock (kept)')
                agent.inventory.takeoff(shield)
                agent.inventory.items.update(force=True)
                if agent.inventory.items.off_hand is not None:
                    return
            else:
                agent.log(f'DIVE dropping {shield.text!r} to dig with a mattock')
                agent.inventory.takeoff(shield)
                shield = next((i for i in agent.inventory.items if i.is_armor() and not i.equipped and
                               i.text.split(' (')[0] == shield.text.split(' (')[0]), None)
                if shield is not None:
                    agent.inventory.drop(shield)
                return
        direction = agent.calc_direction(agent.blstats.y, agent.blstats.x, y, x)
        agent.log(f'VALLEY digging {direction} into {(y, x)} with {tool.text!r}')
        with agent.atom_operation():
            tool = agent.inventory.move_to_inventory(tool)
            agent.step(A.Command.APPLY)
            agent.type_text(agent.inventory.items.get_letter(tool))
            prompted = 'In what direction do you want to dig?' in agent.single_message
            if prompted:
                agent.direction(direction)
            elif agent.single_message.startswith('In what direction'):
                agent.step(A.Command.ESC)
        msg = agent.message
        if not prompted:
            # can't swap weapons (welded), stuck in a web, ...: search and kick instead for a while
            agent.log(f'VALLEY could not dig: {msg!r}')
            self._dig_blocked_until = agent.blstats.time + 100
        elif 'You swing' in msg:
            # thin air: the doorway is open already (an item on it hid the broken door from our map)
            agent.log(f'VALLEY {(y, x)} is open: {msg!r}')
            agent.current_level().walkable[y, x] = True
            agent.last_bfs_step = -1
        elif 'too hard to' in msg:
            agent.log(f'VALLEY {(y, x)} does not dig like a secret door: {msg!r}')
            self._valley_undiggable_doors.add((y, x))
        elif 'You break through' in msg:
            agent.log(f'VALLEY broke through the door at {(y, x)}')

    @Strategy.wrap
    def gehennom_escape(self):
        """Gehennom has neither prayer nor Elbereth: with a monster we can't outfight next to us (or low HP with
        anything next to us), a wand of digging zapped down is a one-turn escape that also banks a level."""
        agent = self.agent
        if not self.in_gehennom() or self.in_valley():
            yield False
        level = agent.current_level()
        wand = self.digging_wand() if level.key() not in self.undiggable else None
        if wand is None or self.levitating():
            yield False
        bl = agent.blstats
        adjacent = [m for m in agent.get_visible_monsters() if utils.adjacent((m[1], m[2]), (bl.y, bl.x))]
        if not adjacent:
            yield False
        low = bl.hitpoints < 0.5 * bl.max_hitpoints
        if not low and not any(getattr(m[3], 'mname', '') in GEHENNOM_THREATS or
                               getattr(m[3], 'mlevel', 0) >= GEHENNOM_THREAT_LEVEL for m in adjacent):
            yield False
        yield True
        agent.log(f'GEHENNOM escape: zapping {wand.text!r} down at hp {bl.hitpoints}/{bl.max_hitpoints}, '
                  f'next to {[m[3].mname for m in adjacent]}')
        key = level.key()
        agent.zap(wand, '>')
        if agent.current_level().key() == key and 'too hard to dig' in agent.message:
            self.undiggable.add(key)

    # 'The wraith touches you!', 'The vampire lord bites!', "Wilmar's ghost touches you!" (mhitu.c hitmsg/missmu)
    _ATTACK_MSG = re.compile(r"[Tt]he ([a-z][a-z -]*?) (?:hits|misses|just misses|bites|touches|kicks|claws|butts|"
                             r"stings|swings|thrusts|grabs|squeezes|engulfs|casts|breathes|spits|gazes|shoots|"
                             r"throws|lashes|slashes|smites)|([A-Z][a-z]+'s ghost) (?:touches|misses)")

    def _valley_sleeper(self, m):
        """A monster on a Valley graveyard square that hasn't attacked us lately: one of the fill's sleepers."""
        _, y, x, mon, _ = m
        if (int(y), int(x)) not in valley.GRAVEYARD:
            return False
        name = getattr(mon, 'mname', '')
        last = self._valley_attackers.get(name)
        if name == 'ghost':
            last = max([t for n, t in self._valley_attackers.items() if n.endswith('ghost')] + [-1])
        return last is None or self.agent.blstats.time - last > VALLEY_ATTACKER_TURNS

    def valley_fight_filter(self, monsters):
        """agent.fight_monsters: in the Valley (VALLEY_GRAVE_FILTER) leave the graveyard sleepers out."""
        if not VALLEY_GRAVE_FILTER or not monsters or not self.in_valley():
            return monsters
        return [m for m in monsters if not self._valley_sleeper(m)]

    _MELEE_HIT = re.compile(r'\b(The [\w -]+?|It) (hits|bites|butts|claws|kicks|stings|touches)!')

    def on_scare_scroll(self):
        """Standing where we dropped a scroll of scare monster (GEHENNOM_SCARE), and it still lies here."""
        if self._scare_spot is None:
            return False
        agent = self.agent
        if self._castle_scare() and self._scare_spot == (agent.current_level().key(), (agent.blstats.y, agent.blstats.x)) \
                and self._MELEE_HIT.search(agent.message) and \
                any(utils.adjacent((m[1], m[2]), (agent.blstats.y, agent.blstats.x))
                    for m in agent.get_visible_monsters()):
            # the CASTLE_SCARE gamble dropped no scroll of scare monster: something next to us still melees us
            # (a scared monster doesn't: dochug !scared). Stop holding on it, let the castle plan act (a wand of
            # polymorph, rings) -- pwc-dp4 jf16-s14 dug on a fake pile under a minotaur's blows
            agent.log(f'SCARE no scare monster in the pile at {self._scare_spot[1]}: {agent.message[:80]!r}')
            self._scare_spot = None
            # none of those labels is scare monster: don't drop their other copies again
            self._not_scare_keys |= getattr(self, '_scare_dropped_keys', set())
            return False
        if self._scare_spot != (agent.current_level().key(), (agent.blstats.y, agent.blstats.x)):
            if getattr(self, '_scare_off_logged', None) != self._scare_spot:
                self._scare_off_logged = self._scare_spot
                agent.log(f'SCARE off the scroll: spot {self._scare_spot}, now '
                          f'{(agent.current_level().key(), (agent.blstats.y, agent.blstats.x))}')
            return False
        below = agent.inventory.items_below_me
        # at a pit's edge the floor objects aren't listed ('You cannot reach the bottom of the pit', pwc-smoke5
        # jf16-s1 walked off its pile), though the scroll still scares from the square
        pit_edge = 'cannot reach the bottom of the pit' in agent.message
        if below is None or (self._castle_scare() and (self.levitating() or pit_edge or not below)):
            # not parsed yet, or levitating (the floor's objects aren't listed then, but the scroll lies under
            # us and onscary still counts it: castle pwc-smoke3 public-s2 'dropped' twice): assume it is there
            return True
        if any(power.is_scare_candidate(i) for i in below):
            return True
        agent.log(f'SCARE scroll gone from {self._scare_spot[1]}: below {[i.text for i in below]}')
        self._scare_spot = None
        return False

    @Strategy.wrap
    def gehennom_scare(self):
        """GEHENNOM_SCARE: drop a scroll of scare monster when a Gehennom fight goes badly, then hold on it: dig
        down from it (scared monsters don't interrupt the dig), or in the Valley (hardfloor) rest on it until
        GEHENNOM_SCARE_UNTIL, striking what stays next to us without stepping off."""
        agent = self.agent
        castle = self._castle_scare()
        soko = SOKO_SCARE and agent.current_level().dungeon_number == Level.SOKOBAN
        # (bundle 6, borrow audit) MAIN_SCARE: the main dungeon / Mines from Dlvl 5 too -- a scare monster scroll under us
        # stops @ humans and minotaurs (monmove.c onscary), which Elbereth doesn't; known scrolls only (no gamble)
        main = jf_config.MAIN_SCARE and agent.current_level().dungeon_number in (Level.DUNGEONS_OF_DOOM, Level.GNOMISH_MINES) \
            and agent.blstats.depth >= 5 and not castle
        if not castle and not soko and not main and (not GEHENNOM_SCARE or not self.in_gehennom()):
            yield False
        bl = agent.blstats
        level = agent.current_level()
        pos = (bl.y, bl.x)
        adjacent = [m for m in agent.get_visible_monsters() if utils.adjacent((m[1], m[2]), pos)]
        if self.on_scare_scroll():
            if self._scare_hold() is None:
                yield False   # healed: walk on (the scroll stays behind)
            yield True
            self._scare_hold_loop()
            return
        if castle:
            # CASTLE_SCARE (death is free on the castle: its depth is banked): the west maze's minotaurs killed
            # 21-27 of 61 real kits (castlebench), most within 30 turns; a scroll of scare monster under us stops
            # them and @ soldiers alike (monmove.c onscary), and a scared monster doesn't melee (dochug !scared)
            # -- so we can strike it dead from the square. Drop every scroll that may be one when an
            # Elbereth-ignorer comes within 2 (the kits carry 6-8 unknown scroll types; 12 of 61 hold one).
            near = [m for m in agent.get_visible_monsters()
                    if max(abs(m[1] - pos[0]), abs(m[2] - pos[1])) <= 2 and self._ignores_elbereth(m[3])]
            trouble = bool(near) or (bool(adjacent) and bl.hitpoints < GEHENNOM_SCARE_BELOW * bl.max_hitpoints)
        elif main and not self.in_gehennom():
            if not adjacent:
                yield False
            ign = [m for m in adjacent if self._melee_ignores_elbereth(m[3]) and
                   not agent.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            trouble = (bool(ign) and bl.hitpoints < 0.6 * bl.max_hitpoints) or \
                (len(adjacent) >= 2 and bl.hitpoints < GEHENNOM_SCARE_BELOW * bl.max_hitpoints)
        else:
            if not adjacent:
                yield False
            trouble = bl.hitpoints < GEHENNOM_SCARE_BELOW * bl.max_hitpoints or \
                (len(adjacent) >= GEHENNOM_SCARE_CROWD and bl.hitpoints < GEHENNOM_SCARE_CROWD_BELOW * bl.max_hitpoints)
        if not trouble or level.objects[pos] in G.STAIR_UP or level.objects[pos] in G.STAIR_DOWN:
            yield False   # (on stairs the retreat/descent is the better answer)
        known, candidates = power.scare_scrolls(agent)
        drop = known[:1]
        if not drop and not soko and (GEHENNOM_SCARE_GAMBLE or castle):
            drop = [it for it, p in candidates if p > 0 and agent.inventory._scroll_key(it) not in self._not_scare_keys]
        if not drop:
            yield False
        yield True
        self._scare_drops += 1
        agent.log(f'SCARE drop {self._scare_drops}: {[it.text for it in drop]} at {pos} hp {bl.hitpoints}/'
                  f'{bl.max_hitpoints}, adjacent {[m[3].mname for m in adjacent]}')
        # set before the drop: the end of its atomic step runs the preempt checks, which may switch strategy
        # (raise) before the next line (castle B005) -- then the hold would never start
        self._scare_spot = (level.key(), pos)
        self._scare_drop_turn = bl.time
        self._scare_dropped_keys = {agent.inventory._scroll_key(it) for it in drop}
        if castle:
            self._scare_threat_turn = bl.time   # the drop answers a threat: hold at least until it's gone
        agent.inventory.drop(drop, [1] * len(drop))
        # never picked up again (a second pickup turns scare monster to dust)
        agent.inventory._note_dropped(drop, [1] * len(drop), force=True)
        self._scare_hold_loop()

    def _scare_throw(self):
        """CASTLE_SCARE hold: throw at an Elbereth-ignorer in a straight line 2-7 squares away (a scared minotaur
        hovers just out of reach; throwing from the scroll doesn't spoil it, unlike Elbereth). Never while
        levitating: the throw pushes us off the square ('You float in the opposite direction')."""
        agent = self.agent
        if self.levitating() or agent.character.prop.polymorph:
            return False
        bl = agent.blstats
        launcher, ammo = agent.inventory.get_best_ranged_set(throwing=True)
        if ammo is None or launcher is not None:
            return False
        level = agent.current_level()
        for _, my, mx, mon, _ in agent.get_visible_monsters():
            dy, dx = int(my - bl.y), int(mx - bl.x)   # (numpy bools don't subtract: TypeError, pwc-dp12 jf25-s8)
            dist = max(abs(dy), abs(dx))
            if dist < 2 or dist > 7 or not (dy == 0 or dx == 0 or abs(dy) == abs(dx)) or \
                    not self._ignores_elbereth(mon):
                continue
            sy, sx = (dy > 0) - (dy < 0), (dx > 0) - (dx < 0)
            if any(not level.walkable[bl.y + sy * k, bl.x + sx * k] for k in range(1, dist)):
                continue
            agent.log(f'SCARE throwing {ammo.text!r} at the {getattr(mon, "mname", "?")} from the scroll')
            # (calc_direction wants a neighbour square: one step along the line)
            agent.fire(ammo, agent.calc_direction(bl.y, bl.x, bl.y + sy, bl.x + sx))
            return True
        return False

    def _castle_scare(self):
        """CASTLE_SCARE: on a Dungeons of Doom level at depth >= CASTLE_SCARE_DEPTH (the castle, or a maze just
        above it: that depth is banked), not while crossing the moat. The castle is only recognised when a dig
        fails ('too hard to dig', ~5 turns after the landing), and the west maze's minotaurs kill many arrivals
        before that (pwc-smoke3: 3 of 7 kits dead within 6 turns)."""
        if not jf_config.CASTLE_SCARE:
            return False
        level = self.agent.current_level()
        if level.dungeon_number != Level.DUNGEONS_OF_DOOM or self.agent.blstats.depth < jf_config.CASTLE_SCARE_DEPTH:
            return False
        return not self.castle.committed()

    def _scare_hold(self):
        """What to do on our scare monster scroll: 'dig' (a diggable Gehennom level with a tool), 'rest' (until
        GEHENNOM_SCARE_UNTIL), or None (healed: walk on)."""
        agent = self.agent
        bl = agent.blstats
        level = agent.current_level()
        if agent.current_level().dungeon_number == Level.SOKOBAN:   # SOKO_SCARE: hardfloor, just rest on it
            return 'rest' if bl.hitpoints < GEHENNOM_SCARE_UNTIL * bl.max_hitpoints else None
        tool = self.digging_tool()
        if self._castle_scare() and any(self._ignores_elbereth(m[3]) for m in agent.get_visible_monsters()):
            self._scare_threat_turn = bl.time
        if self._castle_scare() and (level.key() in self.undiggable or self.castle.active() or tool is None or
                                      self.levitating()):
            # the castle can't be dug: hold while anything hostile is close (it hovers, scared: strike it when it
            # comes next to us) and while an Elbereth-ignorer is still about -- a scared minotaur flees a few
            # squares and comes back the moment we step off (pwc-smoke3 jf14-s4 held 110 turns, walked on and was
            # killed 12 turns later); up to CASTLE_SCARE_HOLD turns
            y0, x0 = bl.y, bl.x
            mons = agent.get_visible_monsters()
            turn = bl.time
            held = turn - (self._scare_drop_turn or turn)
            if held < jf_config.CASTLE_SCARE_HOLD and \
                    (any(max(abs(m[1] - y0), abs(m[2] - x0)) <= 2 for m in mons) or
                     turn - getattr(self, '_scare_threat_turn', -10 ** 9) < 150):
                return 'rest'
            return 'rest' if bl.hitpoints < GEHENNOM_SCARE_UNTIL * bl.max_hitpoints else None
        if level.key() not in self.undiggable and not self.in_valley() and tool is not None and \
                not self.levitating() and self._diggable_spot(bl.y, bl.x, max_wet=8):
            return 'dig'
        if bl.hitpoints >= GEHENNOM_SCARE_UNTIL * bl.max_hitpoints:
            return None
        return 'rest'

    def _scare_hold_loop(self):
        """The hold repeats inside this strategy while it lasts: agent.preempt re-runs the lower stack after a
        preempting body returns, and a lower strategy (the Valley retreat, fight2's moves) then acted once before
        the upper hooks could fire -- every smoke-run hold stepped off its scroll within 1-13 turns (F003)."""
        agent = self.agent
        while self.on_scare_scroll():
            what = self._scare_hold()
            if what is None:
                return
            steps = agent.step_count
            if what == 'dig':
                self._task('scare monster: dig down')
                self.dig_with_tool(self.digging_tool())
            else:
                self._task('scare monster: rest')
                bl = agent.blstats
                adjacent = [m for m in agent.get_visible_monsters()
                            if utils.adjacent((m[1], m[2]), (bl.y, bl.x))]
                # a scared monster that can't get away stays next to us: strike it from the square (no penalty,
                # unlike Elbereth), but never step off
                target = next((m for m in adjacent if getattr(m[3], 'mname', '') not in self.VALLEY_NO_MELEE), None)
                if target is not None and bl.hitpoints >= 0.3 * bl.max_hitpoints:
                    if not agent.wield_best_melee_weapon():
                        agent.melee_attack(target[1], target[2])
                elif self._castle_scare() and self._scare_throw():
                    pass
                else:
                    agent.search(1 if adjacent else 10)
            if agent.step_count == steps:
                return   # nothing happened (a refused action): never spin

    # ------------------------------------------------------------- branches

    def _walk_through_traps(self, climbing=False):
        """AutoAscend's BFS treats every known trap as a wall (exploration relents only after thousands
        of turns of searching). A dive whose staircase is walled off only by a trap walks through it: an
        s13 dive spent 5,000 turns on Mines level 1 whose '<' lay behind a trap in a 1-wide corridor."""
        agent = self.agent
        if agent._last_turn - agent._allow_walking_through_traps_turn <= 50:
            return False   # already allowed: the traps are not what blocks us
        if climbing:
            # a known trap door is escaped only 1 time in 5 (trap.c): climbing through one dropped that
            # dive back down the Mines twice. First try the way up without trap doors and holes; if that
            # is still cut off next time, the trap door is the only way: take the 1-in-5 chances
            level = agent.current_level()
            falls = utils.isin(level.objects, FALL_TRAPS)
            tries = self._climb_trap_tries.get(level.key(), 0)
            self._climb_trap_tries[level.key()] = tries + 1
            # CLIMB_NO_FALL: never the trap doors and holes (an 80% fall undoes the climb: base-jf26 s14 fell 42 times
            # in 10k turns climbing out of Mines' End, the later calls here unforbidding them each time)
            if tries == 0 or jf_config.CLIMB_NO_FALL:
                if tries and falls.any():
                    agent.log(f'DIVE climbing: {int(falls.sum())} known trap doors/holes stay closed (CLIMB_NO_FALL)')
                level.forbidden |= falls
            else:
                level.forbidden &= ~falls
        agent.log('DIVE stairs cut off: walking through known traps')
        agent._allow_walking_through_traps_turn = agent._last_turn
        agent.last_bfs_step = -1   # the BFS cache ignores the flag
        return True

    def _take_stairs(self, stairs, direction):
        """Reach one of `stairs` and climb it. A peaceful standing on (or next to) the staircase
        makes it 'unreachable' for AutoAscend's BFS; in the peaceful Mines that stranded a dive for
        13k turns until it starved. Approach a neighbour square, wait for the square to clear."""
        agent = self.agent
        pos = (agent.blstats.y, agent.blstats.x)
        if pos in stairs:
            if direction == '>' and self.rest_if_hurt():
                return True
            agent.move(direction)
            return True
        dis = agent.bfs()
        reachable = [p for p in stairs if dis[p] != -1]
        if reachable:
            agent.go_to(*min(reachable, key=lambda p: dis[p]))
            return True
        near = [(self._neighbour_distance(dis, *p), p) for p in stairs]
        near = [(d, p) for d, p in near if d is not None]
        if not near:
            if self._walk_through_traps(climbing=direction == '<'):
                return self._take_stairs(stairs, direction)
            return False
        d, (y, x) = min(near)
        if not utils.adjacent(pos, (y, x)):
            agent.go_to(y, x, stop_one_before=True)
            return True
        if agent.monster_tracker.monster_mask[y, x]:
            agent.search()  # a peaceful is on the stairs: wait for it to move
            return True
        if agent.glyphs[y, x] in G.BOULDER:
            agent.log(f'DIVE stair boulder at {(y, x)}: using bounded exit recovery')
            before = agent.blstats.time
            acted = agent.soko_exit_break(stair_target=(y, x)).run(return_condition=True)
            if acted and agent.blstats.time == before:
                agent.search(1)  # a refused dig must not spin at one native turn
            return bool(acted)  # no tool / Sokoban: let exploration or the solver act
        # Reuse the fresh BFS edge masks, as Agent.path already does. A stair
        # can be adjacent but unreachable because this diagonal is illegal;
        # forcing it bypassed the >600-load corner rule 600 times in hk446.
        # NetHack3.6.7 hack.c:675-699,837-844; agent.py:_diagonal_step_ok.
        if pos[0] != y and pos[1] != x:
            walkable = getattr(agent, '_bfs_walkable', None)
            diagonal = getattr(agent, '_bfs_walkable_diagonally', None)
            if walkable is not None and diagonal is not None:
                can_squeeze = (agent.inventory.items.total_weight <= 600 and
                               agent.current_level().dungeon_number != Level.SOKOBAN)
                if not agent._diagonal_step_ok((walkable, diagonal, can_squeeze), *pos, y, x):
                    key = (agent.current_level().key(), pos, (y, x))
                    if getattr(self, '_stair_edge_refusal', None) != key:
                        agent.log(f'DIVE stair approach yields: BFS refuses diagonal {pos}->{(y, x)}')
                        self._stair_edge_refusal = key
                    return False
        agent.move(agent.calc_direction(pos[0], pos[1], y, x))
        return True

    def return_to_main_dungeon(self):
        """Back to the main line from a side branch: up out of the Mines, down out of Sokoban."""
        agent = self.agent
        level = agent.current_level()
        stairs = G.STAIR_DOWN if level.dungeon_number == Level.SOKOBAN else G.STAIR_UP
        direction = '>' if level.dungeon_number == Level.SOKOBAN else '<'
        exits = list(zip(*utils.isin(level.objects, stairs).nonzero()))
        if RETURN_FIX and direction == '<':
            # the stairs we climbed before are recorded with their destination even when the map lost the '<'
            # glyph (base3-jf14 s7 searched Mines 2 for its '<' for 9000 turns with a pick-axe in the pack)
            here = level.level_number
            known = {(int(y), int(x)) for y, x in exits}
            for p, d in level.stair_destination.items():
                if d is not None and ((d[0][0] == level.dungeon_number and d[0][1] == here - 1) or
                                      (level.dungeon_number == Level.GNOMISH_MINES and here == 1 and
                                       d[0][0] == Level.DUNGEONS_OF_DOOM)):
                    if (int(p[0]), int(p[1])) not in known:
                        logged = self.__dict__.setdefault('_return_logged', set())
                        if (level.key(), p) not in logged:
                            logged.add((level.key(), p))
                            agent.log(f'RETURN up stairs at {p} known from their destination {d[0]}')
                        exits.append((int(p[0]), int(p[1])))
        if exits and level.dungeon_number == Level.SOKOBAN and os.environ.get("JF_SOKO_EXIT") == "1":
            dis = agent.bfs()
            if all(dis[int(y), int(x)] == -1 for y, x in exits):
                r = agent.global_logic._soko_endgame_push(exit_to={(int(y), int(x)) for y, x in exits})
                if r is False:
                    return
        if exits and level.dungeon_number == Level.SOKOBAN and getattr(level, 'soko_holes', None):
            dis = agent.bfs()
            hidden = {h for h in level.soko_holes if agent.glyphs[h] not in G.TRAPS}
            if hidden and all(dis[int(y), int(x)] == -1 for y, x in exits):
                # remembered holes now covered by items may be plugged ones; being sealed off costs far more than a
                # fall to the level below (seed 10192: 33k turns)
                agent.log(f'SOKO exit unreachable: forgetting {len(hidden)} hidden remembered holes {sorted(hidden)}')
                level.soko_holes -= hidden
                agent.last_bfs_step = -1
        if level.dungeon_number == Level.SOKOBAN and self.turns_on_level() > 1500:
            dis = agent.bfs()
            if not exits or all(dis[int(y), int(x)] == -1 for y, x in exits):
                # a Sokoban hole drops us to the level below -- the way out we want anyway (seed 10192: 33k turns
                # sealed off from the '>' by one unfilled hole and a corridor of peacefuls)
                holes = list(zip(*np.isin(level.objects, list(FALL_TRAPS)).nonzero()))
                y0, x0 = agent.blstats.y, agent.blstats.x
                best = None
                for hy, hx in holes:
                    if utils.adjacent((y0, x0), (hy, hx)):
                        best = (0, (int(hy), int(hx)), None)
                        break
                    for ny, nx in agent.neighbors(hy, hx):
                        if dis[ny, nx] != -1 and (best is None or dis[ny, nx] < best[0]):
                            best = (int(dis[ny, nx]), (int(hy), int(hx)), (int(ny), int(nx)))
                if best is not None:
                    _, (hy, hx), nb = best
                    once = self.__dict__.setdefault('_soko_hole_exit_logged', set())
                    if (level.key(), (hy, hx)) not in once:
                        once.add((level.key(), (hy, hx)))
                        agent.log(f'SOKO exit sealed off: leaving through the hole at {(hy, hx)}')
                    if nb is not None:
                        agent.go_to(*nb)
                    else:
                        self.step_onto(hy, hx, 'Sokoban hole')
                    return
        if exits and self._take_stairs(exits, direction):
            return
        self.exploration(None).until(agent, self._budgeted(lambda: any(
            agent.bfs()[p] != -1 for p in zip(*utils.isin(agent.current_level().objects,
                                                           stairs).nonzero())))).run()

    def leave_quest(self):
        """Home 1 is banked on arrival; walk back through the portal and keep diving."""
        agent = self.agent
        level = agent.current_level()
        portals = [(y, x) for y, x in zip(*utils.isin(level.objects, PORTAL).nonzero())]
        if not portals and self.quest_arrival is not None:
            portals = [self.quest_arrival]
        if not portals:
            self.exploration(None).until(agent, lambda: utils.isin(agent.current_level().objects,
                                                                   PORTAL).any()).run()
            return
        y, x = portals[0]
        pos = (agent.blstats.y, agent.blstats.x)
        if pos == (y, x):
            # standing on the arrival portal: step off, then back on
            dis = agent.bfs()
            for ny, nx in agent.neighbors(y, x):
                if dis[ny, nx] == 1 and not agent.monster_tracker.monster_mask[ny, nx]:
                    with agent.atom_operation():
                        agent.direction(agent.calc_direction(y, x, ny, nx))
                    return
            agent.search()
            return
        if not utils.adjacent(pos, (y, x)):
            agent.go_to(y, x, stop_one_before=True)
            return
        self.step_onto(y, x, 'magic portal')

    # --------------------------------------------------------- portal sweep

    def should_sweep_portal(self):
        agent = self.agent
        key = agent.current_level().key()
        if self.visited_quest or self.portal_level != key or key in self.sweep_given_up:
            return False
        if not SWEEP_WITH_TOOL and self.digging_tool() is not None:
            return False
        if self.sweep_started is None:
            self.sweep_started = agent.blstats.time
        if agent.blstats.time - self.sweep_started > PORTAL_SWEEP_TURNS:
            agent.log('DIVE portal sweep out of budget')
            self.sweep_given_up.add(key)
            return False
        return True

    def portal_candidates(self):
        """Unvisited floor squares of rooms that can hold the portal.

        mklev's find_branch_room puts a branch portal on a free ROOM square of an
        ordinary room that holds neither staircase (when the level has > 2 rooms).
        """
        agent = self.agent
        level = agent.current_level()
        objs = level.objects
        floor = utils.isin(objs, ROOM_FLOOR)
        furniture = utils.isin(objs, G.STAIR_UP, G.STAIR_DOWN, G.ALTAR, G.FOUNTAIN, G.TRAPS)
        # squares showing an item (terrain never seen) next to room floor are room floor too
        unknown = level.walkable & (objs == -1)
        unknown &= utils.dilate(floor, radius=1, with_diagonal=False)
        roomish = floor | furniture | unknown
        labels, n = ndimage.label(roomish)
        cand = (floor | unknown) & ~level.was_on & ~level.shop
        if n > 2:
            for y, x in zip(*utils.isin(objs, G.STAIR_UP, G.STAIR_DOWN).nonzero()):
                if labels[y, x]:
                    cand &= labels != labels[y, x]
        return cand

    def portal_sweep(self):
        agent = self.agent
        level = agent.current_level()
        portals = list(zip(*utils.isin(level.objects, PORTAL).nonzero()))
        if portals:
            y, x = portals[0]
            if not utils.adjacent((agent.blstats.y, agent.blstats.x), (y, x)):
                dis = agent.bfs()
                if not any(dis[ny, nx] != -1 for ny, nx in agent.neighbors(y, x)):
                    # seen but walled off for now (a jf18 dive asserted 'no reachable neighbor' 3486
                    # times): uncover a way there, or give the sweep up on this level
                    if self.exploration(0).run(return_condition=True):
                        return
                    agent.log('DIVE portal in view but unreachable: sweep given up here')
                    self.sweep_given_up.add(level.key())
                    return
                agent.go_to(y, x, stop_one_before=True)
                return
            self.step_onto(y, x, 'magic portal')
            return

        # rooms first: the portal is on a room square, so finish uncovering the map
        if self.exploration(0).run(return_condition=True):
            return

        dis = agent.bfs()
        cand = self.portal_candidates() & (dis > 0)
        if not cand.any():
            # astra: 2 of 3 portal rooms were closed off (hidden door, locked closet). With every
            # known room swept, search for hidden passages (explore1 with searching) until new
            # candidates appear or the sweep budget runs out.
            if not getattr(self, '_sweep_searching', False):
                agent.log('DIVE portal sweep: known rooms swept, searching for hidden rooms')
                self._sweep_searching = True
            self.exploration(None).until(agent, lambda: bool(
                (self.portal_candidates() & (agent.bfs() > 0)).any() or
                utils.isin(agent.current_level().objects, PORTAL).any())).run()
            return
        ys, xs = cand.nonzero()
        i = int(np.argmin(dis[ys, xs]))
        agent.go_to(ys[i], xs[i])
