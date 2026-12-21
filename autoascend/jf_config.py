"""Feature switches for A/B experiments.

Dev runs may override them with JF_CFG='{"TOUR_FIXES": false, ...}'; the arena never sets
JF_CFG, so submissions always run these defaults.
"""
import json
import os

# Preserve the legacy default while making paired tests use resolved flags.
DITCH_PET = os.environ.get('JF_DITCH_PET') == '1'

# Fixes that change the levelling tour. Split by WHEN they first change a game:
# LATE: only at a specific hazard (gas spore next to the pet, cockatrice corpse, passive-damage
#   monster, deadly status, empty wand) -- the elite's early game is untouched until then.
# EARLY: prayer at pray.c's critically_low_hp instead of 'HP < 12', eat carried food before a
#   hunger prayer below XL 5 -- these reshuffle games from the first prayer on.
EARLY_FIXES = False
LATE_FIXES = True
# the rarest-hazard subset of LATE_FIXES (gas spore next to the pet, cockatrice-family corpse
# squares, spotted/ochre jelly and gelatinous cube melee): these first fire close to the deaths
# they prevent, so they barely perturb the elite's public trajectories
# PUDDING_AVOID (2026-09-30): never melee black/brown puddings (iron splits them); they're speed 3
PUDDING_AVOID = True
HAZARD_FIXES = False
# master switch kept for older experiment configs: sets both
TOUR_FIXES = None
# Excalibur dips only at >= 90% HP with a prayer ready (astra); changes the tour
SAFE_DIPS = False
# when Weak or worse with HP > 40, poisonous/acidic corpses are acceptable food
STARVING_EATS = True
# astra's survival layer (Elbereth rest, retreat upstairs) also during the levelling tour
SURVIVAL_IN_TOUR = True
# at critically low HP with no safe prayer and a hostile adjacent: stairs, unknown wands/potions/scrolls
LAST_RESORT = True
# Komershan's verified leader (0.2033 on hidden seeds): dwarves and gnomes skip Sokoban and walk the
# peaceful Mines from Minetown straight to Mines' End (Dlvl 10-13: 0.126-0.26 banked early)
SKIP_SOKOBAN = False
# pray for HP only at pray.c's critically_low_hp (DT6A's 'HP < 12' prays with no trouble to fix: no
# heal, and a failure if the timeout isn't 0), and allow the first prayer from turn 100 (the timeout
# starts at 300; major trouble needs <= 200)
EXACT_PRAYER = True
# minimum turns since the last prayer for a hunger prayer while Fainting (DT6A: 400). Most first prayer
# failures were Fainting prayers 900-1100 turns after the last one (rnz(350) timeout: ~6% fail there,
# ~2% past 1100); a longer gap means fainting longer instead
FAINT_PRAYER_GAP = 1100
# AutoAscend's periodic 'eat corpses' preempt was meant to walk to edible corpses on the level, but
# only_below_me defaults to True, so it only ever eats what lies underfoot; the kills' corpses beside
# us go to the pet (it ate ~40% of the grind's corpses)
EAT_NEARBY_CORPSES = False   # run_batch.sh cfg sets it True for every batch
# Weak/Fainting with nothing to eat and no safe prayer yet: wait on Elbereth instead of wandering (many
# grind deaths came while fainted: rats, bats, ants; nearly everything on Dlvl 1 respects Elbereth).
# OFF: calibrated against the frozen s13 on the same 60 games (jf14/jf16/jf25/jf26) the shelter +
# starvation clock + 1400-turn Weak gap regime scored 0.207 vs s13's 0.251; with the three reverted
# (the other fixes kept) 0.252. Sheltering stops the hunt/eat loop that keeps the grind fed.
FAINT_SHELTER = False
# Fainting prayers by the starvation clock instead of a fixed gap: eat.c kills at uhunger <
# -(100 + 10 * Con) and uhunger drops at most 1 per turn once Fainting (almost not at all while
# fainted), so death is at least 100 + 10 * Con turns after Fainting begins. Pray once the gap is
# FAINT_PRAYER_GAP_LONG (= the Weak rule's gap), or STARVE_MARGIN turns before that deadline whatever
# the gap (the fixed 1000-turn gap could starve a character whose last prayer was an HP one, and it
# prays where rnz(350) still fails ~5.5% of the time; ~2.3% at 1200).
STARVE_CLOCK = False
# give up looking for the Mines entrance after this many turns and go on to Sokoban (0: never)
MINES_SEARCH_TURNS = 3500
# buy food in shops (never while carrying a digging tool) until carrying BUY_FOOD_UNTIL nutrition
BUY_FOOD = True
FOOD_SHOP_PASSIVE_EYE = False  # opt-in non-melee purchase; active/uncertain threats still block
FOOD_SHOP_PREPARE_MEAL = False  # opt-in owned meal before a selected hunger-inflated food purchase
BUY_FOOD_UNTIL = 2400
# give up an item for sale after 3 walks toward it failed (a shopkeeper in the path), for 2000 turns
# ON (train 3.1): grind-food 43a08fa, replay-verified loop fix (base4-jf14 s6 paced 1500 turns at a shop)
BUY_FOOD_GIVEUP = True
# with at least FOOD_FIRST_MIN nutrition carried, eat instead of hunger-praying below FOOD_FIRST_GAP turns
# (0: off). Off: the 20 games where it fired (mostly the grind, on found food) fell 5.11 -> 3.97 in total --
# DT6A's reserve (eat only when no safe prayer) saves riskier Fainting prayers later.
FOOD_FIRST_MIN = 0
FOOD_FIRST_GAP = 1400
# from this XL the grind detours to the Mines (level PICK_TRIP_LEVEL, PICK_TRIP_TURNS at most) for a dwarf's
# pick-axe and keeps it (0: off)
PICK_TRIP_XL = 0
PICK_TRIP_LEVEL = 2
PICK_TRIP_TURNS = 2500
# a tool-less trip ends once the character reaches this XL (0: never): see _pick_trip_active
PICK_TRIP_END_XL = 0
# a tour headed for a shallower main-dungeon level (the grind, after a trip) explores for up staircases
# only: after its trip, pt6-public seed 9 fell through a trap door to Dlvl 4, took that level's unexplored
# '>' to Dlvl 5 and met soldier ants at XL 7 (the old rule takes any unexplored staircase, 50/50)
UPWARD_RETURN = True   # ON 2026-09-30: dbg120 s10295 scroll-teleported Dlvl 3 -> 6 at XL6, explored down to 7, died
# from this XL the Dlvl 1 grind moves to Dlvl GRIND_DEEP_LEVEL (0: never)
# Preserve the legacy environment default, but let JF_CFG_EXTRA control experiments.
GRIND_END_XL = int(os.environ.get('JF_GRIND_END_XL', 8))
GRIND_DEEP_XL = 0
GRIND_DEEP_LEVEL = 3
# no Excalibur dips while carrying a digging tool (a dip's silent curse welds the sword and locks the pick out)
# ON (train 3, A027): no Excalibur dips while carrying a digging tool
NO_DIP_WITH_TOOL = True
# the grind's main-dungeon level by XL, {min XL: Dlvl} (empty: Dlvl 1 throughout; overrides GRIND_DEEP_*):
# e.g. {5: 3, 7: 2} keeps the random-monster cap (depth + XL) / 2 at 4 from XL 5 (global_logic._grind_level)
# train 3 (early-game A027): XL 5-6 grind on Dlvl 3, XL 7 on Dlvl 2 (cap 4): prayers 12.2 -> 7.2/game, grind losses 10 -> 5
GRIND_LEVELS = {5: 3, 7: 2}
# the tour skips to its next milestone after this many turns within 8 squares of one spot on one level
# (0: never). Stalls held 12 of 90 games for 1500-14000 turns, fainting through hunger prayers.
TOUR_STALL_TURNS = 1500
FAINT_PRAYER_GAP_LONG = 1400
STARVE_MARGIN = 60
# Weak hunger prayers wait for this gap (DT6A/s13: 1200). Measured over ~2600 prayers, 900-1399-turn
# gaps failed 3.5-5.4% of the time, 1400-1799 only 1.1% and 1800+ 0.6% -- but 1400 lost more games
# to fainting than it saved from failed prayers (see FAINT_SHELTER).
WEAK_PRAYER_GAP = 1200
# corpses older than this (turns since the kill) are not eaten (AutoAscend: 50; tainting starts above 50)
# B1: eat.c rotted = age / (10 + rn2(20)); sick at rotted > 3, tainted > 5, and kill corpses are never cursed
# (mkobj.c) -- so anything under 40 turns is safe. 30 left ~75 fresh corpses per batch to expire.
CORPSE_MAX_AGE = 39
# B1: eat from a stack of same-kind corpses when the recorded (first-kill) age is fresh (see eat_corpses_from_ground)
EAT_STACKS = True
# B11: record a kill's corpse age only if that corpse's glyph shows on the square (else: no drop, unknown age)
CORPSE_GLYPH_CHECK = True
# B12: an object seen in a doorway remembered as a closed door clears the closed door (agent.update_level)
DOOR_OBJECT_FIX = True
# B2: use a known dig/teleport escape while HP < EARLY_ESCAPE_TTD x the adjacent monsters' expected damage per turn
EARLY_ESCAPE = True
# never use PICKUP to look at a pile while in a shop (inventory.get_items_below_me)
SHOP_NO_PICKUP_LOOK = False   # dev14/15: the pickup-to-look is how the bot shops; skipping it cost 11-12 of 14 games
# SHOP_RULES (shk.c): no engrave-tests in a shop or with unpaid wands (usage fee), leave shop-floor gold, pay debts
SHOP_RULES = True
EARLY_ESCAPE_TTD = 3.5
ESCAPE_ZAPPERS = True   # (2026-09-30) a monster seen zapping an attack wand at us (within 8 squares, 15 turns) counts toward the escape threat

FAINT_ESTIMATE_MARGIN = 90
# Gehennom (dive_logic.valley_step, valley_sneak, valley_retreat, gehennom_escape): walk the Valley of the Dead
# to its '>' (fixed map in valley.py), digging through its three locked secret doors with the pick-axe; never
# pray (pray.c: the god can't help there and may get angry) or rely on Elbereth (onscary: Inhell) in Gehennom;
# the Valley's '<' only as the retreat to the castle's east edge (the castle mode rests and drops back through
# the trap door behind the back door); a wand of digging zapped down as the escape; dig-dive below. Everything
# keys on dnum == 1, which no game reached before the castle passage (msgs byte-identical on vs off).
GEHENNOM_DIVE = True
# Castle passage (castle_logic.py): on the castle level (the dig-dive's floor) walk to the west courtyard,
# try every ring/potion that may be levitation (or freeze the moat with a cold ray), float round the moat
# to the back door (56,08) and drop through the trap door behind it into the Valley (castle depth + 1).
# Dying on the castle level costs nothing: the castle is as deep as a dig can go.
# ON (train 3): fires only on the castle level, where the score is banked (A018 neutral); power/gehennom build on it
CASTLE_PASSAGE = True
# engulfed: wield the best melee weapon before fighting out (a dig-diver is swallowed with its pick-axe)
ENGULF_WIELD = False
# a Hungry (or worse) dive walks to fresh edible corpses within DIVE_EAT_RADIUS (BFS steps) and eats them
DIVE_EAT = False
DIVE_EAT_RADIUS = 8
# LAST_RESORT: a known wand of digging is zapped down first (an escape that also banks a level)
# ON (train 3): castle A018 guard neutral (+0.004); harness 8 of 10 escapes
LAST_RESORT_DIG = True
# fight2 on an Elbereth square: its -100 on every attack and its 'wait' bonus assume the engraving scares what is
# next to us. With an @ (human/elf) or minotaur adjacent it doesn't: fight it (see combat/fight_heur.py
# at_ignorer_adjacent; base4-jf16 s4 waited 5 turns in its dig pit while two Green-elves hit it 65 -> 12 HP)
# ON (train 3.2, dive-safety A060): guard vs base5 neutral (0.4212 vs 0.4230, 38/45 identical); harness Big Room 34 -> 40/42, @ group 13 -> 14/14; base4+t31+base4arm: 18/135 games waited on Elbereth under @ attack, 15 died to that monster kind
AT_ELBERETH_FIX = True
# with AT_ELBERETH_FIX: melee priority bonus on the ignorer while an Elbereth could be (re)written here -- once it
# is dead the engraving holds everything else off again and the dig resumes (0: no focus)
AT_FOCUS = 10
# with AT_ELBERETH_FIX: the dig out gives way to the fight for an ignorer this many steps away (1: adjacent only)
AT_DIG_RADIUS = 2
# LAST_RESORT: pray at critical HP beside a hostile once this many turns have passed since the last prayer
# (0: off; the ordinary low-HP prayer waits 500)
# ON (train 3): castle A038 guard neutral (-0.002); harness 2 Grey-elves at 12/72 HP deaths 9/10 -> 3/10
DESPERATE_PRAYER_GAP = 250
# LAST_RESORT: zap each unknown wand once (one still unknown after a zap at a monster is no attack wand)
# ON (train 3): with DESPERATE_PRAYER_GAP (castle A038)
LR_WAND_ONCE = True
# --- power: what the character carries to the Castle (power.py) ---
# Unidentified boots of the magic appearances (combat/jungle/hiking/mud/buckled/riding/snow) are 2/7 levitation
# or water walking, the Castle's moat crossing. The bot never picked them up (get_best_armorset skips ambiguous
# armour, and ItemPriority's unknown-status branch is dead: the parser maps UNKNOWN to UNCURSED); 26 of 90
# base-* games walked over a pair. Keep them unworn for castle_logic; never wear levitation/fumble boots.
KEEP_MAGIC_BOOTS = False
# a known wand of wishing keeps rnd(3) - 1 charges after the engrave-test wish (51 of 3158 games got one):
# zap them (power.wish_text: GDSM, then an amulet of life saving worn at once, then a ring of levitation for
# the Castle, then speed boots). ON (coordinator, train 2): it fires only in wish games (~1%).
SPARE_WISHES = True
# a wished-for object is not formally identified (zap.c makewish: 'p - a granite ring'): name its appearance
# after the wish (power.learn_wished). Without it SPARE_WISHES wished for an amulet of life saving again and
# again and never wore one (base5-public s4, base5arm-jf16 s5), and castle_logic wished 3 rings of levitation,
# never put one on and then zapped the empty wand until a minotaur came (pwc-dp10 jf14-s14)
# ON (train 3.3, power B013): a wished-for object is recognised by its appearance (SPARE_WISHES never wore its amulet of life saving)
WISH_LEARN = True
# scrolls that may be scare monster are never dropped by arrange_items (a heavy armour swap dropped all light
# loot and picked it up again: 250 of 3158 games turned one to dust), a scroll we dropped is never picked up
# again, and a dust event names the scare monster label (power.scare_scrolls for castle/gehennom)
SCARE_KEEP = False
# while diving, ItemPriority keeps food and then the passage candidates (potions/rings that may be levitation,
# ...) ahead of the thrown weapons: 23 of 90 base games dropped potion types for good, mostly for daggers
# and the dive's pick-axe/mattock
KEEP_POTIONS = False
# inside a shop that buys them, drop each unknown potion/ring/candidate boots, read the shopkeeper's offer
# (base/2, or 3/8 of it) and decline: the price group narrows levitation to 1 of 5 potions / 1 of 7 rings.
# PROTOTYPE, keep off: in power-sell1-jf16 a ring's offer worked (100 -> the 200 zm group) but no potion
# offer was captured, and one game (s13) looped with 4114 tracebacks before dying.
SELL_PRICE_ID = True   # (2026-10-09, David: ID is a priority) on; SELL_AFTER_SOKO keeps it out of the Sokoban run
SHOP_BUY_IDENTIFY = True  # adjacent known cheap identify + useful unknown; retain60gold
SHOP_REMOTE_PRICE_ID = True  # adjacent public far-look quotes, no travel or purchases
SELL_AFTER_SOKO = True
# B17: price-test every unknown ring/potion/amulet in a buying shop (not only levitation candidates)
PRICE_ID_ALL = True
# B17: put on an uncursed/blessed unknown ring narrowed to the 200 zm group (see wear_good_rings)
UNKNOWN_RING_WEAR = True
# --- power: the post-castle campaign (castle_power.py, hooks in castle_logic; inert before the castle) ---
# on the castle's landing square: engrave-test unknown wands, drop every scroll that may be scare monster (the
# minotaurs of the west maze killed 27 of 61 real kits, most before any item was tried), then try the
# passage plan right there instead of after the walk to the courtyard
# ON (train 3.3, power castle set)
CASTLE_ARRIVAL_DRILL = True
# polymorph forms that fly/swim/breathe water cross the moat (P 0.2 per random polymorph); a known wand of
# polymorph is zapped at ourselves until one comes up; forms wait for their end at the door/trap door
# ON (train 3.3, power castle set)
CASTLE_POLY = True
# on the castle's west side an Elbereth-ignorer (minotaur, @) within 2: drop every scroll that may be scare monster
# and hold on the pile, striking what stays next to us (dive_logic.gehennom_scare's hold loop)
# ON (train 3.3, power castle set; acts from depth 25 on the main line, same score in the inertness replay)
CASTLE_SCARE = True
# castle: rest before/while crossing one square in from the moat, never on the courtyard's moat edge
# ON (train 3.3, power castle set)
CASTLE_EDGE_REST = True
# castle: go round by the south half when a sea monster was seen lately in the north half's west column (and
# back out of a column whose next square a monster holds); the choice is made in the west courtyard only
CASTLE_SEA_SWITCH = False
CASTLE_SCARE_HOLD = 1500   # turns at most on the pile while an Elbereth-ignorer is about
CASTLE_SCARE_DEPTH = 25    # from this depth on the main line (castle or the mazes right above it); a diggable
                           # level is dug down from the pile (scared monsters don't interrupt a dig)
# castle (castle_logic): dig straight east from the west maze into the courtyard instead of exploring for the
# maze's single join (the maze walls outside the castle map are diggable)
# ON (train 3.3, power): castle arrival kit suite 0/61 -> 3/61 crossings with the castle set; acts only on the castle level (score banked)
CASTLE_WEST_DIG = True
# castle: no retreat up the castle's '<' while the passage is on (it leads onto Medusa's level next to her
# when she is castle-1: 2 of 61 real kits 'petrified by Medusa' in pwc-dp1)
# ON (train 3.3, power castle set)
CASTLE_NO_RETREAT = True
# a hunger prayer from this gap (instead of FAINT_PRAYER_GAP / WEAK_PRAYER_GAP) when a hostile within
# THREAT_RADIUS can reach us while Fainting, or while Weak with at most THREAT_WEAK_MARGIN nutrition left
# (0: off). 9 of 10 Dlvl-1 deaths in the base runs were fainted next to ordinary monsters at gaps 950-1110.
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 0)
THREAT_PRAYER_GAP = 1000
THREAT_RADIUS = 5
THREAT_WEAK_MARGIN = 15
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 4)
THREAT_MIN_DIFFICULTY = 99
# the difficulty trigger only from this gap (0: THREAT_PRAYER_GAP)
THREAT_DIFF_GAP = 0
# this many walking hostiles within THREAT_RADIUS count as a threat (99: only difficulty / Elbereth-ignorers / HP)
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 2)
THREAT_MIN_COUNT = 99
# ... or our HP below this fraction (a faint on a smudged Elbereth took a 90-HP XL7 to 49 in one faint)
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 0.5)
THREAT_HP_FRAC = 0.75
# ... or Fainting with no intact Elbereth under us and a walking hostile within THREAT_NE_RADIUS
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
THREAT_NO_ELBERETH = True
THREAT_NE_RADIUS = 3
THREAT_NE_MIN_DIFFICULTY = 3
# find the kill square of our melee/thrown kills from the attack itself, and of pack kills from the corpse
# glyph, when the glyph-disappearance test misses it (27% of kills: their corpses were never eaten)
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
CORPSE_TRACK = True
# walk to fresh (<= CLAIM_MAX_AGE turns) edible corpses within CLAIM_DIST steps and eat them, before the pet
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
CLAIM_CORPSES = True
CLAIM_DIST = 3
CLAIM_MAX_AGE = 15   # 25 tried 2026-09-30 (dev139 vs dev135, fresh seeds): hunger prayers 0.36 -> 0.43/1k, Sokoban entries 8 -> 5; kept 15
# Experimental ownership handoff; keeps existing corpse rules and eye safety.
PASSIVE_EYE_CORPSE_CLAIM = False
# eat poisonous corpses (not only when Weak) at HP >= max(POISON_EATS_MIN_HP, 60%) during the tour
POISON_EATS = False   # (2026-09-30 q12poison vs q11base: same hunger prayers per 1000 turns, games 30% shorter, median depth 5 -> 3: keep off)
POISON_EATS_MIN_HP = 40
# Store lichen while not Weak when enabled; normal pack capacity limits collection, not this count.
# This count still limits the mixed lizard reserve (0: disable floor-meal deferral).
LICHEN_RESERVE = 0
# the Dlvl 1 grind ends (DIVE_XL) only fed: Not Hungry within DIVE_FED_GAP turns of the last hunger prayer, or
# carrying >= DIVE_FED_FOOD nutrition; else it waits for the next hunger prayer (at most DIVE_FED_MAX_WAIT turns)
DIVE_FED = False
DIVE_FED_GAP = 500
DIVE_FED_FOOD = 400
DIVE_FED_MAX_WAIT = 2000
# longer hunger-prayer gaps in the tour only (0: WEAK_PRAYER_GAP / FAINT_PRAYER_GAP): with FAINT_GUARD(_IDLE)
# holding Elbereth through faints, rnz(350) fails 2.3% of prayers at a 1200 gap, 1.8% at 1400, 1.0% at 1700
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 0)
TOUR_WEAK_PRAYER_GAP = 1000
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 0)
TOUR_FAINT_PRAYER_GAP = 900
# per-XL tour gaps [[min_xl, weak_gap, faint_gap], ...] (the highest min_xl <= XL wins; overrides TOUR_*)
TOUR_GAPS_BY_XL = []
# the low-HP prayer only at pray.c's critically_low_hp (EXACT_PRAYER's HP rule without its turn-100 first prayer)
LOWHP_EXACT = False
# hunger-prayer gaps while diving at depth >= DIVE_GAP_MIN_DEPTH (0: WEAK_PRAYER_GAP / FAINT_PRAYER_GAP)
DIVE_WEAK_PRAYER_GAP = 1000
DIVE_FAINT_PRAYER_GAP = 900
DIVE_GAP_MIN_DEPTH = 1
# the Weak and Fainting hunger-prayer gap while diving with a digging tool (0: the rules above); see
# agent._dive_tool_hunger_gap
# ON (train 3.3, dive-safety A061): first dive hunger cycle prays from gap 850; guard vs base6 +0.011 (flag fired in 4 games, +0.175, none worse); harness 13/14 vs 7/14
DIVE_TOOL_HUNGER_GAP = 1050   # (bundle 4, was 850) same prayer-failure data
# without STARVE_CLOCK: a Fainting prayer whatever the gap when the faint-length hunger estimate nears starvation
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
STARVE_DEADLINE = True
# Fainting just after a paralysis ended ('You can move again'): pray from this gap (0: off)
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: 0)
STARVE_UNMEASURED_GAP = 1100
# measure a faint from its own screen (not the last update), and not at all after an interrupted counted search
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
FAINT_MEASURE_FIX = True
# log corpse bookkeeping (kills recorded, corpses we stand on and their known age); diagnostics only
CORPSE_DEBUG = False

# robustness (loops and stalls):
# path() walks the BFS distances back obeying the BFS's own diagonal rule (a door entered diagonally was
# retried 90 times in one jf26 game): only changes a path that would have failed
PATH_DIAG_FIX = True
# fight2 lets go of monsters it has faced this many turns without contact, a kill or damage (asleep, immobile,
# out of reach), or after FIGHT_STALL_MOVES consecutive moves among <= 3 squares (the dance), for
# FIGHT_IGNORE_TURNS or until they come adjacent / anything hurts us (0: off; < 0: log only)
# ON (train 2) at 150 in the dive (the tour keeps FIGHT_STALL_TOUR_TURNS): robustness b2 guard 0.3480 vs 0.3479
FIGHT_STALL_TURNS = 150
FIGHT_STALL_MOVES = 30
FIGHT_IGNORE_TURNS = 300
# FIGHT_STALL_GAP (bug fix 2026-09-29, was 10): a stall only ends after this many turns without fight2. rep1 s10042
# (and 43/216 rep games, ~48k turns) danced N/S for 2500 turns in the tour: the item pickup between fight2 calls
# opened 11+ turn gaps, so each stall 'ended (gap)' after ~25 turns and FIGHT_STALL_TOUR_TURNS never came
FIGHT_STALL_GAP = 60
# PASSIVE_LET_GO (bug fix): let a passive monster (floating eye...) go after this many turns in view (0: off)
PASSIVE_LET_GO = 150
# in the tour (the Dlvl 1 grind) only stalls this long are broken, and not by the dance trigger
FIGHT_STALL_TOUR_TURNS = 400
# the same in the Valley of the Dead only (GEHENNOM_DIVE; used while FIGHT_STALL_TURNS is 0)
VALLEY_FIGHT_STALL_TURNS = 25
# walking through known traps (AutoAscend's search relent, the dive's cut-off stairs, TRAP_LAST_RESORT) never
# enters polymorph/fire/sleeping gas/magic/anti-magic/rust traps, nor trap doors/holes/level teleporters in the tour
# ON (train 2): robustness b2 guard; +0.14 over the 2 games it fired in (b1)
SAFE_TRAP_WALK = True
RUST_EXIT_RECOVERY = False  # bounded selected-tile recovery; native/full-game gates first
# exploration with nothing left but searching, while unexplored ground lies beyond a known trap: walk through
# (the safe kinds of) traps at once instead of after ~80 visits' worth of searching one square
# ON (train 2): robustness b2 guard (dive only, after TRAP_RESORT_MIN_TURNS on the level)
TRAP_LAST_RESORT = True
TRAP_RESORT_MIN_TURNS = 1000   # ...once the dive has spent this long on the level
# remember where molds/jellies/floating eyes/gas spores sit and keep the BFS off those squares while they are out of
# sight (a mold on an item pile looks like the pile from afar: check_items looped on it for thousands of turns)
SESSILE_MEMORY = True
# go_to() re-plans to its real target after a path is blocked mid-way (its loop variables overwrote the target,
# so the next round aimed at the blocked square: 'end point is no longer accessible' and a strategy restart)
GOTO_TARGET_FIX = True
# the panic-loop breaker closes a square for 100 turns, not for the rest of the game (the failing moves are
# usually ours: a bear trap, a web; a permanent forbid boxed a Mines dive in for 5000+ turns)
TEMP_FORBID = True
# boxed in by diagonal squeezes while carrying > 600: drop to 550 for a while (a corridor bend held a grind 8000 turns)
UNSQUEEZE = True
UNSQUEEZE_TURNS = 30   # boxed in on one square this long first (the dive only)
# after 3 failed use_container attempts on a floor container, leave that square's containers alone (a take-out
# menu that never matched was retried 45,453 times in one game)
# ON (train 2): the take-out loop (robustness B004) hit jf14 s0 in the train-2 smoke: 11399 panics and 317k steps; with the fix 152 and 36k
CONTAINER_LOOP_FIX = True
# climbing out of a branch (or on the tool quest), known trap doors and holes stay closed: the stairs-cut-off walk
# stepped onto them again and again (base-jf26 s14 fell 42 times in 10k turns climbing out of Mines' End)
CLIMB_NO_FALL = True
# no fight2 moves while we are still in a pit (each try costs a turn and the attacker hits for free)
PIT_AWARE_FIGHT = True
# held by a bear trap: move-attempt diagonally (every diagonal attempt counts, 1 in 5 orthogonal ones: hack.c trapmove)
BEARTRAP_ESCAPE = True
# Lycanthropy (466 of 3158 dev games were infected; uncured Dlvl-1 lycanthropes died ~21% per 1000
# turns): detect 'You dream that you feel feverish' and were changes, never eat our were family's corpses
# (cannibalism: Luck -2..-5, the next prayer fails -- public s13, jf25 s10), treat a were form's HP as
# a buffer (no HP prayers/last resort for it: jf16 s11 and jf25 s9 spent their hunger prayer on the
# rat's HP and starved), and drop the load a rat can't carry so it can eat (public s4 starved Overloaded
# with 5 food items)
LYCAN_FIXES = True
# no lycanthropy cure prayer unless the food runway outlasts the next prayer gap (else wait for the Weak prayer;
# see cure_disease). ON 2026-09-29 (B9: 2 disc16 deaths from cure prayers that spent the hunger prayer)
LYCAN_CURE_WAIT = True
# were_unload drops a were form's load whenever Overtaxed or worse, not only when Weak with food to eat
# t35: jf16 s6 0.602 -> 0.051 (a 9-HP were form dropped all 20 items on Dlvl 3 and never went back for them), jf14 s12
# and arm-jf25 s0 -0.040 each -- off
LYCAN_UNLOAD_ALWAYS = True   # ON again 2026-09-29 WITH WERE_REFETCH (the pile is fetched back after the change back): disc3 s73910 stood ~1500 turns Overloaded
# Weak/Fainting in the tour with no prayer due and a monster within FAINT_GUARD_RADIUS: hold on Elbereth
# instead of fighting (dive_logic.faint_guard; fainted melee deaths were 8 of 18 Dlvl-1 grind deaths)
FAINT_GUARD = True
FAINT_GUARD_RADIUS = 4
# with FAINT_GUARD: also hold on Elbereth with nothing in view, from FAINT_GUARD_IDLE_WEAK turns into Weak and
# while Fainting, until the prayer is due (monsters arriving during a faint get no conscious turn to react to)
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
FAINT_GUARD_IDLE = True
FAINT_GUARD_IDLE_WEAK = 30
# the reactive guard also in the rescue dive after a failed prayer (no idle hold there: the dive must go on)
FAINT_GUARD_RESCUE = False
# Opt-in: public successful Hungry->Hungry rescue, then food-empty Fainting.
# Existing DESPERATE_PRAYER_GAP only; native/feature-active gameplay gates pending.
HUNGER_POST_RESCUE_PRAYER = False
# one-action hold strategies (Elbereth rest, water demon vigil, faint shelter/guard) repeat while their own
# condition holds, instead of letting one step of a lower strategy run between two hold actions
# (dive_logic._hold_loop)
# ON (train 3.2, grind-food A047/A058/t32): 90 games 0.4025 vs 0.3964; in-lane losses 6 vs 10, failed prayers 3 vs 7 (was: False)
HOLD_LOOP = True
# ... only after a failed prayer (the rescue dive): the tour's holds keep their old behaviour
HOLD_LOOP_RESCUE = False
# dev only (never set in the arena): the Nth tour hunger prayer is treated as failed, turning games into rescues
SIM_RESCUE_PRAYER = 0
# Water demon vigil fixes (dive_logic.water_demon_vigil): step off the fountain before engraving (the dip
# leaves us on it: 'You can't write on the fountain!', so the vigil never held), hold while a demon is
# within DEMON_VIGIL_RADIUS (not 2) for DEMON_VIGIL_TURNS. 74 of 975 dipping games released a demon, 22
# of them died within 300 turns.
DEMON_FIX = True
DEMON_VIGIL_RADIUS = 5
DEMON_VIGIL_TURNS = 400
# fight2 never melees a floating eye we can see (the exploration stall breaker's attack-all mode did: 401
# paralysis events in 223 dev games, 35 games died frozen)
FEYE_FIX = False
# no Excalibur dips during a water demon's vigil window (the bot went back to the fountain next to the demon)
DEMON_NO_REDIP = False
# the last resort (unknown wands/potions/scrolls) yields to the Elbereth rest while everything close respects
# Elbereth and we are on one or can engrave (a zap erased it, a bounced ray / potion of sickness killed at 2-3 HP)
LR_ELBERETH = False
# the Elbereth rest never hides from a lone monster one blow kills (difficulty <= 2, not fast), at any HP
REST_FIGHT_WEAK = False
# never kill a gas spore whose blast reaches any @ (or anything in Minetown); its melee is filtered out of fight2
SPORE_SAFE = False
SPORE_SELF_BLAST_GUARD = True  # known adjacent 4d6 death blast must not be potentially lethal
# a floating eye is hit blindfolded (blindfold/towel on, F-attack, off again), else by a throw, else as before
# ON (train 3.4, grind-combat A063): blindfold/towel on before meleeing a floating eye (jf16 s12 replay: no freeze, no rock-mole death)
FEYE_BLIND = True
# a missile/wand/ray hit breaks the Elbereth holds (rest, faint guard/shelter, demon vigil) and fight2's
# wait-on-Elbereth for RANGED_BREAK_TURNS turns: fight2 then closes in on a weak shooter or leaves its line
# ON (train 3.4, A063): a hold breaks when shot/zapped from range; guard vs base7 45 amd64 0.446 vs 0.415, grind deaths 5 -> 1
RANGED_ON_ELB = True
RANGED_BREAK_TURNS = 8

# the item split keeps the digging tool right after the melee weapon, before the armor set: it came after the
# armor, so a heavy armor pickup could push it out -- base8-public s11 took a splint mail on Dlvl 3 and dropped its
# pick-axe (and a food ration), the dive never knew the spot, camped tool-less in the Mines and died there (0.075;
# its castle is at Dlvl 28)
# ON (train 3.5): t35/t36 public s11 kept its pick at that drop step (0.075 -> 0.602 / 0.466), no other game changed by it
TOOL_KEEP_FIRST = True
# the faint guard (and its idle hold) also in a tool-less dive that is not a rescue -- the Mines camp waits
# thousands of turns for a dwarf's pick like the grind waits for XP, but fainted unguarded among the Mines' hostiles:
# base8 tool-less camps fainted 2-23 times, and all 6 died there (large dog, soldier ant, gargoyle, gray unicorn)
# t35/t36: arm-jf25 s5 +0.187, but arm-jf16 s11 0.602 -> 0.126 (held Weak on Elbereth instead of eating and taking the
# dwarf's pick base8 took) and it fired in a deep tool dive in were form (digging_tool() None) -- off
CAMP_GUARD = False
# a welded two-hander (a cursed dwarvish mattock the dive applied: 13% of dwarves' weapons are cursed) leaves no free
# hand, so no Elbereth for the rest of the dive: base5-8 tool dives with a welded mattock scored 0.28-0.39 (4-5 per 90
# games) vs 0.49-0.52 without. pray.c counts it as major trouble (TROUBLE_UNUSEABLE_HANDS: welded and !freehand())
# and fix_worst_trouble uncurses the weapon, so the dive prays for it once WELD_PRAY_GAP turns have passed since the
# last prayer (a major-trouble prayer fails when rnz(350) > gap + 200: 3.9% at 1100). The base8 welds came 806-2431
# turns after the last prayer, all within 3 turns of the dive start
# t36: uncursed the mattock in 3 of 4 welded games, but jf16 s8 0.602 -> 0.445 and s10 0.353 -> 0.206 (the spent prayer),
# arm-jf14 s8 +0.015 -- off
WELD_PRAY = False
WELD_PRAY_GAP = 1100

# Never dig or zap digging down on a staircase (rescue agent, 78a30e1; ported by hand for train 2): the square
# under '@' is unknown on arrival, so _diggable_spot took the arrival '<' for floor, and a wand of digging
# zapped there only says 'The beam bounces off the stairs' -- the dive zapped again until the wand was empty
# (6 of 90 baseline games, up to 5 charges = 5 levels each; jf16/5, jf27/1).
WAND_STAIRS_FIX = True

# SHOP_GUARD (off, pick-hunt): BUY_FOOD picks up nothing for sale while we have teleportitis without teleport
# control -- base4-jf14 s10 ate a leprechaun on its grind ('You feel very jumpy.'), picked up a food ration in a
# Dlvl-3 shop and teleported out before paying it ('You escaped the shop without paying!'): Keystone Kops, then the
# shopkeeper and his wand of striking killed the XL-8 dive; and the dive fetches no dwarf's pile in a shop.
# ON (train 3.1): no shop pickups with uncontrolled teleportitis, no pile fetch in a shop (jf14 s10: teleported out unpaid, killed by the shopkeeper)
SHOP_GUARD = True

# SHOP_DROPDIG (ON, bug fix, 2026-09-29): a shopkeeper keeps anyone carrying a pick-axe or mattock out (shk.c u_entered_shop:
# carrying(PICK_AXE) -> 'Will you please leave your pick-axe outside?'), so BUY_FOOD never ran for pick carriers.
# Drop the digging tools on the square outside a refused door of a shop that can sell food (general store,
# delicatessen, health food store, unknown), shop, then walk back and pick them up.
SHOP_DROPDIG = True
SHOP_DROPDIG_MAX = 1500      # fetch the tools back after this many turns whatever happened
SHOP_DROPDIG_BROWSE = 400    # ... or after this many with no affordable food found in the shop

# UNBOX (ON, bug fix 2026-09-29): boxed in by boulders for 100 turns -> push them, else break one with a pick
UNBOX = True

# HEAL_BEFORE_WAND, LR_TELEPORT (ON, bug fixes 2026-09-29): drink a known healing potion before a danger zap;
# the last resort reads a known teleportation scroll / zaps a known teleport wand at itself
HEAL_BEFORE_WAND = True
LR_TELEPORT = True

# UNSTICK_BLINDFOLD (ON, bug fix 2026-09-29): retry removing a worn blindfold/towel; pray for a cursed one
UNSTICK_BLINDFOLD = True

# ELBERETH_DIG_WAND (test 2026-09-29): engrave Elbereth with a wand of digging (True, current) or keep its charges
# for escapes (False). b22: 34/116 games engraved with it 120 times; deaths at 5 HP found it empty.
ELBERETH_DIG_WAND = False   # (2026-10-10) keep digging charges for the escape: disc137 s35415 engraved Elbereth with its digging wand until it was spent, then died at 4 HP with no way down
# ELBERETH_LIGHTNING (2026-09-30, David): below 50% HP a wand of lightning may burn Elbereth too (it blinds; the rest
# continues blind on our own burned square)
ELBERETH_LIGHTNING = True

# REST_STALEMATE (ON, bug fix 2026-09-29): stop an Elbereth rest held 100 turns at >= 90% HP (150 turns off)
REST_STALEMATE = True

# BLOCKED_TILE_FORBID (ON, bug fix 2026-09-29): a tile a monster blocked 20 times in 200 turns is avoided for 100
BLOCKED_TILE_FORBID = True

# Experimental: native retry fix passes, adverse full-game outcome unresolved.
CONFIRMED_BLOCKER_COOLDOWN = 0

# SOKO_BREAKTHROUGH (OFF 2026-09-29): smokesk showed the prize is cut off by unfilled holes (no crossing them), not by
# boulders -- breaking boulders cannot reach it; kept for reference
SOKO_BREAKTHROUGH = False
SOKO_PIT_WALK = True   # (2026-09-30) a dead entry board (pits, not holes): walk through the pits to < instead of dropping
SOKO_STRIKE_BREAK = True   # (2026-09-30) dig-break (pinned monster behind a boulder) may use an identified wand of striking
SOKO_TRAVEL_WALK = True   # (2026-09-30) a plan square travel did not reach but our BFS can: walk there (travel stops at every hostile in view)
SOKO_TERRAIN_HOLES = True   # (2026-09-30) the puzzle-open check reads open holes from #terrain (NetHack memory) every 50 turns
SOKO_BLOCK_CLEAR = True   # (2026-09-30) a blocked Sokoban square shown as lit empty floor is unblocked
TERRAIN_BARE = False   # (2026-09-30, David) every #terrain check also reads option a (no monsters/objects/traps): floor, doors and stairs under items
FAST_KILLER_VIGIL = True   # (2026-09-30) stay on Elbereth while a fast deadly Elbereth-respecting monster was seen within 20 turns
SOKO_MIMIC_FIGHT = True   # (2026-09-30) a refused Sokoban push onto an item = a mimic: walk next to it and fight it
SOKO_SIDE_HOLD = True   # (2026-09-30) B20: a Sokoban side fight holds the position until the pinned monster is gone (80 turns max)
ENGULF_PRAY = True   # (2026-09-30) engulfed at HP < 1/7 max: pray (safe) instead of hitting (ochre jelly acid splash killed us)
SOKO_TOP_REST = 0.6   # (2026-09-30) Sokoban top level (treasure zoo) below 60% HP and quiet: rest ...
SOKO_TOP_REST_UNTIL = 0.9   # ... until 90% before going on
BUY_FOOD_PEACEFUL_OK = True   # (2026-09-30) peaceful monsters in view (Minetown) no longer block buying food
SHOP_FOOD_LOOK = True   # (2026-09-30) walk onto unpriced food in food-selling shops to learn prices (then buy_food buys)
SELL_FOR_FOOD = True   # (2026-09-30) in a general store/deli with < 60 gold and < 800 food: sell a spare weapon/armor for food money
FAINT_GUARD_FIGHT_XL = 0   # (2026-09-30, A/B) Weak (not fainting) at XL >= this and 70%+ HP: fight monsters of difficulty <= XL-3 instead of hiding
CALM_FOOD_PICKUP = False  # Collect one owned underfoot meal before discretionary movement when the pack has no food.
EAT_OVER_FIGHT = True   # (2026-09-30) Weak+ with no mobile hostile adjacent: eating from the pack outranks the fight strategy
ELBERETH_RETRY_CAP = True   # (2026-09-30) 2 failed Elbereth tries on one square under attack within 10 turns: no more there for 20 turns
SOKO_NAV_RECOVER = True   # (2026-09-30) the Sokoban route takes no stairs below 60% HP or within 100 turns of a retreat
SOKO_GATHER = os.environ.get("JF_SOKO_GATHER", "1") == "1"   # (2026-09-30) pick up items (food first) in Sokoban when no hostile is within 5







# SACRIFICE_TIMEOUT_SIGNAL (ON, port 2026-09-29): sacrifice messages that mean 'prayer timeout 0' make prayer safe
SACRIFICE_TIMEOUT_SIGNAL = True

# LUCK_LEDGER (ON, port 2026-09-29): Luck-loss messages block prayer until Luck times out (600 turns per point)
LUCK_LEDGER = True

# Stunned/confused movement can hit adjacent peacefuls or an unprotected floating eye.
# Preserve nondirectional fight alternatives before the final step safety guard.
DISORIENTED_PEACEFUL_GUARD = True

# WERE_REFETCH (ON 2026-09-29): walk back and pick up what an Overloaded were form dropped, once ourselves again
WERE_REFETCH = True

# SOKO_NAV_TRAPS (ON, bug fix 2026-09-29): the Sokoban route walks through known traps when they cut off the stairs
SOKO_NAV_TRAPS = True

# FEYE_BLOCKER (ON, bug fix 2026-09-29): pinned 300+ turns by a floating eye with no safe attack -> melee it anyway
FEYE_BLOCKER = True

# GAS_ESCAPE (ON, bug fix 2026-09-29): walk out of a stinking cloud
GAS_ESCAPE = True

# MEDUSA_DIG (ON 2026-09-29): under JF_NO_DIG, still dig down on Medusa's level after 800 turns there
MEDUSA_DIG = True

# SOKO_SEARCH_STATES / _SECONDS (2026-09-29): budget of the Sokoban exact search (was a 30000-state BFS)
SOKO_SEARCH_STATES = 30000   # (2026-09-29) was 150000: 8 concurrent games of big Sokoban searches filled 48 GB
SOKO_SEARCH_SECONDS = 25

# STRATEGIC_DIG_TURNS (2026-09-29): under JF_NO_DIG, the dive may dig down after this many turns stuck on one level (0: off)
STRATEGIC_DIG_TURNS = 1500

# ESCAPE_BEFORE_RISKY_PRAYER (ON, bug fix 2026-09-29): critical HP + known escape + prayer gap < 1000 -> escape first
ESCAPE_BEFORE_RISKY_PRAYER = True

# SOKO_FULL_SOLVE (ON 2026-09-29): the Sokoban exact search plans for all holes (dead squares + freeze pruning)
SOKO_FULL_SOLVE = True
# SOKO_OPUS (2026-09-29, David): when BotHack's table and the exact search both fail on a Sokoban board, ask Claude Opus
# through the headless Claude Code CLI for a full push plan, validated on our board model before use (opus_soko.py)
SOKO_OPUS = False
# SOKO_RECOVER (2026-09-29, David): when BotHack's table is off, solve the whole observed board with the vendored
# sokorecover 0.2 package (soko_recover.py) instead of the 30000-state exact search; Opus is not used
SOKO_RECOVER = True
SOKO_RECOVER_SECONDS = 20
# SOKO_SIDE_FIGHT (2026-09-29): a monster pinned past a boulder is force-fought from a floor square next to it
SOKO_SIDE_FIGHT = True
# SOKO_HOLE_CHECK (2026-09-30): remembered holes are checked against the boulder count (a filled hole uses one boulder)
SOKO_HOLE_CHECK = True
# SOKO_BFS_FLOOR (2026-09-30): the Sokoban solver's floor is the BFS walkable mask go_to uses (not the raw level map)
SOKO_BFS_FLOOR = True
SOKO_EXCL_FALLBACK = True   # (2026-09-30) no plan -> retry with seen-but-unwalkable official floor as floor before dropping
# SOKO_NETHACK_MEMORY (2026-09-30, David): Sokoban holes from #terrain (NetHack's memory), plan squares reached with '_'
# travel (NetHack's pathing) -- replaces our own hole memory and BFS reachability for the solver
SOKO_NETHACK_MEMORY = True
# SOKO_AMMO_RESERVE (2026-09-30): before Sokoban is done, don't throw the last N missiles in ordinary fights (0 = off)
SOKO_AMMO_RESERVE = 5
# Same-commit evaluation control; False restores nominal-ammo planning only.
# Firing permission and every reserve/release rule remain unchanged.
RANGED_PLANNING_PERMISSION = True
# READ_SAFE_BEFORE_SOKO (2026-09-30, David): no read-test of a scroll that may be punishment/amnesia before Sokoban is done
READ_SAFE_BEFORE_SOKO = True
# SOKO_OFFICIAL_FLOOR (2026-09-29): the Sokoban exact search / Opus plan on the official map's floor (soko_maps.py), not
# only the squares we've seen as walkable
SOKO_OFFICIAL_FLOOR = True

# SOKO_HOLE_MEMORY (ON, bug fix 2026-09-29): never path onto a remembered Sokoban hole hidden under items
SOKO_HOLE_MEMORY = True

# SOKO_EXPLORE_HERE (ON, bug fix 2026-09-29): the Sokoban route explores the candidate Oracle level itself
SOKO_EXPLORE_HERE = True
# Diagnostic route trade-off; default preserves the existing search/ping-pong fix.
# NetHack3.6.7 dungeon.def:22-24, dungeon.c:350-379: Oracle5..9, branch one floor below.
SOKO_ORACLE_EXPLORE_TURNS = 1500
HUNGER_FOOD_EXCURSION = False  # Experimental finite first-D2 food trip; no default route/XL change.

# READ_SCROLLS (ON 2026-09-29, David: identify the pile first): read-test unknown scrolls in open room squares when safe
READ_SCROLLS = True

# QUAFF_TEST (ON 2026-09-29): drink-test one potion per unknown appearance when safe (identify the pile)
QUAFF_TEST = True

# WEAR_GOOD_RINGS (ON 2026-09-29): put on identified slow digestion / free action / poison res / protection / +dmg rings
WEAR_GOOD_RINGS = True
# (2026-09-29) put on unidentified amulets (life saving / reflection / ESP) when non-cursed or a prayer is safe
WEAR_UNKNOWN_AMULETS = True   # off was worse: disc38 vs disc36 shorter 13 / longer 5, prizes 5 -> 1

# SOKO_TOP_EXTRA (2026-09-29): extra Sokoban turns on the top level while pushes still happen
SOKO_TOP_EXTRA = 4000

# BAG_OF_HOLDING (2026-09-29): the Sokoban prize bag (found on its prize square, not an amulet) is learned as a
# bag of holding; identified non-emergency potions/scrolls/wands go in it (never cancellation, bags, unknown
# wands -- pickup.c mbag_explodes). Contents weigh (x+1)/2, blessed (x+3)/4, cursed 2x (mkobj.c weight). A
# cursed bag loses each item 1/13 per opening (boh_loss: '... vanished!'): then the bag is abandoned.
BAG_OF_HOLDING = True

# (2026-10-10) BUNDLE 6 -- REJECTED (disc142: Sokoban entered 70 -> 57; split disc143/144: BAIT_WAIT the Sokoban
# culprit, the rest still -1.25 +- 0.80 depth); all off, code kept for single-flag retests. borrow audit (BotHack / Astra, verified by a skeptic pass; bench/borrow_audit.json)
SPEED_FASTER = False          # is_monster_faster from monst.c speed vs ours (12; 15 from XL 7), not a name list
MELEE_THREAT_ORDER = False    # hit the adjacent hostile with the highest their_dpt / time-to-kill first
BAIT_WAIT = False             # a walker at distance 2 and nothing adjacent: wait for it instead of stepping in
ELB_STEP_ENGRAVE = True      # can't engrave here (refused / stairs / altar / fountain / sink): step to a square that can
MAIN_SCARE = True            # scare monster drop vs Elbereth-ignorers in the main dungeon / Mines from Dlvl 5 (known scrolls)
MAXHP_QUAFF = False           # surplus healing potions (keep the best 2) drunk at full HP for max HP
ZAPPER_OFFLINE = False        # keep off the 8 lines of a monster seen zapping a wand in the last 20 turns

# (2026-10-10) HAIKU_ITEMS: Claude Haiku 5.5 decides item actions in calm moments (autoascend/haiku_items.py)
HAIKU_ITEMS = False
GEMINI_CACHED_CORE = False  # opt-in Gemini-only Responses route on existing guarded strategic executor
ITEM_ADVISOR_PROVIDER = 'anthropic'  # 'deepseek' opt-in; unsupported values fail closed
DEEPSEEK_STRATEGIC = False  # opt-in strategic consultant; valid only when ITEM_ADVISOR_PROVIDER=deepseek
DEEPSEEK_INTENSIVE = False  # experimental event-driven consultation, shared calm/cap guards
DEEPSEEK_EVENT_GAP = 30     # changed inventory/level/XL/stair decision debounce
DEEPSEEK_IDLE_GAP = 500     # unchanged-state heartbeat; not a food/prayer policy
DEEPSEEK_MODEL = 'deepseek/deepseek-v4.1-flash-1017'
DEEPSEEK_REASONING = 'high'
DEEPSEEK_MAX_TOKENS = 65536  # technical answer limit, not a spend cap
DEEPSEEK_TIMEOUT = 120       # total consultation bound; up to2 attempts of60s
DEEPSEEK_HISTORY_BYTES = 2000000
HAIKU_SELECTIVE = False  # experimental: at most one high-confidence intervention, otherwise none
HAIKU_ACTION_MENU = False  # experimental: show guard-approved candidate action/letter/bag tuples
HAIKU_HIGH_VALUE_ONLY = False  # experimental: skip calm detection/light and unneeded drop turns
HAIKU_MODEL = 'claude-haiku-5-5'
HAIKU_ENV_SNAPSHOT = False  # capture public scene for offline comparison; never changes the live prompt
HAIKU_DRY = False          # ask Haiku but never act (flow-invariance check: must replay the no-Haiku game exactly)
HAIKU_NO_THINKING = True  # 1.5 s vs 2.6 s per call, same held-out quality
HAIKU_HUNGER_PLANNING = False  # candidate: cached hunger facts + calm, native-verified meal action
HAIKU_EFFORT = 'low'      # preserve baseline; high/adaptive is a separate experiment
HAIKU_MAX_CALLS = 200     # Anthropic only; DeepSeek has no per-game call limit
HAIKU_MIN_GAP = 300       # turns between calls when the inventory changed
HAIKU_MAX_GAP = 1000      # call anyway after this many turns

_raw = os.environ.get('JF_CFG')
_applied = set()
if _raw:
    for _name, _value in json.loads(_raw).items():
        if _name in globals() and not _name.startswith('_'):
            globals()[_name] = _value
            _applied.add(_name)

# JSON object keys are strings
GRIND_LEVELS = {int(_k): int(_v) for _k, _v in (GRIND_LEVELS or {}).items()}

if TOUR_FIXES is not None:
    EARLY_FIXES = LATE_FIXES = bool(TOUR_FIXES)
if LATE_FIXES:
    HAZARD_FIXES = True

# SOKO_EYE_KILL (ON, bug fix 2026-09-30): a floating eye on a square the Sokoban plan needs -> walk next to it and kill it
# (it never moves in the 300-turn wait; dev103 s21145)
SOKO_EYE_KILL = True

# SOKO_THROW_BLOCKER (ON, bug fix 2026-09-30): a monster blocking a Sokoban push from behind a boulder, no square next to
# it reachable -> throw ammo/junk over the boulder at it (dbg107 s10324)
SOKO_THROW_BLOCKER = True

# SPORE_MELEE_HP (bug fix 2026-09-30): melee an adjacent gas spore at >= this HP (and >= 70% of max); blast max 24
SPORE_MELEE_HP = 40

# RETREAT_REST (bug fix 2026-09-30): for this many turns after a retreat upstairs, the '>' back to that level waits for
# HP >= 95% (0: off)
RETREAT_REST = 500

# SOKO_GO_UP (bug fix 2026-09-30): a solved Sokoban level walks straight to its reachable up stairs (dev122 s10307)
SOKO_GO_UP = True

# fast heavy hitters that respect Elbereth: never wipe our Elbereth within 40 turns of seeing one (dbg127/128 s10307)
WIPE_FAST_NAMES = frozenset({'leocrotta', 'jaguar', 'winter wolf', 'warg', 'hell hound', 'owlbear', 'soldier ant',
                             'wumpus', 'jabberwock', 'tiger', 'large cat', 'warhorse', 'ki-rin'})

# SOKO_TABLE_RESYNC (2026-09-30): a BotHack table walk with no boulder on it = table out of sync -> exact search at once
SOKO_TABLE_RESYNC = True
SOKO_TABLE_EXHAUST_RECOVER = True  # Native recovery before dropping an exhausted table with holes remaining.

# SOKO_TOP_RETREAT (2026-09-30): Sokoban top level below 40% HP (55% with the prayer used) -> heal on the solved level below
SOKO_TOP_RETREAT = False   # off: dbg138 fired 2x in 4 games, the stairs are mostly too far from the zoo; 10337 died sooner
SOKO_LIGHTNING_RETREAT = True  # Retrace recently walked tiles to cover after blinding lightning.

# SOKO_CLEAR_SLEEPERS (2026-09-30): solved top level -> attack monsters that haven't moved for 50 turns (zoo sleepers)
SOKO_CLEAR_SLEEPERS = True

# SOKO_BLIND_WAIT (2026-09-30): blinded in Sokoban -> Elbereth once, then wait it out (dbg149 s10347)
SOKO_BLIND_WAIT = False   # off: dbg150/151 -- 10336 died on L3 both times (reached the top without it), 10347 mixed

# SOKO_OFFTABLE_MAX_BOULDERS (2026-09-30): leave the BotHack table for the exact search only at or below this many boulders
SOKO_OFFTABLE_MAX_BOULDERS = 10

# (2026-10-09) STALL_EAT: fresh floor corpses within STALL_EAT_DIST outrank fight2 while no mobile hostile is within 3
STALL_EAT = False   # disc34 vs disc33: turns 21140 -> 17111, hunger deaths 12 -> 17, Sokoban entries 20 -> 11 -- reverted
STALL_EAT_DIST = 5

# (2026-10-09) NO_WET_DIG: never dig down beside water when all reachable floor borders it (2/44 disc33 deaths drowned)
NO_WET_DIG = True

# (2026-10-09) PASSIVE_MELEE: melee acid blobs and red/green/yellow molds with HP to spare (combat/monster_utils)
PASSIVE_MELEE = True
ACTIVE_SLOW_FIGHT_OWNERSHIP = False  # ranged-only is not harmless: retain native combat near active slow attackers

# (2026-10-09) STRANGLE_REMOVE: on the Strngl status take off a worn non-cursed amulet before praying (agent.emergency_strategy)
STRANGLE_REMOVE = True

# (2026-10-09) TURN_ACCOUNT: log which strategy owns the game turns ('TURNS t=...' every 1000 turns, agent._turn_account)
TURN_ACCOUNT = True

# (2026-10-09) GRIND_HOARD: during the grind keep carried food for when a hunger prayer is unsafe (JF_EAT_WHEN_HUNGRY elsewhere)
GRIND_HOARD = True   # 132 seeds: on (disc44) vs off (disc45): Weak/Fainting deaths 39 vs 55, depth +0.91 +- 0.79
# Experiment: extend the carried-food reserve through ordinary play (not the dive).
FOOD_RESERVE_NORMAL = False

# (2026-10-09) REWEAR: wear_best_stuff above fight2 when no mobile hostile is within 2 (unworn armour after a seduction)
REWEAR = True

# (2026-10-09) FROZEN_PET_AVOID: 'X doesn't seem to move!' (paralysed pet won't swap) -> avoid its square 20 turns
FROZEN_PET_AVOID = True

# (2026-10-09) EXCAL_SEEK: travel to a visited main-dungeon level with a known fountain to dip for Excalibur
EXCAL_SEEK = True

# (2026-10-09) DWARF_HUNT_PEACEFUL: the tour's hunt of peaceful dwarves for a pick-axe (dive_logic.hunt_strategy)
DWARF_HUNT_PEACEFUL = True

# (2026-10-09) EXCAL_ORACLE: with no fountain known, EXCAL_SEEK goes to the Oracle level (four fountains at its centre)
EXCAL_ORACLE = False   # WIP: explore1 returns at once on the Oracle level, the centre is never reached (xp10422)

# (2026-10-09) RETREAT_BELOW: override for dive_logic.RETREAT_BELOW (retreat_upstairs HP fraction; None = 0.35)
RETREAT_BELOW = 0.5   # disc66 vs disc53 (132 seeds): depth +0.61 +- 0.35, turns +0% +- 2%, 40/132 games changed

# (2026-10-09) DET_SOKO: Sokoban solver budgets in expansions/states, not seconds (run-to-run noise; soko_recover)
DET_SOKO = True   # disc71 vs disc72 (same config twice): 5/132 games differ (was 35 without); vs time budgets -1% +- 0.7%
DET_SOKO_EXP = 40_000
DET_SOKO_EXP_LONG = 80_000
DET_SOKO_SAFETY_S = 60

# (2026-10-09) UNLOAD_TO_EAT: Hungry+ and Stressed+ with food carried -> drop heavy junk so eat.c lets us eat
UNLOAD_TO_EAT = True

# (2026-10-09) priority redesign step 1: one fight-outcome model (agent.fight_outlook) shared by the survival layers
FIGHT_OUTLOOK_BELOW = 0.2    # elbereth_rest / retreat_upstairs also trigger when the predicted end HP < this (None: off)
FIGHT_OUTLOOK_CAL = 0.6      # their_dpt calibration: observed / predicted damage ~0.5-0.6 over 2723 turns

# (2026-10-09) priority redesign step 2 (off until tested): more consumers of agent.losing_fight()
OUTLOOK_ESCAPE = True    # disc76 vs disc75 (132 seeds): depth +0.45 +- 0.23, deeper 10 / shallower 2
OUTLOOK_HEAL = True     # quaff known healing when predicted lost and HP < 60%
OUTLOOK_POSITION = False # fight2: a losing group within 3 -> don't approach, prefer corridors

# (2026-10-09) EXCAL_SEEK_MAX_TRIPS: departures per fountain level (disc71: 2145 trips for 83 arrivals)
EXCAL_SEEK_MAX_TRIPS = 4

# (2026-10-09) ALTAR_BUC_SEEN: altar BUC-testing keyed on item.buc_seen (it never ran: unknown BUC was rewritten to uncursed)
ALTAR_BUC_SEEN = True

# (2026-10-09) UNIHORN: apply a non-cursed unicorn horn for conf/stun/hallu/blind/sick (before the emergency prayer)
UNIHORN = True

# (2026-10-09) WET_UNKNOWN: on a level with water, unseen neighbours count as wet for digging down (review: drownings)
WET_UNKNOWN = True

# (2026-10-09) SOKO_PRE_ELBERETH: in Sokoban engrave Elbereth before a monster we'd lose to reaches us (review #1)
SOKO_PRE_ELBERETH = True

# (2026-10-09) review #3 (AC): donate 400 x XL to a temple priest for protection; refuse a foocubus' 'Shall I remove'
BUY_PROTECTION = False
KEEP_ARMOR_FOOCUBUS = True   # disc85: 3 prompts in 132 games, depth +0.27 +- 0.23; correct play

# (2026-10-09) ALTAR_PICKUP_BACK: pick the altar-tested items straight back up
ALTAR_PICKUP_BACK = True

# (2026-10-09) READ_IN_GRIND: read-test scrolls during the Dlvl 1-3 grind despite READ_SAFE_BEFORE_SOKO (off until tested)
READ_IN_GRIND = False

# (2026-10-09) ELBERETH_RETRY_LOSING: a garbled dust Elbereth (28%: engrave.c 1/25 per char) is rewritten at once when losing
ELBERETH_RETRY_LOSING = False

# (2026-10-09) ITEM_ID_MSGS: narrow appearances from quaff/read-test messages that don't formally identify (item_id.py)
ITEM_ID_MSGS = True   # disc89: 162 narrowings, identified share 0.33 -> 0.37, depth +0.24 +- 0.25; 24/24 correct vs game memory (xt5, fixed probe)

# (2026-10-09) ID_MENU_PICK: select an item in the identify scroll's menu (it was auto-confirmed empty: every identify wasted)
ID_MENU_PICK = True
# (2026-10-09) READ_KNOWN_IDENTIFY: read known identify scrolls while unknown rings/wands/amulets/potions/scrolls are carried
READ_KNOWN_IDENTIFY = True   # idscr2 smoke: 3 identify reads, each identified a potion/ring
# (2026-10-09) READ_BY_PRICE: read unknown scrolls by price group (wiki doctrine): 20-80 anywhere but Sokoban, 100 after Sokoban, 200/300 never
SPARE_COALIGNED_UNICORN = True   # never melee the co-aligned unicorn (-5 Luck)
SINK_SELECTIVE = True   # sink only duplicate / trial-silent / cursed / 100 zm rings
SOKO_ZOO_READY = True   # open the Sokoban zoo only at >= 95% HP with the prayer available (waits <= 1500 turns)
SOKO_FRESH_ZOO_ENTRY = False  # One cardinal step into a freshly opened, clear gate when ready.
QUIET_UNLOCK = True   # unlock locked doors with a key/lock pick instead of kicking (soko zoo wakes on a kick)
ESCAPE_CROWD = True   # escape decision counts hostiles within 2 squares; fires at any HP when the fight is lost (test overnight)
ITEM_USE = True
ITEM_USE_ESCAPE = False
ITEM_USE_V3 = True
RECOVER_SACRIFICE = False
STUCK_QUIT_TURNS = 30000
PRAYER_FAIL_PERMANENT = False
# Experimental initial food reserve bridge; never applies after a prior prayer.
# Off until a feature-active replay and later-failure controls are reviewed.
HUNGER_INITIAL_REFILL = False
FOF = False             # fight-or-flight v1: leave by stairs when the fight is lost / after an HP prayer / vs a crowd
FOF_LOSING = 0.35       # outlook threshold (outlook is calibrated x0.6, so 0.35 here ~ 0.2 at full damage)
FOF_MAX_STEPS = 8   # after a failed prayer, no more prayers except certain death (pray.c ugangr); known wands that do 'Nothing' are empty   # quit a game stuck on one level this long (lost anyway; it stalled batches ~40 min)   # after a failed prayer, sacrifice at a co-aligned altar until the god is mollified (test)   # items by predicted danger: wands/speed when outlook < 0.5 or a tough monster, escape < 0.25; identify/enchant armor when calm (test)   # lost fight: escape item first; heal only when it changes the outcome (test)
ITEM_USE_WAND_V1 = False   # v1 wand trigger (HP < 60% vs a real threat); set False for v2 = only when the fight is lost   # use known items: healing potions + attack wands in fights, enchant weapon / remove curse / speed / magic mapping between fights, wider ring list
HEAL_POTIONS = True   # drink known healing potions in HP emergencies
TEST_ON_ELBERETH = True   # quaff/amulet/ring use-tests only standing on Elbereth
CERTAIN_DEATH_LUCK_BYPASS = True   # strangling/stoning: pray even inside a Luck-penalty window
FEYE_BLOCKER_SOKO_ONLY = False   # disc110: hunger deaths 29 -> 35 (the melee existed for eye-pinned starvation); off
GOAL_KEEP = True    # key items (horn, digging, marker, lamp, bag, good rings/amulets) kept ahead of daggers/food; no dagger cap (the cap was the disc105 cost)
GOAL_DAGGER_CAP = None
GOAL_DUPLICATES_AFTER_FOOD = False  # defer surplus horns/same-type armor until food is packed
POWER_CORPSES = True   # detour for wraith / floating eye (until telepathic) / giant corpses when safe
KILL_NAME_FIX = True   # record kills of capitalised species (Woodland-elf, Uruk-hai...) so their corpses get eaten
GAZE_OUTLOOK = True   # pyrolisk gaze in the fight outlook; melee the pyrolisk first
ARMOR_WEAR_ID = True   # wear unidentified armor known not cursed when P(bad type) <= 5% (item_id.armor_risk); pet-test it
NONCURSED_MODEST_ARMOR = False  # development: permit public noncursed plain armor with nominal 1 AC gain
SHARED_ARMOR_POLICY = False  # development gate: one public transition policy for ordinary/advisor armor
KEEP_LIZARD = True   # always carry one lizard corpse (stoning cure); never eat the last one unless Fainting
SLEEPY_AMULET = True   # remove an unknown worn amulet after an unexplained 'You fall asleep'
GENOCIDE_TARGETS = True   # genocide 'c' (blessed) / soldier ant / minotaur instead of ravens
PEACEFUL_NO = True   # answer 'n' to 'Really attack?' (except the dwarf hunt)
REGEN_RING = True   # identify regeneration by off-cycle healing; wear it only when wounded / in a losing fight
TRIAL_RING_TIMEOUT = 300   # take off a trial ring that stayed silent this long (regeneration/hunger eat food)
BUC_ODDS = True   # mkobj.c curse likelihoods: a not-cursed unknown ring is a safe trial (item_id.posterior)
PET_BUC_TEST = True   # drop an unknown-BUC ring/amulet in the pet's path: 'reluctantly' = cursed (dogmove.c)
SINK_RING_ID = True   # drop unknown rings down sinks (do.c dosinkring) -- slow digestion comes back
READ_EVERYWHERE = True   # scroll reading in the dive too (it ran only in exploration/tour)
READ_STACKS = True   # pre-Sokoban: read a label held 2+ (most likely identify)
READ_BY_PRICE = True   # disc93 neutral; ID doctrine -> on

# (2026-10-10) turns_on_level = turns spent on the level over all visits (was: since first seen)
TURNS_ON_LEVEL_FIX = True
BEARTRAP_ROCK = True   # bear trap escape: diagonal attempts into rock count too (hack.c trapmove before test_move)
EAT_BEFORE_RISKY_PRAYER = True   # hunger: eat carried food instead of praying < 1500 turns after the last prayer
SHARED_FOOD_PRAYER_ELIGIBILITY = False  # candidate: native-correct, selected prize control lost; not promoted
MATTOCK_KEEP_SHIELD = True   # take the shield off to dig with a mattock, don't drop it
GRIND_STAGNANT = 3000   # grind one level deeper (max Dlvl 3) after this many turns without an XL gain
SOKO_EXIT_BREAK = True   # diving out of a dropped Sokoban level sealed by boulders: break one on the way to '>'
VIGIL_REENGRAVE = True   # fast Elbereth-respecting killer adjacent + smudged engraving: write Elbereth again
SHOP_DOOR_GUARD = True   # never kick/unlock a door behind a 'Closed for inventory' sign
REGEN_CONSECUTIVE = True   # regeneration ID: count only heals on consecutive turns
FEYE_MELEE_STRICT = True   # floating-eye melee only boxed in, >= 1000 turns, no other hostile for 100 turns, full HP
UNSEEN_LOSING = True   # heavy damage from an unseen attacker ('It hits!') counts as a losing fight
LR_TRUST_ELBERETH = True   # last resort: no unknown zaps/reads while an intact Elbereth holds every adjacent monster
BLIND_NO_LOOK = True   # never ':' (feel the floor) while blind without gloves: cockatrice corpses petrify
HUNGER_PRAYER_MIN_GAP = 1050   # (bundle 4) disc138: 23 of 28 hunger deaths followed a failed prayer, 15 of them at gaps 901-934; the 44-seed 1000 test (disc134) was within noise
UNBOX_PRAY = True   # boxed in by rock/boulders on all 8 sides, no tools: pray (TROUBLE_STUCK_IN_WALL)
POISON_RES_SEEK = True   # eat poison-resistance-conveying corpses until resistant (HP >= 60%)
DRAINER_ELBERETH = True   # level drainers within 2: Elbereth rest from 90% HP
SOKO_RAY_PAST = True   # Sokoban push blocked 50+ turns by an unseen monster past the boulder: zap a known ray wand
WAND_HP_TRIGGER = True   # attack wands also below 50% HP vs a threat that can kill in ~3 turns; cold rays always OK for a Valkyrie
QUAFF_MIN_HP = 30   # no quaff-testing at <= 30 HP: polymorph system shock does rnd(30) (disc137 s30637 died at 18/18, XL 1)
TRIAL_RING_NO_PET = True   # no trial-wearing of unknown rings with the pet within 7 (conflict)
ANGRY_SHK_AVOID = False   # WRONG signal: sounds.c -- "cursing shoplifters" is a random ambient sound of any tended shop (1/200 per turn), not anger. Off.
NO_DIG_UNDER_ATTACK = True   # no pick digging with an adjacent hostile that ignores Elbereth


# Same-source controls for source-correct ward behavior and the prize-floor
# ammo policy; no change to model, call caps or ordinary missile safety.
SOKO_TOP_AMMO_USE = True
SOKO_TOP_AMMO_AFTER_FILL = True   # Release the ordinary reserve after the top puzzle is solved (promoted).
SOKO_DEFER_CORPSE_AFTER_GAZE = False  # Leave optional corpse meals to a calm turn.
ELBERETH_BREAK_NONADJ_DAMAGE = True   # Break Elbereth holds on fiery gaze or repeated non-adjacent HP loss (promoted).
SOKO_ZOO_STALL_HANDOFF = True         # Shorten solved-4:1 contactless fight stalls and yield bounded doorway steps (promoted).
SAFE_CUBE_MELEE_GUARD = True          # Refuse passive-paralysis gelatinous cube melee while another mobile hostile is within 2 (promoted).
SOKO_TOP_STAIR_ESCAPE = True          # Descend > from 4:1 when standing on stairs under losing or cube-corner pressure (promoted).

# Recorded corner-spare resource prerequisite; OFF pending native handoff and
# transfer qualification. No model puzzle/tactics delegation.
SLOW_MONSTER_PREPARATION = False  # Prototype: native qualification before gameplay.
SOKO_OBSERVED_AMMO = True  # bounded pickup of observed rocks for an exhausted blocked push; native/game gates pending
SOKO_CORNER_AMMO = False
SHOP_ROOM_BOUNDARIES = False  # Public bounded/rebuilt shop regions; native/full-game gates pending.
SOKO_EARTH_REPAIR = True  # Persistent solver-owned earth repair; native/full-game gates pending.
SOKO_SHARED_PUSH_MEMORY = False  # Native recovery push/table-memory qualification pending.
SOKO_DIAGONAL_DOORS = True   # Explicit diagonal prize-door access (promoted after promo_gate24).
SOKO_FIXED_ITEM_INFERENCE = False  # Source-bound first-visit knowledge; native/full-game gates pending.
SOKO_PRIZE_OWNER = False  # Bounded solved-top approach; native/full-game qualification pending.
SOKO_PRIZE_HANDOFF = True   # Solved-top scheduler handoff (promoted after promo_gate24).
SOKO_LOCAL_ROCKS = True  # Experimental underfoot reserve in Sokoban, after food and escape gear.
ELBERETH_LAWFUL_MINIONS = True



# Local trained alternate-door experiment; empty keeps ordinary search unchanged.
LOCAL_DOOR_MODEL = ""

# Explicit local trained calm-item artifact; empty disables the runtime consumer.
RETREAT_COMMIT = False  # bounded low-HP upstairs task; native gates before promotion
LOCAL_WISH_MODEL = ""  # local trained wish artifact; opt-in, no advisor
LOCAL_ITEM_MODEL = ""
SOURCE_WEAPON_DAMAGE = False  # opt-in source-correct mundane damage estimate; native/fullgame gates required
LOCAL_BOUNDARY_QUERY_ONLY = False  # observation-effect negative control
LOCAL_BOUNDARY_MODEL = ""  # provisional exact-context local model, opt-in

# Bounded inventory advisor: Decision1 by default, independent of broad tactical advisors.
GEMINI_ITEM_ID = True
ITEM_ID_OBSERVE = False  # independent public observation control; match across advisor experiment arms
ITEM_ID_OPPORTUNITY_AUDIT = True  # public, read-only eligibility diagnostics; no consultation/execution authority
ITEM_ID_PROVIDER = 'deepseek'  # executor compatibility family; actual default selector is Decision1 below
ITEM_ID_DEEPSEEK_ROUTE = 'auto'  # same-model failover across verified privacy-compatible providers
ITEM_ID_MODEL = 'deepseek/deepseek-v4.1-flash-1017'  # explicit legacy comparison route only
ITEM_ID_GROUND_PICKUP = False  # bounded observed current-square inventory acquisition
ITEM_ID_PREPARATION = True  # calm bounded inventory preparation
ITEM_ID_SCOPED_WRITING_KNOWLEDGE = False  # opt-in fixed cached mechanics profile, offered enchant-weapon writing only
ITEM_ID_SCOPED_ENCHANT_KNOWLEDGE = False  # opt-in prerequisite planning, offered enchant-weapon reads only
ITEM_ID_BOUND_CHARGING = False  # opt-in scroll+wand target selected in one inventory consultation
ITEM_ID_RICH_CONTEXT = False  # static source-backed reference appendix before cache breakpoint
ITEM_ID_MAX_CALLS = None  # None: uncapped; optional positive int for explicit bounded experiments
ITEM_ID_MIN_GAP = 200
ITEM_ID_QUOTE_CHAIN = True  # capability ablation only; overall advisor remains default-off
ITEM_ID_READ_REPLAN = False  # bounded event-driven follow-up; experimental
ITEM_ID_WAND_PROBE_AUDIT = False  # public automatic engraving boundary records only
ITEM_ID_QUOTE_PATH_CONTEXT = False  # public owned-appearance and conditional follow-up paths
ITEM_ID_NATIVE_INVENTORY = True  # fresh structured public fields in advisor context
ITEM_ID_FOOD_HORN = False  # experimental public horn probe and hungry resource generation
ITEM_ID_GREASE = False  # experimental bound known-noncursed can and accessible worn target
ITEM_ID_ASSET_IDENTIFY = False  # experimental one-asset funding of known adjacent identify stock
ITEM_ID_LOCAL_ACQUISITION_HANDOFF = False  # new local offers bypass outer polling only
ITEM_ID_SHOP_ARMOR_BUY = False  # bounded current-square acquisition; separate wear decision
ITEM_ID_SHOP_FOOD_BUY = False  # experimental fresh adjacent one-unit purchase handoff
ITEM_ID_SHOP_FOOD_TRADE = False  # experimental bounded inventory sale for adjacent quoted food
ITEM_ID_NATIVE_MENU = False  # consult at actual ordinary identify target selection
ITEM_ID_RECORDED_PREFIX = None  # diagnostic only: sealed public decisions, never an efficacy arm


# Persistent model-owned inventory objectives; rollout held pending paid quality gate.
ITEM_ID_PREREQUISITE_RETRY_CONTEXT = False  # source-backed public context ablation; same actions/scheduler
ITEM_ID_GENERAL_PREREQUISITES = False  # conjunctive public preparation facts; same actions/scheduler
ITEM_ID_HORN_WOUND_KNOWLEDGE = False  # cached temporary-DEX/base-restoration distinction only
ITEM_ID_CONDITIONAL_BRANCH_CONTEXT = False  # public contingent-action implications and exact cached contract
ITEM_ID_EQUIPMENT_TRANSITION_CONTEXT = False  # public net armor swap effects, no ranking/execution change
ITEM_ID_HEALING_RESERVE_CONTEXT = False  # public restoration versus reserve comparison, advisor owns allocation
ITEM_ID_WEAPON_STATE_CONTEXT = False  # explicit public active slot versus carried/designated weapon
ITEM_ID_KNOWN_ID_QUOTE_REFRESH = False  # refresh stale adjacent identify-stock prices with existing safety gates
ITEM_ID_RING_REMOVAL_INTENT = False  # defer routine ring re-equipping after an observed advisor removal
ITEM_ID_KNOWLEDGE_VERSION = 'improved_v1'  # same-bot knowledge/context ablation only
ITEM_ID_PERSISTENT_PLANS = True
ITEM_ID_DECISION1_HYBRID = True  # default Google inventory selector; set both route flagsFalse for legacy controls
ITEM_ID_DECISION1_TIERED = True  # routine Decision1; active goals/native identify/hard-case referrals use expert
ITEM_ID_DECISION1_EXPERT_MODEL = 'anthropic/claude-opus-5.5'  # stronger fallback when both route flags are true
ITEM_ID_DECISION1_NATIVE_SELECTOR = False  # opt-in active identify choice; parent goals stay expert-owned
ITEM_ID_DECISION1_FOCUSED = False  # experiment: lossless current-state ordering for direct Google decisions
ITEM_ID_FOOD_DETECTION = False  # opt-in planner-selected known-noncursed detection reads

SITUATION_KNOWN_RING_PREPARATION = False  # opt-in shared selection of existing known-ring preparation
PACK_DEFER_BLOCKED_ARMOR = False  # opt-in defer early allocation of curse-blocked spare armor
ITEM_ID_ACCESSORY_CAPABILITY_CONTEXT = False  # public intrinsic/extrinsic capability comparison
SHARED_STAIR_RETREAT_STATE = False  # capture descents across owners; share planned route avoidance

ITEM_ID_SHARED_PLAN_CONTRACT = False  # opt-in shared plan alternatives and public execution progress

ITEM_ID_MEAL_PROGRESS = False  # opt-in public interrupted/completed meal receipts

SUSTENANCE_PLAN = False  # experimental persistent urgent-food acquisition and consumption


# Staged shared Decision1 calm intent selector; native/full-game qualification required.
DECISION1_FOOD_DISCOVERY = False  # one fresh arbitration for newly admitted underfoot food
SOKO_NAV_UNKNOWN_OVERSHOT = False  # experimental bounds-backed return route below D10
ITEM_USE_CRITICAL_ELBERETH = True  # retain working critical-HP hold before offensive item use (promoted after py24 + promo_gate24)
DECISION1_MAIN_ARMOR_CHECKPOINT = False  # first calm admitted armor review per main-dungeon floor
DECISION1_SOKO_ARMOR_CHECKPOINT = False  # first calm armor review per Soko floor; routine Decision1 unchanged
DECISION1_SHARED_ARMOR_EXPERT = False  # exact ordinary-armor review, separate canonical authority
DECISION1_CALM_POLICY = False
DECISION1_STRATEGIC_PROGRESSION = False  # v2: direct model-owned calm exploration/travel, no tour substitution
DECISION1_SOKO_BUDGET_ADMISSION = False  # shared search timer starts at existing route XP eligibility
DECISION1_CALM_WANDS = False  # explicit exact probe/one-charge wish; no gather auto experiments
DECISION1_PUBLIC_PROGRESS = False  # bounded public history only; no policy/authority change
DECISION1_CALM_NAVIGATION = False  # model-selected public stair goals; separate causal ablation
DECISION1_CALM_FOOD_VALUE = False  # source-grounded public value/time descriptors only
DECISION1_SOKO_INVENTORY = False  # inventory-only interruption; retain native solver generator
DECISION1_SOKO_SEARCH_GOAL = False  # explicit model-owned transition from training to native entrance search
DECISION1_OBJECTIVE_SELECTOR = False  # objective first, then exact member action; requires local continuation
DECISION1_LOCAL_CONTINUATION = False  # bounded current-floor execution instead of opaque training delegation
DECISION1_CALM_FOUNTAIN = False  # explicit bounded fountain approach / separately selected single sword dip
DECISION1_CALM_ARMOR_VALUE = False  # explicit conditional AC/MC/property/cost facts, no action ranking

TIN_INTERRUPTED_POSITION_GUARD = False  # observed failed slow opening backs off 10 turns or changed position/condition
SOKO_SOLVE_RECOVERY_V2 = True  # 1-missing-boulder reference suffix solver, solved-4:1 solve-budget guard, endgame junk-throw parity (promoted)
SOKO_BOTHACK_REFS = True   # compiled BotHack push-order plans in sokorecover/data/references.json (promoted after soko_step2_py24: 4/24 -> 5/24 prizes)
SOKO_AMMO_HOARD_V2 = True  # deeper pre-Soko thrown-ammo reserve (12), underfoot Soko projectile pickup, expanded blocked-push scavenging (promoted after soko_step2_py24)
PRAY_OFF_CROSS_ALTAR = True     # step off neutral/chaotic/unknown altars before #pray (pray.c:938-940, 1799-1827; promoted after soko_altar_stall_py24)
SOKO_FIND_STALL_FIX = True      # enable dive fight-stall dance/150-turn breaker during FIND_SOKOBAN (promoted after soko_altar_stall_py24: 2/24 -> 4/24 prizes)
HUNGER_PRAYER_FLOOR_V2 = False  # rejected after soko_step3_py24 (6/24 -> 1/24): 900->1150 Fainting gap added fainting deaths & soko_budget_skip
ITEM_ID_EVENT_DRIVEN = False    # opt-in: suppress take_off-only & unchanged actionable menus for 5-10x fewer Decision 1 polls
GEMINI_NEON_EXPERT = False      # opt-in: direct Google models/gemini-4-neon expert + deterministic rare-expert escalation
GEMINI_NEON_ZOO_COMMANDER = False  # opt-in: bounded-menu models/gemini-4-neon Zoo Tactical Commander on solved 4:1
L1_COMBAT_WAND_FIX_V1 = False      # rejected after soko_l1_combat_py24 (2/24 -> 1/24): impaired-Elbereth guard hurt early hallu survival
PYROLISK_GAZE_COVER_V1 = True      # range-aware pyrolisk LOS Elbereth break + fight2 couldsee gaze cover (mhitu.c:2286-2309, vision.c:156-184; promoted after soko_pyro_diag2 + soko_pyro_cover_py24)
SOKO_WAND_CONSERVE_V1 = False       # conserve ray wands off weak pre-Soko trash at >=70% HP, allow Sokoban digging-wand Elbereth (dig.c:222, engrave.c:749), fix solved-4:1 25k budget dead code (promoted after soko_wand_conserve_py24: entries +1, solved L1 +1, soko_budget 2->0, perm burns 0->12)
PRE_SOKO_SURVIVAL_V1 = False       # rejected after soko_pre_surv_py24 (4/24 -> 3/24 prizes, 3/24 invariance: broad corpse-eat guard & 4000t stag7 perturbed winning seeds)
SOKO_TOP_RESCUE_V1 = True          # 4:1 0-1 BFS hole-free breakthrough + doorway melee unstick after SOKO_ZOO_STALL_HANDOFF (promoted after soko_top_rescue_py24: 5/24 -> 6/24 prizes, +4.2 +- 4.2 pp, 23/24 identical, +[805] -[])
ELBERETH_RETRY_UNIMPAIRED_V1 = False  # rejected after soko_elb_retry_py24 (7/24 -> 6/24 prizes, +[] -[919]; entries 14->15)
SOKO_PIT_WALK_BREAK_V1 = True         # 4:4 PIT_WALK fallback: 0-1 BFS boulder break (<=2) with uncursed pick/mattock before dropping all of Sokoban (dig.c:218; promoted after soko_pit_walk_diag2 + soko_exp5_py24: 2/2 4:4 drops rescued to 4:1, 0 regressions, 100% invariant outside pit-walk deadlock)
PRE_SOKO_STAG_LUCK_V1 = False         # rejected after soko_exp5_py24 (stag exit hurt 973294007 L1 1->0, 0 entries/prizes gained)
SOKO_ZOO_MELEE_UNSTICK_V2 = True      # generalize 4:1 post-handoff melee unstick across entire zoo interior (y=12..18, x=43..49) to stop (15,48)<->(15,49) bounce loops (promoted after soko_targets_diag3 973294104 PRIZE + isolated soko_zoo_unstick_v2_py24_cand: 4/24->4/24, 23/24 identical, 0 regressions)
SOKO_PINNED_SCAVENGE_V1 = False       # rejected after soko_targets_py24 (4/24 -> 3/24 prizes, -[973294203] gelatinous cube scavenge perturbation, 0 prizes gained)
SOKO_PRIZE_SWEEP_V1 = True            # don't exit SOLVE_SOKOBAN while a bag/amulet remains underfoot on a prize closet square (973294121 PRIZE False->True), and sweep visible 4:1 floor amulets/bags if all 3 closets were empty (promoted after soko_sweep_scav2_py24: 8/24->8/24, 24/24 identical, 0 regressions)
SOKO_PINNED_SCAVENGE_V2 = True        # last-resort <=45-step floor weapon scavenge ONLY right before SOKO DROP after 300t SOKO_RECOVER fails (promoted after soko_sweep_scav2_py24: 8/24->8/24, 24/24 identical, 100% invariant on non-drop seeds including 973294203)
NO_RESCUE_DIVE_SOKO_V1 = False        # neutral/not promoted after soko_no_rescue_diag4 + soko_no_rescue_py24 (973294401-424: 11/24->11/24 entries, 3/24->3/24 prizes, 21/24 identical; eliminated 7/7 rescue dives and lived +300..1170t longer on 5/7, but 0/7 recovered to Sokoban once prayer failed)
FIND_SOKO_NO_PINGPONG_V1 = True       # once Dlvl 10 is reached in FIND_SOKOBAN with Oracle unknown, stop pushing '>' back down from Dlvl 5-9 (promoted after diag148 973294148 PRIZE False->True + fresh soko_find_unstuck_py24: 7/24->7/24, 24/24 identical, 0 regressions)
FEYE_PINNED_WAND_V1 = True            # zap safe wand (including non-ray striking & teleportation) when pinned >=300t next to floating eye
FEYE_VETO_FIX_V1 = True               # never veto throw/zap/travel directions toward adjacent floating eye; abort/skip SOKO_SIDE_FIGHT melee on floating eyes; allow ranged feye_blocker while Weak/Fainting
SOKO_COMBAT_WAND_V1 = True            # LAST RESORT known offensive wands first & skip engrave-eliminated non-combat wands; combat_items add death + simulate_wand_path bounce safety + wand_affects_species + safe_striking_path; don't waste ray wands on sessile molds
SOKO_PINNED_RESCUE_V3 = True
# SOKO_41_HOLE_RESCUE_V1: rescue solved 4:1 boards cut off from the prize closets by a
# monster-dug unofficial S_hole on the 1-wide east corridor (x=50) or zoo doorway (x=49),
# strictly when an exit-safe method (pick/mattock/striking/digging wand/zoo hole/cursed earth)
# is verified so full games never softlock after prize pickup.
SOKO_41_HOLE_RESCUE_V1 = True
# SHOP_FOOD_REVISIT_V1: unlock SHOP_DROPDIG when revisiting a known food shop with a digging
# tool (without needing refused_doors), allow SELL_FOR_FOOD walk-in to a known general store/deli
# with unaffordable food, and allow uncursed wolfsbane in _eat_before_praying() when Weak.
SHOP_FOOD_REVISIT_V1 = True
# NEON_FALLBACK_MONITOR_V1: opt-in narrow runtime difficulty/deadlock monitor that falls back
# to models/gemini-4-neon with Python-validated bounded menus on (1) pre-SOKO DROP deadlocks
# and (2) generalized lethal/difficult combat (Sokoban & Dlvl >= 4, plus critical D1-3).
NEON_FALLBACK_MONITOR_V1 = False          # pre-SOKO-DROP pinned-blocker rescue: underfoot return-fire pickup, covered lv.items/wand/gem floor scavenge, immutable corner-spare fracture for ~30 rocks, real-damage gem/egg throws before 0-dmg armor/tools
# SOKO_STALL_FEYE_FIX_V1: fix fight2 empty-action FLOATING_EYE melee-veto starvation livelock,
# guard false expected_holes==0 solved shortcut against live/terrain-confirmed holes, cap
# soko_rocks retries, clear unreachable sessile corridor blockers at range & fix soko_unreach_blocks
# + _soko_bothack_step unreachable loops, and accept uncursed dwarvish mattock in soko_exit_break.
SOKO_STALL_FEYE_FIX_V1 = True
# SOKO_DROP_CLEANUP_V1: call SOKO_PINNED_RESCUE_V3 + real-damage gem/egg throws in endgame mode
# before _endgame_giveup, batch-pickup multiple last_resort floor stacks (cap 16 trips), exempt
# harmless sessile monsters from blocking last_resort scavenge & Rung-3 fracture, and try
# wait_blk + excl_sq union before dropping unsolvable Sokoban boards.
SOKO_DROP_CLEANUP_V1 = True
# SOKO_41_COMBAT_FIX_V1: block blind dust-engraving in unseen_threat() (without touching hallu/stun/conf),
# admit DESPERATE_PRAYER_GAP (250t) and non-directional ranged LAST RESORT on 4:1, admit known
# healing potions vs visible recent damaging zapper, sidestep visible zapper ray lines on 4:1,
# and add chase-safe <=12-step 4:1->4:2 stair retreat when prayer is unavailable.
SOKO_41_COMBAT_FIX_V1 = True
# SOKO_LOWER_COMBAT_V1: extend quiet Sokoban rest to 4:4-4:2 (<55% HP, or <70% when prayer spent),
# require known non-cursed buc_seen before stripping a shield for two-handed dwarvish mattock in
# _soko_dig_break, shrink Luck -1 lockout via bounded timed dig-break (500<=t%600<565), and add
# narrow <=8-step '>' stair retreat on 4:4-4:2 for post-prayer or Elbereth-futile losing fights.
SOKO_LOWER_COMBAT_V1 = True
# SOKO_ZOO_HOLE_AND_LEO_V1: keep monster-dug 4:1 east/doorway holes out of _soko_clear_phantoms
# once all official holes are filled so SOKO_41_HOLE_RESCUE_V1 rescues instead of proven_deadlock
# SOKO DROP; never zap zero-damage wands (slow monster/cancellation/opening) from an intact working
# Elbereth; raise Sokoban REST_STALEMATE from 100t->250t against losing fast Elbereth-respecting
# killers (leocrotta); give endgame pinned rescue 150t throw runway after each fetch.
SOKO_ZOO_HOLE_AND_LEO_V1 = True
# PRE_SOKO_AND_LOWER_DESP_PRAY_V1: extend DESPERATE_PRAYER_GAP (250t) and non-directional ranged
# LAST RESORT to all Sokoban levels (4:1-4:4) and FIND_SOKOBAN at depth >= 5; extend _weld_prayer_due
# to FIND_SOKOBAN/SOLVE_SOKOBAN; commit low-HP (<30%) retreat_upstairs when can_engrave is False
# or losing_fight() to eliminate RETREAT release ping-pong.
PRE_SOKO_AND_LOWER_DESP_PRAY_V1 = True
# FRESH_ELBERETH_HOLD_AND_SOKO_FEYE_V1: preserve freshly engraved Elbereth in
# preserve_critical_elbereth() against pre-engrave _hurt_recently(2) hits so ITEMUSE/WAND danger
# cannot erase Elbereth 1 turn after engraving; give FEYE_VETO_UNSTICK full FIGHT_IGNORE_TURNS
# (300t) inside Sokoban when Fainting next to a floating eye.
FRESH_ELBERETH_HOLD_AND_SOKO_FEYE_V1 = True
# SOKO_CROSS_FLOOR_AMMO_V1: fix remaining pinned-blocker SOKO DROPs on soko-4a/4b/3b/2b by
# (1) allowing 3 retries on transient route-unavailable aborts instead of permanently blacklisting
# floor supply tiles, (2) eliminating 150-300t regen waits between rescue barrages, (3) recording
# remaining corner-break rocks in preparation.supplies, and (4) adding bounded Rung 2.5 cross-floor
# Sokoban ammo harvest (descending '>' to already-solved lower Sokoban floors 4:2-4:4 for a burst
# of floor weapons/rocks/gems/ray-wands right before SOKO DROP).
SOKO_CROSS_FLOOR_AMMO_V1 = True
# ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1: (1) defer non-death ITEMUSE wand zaps during losing/low-HP
# fights when elbereth_rest can engrave Elbereth right now against adjacent Elbereth-respecting
# hostiles (especially when carrying an instant _elbereth_wand() like wand of digging), (2) treat
# adjacent slow melee hostiles (brown pudding) as interrupting tin opening + cap repeated interrupted
# tin retries while hostiles are visible, and (3) release SOKO_AMMO_RESERVE (above 4 missiles) and
# boost ranged priority at dist>=2 vs venomous instakill monsters on D5+/Sokoban when lacking public
# poison resistance.
ITEMUSE_ELBERETH_DEFER_AND_TIN_FIX_V1 = True
# FAST_SOKO_ORACLE_SEARCH_V1: in go_to_sokoban() on candidate Oracle floors Dlvl 5-9 when '>' is
# already reachable and Oracle is unknown, explore reachable rooms/doors first with explore1(0) and
# bounded dead-end search explore1(-15) up to 450t (hard cap 650t) instead of wall-searching every
# non-Oracle floor for 1500t until the 6000t FIND_SOKOBAN budget expires into FIND_MINES_END.
FAST_SOKO_ORACLE_SEARCH_V1 = True
# SOKO_SAFETY_AND_WAND_BOUNCE_V1: (1) require strict zero self-bounce (_self_hits == 0.0) and no
# silver dragon reflection for death/sleep rays in wand_danger & wand_ray_self_safe, (2) guard
# SOKO_TOP_REST & SOKO_LOWER_COMBAT quiet rests against shot_recently/pyrolisk_gaze_exposed,
# (3) ignore _FIGHT_PASSIVE monsters in SOKO_ZOO_STALL_HANDOFF adj_any and guard passive_identity()
# against non-monster glyphs (fixes AssertionError:762 crash), and (4) allow Burdened (tier-1)
# headroom fallback in _soko_xfloor_ammo_start when nominal tier-0 headroom < 10.
SOKO_SAFETY_AND_WAND_BOUNCE_V1 = True
# SOKO_FEYE_RANGED_AND_ITEMUSE_V1: (1) yield fight2 immediately (after 2 empty-action turns, 30t
# ignore) when FLOATING_EYE melee veto leaves actions empty while under fire (_hurt_recently(5),
# shot_recently(), or pyrolisk_gaze_exposed()), (2) treat high-DPT <3.0t TTD at <55% HP as
# Elbereth-critical in item_use() so non-death wands preserve/engrave Elbereth instead of wiping it,
# and (3) let _soko_pit_walk_step route around or search(1) past peaceful monsters instead of
# burning 41 stuck counts in 0 turns on 'Really attack? [yn] (n)'.
SOKO_FEYE_RANGED_AND_ITEMUSE_V1 = True
# SOKO_NORTH_HOLE_AND_PRAY_ELB_V1: (1) extend _soko_41_cut_hole_info to rescue any single remaining
# deadlocked 4:1 cut-hole including the 1-wide north corridor (soko-4a/4b) even when on an ohole
# tile, (2) reset Elbereth typo lockout (_elbereth_block/_elb_fails) on a successful prayer, and
# (3) prevent 1-2 tile oscillation from resetting feye_blocker's 300t timer and allow throwing any
# non-fragile unequipped item when Weak/Fainting pinned >=300t next to a floating eye.
SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 = True
# SOKO_ZAPPER_AND_PINNED_V4: (1) extend visible-zapper ray-line sidestep from 4:1 to all Sokoban
# floors (4:1-4:4) when lacking reflection, (2) mark xfloor_ammo target_d exhausted on timeout or
# <4 collected items and reset _soko_blocker_zaps on return so harvested wands fire, (3) in Rung 3
# of _soko_pinned_rescue_v3 allow direct fracture of the blocking boulder itself when no corner
# spare exists and boulders_n - 1 >= holes_n, and (4) refresh pick reference after shield takeoff
# in _soko_pit_walk_break_step (fixes stale-item AssertionError with dwarvish mattock).
SOKO_ZAPPER_AND_PINNED_V4 = True
# SOKO_EXHAUST_ZAPPER_AND_ELB3_V1: (1) enable native _soko_endgame_push recovery before dropping
# an exhausted BotHack table with n <= SOKO_OFFTABLE_MAX_BOULDERS, (2) extend visible-zapper
# ray-line sidestep to DUNGEONS_OF_DOOM when lacking reflection, (3) allow a 3rd dust-Elbereth
# retry (cap=3) strictly when unimpaired, all adjacent hostiles respect Elbereth, losing_fight(),
# and HP < 40%, and (4) open/kick locked doors cleanly in _soko_breakthrough_step instead of
# infinite-looping agent.move() on 'This door is locked.'.
SOKO_EXHAUST_ZAPPER_AND_ELB3_V1 = True
# SOKO_BUGFIX_QUARTET_V1: (1) fix AttributeError i.object.is_shield() crash -> sub == O.ARM_SHIELD,
# (2) purge tainted/rotten corpse square from level.corpses_to_eat in finally: after eat() so hero
# never eats the same tainted corpse twice after praying away food poisoning, (3) do not count
# pre-Elbereth dust-typo hits toward 'ELBERETH not protecting us' during critical losing 3rd-try,
# and (4) block leave_minetown_hallucinating() stair descents outside Gnomish Mines at <33%/<20 HP.
SOKO_BUGFIX_QUARTET_V1 = True
# SOKO_H2H_BUGFIX_V1: fixes four bugs caught in the 120-seed H2H logs:
# (1) strict un-shortened self-bounce simulation (monsters=[]) for death/sleep rays in
# wand_ray_self_safe() and wand_danger(), plus removing _ray_safe() bypass in item_use()
# (fixes 973298708 death-ray self-kill after killing adjacent leocrotta),
# (2) block SOKO_41_COMBAT stair escape when HP >= 85% (973298901 bounce) or when a fast
# (mmove > 12) hostile is within 4 tiles and stairs are >1 step away (973298505 Elbereth walkoff),
# (3) extend narrow 3rd dust-Elbereth retry (cap=3) to <60% HP when adjacent TTD < 3.0 turns
# (still strictly unimpaired + all adj respect + losing_fight()), and
# (4) when solved 4:1 has all prize closets and all closed doors cut off by >=1 boulder (tries >= 80),
# invoke _soko_endgame_push(exit_to=...) and fallback to _soko_breakthrough instead of looping explore1.
SOKO_H2H_BUGFIX_V1 = True
# SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1: (1) pass reach=15 (matching NetHack 3.6.7 zap.c:buzz() exact
# d<=7 wall bounce reach despite simulate_wand_path's wall range_penalty=1 double-decrement) for
# death/sleep empty-monster self-bounce checks in wand_ray_self_safe() and wand_danger(), and
# (2) sync _elbereth_rest_damage_blocked() typo_retry_window with agent.engrave()'s <60% HP & TTD<3
# 3rd dust-Elbereth try so 'ELBERETH not protecting us' doesn't cancel the granted 3rd try (973298708).
SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1 = True
# SOKO_STALL_AND_TERRAIN_FIX_V1:
# Fix UNBOX Sokoban livelock (reset _unbox_evals on attempt, and don't treat _soko_endgame_push()==False
# without position change as a completed unbox).
SOKO_STALL_AND_TERRAIN_FIX_V1 = False
# SOKO_STEP_BUDGET_AND_STALL_V1: eliminate Sokoban stall/loop/PIT_WALK failures:
# (1) block SOKO_GO_UP from bouncing hero back up '<' while _soko_xfloor_ammo is active and cap descends<=12;
# (2) ignore non-blocking unofficial holes on solved 4:1 when prize closet is reachable with 0 boulders;
# (3) detect 1-turn monster-blocked boulder pushes in _soko_endgame_push;
# (4) allow meleeing a blocking brown pudding after 40t without ammo + 300t cap on stance monster waits;
# (5) retreat from peaceful blockers in 4:4 PIT_WALK corridors + wand-of-striking break fallback.
SOKO_STEP_BUDGET_AND_STALL_V1 = True
# SOKO_COMBAT_AND_RESCUE_V2: strictly failure-path-only Sokoban rescue (100% public obs, zero peeking):
# (1) Rung 4 expanded safe non-glass junk throwing over boulders strictly at t-since>300 pre-drop
#     (known-empty wands, whistles/flutes/drums, unopened tins, excess cheap fruit; never mirrors/glass);
# (2) 4:1 last-resort heavy floor weapons (<=150 wt) scavenge;
# (3) 2-hole contiguous north-corridor 4:1 scroll-of-earth rescue using both guaranteed 4:4 scrolls;
# (4) raised 4:1 long-retry deterministic expansion budget (80k -> 250k) before SOKO DROP.
SOKO_COMBAT_AND_RESCUE_V2 = True
# PRE_SOKO_STALL_AND_LYCAN_V1: four strictly failure-path-only pre-Sokoban loop & recovery fixes:
# (1) eliminate Dlvl 5-9 Oracle stair ping-pong when '>' is not yet known on candidate floor (975200078: 399x);
# (2) yield fight2 after 40 consecutive empty-action FLOATING_EYE melee veto turns outside Sokoban (975200003: 6155x, 975200031: 2550x);
# (3) keep _were_piles entry until pickup finishes in were_refetch (prevents permanent AC=10 armor loss on interrupt);
# (4) sell 1 non-essential owned item (or 300t backoff) on unpayable consumed-item shop debt (975200180).
PRE_SOKO_STALL_AND_LYCAN_V1 = True
# SOKO_41_COMBAT_SURVIVAL_V1: strictly failure-path-only Sokoban survival fixes (0% pre-Sokoban touch, 100% public obs):
# (1) Sokoban wand_danger fixes: yield to critically-low-HP safe prayer (975200184) and skip slow-monster wand
#     when surrounded by 2+ hostiles or when Elbereth holds (975200186);
# (2) execute _soko_breakthrough_step() inside solved-4:1 handoff so SOKO_H2H_BUGFIX_V1 never 0-turn loops (975200020).
SOKO_41_COMBAT_SURVIVAL_V1 = True
# SOKO_DROP_RESCUE_V3: strictly failure-path-only Sokoban drop recovery (0% risk to winning runs, 100% public obs):
# (1) open-room scroll-of-earth deadlock rescue inside _soko_drop() when 1 <= holes - boulders <= 6 on 4:1/4:2/4:3:
#     fetches 1 guaranteed 4:4 scroll of earth and reads it on a 3x3 open tile with 2-step push exit (975200147, 975200159);
# (2) expand Rung 4 pre-drop safe non-glass junk throwing (strictly at t-since>300) to include non-offensive utility
#     wands (light/enlightenment/nothing/secret door detection/locking/opening/speed monster) and excess non-essential
#     food (fortune cookie/pancake/carrot/tripe ration/candy bar/cream pie; extra rations when >=4) (975200075, 100, 116, 130);
# (3) allow non-known-cursed dwarvish mattock in _soko_dig_break() at last-resort pre-drop when boulders > holes (975200081).
SOKO_DROP_RESCUE_V3 = True
# PRE_SOKO_RESCUE_V2: strictly failure-path-only pre-Sokoban survival fixes (0% touch on non-failing runs):
# (1) on prayer_failed in BE_ON_FIRST_LEVEL / FIND_SOKOBAN under JF_SOKO_ROUTE=1 (t < 30000), do NOT flip
#     self.diving=True (which permanently killed Sokoban on 14/96 games, including XL9 AC-2 Excalibur 975200062);
#     instead exit BE_ON_FIRST_LEVEL into FIND_SOKOBAN so the hero finds floor food/shops/fountains and enters Sokoban;
# (2) exit stagnant BE_ON_FIRST_LEVEL grinds at t>=13000 (4<=xl<=6, gates_ok) to stop 18k-60k turn prayer loops (027, 038, 040).
PRE_SOKO_RESCUE_V2 = True
# SOKO_41_PRIZE_AND_RESCUE_V1: fixes four verified 4:1 Sokoban prize-loss bugs (zero-peeking, 100% public obs):
# (1) always track agent._last_kill_t on kill messages (was dead code without JF_LOG_EVENTS=1) and protect
#     solved 4:1 zoo clearing / prize walking / underfoot pickup / zoo-ready waiting from false 1500t TOUR stalls;
# (2) scan remembered floor piles lv.items[y, x] in _soko_prize_floor_sweep() (catches monster-looted prizes
#     buried under other items) and refresh get_items_below_me() on prize closet squares;
# (3) unblock SOKO BREAKTHROUGH when a peaceful monster stalls a 1-wide corridor (step back to let it pass)
#     and allow an uncursed non-empty wand of striking as a breakthrough boulder-breaker fallback;
# (4) allow Burdened (tier-1) headroom and up to 24-rock single-trip burst pickup in last-resort pinned-blocker
#     ammo scavenging so monsters cannot regenerate between tiny 3-rock trips.
SOKO_41_PRIZE_AND_RESCUE_V1 = True
# TACTICAL_VALUE_MLP_V1: opt-in pure-NumPy 3-layer Leaf Value MLP (68->112->56->2)
# blended into fight2 action scoring: Score(s,a) = Heuristic(s,a) + w_ml * V_ml(phi(s,a)).
# Kept False by default until trained on disjoint Gen-0+ seeds and validated on the blind lockbox.
TACTICAL_VALUE_MLP_V1 = False
TACTICAL_VALUE_MLP_WEIGHT = 4.0
TACTICAL_VALUE_MLP_ALPHA_SURV = 1.0
TACTICAL_VALUE_MLP_ALPHA_HP = 1.0
TACTICAL_VALUE_MLP_PATH = ''
# TACTICAL_MLP_DISENGAGE_V1: opt-in calibrated survival-probability disengage assist in
# Agent.losing_fight() when crude fight_outlook() didn't trigger yet.
TACTICAL_MLP_DISENGAGE_V1 = False
TACTICAL_MLP_DISENGAGE_THR = 0.85
# MACRO_VALUE_ENSEMBLE_V1: opt-in counterfactual macro ensemble (HistGradientBoosting + Ridge/LogReg)
# scoring grind-exit (XL 6/7/8/9) via V(exit_now) - V(grind_more).
MACRO_VALUE_ENSEMBLE_V1 = False
MACRO_VALUE_ENSEMBLE_SCALE = 1.0
MACRO_VALUE_ENSEMBLE_PATH = ''
# Wave 3 opt-in upgrades (each default False until verified on n=300 Modal):
PRE_ELBERETH_V2 = False            # extend pre-Elbereth to Dlvl 4+ & multi-monster packs with blind/hallu/ranged guards
LYCAN_AND_ORACLE_V1 = False        # instant post-morph armor/weapon re-equip, faster safe lycan cure, fixed EXCAL_ORACLE
SOKO_RESCUE_AND_COMBAT_V3 = True  # death-ray pinned clearance, unconditional endgame pinned rescue, bag-safe heal/speed
LYCAN_RECOVER_ONLY_V1 = False      # pure lycanthropy re-equip + safe cure (without EXCAL_ORACLE drops)
COMBAT_WAND_BOOST_V2 = True       # striking everywhere, Valk cold-res zero self-penalty, real high-threat wand/ranged priority
SOKO_PRE_ELBERETH_TURBO_V1 = True # Sokoban-only: 0.40/0.50 single + 0.35 group pre-Elbereth + safe typo rewrite before contact
SOKO_PRE_ELBERETH_MAX_V2 = False   # Sokoban-only: 0.55/0.65 single + 0.45 group + 2x typo rewrite + move-reset cooldown + 0.70/0.55 Soko rest
PRE_ELBERETH_GLOBAL_V3 = False     # Close-range (d<=3) typo-verified pre-Elbereth on D1-D10 losing fights (single<0.25 / grp<0.20)
SOKO_DIG_WAND_ELBERETH_V1 = False  # Unconditionally allow wand of digging permanent Elbereth inside Sokoban (dig-down illegal anyway)
WERE_INSTANT_REWEAR_V1 = True      # Instant armor/weapon re-equip right after were_refetch (no risky 900-gap lycan prayer)
SOKO_ZOO_DOOR_ELBERETH_V1 = False  # Pre-engrave/burn verified Elbereth right before opening solved 4:1 zoo door
PRE_ELBERETH_GLOBAL_V3B = False    # Tuned close-range (d<=3) D1-D10 pre-Elbereth thresholds (0.35/0.45 single, 0.30 group)
SOKO_DROP_KILLER_V4 = False        # Structural Sokoban drop fixes: last-resort break+earth backup, earth rescue for deadlocks, rapid-fire Rung 4, fix earth-return poison
FEYE_DEADEND_FIX_V1 = False        # (rejected: aggressive 120t threshold diverged pre-Soko; replaced by FEYE_COIN_STARVE_V1)
FEYE_COIN_STARVE_V1 = False        # Strictly starvation-only (hunger>=WEAK, >=250t pinned) coin/unwield throw at floating eye (0 divergence on non-starving games)
COMBAT_ELBERETH_LOSING_V1 = False  # Fix fight_heur.py <30 HP & -5 priority bug: engrave Elbereth (+35 prio) when losing_fight() & HP<55% & unimpaired & no adj ignorer; typo-verify demon vigil
D4_HEAVY_PRE_ELBERETH_V1 = False   # D4+ main dungeon pre-Elbereth (2<=d<=4) strictly vs heavy Elbereth-respecters (soldier/fire ant, leocrotta, owlbear, ogre, troll, giant, etc.) + demon step-off & typo fix
PRE_SOKO_XL7_EXIT_V1 = False       # Exit BE_ON_FIRST_LEVEL -> FIND_SOKOBAN at XL 7 if t>=8000 or >=2500t stagnant at XL 7 (stops burning 4-8 gap=900 prayers on stripped D1-D2)
EXCAL_XL5_V1 = False               # Allow unwielded Excalibur fountain dipping from XL 5 (with hp>=85% at XL 5-6, bare-hand fallback for mattock+shield, safe demon vigil)
SOKO_DOMINATION_V1 = False         # Strictly Sokoban-only (0% pre-Soko change): apex predator pre-Elbereth (leocrotta/mumak/troll/elemental/etc. o<0.85, 2x rewrite), Soko cap=4 unimpaired Elb, Soko ZAPPER_OFFLINE, Soko WAND_EARLY
EXCAL_REWIELD_V1 = False           # Safe unwielded Excalibur dip for pick-axe/mattock carriers: always re-wields best melee weapon right after dipping
SOKO_LIGHTNING_RETREAT_V2 = True  # Fix SOKO_LIGHTNING_RETREAT: works without native_interface_enabled, all Sokoban floors 4:1-4:4, bitmask BL_MASK_BLIND, L-corner cover
SOKO_RAY_RETREAT_V3 = True        # Extends SOKO_LIGHTNING_RETREAT_V2 to also duck behind wall/L-corner cover after fire-bolt or non-blind lightning-bolt hits in Sokoban
COCKATRICE_CORPSE_GUARD_V1 = False # Mark last-seen square of sighted cockatrice/chickatrice kills as petrify_until (prevents bare-handed touch under item piles)
SOKO_41_NO_BUDGET_QUIT_V1 = True  # Never abandon prize floor (4:1) due to 16k/25k Sokoban turn budget (allow up to 60k turns on 4:1)
SOKO_DROP_ONLY_RESCUE_V5 = False   # Strictly inside _soko_drop() ONLY (0% pre-drop divergence): bag-aware dig-break/earth-rescue + drop wand/coin barrage
ELB_STEP_BLOCKED_V1 = False        # Step 1 tile off elbereth_blocked() / un-engravable squares inside elbereth_rest() and elbereth_action()
ITEMUSE_DEFER_FAST_KILLER_V1 = False  # Defer non-death ITEMUSE wand zap when ttd < 2.6 & hp < 75% vs Elbereth-respecters so elbereth_rest engraves first
TACTICAL_SEARCH_V1 = False         # 3-ply Expectimax tactical combat lookahead overriding lethal/near-lethal 1-ply fight2 decisions
TACTICAL_ENGINE_V2 = True          # Gen-2 Exact-Physics 4-ply Beam-Expectimax tactical combat engine (12-tick energy clock, persistent HP tracker, burst risk, stairs/kiting/corridor; promoted Package 25: 182/600 n=600, 259/900 all 3 splits)
TACTICAL_ENGINE_V2_SOKO = False    # Full TacticalEngineV2 inside Sokoban (False = survival-only rescue in Sokoban when TACTICAL_ENGINE_V2_SOKO_RESCUE=True)
TACTICAL_ENGINE_V2_SOKO_RESCUE = True  # Inside Sokoban, override baseline ONLY when baseline faces material death risk (p_dead >= 0.08)
EXCAL_GUARANTEED_V2 = False        # Smart Gear-Up 2A: safe XL>=7 unwielded Excalibur dip for pick-axe carriers (with instant re-wield) + Oracle center 4-fountain seek
SHOP_GEAR_BUY_V1 = False           # Smart Gear-Up 2D: pure-Python shop armor upgrade + survival scroll/potion/wand/tool purchasing with food gold reserve
SHOP_GEAR_BUY_V2 = False           # Smart Gear-Up 2D-v2: also buy cheap plain empty-slot armor (gloves/boots/cloak/shirt, <=75zm) + inspect known valuable shop scrolls/potions/wands/tools
EXCAL_GUARANTEED_V3 = False        # Smart Gear-Up 2E: always unwielded dip + pause go_to_sokoban on Oracle/Oracle+1 + every(3) excal_seek so homebound never sprints past Oracle fountains
PRE_SOKO_UNBLOCK_V1 = False        # Smart Gear-Up 2F: unblock _soko_route_xp_blocked & homebound after grind exit/prayer_failed + exit D1-D3 at XL7 w/ Excal&AC<=2 or XL>=6 t>=7500 low-food
SOKO_CALM_ITEMS_V1 = False         # Allow calm_items() inside Sokoban (enchant weapon/armor, remove curse, identify, speed monster, gain level/ability; skip magic mapping)
SOKO_41_SAFE_RETREAT_V1 = True    # On 4:1, allow stair-down retreat at HP < 55% when losing_fight() even if prayer is ready (avoid 1-turn burst deaths before prayer threshold)
SOKO_CORRIDOR_WAND_V1 = False      # Inside Sokoban, zap ray-safe known attack wands at lined-up high-threat monsters at distance 2..5 before melee contact
ELB_ALLOW_UNKNOWN_V1 = False       # Fix _ignores_elbereth() bug: treat invisible 'unknown' monsters same as _melee_ignores_elbereth() (only ignore after hurting us on intact Elbereth)
SOKO_ELB_ALLOW_UNKNOWN_V1 = False  # Strictly Sokoban-only ELB_ALLOW_UNKNOWN_V1 (0% pre-Sokoban divergence)
EAT_POISON_RES_POWER_V1 = False    # Add safe poison-resistance-conveying corpses to power_corpse_ids() until poison resistant (HP>=65%, not satiated, no hostiles)
SOKO_AVOID_PINNED_V1 = True       # Fix SOKO RECOVER bug: mask lv.soko_blocks (pinned monsters) out of static_recovery_floor so solver actually plans around them with spare boulders
SOKO_ELB_WAND_AND_TYPO_V1 = False  # Sokoban-only: restore wand of digging for emergency/typo Elbereth + immediate unimpaired dust typo rewrite + cap=4 vs Elbereth-respecters
PRAYER_FAIL_UNBLOCK_V1 = False     # Fix PRE_SOKO_RESCUE_V2 deadlock: unblock _soko_route_xp_blocked & homebound strictly when prayer_failed or _grind_exited (0% healthy-game divergence)
SOKO_ZOO_PERM_ELB_V1 = False       # Carve/burn permanent Elbereth (wand of fire/digging only, never dust) on the 4:1 zoo choke tile right before opening/kicking the zoo gate
SOKO_DIG_WAND_ONLY_V1 = False      # Sokoban-only: restore wand of digging for emergency Elbereth (HP<70% or losing_fight) without extra dust-retry loops
SOKO_DROP_RESCUE_V6 = True        # Strictly inside _soko_drop() (0% pre-drop divergence): offensive wand + unconditional pick/mattock/striking break on blocked spare boulders
SOKO_ZOO_LCORNER_V1 = False        # Grandmaster 4:1 zoo L-corner choke: after opening zoo gate, step 1 tile north to (gate_y-1, 50) (zero ray LOS, 1-v-1 kills) until zoo quiet
FIND_SOKO_PRE_ELB_V1 = False       # Extend proven SOKO_PRE_ELBERETH_TURBO_V1 + 55% rest strictly to post-grind FIND_SOKOBAN transit (D>=4, XL>=8, non-shop)
COMBAT_WAND_BOOST_V3 = False       # Expand winning COMBAT_WAND_BOOST_V2: full killer list at range 2 + beat-melee wand boost when hurt/losing/apex + self-safe wand of sleep vs non-immune killers
SOKO_ZOO_PREP_V1 = True           # 4:1 closed-zoo-gate prep ONLY: wait out hallu/blind/conf/stun before opening zoo door, unpack combat wands/heals/speed/scare from bags, read enchant/remove-curse/quaff gain-level, carve perm Elbereth with digging wand only
LYCAN_CURE_RUNWAY_V1 = False       # Extend LYCAN_CURE_WAIT to NOT_HUNGRY when estimated food runway < 950 turns (prevents burning prayer cooldown then starving 300t later)
FAINT_ELB_RETRY_V1 = False         # Allow up to 5 unimpaired dust-Elbereth retries when Weak/Fainting against Elbereth-respecters (prevents 20t lockout -> fainted death)
GRIND_STAGNANT_ALL_XL_V1 = False   # Extend GRIND_STAGNANT to XL 5-7 (bump floor up to D3/D4 after 3000t stagnant) + clean XL7 exit after 3500t stagnant or t>=11000 with route unblock
UNIHORN_UNID_OK_V1 = True         # Fix unihorn() regression: allow applying owned unknown-BUC unicorn horns (95% non-cursed; cursed ones marked & skipped on first use)
SOKO_HALLU_FIX_V1 = True          # Sokoban-only hallucination fix: skip futile dust Elbereth while hallu (99.6% fail) & fight adjacent monsters instead of taking free hits
UNARMED_FALLBACK_WIELD_V1 = False  # If no known non-cursed melee weapon beats a knife/dagger (dps<6.5), allow wielding an unknown-BUC heavy melee weapon instead of fighting bare-handed
SOKO_ZOO_CHOKE_HOLD_V1 = True     # Thermopylae 4:1 zoo choke hold: hold 1-wide east corridor (gate_y, 50) for 1-v-1 kills instead of charging into x<=48 open zoo room (15t quiet release for sleepers)
PROTECT_EXCALIBUR_JUNK_V1 = False  # Fix _feye_junk() bug: never throw Excalibur/artifacts or best melee weapon over boulders or at floating eyes + water_demon_vigil typo rewrite
SOKO_NAV_TRAPS_V2 = False          # Fix go_to_sokoban() trap-cutoff stall (60t retry + immediate target recompute instead of yield False) + extend FIND_SOKOBAN budget when oracle_level known
WERE_REFETCH_CROSS_LEVEL_V1 = True  # Allow were_refetch() to travel back <=2 main-dungeon floors to recover dropped armor/weapon pile after lycanthropy morph
ARMOR_RISK_PLUS2_V1 = False        # Fix JF_ARMOR_RISK off-by-one (+1 penalty instead of +2) so plain unknown-BUC >=+2 AC upgrades (leather->scale, scale->mithril, chain->plate) are worn
GLOBAL_HALLU_FIX_V1 = False        # Extend hallucination fix globally: skip 99.6%-failing dust Elbereth while hallu everywhere & allow fighting adjacent hostiles outside Minetown/Oracle
EAT_FIRE_RES_POWER_V1 = False      # Add safe non-poisonous fire-resistance corpses (red mold, fire ant, red naga, hell hound, flesh golem) to power_corpse_ids() until fire resistant
ALIGN_BUDGET_FIX_V1 = False        # Fix ALIGN_BUDGET overestimation (+1 chaotic kills only instead of +2 all kills) + gate peaceful dwarf hunt to XL>=7 (prevents XL 5-6 negative-alignment prayer failures)
SOKO_41_WAND_UNLEASH_V1 = False    # Strictly on 4:1 ONLY: unpack attack wands & heals from bags at closed zoo gate + zap ray-safe known attack wands against serious adjacent zoo threats (not breaking Elbereth)
PYROLISK_GAZE_COVER_V2 = False     # When in non-adjacent pyrolisk couldsee() LOS without fire res (HP<85% or blocked by another adj mob), strongly prefer stepping 1 tile out of LOS over meleeing a blocker
FIND_SOKO_NO_QUIT_V1 = True       # Never quit FIND_SOKOBAN early at 10k turns (allow 30k + 6 stall retries + 60t trap-cutoff retry) + sweep 4:1 for up to 150 steps if prize was picked up by a monster
SOKO_ZOO_PERM_ELB_BEHIND_V1 = True # Burn permanent Elbereth 1 tile around corner (gy-1, 50) BEFORE opening 4:1 zoo gate (zero -100 melee stall on (gy, 50); instant LOS-free sanctuary when hurt/gazed/losing)
SOKO_41_KILLER_WAND_V1 = True      # Sokoban ONLY: +12 wand zap priority vs proven lethal Sokoban killers (pyrolisk, cockatrice/chickatrice, trolls, leocrotta, mumak, minotaur, lich, mind flayer, dragons) when safe so wands beat melee
D13_PROACTIVE_ALTAR_RESET_V1 = True # Pre-Sokoban D1-D3 ONLY: keep offering fresh corpses on a reachable co-aligned altar even after _got_artifact whenever prayer timeout needs reset or god angered (resets u.ublesscnt=0 / Luck)
PRESOKO_KILLER_WAND_AND_EARLY_V1 = True  # Pre-Sokoban ONLY: early attack-wand danger zaps (4<=ttd<8) + +12 killer-wand priority vs lethal Pre-Soko threats when hurt or losing
SOKO_DOORSTEP_EXCAL_V1 = True      # E3 Handoff Fix: ONLY at Sokoban '<' doorstep when still carrying plain long sword, detour to nearest fountain / Oracle 4-fountains (<=900t) before climbing into 4:4 (0% churn on Has-Excal games)
SOKO_DOORSTEP_EXCAL_MAX_DIST = 6   # Max floor distance from Sokoban entry for known-fountain doorstep detour
SOKO_DOORSTEP_EXCAL_BUDGET = 900   # Hard turn cap for doorstep Excalibur detour
SOKO_DOORSTEP_EXCAL_ORACLE = True  # Allow 1-floor-up Oracle center 4-fountain fallback when no fountain is known
SOKO_DROP_ELIM_V7 = True           #Pkg29: Strictly failure-path-only (_soko_drop / _soko_41_hole_rescue / _soko_pit_walk_break_step, 0% pre-drop churn): bag-aware earth scroll + open-room earth rescue on no-solution deadlocks + wand of digging in V6/_bt_strike + sessile-safe V6 adjacent check + 4:1 b==h earth-backed break
SOKO_DROP_ELIM_V8 = True           #Pkg34 (305/948, 0 errs, +4/-1 dev300): Strictly Sokoban failure-path-only (0% Pre-Soko/pre-drop churn): (1) launch SOKO_41_HOLE_RESCUE_V1 on solved 4:1 cut-hole hang + corridor_plug exit, (2) break boulder or clear corridor monster to stairs in fetch_44/return_41, (3) 4:1 open-room earth up to 16 holes, (4) post-V6 _soko_drop pinned/invisible-monster gold barrage, (5) bag/mattock-aware UNBOX & SOKO_GO_UP corridor unstick
SOKO_BAG_AND_CURSE_UNLOCK_V1 = False  # Fix all broken .container checks + prompt-safe zoo scroll reading + zero-churn Strip-to-Cursed armor unlocker at Sokoban '<' doorstep & solved 4:1 pre-zoo gate
SOKO_DOORSTEP_EXCAL_V2 = False     # Enable safe unwielded fountain dipping + session-end re-wield + demon-vigil typo rewrite strictly inside SOKO_DOORSTEP_EXCAL_V1 for pick-axe/mattock carriers
SOKO_FULL_BOARD_SOLVER_V1 = True   #Pkg29: Unlock sokorecover 0.2 on table_exhaust 1..22 boulder boards (fixing soko-4a n+=100 bug) + fallback max_missing=3 reference suffix
SOKO_ZOO_PLANNER_V2 = True         #Pkg29: Deterministic $0 NetHack 3.6.7 physics Zoo Tactical Planner on solved 4:1 (AC>=2 gated + Elbereth-safe multi-target rays + pyrolisk L-corner cover + speed/scare monster)
PF_RESCUE_AND_TAINT_SHIELD_V1 = False  # Pre-Sokoban prayer-fail recovery (mollified reset + pf=1 XL<8 unblock + reactive faint_guard + M2_UNDEAD taint shield + last-tick juice/booze/horn nutrition rescue)
PF_PURE_RESCUE_V1 = True               #Pkg34 (305/948, 0 errs, +1/-0 dev300): Strictly prayer_failed==True ONLY rescue (0% healthy-game divergence): no suicide Gehennom rescue dive on Soko route + mollified reset + pf=1 XL<8 unblock + reactive faint_guard + hold_loop + pf=1 bagged juice/booze/horn nutrition rescue
ZERO_RISK_INTRINSICS_V1 = False    # Adjacent-only (max_dist=1) zero-risk non-poisonous MR_POISON & MR_FIRE corpse eating when not satiated and calm
SOKO_CURSE_UNLOCK_SAFE_V2 = True   #Pkg29: Zero-churn cursed-armor unlock using ONLY holy water / known remove-curse / known enchant-armor (zero SCROLL_MEDIUM teleport/fire, zero premature bag unpack)
PRESOKO_CRISIS_UNLEASH_V1 = False  # Strictly imminent-death (EARLY_ESCAPE fallback & LAST_RESORT) bagged escape extraction + known gain-level quaff + scare-monster drop (0% survivor churn)
P30_FAINT_DANGER_LIVE_V1 = False       # Pkg30 Pre-Soko: live faint-danger prayer (inside not STARVE_CLOCK path) when Fainting + adj hostile + gap>=600 (or gap>=500 & imminent 1-faint kill)
P30_CRITICAL_PREEMPT_V1 = False        # Pkg30 Pre-Soko (Bug 1a): reset call_update on crit-HP in Agent.preempt & yield wand_danger/elbereth_rest to safe500/crit-heal outside Sokoban
P30_NAKED_RECOVERY_V1 = False          # Pkg30 Pre-Soko (C3): instant combat wield & safe <=6-step pile fetch strictly when human, unarmed, AC>=9 or _were_piles, & hostile within 2
P30_SHOP_RING_AND_DEPTH17_V1 = False   # Pkg30 Pre-Soko (D): remove unidentified trial ring near shops/peaceful shopkeepers + raise fast_soko_runner D14 early-stop to D17
P30_TYPO_LR_UNBLOCK_V1 = False         # Pkg30 Pre-Soko (C8b): outside Sokoban, stop LR_ELBERETH from suppressing LAST_RESORT at <=max(4,HPmax//10) when already on corrupted dust engraving
P30_GRIND_XL7_EXIT_V1 = False          # Pkg30 Upstream Macro: exit D1-D3 grind at XL 7 (instead of XL 8) & lower Soko route min_xl 8->7 to slash D1-D3 pf=1 starvation prayers
P30_CURSE_UNLOCK_WT_GUARD_V1 = False   # Pkg30 Handoff Polish: never extract heavy bagged armor in curse_unlock unless blocker is unlocked and weight stays Unburdened
P30_DET_SOKORECOVER_V1 = False         # Pkg30 Track 3a (REJECTED +0/-3): deterministic sokorecover
P30_TE2_ZOO_SEARCH_V1 = False          # Pkg30 Track 3b (100% dnum==4, zero-churn surgical): hole-rescue fallthrough fix + pyrolisk L-corner cover rest + G.STONE/solved-4:1 striking + strict p_dead>=0.08 TE2 rescue & passive-stall anti-freeze
P30_MLP_GATED_OVERRIDE_V1 = False      # Pkg30 ML (REJECTED -2..-5 1-ply horizon illusion): 1-ply risk-gated MLP override in fight2
P30_TE2_NN_LEAF_GATE_V1 = True         #Pkg30: 4-ply TE2 beam-expectimax simulated leaf evaluated by calibrated 0.9485-AUC Pre-Sokoban Combat Leaf MLP (302/948 = +5 overall, 203/648 = +4 blind, 5/5 splits strictly UP, 0 errors)
P30_MLP_DISENGAGE_SPLIT_V1 = False     # Pkg30 ML: branch-specialist calibrated MLP disengage in Agent.losing_fight() (separate Pre-Soko & Sokoban models/thresholds)
P30_MLP_PRE_PATH = 'weights/p30_pre_state_h30.npz'  #Pkg30: Calibrated H=30 Pre-Sokoban specialist TacticalValueMLP .npz (VAL AUC 0.9485, ECE 0.0005, state_only=True)
P30_MLP_SOKO_PATH = ''                 # Relative (under combat/) or absolute path to Sokoban specialist TacticalValueMLP .npz
P30_MLP_SOKO41_PATH = ''               # Optional Sokoban 4:1-only specialist TacticalValueMLP .npz (falls back to P30_MLP_SOKO_PATH)
P30_MLP_DISENGAGE_PRE_PATH = ''        # Optional separate Pre-Soko disengage V(s) model .npz (falls back to P30_MLP_PRE_PATH)
P30_MLP_DISENGAGE_SOKO_PATH = ''       # Optional separate Sokoban disengage V(s) model .npz (falls back to P30_MLP_SOKO_PATH)
P30_MLP_PRE_GATE_CUT = 0.25            #Pkg30: Pre-Soko 4-ply NN leaf gate p_die threshold (fires only when combined 34-turn death risk >= 0.25)
P30_MLP_PRE_GATE_DELTA = 0.09          #Pkg30: Pre-Soko required combined p_surv improvement to override TE2 baseline choice
P30_MLP_SOKO_GATE_CUT = 0.0            # Sokoban gated override p_die threshold (0.0 = disabled)
P30_MLP_SOKO_GATE_DELTA = 0.06         # Sokoban required p_surv improvement to override
P30_MLP_SOKO41_GATE_CUT = 0.0          # Optional Sokoban 4:1-specific gated override p_die threshold (0.0 = use SOKO_GATE_CUT)
P30_MLP_SOKO41_GATE_DELTA = 0.06       # Optional Sokoban 4:1-specific required p_surv improvement
P30_MLP_GATE_ALPHA_HP = 0.15           # Tie-break / HP-preservation weight inside gated override
P30_MLP_DISENGAGE_PRE_THR = 0.0        # Pre-Soko losing_fight() p_surv threshold (0.0 = disabled)
P30_MLP_DISENGAGE_SOKO_THR = 0.0       # Sokoban losing_fight() p_surv threshold (0.0 = disabled)
P31_TE2_NN_LEAF_V2 = False             # Pkg31 ML: v2 120-dim Top-4 entity + escape-geometry 256x128 calibrated Combat Leaf NN inside 4-ply TE2
P31_MLP_PRE_PATH = ''                  # Relative (under combat/) or absolute path to v2 Pre-Sokoban 120-dim specialist .npz
P31_MLP_SOKO_PATH = ''                 # Relative (under combat/) or absolute path to v2 Sokoban 120-dim specialist .npz
P31_MLP_SOKO41_PATH = ''               # Optional v2 Sokoban 4:1-only 120-dim specialist .npz
P31_MLP_PRE_GATE_CUT = 0.0             # v2 Pre-Soko p_die gate threshold (0.0 = disabled)
P31_MLP_PRE_GATE_DELTA = 0.09          # v2 Pre-Soko required p_surv improvement
P31_MLP_SOKO_GATE_CUT = 0.0            # v2 Sokoban p_die gate threshold (0.0 = disabled)
P31_MLP_SOKO_GATE_DELTA = 0.07         # v2 Sokoban required p_surv improvement
P31_MLP_SOKO41_GATE_CUT = 0.0          # v2 Sokoban 4:1 p_die gate threshold (0.0 = use SOKO_GATE_CUT)
P31_MLP_SOKO41_GATE_DELTA = 0.07       # v2 Sokoban 4:1 required p_surv improvement
P31_TE2_INSEARCH_BLEND_WEIGHT = 0.0    # Optional risk-bounded smooth NN leaf score bonus (in HP-equivalent units) when p_die >= 0.12
P31_TE2_INTREE_3HEAD_V1 = False        # Pkg31 Track 1: true in-tree 4-ply beam search guided by 3-head (p_surv, dhp, p_win) Combat Leaf NN + win-preserving root gate
P31_TE2_INTREE_W_SURV = 35.0           # In-tree leaf bonus weight on calibrated 34-turn survival (HP-equivalent units)
P31_TE2_INTREE_W_WIN = 25.0            # In-tree leaf bonus weight on calibrated episode win probability (HP-equivalent units)
P31_TE2_INTREE_BEAM_WIDTH = 4          # Beam width when in-tree NN leaf evaluation is active
P31_TE2_ROOT_MAX_WIN_DROP = 0.025      # Win-preserving root override guard: reject survival override if p_win drops > this
P32_LIGHTSPEED_SIM_V1 = False          # Pkg32: C++17 nethack_lightspeed exact NH 3.6.7 belief-state tactical simulator (Tier-2 deep search)
P32_LIGHTSPEED_SOKO_ONLY = True        # Phase 1B: restrict lightspeed Tier-2 search to Sokoban 4:1 zoo combat (0% Pre-Soko churn)
P32_LIGHTSPEED_NUM_WORLDS = 32         # Determinized belief worlds per lightspeed search
P32_LIGHTSPEED_MAX_PLIES = 12          # Multi-ply continuation depth in C++17 simulator
P32_LIGHTSPEED_ROLLOUT_BEAM = 1        # Continuation lookahead beam width (1 = fast greedy tactical, 2 = 2-ply top)
P32_LIGHTSPEED_MIN_PDEAD = 0.04        # Minimum C++ p_dead on baseline action to override purely on survival
P32_LIGHTSPEED_MIN_PDEAD_DROP = 0.06   # Minimum C++ p_dead reduction required for a survival override
P32_LIGHTSPEED_MIN_SCORE_GAIN = 25.0   # Minimum CVaR score gain required for a non-lethal tactical override (e.g. wand/kiting)
P32_SOKO_ZERO_CHURN_FIXES_V1 = False   # Pkg32: 100% dnum==4 surgical fixes (hole-rescue yield guard, pyrolisk L-corner rest, solved 4:1 striking path)
P32_SOKO41_WAND_UNLOCK_V1 = False      # Pkg32: Sokoban 4:1 wand fixes (fire/elec/reflect self-immunity + cancellation/slow wands vs apex killers)
P32_SOKO41_LIGHTSPEED_AGENCY_V1 = False  # Pkg32: Un-handcuffed 4:1 wand/potion/escape candidates + survival/stall-gated C++17 lightspeed rescue
P32_LIGHTSPEED_SOLO_COMBAT_V1 = False  # Pkg32: Full standalone C++17 nethack_lightspeed combat commander (replaces fight_heur + TE2 directly in fight2)
P33_NHSIM_COMBAT_V1 = False            # Pkg33: Real NetHack 3.6.7 C belief-state forward simulator in fight2 (libnethack_sim, zero-peeking)
P33_NHSIM_SUPERVISOR_V1 = False        # Pkg33: Top-level First-Look Turn Supervisor (evaluates risk first each turn, hands off when safe)
P33_NHSIM_SOKO_ONLY = False            # Full-game First-Look Turn Supervisor when enabled (True = restrict to Sokoban branch only)
P33_NHSIM_NUM_WORLDS = 16              # Determinized belief worlds per libnethack_sim evaluation (tuned 30.0% 100-seed sweet spot)
P33_NHSIM_MAX_PLIES = 10               # Rollout horizon in hero plies per world
P33_NHSIM_BEAM_WIDTH = 3               # Multi-ply tactical expectimax beam width on top root candidates (0/1 = 1-ply)
P33_NHSIM_SEARCH_DEPTH = 2             # Tactical expectimax branching depth when beam_width >= 2 (2 = 2-ply, 3 = full 3-ply)
P33_NHSIM_MACRO_SUPERVISOR_V1 = False  # Pkg33: Pre-Sokoban Non-Combat Macro Supervisor (WEAR/EAT/blind-ID/fountain/lycan/early-disengage, zero fight2/4:1 touch)
P33_NHSIM_MACRO_WORLDS = 24            # Determinized worlds per Pre-Soko macro evaluation
P33_NHSIM_MACRO_PLIES = 16             # Rollout horizon in hero plies for Pre-Soko macro supervision (sweep 10/16/24)
P33_NHSIM_MACRO_DISENGAGE_V1 = True    # Enable high-confidence Pre-Soko losing_fight disengage gate when MACRO_SUPERVISOR_V1 is on
P33_NHSIM_MACRO_DISENGAGE_PD = 0.45    # Required stand-and-fight death prob to trigger Pre-Soko disengage
P33_NHSIM_MACRO_DISENGAGE_DELTA = 0.25 # Required death-prob reduction from disengaging
P33_NHSIM_MACRO_BURST_HP78_V1 = False  # Allow Pre-Soko disengage check up to <80% HP strictly when a high-burst killer is at d<=2
P33_NHSIM_MACRO_LYCAN_V1 = False       # Optional pre-morph lycanthropy #pray cure (off by default to protect prayer cooldown)
P33_NHSIM_GRIND_READY_V1 = False       # Non-combat libnethack_sim XL7 grind-exit readiness stress test (soldier ant + rothe gauntlet)
P33_NHSIM_GRIND_READY_MIN_T = 7000     # Minimum turn before XL7 readiness stress test can trigger early exit
P33_NHSIM_GRIND_READY_STAG = 1500      # Or minimum turns spent at XL7 before readiness stress test can trigger
P33_NHSIM_GRIND_READY_MAX_PD = 0.08    # Max allowed real-engine melee death probability against D6-7 ambush
P33_NHSIM_GRIND_READY_MIN_HPF = 0.48   # Min required ending HP fraction after D6-7 ambush to certify ready
PRE_SOKO_RAY_RETREAT_V1 = False        # Zero-churn Pre-Sokoban bolt/ray wall-cover retreat (extends SOKO_RAY_RETREAT_V3 outside Sokoban)
PRESOKO_ARBITRATOR_V1 = False          # Experimental Zero-.preempt() 1-turn Pre-Sokoban Arbitrator (autoascend/presoko/)
PRESOKO_PLAN_MODE = ''                 # Clean Strangler-Fig PreSokoMacroPlan mode: '' (off), 'parity', 'xl7_ready', 'xl7_kit', 'mines_only', 'mines_peaceful', 'xl7_ready_excal'
P35_AUTOPSY_FIXES_V1 = False           # Pkg35 master flag: activates all 6 zero-churn surgical combat & gear autopsy fixes below
P35_MUMMY_WRAP_GUARD_V1 = False        # Pkg35.1: refuse un-BUC-tested 0-AC mummy wrapping that risks permanent cursed ARM_SUIT lockout (s050, s040)
P35_PARALYSIS_DROP_V1 = False          # Pkg35.2: never keep loose identified potion of paralysis in main pack where fire boils it (s039)
P35_SOKO_SEARCH1_V1 = False            # Pkg35.3: never multi-turn search(5) in Sokoban rest when fast killer seen <=25t or dust Elbereth smudged (s035)
P35_ELB_IMPAIRED_V1 = False            # Pkg35.4: veto blind/hallu/conf/stun/ignorer/grabbed dust Elbereth in fight_heur HP<30 fallback (s040, s018, s014)
P35_EMERGENCY_WAND_STAIR_V1 = False    # Pkg35.5: crisis <=35% HP sleep/attack wand unlock over melee/worm-tooth, 1-step LAST_RESORT STAIR_UP, 4:1 hallu anti-advance (s059, s018, s031, s024, s037)
P35_POLY_GEAR_RECOVER_V1 = False       # Pkg35.6: expand were_refetch cross-level reach <=4 when naked/unarmed, keep pile until gear cleared, enable naked_combat_recovery (s031, s013, s064)
P35_TE2_ZAPPER_WAND_V1 = False         # Pkg35.7: inject public observed wand-zapper (ranged_knowledge.recent) into TE2 ray simulation + crisis <=40% HP charged sleep-wand candidate (s059)
P35_WAVE_A_V1 = False                  # Pkg35 Wave A: 16 pure Tier-1 ZERO-churn active-path bugfixes from the 5-auditor Pkg34 codebase audit
SOKO41_RL_COMBAT_V1 = False            # Unified Sokoban 4:1 RL combat policy (0% Pre-Sokoban/4:4..4:2 churn; pure-NumPy .npz inference)
SOKO41_RL_WEIGHTS_PATH = 'weights/soko41_ppo_v1.npz'  # Relative (under soko_rl/) or absolute path to pure-NumPy Soko41RL .npz weights
SOKO41_RL_HAZARD_YIELD = True          # Yield RL on 4:1 to Pkg34 domain-physics guards (pyrolisk gaze, active ray-shooter, hole-rescue)
SOKO41_RL_CRISIS_GATE_V1 = False       # Zero-churn crisis-latched 4:1 RL rescue (dormant on healthy Pkg34 4:1; engages on losing_fight/low-HP/swarm crisis)
SOKO41_RL_CRISIS_HP_PCT = 45           # HP% crisis trigger threshold when SOKO41_RL_CRISIS_GATE_V1 is enabled
SOKO41_RL_ENTRY_ROUTER_V1 = False      # Episode-level 4:1 entry router (Pkg34 vs RL; evaluated once, zero step-dithering, 0% Pre-Soko churn)
SOKO41_RL_ROUTER_PATH = ''             # Relative (under soko_rl/) or absolute path to pure-NumPy Soko41EntryRouter .npz
SOKO41_RL_ROUTER_AUX_WEIGHTS_PATH = '' # Optional secondary RL policy .npz (e.g. r3) probed ONCE at 4:1 entry for critic/KL features
SOKO41_RL_ROUTER_THRESHOLD = None      # Optional float override for router ΔP threshold (None = use threshold stored in router .npz)
PRAYER_GOVERNOR_MODE = 'calm_1250'     # Clean Strangler-Fig PrayerGovernor mode (calm_1250 extends calm delay to Sokoban & intact Elbereth shelter)
PRAYER_INTEGRITY_V1 = True             # Wave 1 pure zero-churn NetHack 3.6.7 prayer/luck/calendar physics (Friday-13th allmain.c:64/timeout.c:488, pray.c:1705/1739 mollification, dothrow.c:1976 mirror ban)
PRAYER_MEAL_HP75_V1 = False            # Allow before_hunger_prayer_meal at >=75% HP when not adjacent (separate toggle for clean ablation)
SOKO_PRIZE_SWEEP_V9 = True             # Pure failure-path 4:1 prize sweep anti-blacklist + floor pile & monster hunt before exiting solved 4:1 without prize (975200119)
SOKO_DROP_ELIM_V9 = False              # Extended Sokoban drop rescue (disabled by default; SOKO_PRIZE_SWEEP_V9 carries the clean 4:1 prize-exit fix)
COMBAT_SURVIVAL_V1 = False             # Experimental combat survival bundle (disabled by default after clean600 ablation)
ITEM_ECONOMY_MODE = 'baseline'         # Clean Strangler-Fig Bayesian Item-ID, Shop, Altar & Pack Economy Engine: '', 'parity', 'baseline', 'price_id', 'shop_buy', 'altar_buc', 'pack_deploy', 'soko_only', 'soko_pure', 'soko_stack3', 'zero_churn', 'v2', 'v3', 'v4', 'v5', 'v6', 'full'
GEAR_RECOVERY_MODE = ''                # Clean Strangler-Fig GearRecovery mode: '' (off), 'parity', 'armor_risk_fix', 'lycan_recover', 'v1'
UNIFIED_COMBAT_MODE = ''               # Clean Strangler-Fig UnifiedCombatController: '', 'parity', 'nnue_hybrid', 'nnue_direct', 'nnue_pure_leaf', 'nnue_all', 'nnue_all_direct'
UNIFIED_COMBAT_NN_PATH = ''            # Relative (under combat/) or absolute .npz calibrated TacticalValueMLP (defaults to P30_MLP_PRE_PATH)
UNIFIED_COMBAT_SOKO_NN_PATH = ''       # Optional Sokoban specialist .npz (falls back to UNIFIED_COMBAT_NN_PATH)
UNIFIED_COMBAT_W_SURV = 40.0           # In-tree C++ NNUE weight (HP-eq) on calibrated 34-turn survival (p_tot - anchor)
UNIFIED_COMBAT_W_HP = 12.0             # In-tree C++ NNUE weight (HP-eq) on calibrated expected ΔHP
UNIFIED_COMBAT_SURV_ANCHOR = 0.85      # Centering anchor for in-tree C++ NNUE survival bonus
PRESOKO_MACRO_RL_V1 = False            # Part 1 Pre-Sokoban Macro RL: unified 4-head Actor-Critic MLP replacing contradictory grind/prayer/dwarf/excal flags (0% post-4:4 churn)
PRESOKO_MACRO_RL_MODE = 'policy'       # 'policy' (pure-NumPy .npz) or 'teacher' (Pkg34+V2 BC trace collection)
PRESOKO_MACRO_RL_WEIGHTS_PATH = ''     # Path to pure-NumPy PreSokoMacroNumpyPolicy .npz weights
PRESOKO_MACRO_RL_DETERMINISTIC = True  # Greedy argmax in eval; False for stochastic online PPO rollouts
PRESOKO_MACRO_RL_TEMPERATURE = 1.0     # Sampling temperature during stochastic PPO rollouts
PRESOKO_COMBAT_RL_V1 = False           # Part 1B Pre-Sokoban Encounter-Scoped Flat 1-Turn Combat RL (0% post-4:4 churn)
PRESOKO_COMBAT_RL_WEIGHTS_PATH = ''    # Path to pure-NumPy NumpyPreSokoCombatPolicy .npz weights
PRESOKO_COMBAT_RL_DETERMINISTIC = True # Greedy argmax in eval; False for stochastic GRPO/PPO rollouts
PRESOKO_COMBAT_RL_TEMPERATURE = 1.0    # Sampling temperature during stochastic GRPO/PPO rollouts
PRESOKO_COMBAT_RL_TACTICAL_ONLY = True # Residual tactical override mode (Pkg34 handles routine MOVE/THROW/WAIT via DEFER)
PRESOKO_COMBAT_RL_ALLOW_STAIRS = True  # Allow ACT_STAIRS override in tactical mode
PRESOKO_COMBAT_RL_ALLOW_ELBERETH = True # Allow dust ACT_ELBERETH override in tactical mode
PRESOKO_COMBAT_RL_ALLOW_BURN_ELBERETH = True # Allow permanent burned Elbereth (fire/lightning wand or athame)
SOKO_FIXED_EARTH_ID_V1 = True          # Enable 4:4 fixed-cell scroll-of-earth inference (dat/sokoban.des:86-87,150-151) without dead native_interface_enabled gate
SOKO_EARTH_RESCUE_FIX_V1 = True        # Failure-path 4:1/earth hole rescue fixes: (4,49) north_mode vs doorway order, 4:1 luck/gray waive, north_push_back exit, disable fake dig_wand exit (dig.c:1464-1575), fetch_44 hole-drop on 4:2/4:3 (trap.c:458-489), yield & SOKO_GO_UP guards
FIND_SOKO_DIG_GUARD_V1 = True          # FIND_SOKOBAN repeat-dig-down guard (prefer teleport over consecutive dig-down past D12) + wand-of-digging in _soko_stall_dig
SOKO_RAY_COVER_V4 = True               # Strictly 4:1 Sokoban (zap.c:4215-4229, mthrowu.c:1054): react to death/magic-missile/sleep rays and 'whizzes by you!' near-misses + 1-step perpendicular solid-wall cover fallback
SOKO_41_PRIZE_ACCESS_V1 = True         # Strictly solved 4:1 Sokoban: clear passive blockers anywhere in zoo/prize area (42<=x<=50, 4<=y<=19) + never let pile_done/tcap mask newly dropped visible prize glyphs in _soko_prize_floor_sweep
SOKO_TELEPORT_WAND_RESCUE_V1 = True    # Strictly Sokoban-only (zap.c:295-300,1995-1998, teleport.c:1228-1582, dat/sokoban.des:12): wand of teleportation works in Sokoban with 0 Luck penalty & 0% MR — unlock for _soko_drop_rescue_v6 pinned/boulder clear, 4:4 PIT_WALK & 4:1 breakthrough boulder teleport, and solved 4:1 lethal combat rescue
SOKO_SQUEEZE_PINNED_V1 = True          # Strictly inside _soko_drop_rescue_v6() ONLY (0% pre-drop churn; hack.c:367-375, 1647-1710, 3023-3096, dat/sokoban.des:21): drop excess weight <= carrying_capacity - 850 (or empty), squeeze orthogonally onto blocking boulder, melee-clear pinned blocker inside atom_operation(allow_update=True), step back, recover all gear & resume

# Overnight Mechanics Sprint v2 (promoted clean failure-path Sokoban drop elimination + safe 4:1 survival)
SOKO_DROP_ELIM_V10 = True              # Strictly failure-path dnum==4: bag-aware drop/pit-walk tools, drop_rescue nutrition waive, invisible-monster barrage & cap-855 squeeze fixes, deadlock open-room earth rescue & dynamic reachable stance recompute
SOKO_DROP_ELIM_V11 = True              # Stacks on V10 (strictly failure-path / bugfixes in Sokoban & FIND_SOKOBAN): protect earth scroll in _droppable during hole rescue, fix HOLE_RESCUE return_41/ping-pong/tries/floor-earth/blocker-clear/2nd-earth-scroll, stop premature TOUR stall in SOLVE_SOKOBAN, PIT_WALK welded-pick & guilt-luck, PRIZE_SWEEP drop-for-prize & blocker clear, FIND_SOKOBAN dlevel>=11 climb
SOKO_41_SAFE_SURVIVAL_V2 = True        # Strictly dnum==4, dlevel==1 zero-self-bounce survival: fix broken .container bag unpack in door_reach.py for zero-self-bounce heals/buffs/non-bouncing wands, unlock cursed armor/mithril at any AC if gain>=3, and boost non-bouncing rescue wands (death/teleport/sleep/cold/striking) on 4:1 losing combat vs apex killers
DWARF_GEAR_HUNT_V1 = True              # Safe alignment-verified Pre-Sokoban dwarf armor farming (makemon.c:367-387, uhitm.c:703 -> mon.c:2921 zero Luck penalty): continue hunting peaceful dwarves after pick-axe when lacking mithril/AC (margin>=18, cap 5 kills, HP>=80%, XL>=6)

# Overnight Mechanics Sprint v3 (verified +20/1200 NonBlind-1200 across clean600/dev300/fresh300, 0 errors)
SHOP_SAFE_LYCAN_V1 = True              # Shop-safe lycanthropy gear recovery (record _were_piles on transform, fast naked rewear & dagger-wielding recovery, strictly exclude FOR_SALE/UNPAID shop items) + treat Friday-13th unluck like prayer_failed in faint_guard
FIND_SOKO_ORACLE_FIX_V1 = True         # In go_to_sokoban, break (0,depth-1)<->(0,depth) stair ping-pong (>=3 descents within 50t with no '>' found) by exploring current floor
EXCAL_DOORSTEP_FIX_V1 = True           # Allow dipping an already-welded cursed plain long sword directly (fountain.c:dipfountain blesses & unwelds into Excalibur) + raise Oracle 4-fountain explore budget in doorstep_excal_seek
SOKO_RAY_COVER_ALL_FLOORS_V1 = True    # Strictly dnum==4: extend SOKO_RAY_COVER_V4 (ray/wand hits, near-misses, 1-step wall cover & blind escape) to all Sokoban floors 4:4-4:1 + enforce wand_ray_self_safe for death/sleep and low-HP fire/lightning/mm
SOKO_GEAR_AND_COCKATRICE_V1 = True     # Strictly dnum==4: recover nymph-stolen & squeeze-dropped gear via _were_piles (with boulder-skip & AgentPanic-safe cleanup) + detect & never melee cockatrice-corpse-wielding monsters (mhitu.c:2180)
SOKO_DROP_ELIM_V12_CLEAN = True        # Strictly dnum==4 failure-path drop fixes (0-1 BFS corridor cut-hole earth rescue, abort cap fixing 200k loops, 4:1 fetch_44 hole-drop, _soko_solvable_without guard, pick-axe breakthrough cap 3->6, Sokoban _feye_junk Excalibur protection, Sokoban-scoped UNBOX search(1), stair-path level.objects boulders)

# Track A Mechanics Sprint (verified clean 3-flag stack on clean600: 231 -> 235/600 = 39.17%, +4/+0.67pp, 4:4 +4, 4:1 +3, Shk 5->1, 0 errors)
SOKO_DROP_ELIM_V13 = True              # Strictly dnum==4 failure-path drop wipeout: fix takeoff() None-return bug in SOKO_SQUEEZE_PINNED_V1, 4:1 60k/solved budget fix, Phase 3 deadlock teleportation wand, pit_walk closed-door/break-first/push/squeeze-unblock & higher break caps
TRACK_A_SAFETY_V1 = True               # Surgical shop/gear safety: shop-safe wand targeting (fight_heur/wand_danger/combat_items), shop trial-ring removal, succubus/nymph strip pile recording, <25% HP same-floor were_refetch guard & deduplicated empty-pile prune
SOKO_DOORSTEP_EXCAL_V3 = True          # Zero-churn on Has-Excal games: fix Oracle premature exhaustion when 1 known fountain dries up (s174) + allow trap-walk/explore to reach blocked '<' stair back to Oracle at Sokoban doorstep (s008, s014)

# Early-Level Mechanical Bugfixes (7 zero-churn source-verified fixes)
EARLY_MECH_FIXES_V1 = True             # (1) Ban yellow-mold/violet-fungus tins & stop hallu D2<->D3 ping-pong / leaving Elbereth; (2) remove identified non-cursed levitation ring on safe floor (depth<=15); (3) persistent shop/temple potential-conflict ring removal via peaceful_monster_mask; (4) fountain DEMON_NO_REDIP & visible water-demon dip block; (5) pit-pickup unreachable_items_until + Pre-Soko slow-wand / dig-past-Soko guards; (6) hard lethal passive-splash melee veto (acid blob/molds); (7) Friday-13th Luck-decay window (timeout.c:488-505) & poly_hp_is_buffer down to max(6, maxhp//10)

# Early-Grind Mechanical Fixes v1 (verified across 1,248 matched seeds: Official-948 +15/+1.58pp, Blind-648 +7/+1.08pp, clean300 +4/+1.33pp, 0 errors)
EARLY_GRIND_MECH_V1 = True             # Master toggle for the 4 clean source-verified Early-Grind mechanical fixes
EG_FREEHAND_DEMON_FIX_V1 = False       # M1: engrave.c:431-435 freehand() in can_engrave() + water_demon_vigil no-ping-pong & dust-typo rewrite
EG_ELB_TIMESTAMP_RACE_V1 = False       # M2: record _elbereth_engraved_t/_hp inside refresh_engraving() before atom_operation() exits & preempts
EG_FAINT_PRAYER_FIX_V1 = False         # M4: allow gap>=600 Fainting prayer when not poly_hp_is_buffer() & chewed by adj hostile with no burned Elbereth
EG_GIFT_TIMEOUT_FIX_V1 = False         # M5: pray.c:1409 dosacrifice() artifact gift ('Use my gift wisely') sets u.ublesscnt=rnz(300) — reset last_prayer_turn & clear zero-timeout signal

# Mines & Minetown Competency v1 (source-verified zero-churn standalone competency + opt-in Minetown routing engine)
MINES_COMPETENCY_V1 = True             # Standalone zero-churn Mines/Minetown/Magic-Lamp competency: dark-Mines lamp lighting (apply.c:1352-1403, skipping brief M1 stair-tests), fixed peaceful-priest scan in buy_protection(), co-aligned altar holy water (pray.c:1931) + holy-water dipping (potion.c:1245) + blessed magic lamp wish (apply.c:1484-1499)

# Minetown Early Progression v1 (PF-only rescue in main_plus_rescue mode with MINES_SKIP_AC=99 -> 0% non-PF churn)
MINETOWN_EARLY_PROG_V1 = True          # Master switch: enabled in main_plus_rescue + MINES_SKIP_AC=99 (PF-only Minetown rescue)
MINES_ROUTE_MODE = 'main_plus_rescue'  # Routing mode: 'main_plus_rescue' (exact main D1-D3 grind; Mines only on PF/weak AC)
MINES_LAMP_V1 = False                  # Standalone lamp/lantern lighting in dark Mines (apply.c:1352-1403)
MINES_VISIT_TURNS = 850                # Turn budget on regular Minetown floor (explore, shop, priest, altar)
MINES_ORCISH_TURNS = 350               # Tighter loot budget on Orcish Town (minetn-1)
MINES_TOTAL_BUDGET = 2600              # Hard total Mines turn cap before climbing back out
MINES_M12_SWEEP_TURNS = 240            # Bounded sweep cap on Mines 1-2
MINES_M3_CHECK_TURNS = 240             # Bounded open-area check on Mines 3 before descending to Mines 4
MINES_PRE_SOKO_MIN_XL = 7              # Minimum XL before entering Sokoban 4:4 (unless prayer_failed)
MINES_ENTER_XL = 5                     # Natural D1-D3 ramp target XL before entering Gnomish Mines
MINES_ENTER_CAP_TURNS = 5200           # Hard turn cap on D1-D3 ramp before entering Gnomish Mines
MINES_WAIT_EXCAL_ON_D13 = True         # At XL>=5 on D1-D3, dip any known D1-D3 fountain for Excalibur before descending into Mines
MINES_PF_RESCUE = True                 # On prayer_failed, route to Minetown (food shops + altar sacrifice) instead of bailing immediately
MINES_SKIP_IF_STRONG = False           # Skip Mines if already AC <= MINES_SKIP_AC (and not prayer_failed)
MINES_SKIP_AC = 99                     # AC threshold for MINES_SKIP_IF_STRONG (99 = skip Mines on all non-PF games -> PF-only rescue)
MINES_SKIP_REQUIRE_EXCAL = False       # If True, also require Excalibur to skip Mines
MINES_SEARCH_TURNS_FAST = 900          # Bounded turn cap in FIND_GNOMISH_MINES before giving up to FIND_SOKOBAN
MINES_DEEP_AC_GATE = 99                # If < 99, bail Mines instead of descending to M3-M4 when AC > gate and no Excal

# Nutrition Accounting Fix (7x tighter agent.nutrition(): mean |err| 12.0 -> 1.7, max 1->2 err +212 -> 4)
FOOD_NUTRITION_ACCOUNTING_V1 = True    # Fix post-eat() meal double-crediting, resumed rotten-corpse over-credit, melee -1 drain (uhitm.c), dwarf cram=700 (eat.c:320), tins/potions/vomiting, message-level anchors, faint-measure sync, & 'Continue eating?' -> 'n'

# Early-Sokoban Verified Mechanics Stack (NonBlind-600: s44 408->421 [+2.17pp], ESWR +1.19pp z=+1.96, 0 errors)
EARLY_FAINT_CHEW_RESCUE_V1 = True      # eat.c:newuhs + pray.c:218: post-HP-prayer Fainting rescue at gap>=500 (hurt & adj mobile) / gap>=700 (lethal d<=2 mobile faint without burned Elbereth)
EARLY_WATER_DEMON_FIX_V1 = True        # monmove.c:175 + mhitu.c:msummon: track unleashed/visible water demons & summoned demon princes per floor, never re-dip or lock out dust Elbereth after 2 typos, never throw daggers/darts at water demons, and evacuate infested D:1-D:3 grind floors
EARLY_EXCAL_PICK_SAFE_V1 = True        # fountain.c:dipfountain: allow safe unwielded Excalibur dipping when carrying a digging tool (XL>=7, HP>=80%, hunger<HUNGRY, no hostile within 6), wielding only KNOWN non-cursed pick/spare/bare hands and immediately re-wielding best_wep in finally




# (2026-10-09) flags defined below the JF_CFG block above (all of this night's) were silently not overridable:
# disc52/54/55-57 ran with defaults. Apply the remaining overrides now -- keep this block at the very end.
if _raw:
    for _name, _value in json.loads(_raw).items():
        if _name not in _applied and _name in globals() and not _name.startswith('_'):
            globals()[_name] = _value

