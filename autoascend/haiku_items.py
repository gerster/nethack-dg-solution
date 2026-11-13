"""(2026-10-10) HAIKU_ITEMS: Claude Haiku 5.5 as the item-strategy brain (David: 'the bot is stupid about item strategy,
and a haiku can make it not stupid').

In a calm moment, when the inventory changed (at most every HAIKU_MIN_GAP turns) or HAIKU_MAX_GAP turns passed, the
inventory as the game shows it + status goes to Haiku with the item rules (offline: 83% of real item mistakes fixed,
0 harmful actions on held-out disc142 snapshots, haiku_items.py v2 prompt). Its plan (wear / wield / put_on / read /
quaff / take_off / remove / drop) runs through a safety filter -- nothing unidentified goes on or gets read, nothing
valuable is dropped, no cursed enchant scrolls, no harmful potions -- then the bot's own inventory actions.
Logs: 'HAIKU plan ...' / 'HAIKU did ...' / 'HAIKU refused ...'; usage per call in $JF_LOG_DIR/haiku-<pid>.jsonl.
Key: the Keychain entry anthropic-personal (personal API org, never the claude CLI)."""
import json
import hashlib
import os
import re
import subprocess
import time

import nle.nethack as nh

from . import jf_config
from .item import Item
from .item.enchantment import armor_enchantment_targets

SYSTEM = """You manage the inventory of a NetHack 3.6.7 bot playing a lawful dwarven Valkyrie (intrinsic cold
resistance, stealth). You get the inventory exactly as the game shows it (with inventory letters), plus status. Propose
the item actions to execute at this calm stop, including useful preparation for later danger, following standard expert play: wear better armour, wield the best weapon, read useful
identified scrolls, put on known-good rings/amulets, keep escape and utility items. Avoid needless risk.
Answer with ONE ```json block: {"actions": [{"action": "wear|wield|put_on|read|quaff|drop|remove|take_off|put_in|dip|rub|write",
"letter": "<inventory letter, or x.N for item N inside bag x>", "water": "<holy water letter, dip only>", "bag": "<bag letter, put_in only>", "why": "<short>"}]} -- an empty list if nothing should change.

Rules that matter (NetHack 3.6.7 source):
- A cursed scroll of identify still identifies one item: consider identify (any BUC) when a missing fact about a ring, wand,
  amulet, potion or scroll would change a useful decision ('unlabeled' scrolls are blank paper, not unidentified).
- Enchant armor / enchant weapon: read only if not cursed (cursed lowers the item by 1). Enchant weapon is safe on a
  wielded weapon up to +5; enchant armor needs worn armour, safe up to +3 (+5 for elven pieces).
  Enchant armor targets only the outermost torso layer (cloak else suit else shirt), plus helm,
  gloves, boots or shield. Covered suit/shirt cannot be selected; keep their protective covering on.
- Remove curse: read only when a worn or wielded item is cursed.
- Armour whose curse status is unknown (no 'cursed', 'uncursed' or 'blessed' in its name) is cursed only ~10% of the
  time (mksobj.c): wear it into an empty slot, or to replace a worn piece when it is at least 2 AC better (base AC plus
  shown enchantment). Never swap for 0-1 AC. A worn cursed cloak blocks changing body armour; a worn cursed piece
  can't be replaced. To replace a worn piece, list take_off for the old one first, then wear.
- Read only scrolls that are identified by name (never 'scroll labeled ...').
- Weapons: Excalibur, Mjollnir or a long sword (Valkyrie Expert skill) beat daggers, axes and picks as the main weapon;
  an artifact weapon you already wield is fine.
  A cursed weapon in hand blocks switching: uncurse it first using an available supported method.
  A worn shield blocks wielding a two-handed weapon. Resolve the prerequisite rather than retrying
  an unchanged failed wield; prior failure does not make the same impossible command useful.
- Put on a known amulet of life saving, reflection, ESP or versus poison when no amulet is worn (not a cursed one).
- Known-good rings (free action, slow digestion, poison resistance, protection +N, see invisible) go on when a ring
  hand is free and the ring is not cursed (a cursed ring can't be removed). EXCEPTION: slow digestion and free action
  work fully even when cursed (do_wear.c Ring_on / youprop.h: the property ignores BUC) and are worn permanently anyway
  -- put them on cursed or not. Known cursed poison/fire/shock resistance rings also grant their full resistance:
  consider one in a free hand when useful protection outweighs being unable to remove it. Do not assume an omitted
  intrinsic is absent, duplicate a known resistance, or displace a more useful ring. Resistance does not protect
  carried items from elemental destruction in 3.6.7. Regeneration, hunger, conflict and teleportation rings stay off.
  Other cursed equipment stays off.
- Protection rings of ANY enchantment also add +1 magic cancellation (MC), capped at 3, without stacking.
  Negative protection worsens AC but can still improve MC; do not toggle blindly. Skip nonpositive protection
  when worn armour already provides MC3. Other known nonpositive stat/damage/accuracy rings give no benefit.
- Passive resistances and stealth do not stack into stronger protection in 3.6.7. This Valkyrie already
  starts with cold resistance and stealth: do not equip rings merely to duplicate either.
  Current confirmed_passive_intrinsics includes public observed gains/losses; respect a later loss
  rather than assuming a starting or historical benefit can never disappear. An empty ring hand
  does not make a redundant ring useful or costless: every non-chargeable worn ring/amulet costs
  1 nutrition per 20 game turns, even with slow digestion, and can occupy or curse-lock a slot.
  Likewise do not add a duplicate passive resistance/free action/reflection/slow digestion/see invisible
  already supplied by still-worn known equipment. Removing that source changes the assessment.
  Distinguish real exceptions: intrinsic Fast is weaker than speed boots' Very_fast; timed speed
  can gain duration, extrinsic ESP differs from intrinsic telepathy, and protection rings can add AC.
- Never drop or put on unidentified rings/amulets; keep escape items (teleportation, digging, levitation, unicorn horn).
- Bags: carry spare scrolls, potions and spellbooks inside a bag (protects them from fire, cold and shattering; a bag
  of holding also cuts their weight). Keep out, for instant use: wands, the emergency potions (healing kinds), escape
  scrolls (teleportation) and anything worn or wielded. NEVER put a wand of cancellation, an unidentified wand, or any
  bag/sack into another bag (a bag of holding explodes and destroys everything, pickup.c mbag_explodes).
  'put_in' with "bag": "<letter>" stashes an item; to use something inside a bag, refer to it as x.N.
- Daggers are THROWN (Expert skill, volleys), never the melee weapon (d4 vs a long sword's d8/d12): never wield,
  drop or bag them. Never wield a pick-axe or dwarvish mattock as the weapon (pick-axe skill, mattock is two-handed
  and costs the shield); the bot applies the pick to dig by itself.
- Keep wands, scrolls of teleportation, healing potions, unicorn horn and lizard corpses in the main pack, not in a bag.
- Only these actions exist: wear, wield, put_on, read, quaff, drop, remove, take_off, put_in, dip, rub, write. Do not invent others.
List EVERY action that should be taken now (weapon, each armour slot, scrolls, amulet, rings), not just the first one."""

SELECTIVE_SYSTEM = SYSTEM.replace(
    'List EVERY action that should be taken now (weapon, each armour slot, scrolls, amulet, rings), not just the first one.',
    '''Each intervention interrupts the bot's ongoing exploration plan. Choose at most ONE high-confidence action executable now with a clear survival, preparation or progression benefit. Learning whether the first escape resource has usable charges is preparation worth doing before combat, even at full HP. Do not require the resulting escape or equipment change to happen in this consultation; otherwise return an empty actions list. The candidate menu contains permissive guard-approved actions, not recommendations. Do not copy the menu into your answer. Prioritize an important equipment improvement, a useful identification, removing harmful worn equipment, or relieving actual burden. Do not propose cosmetic tidying, bagging while unburdened merely to organize items, switching equivalent equipment, or placeholders. Explain the concrete benefit of the one selected change.''')


ITEM_STRATEGY = """Item strategy priorities, in order:
1. Prevent a foreseeable death: retain accessible healing, escape wands/scrolls and a lizard corpse.
   Check hunger and food reserves before spending turns on optional changes. Keep all food; do not stash
   food just to tidy an unburdened pack. Food in a bag is a reserve, not immediately usable food.
2. Turn knowledge into usable strength. An unidentified item is an opportunity, not automatically junk.
   Read known identify when it can unlock a decision about rings, amulets, wands or upgrades. Prefer
   identifying an item that could change survival or equipment now over an irrelevant spare.
3. Realize lasting benefits in calm conditions: better AC/MC, useful ring/amulet properties, weapon
   upgrades, safe enchantment and useful known potions. Check the actual worn/wielded target before
   enchantment. Do not remove good equipment without a concrete replacement or curse-removal need.
   Gain ability is a permanent attribute opportunity, not emergency healing: full HP does not waste it.
   Blessed raises all increasable attributes, uncursed tries one, cursed raises none; fixed abilities
   or attribute caps can prevent gains. Unknown BUC is not guaranteed noncursed. Consider blessing
   for more value only when actual holy water is available; do not invent caps or fixed abilities.
   Full healing can convert surplus into max HP: healing overflow gives +8 blessed, +4 uncursed,
   +0 cursed max HP (400 healing); extra healing overflow gives +5/+2/+0. Full HP does not
   erase this benefit. Compare it with retaining emergency healing; do not spend the only
   reserve merely for HP growth. Unknown BUC gives no guaranteed bonus. While polymorphed,
   overflow raises that temporary form's max HP, not the normal body's. Blessing may improve
   value only with actual available holy water; never invent a reserve or need to consume all.
4. Preserve consumable options. Do not drink scarce emergency healing merely because HP is full and
   quaffing is legal. Distinguish a current benefit from hypothetical future usefulness. Keep dangerous
   unidentified consumables for identification; do not experiment blindly.
   Confuse monster is situational melee preparation, not a permanent upgrade. A cursed copy can
   confuse you; do not call unknown-BUC copies harmless. Save it for a concrete tactical purpose.
5. Relieve actual burden or slot pressure by removing low-value redundant gear first. Plain sacks do
   not reduce weight; a bag of holding can. Avoid accumulating spare heavy armour and weapons that
   neither improve equipment nor solve an upcoming need. Do not discard the sole digging tool or
   other unique utility merely because it is not a melee upgrade.
Evaluate the whole inventory, including bag contents, as a resource portfolio. Compare each action
with keeping the item. A guard-approved action is only legal, not necessarily valuable. Use current
public facts; do not invent intrinsics, curse status, charges, terrain or future access to shops/altars.
Every object in actions is a command, even if its why says skip or hold. If you reject a choice,
return an empty actions list; never include that rejected choice as an executable action.
For a guard-approved amulet replacement, use {"action":"put_on","letter":"<new>",
"replace":"<worn old>","why":"<specific benefit>"}. This is one remove-and-put-on operation,
not separate consultations. Compare lost protection with gained protection; do not swap just to tidy.
Wear can remove replaceable worn armor and outer layers automatically, then restore outer layers.
A guard-approved wear action is not proof that unknown-BUC worn armor can be removed.
At burden 0, hypothetical future weight pressure is not a present benefit worth losing AC.
Compare the actual worn armor contribution and global MC; do not alternate armor for cosmetic weight.
Armor ac_contribution is the item's contribution to total AC, not a swap gain. Use
ac_delta_if_worn for the change from the CURRENT worn same-slot item: negative improves,
positive worsens, zero changes nothing. A worn item's swap delta is zero. A -2 enchantment
weakens armor; it does not improve it. Do not describe an occupied body slot as empty.
Public BUC unknown stays unknown even if internal scoring assumes uncursed; a failed removal
can reveal a curse. Never promise to remove a cursed item without an actual curse-removal method.
An occupied noncursed slot is not automatically impossible; require a real improvement to swap.
For an armor replacement, choose wear on the new armor directly. Do not take off the old
armor as a separate consultation: the wear executor handles that prerequisite and layers.
Supported dip format: {"action":"dip","letter":"<target letter>","water":"<holy water letter>","why":"..."}.
Both items must be in the main pack and match the candidate menu. Holy water uncurses a cursed target;
it blesses an uncursed target. A cursed target needs a second dip to become blessed. Prefer freeing
harmful stuck equipment, enabling a known magic lamp, blessing a useful scroll, or preserving a useful bag of holding.
Known gain-ability, extra-healing and full-healing potions with public BUC can also be dipped; compare the concrete
blessing benefit with saving holy water for equipment or a lamp. This is optional, not a command to spend water
on every healing potion. Known unblessed water stacks can also be prepared: one holy water blesses an
uncursed stack, while a cursed stack first becomes uncursed. Compare the actual quantity and reagent cost.
Keep a reserve when no concrete benefit justifies consumption.
For a known blessed magic lamp, supported rub action uses its letter and restores the combat weapon.
Blessed/uncursed/cursed djinni wish chances are 80%/20%/5%. Prepare an uncursed or cursed lamp with
holy water before rubbing; uncurse and bless are separate stages. Rubbing may take several attempts
and can release a non-wishing djinni. An oil lamp is spent for wishes. Never rub an unknown lamp.
The existing bot answers any actual wish prompt; do not invent a wish action or claim a wish occurred.
Marker prerequisites: a known magic marker with sufficient visible ink, known noncursed blank paper,
and a genuinely game-discovered recipe (not merely bot inference). Identify a marker whose charges
are unknown when writing would be useful. Recipe snapshots can be old; the executor refreshes before writing.
Supported format: {"action":"write","letter":"<marker>","paper":"<blank scroll>","recipe":"<known recipe>","why":"..."}.
Only identify, enchant armor, enchant weapon and remove curse are supported; both items stay in the
main pack. Require a concrete useful outcome: identify an important unknown, strengthen safe worn/
wielded equipment, or remove harmful curses. Do not write redundant scrolls merely because ink exists.
Keep ink as a resource for the highest-value current need. No blind unknown-recipe attempts.
Other applying and eating are not implemented actions; do not invent them.
For an identify scroll, choose the item whose identification could change a decision now, rather
than blindly preferring all rings over all wands. Use optional "identify_target":"<main-pack letter>"
on the read action, only from its candidate tuple. The bot prefers that still-matching item if visible
on the identification menu page, then falls back to its normal selection. No invented item types.
When tins are carried, identifying an unknown-BUC tin opener can unlock safe food use.
An opener speeds opening only while wielded; the food executor temporarily wields a known
noncursed carried opener and restores the combat weapon. Do not equip it as a combat upgrade.
Cursed openers weld to the hand. Unknown meat tins stay closed while hallucinating because
their smells are randomized; do not treat a "chicken" smell then as safe meat.
For each chosen action, state its concrete benefit and why doing it now beats retaining the option."""


FOLLOW_UP_RULES = """When the current task is a scroll follow-up, answer with ONE ```json block: {"answer": "..."}.
For charge: give the inventory letter only for a known empty wand, magic marker or bag of tricks
with public (0:0) or wand (0:-1) counts. Identify unknown counts first. Never recharge a previously
recharged wand of wishing; it explodes. This bounded executor rejects all previously recharged
wands, charged targets and rings. Prefer wishing, then useful escape/attack wands or an empty marker. For genocide by name: choose master mind flayer, mind flayer,
disenchanter or green slime; for class: L (liches) or ; (sea monsters). Never genocide h (our dwarven race)
or @ (our role). Follow-up answer format overrides the normal inventory actions format."""



IDENTIFICATION_RULES = """Identification policy:
Knowing an item's type does not reveal that individual item's charges, BUC or enchantment.
Public charge_knowledge records distinguish unknown counts from zero; never invent counts. A known_empty=true flag also carries public failed-zap/empty-memory evidence when exact counts are unknown: no normal shot is available. Do not invent a zero count or recharge history from that flag. known_empty=false means emptiness is not established, not proof of a remaining charge.
Choose identification when its result can change a useful decision: safe equipment, a reliable
escape resource, or a concrete writing plan. Prefer that to identifying redundant spare tools.
A known marker with unknown ink, blank paper and a useful game-discovered recipe can be an
identification priority because learning ink can unlock writing. Require all other prerequisites.
An unconfused cursed identify scroll still identifies one item. Do not spend holy water merely
to uncurse it when one useful identification suffices. Compare blessing with its other uses.
Do not identify already fully known items or consume a scroll just because a target is offered.
Before selecting a target, explicitly check WHAT remains unknown and WHAT decision its result changes.
The inventory's confirmed name or single bot-known type fixes the type. Identification does not reroll
it into a different item. A known amulet versus poison cannot turn out to be reflection or life saving;
identifying it can at most learn missing individual properties such as BUC. A known wand of speed
monster cannot become teleportation; unknown charge count is its identification benefit. Describe
that actual benefit instead of calling every not-fully-identified item an unknown type.
Examples of useful information:
- Known digging or teleportation wand with unknown charges: learn whether a reliable escape charge
  remains; do not claim that knowing the count itself adds charges or makes an illegal escape legal.
- A wand narrowed to cancellation, invisibility or teleportation: resolving TYPE can reveal an escape.
- Known wishing wand: learn charges and recharge count before considering recharging; prior recharge
  is a separate safety constraint. Identification itself neither wishes nor recharges.
- Unknown marker ink plus blank paper: learn whether ink can fund a useful KNOWN recipe. If recipe
  history is missing, say so; do not assume all recipes are available or that writing is already enabled.
- Unknown BUC on a useful accessory: learn whether safely trying or removing it is possible. Compare
  its known property with current gear; do not spend a scroll solely on a redundant spare's BUC.
The structured charge_knowledge.known_type is authoritative for TYPE, even if counts_known is false.
If known_type is speed monster, do not describe that wand as an unknown possible escape type.
Calm consultation is preparation time. A foreseeable escape, recharge or writing decision is a useful
benefit even before combat starts; do not require visible danger or an immediate equipment swap.
When useful escape/wishing counts are unknown, compare learning them now against saving the scroll.
Do not automatically defer every known-type wand to a hypothetical future unknown item: knowing
which carried resource is dependable can prevent spending a lethal turn on an empty escape wand.
This does not mean identifying every duplicate: one confirmed usable escape can make the next
unknown spare less urgent. Explicitly distinguish first usable coverage from redundant coverage.
Rank the actual information gain and near-term use, not item-class stereotypes. Preserve the resource
when the expected information would not change a useful supported action.
Identification comparison at each calm stop:
1. Compare the best supported information action with the best equipment action and with saving the scroll.
   Rejecting an armor swap does NOT finish this comparison: still check useful ID targets before abstaining.
2. For each serious ID target, distinguish the missing fact from facts already printed, then name the
   different next decisions possible after the result. A printed +0 or +1 is known enchantment. Learning
   BUC cannot improve that number. Merely making an inferior spare fully known is not a survival gain.
3. Before calling a wand the first reliable escape, check charge_knowledge and inventory text for EVERY
   carried escape of that type. If one digging wand already shows positive charges, identifying another
   digging wand merely to establish reliable digging coverage is redundant: that coverage already exists.
   For example, a known (0:6) escape is not empty or uncertain because a second wand lacks a count.
   Spend ID on the duplicate only for a concrete additional need such as expected depletion or recharge;
   otherwise compare a useful unknown type/enchantment or save the scroll. With no confirmed charged
   escape, preparing first dependable coverage normally beats ordinary worn armor BUC when no removal
   or beneficial replacement is planned. Unknown accessory TYPE can instead unlock
   a missing defense or reveal harmful worn equipment, so do not always prefer a wand over a ring.
4. Preserve valuable equipped properties. Gray dragon scale mail grants magic resistance; ordinary
   elven/dwarvish mithril-coats do not grant stealth or magic resistance. Elven cloak/boots are different
   items. This Valkyrie already has intrinsic stealth, so elven cloak/boots add no new stealth.
   A magical label is not a defensive gain: do not worsen AC or risk a curse for redundant stealth.
   More armor MC alone does not justify losing magic resistance and substantial AC. Unknown
   enchantment on a genuinely competitive piece is different from BUC on a known inferior +0 spare.
5. A known wishing wand's counts/recharge history can inform safe future recharge and reserve planning;
   identifying it does not create wishes, and the normal bot may already use available wishes. Explain
   that limited planning value instead of spending ID on a clearly inferior backup suit by default.
Conclude with exactly one final JSON block. Do not emit an action you then retract in prose or a second
JSON block. An empty equipment recommendation is not automatically an empty identification recommendation.
Use only candidate identification tuples and public evidence; appearance is not proof of type,
charges or curse status. Return no actions when no concrete benefit justifies the resource."""



CONSULT_BOUNDARY_RULES = """Bot/Haiku consultation contract:
The bot supplies public facts, native legality, blocked prerequisites and observed receipts. You choose
calm item priorities. Emergency combat remains with the bot. Its automatic item skills may already
have used resources; inspect recent_bot_receipts before proposing a redundant preparation.
Explain the plan, not only an immediate command. You may include optional
"preparation": {"target":"<ref>","missing":["type"|"buc"|"charges"|"enchantment"],
"intended_use":"concrete useful next decision", "first_action":<one exact candidate tuple or null>}.
The actions list still contains at most ONE supported first step. A preparation is not an executed
macro. If first_action is null, explain the unavailable prerequisite and do not invent a command.
After identification, inspect the newly observed type/BUC/counts before choosing use; do not promise
a desired random identity. A useful identify target should unlock a concrete possible decision.
Use structured missing facts: a known item's type is fixed even if other properties remain unknown.
A known stealth ring has no charges or enchantment counter and cannot gain additional ring powers.
A marker plan needs public noncursed marker AND paper, enough ink AND an actually known recipe.
A missing recipe cannot be replaced with general NetHack knowledge. Distinguish partial progress
from all prerequisites being met. Identification may reveal insufficient ink; do not guarantee writing.
New inspect_buc action reads the public inventory's known blessed/uncursed/cursed categories at no
native turn cost. It can recover already-known BUC omitted by display options, never genuinely
unknown BUC. It does not identify a type, add ink or bless/uncurse anything. If it reveals useful
knowledge the bot permits ONE fresh consultation before any further action, within the same call cap.
Visible charges/enchantment with no BUC adjective can be the implicit_uncursed display option,
not genuinely unknown BUC (NetHack3.6.7 objnam.c1015-1045). If known ink, paper and a game-known
useful recipe are ready and only omitted BUC blocks writing, first inspect the public categories.
This is preferable to spending an identify scroll or waiting indefinitely for information already
available. The positive category receipt, not a guess from charges, authorizes the next action.
Choose it when missing BUC blocks a useful supported action; do not use it for cosmetic inventory
completion. If native BUC is genuinely unknown, an altar/identify resource is still needed.
Blocked-action reasons distinguish state/access, information/safety and bot policy. Do not relax
those guards yourself. Request only executable first steps from the candidate menu; unsupported
shop/altar routing or unknown-consumable testing remains a deferred plan, not an invented action."""


MONSTER_CONTEXT_RULES = """Monster context and conditional item benefits (NetHack3.6.7):
Native far-look 'interior of <monster>' identifies the monster currently engulfing the hero
(pager.c:448-455). The outward monster list can be empty while engulfed; that is not evidence
of safety. A missing peaceful/tame label does not erase an explicitly observed holding or
engulfing condition. Exact individual HP and sleep remain unknown unless separately observed.
Magical breathing prevents the fog cloud's moisture damage for this non-flaming Valkyrie
(mhitu.c:1909-1921). A known safe amulet of magical breathing can therefore give immediate
protection from that specific attack even near full HP; do not wait for a healing emergency.
This is not general protection from engulfing: it does not stop an air elemental's physical
pummeling or a rope golem's holding/crushing. Match the item property to the observed mechanism.
These facts do not authorize extra runtime consultations or unsupported combat actions;
select only legal useful actions from the supplied menu and re-observe after execution."""


INFORMATION_VALUE_RULES = """
Information-action value check:
An inventory category query only recovers BUC the game already knows. It NEVER discovers genuinely unknown BUC, item type, charges, enchantment or recharge count. Its zero native-turn cost does not make it free: taking over interrupts the bot's current plan.
Do not inspect a wand's BUC to learn its charges or to make death/sleep an escape resource. A known create-monster wand with unknown BUC/charges is not a useful preparation target for this executor. Resolving death versus sleep requires type identification, not a BUC query; neither becomes a self-teleport escape after learning BUC.
Before any information-only action, name the supported next action which becomes executable with the particular fact this operation CAN reveal. Missing BUC on already-worn gear without a worthwhile replacement is not enough. If no such change exists, return empty actions and let exploration continue. Preserve useful identify decisions that can reveal a protective ring or reliable escape charges; those use actual identification, not category inspection.
"""

# NetHack 3.6.7 eat.c:2819-2836, objects.c:537-543; cached wiki Nutrition.
RING_FOOD_RULES = """
RING FOOD COST AND CONCRETE VALUE (NetHack3.6.7 eat.c:2819-2836; objects.c:537-543):
A chargeable ring with nonzero enchantment, including +1/+2 adornment, costs1nutritionper20game turns while worn, just like a non-chargeable ring. A +0 chargeable ring is the exception; not every enchanted ring is food-free. Worn amulets also cost1per20. Slow digestion removes ordinary move drain but not ring/amulet drain; regeneration/conflict may add other costs.
Adornment changes charisma, not AC or direct combat protection. Do not fill an empty ring hand with passive adornment merely because it is uncursed or positively enchanted. A concrete current shop-pricing task may justify temporary charisma use; do not invent a shop task or future removal action. Compare doing nothing and preserving food. Still use genuine nonredundant survival benefits such as slow digestion or free action when their benefit justifies their actual cost; this is not a rule to abstain from all rings.
"""

HUNGER_RULES = """Hunger planning (NetHack 3.6.7; public knowledge only):
Hunger codes: 0 satiated, 1 normal, 2 hungry, 3 weak, 4 fainting, 5 fainted, 6 starved.
Treat Weak/Fainting as a survival problem, even at full HP. Fainting gives monsters free attacks.
The bot now prioritizes a ready supported main-pack meal over a hunger-only prayer at full HP
while awake Weak/Fainting; urgent healing and deadly-condition rescue retain priority. Plan food
coverage before Weak rather than assuming either elapsed prayer time or this fallback guarantees safety.
An eat action is now supported ONLY when its exact tuple is in the candidate menu. It consumes one
main-pack food item in this calm consultation; it is not a navigation, shopping or combat action.
The menu can offer {"action":"eat","letter":"g","units":2} for two full lichens or a supported
small staple stack (slime molds, pancakes, C-rations, K-rations). Default units=1 consumes ONLY ONE
unit, regardless of stack count: eat from two slime molds gives250, not500; units=2 gives500.
A two-unit action rechecks the same stack, normal input and calm conditions after each unit;
it stops if interrupted. It is still one bounded item plan, not a promise to eat later.
Estimate COVERAGE, not only calories: at ordinary drain, a Hungry character has 51..150 nutrition.
One 200-nutrition lichen may run out before a 300-turn next consultation; never claim it necessarily
bridges that window. Two full lichens give 400 nominal nutrition; one full ration gives800. Consider
known burden/other drains and partial/rotten food uncertainty. If a larger appropriate meal is in
hand, prefer enough coverage over a small snack followed by another unsafe hunger-prayer window.
If only a small meal is available, say it is partial relief, not a complete future food plan.
The food facts supply nominal_coverage_at_minimum_reconsultation for eligible full meals.
Use its explicit nutrition range/bands: one lichen at Hungry projects -49..50 after300 ordinary
turns (Fainting..Weak), while two project151..250 (Normal). A negative/Weak projected range is NOT
coverage of the next consultation. Do not turn "200 nutrition" into "300 turns" to save a reserve.
These are nominal base-drain projections, not hidden current nutrition or guaranteed safety:
stressed-or-worse burden adds an extra point every odd turn, rings/amulets and other effects can
add drain, and rotten/partial food can give less. State any unresolved coverage rather than invent it.
Choose between eating, an actually useful preparation, and abstention using the current state.
Do not wait for damage to justify an available meal while Weak with no dependable food rescue.
Prayer is not guaranteed food. Successful prayer assigns randomized rnz(350) cooldown; a gap of
1500 or even 2000 turns is not proof it expired. Negative Luck, anger and alignment can also
prevent success. A failed prayer can leave the god angry; merely waiting does not fix that.
The supplied prayer history is observed bot history, not hidden timeout/Luck knowledge. A public
zero-timeout signal is stronger than elapsed time but does not prove anger/alignment are safe.
Lichen corpses supply 200 nutrition each and do not rot; a name such as #old does not make a lichen
rotten. Lizard corpses give only 40 and also cure stoning: normally retain the last lizard; use only
menu-approved exceptions. The last lizard is a starvation bridge while Weak only if there is no
other ready supported main-pack meal and either the bot has no eligible hunger prayer or its last
prayer failed. Do not wait until unconscious to spend it. Its 40 nominal nutrition buys only brief time;
spending it removes the stoning cure. Keep it when fed/Hungry, when another meal is ready, or when
the normal hunger-prayer route is eligible (eligibility is not a guarantee of success).
Food ration base nutrition is 800. Cram is 600; lembas is 800 before
race effects. Counts are not calories. Partly eaten food has unknown remaining nutrition; displayed
base_nutrition_per_full_unit is a source-based nominal amount, not measured remaining nutrition.
Unknown BUC is not guaranteed uncursed. Ordinary rations can turn rotten; noncursed does not guarantee a fresh meal. Do not invent freshness.
Consultation timing is part of the decision: minimum_reconsultation_gap_turns is a HARD minimum,
and a quiet inventory may wait until maximum_reconsultation_gap_turns. At ordinary base hunger burn,
Hungry spans nutrition 150 down to 51 (about 100 turns), then Weak spans 50 down to 1. Burden and
other drains can shorten this; slow digestion can extend it. Do not assume you can reconsider at Weak.
The bot's tour fallback may hoard food and hunger-pray with lichens still carried. Empty actions do
not commit it to eating later, postpone a prayer, fetch food or create a future consultation. If food
is needed to bridge the next decision window and there is no dependable rescue, use an available
meal now while calm rather than calling Hungry "not urgent" and letting the window pass. Preserve
future reserves by choosing an appropriate meal, not by gambling away all hunger coverage.
Development counterexample: at Hungry with two lichens and prayer gap1944, advice abstained to
save the reserve; 99 turns later the bot prayed while Weak, failed, then ate the lichens. A 300-turn
consultation minimum made "wait until Weak" an unimplemented plan. This is a demonstrated handoff/
planning failure; eating could avoid that immediate prayer gamble, not guarantee eventual survival.
Avoid pointless meals while fed/satiated. When Hungry, weigh useful nutrition now against retaining
an emergency reserve and the likelihood of prolonged travel/grinding. Optional armor/ID tidying
should not displace an urgently useful meal. Bags/floor/shop stock are not food already in hand;
never assume unchecked contents, money, shop access or a route. Eating unidentified tins, globs,
arbitrary corpses, known cursed/unpaid food and opening bags are outside this initial meal contract.
Development example: a full-HP Weak dwarf carried two lichens (400 nominal nutrition), prayed at
gap1674, failed, then ate both lichens and later died fainted. This demonstrates an available meal
before a risky prayer, not a proven rescued prize. Differentiate food shortage, inaccessible food,
unsafe food, poor timing and successful but insufficient eating. Do not claim a meal prevents all
later hunger. In the response explain the immediate benefit and the reserve tradeoff.
"""

def cached_system():
    """Constant for a fixed configuration, shared by planning and scroll follow-ups."""
    text = SELECTIVE_SYSTEM if jf_config.HAIKU_SELECTIVE else SYSTEM
    text += "\n" + ITEM_STRATEGY + "\n" + IDENTIFICATION_RULES + "\n" + MONSTER_CONTEXT_RULES
    text += "\nBurden status codes: 0=unencumbered, 1=burdened, 2=stressed, 3=strained, 4=overtaxed, 5=overloaded."
    text += "\nBracketed bot-known types are inferred from public observations, not hidden engine truth. Public possible types are alternatives, not confirmed properties. Do not assume a narrowed but ambiguous item is safe or that candidates are equally likely. Identifying one appearance reveals its type for other matching appearances, not their individual BUC or charges."
    text += "\nArmour-only MC excludes rings/divine protection. Recent outcomes are history; current facts take precedence."
    if jf_config.HAIKU_HIGH_VALUE_ONLY:
        text += "\nPolicy: keep light and detection scrolls for situational use. Do not drop items unless burdened or fewer than four inventory slots remain. Prioritize equipment and useful identified items."
    if jf_config.HAIKU_ACTION_MENU:
        text += "\nThe candidate menu is not a to-do list. Select only beneficial changes using its exact action/letter/bag tuples. Return empty actions if nothing improves. Never include placeholders or already-completed actions."
    if jf_config.HAIKU_HUNGER_PLANNING:
        text = text.replace('Other applying and eating are not implemented actions; do not invent them.',
                            'Other applying is not implemented. Eating uses only guard-approved eat tuples.')
        text = text.replace('Keep all food; do not stash', 'Do not discard food; eat useful meals when needed, and do not stash')
        text = text.replace('Prioritize an important equipment improvement,', 'Prioritize a timely useful meal or an important equipment improvement,')
        text = text.replace('Only these actions exist: wear,', 'Only these actions exist: eat, wear,')
        text += "\n" + HUNGER_RULES
        if (getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek'
                and getattr(jf_config, 'DEEPSEEK_STRATEGIC', False)
                and getattr(jf_config, 'DEEPSEEK_INTENSIVE', False)):
            text += ("\nActive strategic schedule: hungry/weak transitions and fresh bounded-action feedback "
                     "can consult after one observed turn; inventory/level/XL/stair changes are debounced "
                     f"{jf_config.DEEPSEEK_EVENT_GAP} turns; idle heartbeat {jf_config.DEEPSEEK_IDLE_GAP}. "
                     "After three consecutive action feedback calls, feedback waits for the event debounce. "
                     "Calm guards still apply; DeepSeek consultations have no per-game call cap. No future consultation is guaranteed.")
    return text + "\n" + CONSULT_BOUNDARY_RULES + "\n" + FOLLOW_UP_RULES + INFORMATION_VALUE_RULES + RING_FOOD_RULES


BAD_POTIONS = ('sleeping', 'blindness', 'hallucination', 'confusion', 'sickness', 'booze', 'polymorph', 'acid', 'oil',
               'paralysis', 'amnesia', 'water')   # never quaffed on Haiku's say-so
_KEY = None


def _key():
    global _KEY
    if _KEY is None:
        _KEY = subprocess.run(['security', 'find-generic-password', '-s', 'anthropic-personal', '-w'],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    return _KEY


class HaikuItems:
    def __init__(self, agent):
        self.agent = agent
        self.calls = 0
        self.last_t = -10 ** 9
        self.last_sig = None
        self.client = None
        self._deepseek_history = []
        self._deepseek_bound_state = None
        self._deepseek_bound_snapshot_id = None
        self._strategic_no_action_snapshot = None
        self._advisor_meta = {}
        self._advisor_history_evicted = 0

    # --- when ---------------------------------------------------------------------------------------------------
    def _inv(self):
        """(id, text): top-level items by letter, then each container's contents as '<letter>.<n>' (David: 'we need to
        see full inventory, including bags'); a container never looked inside says so"""
        obs = self.agent.last_observation
        strs = [bytes(r).split(b'\0')[0].decode('latin-1') for r in obs['inv_strs']]
        lets = [chr(int(c)) for c in obs['inv_letters']]
        by_letter = {self.agent.inventory.items.get_letter(i): i for i in self.agent.inventory.items}
        def describe(item, text):
            # Agent knowledge learned from game observations, never a native-memory probe.
            if item is not None and item.is_unambiguous() and item.object.name not in text:
                text += f' [bot-known type: {item.object.name}]'
            elif item is not None and not item.is_unambiguous() and item.category in \
                    (nh.RING_CLASS, nh.AMULET_CLASS, nh.WAND_CLASS, nh.POTION_CLASS):
                names = sorted({obj.name for obj in item.objs})
                if 1 < len(names) <= 6:
                    text += ' [public possible types: ' + ', '.join(names) + ']'
            return text
        out = [(l, describe(by_letter.get(l), s)) for l, s in zip(lets, strs) if s]
        for it in self.agent.inventory.items:
            if not it.is_container():
                continue
            let = self.agent.inventory.items.get_letter(it)
            if it.content is None:
                out.append((f'{let}.?', '(contents not yet seen)'))
                continue
            for n, sub in enumerate(it.content.items, 1):
                out.append((f'{let}.{n}', f'(in {let}) {describe(sub, sub.text)}'))
        return out

    def _candidate_actions(self):
        """Pure proposal inspection: never resolve/move an item or query a stateful pathfinder."""
        items = self.agent.inventory.items
        refs = [(items.get_letter(i), i) for i in items]
        bags = [(items.get_letter(i), i) for i in items if self._stash_bag_safe(i)]
        for letter, bag in bags:
            refs.extend((f'{letter}.{n}', i) for n, i in enumerate(bag.content.items, 1))
        out = []
        for ident, item in refs:
            acts = ['drop']
            if item.is_armor(): acts += ['wear', 'take_off']
            if item.category in (nh.RING_CLASS, nh.AMULET_CLASS): acts += ['put_on', 'remove']
            if item.category == nh.SCROLL_CLASS: acts += ['read']
            if item.category == nh.POTION_CLASS: acts += ['quaff']
            if jf_config.HAIKU_HUNGER_PLANNING and item.category == nh.FOOD_CLASS: acts += ['eat']
            if item.category == nh.WEAPON_CLASS: acts += ['wield']
            if item.category == nh.TOOL_CLASS: acts += ['rub']
            if self._refuse('inspect_buc', item) is None: acts += ['inspect_buc']
            for act in acts:
                if self._refuse(act, item) is None:
                    out.append({'action': act, 'letter': ident})
                    if act == 'eat':
                        from .item.hunger import units_refusal
                        if units_refusal(item, 2) is None:
                            out.append({'action': 'eat', 'letter': ident, 'units': 2})
                    if act == 'read' and item.is_unambiguous() and item.object.name == 'identify':
                        out.extend({'action': act, 'letter': ident, 'identify_target': ref}
                                   for ref, candidate in refs if '.' not in ref and candidate is not item and
                                   candidate.category != nh.COIN_CLASS and
                                   self._needs_identification(candidate))
            if '.' not in ident and self._refuse('put_in', item) is None:
                out.extend({'action': 'put_in', 'letter': ident, 'bag': letter} for letter, _ in bags)
        for ident, target in refs:
            for water_ident, water in refs:
                p = {'action': 'dip', 'letter': ident, 'water': water_ident}
                if self._holy_water_pair(p) is not None:
                    out.append(p)
        for ident, marker in refs:
            for paper_ref, paper in refs:
                for recipe in self.WRITE_COSTS:
                    p = {'action': 'write', 'letter': ident, 'paper': paper_ref, 'recipe': recipe}
                    if self._writing_pair(p) is not None:
                        out.append(p)
        for ident, target in refs:
            for old_ref, old in refs:
                p = {'action': 'put_on', 'letter': ident, 'replace': old_ref}
                if self._amulet_swap_pair(p) is not None:
                    out.append(p)
        priority = {'eat': -1, 'inspect_buc': 5, 'write': 3, 'rub': 3, 'dip': 3, 'wear': 0, 'wield': 1, 'put_on': 2, 'read': 3, 'quaff': 4,
                    'take_off': 5, 'remove': 6, 'put_in': 7, 'drop': 8}
        return sorted(out, key=lambda p: priority[p['action']])[:120]

    def _public_buc(self, item):
        from .item.consultation import public_buc
        items = self.agent.inventory.items
        # Nested public text can establish BUC; main-pack category receipts
        # cannot be transferred into a bag or assigned a fictional native letter.
        ref = items.get_letter(item) if item in items else None
        return public_buc(self.agent, ref, item)

    def _inspect_buc(self, p):
        from .item.knowledge_ui import read_public_buc
        if not self._bound_references_match(p) or not self._calm():
            return False
        item = self._peek(p['letter'])
        self.__dict__.setdefault('_buc_inspections', {})[(p['letter'], self._reference_text(item))] = int(self.agent.blstats.time)
        receipts = []
        for status in ('uncursed', 'blessed', 'cursed'):
            receipts.extend(read_public_buc(self.agent, status, self._peek))
        self.agent._item_buc_receipts = tuple(receipts)
        item = self._peek(p['letter'])
        value = self._public_buc(item) if item is not None and self._bound_references_match(p) else None
        self._reconsult_after_information = value is not None
        self.agent.log(f"HAIKU inspected public BUC {p['letter']}: {value or 'not established'}; no native knowledge invented")
        return value is not None

    def execute_consultation(self, plan):
        from . import deepseek_strategy
        if deepseek_strategy.enabled() and deepseek_strategy.is_strategic_plan(plan):
            response = deepseek_strategy.response_from_plan(plan)
            if response is None:
                self.agent.log('HAIKU strategic handback malformed')
                return 0
            return deepseek_strategy.execute_decision(self.agent, self, response)
        # Information-only operations may leave the native turn unchanged. Consume
        # the new same-turn receipt in ONE fresh bounded decision, never a loop.
        self._reconsult_after_information = False
        total = self.execute(plan)
        if self._reconsult_after_information and self._calls_available() and self._calm():
            self._reconsult_after_information = False
            self.agent.log('HAIKU reconsult after observed public information')
            follow = self.ask()
            total += self.execute(self.executable(follow)) if follow else 0
        self._reconsult_after_information = False
        return total

    def _holy_water_pair(self, p):
        target_ref, water_ref = p.get('letter', ''), p.get('water', '')
        if not isinstance(water_ref, str) or not re.fullmatch(r'[A-Za-z]', water_ref) or \
                not re.fullmatch(r'[A-Za-z]', target_ref) or target_ref == water_ref:
            return None
        target, water = self._peek(target_ref), self._peek(water_ref)
        if target is None or water is None or water.category != nh.POTION_CLASS or \
                not water.is_unambiguous() or water.object.name != 'water' or water.status != Item.BLESSED:
            return None
        if target.shop_status == Item.UNPAID or water.shop_status == Item.UNPAID:
            return None
        if self._public_buc(target) not in ('uncursed', 'cursed') or self._public_buc(water) != 'blessed':
            return None
        items = self.agent.inventory.items
        if getattr(target, 'equipped', False):
            if (target is getattr(items, 'suit', None) and getattr(items, 'cloak', None) is not None) or \
                    (target is getattr(items, 'shirt', None) and any(getattr(items, layer, None) is not None
                     for layer in ('suit', 'cloak'))) or \
                    (target.category == nh.RING_CLASS and getattr(items, 'gloves', None) is not None):
                return None
        if self._refuse('dip', target) is not None:
            return None
        return target, water

    def _dip_holy_water(self, p):
        if not self._bound_references_match(p):
            return False
        from nle.nethack import actions as A
        pair = self._holy_water_pair(p)
        if pair is None:
            return False
        target, water = pair
        if self._reference_text(water) != p.get('_expected_water_text'):
            return False
        old_status, water_count = target.status, water.count
        with self.agent.atom_operation():
            self.agent.step(A.Command.DIP)
            if 'What do you want to dip?' not in self.agent.single_message:
                self.agent.step(A.Command.ESC)
                return False
            self.agent.type_text(p['letter'])
            # Reject terrain offers; only the explicitly named holy water is used.
            if 'Dip ' in self.agent.single_message and 'into the ' in self.agent.single_message:
                self.agent.type_text('n')
            message = self.agent.single_message
            if not ('What do you want to dip ' in message and ' into?' in message):
                self.agent.step(A.Command.ESC)
                return False
            self.agent.type_text(p['water'])
        self.agent.inventory.items.update(force=True)
        target, water = self._peek(p['letter']), self._peek(p['water'])
        expected = Item.UNCURSED if old_status == Item.CURSED else Item.BLESSED
        return target is not None and target.status == expected and \
            (water is None or water.count < water_count)

    def _rub_lamp(self, item):
        from nle.nethack import actions as A
        items = self.agent.inventory.items
        main = items.main_hand
        main_letter = items.get_letter(main) if main is not None else None
        main_text = self._reference_text(main) if main is not None else None
        from .item.references import ItemReference
        main_ref = ItemReference.capture(main_letter, main) if main is not None else None
        letter = items.get_letter(item)
        original_text = self._reference_text(item)
        try:
            with self.agent.atom_operation():
                self.agent.step(A.Command.RUB)
                if 'What do you want to rub?' not in self.agent.single_message:
                    self.agent.step(A.Command.ESC)
                    return False
                self.agent.type_text(letter)
        finally:
            items.update(force=True)
            if main_letter is not None:
                old = main_ref.resolve(self._peek)
                if old is not None and items.main_hand is not old:
                    self.agent.inventory.wield(old)
                    self.agent.log('HAIKU rub restored combat weapon')
        current = self._peek(letter)
        restored = main_ref is not None and main_ref.matches(items.main_hand)
        # Publicly inferred magic lamps can still be displayed simply as "lamp".
        # Unchanged display text is never evidence of a djinni release.
        # NetHack 3.6.7 apply.c:1484-1499 transforms to oil before the release.
        converted = current is not None and ((current.is_unambiguous() and current.object.name == 'oil lamp') or
                    ('magic lamp' in original_text and
                     self._reference_text(current) == original_text.replace('magic lamp', 'lamp', 1)))
        return restored and converted

    WRITE_COSTS = {'identify': 14, 'enchant armor': 16, 'enchant weapon': 16, 'remove curse': 16}

    @staticmethod
    def _charging_refusal(item):
        if item is None or not item.is_unambiguous():
            return 'charging needs a known type'
        state = re.search(r'\((\d+):(-?\d+)\)', item.text or '')
        if state is None:
            return 'charging needs public recharge and charge counts'
        recharges, charges = map(int, state.groups())
        if item.category == nh.WAND_CLASS:
            if recharges != 0:
                return 'bounded charging refuses previously recharged wands'
            if charges > 0:
                return 'use remaining wand charges before charging'
            return None
        if item.category == nh.TOOL_CLASS and item.object.name in ('magic marker', 'bag of tricks'):
            if recharges != 0 or charges != 0:
                return 'bounded tool charging needs empty never-recharged marker or bag of tricks'
            return None
        return 'unsupported bounded charging target'

    def _charging_targets(self):
        return [{'ref': self.agent.inventory.items.get_letter(i), 'type': i.object.name, 'text': i.text}
                for i in self.agent.inventory.items if self._charging_refusal(i) is None]

    def _armor_replace_pair(self, p):
        refs = (p.get('letter'), p.get('replace'))
        if p.get('action') != 'wear' or not all(isinstance(r, str) and re.fullmatch('[A-Za-z]', r) for r in refs) or refs[0] == refs[1]:
            return None
        target, old = (self._peek(r) for r in refs)
        if target is None or old is None or not target.is_armor() or not old.is_armor() or \
                target.equipped or not old.equipped or old.status == Item.CURSED:
            return None
        if target.objs[0].sub != old.objs[0].sub or self._refuse('wear', target) is not None:
            return None
        return target, old

    def _amulet_swap_pair(self, p):
        refs = (p.get('letter'), p.get('replace'))
        if p.get('action') != 'put_on' or not all(isinstance(r, str) and re.fullmatch('[A-Za-z]', r) for r in refs) or refs[0] == refs[1]:
            return None
        target, old = (self._peek(r) for r in refs)
        if target is None or old is None or any(i.category != nh.AMULET_CLASS or not i.is_unambiguous()
                or i.status not in (Item.UNCURSED, Item.BLESSED)
                or getattr(i, 'shop_status', None) in (Item.UNPAID, Item.FOR_SALE)
                or not re.search(r'\b(?:uncursed|blessed)\b', i.text or '') for i in (target, old)):
            return None
        if target.equipped or not old.equipped or target.object.name.casefold() not in (
                'amulet of reflection', 'amulet of life saving', 'amulet of esp', 'amulet versus poison'):
            return None
        if self._refuse('remove', old) is not None or self._refuse('put_on', target, (old,)) is not None:
            return None
        return target, old

    def _amulet_command(self, cmd, ref, prompt):
        from nle.nethack import actions as A
        a = self.agent
        accepted = False
        with a.atom_operation():
            a.step(cmd)
            if prompt in a.single_message:
                a.type_text(ref)
                accepted = True
            elif cmd == A.Command.REMOVE and 'You were wearing' in a.single_message:
                # NetHack automatically removes the sole accessory (do_wear.c).
                accepted = True
            else:
                a.step(A.Command.ESC)
        a.inventory.items.update(force=True)
        return accepted

    def amulet_recovery_ready(self):
        pending = getattr(self, '_amulet_restore', None)
        if pending is None:
            return False
        old = pending.resolve(self._peek)
        worn = [i for i in self.agent.inventory.items if i.category == nh.AMULET_CLASS and i.equipped]
        if worn:
            # REMOVE may have been interrupted before inventory refresh. Do not
            # erase recovery merely because the old public snapshot still says worn.
            if any(i is not old for i in worn):
                self._amulet_restore = None
            return False
        if old is None:
            self._amulet_restore = None
            return False
        return self._calm() and self._refuse('put_on', old) is None

    def recover_amulet(self):
        from nle.nethack import actions as A
        if not self.amulet_recovery_ready():
            return False
        binding = self._amulet_restore
        ref = binding.address
        self._amulet_restore_attempts = getattr(self, '_amulet_restore_attempts', 0) + 1
        if self._amulet_restore_attempts > 3:
            self._amulet_restore = None
            self.agent.log('HAIKU amulet restoration stopped after three failed attempts')
            return False
        self._amulet_command(A.Command.PUTON, ref, 'What do you want to put on?')
        old = binding.resolve(self._peek)
        restored = old is not None and old.equipped
        if restored:
            self._amulet_restore = None
            self.agent.log('HAIKU restored interrupted amulet replacement')
        return restored

    def _swap_amulet(self, p):
        if not self._bound_references_match(p):
            return False
        from nle.nethack import actions as A
        pair = self._amulet_swap_pair(p)
        if pair is None or self._reference_text(pair[1]) != p.get('_expected_replace_text') or \
                self._reference_text(pair[0]) != p.get('_expected_item_text'):
            return False
        # Record before REMOVE: emergency callbacks can interrupt its return.
        from .item.references import ItemReference
        self._amulet_restore = ItemReference.capture(p['replace'], pair[1])
        self._amulet_restore_attempts = 0
        try:
            if not self._amulet_command(A.Command.REMOVE, p['replace'], 'What do you want to remove?'):
                return False
            old, target = self._peek(p['replace']), self._peek(p['letter'])
            if old is None or old.equipped or target is None or not self._calm():
                return False
            if not self._bound_references_match(p) or self._reference_text(target) != p.get('_expected_item_text'):
                return False
            self._amulet_command(A.Command.PUTON, p['letter'], 'What do you want to put on?')
            target = self._peek(p['letter'])
            success = target is not None and target.equipped
            if success:
                self._amulet_restore = None
            return success
        finally:
            # Keep pending state through emergencies; scheduler retries without an API call.
            self.recover_amulet()

    @staticmethod
    def _needs_identification(item, *, public_buc_known=False):
        """Public useful unknowns, not native object flags (objnam.c:1344-1374)."""
        if item.category == nh.COIN_CLASS:
            return False
        if not item.is_unambiguous():
            return True
        if not public_buc_known and not re.search(r'\b(?:cursed|uncursed|blessed)\b', item.text or ''):
            return True
        name = item.object.name
        if name not in (item.text or ''):
            return True  # Bot-inferred type is not native discovery by name.
        if item.category == nh.WAND_CLASS or (item.category == nh.TOOL_CLASS and name == 'magic marker'):
            return Item.parse_charge_counts(item.uses) is None
        if item.category in (nh.ARMOR_CLASS, nh.WEAPON_CLASS) or (item.category == nh.RING_CLASS and name in
                ('protection', 'gain strength', 'gain constitution', 'adornment', 'increase accuracy', 'increase damage')):
            return item.modifier is None
        return False

    def _identify_target_useful(self, p):
        """Claimed transaction only: resolve an implicit BUC gap before consumption.

        objnam.c:1015-1045 omits uncursed on known charged objects; public category
        knowledge is separate from charges/type/full identification (:1344-1380).
        Initially query only charged wands with no other useful unknown. Other
        categories retain their conservative eligibility until separately supported.
        """
        target_ref = p.get('identify_target')
        target = self._peek(target_ref)
        if target is None or not self._bound_references_match(p):
            return False
        if not self._needs_identification(target):
            return False
        if (target.category != nh.WAND_CLASS or
                self._needs_identification(target, public_buc_known=True)):
            return True
        if not self._calm():
            return False
        from .item.knowledge_ui import read_public_buc
        receipts = read_public_buc(self.agent, 'uncursed', self._peek)
        # Menu observation refreshes Item instances. Never transfer the receipt or
        # the approved scroll/target binding across changed state or addresses.
        if not self._bound_references_match(p) or not self._calm():
            return False
        target = self._peek(target_ref)
        if target is None:
            return False
        known = any(r.item.address == target_ref and
                    r.value(self._peek, int(self.agent.blstats.time)) == 'uncursed'
                    for r in receipts)
        if not self._needs_identification(target, public_buc_known=known):
            self.agent.log(f'HAIKU public BUC {target_ref}: target already useful-known; retaining identify')
            return False
        return True

    def _writing_pair(self, p):
        marker_ref, paper_ref, recipe = p.get('letter', ''), p.get('paper', ''), p.get('recipe', '')
        if not all(isinstance(ref, str) and re.fullmatch(r'[A-Za-z]', ref) for ref in (marker_ref, paper_ref)) or marker_ref == paper_ref:
            return None
        if not isinstance(recipe, str) or recipe not in self.WRITE_COSTS:
            return None
        marker, paper = self._peek(marker_ref), self._peek(paper_ref)
        if marker is None or paper is None or self._refuse('write', marker) is not None:
            return None
        if (paper.category != nh.SCROLL_CLASS or not paper.is_unambiguous() or paper.object.name != 'blank paper'
                or paper.status not in (Item.UNCURSED, Item.BLESSED) or paper.shop_status == Item.UNPAID
                or marker.shop_status == Item.UNPAID):
            return None
        if self._public_buc(marker) not in ('uncursed', 'blessed') or self._public_buc(paper) not in ('uncursed', 'blessed'):
            return None
        ink = Item.parse_charge_counts(marker.uses)
        # write.c:229-262: unknown ink can succeed; too-dry leaves paper
        # intact, partial ink can consume it. Only the preparation advisor
        # accepts this explicitly described uncertainty; legacy stays strict.
        if ink is None:
            from .item.consultation import known_empty
            if not getattr(self, 'ALLOW_UNKNOWN_INK', False) or known_empty(self.agent, marker):
                return None
        elif ink[1] < self.WRITE_COSTS[recipe]:
            return None
        recipes = getattr(self.agent.inventory.item_manager, 'game_discovered_scrolls', None)
        return (marker, paper) if recipes is not None and recipe in recipes else None

    def _write_scroll(self, p):
        self._last_write_outcome = None
        if not self._bound_references_match(p):
            return False
        from nle.nethack import actions as A
        # Refresh actual discoveries, never turn inferred identification into recipe permission.
        self.agent.inventory.item_manager.update_object_glyph_mapping()
        if not self._bound_references_match(p) or not self._calm():
            return False
        pair = self._writing_pair(p)
        if pair is None:
            return False
        marker, paper = pair
        if (self._reference_text(marker) != p.get('_expected_item_text') or
                self._reference_text(paper) != p.get('_expected_paper_text')):
            return False
        before_counts = Item.parse_charge_counts(marker.uses)
        before_ink = before_counts[1] if before_counts is not None else None
        before_paper = paper.count
        before_scrolls = sum(i.count for i in self.agent.inventory.items if i.category == nh.SCROLL_CLASS
                             and i.is_unambiguous() and i.object.name == p['recipe'])
        def keys():
            if 'What do you want to use or apply?' not in self.agent.single_message:
                yield A.Command.ESC
                return
            yield p['letter']
            if 'What do you want to write on?' not in self.agent.single_message:
                yield A.Command.ESC
                return
            yield p['paper']
            if 'What type of scroll do you want to write?' not in self.agent.single_message:
                yield A.Command.ESC
                return
            yield from p['recipe'] + '\r'
        with self.agent.atom_operation():
            self.agent.step(A.Command.APPLY, keys())
        writing_message = self.agent.message or ''
        self.agent.inventory.items.update(force=True)
        current = self._peek(p['letter'])
        after_scrolls = sum(i.count for i in self.agent.inventory.items if i.category == nh.SCROLL_CLASS
                            and i.is_unambiguous() and i.object.name == p['recipe'])
        after_ink = Item.parse_charge_counts(current.uses) if current is not None else None
        verified = after_scrolls > before_scrolls
        # Output appearance/type and paper can merge/reletter; scroll gain is
        # authority for successful writing, not an invented ink delta.
        self._last_write_outcome = {'recipe': p['recipe'],
            'ink_before': before_ink, 'ink_after': after_ink[1] if after_ink is not None else None,
            'paper_count_before': before_paper, 'verified_scroll_gain': after_scrolls - before_scrolls,
            'failure_reason': 'too_dry' if 'too dry to write' in writing_message else ('ran_dry' if 'marker dries out' in writing_message else None),
            'message_tail': writing_message[-240:],
            'verified_inventory_result': verified,
            'limits': 'Unknown ink remains unknown; a failed attempt is not proof the marker started empty.'}
        return verified

    def _armor_mc_range(self):
        worn = [i for i in self.agent.inventory.items if i.is_armor() and i.equipped]
        lower = max((min(getattr(o, 'can', 0) for o in i.objs) for i in worn), default=0)
        upper = max((max(getattr(o, 'can', 0) for o in i.objs) for i in worn), default=0)
        return lower, upper

    @staticmethod
    def _armor_ac_with_public_erosion(item):
        # Shared source-correct score; do not add erosion a second time.
        return item.get_ac()

    def _known_passive_intrinsics(self):
        from .character import Character
        character = getattr(self.agent, 'character', None)
        getter = getattr(character, 'known_passive_intrinsics', None)
        if callable(getter):
            return getter()
        return {'cold resistance', 'stealth'} if getattr(character, 'role', None) == Character.VALKYRIE else set()

    def _accessory_redundancy_refusal(self, item, freeing_accessories=()):
        """Reject a pure passive duplicate using public, still-active sources only."""
        from . import objects as O
        from .character import Character
        if not item.is_unambiguous():
            return None
        power = getattr(item.object, 'power', 0)
        if jf_config.ITEM_ID_ACCESSORY_CAPABILITY_CONTEXT and power == O.TELEPAT:
            from .equipment_capabilities import telepathy_transition
            transition = telepathy_transition(self.agent, item, freeing_accessories)
            if not item.equipped and transition['all_candidate_capabilities_already_confirmed']:
                return 'redundant sensing capabilities already supplied by known worn equipment'
            return None
        # youprop.h:25-66: resistances are ORs, not additive tiers. Exclude FAST,
        # TELEPAT and PROTECTION: speed tiers, extrinsic ESP and AC can add value.
        passive = {getattr(O, name) for name in (
            'FIRE_RES', 'COLD_RES', 'SLEEP_RES', 'DISINT_RES', 'SHOCK_RES',
            'POISON_RES', 'ACID_RES', 'STONE_RES', 'ANTIMAGIC', 'REFLECTING',
            'FREE_ACTION', 'SLOW_DIGESTION', 'STEALTH', 'SEE_INVIS')}
        if power not in passive:
            return None
        intrinsic_names = {O.FIRE_RES: 'fire resistance', O.COLD_RES: 'cold resistance',
                           O.SLEEP_RES: 'sleep resistance', O.DISINT_RES: 'disintegration resistance',
                           O.SHOCK_RES: 'shock resistance', O.POISON_RES: 'poison resistance',
                           O.STEALTH: 'stealth', O.SEE_INVIS: 'see invisible'}
        if intrinsic_names.get(power) in self._known_passive_intrinsics():
            return 'redundant passive property already intrinsic; accessory adds hunger'
        for other in self.agent.inventory.items:
            if other is item or any(other is freed for freed in freeing_accessories):
                continue
            if other.equipped and other.is_unambiguous() and getattr(other.object, 'power', 0) == power:
                return 'redundant passive property already supplied by worn equipment; accessory adds hunger'
        return None

    def _armor_has_new_property(self, item, worn):
        """Conservative public benefit check; unknown properties remain Haiku choices."""
        from . import objects as O
        from .character import Character
        obj = item.object
        if not getattr(obj, 'mgc', 0) or obj.name == worn.object.name:
            return False
        power = getattr(obj, 'power', 0)
        # attrib.c:80-83: 3.6.7 Valkyries have intrinsic stealth from XL1.
        # objects.c:448-455: an elven cloak's magical benefit is STEALTH.
        if power == O.STEALTH and 'stealth' in self._known_passive_intrinsics():
            return False
        if power and any(i is not worn and getattr(i, 'equipped', False)
                         and i.is_unambiguous() and getattr(i.object, 'power', 0) == power
                         for i in getattr(getattr(self.agent, 'inventory', None), 'items', [])):
            return False
        return True

    def _uncertain_armor_swap_refusal(self, item, worn):
        from . import equipment_policy
        if equipment_policy.enabled():
            return equipment_policy.assess(self.agent, item, worn)['refusal']
        if worn is None or not item.is_unambiguous() or not worn.is_unambiguous():
            return None
        # Armor with no new property must not trade AC for hypothetical burden relief.
        burden = getattr(getattr(self.agent, 'blstats', None), 'carrying_capacity', None)
        if burden == 0 and item.modifier is not None and worn.modifier is not None and \
                not self._armor_has_new_property(item, worn) and \
                self._armor_ac_with_public_erosion(item) > self._armor_ac_with_public_erosion(worn) and \
                getattr(item.object, 'can', 0) <= self._armor_mc_range()[1]:
            return 'unburdened armor swap loses AC without a new MC/property benefit'
        uncertain = item.modifier is None or not re.search(r'\b(?:uncursed|blessed)\b', item.text or '')
        if not uncertain:
            return None
        # Distinct magical properties remain strategic choices for Haiku.
        if self._armor_has_new_property(item, worn):
            return None
        if min(getattr(o, 'can', 0) for o in item.objs) > self._armor_mc_range()[1]:
            return None
        if worn.modifier is None:
            return 'uncertain armour swap needs known current enchantment'
        gain = self._armor_ac_with_public_erosion(worn) - self._armor_ac_with_public_erosion(item)
        if gain < 2:
            return 'uncertain armour swap lacks 2 AC or a new MC/property benefit'
        return None

    def _resolve(self, ident):
        """an inventory letter or '<bag letter>.<n>' -> Item (bag contents come out of the bag first)"""
        a = self.agent
        top, _, n = ident.partition('.')
        item = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == top), None)
        if item is None or not n:
            return item
        # Match the proposal menu at the irreversible container-access boundary.
        # pickup.c:2105-2122,2565-2573: cursed magical bags can lose contents on opening.
        if not self._stash_bag_safe(item) or not n.isdigit() or not (1 <= int(n) <= len(item.content.items)):
            return None
        sub = item.content.items[int(n) - 1]
        moved = a.inventory.move_to_inventory(sub)
        from .item.references import ItemReference
        letter = a.inventory.items.get_letter(moved)
        # move_to_inventory owns native stack merging and returns the resulting stack.
        # Bind THAT stack before refreshing; never trust a reused letter afterward.
        extracted = ItemReference.capture(letter, moved)
        a.inventory.items.update(force=True)
        return extracted.resolve(self._peek)

    def _peek(self, ident):
        """Resolve a current public reference without extracting or refreshing anything."""
        top, dot, index = ident.partition('.')
        item = next((i for i in self.agent.inventory.items
                     if self.agent.inventory.items.get_letter(i) == top), None)
        if not dot:
            return item
        if item is None or not item.is_container() or item.content is None or item.content.locked or \
                not index.isdigit() or not (1 <= int(index) <= len(item.content.items)):
            return None
        return item.content.items[int(index) - 1]

    @staticmethod
    def _reference_text(item):
        from .item.references import reference_text
        return reference_text(item)

    def _bind_plan_references(self, plan):
        from .item.references import ItemReference
        bindings = {}
        for key in ('letter', 'replace', '_armor_replace_ref', 'water', 'paper', 'bag', 'identify_target'):
            address = plan.get(key)
            if address is None:
                continue
            item = self._peek(address)
            if item is None:
                return False
            bindings[key] = ItemReference.capture(address, item)
        address = plan.get('letter', '')
        if '.' in address:
            source = address.partition('.')[0]
            bindings['_source'] = ItemReference.capture(source, self._peek(source))
        plan['_item_references'] = bindings
        return True

    def _bound_references_match(self, plan):
        return all((binding.address == (plan.get('letter', '').partition('.')[0]
                       if key == '_source' else plan.get(key))) and
                   binding.resolve(self._peek) is not None
                   for key, binding in plan.get('_item_references', {}).items())

    def _strategic_context(self):
        from .situation import assess_inventory_situation
        from . import objects as O
        from .item_id_hero_context import context as hero_context, attribute_history
        from .item_id_armor_context import known_physical_properties
        a = self.agent
        accessible, stored, unchecked, armor = [], [], [], []
        gear_properties = []
        charge_knowledge = []
        from .item.consultation import known_empty
        worn_armor = [i for i in a.inventory.items
                      if i.category == nh.ARMOR_CLASS and i.equipped]
        properties = {O.ANTIMAGIC: 'magic resistance', O.REFLECTING: 'reflection',
                      O.FREE_ACTION: 'free action', O.SLOW_DIGESTION: 'slow digestion',
                      O.POISON_RES: 'poison resistance', O.FIRE_RES: 'fire resistance'}
        for item in a.inventory.items:
            letter = a.inventory.items.get_letter(item)
            if item.category == nh.WAND_CLASS or (item.is_unambiguous() and item.object.name == 'magic marker'):
                counts = Item.parse_charge_counts(item.uses)
                charge_knowledge.append({'ref': letter,
                                         'known_type': item.object.name if item.is_unambiguous() else None,
                                         'possible_types': sorted({o.name for o in item.objs}) if not item.is_unambiguous() else [],
                                         'known_empty': known_empty(a, item),
                                         'counts_known': counts is not None,
                                         'recharges': counts[0] if counts is not None else None,
                                         'charges': counts[1] if counts is not None else None})
            if getattr(item, 'equipped', False) and item.is_unambiguous():
                property_name = properties.get(getattr(item.object, 'power', None))
                if property_name is not None:
                    gear_properties.append({'ref': letter, 'type': item.object.name, 'property': property_name})
                gear_properties.extend({'ref': letter, 'type': item.object.name, 'property': name}
                                       for name in known_physical_properties(item.object))
            if item.category == nh.FOOD_CLASS:
                accessible.append({'ref': letter, 'text': item.text, 'count': item.count})
            if item.category == nh.ARMOR_CLASS and item.is_unambiguous():
                # do_wear.c:2113-2127 subtracts each worn ARM_BONUS;
                # hack.h:489-491 includes enchantment and capped erosion.
                current = next((i for i in worn_armor if i.is_unambiguous()
                                and i.object.sub == item.object.sub), None)
                unknown_replacement = any(not i.is_unambiguous() and
                                          any(o.sub == item.object.sub for o in i.objs)
                                          for i in worn_armor)
                contribution = int(self._armor_ac_with_public_erosion(item))
                replaced = int(self._armor_ac_with_public_erosion(current)) if current is not None else 0
                armor.append({'ref': letter, 'type': item.object.name, 'worn': bool(item.equipped),
                              'slot': int(item.object.sub), 'enchantment': item.modifier,
                              'public_buc': (re.search(r'\b(blessed|uncursed|cursed)\b', item.text or '').group(1)
                                             if re.search(r'\b(blessed|uncursed|cursed)\b', item.text or '') else 'unknown'),
                              'ac_contribution': contribution,
                              'replaces_ref': a.inventory.items.get_letter(current) if current is not None else None,
                              'ac_delta_if_worn': None if unknown_replacement else contribution - replaced,
                              'replacement_unknown': unknown_replacement,
                              'ac_estimate_assumes_plus_zero': item.modifier is None or (current is not None and current.modifier is None),
                              'armor_mc': int(getattr(item.object, 'can', 0))})
            if item.is_container():
                if item.content is None or item.content.locked:
                    unchecked.append(letter)
                else:
                    stored.extend({'ref': f'{letter}.{n}', 'text': sub.text, 'count': sub.count}
                                  for n, sub in enumerate(item.content.items, 1) if sub.category == nh.FOOD_CLASS)
        tracked = [name for name in ('telepathic', 'teleportitis', 'teleport_control')
                   if getattr(a.character, name, False)]
        goal = getattr(getattr(a.global_logic, 'milestone', None), 'name', 'unknown')
        manager = a.inventory.item_manager
        recipes = getattr(manager, 'game_discovered_scrolls', None)
        hunger = {}
        if jf_config.HAIKU_HUNGER_PLANNING:
            from .item.hunger import knowledge
            hunger['hunger_planning'] = knowledge(a)
        return {**hunger, 'current_bot_objective': goal,
                'pending_owned_floor_recovery': a.inventory.floor_recovery.public_pending(),
                'pending_tool_equipment_restoration': a.inventory.tool_equipment.public_pending(),
                'inventory_situation_assessment': assess_inventory_situation(a),
                'floor_recovery_limits': 'Public obligations from deliberately dropped inventory. Python resumes when safe; expected counts and descriptions do not prove physical identity or present accessibility.',
                'public_hero_status': hero_context(a),
                'public_attribute_history': attribute_history(a),
                'hero_status_limits': 'Current player-visible NLE blstats only, not base/max attributes, hidden stat caps, exact nutrition or prayer timeout. Strength fields retain the documented NLE 3..25 and 3..125 scales; do not treat the latter as ordinary strength or a percentile alone. Current attributes can include equipment/form effects.',
                'game_discovered_scroll_recipes': sorted(recipes) if recipes is not None else None,
                'recipe_observation_step': getattr(manager, 'discovery_observed_step', None), 'confirmed_message_tracked_properties': tracked,
                'food_accessible': accessible, 'food_in_checked_bags': stored,
                'public_armor_comparisons': armor,
                'public_skill_levels': dict(getattr(a.character, 'public_skill_observations', {})),
                'skill_limits': 'Cached player-visible #enhance rows only. Omitted skills are unknown, not Restricted. These are proficiency levels, not computed hit/damage or permission to switch weapons.',
                'charge_knowledge': charge_knowledge,
                'confirmed_passive_intrinsics': sorted(self._known_passive_intrinsics()),
                'redundant_passive_accessories': [dict(ref=a.inventory.items.get_letter(i), reason=why)
                    for i in a.inventory.items if i.category in (nh.RING_CLASS, nh.AMULET_CLASS)
                    and not i.equipped
                    and (why := self._accessory_redundancy_refusal(i)) is not None],
                'passive_intrinsic_limits': 'Public starting role plus observed gain/loss messages only; omitted is unknown, not absent. Current loss overrides starting role. No hidden engine state.',
                'known_worn_gear_properties': gear_properties,
                'gear_property_limits': 'Only selected properties of known equipped item types are listed. Omitted intrinsics, artifact effects and unlisted gear properties are unknown, not absent. Magic resistance, reflection and armor MC are different defenses.',
                'armor_comparison_limits': 'AC contribution is per item; AC delta is the change after replacing current same-slot armor, lower is better. Both include public erosion. Unknown enchantment is estimated as +0, not guaranteed. Armor MC uses the maximum worn value, not a sum; properties and BUC still require separate assessment.',
                'unchecked_or_locked_bags': unchecked,
                'limits': 'Omitted properties are unknown, not absent. Food counts are not nutrition; corpses may be unsafe.'}

    def _sig(self):
        """non-food inventory plus small public type constraints, without stack counts"""
        out = []
        for i in self.agent.inventory.items:
            if i.category in (nh.COIN_CLASS, nh.FOOD_CLASS):
                continue
            text = re.sub(r'^\d+ ', '', i.text or '')
            names = sorted({obj.name for obj in i.objs})
            if i.is_unambiguous() or 1 < len(names) <= 6:
                text += '|public-types=' + ','.join(names)
            out.append(text)
        if jf_config.HAIKU_HUNGER_PLANNING:
            out.append('hunger-phase=' + str(int(self.agent.blstats.hunger_state)))
            out.extend('food=' + i.text for i in self.agent.inventory.items if i.category == nh.FOOD_CLASS)
        return tuple(sorted(out))

    def _calls_available(self):
        # DeepSeek strategy usage is explicitly uncapped by the user.
        return (getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek'
                or getattr(self, 'calls', 0) < jf_config.HAIKU_MAX_CALLS)

    def due(self):
        a, bl = self.agent, self.agent.blstats
        if not jf_config.HAIKU_ITEMS or not self._calls_available() or a.last_observation is None:
            return False
        if not self._calm():
            return False
        from . import deepseek_strategy
        if deepseek_strategy.enabled() and jf_config.DEEPSEEK_INTENSIVE:
            return deepseek_strategy.intensive_due(self)
        sig = self._sig()
        gap = bl.time - self.last_t
        return (sig != self.last_sig and gap >= jf_config.HAIKU_MIN_GAP) or gap >= jf_config.HAIKU_MAX_GAP

    def _calm(self, *, native_identify_request=None):
        """Read-only safety state, independent of consultation timing and call caps."""
        a, bl = self.agent, self.agent.blstats
        from .soko_resource_preparation import owns_discretionary_inventory
        if native_identify_request is None and owns_discretionary_inventory(a):
            return False
        items = a.inventory.items
        if getattr(items, '_refreshing', False) or not getattr(items, '_inventory_valid', True):
            return False
        if a.last_observation is None:
            return False
        input_pending = any(a._observation['misc'])
        if native_identify_request is not None:
            # invent.c:2292-2312: an already-open identify PICK_ANY menu is
            # the sole allowed input boundary; it grants no item-use authority.
            from .native_identify import TITLE
            r = native_identify_request
            state = getattr(a, '_native_identify', None) or {}
            rows = r.get('menu_rows', [])
            if state.get('session') == r.get('session'):
                rows = rows + [row for page in state.get('advice_pages', {}).values() for row in page]
            if (not getattr(a.env, 'native_interface_enabled', False)
                    or a.env.native_request() != r or r.get('kind') != 'menu'
                    or not any(TITLE.search(row['text']) for row in rows)
                    or any(a._observation['misc'][:2])):
                return False
            input_pending = False
        if jf_config.HAIKU_HUNGER_PLANNING and (int(bl.hunger_state) >= 5 or input_pending):
            return False
        # (2026-10-11) never in Sokoban: a Haiku turn mid-puzzle resets the solver's plan (disc149: Sokoban top 40 -> 30)
        from .soko_inventory import active as soko_inventory_active
        if a.current_level().dungeon_number == 4 and not soko_inventory_active(a):
            return False
        # Eligibility must not call get_visible_monsters(): it invokes bfs(), which
        # writes shared routing caches even when this strategy never claims a turn.
        hostile = a.monster_tracker.monster_mask & ~a.monster_tracker.peaceful_monster_mask
        if a.character.prop.polymorph or a.character.prop.blind or hostile.any() or \
                bl.hitpoints < 0.5 * bl.max_hitpoints:
            return False
        cond = int(a.last_observation['blstats'][nh.NLE_BL_CONDITION])
        if cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU):
            return False
        return True

    # --- ask ----------------------------------------------------------------------------------------------------
    def ask(self):
        provider = getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic')
        if provider not in ('anthropic', 'deepseek'):
            self.agent.log(f'HAIKU refused: unsupported item advisor provider {provider!r}')
            return None
        if not self._calls_available():
            self.agent.log('HAIKU refused: call cap reached')
            return None
        from . import deepseek_strategy
        strategic = deepseek_strategy.enabled()
        if provider == 'anthropic':
            import anthropic
        a, bl = self.agent, self.agent.blstats
        inv = self._inv()
        self._preparation = None
        self._preparation_refused = None
        self._advisor_meta = {}
        self._advisor_history_evicted = 0
        self._deepseek_bound_state = None
        self._deepseek_bound_snapshot_id = None
        self._strategic_no_action_snapshot = None
        self._strategic_packet = None
        self._strategic_item_candidates = []
        self._strategic_decision = None
        self._strategic_snapshot_id = None
        pre_state = None
        if provider == 'deepseek':
            from .item.consultation import observation_state
            pre_state = observation_state(a)
            if not self._calm() or not pre_state.get('available') or \
                    not pre_state.get('normal_input') or pre_state.get('parsed_inventory_disagreements'):
                a.log('HAIKU DeepSeek planning refused: unbound or noncalm public state')
                return None
        if self.calls == 0:
            a.log('HAIKU item strategy doctrine v3: calm preparation counts; compare ID information gain and existing escape coverage')
        if strategic and jf_config.DEEPSEEK_INTENSIVE:
            deepseek_strategy.mark_consultation(self)
        self.last_sig, self.last_t = self._sig(), bl.time
        self.calls += 1
        lvl = a.current_level()
        prompt = (f"Dlvl {bl.depth} (dungeon {lvl.dungeon_number}), XL {bl.experience_level}, HP {bl.hitpoints}/"
                  f"{bl.max_hitpoints}, AC {bl.armor_class}, hunger state {bl.hunger_state}, gold {bl.gold}, turn {bl.time}.\n"
                  f"Burden status {bl.carrying_capacity}; free inventory slots {a.inventory.items.free_slots()}.\n"
                  "Inventory:\n" + '\n'.join(f'{l} - {s}' for l, s in inv))
        context = self._strategic_context()
        prompt += '\nPublic strategic context: ' + json.dumps(context)
        if context['redundant_passive_accessories']:
            a.log('HAIKU redundant accessories withheld: ' + json.dumps(context['redundant_passive_accessories']))
        prompt += f'\nArmour-only MC range from known/possible worn types: {self._armor_mc_range()}.'
        if self.__dict__.get('_outcomes'):
            prompt += '\nRecent item outcomes (history; current facts take precedence): ' + json.dumps(self._outcomes[-4:])
        if jf_config.HAIKU_ACTION_MENU:
            candidates = []
            before = a.rng.get_state() if jf_config.HAIKU_DRY else None
            candidates = self._candidate_actions()
            nested = sum(len(b.content.items) for b in a.inventory.items
                         if self._stash_bag_safe(b))
            if nested:
                eligible = sum('.' in p.get('letter', '') for p in candidates)
                a.log(f'HAIKU MENU checked nested references: {nested}; eligible actions {eligible}')
            if before is not None:
                after = a.rng.get_state()
                self._menu_rng_unchanged = (before[0] == after[0] and
                    before[1].tobytes() == after[1].tobytes() and before[2:] == after[2:])
                a.log(f'HAIKU candidate bot RNG unchanged: {self._menu_rng_unchanged}')
            prompt += '\nGuard-approved candidate actions: ' + json.dumps(candidates)
        from .item.consultation import boundary
        prompt += '\nItem consultation boundary: ' + json.dumps(boundary(self, candidates if jf_config.HAIKU_ACTION_MENU else []))
        if provider == 'deepseek':
            prompt += '\nNewest public observation_state (authoritative; supersedes older history): ' + json.dumps(pre_state)
            try:
                from .public_snapshot import environment_snapshot, snapshot_prompt
                prompt += snapshot_prompt(environment_snapshot(a))
            except Exception as error:  # noqa: BLE001
                a.log(f'HAIKU DeepSeek public snapshot unavailable: {type(error).__name__}')
        strategic_candidates = []
        if strategic:
            if jf_config.HAIKU_ACTION_MENU:
                strategic_candidates = candidates
            else:
                before = a.rng.get_state()
                strategic_candidates = self._candidate_actions()
                after = a.rng.get_state()
                self._menu_rng_unchanged = (before[0] == after[0] and
                    before[1].tobytes() == after[1].tobytes() and before[2:] == after[2:])
                a.log(f'HAIKU strategic candidate bot RNG unchanged: {self._menu_rng_unchanged}')
            strategic_packet = deepseek_strategy.build_packet(
                a, self, item_candidates=strategic_candidates)
            if not strategic_packet.get('available'):
                a.log(f'HAIKU DeepSeek strategic packet unavailable: '
                      f'{strategic_packet.get("reason") or "unknown"}')
                self._record_decision(prompt, None, None)
                return None
            self._strategic_packet = strategic_packet
            self._strategic_item_candidates = strategic_candidates
        self._system_text = cached_system()
        if strategic:
            from . import deepseek_compact
            prompt, self._strategic_choices = deepseek_compact.request(strategic_packet)
            self._system_text = deepseek_compact.system()
        if self.client is None:
            if provider == 'anthropic':
                self.client = anthropic.Anthropic(api_key=_key(), timeout=30.0, max_retries=2)
            else:
                try:
                    from .deepseek_advisor import DeepSeekClient
                    if getattr(jf_config, 'GEMINI_CACHED_CORE', False):
                        from .gemini_advisor import GeminiClient
                        self.client = GeminiClient()
                    else:
                        self.client = DeepSeekClient()
                except Exception as error:  # noqa: BLE001
                    a.log(f'HAIKU DeepSeek config refused: {type(error).__name__}')
                    return None
        messages = [{'role': 'user', 'content': prompt}]
        history = []
        if provider == 'deepseek':
            self._deepseek_history = []
        t0 = time.time()
        request_start = None
        request_bound = None
        if provider == 'deepseek':
            request_start = time.monotonic()
            request_bound = getattr(self.client, 'timeout',
                                    getattr(jf_config, 'DEEPSEEK_TIMEOUT', 0.0))
            a._advisor_request_deadline = request_start + request_bound
        try:
            r = self.client.messages.create(
                **self._request_options(3000),
                system=[{'type': 'text', 'text': self._system_text, 'cache_control': {'type': 'ephemeral'}}],
                messages=messages)
        except Exception as e:  # noqa: BLE001
            self._advisor_meta = getattr(e, 'metadata', None) or {'status': type(e).__name__}
            self._record_decision(prompt, None, None)
            a.log(f'HAIKU call failed: {type(e).__name__}: {str(e)[:120]}')
            return None
        finally:
            if provider == 'deepseek':
                finished = time.monotonic()
                try:
                    bound = float(request_bound)
                    if not (0.0 < bound < float('inf')):
                        bound = float(getattr(jf_config, 'DEEPSEEK_TIMEOUT', 0.0))
                    elapsed = max(0.0, finished - request_start)
                    contribution = min(elapsed, bound + 0.5) if bound > 0.0 else 0.0
                    previous = float(getattr(a, '_advisor_wait_seconds', 0.0))
                    if not (0.0 <= previous < float('inf')):
                        previous = 0.0
                    a._advisor_wait_seconds = previous + contribution
                except (TypeError, ValueError):
                    pass
                finally:
                    a._advisor_request_deadline = None
                    a._advisor_request_finished = finished
        if provider == 'deepseek':
            self._advisor_meta = getattr(r, 'metadata', None) or {}
        self._log_usage(r, t0)
        text = ''.join(b.text for b in r.content if b.type == 'text')
        if provider == 'deepseek' and observation_state(a) != pre_state:
            self._advisor_meta = dict(self._advisor_meta, status='binding_refused')
            self._record_decision(prompt, None, text)
            a.log('HAIKU DeepSeek plan refused: public observation changed during request')
            return None
        if strategic:
            try:
                response = deepseek_compact.decode(text, self._strategic_packet, self._strategic_choices)
            except Exception:  # noqa: BLE001
                self._record_decision(prompt, None, text)
                a.log(f'HAIKU unparsed strategic: {text[-200:]!r}')
                return None
            check = deepseek_strategy.validate_decision(
                a, self._strategic_packet, response,
                self._strategic_item_candidates, haiku=self)
            if not check['ok']:
                self._advisor_meta = dict(self._advisor_meta, strategic_refusal=check['reason'])
                self._record_decision(prompt, None, text)
                a.log(f'HAIKU DeepSeek strategic refused: {check["reason"]}')
                return None
            self._strategic_decision = response['decision']
            self._strategic_snapshot_id = response['snapshot_id']
            self._deepseek_bound_state = pre_state
            self._deepseek_bound_snapshot_id = response['snapshot_id']
            self._deepseek_history = []  # Do not retain full turns for the next request.
            plan = [{'action': 'strategic',
                     '_strategy_decision': response['decision'],
                     '_strategy_snapshot_id': response['snapshot_id']}]
            self._record_decision(prompt, plan, text)
            selected = response['decision'].get('target_id') or response['decision'].get('item_action') or ''
            a.log(f'HAIKU strategic ({time.time() - t0:.1f}s): '
                  f'{response["decision"].get("action")} {selected} '
                  f'({str(response["decision"].get("food_training_hypothesis", ""))[:80]})')
            return plan
        try:
            decoded = self._decode_action_response(text)
            plan = decoded.get('actions', [])
            if not isinstance(plan, list) or any(not isinstance(p, dict) for p in plan):
                raise ValueError('actions must be a list of objects')
        except Exception:  # noqa: BLE001
            self._record_decision(prompt, None, text)
            a.log(f'HAIKU unparsed: {text[-200:]!r}')
            return None
        self._preparation, self._preparation_refused = self._validate_preparation(decoded.get('preparation'), plan, candidates if jf_config.HAIKU_ACTION_MENU else [])
        if provider == 'deepseek':
            self._deepseek_bound_state = pre_state
            self._deepseek_history = []  # Do not retain full turns for the next request.
        self._record_decision(prompt, plan, text)
        a.log(f'HAIKU plan ({time.time() - t0:.1f}s): ' +
              '; '.join(f"{p.get('action')} {p.get('letter')} ({str(p.get('why', ''))[:60]})" for p in plan))
        return plan

    def _validate_preparation(self, preparation, actions, candidates):
        if preparation is None:
            return None, None
        from .item.consultation import facts
        if not isinstance(preparation, dict):
            return None, 'preparation must be an object'
        target = preparation.get('target')
        known = next((f for f in facts(self.agent) if f['ref'] == target), None)
        missing = preparation.get('missing')
        if known is None or not isinstance(missing, list) or not missing or any(m not in known['missing'] for m in missing):
            return None, 'requested fact is not a current public unknown'
        if not isinstance(preparation.get('intended_use'), str) or not preparation['intended_use'].strip():
            return None, 'preparation needs a concrete intended use'
        first = preparation.get('first_action')
        if first is not None:
            if not isinstance(first, dict):
                return None, 'invalid first action'
            clean = lambda a: {k:v for k,v in a.items() if k != 'why'}
            if clean(first) not in candidates or not actions or clean(actions[0]) != clean(first):
                return None, 'first action must match the chosen candidate tuple'
        elif actions:
            return None, 'deferred plan must not execute an unrelated first action'
        return preparation, None

    @staticmethod
    def _decode_json_response(text):
        # A final correction supersedes earlier proposed actions. Never fall back
        # to an earlier executable block when the final block is malformed.
        blocks = re.findall(r'```json\s*(.*?)```', text, re.S)
        if blocks:
            payload = blocks[-1]
        else:
            match = re.search(r'(\{.*\})', text, re.S)
            if match is None:
                raise ValueError('missing action JSON')
            payload = match.group(1)
        decoded = json.loads(payload)
        if not isinstance(decoded, dict):
            raise ValueError('final response must be an object')
        return decoded

    @staticmethod
    def _decode_action_response(text):
        decoded = HaikuItems._decode_json_response(text)
        if 'actions' not in decoded:
            raise ValueError('missing actions in final response')
        return decoded

    @staticmethod
    def _request_options(max_tokens):
        provider = getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic')
        if provider == 'deepseek':
            model = getattr(jf_config, 'DEEPSEEK_MODEL', None)
            reasoning = getattr(jf_config, 'DEEPSEEK_REASONING', None)
            deepseek_tokens = getattr(jf_config, 'DEEPSEEK_MAX_TOKENS', None)
            if not isinstance(model, str) or not model:
                raise ValueError('unsupported DeepSeek model')
            if reasoning not in ('none', 'low', 'medium', 'high', 'xhigh', 'max'):
                raise ValueError(f'unsupported DeepSeek reasoning: {reasoning!r}')
            if not isinstance(deepseek_tokens, int) or isinstance(deepseek_tokens, bool) or deepseek_tokens <= 0:
                raise ValueError('invalid DeepSeek max tokens')
            return {'model': model, 'max_tokens': deepseek_tokens,
                    'reasoning': {'effort': reasoning}}
        if provider != 'anthropic':
            raise ValueError(f'unsupported item advisor provider: {provider!r}')
        effort = jf_config.HAIKU_EFFORT
        if effort not in ('low', 'medium', 'high', 'xhigh', 'max'):
            raise ValueError(f'unsupported Haiku effort: {effort!r}')
        if jf_config.HAIKU_NO_THINKING and effort in ('xhigh', 'max'):
            raise ValueError('Haiku xhigh/max effort requires adaptive thinking')
        options = {'model': jf_config.HAIKU_MODEL, 'max_tokens': max_tokens,
                   'output_config': {'effort': effort}}
        if jf_config.HAIKU_NO_THINKING:
            options['thinking'] = {'type': 'disabled'}
        return options

    def record_interruption(self, error):
        action = getattr(self, '_interrupted_action', None)
        if action is None:
            return
        outcome = dict(action, t=int(getattr(self.agent.blstats, 'time', 0)),
                       interrupted=type(error).__name__, stage=getattr(self, '_execution_stage', 'unknown'),
                       verified_equipment_result=None, verified_inventory_result=None,
                       message=(getattr(self, '_native_action_message', None) or '')[:240])
        self._outcomes = (getattr(self, '_outcomes', []) + [outcome])[-4:]
        self.agent.log('HAIKU interrupted outcome retained; result unverified')

    def _record_decision(self, prompt, plan, response):
        """Public game-view evidence for offline decision audit; never API credentials or engine memory."""
        try:
            path = os.path.join(os.environ.get('JF_LOG_DIR', '.'), f'item-decisions-{os.getpid()}.jsonl')
            with open(path, 'a') as f:
                strategic_packet = self.__dict__.get('_strategic_packet') or {}
                base = {'schema': 1, 't': int(self.agent.blstats.time), 'call': self.calls,
                        'system_sha256': hashlib.sha256(self.__dict__.get('_system_text', SYSTEM).encode()).hexdigest(),
                        'menu_rng_unchanged': self.__dict__.get('_menu_rng_unchanged'),
                        'prompt': prompt, 'actions': plan, 'response': response,
                        'preparation': self.__dict__.get('_preparation'),
                        'preparation_refused': self.__dict__.get('_preparation_refused'),
                        'strategic_decision': self.__dict__.get('_strategic_decision'),
                        'strategic_snapshot_id': self.__dict__.get('_strategic_snapshot_id'),
                        'strategic_metadata': {
                            'packet_available': strategic_packet.get('available'),
                            'packet_reason': strategic_packet.get('reason'),
                            'packet_snapshot_id': strategic_packet.get('snapshot_id'),
                            'bound_snapshot_id': self.__dict__.get('_deepseek_bound_snapshot_id'),
                            'no_action_recorded_snapshot': self.__dict__.get('_strategic_no_action_snapshot'),
                            'decision': self.__dict__.get('_strategic_decision'),
                        }}
                if getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek':
                    meta = getattr(self, '_advisor_meta', {}) or {}
                    record = dict(base,
                                  provider=meta.get('provider') or 'UNKNOWN',
                                  model=meta.get('model') or 'UNKNOWN',
                                  effort=meta.get('effort') or jf_config.DEEPSEEK_REASONING,
                                  thinking=jf_config.DEEPSEEK_REASONING,
                                  effective_call_limit=None,
                                  response_id=meta.get('id') or 'UNKNOWN',
                                  stop_reason=meta.get('stop_reason') or 'UNKNOWN',
                                  transport_status=meta.get('status') or 'UNKNOWN',
                                  raw_usage=meta.get('raw_usage') or {},
                                  advisor_metadata=meta,
                                  timeout=meta.get('timeout'),
                                  history_evicted=getattr(self, '_advisor_history_evicted', 0))
                else:
                    record = dict(base, model=jf_config.HAIKU_MODEL,
                                  effort=jf_config.HAIKU_EFFORT,
                                  thinking='disabled' if jf_config.HAIKU_NO_THINKING else 'adaptive')
                from .item.consultation import observation_state
                record['native_public_state'] = observation_state(self.agent)
                if jf_config.HAIKU_ENV_SNAPSHOT:
                    try:
                        from .public_snapshot import environment_snapshot
                        record['environment_snapshot'] = environment_snapshot(self.agent)
                    except Exception as error:
                        record['environment_snapshot_error'] = type(error).__name__
                f.write(json.dumps(record) + '\n')
        except OSError:
            self.agent.log('HAIKU decision log unavailable')

    def _log_usage(self, r, t0, kind='plan'):
        a = self.agent
        u = getattr(r, 'usage', None)
        if getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek':
            meta = getattr(self, '_advisor_meta', {}) or {}
            record = {'t': int(a.blstats.time), 'kind': kind, 'secs': round(time.time() - t0, 2),
                      'provider': meta.get('provider') or getattr(r, 'provider', 'UNKNOWN'),
                      'model': meta.get('model') or getattr(r, 'model', 'UNKNOWN'),
                      'effort': meta.get('effort') or jf_config.DEEPSEEK_REASONING,
                      'thinking': jf_config.DEEPSEEK_REASONING,
                      'stop_reason': getattr(r, 'stop_reason', None) or meta.get('stop_reason') or 'UNKNOWN',
                      'response_id': meta.get('id') or getattr(r, 'id', 'UNKNOWN'),
                      'in': getattr(u, 'input_tokens', None),
                      'out': getattr(u, 'output_tokens', None),
                      'cache_read': getattr(u, 'cache_read_input_tokens', None),
                      'cache_write': getattr(u, 'cache_creation_input_tokens', None),
                      'raw_usage': meta.get('raw_usage') or {},
                      'advisor_metadata': meta,
                      'timeout': meta.get('timeout')}
        else:
            record = {'t': int(a.blstats.time), 'kind': kind, 'secs': round(time.time() - t0, 2), 'in': u.input_tokens,
                      'effort': jf_config.HAIKU_EFFORT,
                      'thinking': 'disabled' if jf_config.HAIKU_NO_THINKING else 'adaptive',
                      'stop_reason': getattr(r, 'stop_reason', None),
                      'out': u.output_tokens, 'cache_read': u.cache_read_input_tokens or 0,
                      'cache_write': u.cache_creation_input_tokens or 0}
        try:
            with open(os.path.join(os.environ.get('JF_LOG_DIR', '.'), f'haiku-{os.getpid()}.jsonl'), 'a') as f:
                f.write(json.dumps(record) + '\n')
        except OSError:
            pass

    # --- do -----------------------------------------------------------------------------------------------------
    def _refuse(self, act, item, freeing_accessories=()):
        """None if the action is allowed, else the reason (the offline harm rules + the bot's hard safety rules)"""
        from . import item_values as IV
        if act not in ('wear', 'wield', 'put_on', 'read', 'quaff', 'drop', 'remove', 'take_off', 'put_in', 'dip', 'rub', 'write', 'inspect_buc', 'eat'):
            return f'unsupported action {act!r}'     # disc147: Haiku invented zap / eat
        if act == 'eat':
            if not jf_config.HAIKU_HUNGER_PLANNING:
                return 'hunger planning disabled'
            if not self._calm():
                return 'meal requires calm public observations and normal control'
            if any(self.agent._observation['misc']):
                return 'meal requires normal native input'
            from .item.hunger import meal_refusal
            return meal_refusal(self.agent, item)
        if act == 'inspect_buc':
            items = self.agent.inventory.items
            if item not in items:
                return 'public BUC inspection requires a useful main-pack item'
            ref = items.get_letter(item)
            if ref is None or item.category not in (nh.RING_CLASS, nh.AMULET_CLASS, nh.WAND_CLASS, nh.ARMOR_CLASS, nh.TOOL_CLASS):
                return 'public BUC inspection requires a useful main-pack item'
            # invent.c:2944-2980 only sorts existing bknown flags; it cannot
            # reveal wand charges/type, and no supported wand action needs this
            # BUC query. Keep the diagnostic reader/identify preflight backend.
            if item.category == nh.WAND_CLASS:
                return 'wand BUC inspection reveals no charges/type and unlocks no supported action'
            if self._public_buc(item) is not None:
                return 'BUC already publicly known'
            if item.category == nh.TOOL_CLASS and not (item.is_unambiguous() and item.object.name == 'magic marker'):
                return 'tool has no supported BUC-dependent preparation'
            last = self.__dict__.get('_buc_inspections', {}).get((ref, self._reference_text(item)), -10**9)
            if int(getattr(self.agent.blstats, 'time', 0)) - last < 1000:
                return 'same public BUC inspection recently made'
            return None
        if act == 'write':
            if not item.is_unambiguous() or item.object.name != 'magic marker' or item.status not in (Item.UNCURSED, Item.BLESSED):
                return 'write requires known noncursed marker'
            if self._public_buc(item) not in ('uncursed', 'blessed'):
                return 'write requires public noncursed marker BUC'
            if self.agent.blstats.hunger_state >= 3:
                return 'writing deferred while weak or worse'
            return None
        if act == 'rub':
            if (not item.is_unambiguous() or item.object.name != 'magic lamp' or item.status != Item.BLESSED):
                return 'rub only known blessed magic lamp'
            main = self.agent.inventory.items.main_hand
            if main is None or main.category != nh.WEAPON_CLASS:
                return 'rub requires a combat weapon to restore'
            if main.status == Item.CURSED:
                return 'welded weapon prevents rubbing lamp'
            return None
        if act == 'dip':
            if item.status not in (Item.CURSED, Item.UNCURSED) or not item.is_unambiguous():
                return 'dip target requires known type and BUC'
            # potion.c:915-934,999-1013,1230-1261: blessing improves these
            # known resources. Do not substitute UNKNOWN->UNCURSED scoring
            # for a public BUC observation when promising the next stage.
            if item.category == nh.POTION_CLASS and item.object.name in ('gain ability', 'extra healing', 'full healing', 'water'):
                return None if getattr(item, 'buc_seen', False) else 'potion preparation requires public BUC'
            if item.status == Item.CURSED and item.category in (nh.ARMOR_CLASS, nh.WEAPON_CLASS, nh.TOOL_CLASS, nh.RING_CLASS, nh.AMULET_CLASS):
                return None
            if item.object.name in ('bag of holding', 'magic lamp', 'magic marker') or \
                    (item.category == nh.SCROLL_CLASS and item.object.name in
                     ('identify', 'enchant armor', 'enchant weapon', 'genocide', 'charging', 'remove curse')):
                return None
            return 'no supported holy-water benefit for target'
        if act in ('wear', 'take_off') and not item.is_armor():
            return 'not armour (rings/amulets: put_on/remove)'
        if act in ('put_on', 'remove') and item.category not in (nh.RING_CLASS, nh.AMULET_CLASS):
            return 'not ring/amulet'
        if act == 'put_on':
            worn = [i for i in self.agent.inventory.items if i.equipped and i.category == item.category and
                    all(i is not freed for freed in freeing_accessories)]
            if len(worn) >= (2 if item.category == nh.RING_CLASS else 1):
                return 'accessory slots occupied; remove explicitly first'
        if act in ('put_on', 'remove') and item.category == nh.RING_CLASS:
            logic = getattr(self.agent, 'global_logic', None)
            if act == 'put_on' and logic is not None and getattr(logic, '_ring_access_blocked', lambda i: False)(item):
                return 'ring access already failed with unchanged worn equipment'
            items = self.agent.inventory.items
            gloves = getattr(items, 'gloves', None)
            if gloves is not None and gloves.status == Item.CURSED:
                return 'cursed gloves block ring access'
            main = getattr(items, 'main_hand', None)
            if main is not None and main.status == Item.CURSED:
                both = bool(getattr(main.objs[0], 'bi', False))
                left_full = any(i.equipped and i.category == nh.RING_CLASS and 'left' in i.text and
                                all(i is not freed for freed in freeing_accessories) for i in items)
                if both or (act == 'put_on' and left_full) or \
                        (act == 'remove' and 'right' in item.text):
                    return 'welded weapon blocks required ring hand'
        if act == 'read' and item.category != nh.SCROLL_CLASS:
            return 'not scroll'
        if act == 'quaff' and item.category != nh.POTION_CLASS:
            return 'not potion'
        cursed = item.status == Item.CURSED
        known = item.is_unambiguous()
        name = item.object.name if known else None
        # Strategy experiment, off by default. read.c:1450-1477 provides light/detection,
        # not permanent character improvement. Low-value turns still interrupt current plans.
        if jf_config.HAIKU_HIGH_VALUE_ONLY:
            if act == 'read' and name in ('light', 'gold detection', 'food detection', 'monster detection', 'confuse monster'):
                # detect.c:455-573/display.c:247-270: retained food glyphs
                # feed existing inspection/collection, with no assumed route.
                if not (name == 'food detection' and
                        getattr(self, 'ALLOW_FOOD_DETECTION', False) and
                        jf_config.ITEM_ID_FOOD_DETECTION is True and
                        self._public_buc(item) in ('uncursed', 'blessed')):
                    return 'high-value mode keeps situational scroll'
            if act == 'drop' and self.agent.blstats.carrying_capacity == 0 and \
                    self.agent.inventory.items.free_slots() >= 4:
                return 'high-value mode keeps unburdened inventory'
        if act in ('put_on',) and not known:
            return 'unidentified ring/amulet'
        # Curse prevents removal, not these passive properties. Let the item brain
        # assess the occupied-slot cost; access/known-type checks still apply.
        # NetHack3.6.7 do_wear.c:911-920,2045-2048; worn.c:setworn.
        if act in ('put_on', 'wear', 'wield') and cursed and not (act == 'put_on' and name in
                ('slow digestion', 'free action', 'poison resistance', 'fire resistance', 'shock resistance')):
            return 'cursed'
        if act == 'put_on' and known:
            duplicate = self._accessory_redundancy_refusal(item, freeing_accessories)
            if duplicate is not None:
                return duplicate
        if act == 'put_on' and known and item.modifier is not None and item.modifier <= 0:
            if name in ('gain strength', 'gain constitution', 'adornment', 'increase accuracy', 'increase damage'):
                return 'known nonpositive ring bonus'
            if name == 'protection' and self._armor_mc_range()[0] >= 3:
                return 'nonpositive protection gives no MC gain over MC3 armour'
        if act == 'put_on' and name in ('regeneration', 'hunger', 'conflict', 'teleportation', 'aggravate monster',
                                        'polymorph', 'levitation', 'strangulation', 'restful sleep', 'change',
                                        'amulet of strangulation', 'amulet of restful sleep', 'amulet of change'):
            return f'bad ring/amulet ({name})'
        if act == 'read' and known and name == 'enchant weapon':
            weapon = self.agent.inventory.items.main_hand
            if weapon is None or weapon.modifier is None or weapon.modifier > 5:
                return 'enchant weapon needs a known wielded enchantment <= +5'
        if act == 'read' and known and name == 'identify' and not any(
                i is not item and self._needs_identification(i) for i in self.agent.inventory.items):
            return 'identify has no useful public unknown in the main pack'
        if act == 'read' and known and name == 'enchant armor':
            armor = armor_enchantment_targets(self.agent.inventory.items)
            if not armor or any(i.modifier is None or i.modifier >
                    (5 if i.is_unambiguous() and 'elven' in i.object.name else 3) for i in armor):
                return 'enchant armor has no safely enchanted worn target'
        if act == 'quaff' and cursed and name in ('gain ability', 'gain level'):
            return 'cursed gain potion gives no calm attribute/XP benefit'
        if act == 'read' and (not known or (cursed and name in ('enchant armor', 'enchant weapon'))):
            return 'unidentified or cursed enchant scroll'
        if act == 'read' and name in ('amnesia', 'fire', 'punishment', 'create monster', 'teleportation',
                                      'destroy armor', 'aggravate monster', 'stinking cloud', 'blank paper', 'scare monster'):
            return f'scroll kept for its own logic ({name})'
        # genocide / charging: Haiku answers the follow-up (_follow_up); a cursed (or unknown-BUC) one backfires --
        # reverse genocide surrounds us with the monster, cursed charging drains the wand
        # (the game's own text: item.status turns unknown BUC into UNCURSED -- see global_logic buc_seen)
        if act == 'read' and name in ('charging', 'genocide') and not self._calls_available():
            return 'no call allowance for required scroll follow-up'
        if act == 'read' and name == 'charging' and not any(self._charging_refusal(i) is None for i in self.agent.inventory.items):
            return 'charging has no supported public safe target'
        if act == 'read' and name in ('genocide', 'charging') and not re.search(r'\b(uncursed|blessed)\b', item.text or ''):
            return f'{name} of unknown or cursed BUC'
        if act == 'quaff' and (not known or name in BAD_POTIONS):
            return 'unidentified or harmful potion'
        if act == 'drop' and (IV.value(item) >= 8 or item.category in (nh.COIN_CLASS, nh.FOOD_CLASS) or item.equipped):
            return 'valuable / food / gold / equipped'
        if act in ('take_off', 'remove') and (cursed or not item.equipped):
            return 'cursed or not worn'
        if act == 'wield' and item.is_corpse():
            return 'corpse'
        # (disc149: Haiku wielded daggers 11x, pick-axes 10x, a mattock 5x, some over Excalibur) never a weapon downgrade:
        # daggers/knives/picks/mattocks are not the main weapon, and nothing with lower base damage than the wielded one
        if act == 'wield':
            # Ordinary tools lack weapon fields; WepTool retains bimanual/damage.
            # obj.h:194-196; wield.c:154-157; do_wear.c:1745-1751.
            if not hasattr(item.objs[0], 'sdam'):
                return 'not a combat weapon'
            current_weapon = self.agent.inventory.items.main_hand
            if current_weapon is not None and current_weapon.status == Item.CURSED and current_weapon is not item:
                return 'cursed wielded weapon blocks switching; uncurse first'
            if getattr(item.objs[0], 'bi', False) and getattr(self.agent.inventory.items, 'off_hand', None) is not None:
                return 'worn shield blocks two-handed weapon'
            t = item.text or ''
            if any(k in t for k in ('dagger', 'knife', 'pick-axe', 'mattock')):
                return 'dagger / pick / mattock is not the main weapon'
            mh = self.agent.inventory.items.main_hand
            if mh is not None:
                mt = mh.text or ''
                main_artifact = mt.startswith('the ') or ' named ' in mt
                candidate_artifact = t.startswith('the ') or ' named ' in t
                if main_artifact and not candidate_artifact:
                    return f'downgrade from artifact {mt!r}'
                if 'long sword' in mt and not (candidate_artifact or 'long sword' in t):
                    return f'downgrade from {mt!r}'
                try:
                    # Raw base dice omit artifact bonus and ignore a digging tool's role.
                    main_is_tool = any(k in mt for k in ('pick-axe', 'mattock'))
                    main_is_artifact = mt.startswith('the ') or ' named ' in mt
                    preferred_artifact = any(k in t for k in ('Excalibur', 'Mjollnir')) and not main_is_artifact
                    tool_to_sword = main_is_tool and 'long sword' in t
                    if not (preferred_artifact or tool_to_sword) and item.objs[0].sdam < mh.objs[0].sdam:
                        return 'lower base damage than the wielded weapon'
                except Exception:  # noqa: BLE001
                    pass
        if act in ('wear', 'put_on', 'wield') and item.equipped:
            return 'already worn / wielded'
        # impossible swaps are refused here, before the turn is claimed (disc149: 'slot holds cursed' loops)
        if act in ('wear', 'take_off') and item.is_armor():
            from . import objects as O
            sub = getattr(item.objs[0], 'sub', -1)
            same = next((i for i in self.agent.inventory.items if i.is_armor() and i.equipped and i is not item and
                         getattr(i.objs[0], 'sub', None) == sub), None)
            if act == 'wear' and same is not None and same.status == Item.CURSED:
                return f'slot holds cursed {same.text!r}'
            if act == 'wear':
                risk_reason = self._uncertain_armor_swap_refusal(item, same)
                if risk_reason is not None:
                    return risk_reason
            main = self.agent.inventory.items.main_hand
            if act == 'wear' and sub == O.ARM_SHIELD and main is not None and getattr(main.objs[0], 'bi', False):
                return 'two-handed weapon blocks shield'
            if sub == O.ARM_GLOVES and main is not None and main.status == Item.CURSED:
                return 'welded weapon blocks gloves'
            # do_wear.c:1719-1724,2371-2384: only a welded two-hander
            # blocks suits/shirts. Full hands do not block helmets/cloaks/boots.
            if sub in (O.ARM_SUIT, O.ARM_SHIRT) and main is not None and \
                    main.status == Item.CURSED and getattr(main.objs[0], 'bi', False):
                return 'welded two-handed weapon blocks body armour'
            if sub == O.ARM_SHIRT and self.agent.inventory.items.suit is not None and \
                    self.agent.inventory.items.suit.status == Item.CURSED:
                return 'a cursed suit is worn over it'
            cloak = self.agent.inventory.items.cloak
            if sub in (O.ARM_SUIT, O.ARM_SHIRT) and cloak is not None and cloak is not item and cloak.status == Item.CURSED:
                return 'a cursed cloak is worn over it'
        # escapes and the Valkyrie's missiles must stay in the main pack (the bot's fight code only looks there --
        # disc147 stashed teleportation scrolls and a wand of digging, and dropped / stashed every dagger)
        from .glyph import MON
        lizard = item.is_corpse() and item.monster_id == MON.from_name('lizard') - nh.GLYPH_MON_OFF
        digging_tool = name in ('pick-axe', 'dwarvish mattock')
        if act == 'drop' and digging_tool:
            tools = [i for i in self.agent.inventory.items if i.is_unambiguous() and
                     i.object.name in ('pick-axe', 'dwarvish mattock')]
            if len(tools) <= 1:
                return 'last accessible digging tool retained'
        escape = lizard or digging_tool or name in ('teleportation', 'digging', 'healing', 'extra healing', 'full healing', 'unicorn horn',
                          'lizard corpse', 'scare monster') or (item.category == nh.WAND_CLASS)
        missile = 'dagger' in (item.text or '') or 'knife' in (item.text or '')
        if act == 'put_in' and (escape or missile):
            return 'escape item / wand / dagger stays in the main pack'
        if act == 'drop' and missile:
            return 'daggers are the Valkyrie ranged weapon (Expert skill)'
        if act == 'put_in':
            if item.equipped or item.is_container() or item.category == nh.COIN_CLASS:
                return 'equipped / a container / gold'
            if item.category == nh.WAND_CLASS and (not known or name == 'cancellation'):
                return 'unidentified or cancellation wand (bag of holding explodes, pickup.c mbag_explodes)'
        return None

    @staticmethod
    def _stash_bag_safe(bag):
        if not bag.is_container() or bag.content is None or bag.content.locked:
            return False
        # pickup.c:2105-2122,2565-2573: opening a cursed magical bag
        # can destroy each existing stack. Checked/unlocked is not BUC safety.
        if any(obj.name == 'bag of holding' for obj in bag.objs):
            return bool(re.search(r'\b(?:uncursed|blessed)\b', bag.text or ''))
        return True

    def _checked_bag(self, p):
        letter = str(p.get('bag') or '')[:1]
        bag = next((i for i in self.agent.inventory.items
                    if self.agent.inventory.items.get_letter(i) == letter), None)
        return bag if bag is not None and self._stash_bag_safe(bag) else None

    def executable(self, plan):
        """the plan's actions that would pass the safety filter and resolve to an item, without touching the game
        (bag contents count as resolvable; they are taken out only at execution)"""
        from . import deepseek_strategy
        if deepseek_strategy.enabled() and deepseek_strategy.is_strategic_plan(plan):
            return deepseek_strategy.executable(self, plan)
        a, out = self.agent, []
        freeing_accessories = []
        if not isinstance(plan, list):
            a.log('HAIKU refused malformed plan before takeover')
            return out
        if jf_config.HAIKU_SELECTIVE and len(plan) >= 2 and all(isinstance(p, dict) for p in plan[:2]) and \
                plan[0].get('action') == 'take_off' and plan[1].get('action') == 'wear':
            combined = dict(plan[1], replace=plan[0].get('letter'))
            if self._armor_replace_pair(combined) is None:
                a.log('HAIKU refused incomplete armor replacement pair before takeover')
                return []
            plan = [combined]
        for p in plan[:1 if jf_config.HAIKU_SELECTIVE else 8]:
            if not isinstance(p, dict) or not isinstance(p.get('action'), str) or \
                    not isinstance(p.get('letter'), str) or \
                    ('bag' in p and not isinstance(p['bag'], str)):
                a.log('HAIKU refused malformed action before takeover')
                continue
            reason = p.get('why', '')
            if isinstance(reason, str) and re.search(
                    r'\b(?:choosing no action|recommendation is to skip|better to hold|'
                    r'(?:this|the) (?:action|swap|plan) is rejected|'
                    r'no action (?:is )?taken(?: instead)?|'
                    r'return(?:ing)? (?:an? )?empty (?:actions )?list)\b', reason, re.I):
                a.log('HAIKU refused contradictory abstention before takeover')
                continue
            self._normalize(p)
            if p.get('action') == 'put_in' and self._checked_bag(p) is None:
                a.log('HAIKU refused put_in before takeover: no checked, unlocked bag')
                continue
            act, ident = p.get('action'), str(p.get('letter') or '').strip()[:6]
            if '.' in ident:
                source = self._peek(ident.partition('.')[0])
                if source is None or not self._stash_bag_safe(source):
                    a.log('HAIKU refused extraction before takeover: unsafe source bag')
                    continue
            if act == 'take_off' and isinstance(reason, str) and re.search(
                    r'\b(?:swap(?:ped|ping)?|replace(?:ment|d)?|prerequisite|then\s+wear|make room)\b', reason, re.I):
                a.log('HAIKU refused standalone replacement removal: choose wear on the new armor')
                continue
            replacement = None
            if 'replace' in p and act == 'wear':
                pair = self._armor_replace_pair(p)
                if pair is None:
                    a.log('HAIKU refused armor replacement before takeover: prerequisites')
                    continue
                p['_armor_replace_ref'] = p.pop('replace')
                p['_expected_armor_replace_text'] = self._reference_text(pair[1])
            if 'replace' in p:
                pair = self._amulet_swap_pair(p)
                if pair is None:
                    a.log('HAIKU refused amulet swap before takeover: prerequisites')
                    continue
                replacement = pair[1]
                p['_expected_replace_text'] = self._reference_text(replacement)
            top, _, n = ident.partition('.')
            item = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == top), None)
            if item is None:
                continue
            if n:
                if not item.is_container() or item.content is None or item.content.locked or not n.isdigit() or \
                        not (1 <= int(n) <= len(item.content.items)):
                    continue
                item = item.content.items[int(n) - 1]
            if act == 'write':
                pair = self._writing_pair(p)
                if pair is None:
                    a.log('HAIKU refused writing before takeover: recipe/ink/paper prerequisites')
                    continue
                p['_expected_paper_text'] = self._reference_text(pair[1])
            if act == 'dip':
                pair = self._holy_water_pair(p)
                if pair is None:
                    a.log('HAIKU refused dip before takeover: invalid holy-water pair')
                    continue
                p['_expected_water_text'] = self._reference_text(pair[1])
            if 'identify_target' in p:
                target_ref = p['identify_target']
                if (act != 'read' or not item.is_unambiguous() or item.object.name != 'identify' or
                        not isinstance(target_ref, str) or not re.fullmatch(r'[A-Za-z]', target_ref)):
                    a.log('HAIKU refused invalid identify target before takeover')
                    continue
                target = self._peek(target_ref)
                if target is None or target is item or not self._needs_identification(target):
                    a.log('HAIKU refused identify target before takeover: already publicly known')
                    continue
                p['_expected_identify_text'] = self._reference_text(target)
            why = self._refuse(act, item, freeing_accessories + ([replacement] if replacement is not None else []))
            if why is None and act == 'eat':
                from .item.hunger import units_refusal
                why = units_refusal(item, p.get('units', 1))
            if why is None:
                p['_expected_item_text'] = self._reference_text(item)
                if not self._bind_plan_references(p):
                    a.log('HAIKU refused unresolved compound reference before takeover')
                    continue
                out.append(p)
                if act == 'remove':
                    freeing_accessories.append(item)
            else:
                a.log(f'HAIKU refused {act} {item.text!r}: {why}')
        return out

    def _normalize(self, p):
        """Haiku says 'wear' / 'take_off' for rings and amulets (disc151: 11 ring-finger prompts unanswered) -> put_on / remove"""
        a = self.agent
        top = str(p.get('letter') or '').strip()[:1]
        item = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == top), None)
        ident = str(p.get('letter') or '').strip()
        _, dot, index = ident.partition('.')
        if dot:
            if item is None or not item.is_container() or item.content is None or item.content.locked or \
                    not index.isdigit() or not (1 <= int(index) <= len(item.content.items)):
                return
            item = item.content.items[int(index) - 1]
        if item is not None and item.category in (nh.RING_CLASS, nh.AMULET_CLASS):
            p['action'] = {'wear': 'put_on', 'take_off': 'remove'}.get(p.get('action'), p.get('action'))
        elif item is not None and item.is_armor():
            p['action'] = {'put_on': 'wear', 'remove': 'take_off'}.get(p.get('action'), p.get('action'))

    FOLLOW_UPS = ('What do you want to charge?', 'What monster do you want to genocide?',
                  'What class of monsters do you wish to genocide?')

    def _follow_up(self, A):
        """(David: 'can't you just use Haiku to answer the follow-up prompt?') a scroll's own question -- charging asks
        for an item (read.c:1540 getobj), genocide for a monster or a class (read.c:2047/2211 getlin): Haiku answers it
        from the prompt + inventory; anything unparsable -> ESC (the scroll is still used up, as a human ESC would)"""
        a = self.agent
        for _ in range(2):
            msg = a.single_message or a.message or ''
            q = next((f for f in self.FOLLOW_UPS if f in msg), None)
            if q is None:
                return
            provider = getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic')
            if provider not in ('anthropic', 'deepseek'):
                a.log('HAIKU follow-up refused: unsupported item advisor provider')
                a.step(A.Command.ESC)
                return
            inv = self._inv()
            prompt = (f"The game asks: {msg.strip()!r}\nInventory:\n" + '\n'.join(f'{l} - {x}' for l, x in inv) +
                      f"\nDlvl {a.blstats.depth}, XL {a.blstats.experience_level}.\nTask: scroll follow-up.")
            if q == 'What do you want to charge?':
                targets = self._charging_targets()
                if not targets:
                    a.log('HAIKU follow-up refused: no supported charging target')
                    a.step(A.Command.ESC)
                    return
                prompt += '\nGuard-approved charging targets: ' + json.dumps(targets)
            if not self._calls_available():
                a.log('HAIKU follow-up refused: call cap reached')
                a.step(A.Command.ESC)
                return
            if provider == 'deepseek' and self.client is None:
                try:
                    from .deepseek_advisor import DeepSeekClient
                    if getattr(jf_config, 'GEMINI_CACHED_CORE', False):
                        from .gemini_advisor import GeminiClient
                        self.client = GeminiClient()
                    else:
                        self.client = DeepSeekClient()
                except Exception as error:  # noqa: BLE001
                    a.log(f'HAIKU follow-up refused: DeepSeek config {type(error).__name__}')
                    a.step(A.Command.ESC)
                    return
            self.calls += 1
            t0 = time.time()
            request_start = None
            request_bound = None
            if provider == 'deepseek':
                request_start = time.monotonic()
                request_bound = getattr(self.client, 'timeout',
                                        getattr(jf_config, 'DEEPSEEK_TIMEOUT', 0.0))
                a._advisor_request_deadline = request_start + request_bound
            try:
                r = self.client.messages.create(**self._request_options(2000),
                                                system=[{'type': 'text', 'text': cached_system(),
                                                         'cache_control': {'type': 'ephemeral'}}],
                                                messages=[{'role': 'user', 'content': prompt}])
                if provider == 'deepseek':
                    self._advisor_meta = getattr(r, 'metadata', None) or {}
                self._log_usage(r, t0, 'follow_up')
                text = ''.join(b.text for b in r.content if b.type == 'text')
                ans = self._decode_json_response(text).get('answer')
                if not isinstance(ans, str) or not 1 <= len(ans) <= 40 or any(ord(c) < 32 for c in ans):
                    ans = None
            except Exception as e:  # noqa: BLE001
                if provider == 'deepseek':
                    self._advisor_meta = getattr(e, 'metadata', None) or {'status': type(e).__name__}
                a.log(f'HAIKU follow-up failed: {type(e).__name__}')
                ans = None
            finally:
                if provider == 'deepseek':
                    finished = time.monotonic()
                    try:
                        bound = float(request_bound)
                        if not (0.0 < bound < float('inf')):
                            bound = float(getattr(jf_config, 'DEEPSEEK_TIMEOUT', 0.0))
                        elapsed = max(0.0, finished - request_start)
                        contribution = min(elapsed, bound + 0.5) if bound > 0.0 else 0.0
                        previous = float(getattr(a, '_advisor_wait_seconds', 0.0))
                        if not (0.0 <= previous < float('inf')):
                            previous = 0.0
                        a._advisor_wait_seconds = previous + contribution
                    except (TypeError, ValueError):
                        pass
                    finally:
                        a._advisor_request_deadline = None
                        a._advisor_request_finished = finished
            a.log(f'HAIKU follow-up {msg.strip()[:60]!r} -> {ans!r}')
            if ans and q == 'What do you want to charge?':
                target = self._peek(ans) if re.fullmatch(r'[A-Za-z]', ans) else None
                if self._charging_refusal(target) is not None:
                    a.log('HAIKU follow-up refused: invalid current charging reference')
                    ans = None
            if ans and 'genocide' in q:
                # Fixed dwarven Valkyrie: never trust model text for self-genocide.
                # read.c:2124-2127,2232-2249; only known safe suggested targets.
                safe = ('L', ';') if 'class' in q else (
                    'master mind flayer', 'mind flayer', 'disenchanter', 'green slime')
                if ans not in safe:
                    a.log('HAIKU follow-up refused: unsafe genocide target')
                    ans = None
            if not ans:
                a.step(A.Command.ESC)
                return
            if q == 'What do you want to charge?':
                a.type_text(ans)
            else:
                a.type_text(ans)
                a.step('\r')
        # Never return control with a recognized scroll question still unanswered.
        if any(q in (a.single_message or a.message or '') for q in self.FOLLOW_UPS):
            a.log('HAIKU follow-up refused: question persists after bounded answers')
            a.step(A.Command.ESC)

    def _eat_units(self, item, units):
        """Bounded meal macro. Recheck control and the same stack after each unit."""
        from .item.references import ItemReference
        a = self.agent
        ref = a.inventory.items.get_letter(item)
        source = ItemReference.capture(ref, item)
        count = item.count
        done = 0
        for _ in range(units):
            current = self._peek(ref)
            if not self._calm() or current is None or not source.same_stack_kind(current) or current.count != count-done:
                break
            # Only the initial menu-approved small two-unit macro may continue
            # into normal hunger; 150 + at most800 stays below satiation.
            if done and int(a.blstats.hunger_state) not in (1, 2, 3, 4):
                break
            a.inventory.eat(current)
            a.inventory.items.update(force=True)
            remaining = self._peek(ref)
            lost = count-done-(remaining.count if remaining is not None else 0)
            if lost != 1 or (remaining is not None and not source.same_stack_kind(remaining)):
                break
            done += 1
        return done

    def execute(self, plan):
        from .exceptions import AgentPanic, AgentChangeStrategy
        from nle.nethack import actions as A
        a = self.agent
        did = 0
        if getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek':
            bound = getattr(self, '_deepseek_bound_state', None)
            from .item.consultation import observation_state
            if bound is None or not self._calm() or observation_state(a) != bound:
                a.log('HAIKU DeepSeek handback: first execution boundary unbound, stale or noncalm')
                self._deepseek_bound_state = None
                return 0
            self._deepseek_bound_state = None
        for index, p in enumerate(plan[:1 if jf_config.HAIKU_SELECTIVE else 8]):
            if index and not self._calm():
                a.log('HAIKU handback: situation no longer calm; remaining actions abandoned')
                break
            act, ident = p.get('action'), str(p.get('letter') or '').strip()[:6]
            if not self._bound_references_match(p):
                a.log('HAIKU refused changed item binding before execution')
                continue
            # Earlier actions can shift bag indices or reuse freed inventory letters.
            # Refuse stale references before extraction rather than acting on a new item.
            if '_expected_item_text' in p:
                current = self._peek(ident)
                if current is None or self._reference_text(current) != p['_expected_item_text']:
                    a.log(f'HAIKU refused {act} {ident}: reference changed since preflight')
                    continue
            if '_armor_replace_ref' in p:
                old = self._peek(p['_armor_replace_ref'])
                if old is None or not old.equipped or self._reference_text(old) != p['_expected_armor_replace_text']:
                    a.log('HAIKU refused armor replacement: worn reference changed')
                    continue
            from .item.consultation import observation_state, record_action_state
            before_observation = observation_state(a)
            ok = None
            self._interrupted_action = {"action": act, "ref": ident}
            self._native_action_message = None
            self._execution_stage = f"resolve {act} {ident}"
            try:
                item = self._resolve(ident)
            except (AgentPanic, AssertionError) as e:
                a.log(f'HAIKU take-out of {ident} failed: {type(e).__name__}: {str(e)[:80]}')
                item = None
            if item is not None and '.' in ident and not self._calm():
                a.log('HAIKU handback: situation changed during bag extraction')
                break
            let = a.inventory.items.get_letter(item) if item is not None and item in a.inventory.items else ident[:1]
            if item is None:
                a.log(f'HAIKU refused {act} {let}: no such item'); continue
            if '.' in ident and '_item_references' in p:
                from .item.references import ItemReference
                # Extraction intentionally changes the primary address and source contents.
                # Other operands must still match their original approval.
                p['_item_references']['letter'] = ItemReference.capture(let, item)
                p['letter'] = let
                p['_item_references'].pop('_source', None)
            if not self._bound_references_match(p):
                a.log('HAIKU handback: compound reference changed during extraction')
                continue
            pair = self._amulet_swap_pair(p) if 'replace' in p else None
            why = self._refuse(act, item, (pair[1],) if pair else ())
            if why is None and act == 'eat':
                from .item.hunger import units_refusal
                why = units_refusal(item, p.get('units', 1))
            if why:
                a.log(f'HAIKU refused {act} {item.text!r}: {why}'); continue
            try:
                self._execution_stage = f"execute {act} {let}"
                ok = True
                equipment_blocker = None
                before_count = getattr(item, 'count', None)
                from .item.references import ItemReference
                acted_on = ItemReference.capture(let, item)
                if act in ('wear', 'take_off'):
                    from . import objects as O
                    sub = getattr(item.objs[0], 'sub', -1)
                    # Follow wear_best_stuff's layer order. Refreshes replace every Item;
                    # preserve letters, never object/text identity (do_wear.c:2804-2833).
                    outer_letters = []
                    try:
                        for layer in ('cloak', 'suit'):
                            if not (sub in (O.ARM_SUIT, O.ARM_SHIRT) if layer == 'cloak'
                                    else sub == O.ARM_SHIRT):
                                continue
                            outer = getattr(a.inventory.items, layer)
                            if outer is None:
                                continue
                            outer_let = a.inventory.items.get_letter(outer)
                            outer_ref = ItemReference.capture(outer_let, outer)
                            from .known_item_actions import reserve_restoration
                            reserve_restoration(a.global_logic,outer)
                            if not a.inventory.takeoff(outer):
                                equipment_blocker = a.message
                                ok = False
                                break
                            outer_letters.append(outer_ref)
                            a.inventory.items.update(force=True)
                        if ok is not False:
                            item = next((i for i in a.inventory.items
                                         if a.inventory.items.get_letter(i) == let), None)
                            if item is None:
                                raise AgentPanic('armour disappeared during layer change')
                            if not self._bound_references_match(p):
                                raise AgentPanic('item binding changed during armour layer change')
                            if act == 'take_off':
                                ok = a.inventory.takeoff(item)
                                if ok is False:
                                    equipment_blocker = a.message
                            else:
                                old = next((i for i in a.inventory.items if i.is_armor() and i.equipped and
                                            getattr(i.objs[0], 'sub', None) == sub), None)
                                if old is not None:
                                    from .known_item_actions import reserve_restoration
                                    reserve_restoration(a.global_logic,old)
                                    ok = a.inventory.takeoff(old)
                                    if ok is False:
                                        equipment_blocker = a.message
                                    a.inventory.items.update(force=True)
                                item = next((i for i in a.inventory.items
                                             if a.inventory.items.get_letter(i) == let), None)
                                if item is None:
                                    raise AgentPanic('armour disappeared during slot change')
                                if not self._bound_references_match(p):
                                    raise AgentPanic('item binding changed during armour slot change')
                                if ok is not False and not item.equipped:
                                    ok = a.inventory.wear(item)
                    finally:
                        # Restore inner to outer even if the requested action panicked.
                        # The shared architecture has durable restoration.
                        # Do not issue dressing commands while an emergency is
                        # unwinding, or restore a cloak ahead of a missing suit.
                        for outer_ref in ([] if jf_config.DECISION1_CALM_POLICY else reversed(outer_letters)):
                            a.inventory.items.update(force=True)
                            outer = outer_ref.resolve(self._peek)
                            if outer is not None and not outer.equipped:
                                a.inventory.wear(outer)
                elif act == 'inspect_buc':
                    ok = self._inspect_buc(p)
                elif act == 'write':
                    ok = self._write_scroll(p)
                elif act == 'rub':
                    ok = self._rub_lamp(item)
                elif act == 'dip':
                    ok = self._dip_holy_water(p)
                elif act == 'wield':
                    ok = a.inventory.wield(item)
                elif act == 'eat':
                    a.log(f'HAIKU hunger meal {let}: hunger={a.blstats.hunger_state} prayer_gap={None if a.last_prayer_turn is None else a.blstats.time-a.last_prayer_turn}')
                    food_units_done = self._eat_units(item, p.get('units', 1))
                elif act == 'quaff':
                    a.inventory.quaff(item)
                elif act == 'drop':
                    a.inventory.drop([item])
                elif act == 'put_in':
                    bag = self._checked_bag(p)
                    if bag is None:
                        a.log(f'HAIKU refused put_in {item.text!r}: no checked, unlocked bag {p.get("bag")!r}'); continue
                    a.inventory.use_container(bag, [item], [])
                elif act == 'read':
                    target_ref = p.get('identify_target')
                    if target_ref:
                        target = self._peek(target_ref)
                        if target is None or self._reference_text(target) != p.get('_expected_identify_text'):
                            a.log('HAIKU refused read: identification target changed since preflight')
                            continue
                    if target_ref and not self._identify_target_useful(p):
                        continue
                    previous = getattr(a, '_haiku_identify_target', None)
                    a._haiku_identify_target = (target_ref, p['_expected_identify_text']) if target_ref else None
                    try:
                        with a.atom_operation():
                            self._execution_stage = f"read command {let}"
                            a.step(A.Command.READ)
                            if 'What do you want to read?' in (a.single_message or a.message):
                                self._execution_stage = f"read selection {let}"
                                a.type_text(let)
                                self._native_action_message = a.message
                                self._execution_stage = f"read selected {let}"
                            else:
                                a.step(A.Command.ESC)
                            self._execution_stage = f"read follow-up {let}"
                            self._follow_up(A)
                    finally:
                        a._haiku_identify_target = previous
                elif act == 'put_on' and 'replace' in p:
                    ok = self._swap_amulet(p)
                elif act in ('put_on', 'remove'):
                    cmd = A.Command.PUTON if act == 'put_on' else A.Command.REMOVE
                    rings = [i for i in a.inventory.items if i.equipped and i.category == nh.RING_CLASS]

                    def gen(let=let, rings=rings):
                        if 'What do you want to' not in a.single_message:
                            return
                        yield let
                        if 'Which ring-finger' in a.single_message:
                            main = a.inventory.items.main_hand
                            welded = main is not None and main.status == Item.CURSED
                            yield 'l' if welded or any('right' in (i.text or '') for i in rings) else 'r'

                    with a.atom_operation():
                        a.step(cmd, gen())
                # Capture the action/macro message before bag inspection overwrites it.
                message_before_refresh = (equipment_blocker or a.message or '')[:240]
                a.inventory.items.update(force=True)
                current = next((i for i in a.inventory.items if a.inventory.items.get_letter(i) == let), None)
                if act == 'wear':
                    ok = acted_on.matches_after_wear(current) and current.equipped
                elif act == 'put_on':
                    ok = acted_on.matches(current) and current.equipped
                elif act == 'wield':
                    ok = acted_on.matches(current) and a.inventory.items.main_hand is current
                elif act in ('take_off', 'remove'):
                    ok = current is None or (acted_on.matches(current) and not current.equipped)
                elif act in ('read', 'quaff', 'drop', 'put_in') and before_count is not None:
                    # Cancelled menus/macros are attempts, not successful item use.
                    ok = current is None or (acted_on.same_stack_kind(current, allow_identification=act == 'read') and current.count < before_count)
                if act == 'eat':
                    consumed = food_units_done == p.get('units', 1)
                    a.log(f'HAIKU meal units: consumed={food_units_done} requested={p.get("units", 1)}')
                    old_hunger = before_observation.get('state', {}).get('hunger')
                    # Consumption and improvement of the coarse hunger category are distinct.
                    if old_hunger is None:
                        old_hunger = before_observation.get('state', {}).get('hunger_state')
                    improved = old_hunger is not None and int(a.blstats.hunger_state) < int(old_hunger)
                    ok = consumed and not any(a._observation['misc'])
                    a.log(f'HAIKU hunger meal postcondition: consumed={consumed} hunger_improved={improved} normal_input={not any(a._observation["misc"])}')
                if act == 'read' and p.get('identify_target'):
                    identified = self._peek(p['identify_target'])
                    # objnam.c:1015-1045 can omit uncursed on known +/- weapons
                    # as well as charged tools/wands. Reuse bound public BUC
                    # observations; a visible enchantment alone is not a receipt.
                    charged_known = (identified is not None and identified.category in (nh.WAND_CLASS, nh.TOOL_CLASS)
                                     and Item.parse_charge_counts(identified.uses) is not None)
                    buc_known = identified is not None and self._public_buc(identified) is not None
                    target_verified = identified is not None and not self._needs_identification(
                        identified, public_buc_known=buc_known or charged_known)
                    ok = bool(ok and target_verified)
                    a.log(f'HAIKU identify target {p["identify_target"]!r} verified={target_verified}')
                self.__dict__.setdefault('_outcomes', []).append({
                    't': int(a.blstats.time), 'action': act, 'item': item.text,
                    'meal_units_requested': p.get('units', 1) if act == 'eat' else None,
                    'meal_units_consumed': food_units_done if act == 'eat' else None,
                    'verified_equipment_result': bool(ok) if act in ('wear', 'put_on', 'wield', 'take_off', 'remove') else None,
                    'verified_inventory_result': bool(ok) if act in ('read', 'quaff', 'drop', 'put_in', 'eat', 'write') else None,
                    'writing_result': getattr(self, '_last_write_outcome', None) if act == 'write' else None,
                    'message': message_before_refresh})
                self._outcomes = self._outcomes[-4:]
                if ok is False:
                    if act == 'put_on' and item.category == nh.RING_CLASS:
                        a.global_logic._record_ring_access_failure(item, message_before_refresh)
                    a.log(f'HAIKU {"partial/failed meal" if act == "eat" else "no change "+act} {item.text!r}: {message_before_refresh!r}')
                    continue
                if current is not None and act in ('wear', 'put_on', 'wield', 'take_off', 'remove'):
                    item = current
                from .item.inventory import haiku_key
                k = haiku_key(item)
                if act == 'drop':
                    a.__dict__.setdefault('_haiku_dropped', set()).add(k)
                elif act == 'wield':
                    a._haiku_weapon = k
                elif act == 'wear':
                    a.__dict__.setdefault('_haiku_worn', set()).add(k)
                elif act == 'take_off':
                    a.__dict__.setdefault('_haiku_worn', set()).discard(k)
                if act == 'put_in':
                    a.__dict__.setdefault('_haiku_stashed', set()).add(k)
                elif '.' in ident:          # Haiku used something from a bag: it no longer has to stay inside
                    a.__dict__.setdefault('_haiku_stashed', set()).discard(k)
                did += 1
                a.log(f'HAIKU did {act} {item.text!r} -> {"ok" if ok is not False else "refused by game"}: '
                      f'{message_before_refresh[:80]!r}')
            except AgentChangeStrategy:
                # Preserve the scheduler handoff. A bite may have completed,
                # but the full action postcondition has not been verified;
                # finally must not publish the optimistic dispatch-time True.
                ok = False
                raise
            except (AgentPanic, AssertionError) as e:
                ok = False  # An interrupted native operation is not a verified completed action.
                a.log(f'HAIKU {act} {item.text!r} failed: {type(e).__name__}: {str(e)[:100]}')
                try:
                    a.inventory.items.update(force=True)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                try:
                    record_action_state(a, act, ident, before_observation, ok if 'ok' in locals() else None)
                except Exception as error:
                    a.log(f'HAIKU native state receipt unavailable: {type(error).__name__}')
        return did
