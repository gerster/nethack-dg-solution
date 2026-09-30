# Strategy -- this bot's route and levers (NetHack 3.6.7, lawful dwarven Valkyrie)

## The route the code follows (milestones, in order)
1. BE_ON_FIRST_LEVEL -- early levelling / grind near the top.
2. FIND_GNOMISH_MINES, FIND_MINETOWN -- the Mines are peaceful to a dwarf (gnomes, dwarves, hobbits are mostly
   peaceful): safe XP is scarce there, but Minetown has shops, a temple (priest: buy protection at 400*(XL+1)
   gold when XL is low) and an altar (drop items to learn blessed/uncursed/cursed).
3. FIND_SOKOBAN, SOLVE_SOKOBAN -- up from the level after the Oracle; four puzzle levels, prize = bag of holding
   or amulet of reflection. Sokoban monsters are tough for XL 8-10 (leocrottas, soldier ants, owlbears, the
   top-level zoo).
4. FIND_MINES_END -- bottom of the Mines (a luckstone).
5. GO_DOWN / dive -- the main dungeon down to Medusa (need reflection or blindness) and the Castle (wand of wishing).

## Levers you control through the plan
- goal: continue (follow the route), rest (Elbereth, search until 90% HP), go_up / go_down (one level by known stairs),
  dive_now (leave the route and start the main-dungeon dive), skip_milestone (give up the current milestone, e.g.
  Minetown or Sokoban, and move to the next).
- rest_below_pct: HP % under which the code rests on Elbereth when monsters are near (default 40).
- item_actions: up to 3 concrete item actions from the menu.

## Rules of thumb (sourced)
- Deaths come from fighting at low HP: a fast monster (leocrotta speed 18, soldier ant 18, killer bees) does
  20-35 HP per turn to this AC. Rest to near-full HP before exploring further or pushing boulders.
- Prayer: safe ~1000 turns after the last one with Luck >= 0; fixes HP < 1/7 max, weakness from hunger, strangling.
- Experience: XL 10-12 before the Sokoban top level and before Dlvl 10+ is much safer.
- Elbereth in the dust scares most monsters (not @ humans, minotaurs, shopkeepers/guards/priests); it can smudge.
- Going down stairs to escape leaves non-adjacent monsters behind; adjacent ones follow.
