# About to die -- NetHack 3.6.7

- Prayer fixes low HP (HP < 1/7 max or < 6) if prayer timeout is low (~1000 turns since last prayer), Luck >= 0,
  god not angry. Otherwise it can kill you.
- Elbereth engraved in the dust scares most monsters (not @ humans, minotaurs, shopkeepers/guards/priests, the
  Riders); attacking while standing on it may erase it. It works in Sokoban too.
- Going up/down stairs escapes monsters that are not adjacent (adjacent ones follow).
- Quaffing an unknown potion is a gamble; a known healing potion heals and raises max HP when full.
- Zapping an unknown wand at the attacker is a reasonable last resort (most attack wands help, few hurt you:
  create monster makes things worse; digging down escapes except in Sokoban).
