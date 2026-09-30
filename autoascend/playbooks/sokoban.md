# Sokoban -- NetHack 3.6.7 (checked in sokoban.des / trap.c / hack.c / zap.c)

- Four levels. The entry level's traps are PITS; the three upper levels have HOLES. A pit is crawled out of
  (a few turns) -- walking through unfilled pits is allowed and costs no Luck. A hole drops you a level.
- Boulders can't be pushed diagonally; a boulder pushed into a pit/hole fills it. The top level holds the prize
  (bag of holding or amulet of reflection) behind a zoo.
- Luck -1 for: breaking a boulder (pick, striking, force bolt), reading earth, squeezing between boulders.
- Monsters generated in Sokoban know the holes and never step on them, even flyers. A monster in a pocket
  between a boulder and holes will NEVER leave: waiting does not help. It must be killed (thrown objects and
  rays pass over the boulder) or the boulder broken.
- "You hear a monster behind the boulder. Perhaps that's why you cannot move it." = something (often hidden or
  invisible) stands on the square beyond the boulder.
- Mimics pretending to be boulders exist on the top levels. A scroll of earth read by a monster drops extra
  boulders around it.
- Dropping a level = giving up its reward. Giving up the TOP level loses the prize.
