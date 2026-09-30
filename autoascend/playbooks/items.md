# Item use -- NetHack 3.6.7 (facts checked in the 3.6.7 source)

The hero is a lawful dwarven Valkyrie: cold resistant from birth, stealthy, usually wields Excalibur.

## Wands
- Engrave-testing (E, then the wand) identifies wands by the message (engrave.c): digging/fire/lightning name
  themselves; "A few ice cubes drop from the wand" = cold; "riddled by bullet holes" = magic missile;
  "The bugs ... stop moving!" = sleep or death; "bugs ... slow down/speed up" = slow/speed monster;
  "The wand unsuccessfully fights your attempt to write!" = striking; "The engraving ... vanishes!" (only over an
  existing engraving) = cancellation/make invisible/teleportation; no message = light/nothing/opening/locking/
  probing/undead turning/create monster/secret door detection/enlightenment (some of those also autoidentify).
- Rays (fire, cold, sleep, death, lightning, magic missile) fly over boulders and bounce off walls -- a ray
  bounced back hits the hero too. Cold is harmless to this Valkyrie. Never zap death/sleep where it can bounce back.
- Wand of striking / force bolt breaks a boulder ("The boulder falls apart") and the bolt goes on to hit what is
  behind it. In Sokoban breaking a boulder costs -1 Luck.
- "Nothing happens" when zapped = no charges left (0 charges). One more zap can "wrest" a last charge (1/121).
- Wand of digging: zapped down digs a hole (NOT possible in Sokoban: hard floor); sideways it digs through rock
  but does nothing to boulders. Engrave-identifies itself.
- Create monster, secret door detection, enlightenment, light: never useful against a monster.
- Teleportation zapped at a monster sends it elsewhere on the level (not in Sokoban -- no-teleport levels).

## Throwing
- Anything can be thrown. Daggers/darts/knives/arrows are real missiles; other objects hit for 1-2.
- A thrown object flies over boulders and hits a monster behind them, even a hidden one (it is revealed).
- Thrown objects land beyond the target: they are lost if that square cannot be reached.
- Potions shatter on the target: sickness halves a monster's HP; sleeping/blindness/confusion affect it;
  healing potions HEAL it. Unknown potions are a gamble.

## Tools
- Blindfold/towel: put on while telepathic (ate a floating eye corpse) -> see every monster with a mind on the
  whole level. Mindless ones (molds, jellies, zombies, golems, vortices) stay unseen. Remove it afterwards.
- Pick-axe/mattock applied at a boulder breaks it (in Sokoban: -1 Luck). Mattock is two-handed.
- Unicorn horn: apply to cure confusion, stun, blindness, hallucination, sickness.

## Luck and prayer
- Luck < 0 makes prayer fail. Sokoban penalties (-1 each): breaking a boulder, reading earth, squeezing past
  boulders, polymorphing a boulder. Luck drifts back 1 point every 600 turns (without a luckstone).
- Prayer is safe about 1000 turns after the last successful prayer, if Luck >= 0 and god not angry.
