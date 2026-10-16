"""Normal missile travel bounds from NetHack 3.6.7 dothrow.c:1209-1260.
Strength is public NLE STR25 (ACURRSTR), not STR125 or display-percent encoding.
These bounds do not guarantee a hit or account for intervening obstacles.
"""

def normal_missile_bounds(strength, unit_weight, *, fired_ammo=False,
                          matching_launcher=False, crossbow=False,
                          levitating=False, uncertain_environment=False):
    urange = (18 if crossbow and matching_launcher else int(strength)) // 2
    reach = max(1, urange - int(unit_weight) // 40)
    if fired_ammo:
        if matching_launcher:
            reach = 8 if crossbow else reach + 1
        else:
            reach //= 2
    if levitating:
        reach = max(1, reach - max(1, urange - reach))
    # Public water/air terrain or an unclassified branch does not establish
    # submerged/air-level state. Use lower reach for targets, upper for safety.
    return (min(1, reach), max(1, reach)) if uncertain_environment else (reach, reach)
