"""Public equipment target set from NetHack 3.6.7 do_wear.c:2247-2267."""
def armor_enchantment_targets(items):
    torso = next((getattr(items, slot, None) for slot in ('cloak', 'suit', 'shirt')
                  if getattr(items, slot, None) is not None), None)
    targets = [torso] if torso is not None else []
    targets.extend(item for slot in ('helm', 'gloves', 'boots', 'off_hand')
                   if (item := getattr(items, slot, None)) is not None)
    return targets
