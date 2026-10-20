"""Add opt-in player-visible inventory fields to disposable native source.

NetHack3.6.7: objnam.c:963-971,1089-1094,1144-1147,1161-1164.
Never patch a frozen runtime; run after instrument.py on the isolated work tree.
"""
from pathlib import Path
BASE = Path(__file__).resolve().parent
path = BASE / '_work/source/win/rl/winrl.cc'
text = path.read_text()
if 'nle_public_inventory_json' in text:
    raise SystemExit('Inventory already instrumented; refusing duplicate patch')
assert 'static void public_request_capture(bool more)' in text
needle = 'static void public_request_capture(bool more) {'
helper = r'''
static std::string public_inventory_rows = "[]", public_inventory_snapshot;
static unsigned long long public_inventory_revision = 0;
static bool public_inventory_available = false;
extern "C" const char *nle_public_inventory_json() {
    return public_inventory_snapshot.c_str();
}
static std::string public_inventory_item(struct obj *obj, const std::string &display) {
    // Read after the EXISTING doname call. No extra name rendering or RNG.
    // Never use override_ID (terminal disclosure) as player knowledge.
    bool equipment = obj->oclass == WEAPON_CLASS || obj->oclass == ARMOR_CLASS;
    bool ring = obj->oclass == RING_CLASS;
    bool wand = obj->oclass == WAND_CLASS;
    // Tools need additional subtype-specific visibility rules; defer them.
    bool enchanted = obj->known && (equipment || (ring && objects[obj->otyp].oc_charged));
    std::string slots = "[";
    const long masks[] = {W_WEP,W_SWAPWEP,W_QUIVER,W_ARM,W_ARMC,W_ARMH,W_ARMS,W_ARMG,W_ARMF,W_ARMU,W_AMUL,W_RINGL,W_RINGR,W_TOOL};
    const char *names[] = {"weapon","alternate_weapon","quiver","body","cloak","helmet","shield","gloves","boots","shirt","amulet","left_ring","right_ring","eyewear"};
    bool first = true;
    for (int i = 0; i < 14; ++i) {
        if (obj->owornmask & masks[i]) {
            if (!first) slots += ",";
            first = false;
            slots += public_quote(names[i]);
        }
    }
    slots += "]";
    // Only classes with audited naming rules; no hidden type numeric IDs.
    bool typed = wand || ring || obj->oclass == POTION_CLASS || obj->oclass == SCROLL_CLASS || obj->oclass == AMULET_CLASS;
    bool identity_known = typed && obj->dknown && objects[obj->otyp].oc_name_known;
    if (obj->oclass == AMULET_CLASS && (obj->otyp == AMULET_OF_YENDOR || obj->otyp == FAKE_AMULET_OF_YENDOR))
        identity_known = obj->dknown && obj->known;
    return "{\"letter\":" + std::to_string((unsigned char)obj->invlet)
      + ",\"class\":" + std::to_string((unsigned char)obj->oclass)
      + ",\"quantity\":" + std::to_string(obj->quan)
      + ",\"display\":" + public_quote(display)
      + ",\"slots\":" + slots
      + ",\"identity\":" + (identity_known ? public_quote(OBJ_NAME(objects[obj->otyp])) : "null")
      + ",\"buc\":" + (obj->bknown ? public_quote(obj->cursed ? "cursed" : obj->blessed ? "blessed" : "uncursed") : "null")
      + ",\"enchantment\":" + (enchanted ? std::to_string(obj->spe) : "null")
      + ",\"charges\":" + (wand && obj->known ? std::to_string(obj->spe) : "null")
      + ",\"recharges\":" + (wand && obj->known ? std::to_string(obj->recharged) : "null")
      + "}";
}
'''
text = text.replace(needle, helper + '\n' + needle, 1)
needle = '    ++public_sequence;'
assert text.count(needle) == 1
text = text.replace(needle, needle + r'''
    public_inventory_snapshot = "{\"schema\":1,\"sequence\":" + std::to_string(public_sequence)
        + ",\"revision\":" + std::to_string(public_inventory_revision)
        + ",\"available\":" + (public_inventory_available && !iflags.override_ID && !program_state.gameover ? "true" : "false")
        + ",\"items\":" + (public_inventory_available && !iflags.override_ID && !program_state.gameover ? public_inventory_rows : "[]") + "}";
''', 1)
needle = '    inventory_.clear();'
assert text.count(needle) == 1
text = text.replace(needle, needle + '\n    std::string public_rows = "[";\n    bool public_first = true;', 1)
needle = '            let_to_name(otmp->oclass, false, false) });'
assert text.count(needle) == 1
text = text.replace(needle, needle + '''
        if (std::getenv("NLE_PUBLIC_SHADOW") && !iflags.override_ID && !program_state.gameover) {
            if (!public_first) public_rows += ",";
            public_first = false;
            public_rows += public_inventory_item(otmp, inventory_.back().str);
        }''', 1)
needle = '\n}\n\nvoid\nNetHackRL::store_glyph'
assert text.count(needle) == 1
text = text.replace(needle, '\n    public_inventory_rows = public_rows + "]";\n    public_inventory_available = !iflags.override_ID && !program_state.gameover;\n    ++public_inventory_revision;' + needle, 1)
path.write_text(text)
print('Applied shadow inventory export; no actor consumer enabled')
