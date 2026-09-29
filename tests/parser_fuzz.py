"""Generate item texts the way NetHack 3.6 objnam.c xname()/doname() builds them, for every object in NLE's table,
and run the bot's parser on each with the item's class. usage: python tests/parser_fuzz.py"""
import re, sys, collections as C
import nle.nethack as nh
sys.path.insert(0, '.')
from autoascend.item.item_manager import ItemManager as IM


def makeplural(s):
    # port of the common objnam.c makeplural() rules
    irregular = {'tooth': 'teeth', 'foot': 'feet', 'knife': 'knives', 'staff': 'staves', 'mouse': 'mice',
                 'lembas wafer': 'lembas wafers', 'loaf of bread': 'loaves of bread'}
    if s.endswith(('aklys', 'shuriken', 'boots', 'gloves', 'gauntlets', 'shoes', 'lenses')):
        return s
    for k, v in irregular.items():
        if s.endswith(k):
            return s[:-len(k)] + v
    for sep in (' of ', ' labeled ', ' called ', ' named '):
        if sep in s and not s.startswith(('pair of', 'set of')):
            a, b = s.split(sep, 1)
            return makeplural(a) + sep + b
    if s.startswith(('pair of ', 'set of ')):
        return s.replace('pair of ', 'pairs of ', 1).replace('set of ', 'sets of ', 1)
    if re.search(r'(s|x|z|ch|sh)$', s):
        return s + 'es'
    if re.search(r'[^aeiou]y$', s):
        return s[:-1] + 'ies'
    return s + 's'


def article(s):
    return ('an ' if s[0] in 'aeiou' else 'a ') + s


def names(i):
    cls = ord(nh.objclass(i).oc_class)
    d = nh.objdescr.from_idx(i)
    name, descr = d.oc_name, d.oc_descr
    if not name:
        return cls, []
    out = []
    ident = {nh.POTION_CLASS: f'potion of {name}', nh.SCROLL_CLASS: f'scroll of {name}', nh.WAND_CLASS: f'wand of {name}',
             nh.RING_CLASS: f'ring of {name}', nh.SPBOOK_CLASS: f'spellbook of {name}'}.get(cls, name)
    if cls == nh.ARMOR_CLASS and re.search(r'boots|gloves|gauntlets|shoes|yugake', name):
        ident = 'pair of ' + name
    if cls == nh.ARMOR_CLASS and 'dragon scales' in name:
        ident = 'set of ' + name
    out.append(ident)
    if descr:
        unid = {nh.POTION_CLASS: f'{descr} potion', nh.SCROLL_CLASS: f'scroll labeled {descr}', nh.WAND_CLASS: f'{descr} wand',
                nh.RING_CLASS: f'{descr} ring', nh.AMULET_CLASS: f'{descr}' if 'amulet' in descr else f'{descr} amulet',
                nh.SPBOOK_CLASS: f'{descr} spellbook', nh.GEM_CLASS: f'{descr} gem' if 'gem' not in descr else descr}.get(cls, descr)
        if cls == nh.SCROLL_CLASS and descr == 'unlabeled':
            unid = 'unlabeled scroll'
        if cls == nh.ARMOR_CLASS and re.search(r'boots|gloves|gauntlets|shoes', descr):
            unid = 'pair of ' + descr
        out.append(unid)
    return cls, out


fails = C.Counter()
examples = C.defaultdict(list)
total = 0
for i in range(nh.NUM_OBJECTS):
    cls, base = names(i)
    for b in base:
        variants = [article(b), 'an uncursed ' + b, 'a cursed ' + b, 'a blessed ' + b]
        if cls in (nh.WEAPON_CLASS, nh.ARMOR_CLASS):
            variants += [f'a +1 {b}', f'an uncursed +0 {b} (being worn)' if cls == nh.ARMOR_CLASS else f'a +2 {b} (weapon in hand)',
                         f'a rusty {b}', f'a thoroughly corroded +1 {b}']
        if cls in (nh.WEAPON_CLASS, nh.POTION_CLASS, nh.SCROLL_CLASS, nh.GEM_CLASS, nh.FOOD_CLASS, nh.SPBOOK_CLASS):
            variants += [f'2 {makeplural(b)}', f'3 uncursed {makeplural(b)}']
        if cls == nh.WAND_CLASS:
            variants += [f'a {b} (0:4)', f'a {b} named EMPT']
        for v in variants:
            total += 1
            try:
                r = IM.parse_text(v, cls)
                got = [o.name for o in r[0]]
                if not got or got == ['unknown']:
                    fails['unknown'] += 1
                    examples['unknown'].append(v)
            except Exception as e:  # noqa: BLE001
                fails[type(e).__name__] += 1
                examples[type(e).__name__].append(f'{v} :: {str(e)[:70]}')
print(total, 'texts;', dict(fails))
for k, v in examples.items():
    print('==', k, len(v))
    for x in sorted(set(v))[:40]:
        print('  ', x[:120])
