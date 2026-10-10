"""(ours) The adopted configuration (docs/strategy.md loop rounds) as defaults: the arena sets no JF_* switches
and no JF_CFG, so without this a submission would run the pre-loop bot. An explicit environment value always wins
(experiments are unchanged); JF_DEFAULTS=0 turns this off. Keep in sync with queue_baseline.sh."""
import os

ADOPTED_ENV = {
    'JF_ARRANGE_FIX': '1',
    'JF_DITCH_PET': '1',
    'JF_EAT_FIX': '1',
    'JF_EAT_WHEN_HUNGRY': '1',
    'JF_ARMOR_RISK': '1',   # (2026-10-10, itemmistakes.py) plain armour of unknown BUC is worn into empty slots / for +2 AC
    'JF_ELBERETH_BURN': '1',
    'JF_ENGRAVE_FIX': '1',
    'JF_FEYE_RANGED': '1',
    'JF_FEYE_SAFE': '1',
    'JF_FEYE_UNSTICK': '1',
    'JF_NO_DIG': '1',
    'JF_NUTRITION': '1',
    'JF_SOKO_BOTHACK': '1',
    'JF_SOKO_DIGBREAK': '1',
    'JF_SOKO_DIGBREAK_NUT': '300',   # 2026-10-10 disc120: 500 blocked dig-breaks at estimates 487-499
    'JF_SOKO_ENDGAME': '1',
    'JF_SOKO_FIND': '1',
    'JF_SOKO_FIRST': '1',
    'JF_SOKO_GUARD': '1',
    'JF_SOKO_JUNK': '1',
    'JF_SOKO_MB': '1',
    'JF_SOKO_MIN_XL': '8',
    'JF_SOKO_NAV': '1',
    'JF_SOKO_NOPET': '1',
    'JF_SOKO_OVERSHOOT': '1',
    'JF_SOKO_REP_ESCAPE': '1',
    'JF_SOKO_RETURN': '1',
    'JF_SOKO_ROUTE': '1',
    'JF_SOKO_SEARCH_TURNS': '10000',
    'JF_SOKO_STALL_DIG': '1',
    'JF_SOKO_STALL_RETRY': '2',
    'JF_SOKO_THROW': '1',
    'JF_SOKO_WAIT': '1',
    'JF_TRIP_ESCAPE': '1',
    'JF_WAND_BOUNCE': '1',
    'JF_WAND_DANGER': '1',
    'JF_WAND_SMART': '1',
}
ADOPTED_CFG = '{"SPORE_SAFE": true, "FEYE_FIX": true, "LR_ELBERETH": true, "ENGULF_WIELD": true, "DEMON_NO_REDIP": true, "WELD_PRAY": true, "BUY_FOOD_UNTIL": 100000, "EAT_NEARBY_CORPSES": true, "LICHEN_RESERVE": 2, "THREAT_PRAYER_GAP": 1100, "DIVE_FAINT_PRAYER_GAP": 1300, "DIVE_WEAK_PRAYER_GAP": 1400, "DIVE_GAP_MIN_DEPTH": 1, "TOUR_FAINT_PRAYER_GAP": 1600}'


def apply():
    if os.environ.get("JF_DEFAULTS") == "0":
        return
    for k, v in ADOPTED_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("JF_CFG", ADOPTED_CFG)
