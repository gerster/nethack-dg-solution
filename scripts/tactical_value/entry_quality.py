"""Leak-free Sokoban 4:4 entry-quality snapshot extractor and ESWR scorer.

Designed strictly as read-only runner telemetry (zero mutations to Agent state).
Coefficients are calibrated on n=1,174 strictly disjoint non-blind paired
(--stop-at-44 <-> full-game) trajectories across 3 Sokoban eras, anchored to
current main (Era-3 post-Track-A) conversion.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Optional

import numpy as np

# Match wielded weapon text in inventory (same public pattern as item.py:97)
_WIELDED_RE = re.compile(r'\((?:weapon in |tethered weapon in |wielded)')
_EROSION_FALLBACK_RE = re.compile(r'\b(thoroughly |very )?(?:rusty|corroded|burnt|rotted)\b')

# Calibrated monotonic logistic weights (fit on n=1,174 disjoint non-blind 4:4 entries,
# intercept anchored to Era-3 main conversion=63.3%).
# Core 2-feature model (AC + Excalibur): AUC 0.650, p<0.0001 vs s44-only, p=0.001 vs binary gate,
# p=0.023 vs hand-weighted heuristic; statistically tied with all larger/nonlinear models.
ESWR_CORE_COEF = {
    'intercept': -1.3360,
    'ac_good': 0.1348,       # clip(-ac, -10, 14)
    'has_excal': 1.6449,
}

# Era-3-weighted monotonic kit model (adds small monotonic terms for mithril, HPmax, heal_pots, -pf).
ESWR_MONO8_COEF = {
    'intercept': -1.4070,
    'ac_good': 0.1195,
    'has_excal': 1.2503,
    'has_mithril': 0.1610,
    'hpmax_cap': 0.0047,
    'pots_cap': 0.0299,
    'prayer_failed': -0.4461,
}


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _fallback_erosion(text: str) -> int:
    if not text:
        return 0
    best = 0
    for m in _EROSION_FALLBACK_RE.finditer(text):
        prefix = (m.group(1) or '').strip()
        lvl = 3 if prefix == 'thoroughly' else (2 if prefix == 'very' else 1)
        if lvl > best:
            best = lvl
    return best


def score_entry_44(snap: Optional[Dict[str, Any]], model: str = 'core') -> float:
    """Return predicted P(finish_sokoban | entered 4:4 with `snap`)."""
    if not snap:
        return 0.0
    ac = snap.get('ac')
    if ac is None:
        ac = snap.get('end_ac', 10)
    ac_good = max(-10.0, min(14.0, -float(ac)))
    excal = 1.0 if snap.get('has_excal') else 0.0

    if model == 'mono8':
        c = ESWR_MONO8_COEF
        mith = 1.0 if snap.get('has_mithril') else 0.0
        hpmax = max(15.0, min(140.0, float(snap.get('hpmax', snap.get('end_hpmax', 80)) or 80)))
        pots = min(2.0, float(snap.get('heal_pots', 0) or 0))
        pf = 1.0 if snap.get('prayer_failed') else 0.0
        logit = (
            c['intercept']
            + c['ac_good'] * ac_good
            + c['has_excal'] * excal
            + c['has_mithril'] * mith
            + c['hpmax_cap'] * hpmax
            + c['pots_cap'] * pots
            + c['prayer_failed'] * pf
        )
        return float(_sigmoid(logit))

    c = ESWR_CORE_COEF
    logit = c['intercept'] + c['ac_good'] * ac_good + c['has_excal'] * excal
    return float(_sigmoid(logit))


def extract_entry_snapshot(
    agent: Any,
    bl_ref: Any,
    *,
    d123_turns: int = 0,
) -> Dict[str, Any]:
    """Read-only snapshot of public hero/kit/food/prayer state at a given observation."""
    turns = int(bl_ref[20]) if bl_ref is not None else 0
    xl = int(bl_ref[18]) if bl_ref is not None else 1
    ac = int(bl_ref[16]) if bl_ref is not None else 10
    hp = int(bl_ref[10]) if bl_ref is not None else 0
    hpmax = int(bl_ref[11]) if bl_ref is not None else 1
    hp_frac = round(max(0.0, min(1.0, float(hp) / max(1.0, float(hpmax)))), 4)
    strength = int(bl_ref[2]) if bl_ref is not None else 0     # NLE_BL_STR25 (3..25)
    str_pct = int(bl_ref[3]) if bl_ref is not None else 0      # NLE_BL_STR125 (3..125)
    hunger = int(bl_ref[21]) if bl_ref is not None else 0
    cap = int(bl_ref[22]) if bl_ref is not None else 0

    snap: Dict[str, Any] = dict(
        turns=turns,
        d123_turns=int(d123_turns),
        xl=xl,
        ac=ac,
        hp=hp,
        hpmax=hpmax,
        hp_frac=hp_frac,
        str=strength,
        str_pct=str_pct,
        hunger=hunger,
        cap=cap,
        est_nutrition=None,
        carried_food_nut=0,
        food_runway_nut=0.0,
        carried_tins=0,
        prayer_count=0,
        prayer_failed=False,
        prayer_gap=turns,
        has_excal=False,
        has_mithril=False,
        has_pick=False,
        heal_pots=0,
        atk_wands=0,
        has_unihorn=False,
        has_elb_burner=False,
        weapon_eroded=0,
        wielded_enchant=None,
        has_poison_res=False,
        known_intrinsics=[],
    )

    if agent is None:
        snap['p_win_44'] = round(score_entry_44(snap, model='core'), 4)
        snap['p_win_44_mono8'] = round(score_entry_44(snap, model='mono8'), 4)
        return snap

    try:
        from autoascend.item import Item as _Item, flatten_items as _flat_it
        _item_cursed = getattr(_Item, 'CURSED', 1)
        try:
            from autoascend.item.item import _text_erosion as _erosion_fn
        except Exception:
            _erosion_fn = _fallback_erosion
        try:
            import nle.nethack as _nh
            _wand_cls = _nh.WAND_CLASS
        except Exception:
            _wand_cls = None

        inv = getattr(agent, 'inventory', None)
        all_items = list(_flat_it(inv.items)) if inv is not None and getattr(inv, 'items', None) is not None else []
        txts = [str(getattr(i, 'text', '') or '') for i in all_items]

        snap['has_excal'] = any('Excalibur' in t for t in txts)
        snap['has_mithril'] = any('mithril' in t.lower() for t in txts)
        snap['has_pick'] = any('pick-axe' in t or 'mattock' in t for t in txts)

        heal_pots = 0
        atk_wands = 0
        carried_tins = 0
        has_unihorn = False
        has_elb_burner = False
        weapon_eroded = 0
        wielded_enchant = None

        for it, txt in zip(all_items, txts):
            is_unamb = False
            try:
                is_unamb = bool(getattr(it, 'is_unambiguous', lambda: False)())
            except Exception:
                is_unamb = False
            obj = getattr(it, 'object', None) if is_unamb else None
            oname = getattr(obj, 'name', '') if obj is not None else ''
            cnt = int(getattr(it, 'count', 1) or 1)

            is_empty_wand = False
            if _wand_cls is None or getattr(it, 'category', None) == _wand_cls:
                try:
                    is_empty_wand = bool(
                        (inv is not None and callable(getattr(inv, 'is_known_empty', None)) and inv.is_known_empty(it))
                        or getattr(it, 'comment', '') == 'EMPT'
                        or (callable(getattr(it, 'has_known_empty_charges', None)) and it.has_known_empty_charges())
                    )
                except Exception:
                    is_empty_wand = False

            if oname in ('healing', 'extra healing', 'full healing'):
                heal_pots += cnt
            elif oname in ('death', 'fire', 'cold', 'lightning', 'magic missile', 'striking', 'sleep'):
                if (_wand_cls is None or getattr(it, 'category', None) == _wand_cls) and not is_empty_wand:
                    atk_wands += 1
            elif oname == 'tin':
                carried_tins += cnt

            if oname == 'unicorn horn' or 'unicorn horn' in txt.lower():
                buc = getattr(it, 'status', None)
                t_low = txt.lower()
                is_cursed = (buc == _item_cursed) or ('cursed' in t_low and 'uncursed' not in t_low)
                if not is_cursed:
                    has_unihorn = True

            if oname == 'athame' or 'athame' in txt.lower():
                has_elb_burner = True
            elif oname in ('fire', 'lightning', 'digging'):
                if (_wand_cls is None or getattr(it, 'category', None) == _wand_cls) and not is_empty_wand:
                    has_elb_burner = True

            if _WIELDED_RE.search(txt):
                weapon_eroded = max(weapon_eroded, int(_erosion_fn(txt) or 0))
                mod = getattr(it, 'modifier', None)
                if mod is not None:
                    wielded_enchant = int(mod)

        snap['heal_pots'] = heal_pots
        snap['atk_wands'] = atk_wands
        snap['carried_tins'] = carried_tins
        snap['has_unihorn'] = has_unihorn
        snap['has_elb_burner'] = has_elb_burner
        snap['weapon_eroded'] = weapon_eroded
        snap['wielded_enchant'] = wielded_enchant

        # Prayer state
        snap['prayer_count'] = int(getattr(agent, 'prayer_count', 0) or 0)
        snap['prayer_failed'] = bool(getattr(agent, 'prayer_failed', False))
        lpt = getattr(agent, 'last_prayer_turn', None)
        snap['prayer_gap'] = int(turns - int(lpt)) if lpt is not None else int(turns)

        # Nutrition & carried food runway (read-only)
        try:
            nut = agent.nutrition()
            if nut is not None:
                snap['est_nutrition'] = round(float(nut), 1)
        except Exception:
            pass
        try:
            cf = int(agent.carried_food_nutrition())
            snap['carried_food_nut'] = cf
        except Exception:
            cf = 0
        est_n = snap['est_nutrition']
        snap['food_runway_nut'] = round((float(est_n) if est_n is not None else 0.0) + float(cf), 1)

        # Publicly observed passive intrinsics
        try:
            ch = getattr(agent, 'character', None)
            intr = set()
            if ch is not None:
                if hasattr(ch, 'known_passive_intrinsics'):
                    intr |= set(ch.known_passive_intrinsics())
                if getattr(ch, 'telepathic', False):
                    intr.add('telepathy')
            snap['known_intrinsics'] = sorted(intr)
            snap['has_poison_res'] = 'poison resistance' in intr
        except Exception:
            pass
    except Exception:
        pass

    snap['p_win_44'] = round(score_entry_44(snap, model='core'), 4)
    snap['p_win_44_mono8'] = round(score_entry_44(snap, model='mono8'), 4)
    return snap


def summarize_entry_44(results: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute ESWR and 4:4 arrival/kit/food-runway guardrail metrics across episodes."""
    rows = list(results)
    n = len(rows)
    if n == 0:
        return {}

    snaps: List[Dict[str, Any]] = []
    for r in rows:
        if not r.get('entered_soko'):
            continue
        s = r.get('soko_entry_44')
        if isinstance(s, dict):
            snaps.append(s)
        else:
            # Fallback for legacy --stop-at-44 records without nested soko_entry_44
            snaps.append(dict(
                turns=r.get('turns', 0),
                xl=r.get('xl', 1),
                ac=r.get('end_ac', 10),
                hp=r.get('end_hp', 0),
                hpmax=r.get('end_hpmax', 1),
                hp_frac=max(0.0, min(1.0, float(r.get('end_hp', 0) or 0) / max(1.0, float(r.get('end_hpmax', 1) or 1)))),
                has_excal=bool(r.get('has_excal')),
                has_mithril=bool(r.get('has_mithril')),
                has_pick=bool(r.get('has_pick')),
                heal_pots=int(r.get('heal_pots', 0) or 0),
                atk_wands=int(r.get('atk_wands', 0) or 0),
                prayer_failed=bool(r.get('prayer_failed')),
                est_nutrition=r.get('est_nutrition'),
                carried_food_nut=r.get('carried_food_nut'),
                food_runway_nut=r.get('food_runway_nut'),
                prayer_gap=r.get('prayer_gap'),
                weapon_eroded=r.get('weapon_eroded'),
                has_unihorn=r.get('has_unihorn'),
                has_elb_burner=r.get('has_elb_burner'),
                has_poison_res=r.get('has_poison_res'),
                p_win_44=score_entry_44(r, model='core'),
                p_win_44_mono8=score_entry_44(r, model='mono8'),
            ))

    enter = len(snaps)
    if enter == 0:
        return dict(eswr_pct=0.0, eswr_mono8_pct=0.0, eswr_mean_conv_pct=0.0)

    p_core = [float(s.get('p_win_44', score_entry_44(s, model='core'))) for s in snaps]
    p_mono8 = [float(s.get('p_win_44_mono8', score_entry_44(s, model='mono8'))) for s in snaps]

    out: Dict[str, Any] = dict(
        eswr_pct=round(100.0 * sum(p_core) / n, 2),
        eswr_mono8_pct=round(100.0 * sum(p_mono8) / n, 2),
        eswr_mean_conv_pct=round(100.0 * float(np.mean(p_core)), 2),
        arr44_median_turn=int(np.median([int(s.get('turns', 0) or 0) for s in snaps])),
        arr44_median_xl=float(np.median([float(s.get('xl', 1) or 1) for s in snaps])),
        arr44_median_ac=float(np.median([float(s.get('ac', 10)) for s in snaps])),
        arr44_mean_ac=round(float(np.mean([float(s.get('ac', 10)) for s in snaps])), 2),
        arr44_mean_hp_frac=round(float(np.mean([float(s.get('hp_frac', 1.0)) for s in snaps])), 3),
        arr44_excal_pct=round(100.0 * sum(1 for s in snaps if s.get('has_excal')) / enter, 1),
        arr44_mithril_pct=round(100.0 * sum(1 for s in snaps if s.get('has_mithril')) / enter, 1),
        arr44_pick_pct=round(100.0 * sum(1 for s in snaps if s.get('has_pick')) / enter, 1),
        arr44_pf_pct=round(100.0 * sum(1 for s in snaps if s.get('prayer_failed')) / enter, 1),
        arr44_mean_pots=round(float(np.mean([int(s.get('heal_pots', 0) or 0) for s in snaps])), 2),
        arr44_mean_wands=round(float(np.mean([int(s.get('atk_wands', 0) or 0) for s in snaps])), 2),
    )

    cf_vals = [float(s['carried_food_nut']) for s in snaps if s.get('carried_food_nut') is not None]
    if cf_vals:
        out['arr44_mean_carried_food_nut'] = int(round(float(np.mean(cf_vals))))
        out['arr44_median_carried_food_nut'] = int(round(float(np.median(cf_vals))))
        out['arr44_low_food_pct'] = round(100.0 * sum(1 for v in cf_vals if v < 400.0) / len(cf_vals), 1)
        out['arr44_heavy_food_pct'] = round(100.0 * sum(1 for v in cf_vals if v >= 1200.0) / len(cf_vals), 1)
        out['arr44_zero_food_pct'] = round(100.0 * sum(1 for v in cf_vals if v <= 0.0) / len(cf_vals), 1)

    str_vals = [int(s['str']) for s in snaps if s.get('str') is not None and int(s['str']) > 0]
    if str_vals:
        out['arr44_mean_str'] = round(float(np.mean(str_vals)), 2)
        out['arr44_str18_pct'] = round(100.0 * sum(1 for v in str_vals if v >= 18) / len(str_vals), 1)

    rw_vals = [float(s['food_runway_nut']) for s in snaps if s.get('food_runway_nut') is not None]
    if rw_vals:
        out['arr44_mean_food_runway_nut'] = int(round(float(np.mean(rw_vals))))
        out['arr44_low_runway_pct'] = round(100.0 * sum(1 for v in rw_vals if v < 900.0) / len(rw_vals), 1)

    nut_vals = [float(s['est_nutrition']) for s in snaps if s.get('est_nutrition') is not None]
    if nut_vals:
        out['arr44_mean_est_nutrition'] = int(round(float(np.mean(nut_vals))))

    pg_vals = [float(s['prayer_gap']) for s in snaps if s.get('prayer_gap') is not None]
    if pg_vals:
        out['arr44_mean_prayer_gap'] = int(round(float(np.mean(pg_vals))))
        out['arr44_hot_prayer_pct'] = round(100.0 * sum(1 for v in pg_vals if v < 900.0) / len(pg_vals), 1)

    er_vals = [int(s['weapon_eroded']) for s in snaps if s.get('weapon_eroded') is not None]
    if er_vals:
        out['arr44_eroded_weapon_pct'] = round(100.0 * sum(1 for v in er_vals if v > 0) / len(er_vals), 1)

    uh_vals = [bool(s['has_unihorn']) for s in snaps if s.get('has_unihorn') is not None]
    if uh_vals:
        out['arr44_unihorn_pct'] = round(100.0 * sum(uh_vals) / len(uh_vals), 1)

    eb_vals = [bool(s['has_elb_burner']) for s in snaps if s.get('has_elb_burner') is not None]
    if eb_vals:
        out['arr44_elb_burner_pct'] = round(100.0 * sum(eb_vals) / len(eb_vals), 1)

    pr_vals = [bool(s['has_poison_res']) for s in snaps if s.get('has_poison_res') is not None]
    if pr_vals:
        out['arr44_poison_res_pct'] = round(100.0 * sum(pr_vals) / len(pr_vals), 1)

    tp_vals = ['telepathy' in (s.get('known_intrinsics') or ()) for s in snaps if s.get('known_intrinsics') is not None]
    if tp_vals:
        out['arr44_telepathy_pct'] = round(100.0 * sum(tp_vals) / len(tp_vals), 1)

    return out


def format_guardrail_bar(summary: Dict[str, Any]) -> str:
    """Compact one-line guardrail printout for --stop-at-44 and full runs."""
    s44 = summary.get('entered_soko_pct', 0.0)
    eswr = summary.get('eswr_pct', 0.0)
    conv = summary.get('eswr_mean_conv_pct', 0.0)
    ac = summary.get('arr44_mean_ac', 0.0)
    excal = summary.get('arr44_excal_pct', 0.0)
    parts = [
        f's44={s44:.1f}%',
        f'ESWR={eswr:.2f}% (conv={conv:.1f}%)',
        f'AC={ac:+.2f} Excal={excal:.1f}%',
    ]
    if 'arr44_mean_str' in summary:
        parts.append(f"Str={summary['arr44_mean_str']:.1f} (>=18:{summary.get('arr44_str18_pct', 0.0):.0f}%)")
    if 'arr44_mean_carried_food_nut' in summary:
        parts.append(
            f"food_pack={summary['arr44_mean_carried_food_nut']} "
            f"(0:{summary.get('arr44_zero_food_pct', 0.0):.0f}%, >=1200:{summary.get('arr44_heavy_food_pct', 0.0):.0f}%)"
        )
    if 'arr44_mean_prayer_gap' in summary:
        parts.append(
            f"pray_gap={summary['arr44_mean_prayer_gap']} (hot<900:{summary.get('arr44_hot_prayer_pct', 0.0):.1f}%)"
        )
    return '[4:4 GUARDRAIL] ' + ' | '.join(parts)
