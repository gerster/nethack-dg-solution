"""(ours, 2026-09-30, David: make the bot intelligent about strategy) JF_BRAIN: Gemini as the strategist.

At meaningful moments (a new level, every BRAIN_EVERY turns, HP under half) Gemini gets the full context -- playbooks,
wiki, the game journal with the bot's map memory, screen, recent log, inventory -- and returns a PLAN:
  goal          continue | rest | go_up | go_down | dive_now | skip_milestone
  rest_below_pct  the HP % the Elbereth-rest logic uses from now on
  item_actions  up to 3 actions from a menu this code can execute
  reason        written to the journal, so the next call knows why
The existing bot is the hands: the goal is carried out with its primitives; 'continue' leaves the route in charge.
"""
import os

import nle.nethack as nh
from nle.nethack import actions as A

from . import gemini_consult, utils
from .exceptions import AgentPanic
from .glyph import G
from .level import Level

GOALS = ['continue', 'rest', 'go_up', 'go_down', 'dive_now', 'skip_milestone']


def item_menu(agent, soko_done, in_soko):
    opts = {}
    etested = agent.__dict__.setdefault('_brain_etested', set())
    for i in agent.inventory.items:
        try:
            L = agent.inventory.items.get_letter(i)
        except Exception:  # noqa: BLE001
            continue
        t = f'{L} ({i.text[:50]})'
        cat = i.category
        if cat == nh.WAND_CLASS and not i.is_unambiguous() and i.glyphs[0] not in etested and \
                i.glyphs[0] not in agent.inventory.item_manager._already_engraved_glyphs and agent.can_engrave():
            opts[f'engrave-test {t}'] = ('etest', i)
        elif cat in (nh.RING_CLASS, nh.AMULET_CLASS):
            opts[f'{"remove" if i.equipped else "put on"} {t}'] = ('remove' if i.equipped else 'puton', i)
        elif cat == nh.SCROLL_CLASS and soko_done and not in_soko:
            opts[f'read {t}'] = ('read', i)
        elif cat == nh.POTION_CLASS:
            opts[f'quaff {t}'] = ('quaff', i)
        elif cat == nh.ARMOR_CLASS:
            opts[f'{"take off" if i.equipped else "wear"} {t}'] = ('takeoff' if i.equipped else 'wear', i)
        elif cat == nh.FOOD_CLASS and agent.blstats.hunger_state >= 2:   # 2 = Hungry (1 is Not Hungry: dev89luna ate its reserve)
            opts[f'eat {t}'] = ('eat', i)
    if agent.blstats.hunger_state >= 3 or agent.blstats.hitpoints < agent.blstats.max_hitpoints / 7:
        opts['pray'] = ('pray', None)
    return opts


def do_item(agent, verb, item):
    letter = agent.inventory.items.get_letter(item) if item is not None else None
    if verb == 'etest':
        agent.__dict__.setdefault('_brain_etested', set()).add(item.glyphs[0])
        im = agent.inventory.item_manager
        with agent.atom_operation():
            types = agent.inventory._engrave_single_wand(item)
        if types is not None:
            im._glyph_to_possible_wand_types[item.glyphs[0]] = types
            im._already_engraved_glyphs.add(item.glyphs[0])
            im.possible_objects_from_glyph(item.glyphs[0])
    elif verb == 'puton':
        def _put():
            if 'What do you want to put on' in (agent.single_message or ''):
                yield letter
            if 'ring-finger' in (agent.single_message or '') or 'right or left' in (agent.single_message or ''):
                yield 'r'
        agent.step(A.Command.PUTON, _put())
    elif verb == 'remove':
        def _rem():
            if 'What do you want to remove' in (agent.single_message or ''):
                yield letter
        agent.step(A.Command.REMOVE, _rem())
    elif verb == 'read':
        with agent.atom_operation():
            agent.step(A.Command.READ)
            agent.type_text(letter)
    elif verb == 'quaff':
        agent.inventory.quaff(item)
    elif verb == 'wear':
        agent.inventory.wear(item)
    elif verb == 'takeoff':
        agent.inventory.takeoff(item)
    elif verb == 'eat':
        agent.inventory.eat(item)
    elif verb == 'pray':
        agent.pray()
    agent.log(f'BRAIN item {verb} {getattr(item, "text", "")!r}: {(agent.message or "")[:100]!r}')


def think(agent, why):
    """Ask for a plan; store it on agent._brain_plan. Returns the plan or None."""
    from .global_logic import Milestone
    # (2026-09-30, David) Gemini must see the real inventory: re-read it from the game first (no game time)
    try:
        agent.inventory.items.update(force=True)
    except (AgentPanic, AssertionError) as e:
        agent.log(f'BRAIN inventory refresh failed: {e}'[:120])
    gl = agent.global_logic
    lv = agent.current_level()
    soko_done = int(gl.milestone) > int(Milestone.SOLVE_SOKOBAN)
    in_soko = lv.dungeon_number == Level.SOKOBAN
    menu = item_menu(agent, soko_done, in_soko)
    from . import dive_logic
    prev = getattr(agent, '_brain_plan', None)
    situation = (f'Why you are asked now: {why}. Current milestone: {gl.milestone.name}; diving: {gl.dive.diving}; '
                 f'turn {agent.blstats.time}. Current rest_below_pct: {int(dive_logic.ELBERETH_REST_BELOW * 100)}. '
                 f'Previous plan: {prev and {k: prev[k] for k in ("goal", "rest_below_pct", "reason") if k in prev}}. '
                 'Return the plan for the next segment of the game. Prefer "continue" unless there is a concrete '
                 'reason (low HP -> rest; a level too dangerous for our XL -> go_up; the route is stalling -> '
                 'skip_milestone or dive_now). Item actions only when they clearly help now.')
    prompt = ('You are the strategist for a NetHack 3.6.7 bot. The bot executes; you decide the plan. Use the facts '
              'below (checked in the game source) and the exact state.\n\n' +
              gemini_consult.context(agent, ['strategy', 'items', 'danger', 'sokoban'],
                                     refs=['Valkyrie.txt', 'Prayer.txt']) +
              f'\n\n## Situation\n{situation}\n\n## Item action menu (use these strings exactly)\n' +
              '\n'.join(f'- {o}' for o in menu))
    schema = {'type': 'OBJECT', 'properties': {
        'goal': {'type': 'STRING', 'enum': GOALS},
        'rest_below_pct': {'type': 'INTEGER'},
        # no enum: the schema is part of the cached prefix, and the menu changes every call (dev89luna cached 6%);
        # anything not on the menu is dropped below
        'item_actions': {'type': 'ARRAY', 'items': {'type': 'STRING'}},
        'reason': {'type': 'STRING'}}, 'required': ['goal', 'rest_below_pct', 'item_actions', 'reason']}
    ans = gemini_consult.call(agent, prompt, schema, 'brain', thinking=2048)
    if not ans:
        return None
    plan = {'goal': ans.get('goal', 'continue'), 'rest_below_pct': max(20, min(80, int(ans.get('rest_below_pct', 40)))),
            'items': [a for a in ans.get('item_actions', [])[:3] if a in menu], 'reason': (ans.get('reason') or '')[:300],
            't': agent.blstats.time, 'menu': menu, 'why': why}
    agent._brain_plan = plan
    agent.log(f'BRAIN plan ({why}): goal={plan["goal"]} rest<{plan["rest_below_pct"]}% items={plan["items"]} '
              f'-- {plan["reason"]} (prompt {len(prompt)} chars)')
    dive_logic.ELBERETH_REST_BELOW = plan['rest_below_pct'] / 100
    return plan


def triggers(agent):
    """Why the brain should think now, or None."""
    bl = agent.blstats
    st = agent.__dict__.setdefault('_brain_state', {'levels': set(), 't': -10**6, 'hp_t': -10**6})
    key = agent.current_level().key()
    why = None
    if key not in st['levels']:
        st['levels'].add(key)
        why = f'arrived on level {int(key[0])}:{int(key[1])}'
    elif bl.hitpoints < 0.5 * bl.max_hitpoints and bl.time - st['hp_t'] >= 200:
        st['hp_t'] = bl.time
        why = f'HP down to {bl.hitpoints}/{bl.max_hitpoints}'
    elif bl.time - st['t'] >= int(os.environ.get('JF_BRAIN_EVERY', 1000)):
        why = f'{bl.time - st["t"]} turns since the last plan' if st['t'] > 0 else 'start of the game'
    if why is not None:
        st['t'] = bl.time        # every plan resets the timer (dbg70: never reset -> a Gemini call every step)
    return why


def execute_goal(agent):
    """One step of the plan's goal. True: acted; False: nothing to do (goal finished or 'continue')."""
    plan = getattr(agent, '_brain_plan', None)
    if not plan or plan['goal'] == 'continue':
        return False
    bl = agent.blstats
    goal = plan['goal']
    gl = agent.global_logic
    if goal == 'rest':
        if bl.hitpoints >= 0.9 * bl.max_hitpoints or bl.time - plan['t'] > 400 or bl.hunger_state >= 3:
            plan['goal'] = 'continue'
            agent.log('BRAIN rest done')
            return False
        if (agent.inventory.engraving_below_me or '').lower() != 'elbereth' and agent.can_engrave():
            agent.engrave('Elbereth')
        else:
            agent.search()
        return True
    if goal in ('go_up', 'go_down'):
        lv = agent.current_level()
        grp = G.STAIR_UP if goal == 'go_up' else G.STAIR_DOWN
        stairs = [(int(y), int(x)) for y, x in zip(*utils.isin(lv.objects, grp).nonzero())]
        dis = agent.bfs()
        stairs = [s for s in stairs if dis[s] >= 0]
        if not stairs or bl.time - plan['t'] > 600:
            plan['goal'] = 'continue'
            agent.log(f'BRAIN {goal}: no reachable stairs known -- back to the route')
            return False
        target = min(stairs, key=lambda s: dis[s])
        if (bl.y, bl.x) != target:
            agent.go_to(*target)
            return True
        plan['goal'] = 'continue'
        agent.direction('<' if goal == 'go_up' else '>')
        return True
    if goal == 'dive_now':
        plan['goal'] = 'continue'
        if not gl.dive.diving:
            gl.dive.diving = True
            gl.dive.dive_start_turn = bl.time
            gl.dive.rescue = False
            agent.log('BRAIN dive_now: the dive starts')
        return False
    if goal == 'skip_milestone':
        plan['goal'] = 'continue'
        from .global_logic import Milestone
        if gl.milestone < Milestone.GO_DOWN:
            old = gl.milestone
            gl.milestone = Milestone(int(gl.milestone) + 1)
            agent.log(f'BRAIN skip_milestone: {old.name} -> {gl.milestone.name}')
            raise AgentPanic('brain: milestone skipped')
        return False
    return False
