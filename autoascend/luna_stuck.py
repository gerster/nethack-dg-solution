"""(ours, 2026-09-30, David: 'Luna can basically do all of this') JF_LUNA_STUCK: the LLM handles the moments the rules
can't. Called just before the bot gives up a Sokoban level (_soko_drop): Luna gets the full context (playbooks,
journal + map memory, screen, recent log and messages, inventory) plus why we are about to give up, and picks ONE
concrete action from a menu this code can execute. After it acts, the drop is held for LUNA_HOLD turns so the bot's
own logic can use the change (a dead blocker, a revealed mimic); at most LUNA_STUCK_MAX consults per level.
"""
import os

from nle.nethack import actions as A

from . import gemini_consult
from .exceptions import AgentPanic

DIRS = ['n', 's', 'e', 'w', 'ne', 'nw', 'se', 'sw']
OFF = {'n': (-1, 0), 's': (1, 0), 'e': (0, 1), 'w': (0, -1), 'ne': (-1, 1), 'nw': (-1, -1), 'se': (1, 1), 'sw': (1, -1)}
ACTIONS = ['throw', 'zap', 'apply', 'fight', 'walk', 'engrave_elbereth', 'read', 'quaff', 'search', 'give_up']
SCHEMA = {'type': 'OBJECT', 'properties': {
    'action': {'type': 'STRING', 'enum': ACTIONS},
    'item_letter': {'type': 'STRING'},
    'direction': {'type': 'STRING', 'enum': DIRS + ['none']},
    'reason': {'type': 'STRING'}}, 'required': ['action', 'item_letter', 'direction', 'reason']}


def _item(agent, letter):
    for i in agent.inventory.items:
        try:
            if agent.inventory.items.get_letter(i) == letter:
                return i
        except Exception:  # noqa: BLE001
            continue
    return None


def consult(agent, why):
    """One Luna decision + its execution. True: acted (the caller holds the drop); False: give up as planned."""
    lv = agent.current_level().key()
    st = agent.__dict__.setdefault('_luna_stuck', {})
    n = st.get(lv, 0)
    if n >= int(os.environ.get('JF_LUNA_STUCK_MAX', 8)):
        return False
    st[lv] = n + 1
    try:
        agent.inventory.items.update(force=True)
    except (AgentPanic, AssertionError):
        pass
    inv = []
    for i in agent.inventory.items:
        try:
            inv.append(f'{agent.inventory.items.get_letter(i)} - {i.text}')
        except Exception:  # noqa: BLE001
            pass
    msgs = [m for m in agent._message_history[-40:] if m and m.strip()]
    situation = (
        f'The bot is about to GIVE UP this Sokoban level (dungeon:level {int(lv[0])}:{int(lv[1])}; level 1 is the top '
        f'with the prize behind the zoo). Reason: {why}. This is consult {n + 1} of at most '
        f'{os.environ.get("JF_LUNA_STUCK_MAX", 8)} on this level. Look at the screen, the map memory, the recent log '
        'and the game messages, work out what is really blocking progress (a monster hidden behind a boulder, a '
        'disguised mimic, a sleeping monster in a corridor, ...), and choose ONE action that is most likely to unblock '
        'it. Thrown objects and wand rays pass over boulders (zap.c bhit/buzz; only a heavy iron ball stops), striking '
        'and force bolt and a pick-axe break the boulder they hit (Luck -1 and one boulder fewer: only if a spare '
        'boulder exists). Never zap digging down, teleport or polymorph at the boulder. Directions are compass '
        'directions from the @ (n = up the screen). Choose give_up only if nothing on the menu can help.\n\n'
        '## Recent game messages (oldest first)\n' + '\n'.join(msgs[-30:]) +
        '\n\n## Inventory (letter - item)\n' + '\n'.join(inv) +
        '\n\n## Actions\n- throw: throw item_letter toward direction\n- zap: zap wand item_letter toward direction\n'
        '- apply: apply item_letter (pick-axe digs toward direction; whistle/horn: direction none)\n'
        '- fight: force-fight (F) the square in direction\n- walk: one step in direction\n'
        '- engrave_elbereth\n- read / quaff: item_letter\n- search: wait 5 turns\n- give_up')
    prompt = ('You are the problem solver for a NetHack 3.6.7 bot (a lawful dwarven Valkyrie). The scripted bot is stuck '
              'and is about to abandon this level. Use the facts below (checked in the game source) and the exact state.'
              '\n\n' + gemini_consult.context(agent, ['sokoban', 'items', 'danger']) + f'\n\n## Situation\n{situation}')
    ans = gemini_consult.call(agent, prompt, SCHEMA, 'stuck', thinking=2048, timeout=60)
    if not ans:
        return False
    act, letter, d = ans.get('action'), (ans.get('item_letter') or '').strip()[:1], ans.get('direction')
    agent.log(f'LUNA_STUCK ({why[:80]}) -> {act} {letter} {d}: {(ans.get("reason") or "")[:240]}')
    if act == 'give_up' or act not in ACTIONS:
        return False
    item = _item(agent, letter) if letter else None
    bl = agent.blstats
    try:
        if act in ('throw', 'zap', 'apply', 'read', 'quaff') and item is None:
            agent.log(f'LUNA_STUCK: no item {letter!r}')
            return True
        if act == 'throw' and d in DIRS:
            agent.fire(item, d)
        elif act == 'zap' and d in DIRS:
            agent.zap(item, d)
        elif act == 'apply':
            with agent.atom_operation():
                agent.step(A.Command.APPLY)
                agent.type_text(letter)
                if d in DIRS and 'direction' in (agent.message or '').lower():
                    agent.direction(d)
        elif act == 'fight' and d in DIRS:
            with agent.atom_operation():
                agent.step(A.Command.FIGHT)
                agent.direction(d)
        elif act == 'walk' and d in DIRS:
            dy, dx = OFF[d]
            agent.move(int(bl.y) + dy, int(bl.x) + dx)
        elif act == 'engrave_elbereth':
            agent.engrave('Elbereth')
        elif act == 'read':
            with agent.atom_operation():
                agent.step(A.Command.READ)
                agent.type_text(letter)
        elif act == 'quaff':
            agent.inventory.quaff(item)
        else:
            agent.search(5)
    except (AgentPanic, AssertionError) as e:
        agent.log(f'LUNA_STUCK action failed: {str(e)[:120]}')
    agent.log(f'LUNA_STUCK result: {(agent.message or "")[:160]!r}')
    return True
