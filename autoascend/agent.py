import contextlib
import os
import re
import sys
from collections import namedtuple, Counter, defaultdict
from functools import partial

import nle.nethack as nh
import numpy as np
from nle.nethack import actions as A

from . import combat
from . import objects as O
from . import jf_config, jf_log, jf_scenario
from . import power
from . import utils
from .character import Character
from .command_protocol import at_command_boundary as _at_command_boundary, \
    detection_view_finished as _detection_view_finished
from .exceptions import AgentPanic, AgentFinished, AgentChangeStrategy, RouteUnavailable
from .exploration_logic import ExplorationLogic
from .global_logic import GlobalLogic, Milestone
from .glyph import MON, C, Hunger, G, SHOP, SS
from .item import Item, flatten_items
from .item.hunger import before_hunger_prayer_meal as _before_hunger_prayer_meal, initial_food_refill_due as _initial_food_refill_due
from .item.inventory import Inventory
from .item_id_equipment_intent import observe as _observe_equipment_intent
from .item_id_hero_context import observe as _observe_attributes
from .level import Level
from .calm_ownership import legacy_allowed
from .monster_tracker import MonsterTracker, disappearance_mask
from .ranged_knowledge import observe as _observe_zaps
from .rust_exit_recovery import permitted_cell as _rust_permitted_cell
from .shop_regions import update as _shop_regions_update
from .soko_prize import observe as _observe_soko_prize
from .stats_logger import StatsLogger
from .strategy import Strategy


def _edit_distance(s1: str, s2: str) -> int:
    """Standard Levenshtein edit distance (replaces slow 1.5s `import nltk`)."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, 1):
        curr = [i]
        for j, c2 in enumerate(s2, 1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (c1 != c2)))
        prev = curr
    return prev[-1]

BLStats = namedtuple('BLStats',
                     'x y strength_percentage strength dexterity constitution intelligence wisdom charisma score hitpoints max_hitpoints depth gold energy max_energy armor_class monster_level experience_level experience_points time hunger_state carrying_capacity dungeon_number level_number prop_mask alignment')


class Agent:
    def __init__(self, env, seed=0, verbose=False, panic_on_errors=False):
        self.env = env
        self.verbose = verbose
        # (ours) JF_BOT_SEED: a different bot RNG on the same game seeds -- an A/A' that diverges like a real change
        self.rng = np.random.RandomState(int(os.environ.get("JF_BOT_SEED", seed)))
        self.panic_on_errors = panic_on_errors
        self.all_panics = []

        self.on_update = []
        self.levels = {}
        self.score = 0
        self.step_count = 0
        self._observation = None  # this should be used in additional_action_iterator generators
        # single_{message,popup} should be used in additional_action_itertator generators.
        # (non-single) message & popup contain cummulated content
        self.message = self.single_message = ''
        self.popup = self.single_popup = []
        self._message_history = []
        self.cursor_pos = (0, 0)
        self.last_observation = None

        self._last_pet_seen = 0
        self._corpse_debug_pos = None
        self._faint_msg_turn = None    # FAINT_MEASURE_FIX: turn of the screen that first showed a faint
        self._paralysis_end_turn = -10 ** 9   # STARVE_UNMEASURED_GAP: turn of the last 'You can move again'
        self._attack_ctx = None       # (turn, melee target, throw direction, origin, glyphs before) CORPSE_TRACK

        self.inventory = Inventory(self)
        self.character = Character(self)
        self.exploration = ExplorationLogic(self)
        self.global_logic = GlobalLogic(self)
        self.monster_tracker = MonsterTracker(self)

        self.last_bfs_dis = None
        self.last_bfs_step = None
        self._cur_level_bl = None
        self._cur_level_obj = None
        self._update_cycle_id = 0
        self._in_update_cycle = False
        self._bfs_cycle_cache = None
        # Cache static diagnostic/runner env flags once per episode (avoids ~500k os.environ lookups)
        self._env_step_trace = os.environ.get("JF_STEP_TRACE")
        self._env_screen_at = os.environ.get("JF_SCREEN_AT")
        self._env_stack_trace = os.environ.get("JF_STACK_TRACE")
        self._env_pack_food_trace = os.environ.get('JF_PACK_FOOD_TRACE') == '1'
        self._env_inact_trace = os.environ.get("JF_INACT_TRACE") == "1"
        self._env_danger_capture = os.environ.get('JF_DANGER_CAPTURE') == '1'
        self._env_fast_train = os.environ.get('JF_FAST_TRAIN') == '1'
        self._env_tactical_log_dir = os.environ.get('JF_TACTICAL_LOG_DIR') or ''
        self._env_path_failure_trace = os.environ.get('JF_PATH_FAILURE_TRACE') == '1'
        self._env_log_events = os.environ.get("JF_LOG_EVENTS") == "1"
        self._env_nutrition = os.environ.get("JF_NUTRITION") == "1"
        self._env_eat_satiated = os.environ.get("JF_EAT_SATIATED") == "1"
        self._env_eat_trace = os.environ.get("JF_EAT_TRACE") == "1"
        self._env_post_pray_escape = os.environ.get("JF_POST_PRAY_ESCAPE") == "1"
        self._env_feye_ignore = os.environ.get("JF_FEYE_IGNORE") == "1"
        self._env_escdiag = os.environ.get('JF_ESCDIAG') == '1'
        self._env_unload_debug = bool(os.environ.get('JF_UNLOAD_DEBUG'))
        self._env_arrange_fix = os.environ.get("JF_ARRANGE_FIX") == "1"
        self._env_trip_escape = os.environ.get("JF_TRIP_ESCAPE") == "1"
        self._env_soko_find = os.environ.get("JF_SOKO_FIND") == "1"
        self._env_soko_nav = os.environ.get("JF_SOKO_NAV") == "1"
        self._env_soko_return = os.environ.get("JF_SOKO_RETURN") == "1"
        self._env_brain = os.environ.get("JF_BRAIN") == "1"
        self._env_gemini_danger = os.environ.get("JF_GEMINI_DANGER") == "1"
        self._env_tactics = os.environ.get("JF_TACTICS") == "1"
        self._env_gemini_items = os.environ.get("JF_GEMINI_ITEMS") == "1"
        self._env_no_dig = os.environ.get("JF_NO_DIG") == "1"
        self._env_nodig_no_hunt = os.environ.get("JF_NODIG_NO_HUNT") == "1"
        self.last_prayer_turn = None
        self._last_prayer_left_hungry_turn = None
        self.prayer_hold_until = -1
        self._fainting_since = None   # turn Fainting was first seen (jf_config.STARVE_CLOCK)
        self._weak_since = None       # turn Weak was first seen (jf_config.THREAT_PRAYER_GAP)
        self._faint_measure = None    # (turn, uhunger estimate) from the last faint's length
        self._pray_reason = None      # which rule asked for the next prayer (logged)
        self._no_kick_until = -1      # wounded legs: no kicking until this turn
        self._last_resort_stairs_turn = -10 ** 9
        self._last_resort_dig_turn = -1   # LAST_RESORT_DIG: at most one zap per turn
        self._last_resort_zapped = set()  # LR_WAND_ONCE: glyphs of unknown wands the last resort already zapped
        self.prayer_failed = False
        self._friday13_unluck = False  # NetHack 3.6.7 allmain.c:64-68 / timeout.c:488-489: Friday 13th baseluck=-1
        self._boh_cursed = False  # BAG_OF_HOLDING: the bag showed it is cursed
        self._monk_meat_meals = 0
        self._previous_glyphs = None
        self._last_turn = -1
        self._inactivity_counter = 0
        self._pass_turn_after_error = False
        self._update_failures = {}
        self._text_prompt_escapes = 0
        self._teleport_prompt_escapes = 0
        self._suppressed_updates = {}
        self._last_panic_signature = None
        self._panic_repeats = 0
        self._random_walk_steps = 0
        self.resumed_game = False  # set by the driver when a fresh agent takes over a running game
        self._petrifying_bodies = frozenset(MON.body_from_name(n) for n in ('cockatrice', 'chickatrice'))
        self._petrifying_bodies_mons = frozenset(MON.from_name(n) for n in ('cockatrice', 'chickatrice'))
        self._wet_glyphs = frozenset({SS.S_pool, SS.S_water, SS.S_lava})
        self._is_updating_state = False

        self._no_step_calls = False

        self.turns_in_atom_operation = None
        self._atom_operation_allow_update = None

        self._is_reading_message_or_popup = False
        self._last_terrain_check = None
        self._forbidden_engrave_position = (-1, -1)

        # when (number of turn) there was last decision about allowing these actions (e.g. agent is somewhat stuck)
        self._allow_walking_through_traps_turn = -float('inf')
        self._allow_attack_all_turn = -float('inf')
        self._hb_actions = Counter()   # actions and go_to targets since the last STATUS heartbeat
        self._hb_gotos = Counter()
        self._fight_stall = None       # (turn a contactless fight began, XP then, last fight2 turn) FIGHT_STALL_TURNS
        self._fight_ignored = {}       # (level key, glyph) -> [y, x, until turn, anywhere]: monsters fight2 let go
        self._fight_moves = []         # (turn, level key, position) of fight2's consecutive moves (FIGHT_STALL_MOVES)

        self.last_cast_fail_turn = defaultdict(lambda: -float('inf'))

        self.stats_logger = StatsLogger()

    def log(self, msg):
        if jf_log.enabled():
            bl = getattr(self, 'blstats', None)
            where = f't{bl.time} d{bl.depth} {bl.dungeon_number}:{bl.level_number} xl{bl.experience_level} ' \
                    f'hp{bl.hitpoints}/{bl.max_hitpoints}' if bl is not None else 't?'
            jf_log.log(f'[s{self.step_count} {where}] {msg}')
            if msg.startswith('ITEM_ID opportunity'):
                return  # Diagnostics never displace the bot's journal/log context.
            # (2026-09-30) the last lines for the Gemini consultant's context (gemini_consult.py)
            from . import journal
            journal.note(self, msg, bl.time if bl is not None else -1)
            rl = self.__dict__.setdefault('_recent_log', [])
            rl.append(f't{bl.time if bl is not None else "?"} {msg}'[:300])
            del rl[:-80]

    @property
    def has_pet(self):
        return (self.blstats.time - self._last_pet_seen) <= 16

    @property
    def in_atom_operation(self):
        return self.turns_in_atom_operation is not None

    ######## CONVENIENCE FUNCTIONS

    @contextlib.contextmanager
    def disallow_step_calling(self):
        if self._no_step_calls:
            yield
            return

        try:
            self._no_step_calls = True
            yield
        finally:
            self._no_step_calls = False

    @contextlib.contextmanager
    def inventory_transaction(self):
        """Keep routine inventory automation out of an owned item sequence.

        Share the advisor's existing ownership flag. Engine callbacks and
        emergency actions remain enabled; nested ownership restores on unwind.
        """
        previous = getattr(self, '_haiku_item_transaction', False)
        self._haiku_item_transaction = True
        try:
            yield
        finally:
            self._haiku_item_transaction = previous

    @contextlib.contextmanager
    def atom_operation(self, allow_update=False):
        assert not self._no_step_calls
        if self.turns_in_atom_operation is not None:
            # already in an atom operation
            old_allow_update = self._atom_operation_allow_update
            if old_allow_update is None:
                self._atom_operation_allow_update = allow_update
            else:
                assert old_allow_update or not allow_update
                self._atom_operation_allow_update = old_allow_update and allow_update
            try:
                yield
            finally:
                self._atom_operation_allow_update = old_allow_update
            return

        self.turns_in_atom_operation = 0
        self._atom_operation_allow_update = allow_update
        try:
            yield
        finally:
            self.turns_in_atom_operation = None
            self._atom_operation_allow_update = None

        self.update_state()

    @contextlib.contextmanager
    def panic_if_position_changes(self):
        y, x = self.blstats.y, self.blstats.x

        def f(self):
            if (y, x) != (self.blstats.y, self.blstats.x):
                raise AgentPanic('position changed')

        fun = partial(f, self)

        self.on_update.append(fun)

        try:
            yield
        finally:
            assert fun in self.on_update
            self.on_update.pop(self.on_update.index(fun))

    @contextlib.contextmanager
    def add_on_update(self, funcs):
        self.on_update.extend(funcs)

        try:
            yield
        finally:
            for f in funcs:
                self.on_update.pop(self.on_update.index(f))

    @contextlib.contextmanager
    def context_preempt(self, conditions):
        ids = []
        id2fun = {}
        for cond in conditions:
            def f(iden, cond=cond):
                if cond():
                    raise AgentChangeStrategy(iden, cond)

            fun = partial(f, id(f))
            assert id(f) not in id2fun
            id2fun[id(f)] = fun
            ids.append(id(f))
            self.on_update.append(fun)

        outcome = None
        for i, cond in enumerate(conditions):
            if cond():
                outcome = i
                break

        def outcome_f():
            nonlocal outcome
            return outcome

        try:
            yield outcome_f

        except AgentChangeStrategy as e:
            i = e.args[0]
            if i not in id2fun:
                raise
            outcome = ids.index(i)
        finally:
            for f in id2fun.values():
                self.on_update.pop(self.on_update.index(f))

        # check if less nested ChangeStategy is present
        self.call_update_functions()

    def preempt(self, strategies, func, first_func=None, continue_after_preemption=True):
        id2fun = {}
        for strategy in strategies:
            iden = (id(id2fun), id(strategy))
            fun = strategy.build_preempt_checker(iden, AgentChangeStrategy)
            assert iden not in id2fun
            id2fun[iden] = fun

        last_turn = 0

        call_update = True

        val = None

        last_step = self.step_count
        inactivity_counter = 0
        is_first = True
        while 1:
            inactivity_counter += 1
            if self.step_count != last_step:
                last_step = self.step_count
                inactivity_counter = 0
            assert inactivity_counter < 5, 'cyclic preempt'

            iterator = None
            try:
                with self.add_on_update(list(id2fun.values())):
                    if call_update:
                        call_update = False
                        self.call_update_functions(list(id2fun.values()))

                    f = (first_func or func) if is_first else func
                    if isinstance(f, Strategy):
                        val = f.run()
                    else:
                        val = f()
                    break

            except AgentChangeStrategy as e:
                i = e.args[0]
                if i not in id2fun:
                    raise
                iterator = e.args[1]

            if iterator is not None:
                try:
                    next(iterator)
                    assert 0, iterator
                except StopIteration:
                    pass

                if not continue_after_preemption:
                    break
                if (jf_config.P30_CRITICAL_PREEMPT_V1
                        and self.current_level().dungeon_number != Level.SOKOBAN
                        and self._critically_low_hp()):
                    call_update = True

            is_first = False

        return val

    ######## UPDATE FUNCTIONS

    def on_panic(self):
        self.check_terrain(force=True)
        self.inventory.on_panic()
        self.monster_tracker.on_panic()
        self.update_state()

    @staticmethod
    def _find_marker(lines, regex=re.compile(r"(--More--|\(end\)|\(\d+ of \d+\))")):
        """ Return (line, column) of markers:
        --More-- | (end) | (X of N)
        """
        joined = ' '.join(lines)
        if '--More--' not in joined and '(end)' not in joined and ' of ' not in joined:
            return None, None
        if len(regex.findall(joined)) > 1:
            raise ValueError('Too many markers')

        result, marker_type = None, None
        for i, line in enumerate(lines):
            res = regex.findall(line)
            if res:
                assert len(res) == 1
                j = line.find(res[0])
                result, marker_type = (i, j), res[0]
                break

        if result is not None and result[1] == 1:
            result = (result[0], 0)  # e.g. for known items view
        return result, marker_type

    def get_message_and_popup(self, obs):
        """ Uses MORE action to get full popup and/or message.
        """
        if utils._FG is not None:
            fast = utils._FG.fast_tty_message_and_marker(obs['message'], obs['tty_chars'])
            if fast is not None:
                return fast

        message = bytes(obs['message']).decode().replace('\0', ' ').replace('\n', ' ').strip()
        if message.endswith('--More--'):
            # FIXME: It seems like in this case the environment doesn't expect additional input,
            #        but I'm not 100% sure, so it's too risky to change it, because it could stall everything.
            #        With the current implementation, in the worst case, we'll get "Unknown command ' '".
            message = message[:-len('--More--')]

        # assert '\n' not in message and '\r' not in message
        popup = []

        lines = [bytes(line).decode().replace('\0', ' ').replace('\n', '') for line in obs['tty_chars']]
        marker_pos, marker_type = self._find_marker(lines)

        if marker_pos is None:
            return message, popup, True

        pref = ''
        message_lines_count = 0
        if message:
            for i, line in enumerate(lines[:marker_pos[0] + 1]):
                if i == marker_pos[0]:
                    line = line[:marker_pos[1]]
                message_lines_count += 1
                pref += line.strip()

                # I'm not sure when the new line character in broken messages should be a space and when be ignored.
                # '#' character (and others) occasionally occurs at the beginning of the broken line and isn't in
                # the message. Sometimes the message on the screen lacks last '.'.
                replace_func = lambda x: ''.join((c for c in x if c.isalnum()))
                if replace_func(pref) == replace_func(message):
                    break
            else:
                if marker_pos[0] == 0:
                    elems1 = [s for s in message.split() if s]
                    elems2 = [s for s in pref.split() if s]
                    assert len(elems1) < len(elems2) and elems2[-len(elems1):] == elems1, (elems1, elems2)
                    return pref, popup, False
                raise ValueError(f"Message:\n{repr(message)}\ndoesn't match the screen:\n{repr(pref)}")

        # cut out popup
        for l in lines[message_lines_count:marker_pos[0]] + [lines[marker_pos[0]][:marker_pos[1]]]:
            l = l[marker_pos[1]:].strip()
            if l:
                popup.append(l)

        return message, popup, False

    def update_message_and_popup(self, obs):
        if self._is_reading_message_or_popup:
            message_prefix = self.message + (' ' if self.message else '')
            popup_prefix = self.popup
        else:
            message_prefix = ''
            popup_prefix = []

        self.single_message, self.single_popup, done = self.get_message_and_popup(obs)
        self.single_message = self.single_message.strip()
        self.single_popup = [p.strip() for p in self.single_popup]

        self.message = message_prefix + self.single_message
        self.popup = popup_prefix + self.single_popup
        if 'You can move again' in self.single_message:
            try:
                self._paralysis_end_turn = int(obs['blstats'][nh.NLE_BL_TIME])
            except Exception:
                pass
        # FAINT_MEASURE_FIX: the turn of the screen that first shows a faint (its --More-- comes at the faint's start)
        if 'You faint from lack of food' in self.single_message and 'You regain consciousness' not in self.single_message:
            try:
                self._faint_msg_turn = int(obs['blstats'][nh.NLE_BL_TIME])
            except Exception:
                self._faint_msg_turn = None
        return done

    _TA_SKIP = frozenset(('f', 'f2', 'wrapper', 'strategy', '<lambda>', 'run', 'preempt', 'step', 'direction', 'move',
                          'go_to', 'atom_operation', '__enter__', '__exit__', '_turn_account', 'type_text', 'search',
                          'update', 'update_state', 'gen', 'gen2'))

    def _turn_account(self, action):
        """(2026-10-09, David: 'the bot is pretty stupid about priorities') TURN_ACCOUNT: credit the game turns that pass
        between two actions to the strategy that issued the earlier one (nearest named caller), and log the cumulative
        table every 1000 turns as 'TURNS t=...'. Shows where the time goes (dances, stalls, wandering) for the
        priority redesign."""
        t = int(self.blstats.time)
        prev = getattr(self, '_ta_prev', None)
        acc = self.__dict__.setdefault('_ta', {})
        if prev is not None and t > prev[0]:
            acc[prev[1]] = acc.get(prev[1], 0) + (t - prev[0])
        owner = '?'
        for k in range(3, 16):
            try:
                n = sys._getframe(k).f_code.co_name
            except ValueError:
                break
            if n not in self._TA_SKIP:
                owner = n
                break
        self._ta_prev = (t, owner)
        mark = t // 1000
        if mark != getattr(self, '_ta_mark', 0) and acc:
            self._ta_mark = mark
            top = sorted(acc.items(), key=lambda kv: -kv[1])[:12]
            self.log(f'TURNS t={t} ' + ' '.join(f'{k}:{v}' for k, v in top))

    def step(self, action, additional_action_iterator=None):
        if self._no_step_calls:
            raise ValueError("Shouldn't call step now")

        if isinstance(action, str):
            assert len(action) == 1
            action = A.ACTIONS[A.ACTIONS.index(ord(action))]
        # Absolute public-state veto, including forced fight and kick direction
        # prompts. Never turn an inventory/ranged direction into movement.
        reason = self._floating_eye_melee_reason(action)
        if reason:
            self.log('FLOATING_EYE melee veto: ' + reason)
            action = A.Command.ESC if getattr(self, '_eye_attack_command', False) else A.Command.SEARCH
        # Inventory letters share command bytes: ammunition 'F' is not Fight.
        # cmd.c:4789-4804 interprets prefixes only at command input;
        # dothrow.c:45-57 asks separately for the projectile direction.
        native_request = (self.env.native_request()
                          if getattr(self.env, 'native_interface_enabled', False) else None)
        command_input = (native_request['kind'] == 'command' if native_request is not None
                         else self._observation is not None and not any(self._observation['misc']))
        if action in (A.Command.FIGHT, A.Command.KICK) and command_input:
            self._eye_attack_command = True
        elif getattr(self, '_eye_attack_command', False):
            self._eye_attack_command = False
        if jf_config.TURN_ACCOUNT and getattr(self, 'blstats', None) is not None:
            self._turn_account(action)
        tr = getattr(self, '_env_step_trace', None)
        if tr and getattr(self, 'blstats', None) is not None:
            t0, t1 = (int(v) for v in tr.split('-'))
            if t0 <= self.blstats.time <= t1:
                names = []
                for i in range(2, 14):
                    try:
                        n = sys._getframe(i).f_code.co_name
                    except ValueError:
                        break
                    if n not in ('f', 'f2', 'wrapper', 'strategy', '<lambda>', 'run', 'preempt', 'step', 'direction',
                                 'move', 'go_to', 'atom_operation', '__enter__', '__exit__') and n not in names:
                        names.append(n)
                self.log(f'STEPTRACE {action!r} at {(int(self.blstats.y), int(self.blstats.x))} by {"/".join(names[:5])}')
        # (port 2026-09-29) uhitm.c attack_checks(): no 'Really attack?' while Confused, Stunned or Hallucinating, and
        # hack.c domove(): a stunned step (a confused one 1 in 5) goes in a random direction -- smoke2 s10053 stepped into
        # Yawolloh while disoriented by a barrow wight's spell ('Yawolloh gets angry!', then the Watch: 2x 'You murderer!').
        reason = self._disoriented_move_reason(action)
        if reason is not None:
            if getattr(self, '_disoriented_logged', None) != self.blstats.time:
                self._disoriented_logged = self.blstats.time
                self.log(f'DISORIENTED next to {reason}: searching instead of moving')
            action = A.Command.SEARCH
        _sa = getattr(self, '_env_screen_at', None)
        if _sa and getattr(self, 'blstats', None) is not None and self.blstats.time >= int(_sa) and \
                not getattr(self, '_screen_dumped', False):
            self._screen_dumped = True
            for row in self._observation['tty_chars']:
                self.log('SCREEN ' + bytes(row).decode('latin-1').rstrip())
        _tr = getattr(self, '_env_stack_trace', None)
        if _tr and getattr(self, 'blstats', None) is not None:
            t0, t1 = map(int, _tr.split('-'))
            if t0 <= self.blstats.time <= t1:
                # Diagnostic only: public observation and bot RNG fingerprints;
                # never read native game memory or consume a random draw.
                import hashlib
                obs_hash = hashlib.sha256()
                for key, value in sorted(self._observation.items()):
                    obs_hash.update(key.encode())
                    obs_hash.update(np.asarray(value).tobytes())
                rng_state = self.rng.get_state()
                rng_hash = hashlib.sha256(rng_state[1].tobytes() + repr(rng_state[2:]).encode()).hexdigest()[:16]
                self.log(f'TRACE {action!r} {"/".join(getattr(self.env, "dbg_stack", [])[-6:])} '
                         f'msg={(self.message or "")[:100]!r} '
                         f'obs={obs_hash.hexdigest()[:16]} rng={rng_hash}')
        if getattr(self, '_env_pack_food_trace', False):
            try:
                from .item.floor_food_trace import record
                record(self, action)
            except Exception:
                # Diagnostic failures must never interrupt a game.
                self._floor_food_trace_error = True
        _bc_obs = getattr(self, '_soko41_bc_observer', None)
        if _bc_obs is not None:
            _bc_obs.on_step_pre(self, action, command_input)
        observation, reward, done, info = self.env.step(action)
        if _bc_obs is not None:
            _bc_obs.on_step_post(self, action, observation)
        observation = {k: v.copy() for k, v in observation.items()}
        self.step_count += 1
        self._hb_actions[getattr(action, 'name', str(action))] += 1
        if getattr(self, '_env_inact_trace', False):
            tr = self.__dict__.setdefault('_act_trace', [])
            tr.append((getattr(action, 'name', str(action)), (self.single_message or '')[:60],
                       ' | '.join(self.single_popup[:3])[:80] if getattr(self, 'single_popup', None) else ''))
            del tr[:-40]
        self.score += reward

        self.cursor_pos = (int(observation['tty_cursor'][0]) - 1, int(observation['tty_cursor'][1]))

        if hasattr(self, 'blstats') and not getattr(self, '_env_fast_train', False):
            for item in flatten_items(self.inventory.items):
                if item.category == nh.COIN_CLASS:
                    self.stats_logger.log_gold(item.count)
            else:
                self.stats_logger.log_gold(0)

        if done:
            raise AgentFinished()

        self.update(observation, additional_action_iterator)

    _EV_KILL = re.compile(r'You (?:kill|destroy) (?:the |an? |poor )?([^!.]+)[!.]')
    _EV_MEAL = re.compile(r"(This [^.!]*? tastes [^.!]*[.!]|You finish eating [^.!]*[.!]|You're finally finished\.|"
                          r"Blecch!  Rotten food!|Ulch - that [^.!]* tainted[^.!]*[.!]|You consume [^.!]*[.!]|"
                          r"That [^.!]* was delicious!|You (?:stop|resume) eating[^.!]*[.!]|"
                          r"This [^.!]* is (?:delicious|bland|yummy)[^.!]*[.!])")

    def _log_events(self):
        """(ours) JF_LOG_EVENTS: one line per kill and per meal message (the death analysis needs facts about
        the grind's food: corpses produced vs eaten)."""
        msg = self.message or ''
        if not msg or not hasattr(self, 'blstats'):
            return
        key = (self.blstats.time, msg)
        if getattr(self, '_ev_last', None) == key:
            return
        self._ev_last = key
        self._corpse_fates()
        for m in self._EV_KILL.finditer(msg):
            self.log(f'EV KILL {m.group(1).strip()}')
            self._last_kill_t = self.blstats.time   # (2026-09-30) progress marker for the Sokoban zoo stall guard
        for m in self._EV_MEAL.finditer(msg):
            self.log(f'EV MEAL {m.group(1).strip()[:70]} (hunger {self.blstats.hunger_state})')

    def _corpse_fates(self):
        """Log remembered corpse disappearance or the conservative policy age limit.

        `expired` does not prove native decay or a missed safe meal. Unknown
        timestamps and nonrotting reserve corpses cannot establish expiry.
        """
        level = self.current_level()
        watch = self.__dict__.setdefault('_cwatch', {})
        lk = level.key()
        now = self.blstats.time
        present = set()
        for (y, x), mapping in list(level.corpses_to_eat.items()):
            for mid, age in mapping.items():
                k = (lk, int(y), int(x), int(mid), int(age))
                present.add(k)
                w = watch.get(k)
                if w is None:
                    w = watch[k] = {'sat': False, 'done': False}
                if w['done']:
                    continue
                if self.blstats.hunger_state == Hunger.SATIATED:
                    w['sat'] = True
                # Level uses -10000 for an unknown creation turn. Lichen and
                # lizard never rot (NetHack 3.6.7 eat.c:52-53), and the eating
                # policy below already exempts them from this age limit.
                if age >= 0 and mid not in self.RESERVE_CORPSE_IDS and \
                        now - age >= jf_config.CORPSE_MAX_AGE:
                    w['done'] = True
                    try:
                        dist = int(self.bfs()[y, x])
                    except Exception:
                        dist = -2
                    adj = len([m for m in self.get_visible_monsters() if m[0] <= 1])
                    try:
                        ok = self._is_corpse_editable(mid, now)   # rules only (age checked separately)
                    except Exception:
                        ok = None
                    g = self.glyphs[y, x]
                    seen = 'yes' if g in G.BODIES else ('unknown' if (y, x) == (self.blstats.y, self.blstats.x) or
                                                       MON.is_monster(g) else 'no')
                    # _eat_calls is collected only with JF_EAT_TRACE. Missing
                    # telemetry must not look like proof that eating never ran.
                    calls = ([c for c in self.__dict__.get('_eat_calls', [])
                              if age <= c[0] <= now and not c[1]]
                             if os.environ.get('JF_EAT_TRACE') == '1' else None)
                    self.log(f'EV CORPSE expired {MON.permonst(mid + nh.GLYPH_MON_OFF).mname} age={now - age} corpse_seen={seen} '
                             f'nearby_eat_calls={len(calls) if calls is not None else "unknown"} '
                             f'dist={dist} satiated_in_window={w["sat"]} adj_hostiles={adj} rules_ok={ok} '
                             f'hunger={self.blstats.hunger_state}')
        for k, w in list(watch.items()):
            if k[0] == lk and k not in present and not w['done']:
                w['done'] = True
                age_text = now - k[4] if k[4] >= 0 else 'unknown'
                self.log(f'EV CORPSE gone {MON.permonst(k[3] + nh.GLYPH_MON_OFF).mname} age={age_text} '
                         f'satiated_in_window={w["sat"]}')

    _TIMEOUT_ZERO_MSGS = ('feeling of reconciliation', 'glimpse a four-leaf clover', 'brushed your')
    _SOKO_PRIZE_SQUARES = {'soko-4a': [(42, 15), (42, 17), (42, 19)], 'soko-4b': [(42, 14), (42, 16), (42, 18)]}

    def _soko_progress_log(self):
        """(ours, 2026-09-29) explicit Sokoban milestones in the bot log: every level entered, the top level, and the prize
        (a selected reward picked up on the mapped burned-Elbereth square, with inventory count increase)."""
        bl = self.blstats
        lv = self.current_level()
        if lv.dungeon_number != Level.SOKOBAN:
            return
        seen = self.__dict__.setdefault('_soko_levels_seen', set())
        if lv.level_number not in seen:
            seen.add(lv.level_number)
            self.log(f'SOKO ENTERED Sokoban level {lv.level_number} (Dlvl {bl.depth}) at T{bl.time} XL{bl.experience_level}')
            if lv.level_number == 1:
                self.log(f'SOKO TOP reached the top level at T{bl.time}')
        if lv.level_number != 1 or getattr(self, '_soko_prize_logged', False):
            return
        from .soko_prize import confirm
        confirm(self, self._observation)

    def _learn_prize_bag(self, text):
        """BAG_OF_HOLDING: the bag on a Sokoban prize square is the bag of holding (sokoban.des); teach the item
        manager like wear_soko_prize does for the amulet."""
        boh = O.from_name('bag of holding')
        im = self.inventory.item_manager
        item = next((i for i in self.inventory.items if i.text == text), None)
        if item is None or len(item.glyphs) != 1 or boh not in item.objs:
            self.log(f'BOH prize bag not learned: {text!r} ({None if item is None else item.objs})')
            return
        gl = item.glyphs[0]
        if gl in im.glyph_to_object or boh in im.object_to_glyph:
            return
        im.glyph_to_object[gl] = boh
        im.object_to_glyph[boh] = gl
        self.inventory.items._previous_inv_strs = None
        self.log(f'BOH prize bag (glyph {gl}) learned as a bag of holding')
    # (port 2026-09-29) LUCK_LEDGER: messages that come with a Luck loss (eat.c cannibalism -2..-5, mon.c murder -2 and
    # co-aligned unicorn -5 'You feel guilty', uhitm.c/dothrow.c broken mirror -2 "That's bad luck!", pray.c own-race or
    # temple sacrifice). Luck < 0 fails every prayer (pray.c can_pray); it recovers 1 per 600 turns (timeout.c).
    _BAD_LUCK_MSGS = (('You cannibal!', 5), ('bad feeling deep inside', 5), ('You feel guilty', 5), ("That's bad luck!", 2),
                      ('You murderer!', 2), ('infamous offense', 5), ('Unluckily, you feel the power', 1))

    def add_bad_luck(self, n, why):
        t = self.blstats.time
        until = getattr(self, '_luck_penalty_until', -1)
        owed = max(0, -(-(until - t) // 600)) if until > t else 0
        self._luck_penalty_until = (t // 600 + owed + n) * 600 + 2
        self.log(f'LUCK -{n} ({why}): no prayer until t{self._luck_penalty_until}')

    def _observe_prayer_misfortune(self):
        """Keep public divine anger distinct from temporary Luck penalties."""
        pet_guilt = 'You feel guilty about losing your pet like this.'
        # NetHack3.6.7 hack.c:1876-1886: this exact displacement-death
        # receipt adds god anger and -15 alignment, NOT -5 Luck. The existing
        # failed-prayer state already means divine anger blocks normal prayer.
        if pet_guilt in (self.single_message or '') and not getattr(self, '_public_divine_anger', False):
            self._public_divine_anger = True
            self.prayer_failed = True
            self.log('PRAYER anger known from pet displacement death; normal prayers blocked')
        if getattr(self, '_public_divine_anger', False) and any(
                text in (self.single_message or '') for text in
                ('seems mollified', 'feeling of reconciliation')):
            # pray.c:1697-1703/1727-1738: these receipts establish anger0.
            # Keep any separately observed Luck penalty; pet guilt itself has none.
            self._public_divine_anger = False
            self.prayer_failed = False
            if jf_config.EARLY_MECH_FIXES_V1 and getattr(self, '_friday13_unluck', False):
                # timeout.c:488-505: Friday 13th baseluck=-1 persists all game; u.uluck=0
                # decays back to -1 at the very next (t % 600 == 0) tick without a luckstone.
                t_f13 = int(self.blstats.time)
                self._friday13_luck_safe_until = max(
                    getattr(self, '_friday13_luck_safe_until', -1),
                    ((t_f13 // 600) + 1) * 600,
                )
            else:
                self._friday13_unluck = False
            self.log('PRAYER known divine anger cleared by public sacrifice receipt')
        if jf_config.LUCK_LEDGER and self.message and getattr(self, 'blstats', None) is not None:
            for message, amount in self._BAD_LUCK_MSGS:
                if message == 'You feel guilty' and pet_guilt in self.message:
                    continue
                if message in self.message and getattr(self, '_bad_luck_seen', None) != (self.blstats.time, message):
                    self._bad_luck_seen = (self.blstats.time, message)
                    self.add_bad_luck(amount, message)
            if jf_config.PRAYER_INTEGRITY_V1:
                # dothrow.c:1974-1976: breaking a thrown looking glass out of LOS prints
                # "The looking glass misses. You hear something shatter!" without "That's bad luck!".
                m_low = self.message.lower()
                if ('looking glass' in m_low or 'mirror' in m_low) and 'shatter' in m_low and \
                        getattr(self, '_bad_luck_seen', None) != (self.blstats.time, 'mirror shatter'):
                    self._bad_luck_seen = (self.blstats.time, 'mirror shatter')
                    self.add_bad_luck(2, 'mirror shatter')
        if jf_config.PRAYER_INTEGRITY_V1 and getattr(self, '_friday13_unluck', False):
            sm_low = (self.single_message or self.message or '').lower()
            # pray.c:1699,1706,1733,1740,1774 & dothrow.c:1825: public Luck-restoring receipts
            if any(k in sm_low for k in (
                'seems mollified', 'feeling of reconciliation', 'hopeful feeling',
                'four-leaf clover', 'gratefully accepts',
            )):
                if jf_config.EARLY_MECH_FIXES_V1 and getattr(self, 'blstats', None) is not None:
                    t_f13 = int(self.blstats.time)
                    if getattr(self, '_friday13_receipt_t', -1) != t_f13:
                        self._friday13_receipt_t = t_f13
                        cur_until = getattr(self, '_friday13_luck_safe_until', -1)
                        # +1 Luck offsets baseluck=-1 until next t % 600 == 0 decay (timeout.c:488-505)
                        if cur_until > t_f13 and any(k in sm_low for k in ('hopeful feeling', 'four-leaf clover', 'gratefully accepts')):
                            self._friday13_luck_safe_until = cur_until + 600
                        else:
                            self._friday13_luck_safe_until = max(cur_until, ((t_f13 // 600) + 1) * 600)
                        self.log(f'CALENDAR Friday-13th Luck restored until t{self._friday13_luck_safe_until} (timeout.c:492)')
                else:
                    self._friday13_unluck = False
                    self.log('CALENDAR Friday-13th negative Luck cleared by public Luck-restoring receipt')

    def _regen_watch(self):
        """(2026-10-09, David: 'regeneration is easy to identify') allmain.c moveloop: without Regeneration a hero at XL
        <= 9 heals only on turns divisible by 42/(XL+2)+1, at XL >= 10 only every 3rd turn; with it, every turn. Three
        heals on turns where natural healing can't happen, while exactly one unidentified ring is worn -> that ring is
        regeneration (narrowed through item_id like the use-test messages)."""
        bl = self.blstats
        t, hp, xl = int(bl.time), int(bl.hitpoints), int(bl.experience_level)
        rings = [i for i in self.inventory.items if i.category == nh.RING_CLASS and i.equipped]
        unknown = [i for i in rings if not i.is_unambiguous()]
        # A transformation is not a ring identification: NetHack3.6.7
        # allmain.c:254-268 independently schedules lycanthropy changes;
        # were.c:176-190 calls polymon without any ring. Keep identity unknown
        # while excluding transformed HP from regeneration inference.
        if self.character.prop.polymorph or 'You turn into' in (self.single_message or ''):
            self._rw_prev = None
            return
        prev = getattr(self, '_rw_prev', None)
        self._rw_prev = (t, hp)
        if prev is None or t != prev[0] + 1 or hp <= prev[1] or prev[1] >= bl.max_hitpoints:
            return
        m = self.message or ''
        if 'feel better' in m or 'pray' in m or 'experience level' in m or 'You feel much better' in m:
            return
        interval = (30 + 12) // (xl + 2) + 1 if xl <= 9 else 3
        if t % interval == 0:
            return                          # a natural heal was possible this turn
        if len(unknown) != 1 or any(i.is_unambiguous() and i.object.name == 'regeneration' for i in rings):
            self._rw_hits = 0
            return
        g = unknown[0].glyphs[0]
        hits = getattr(self, '_rw_hits_g', {})
        self._rw_hits_g = hits
        # (2026-10-10) count only heals on two consecutive turns: Regeneration heals every turn, natural healing never on
        # consecutive turns (interval >= 3). hunt8: 3 'off-cycle' heals named a cursed ring of hunger regeneration (the
        # game later showed the true name: 207 conflicting-ID asserts)
        last = getattr(self, '_rw_last_heal', None)
        self._rw_last_heal = t
        if jf_config.REGEN_CONSECUTIVE and last != t - 1:
            return
        hits[g] = hits.get(g, 0) + 1
        if hits[g] >= 3:
            from . import item_id
            item_id.learn_names(self, unknown[0], ('regeneration',), f'healed off-cycle {hits[g]} times')

    _id_menu_picks = 0

    def _identify_menu_choice(self, scr):
        """Letter of the best unidentified item listed on this identify-menu page: ring > wand > amulet > potion > scroll
        > other, more possibilities first. None when nothing listed maps to an inventory item."""
        rank = {nh.RING_CLASS: 0, nh.WAND_CLASS: 1, nh.AMULET_CLASS: 2, nh.POTION_CLASS: 3, nh.SCROLL_CLASS: 4}
        listed = {l[0] for l in (self.single_popup or []) if re.match(r'^[a-zA-Z] - ', l)}
        preference = getattr(self, '_haiku_identify_target', None)
        if preference:
            letter, expected_text = preference
            if letter in listed:
                from .haiku_items import HaikuItems
                current = next((it for it in self.inventory.items
                                if self.inventory.items.get_letter(it) == letter), None)
                if current is not None and HaikuItems._reference_text(current) == expected_text:
                    self._haiku_identify_target = None
                    self.log(f'IDMENU Haiku target {letter!r} matched public reference')
                    return letter
        # An explicit target is a contract, including across native menu pages.
        if preference:
            page = re.search(r'\((\d+) of (\d+)\)', scr)
            if letter not in listed and page and int(page[1]) < int(page[2]):
                return None
            self._id_menu_abort = True
            self.log('IDMENU explicit target unavailable; cancel instead of retargeting')
            return None
        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import get_controller as _get_econ_ctrl, idmenu_voi_enabled as _econ_voi
            if _econ_voi(self):
                _ec = _get_econ_ctrl(self)
                _econ_let = _ec.identify_menu_choice(listed) if _ec is not None else None
                if _econ_let is not None:
                    return _econ_let
        best = None
        try:
            for it in self.inventory.items:
                try:
                    let = self.inventory.items.get_letter(it)
                except Exception:  # noqa: BLE001
                    continue
                if let not in listed:
                    continue
                key = (rank.get(it.category, 5), -len(getattr(it, 'objs', None) or ()))
                if best is None or key < best[0]:
                    best = (key, let)
        except Exception:  # noqa: BLE001
            return None
        return best[1] if best else (sorted(listed)[0] if listed else None)

    def update(self, observation, additional_action_iterator=None):
        self._observation = observation
        if jf_config.SOKO_DEFER_CORPSE_AFTER_GAZE:
            stats = observation['blstats']
            if (stats[nh.NLE_BL_DNUM] == Level.SOKOBAN and stats[nh.NLE_BL_DLEVEL] == 1
                    and b' attacks you with a fiery gaze!' in observation['message'].tobytes()):
                self._soko_gaze_exposure = (int(stats[nh.NLE_BL_TIME]), int(stats[nh.NLE_BL_Y]), int(stats[nh.NLE_BL_X]))
        if jf_config.SOKO_LIGHTNING_RETREAT or jf_config.SOKO_LIGHTNING_RETREAT_V2 or getattr(jf_config, 'PRE_SOKO_RAY_RETREAT_V1', False):
            if not hasattr(self, '_soko_lightning_retreat'):
                from .combat.soko_lightning_retreat import LightningRetreat
                self._soko_lightning_retreat = LightningRetreat()
            self._soko_lightning_retreat.observe(observation)
        _observe_attributes(self, observation)
        if jf_config.ESCAPE_ZAPPERS:
            _observe_zaps(self, observation)
        done = self.update_message_and_popup(observation)
        _observe_soko_prize(self, observation)
        # (port 2026-09-29) pray.c dosacrifice(): 'You have a feeling of reconciliation' = the prayer timeout just hit 0
        # (and Luck < 0 was reset); a four-leaf clover / 'something brushed your foot' = it already was 0. Either way a
        # prayer is safe now (the angry-god branch prints other messages).
        # (logging 2026-09-29) a per-game fingerprint of the starting position (the arena hides seeds from the bot): the
        # dev scripts map it to the trajectory id after a batch, so a live stuck game can be traced to its seed
        if not getattr(self, '_fp_logged', False) and getattr(self, 'blstats', None) is not None:
            try:
                import hashlib
                self._fp_logged = True
                fp = hashlib.sha1(bytes(observation['tty_chars'][1:22].tobytes())).hexdigest()[:12]
                self.log(f'GAME fingerprint {fp} at T{self.blstats.time}')
            except Exception:  # noqa: BLE001
                pass
        if getattr(self, 'blstats', None) is not None and getattr(self, 'inventory', None) is not None:
            try:
                self._soko_progress_log()
            except Exception:  # noqa: BLE001 -- logging must never break the game
                pass
            try:
                self._weight_audit()
            except Exception:  # noqa: BLE001
                pass
        # (2026-10-09) IDSTATE: the bot's belief per carried appearance every 500 turns (idtruth.py scores it against
        # game memory: belief narrowed to exactly the true type = identified)
        if getattr(self, 'blstats', None) is not None and getattr(self, 'inventory', None) is not None and \
                int(self.blstats.time) // 500 != getattr(self, '_idstate_mark', -1):
            self._idstate_mark = int(self.blstats.time) // 500
            try:
                import json
                import nle.nethack as _nh
                cls = (_nh.POTION_CLASS, _nh.SCROLL_CLASS, _nh.RING_CLASS, _nh.WAND_CLASS, _nh.AMULET_CLASS,
                       _nh.TOOL_CLASS, _nh.ARMOR_CLASS, _nh.SPBOOK_CLASS)
                st = {}
                for it in self.inventory.items:
                    if it.category in cls and it.glyphs:
                        o = O.objects[it.glyphs[0] - _nh.GLYPH_OBJ_OFF]
                        if getattr(o, 'desc', None):
                            st[f"{int(it.category)}|{o.desc}"] = sorted({x.name for x in it.objs})
                self.log('IDSTATE ' + json.dumps(st, sort_keys=True))
            except Exception:  # noqa: BLE001
                pass
        # (2026-10-09, character_improvement.md #2) INTRINSIC log lines (eat.c givit messages) so batches measure them
        if self.single_message and getattr(self, 'blstats', None) is not None:
            for pat, name in (('You feel healthy', 'poison resistance'), ('You feel wide awake', 'sleep resistance'),
                              ('You feel a momentary chill', 'fire resistance'), ('full of hot air', 'cold resistance'),
                              ('health currently feels amplified', 'shock resistance'),
                              ('strange mental acuity', 'telepathy'), ('You feel very jumpy', 'teleportitis'),
                              ('You feel in control of yourself', 'teleport control')):
                if pat in self.single_message and name not in getattr(self, '_intrinsics_logged', set()):
                    self.__dict__.setdefault('_intrinsics_logged', set()).add(name)
                    self.log(f'INTRINSIC {name} at T{int(self.blstats.time)}')
        if "can't do that while carrying so much" in (self.single_message or '') and getattr(self, 'blstats', None) is not None:
            self._eat_blocked_until = int(self.blstats.time) + 30   # overloaded (a small were form): unload first
        # RECOVER_SACRIFICE: pray.c dosacrifice -- 'You have a feeling of reconciliation' / 'seems mollified' = anger 0;
        # Luck -3 from the failure times out at +1 per 600 turns (no luckstone) -> hold prayers ~1800 turns more
        if (jf_config.RECOVER_SACRIFICE or jf_config.NO_RESCUE_DIVE_SOKO_V1 or jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or jf_config.PF_PURE_RESCUE_V1) and getattr(self, 'blstats', None) is not None and self.prayer_failed and \
                not getattr(self, '_public_divine_anger', False) and \
                ('seems mollified' in (self.single_message or '') or
                 'feeling of reconciliation' in (self.single_message or '')):
            self.prayer_failed = False
            if jf_config.PRAYER_INTEGRITY_V1 or (jf_config.P35_WAVE_A_V1 and 'seems mollified' in (self.single_message or '')):
                # pray.c:1700-1706 ('seems mollified') & pray.c:1738-1740 ('feeling of reconciliation'):
                # both explicitly guarantee u.ugangr == 0 and u.uluck >= 0 (if u.uluck < 0: u.uluck = 0).
                self._luck_penalty_until = -1
                if jf_config.EARLY_MECH_FIXES_V1 and getattr(self, '_friday13_unluck', False):
                    t_f13 = int(self.blstats.time)
                    self._friday13_luck_safe_until = max(
                        getattr(self, '_friday13_luck_safe_until', -1),
                        ((t_f13 // 600) + 1) * 600,
                    )
                else:
                    self._friday13_unluck = False
            else:
                self._luck_penalty_until = int(self.blstats.time) + 1800
            self.log(f'PRAYER recovered by sacrifice: {self.single_message[:70]!r}; prayers held until '
                     f't{self._luck_penalty_until}')
        if 'mysterious force prevents you from teleporting' in (self.single_message or '') and \
                getattr(self, 'blstats', None) is not None:
            self.__dict__.setdefault('_noteleport_levels', set()).add(self.current_level().key())
        if 'You fall asleep' in (self.single_message or '') and getattr(self, 'blstats', None) is not None:
            self._fell_asleep_t = int(self.blstats.time)   # SLEEPY_AMULET (amulet of restful sleep, audit gap 9)
        # (2026-10-09, docs/item_goals.md) GOALS: goal items held every 1000 turns and on each new level; LOST when one
        # that was held disappears (counted by goals tracking in howdoing / batch scripts)
        if getattr(self, 'blstats', None) is not None and getattr(self, 'inventory', None) is not None:
            key = (int(self.blstats.time) // 1000, int(self.blstats.dungeon_number), int(self.blstats.level_number))
            if key != getattr(self, '_goals_key', None):
                self._goals_key = key
                try:
                    gl = self.global_logic
                    have = sorted({i.objs[0].name for i in self.inventory.items if i.is_unambiguous() and
                                   (i.objs[0].name in gl._GOAL_NAMES or
                                    (i.category == nh.WAND_CLASS and i.objs[0].name in gl._GOAL_WANDS))})
                    prev = getattr(self, '_goals_have', set())
                    lost = sorted(prev - set(have))
                    self._goals_have = set(have)
                    self.log(f'GOALS have={have} gold={int(self.blstats.gold)} xl={int(self.blstats.experience_level)}'
                             + (f' LOST={lost}' if lost else ''))
                except Exception:  # noqa: BLE001
                    pass
        if jf_config.REGEN_RING and getattr(self, 'blstats', None) is not None and \
                getattr(self, 'inventory', None) is not None:
            try:
                self._regen_watch()
            except Exception:  # noqa: BLE001 -- observation only
                pass
        # SHOP_RULES (shk.c): usage fees and gold picked up in a shop are debt (eshk->debit); leaving with it is robbery
        if jf_config.SHOP_RULES and self.message:
            m = self.message
            if 'Usage fee' in m or 'Your debt increases' in m or 'pay before leaving' in m or \
                    "Don't you leave without paying" in m or ('You owe ' in m and 'zorkmid' in m):
                if not getattr(self, '_shop_debt', False):
                    self.log(f'SHOP debt: {m[:90]!r}')
                self._shop_debt = True
            elif 'You pay that debt' in m or 'debt is covered' in m or 'You pay the remainder' in m or \
                    'You do not owe' in m or "You don't owe" in m:
                self._shop_debt = False
        if self.message and 'You are being punished' in self.message:
            self._punished = True
        elif self.message and self.__dict__.get('_punished') and ('chain disappears' in self.message or
                                                                  'You are released' in self.message):
            self._punished = False
        if self.message and getattr(self, 'blstats', None) is not None and \
                ('boulder falls apart' in self.message or 'ceiling rumbles' in self.message or
                 'a crumbling sound' in self.message):   # zap.c: an unseen boulder hit by force bolt/striking
            # (2026-09-30) Sokoban boulder bookkeeping for the holes-vs-boulders check (_soko_expected_holes): a boulder
            # destroyed ('The boulder falls apart.' zap.c/dig.c), or a scroll of earth ('The ceiling rumbles ... you!', read.c) -> check off
            try:
                lv = self.current_level()
                if lv.dungeon_number == Level.SOKOBAN and getattr(self, '_boulder_msg_t', None) != self.blstats.time:
                    self._boulder_msg_t = self.blstats.time
                    if 'falls apart' in self.message or 'crumbling sound' in self.message:
                        lv.soko_broken = getattr(lv, 'soko_broken', 0) + 1
                    else:
                        lv.soko_earth = True
            except Exception:  # noqa: BLE001
                pass
        if self.message and ('plug a hole' in self.message or 'plugs a hole' in self.message) and \
                getattr(self, 'blstats', None) is not None:
            # hack.c moverock(): 'The boulder falls into and plugs a hole in the floor!' -- the plugged hole is next to
            # us in the push direction. Forget remembered holes near us that no longer show as a trap: with items
            # on the square SOKO_HOLE_MEMORY kept a plugged hole forever (seed 10192 sat 33k turns in Sokoban,
            # its down stairs 'unreachable')
            try:
                lv = self.current_level()
                holes = lv.__dict__.get('soko_holes', set())
                for hy, hx in list(holes):
                    if max(abs(hy - self.blstats.y), abs(hx - self.blstats.x)) <= 2 and \
                            self.glyphs[hy, hx] not in G.TRAPS:
                        holes.discard((hy, hx))
                        self.log(f'SOKO hole at {(hy, hx)} plugged: forgotten')
            except Exception:  # noqa: BLE001
                pass
        if jf_config.ITEM_ID_MEAL_PROGRESS:
            self.inventory.meal_progress.observe()
        self._observe_prayer_misfortune()
        if jf_config.SACRIFICE_TIMEOUT_SIGNAL and self.message and \
                any(m in self.message for m in self._TIMEOUT_ZERO_MSGS) and getattr(self, 'blstats', None) is not None:
            if getattr(self, '_prayer_timeout_zero_turn', None) != self.blstats.time:
                self._prayer_timeout_zero_turn = self.blstats.time
                self._luck_penalty_until = -1
                self.log('PRAYER timeout is 0 (sacrifice message): prayer safe')
        if (jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_GIFT_TIMEOUT_FIX_V1) and self.message and \
                'Use my gift wisely' in self.message and getattr(self, 'blstats', None) is not None:
            # NetHack 3.6.7 pray.c:1409 (dosacrifice): granting an artifact gift sets u.ublesscnt = rnz(300).
            # Reset last_prayer_turn and clear any stale zero-timeout signal so the next prayer doesn't smite us.
            if self.last_prayer_turn != self.blstats.time:
                self.last_prayer_turn = self.blstats.time
                self._prayer_timeout_zero_turn = None
                self.log(f'PRAYER timeout reset by sacrifice gift (pray.c:1409) at t={self.blstats.time}')
        if getattr(self, '_env_log_events', False):
            self._log_events()
        elif jf_config.SOKO_41_PRIZE_AND_RESCUE_V1 and self.message and hasattr(self, 'blstats'):
            if ('You kill ' in self.message or 'You destroy ' in self.message) and self._EV_KILL.search(self.message):
                self._last_kill_t = self.blstats.time
        if getattr(self, '_env_nutrition', False):
            self._nutrition_update()

        self._is_reading_message_or_popup = True
        # Complete transient effect views before any updater may issue a
        # command. Native request ownership is authoritative even when misc
        # flags say normal input (detect.c:58-72/830-843).
        detection_stats = BLStats(*observation['blstats'])
        detection_boundary = (int(detection_stats.time), int(detection_stats.dungeon_number),
                              int(detection_stats.level_number))
        if _detection_view_finished(self, self.single_message, detection_boundary):
            self.log('PROTOCOL detection map closed before queued input')
            self.step(A.Command.ESC)
            return
        # do_name.c:952 getpos has no normal input flag. Abort its explicit
        # invalid-direction receipt before queued macro letters can livelock it.
        if re.search(r"Unknown direction: .*\(use .*\)", self.single_message or ''):
            self.log('PROTOCOL stale getpos canceled after invalid direction')
            self.step(A.Command.ESC)
            return
        # Intentional emergency teleport owns its witnessed cursor; unrelated
        # teleport/getpos prompts retain the existing cancel-before-macro guard.
        teleport_prompt = 'Where do you want to be teleported?' in self.single_message
        if (teleport_prompt and getattr(self, '_escape_teleport_target', None) is not None
                and not getattr(self, '_escape_teleport_resolving', False)):
            from .teleport_escape import resolve
            resolve(self, self._escape_teleport_target)
            return
        # A prior cancel may have acknowledged More before the real cursor.
        if getattr(self, '_controlled_teleport_after_more', False):
            self._controlled_teleport_after_more = False
            self.log('PROTOCOL controlled teleport cursor closed after More')
            self.step(A.Command.ESC)
            return
        # teleport.c:519-523: ESC aborts controlled teleport selection.
        # Handle this before queued command letters AND automatic More. A More
        # space can enter getpos and erase the current message; later armor
        # restoration keys then become cursor commands (seed34041).
        if teleport_prompt and not getattr(self, '_escape_teleport_resolving', False) and self._teleport_prompt_escapes < 3:
            self._teleport_prompt_escapes += 1
            self._controlled_teleport_after_more = bool(self._observation['misc'][2])
            self.log('PROTOCOL controlled teleport canceled before queued input')
            self.step(A.Command.ESC)
            return
        # (bug fix 2026-09-29) the naming prompt check must come before queued keys: they went into the prompt
        # ('a potion called #te' in b22, 'a kobold corpse named #old' ended rep2 s10053) -- escape it and drop the
        # rest of the queue (continuing it after ESC would run its letters as commands)
        if additional_action_iterator is not None and self.single_message and \
                re.search(r'Call an? [^:]*:\s*$', self.single_message) and self._text_prompt_escapes < 5:
            power.note_dust_prompt(self)
            self._text_prompt_escapes += 1
            self.step(A.Command.ESC)
            return
        if additional_action_iterator is not None:
            is_next_action = True
            try:
                next_action = next(additional_action_iterator)
            except StopIteration:
                is_next_action = False

            if is_next_action:
                self.step(next_action, additional_action_iterator)
                return

        if jf_config.ID_MENU_PICK and getattr(self.env, 'native_interface_enabled', False):
            from .native_identify import next_key
            request = self.env.native_request()
            key = next_key(self, request)
            if key is not None:
                self.env.bind_native_input(request, key)
                self.step(key)
                return

        # FIXME: self.update_state() won't be called on all states sometimes.
        #        Otherwise there are problems with atomic operations.
        # (2026-10-09) ID_MENU_PICK: invent.c menu_identify() is a PICK_ANY menu; the SPACE below confirmed it with
        # nothing selected, 5 times, then 'That's enough tries!' -- every identify scroll read so far was wasted (idscr1).
        # Select the most valuable unidentified item visible on the page, then confirm.
        if done:
            self._id_menu_picks = 0
            self._id_menu_active = False
            self._id_menu_abort = False
        elif (jf_config.ID_MENU_PICK and not getattr(self.env, 'native_interface_enabled', False)
              and getattr(self, 'inventory', None) is not None):
            scr = '\n'.join(bytes(r).decode('latin-1') for r in observation['tty_chars'])
            if 'What would you like to identify' in scr:
                self._id_menu_active = True
            if getattr(self, '_id_menu_active', False) and self._id_menu_picks < 8:
                self._id_menu_picks += 1
                letter = self._identify_menu_choice(scr)
                if getattr(self, '_id_menu_abort', False):
                    self.step(A.Command.ESC)
                    return
                if letter is not None:
                    self.log(f'IDMENU select {letter!r}')
                    # Enter commits PICK_ANY immediately; SPACE advances pages.
                    self.step(letter, iter([ord('\r')]))
                    return
        if not done or observation['misc'][2]:
            self.step(A.TextCharacters.SPACE)
            return

        # an unanswered naming prompt ('Your orange potion boils and explodes!  Call an orange potion:')
        # isn't always flagged as text entry: the bot's keys went into it ('lll...', ':/M', '#te') until a
        # potion type was called '#te', the item parser choked and the game stalled to the timeout
        if re.search(r'Call an? [^:]*:\s*$', self.single_message) and self._text_prompt_escapes < 5:
            # a scroll that turned to dust on pickup names this game's scare monster label (power.py)
            power.note_dust_prompt(self)
            self._text_prompt_escapes += 1
            self.step(A.Command.ESC)
            return

        if observation['misc'][1] and self._text_prompt_escapes < 5:  # entering text
            # (2026-10-09) BUY_PROTECTION: priest.c bribe() 'How much will you offer?'
            amt = getattr(self, '_offer_amount', None)
            if amt and 'How much will you offer?' in self.single_message:
                self._offer_amount = None
                txt = str(int(amt))
                self.step(txt[0], iter(txt[1:] + '\r'))
                return
            if "You may wish for an object." in self.message:
                # TODO: assume wished item as blessed
                # SPARE_WISHES / castle_logic (agent.wish_purpose): GDSM first, then the Castle passage
                # castle_logic may set agent.wish_text (an explicit wish) and/or agent.wish_purpose
                purpose = getattr(self, 'wish_purpose', None)
                text = getattr(self, 'wish_text', None) or \
                    (power.wish_text(self, purpose, ask=True) if (jf_config.SPARE_WISHES or purpose) else power.WISH_GDSM)
                self.log(f'POWER wishing for {text!r}')
                power.note_wish(self, text)
                self.step(text[0], iter(text[1:] + '\r'))
                return
            else:
                # a text-entry flag that survives ESC after ESC recursed update->step->update until
                # RecursionError (a b4 dive); after 5 escapes treat the flag as stale
                self._text_prompt_escapes += 1
                self.step(A.Command.ESC)
                return
        if not observation['misc'][1]:
            self._text_prompt_escapes = 0

        self._teleport_prompt_escapes = 0

        if b'[yn]' in bytes(observation['tty_chars'].reshape(-1)):
            # a foocubus: don't let it put a (maybe cursed: levitation strands a dive) ring on us
            if 'Would you wear it for me?' in self.single_message:
                self.type_text('n')
                return
            # (2026-10-09) mhitu.c mayberem: with enough Charisma a foocubus asks first -- keep the armour on
            # (disc36: 5/6 AC-10 deaths had lost their armour to an incubus)
            if 'Shall I remove your' in self.single_message and jf_config.KEEP_ARMOR_FOOCUBUS:
                self.type_text('n')
                return
            # Dlvl 1's up stairs leave the dungeon and end the game (a jf11 agent that took over mid-game
            # hadn't recorded them, explored them as unknown stairs and said 'y': score 0.018 at T875)
            # (ours) JF_EAT_SATIATED: eat.c lesshungry(): a meal begun Satiated chokes at 2000 nutrition; at 1500 the game
            # asks this -- stopping is always safe (the corpse stays, partly eaten)
            if (getattr(self, '_env_eat_satiated', False)
                    or jf_config.FOOD_NUTRITION_ACCOUNTING_V1) and 'Continue eating?' in self.single_message:
                self.log('EAT stopping at "Continue eating?" (nearly full)')
                self.type_text('n')
                return
            if 'Lock it?' in self.single_message:      # QUIET_UNLOCK: never re-lock a door we just opened
                self.type_text('n')
                return
            if 'Still climb?' in self.single_message:
                self.type_text('n')
                if hasattr(self, 'blstats'):
                    self.current_level().stair_destination[self.blstats.y, self.blstats.x] = \
                        ((Level.PLANE, 1), (None, None))
                return
            # an opened tin: 'It smells like dwarves. Eat it?' was answered 'y' -- 'You consume pureed
            # dwarf. You cannibal! You will regret this!' (Luck -2..-5, and prayers fail with Luck < 0)
            if 'Eat it?' in self.single_message and self._bad_tin(self.message):
                self.type_text('n')
                return
            # (2026-10-09, doctrine audit PR7) mon.c: killing a peaceful costs -5 alignment and maybe Luck (prayer is our
            # food source). Only the pick-axe hunt of dwarves says yes on purpose
            if jf_config.PEACEFUL_NO and 'Really attack' in self.single_message and \
                    not ('dwarf' in self.single_message and jf_config.DWARF_HUNT_PEACEFUL):
                self.log(f'PEACEFUL: declined {self.single_message[:70]!r}')
                self.type_text('n')
                return
            self.type_text('y')
            return

        self._is_reading_message_or_popup = False
        self._message_history.append(self.message)

        # should_update = True

        # if self.turns_in_atom_operation is not None:
        #     should_update = False
        #     # if any([(self.last_observation[key] != observation[key]).any()
        #     #         for key in ['glyphs', 'blstats', 'inv_strs', 'inv_letters', 'inv_oclasses', 'inv_glyphs']]):
        #     #     self.turns_in_atom_operation += 1
        #     # assert self.turns_in_atom_operation in [0, 1]

        if self.last_observation is None:
            self.last_observation = observation
            self._previous_glyphs = self.last_observation['glyphs']
        else:
            self._previous_glyphs = self.last_observation['glyphs']
            self.last_observation = observation

        self.blstats = BLStats(*self.last_observation['blstats'])
        self.glyphs = self.last_observation['glyphs']

        if getattr(jf_config, 'DEEPSEEK_STRATEGIC', False) and \
                getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek':
            try:
                from .deepseek_strategy import observe as observe_deepseek_strategy
                observe_deepseek_strategy(self, observation)
            except Exception as error:  # noqa: BLE001 -- public history must not break the game
                if getattr(self, '_deepseek_strategy_observe_error', None) != type(error).__name__:
                    self._deepseek_strategy_observe_error = type(error).__name__
                    self.log(f'DEEPSEEK strategy history unavailable: {type(error).__name__}')

        self.stats_logger.log_cumulative_value('max_turns_on_position',
                                               key=(self.current_level().dungeon_number,
                                                    self.current_level().level_number,
                                                    self.blstats.y, self.blstats.x),
                                               value=self.blstats.time - self._last_turn)

        self._inactivity_counter += 1
        if self._last_turn != self.blstats.time:
            self._last_turn = self.blstats.time
            self._inactivity_counter = 0
        if self._inactivity_counter == 199 and os.environ.get("JF_INACT_TRACE") == "1" and \
                not getattr(self, '_act_trace_logged', False):
            self._act_trace_logged = True
            import traceback
            self.log('INACT trace: ' + ' ;; '.join(f'{a}/{m!r}/{p!r}' for a, m, p in self.__dict__.get('_act_trace', [])))
            self.log('INACT stack: ' + ' <- '.join(f'{f.name}:{f.lineno}' for f in traceback.extract_stack()[-25:-1]))
        assert self._inactivity_counter < 200, ('turn inactivity', sorted(set(self._message_history[-50:])))

        if getattr(self, '_wish_pending', None) is not None:
            power.learn_wished(self)   # WISH_LEARN: 'p - a granite ring.' names the wished ring

        self.update_state(allow_update=self._atom_operation_allow_update or not self.in_atom_operation,
                          allow_callbacks=not self.in_atom_operation)

    def update_state(self, allow_update=True, allow_callbacks=True):
        assert not self._no_step_calls
        if not _at_command_boundary(self):
            return  # Prompt owner must finish before command-issuing updaters.

        if self._is_updating_state:
            return
        self._is_updating_state = True
        message = self.message
        popup = self.popup

        try:
            if allow_update:
                # functions that are allowed to call state unchanging steps
                for name, func in [('character', self.character.update), ('inventory', self.inventory.update),
                                   ('monsters', self.monster_tracker.update),
                                   ('terrain', partial(self.check_terrain, force=False)),
                                   ('level', self.update_level), ('global', self.global_logic.update)]:
                    if not _at_command_boundary(self):
                        break
                    if name == 'global' and (self.inventory.items._refreshing or
                                             not self.inventory.items._inventory_valid):
                        continue
                    if self._suppressed_updates.get(name, -1) >= self.step_count:
                        if name == 'inventory':
                            self.inventory.set_unknown_below_me()
                        continue
                    try:
                        func()
                        self._update_failures[name] = 0
                    except (AgentFinished, KeyboardInterrupt, SystemExit):
                        raise
                    except BaseException as e:
                        # an updater that fails on every step (e.g. an unparseable item under us)
                        # would freeze the agent forever: after 3 failures in a row, skip it a while
                        self._update_failures[name] = self._update_failures.get(name, 0) + 1
                        if self._update_failures[name] >= 3:
                            self._update_failures[name] = 0
                            self._suppressed_updates[name] = self.step_count + 50
                            self.log(f'suppressing updater {name} for 50 steps: {type(e).__name__} {str(e)[:150]}')
                        raise
                    finally:
                        self.message = message
                        self.popup = popup

            if allow_callbacks and _at_command_boundary(self):
                if jf_config.ITEM_ID_OPPORTUNITY_AUDIT:
                    from .item_id_opportunity_audit import observe
                    observe(self)
                self.call_update_functions()
        finally:
            self._is_updating_state = False

    def call_update_functions(self, funcs=None):
        items = self.inventory.items
        if items._refreshing or not items._inventory_valid:
            if items._refreshing and not getattr(self, '_inventory_refresh_defer_logged', False):
                self._inventory_refresh_defer_logged = True
                self.log('INVENTORY deferred strategy callbacks until refresh is complete')
            items._callbacks_pending = True
            return
        items._callbacks_pending = False
        if funcs is None:
            funcs = self.on_update
        elif not getattr(self, '_env_fast_train', False):
            on_upd_set = set(self.on_update)
            assert all((func in on_upd_set for func in funcs))

        prev_no_step = self._no_step_calls
        prev_in_cycle = getattr(self, '_in_update_cycle', False)
        self._no_step_calls = True
        self._in_update_cycle = True
        self._update_cycle_id += 1
        self._gvm_cache = None
        self._bfs_cycle_cache = None
        try:
            obs_key = (self.step_count, self.inventory.items._inventory_valid)
            if getattr(self, '_last_call_update_obs_key', None) != obs_key:
                self._last_call_update_obs_key = obs_key
                self.inventory.meal_equipment.observe()
                if jf_config.ITEM_ID_PERSISTENT_PLANS:
                    _observe_equipment_intent(self)
                if jf_config.HUNGER_FOOD_EXCURSION:
                    self.global_logic.food_excursion.observe()
                if getattr(self, '_env_danger_capture', False):
                    from .danger_capture import capture
                    try:
                        capture(self)
                    except Exception as error:
                        self.log(f'DANGER capture failed: {type(error).__name__}: {error}')
                # Assess the shared public situation before any strategy condition
                # competes for the next action. Inventory work consumes this
                # assessment now; legacy combat/exploration remains unmigrated.
                if self.blstats is not None and hasattr(self, 'global_logic'):
                    if not getattr(self, '_env_fast_train', False):
                        from .situation import assess_and_record
                        assess_and_record(self, 'before_strategy_arbitration')
                    if getattr(self, '_env_tactical_log_dir', ''):
                        tlog = getattr(self, '_tactical_logger', None)
                        if tlog is None:
                            from .combat.tactical_logger import TacticalEpisodeLogger, tactical_log_dir
                            ldir = tactical_log_dir()
                            if ldir:
                                tlog = self._tactical_logger = TacticalEpisodeLogger(ldir)
                        if tlog is not None:
                            try:
                                tlog.note_turn(self)
                            except Exception:  # noqa: BLE001
                                pass
            if utils._FG is not None:
                utils._FG.run_on_update(funcs)
            else:
                for func in funcs:
                    func()
        finally:
            self._update_cycle_id += 1
            self._gvm_cache = None
            self._bfs_cycle_cache = None
            self._in_update_cycle = prev_in_cycle
            self._no_step_calls = prev_no_step

    def _update_level_items(self, _fused_coords=None, _ver_glyph=None, _ver_pile=None):
        level = self.current_level()
        by, bx = self.blstats.y, self.blstats.x
        below = self.inventory.items_below_me

        level.items[by, bx] = below
        level.item_count[by, bx] = len(below)
        if _ver_glyph is not None:
            _ver_glyph[by, bx] = -1

        if _fused_coords is not None:
            coords = _fused_coords
            # Ensure hero's updated tile is checked if it has items and isn't covered by mon/pet
            if len(below) > 0 and self.glyphs[by, bx] not in G.MONS and self.glyphs[by, bx] not in G.PETS:
                if (by, bx) not in coords:
                    coords.append((by, bx))
            elif len(below) == 0:
                level.item_disagreement_counter[by, bx] = 0
        elif (utils._FG is not None and self.glyphs.flags.c_contiguous
                and level.item_count.flags.c_contiguous and level.item_disagreement_counter.flags.c_contiguous):
            mi, ma, lut = utils._resolve_isin_mask((G.MONS, G.PETS))
            coords = utils._FG.item_check_coords(
                level.item_count, self.glyphs, mi, ma, lut, level.item_disagreement_counter
            )
        else:
            ignore_mask = utils.isin(self.glyphs, G.MONS, G.PETS)  # TODO: effects, etc
            item_mask = level.item_count != 0
            mask = item_mask & ~ignore_mask
            level.item_disagreement_counter[~mask] = 0
            coords = list(zip(*mask.nonzero()))
        if coords:
            specials = self.last_observation['specials']
            glyphs_arr = self.glyphs
            item_count = level.item_count
            items_arr = level.items
            disagree = level.item_disagreement_counter
            mg_pile = nh.MG_OBJPILE
            for y, x in coords:
                is_pile = 1 if (specials[y, x] & mg_pile) > 0 else 0
                if (item_count[y, x] >= 2) == bool(is_pile):
                    g = glyphs_arr[y, x]
                    matched = False
                    for item in items_arr[y, x]:
                        if g in item.display_glyphs():
                            matched = True
                            break
                    if matched:
                        disagree[y, x] = 0
                        if _ver_glyph is not None:
                            _ver_glyph[y, x] = g
                            _ver_pile[y, x] = is_pile
                        continue

                disagree[y, x] += 1
                if _ver_glyph is not None:
                    _ver_glyph[y, x] = -1
                if disagree[y, x] > 3:
                    disagree[y, x] = 0
                    items_arr[y, x] = ()
                    item_count[y, x] = 0

    _DIG_TOOL_REFUSED = re.compile(r'leave (?:your|the) (?:pick-axe|mattock|digging tool)s? outside|'
                                   r'to let you in with your (?:pick-axe|mattock|digging tool)')

    def _carries_digging_tool(self):
        if jf_config.ITEM_ECONOMY_MODE:
            from .item_economy import top_level_dig_check_enabled
            if top_level_dig_check_enabled():
                # NetHack 3.6.7 shk.c:626 & invent.c:1236: carrying() checks top-level invent only (not bags!)
                return any(o.name in ('pick-axe', 'dwarvish mattock')
                           for item in self.inventory.items for o in item.objs)
        return any(o.name in ('pick-axe', 'dwarvish mattock')
                   for item in flatten_items(self.inventory.items) for o in item.objs)

    _SHOP_WELCOME_RE = re.compile(f"Welcome( again)? to [a-zA-Z' ]*({'|'.join(SHOP.name2id.keys())})!")

    def _update_level_shops(self, _fused_shopkeepers=None):
        level = self.current_level()

        msg = self.message
        if msg and ('outside' in msg or 'let you in' in msg) and self._DIG_TOOL_REFUSED.search(msg):
            # the refusal comes as we step into the doorway, the shopkeeper standing just inside it
            y0, x0 = self.blstats.y, self.blstats.x
            inside = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                      if self.glyphs[y, x] in G.SHOPKEEPER]
            if inside:
                sy, sx = inside[0]
                level.refused_doors[(y0, x0)] = (sy - y0, sx - x0)
                level.dig_tool_refused = self.blstats.time

        shop_type = None
        if msg and 'Welcome' in msg:
            matches = self._SHOP_WELCOME_RE.search(msg)
            if matches is not None:
                shop_name = matches.groups()[1]
                assert shop_name in SHOP.name2id, shop_name
                shop_type = SHOP.name2id[shop_name]

        if _fused_shopkeepers is not None:
            shopkeepers = _fused_shopkeepers
        else:
            pm = self.monster_tracker.peaceful_monster_mask
            if utils._FG is not None and self.glyphs.flags.c_contiguous and pm.flags.c_contiguous:
                mi, ma, lut = utils._resolve_isin_mask((G.SHOPKEEPER,))
                shopkeepers = utils._FG.find_masked_glyphs(self.glyphs, pm, mi, ma, lut, False)
            else:
                shopkeepers = list(zip(*(utils.isin(self.glyphs, G.SHOPKEEPER) & pm).nonzero()))
        if jf_config.SHOP_ROOM_BOUNDARIES:
            if _shop_regions_update(level,shopkeepers,(int(self.blstats.y),int(self.blstats.x)),shop_type):
                return
        for y, x in shopkeepers:
            wall_mask = utils.isin(level.objects, G.WALL)
            entry = ((utils.translate(wall_mask, 1, 0) & utils.translate(wall_mask, -1, 0)) |
                     (utils.translate(wall_mask, 0, 1) & utils.translate(wall_mask, 0, -1))) & \
                    level.walkable
            walkable = level.walkable & ~entry
            mask = utils.bfs(y, x, walkable=walkable, walkable_diagonally=walkable, can_squeeze=False) != -1
            mask = utils.dilate(mask, radius=1)

            level.shop[mask] = True
            if mask[self.blstats.y, self.blstats.x] and shop_type is not None:
                level.shop_type[mask] = shop_type
            level.shop_interior[mask & ~utils.dilate(entry, radius=1, with_diagonal=False)] = True

    @staticmethod
    def _corpse_species_ok(name):
        # Named monsters can have lowercase names; only native species names
        # are valid for species-based corpse age tracking (do_name.c:1757-1772 x_monnam).
        if not name or (name[0].isupper() and not jf_config.KILL_NAME_FIX):
            return False
        try:
            pm = MON.permonst(MON.from_name(name))
            # Kill messages do not prove food. G_NOCORPSE types can leave
            # special remains (e.g. a different species), not this species' body.
            # NetHack3.6.7 mon.c:291-295,443-460; gas-spore death:2089-2128.
            # Actual observed corpse items are tracked independently below.
            return not (pm.geno & (MON.G_UNIQ | MON.G_NOCORPSE))
        except AssertionError:
            return False

    _CORPSE_KILL_RE1 = re.compile(r'((kills?)|(destroys?)) ((an?)|(the) )?([a-zA-Z -]+)\!')
    _CORPSE_KILL_RE2 = re.compile(r'((An? )|(The )( *))([a-zA-Z -]+) is ((killed)|(destroyed))\!')

    def _update_level_corpses(self):
        # (2026-10-09, character_improvement.md #1) names have hyphens (Woodland-elf, Uruk-hai, orc-captain, elf-lord):
        # without '-' in the class those kills were never recorded -- 2980 elf/orc kills, 0 meals in disc100/101
        msg = self.message
        if msg and ('kill' in msg or 'destroy' in msg):
            mnames = [x[-1] for x in self._CORPSE_KILL_RE1.findall(msg)]
            mnames += [x[-4] for x in self._CORPSE_KILL_RE2.findall(msg)]
            if mnames:
                mnames = [name for name in mnames if 'invisible' not in name and name != 'it' and not name.startswith('poor ')]
                mnames = [name[len('saddled '):] if name.startswith('saddled ') else name for name in mnames]
                mnames = [name for name in mnames if self._corpse_species_ok(name)]
        else:
            mnames = None

        level = self.current_level()

        if mnames and not self.character.prop.hallu:
            old_mons = self._previous_glyphs.copy()
            old_mons[~utils.isin(self._previous_glyphs, G.MONS, G.INVISIBLE_MON)] = -1
            new_mons = self.glyphs.copy()
            new_mons[~utils.isin(self.glyphs, G.MONS, G.INVISIBLE_MON)] = -1
            mask = disappearance_mask(old_mons, new_mons, 1)
            mons = old_mons.copy()
            mons[~mask] = -1

            assert mons.any()

            for mname in mnames:
                glyph = MON.from_name(mname)
                monster_id = glyph - nh.GLYPH_MON_OFF
                corpse_glyph = MON.body_from_name(mname)
                recorded = []
                for y, x in zip(*utils.isin(mons, [glyph]).nonzero()):
                    # TODO: it works because level.items is updated in `inventory.check_items`
                    # B11 (disc17 s10277): a garter snake leaves a corpse 1 time in 4 (mon.c corpse_chance); the kill was
                    # recorded as fresh over an older, tainted one. A new corpse lands on top, so require its glyph now.
                    if jf_config.CORPSE_GLYPH_CHECK and self.glyphs[y, x] != corpse_glyph:
                        continue
                    if all(map(lambda item: item.is_corpse() and item.monster_id != monster_id, level.items[y, x])):
                        # A kill need not leave a corpse; the displayed body can
                        # be an older one hidden under the victim. Cached items
                        # can be empty/stale, so preserve even an unknown age.
                        # eat.c:1609-1635; mkobj.c:1193-1199 decay is variable.
                        remembered = level.corpses_to_eat[y, x].setdefault(monster_id, self.blstats.time)
                        if remembered != self.blstats.time and os.environ.get('JF_PACK_FOOD_TRACE') == '1':
                            try:
                                self.log(f'CORPSE age preserved direct species={mname!r} '
                                         f'pos=({int(y)},{int(x)}) creation={int(remembered)} '
                                         f'now={int(self.blstats.time)}')
                            except Exception:
                                self._corpse_age_trace_error = True
                        recorded.append((int(y), int(x)))
                # tour only: the dive's eating is dive-safety's (the first food arm's dives did worse)
                if jf_config.CORPSE_TRACK and not self.global_logic.dive.diving:
                    recorded += self._track_kill_positions(mname, level, recorded)
                if jf_config.CORPSE_DEBUG:
                    was = [(int(y), int(x)) for y, x in zip(*utils.isin(self._previous_glyphs, [glyph]).nonzero())]
                    body = [(int(y), int(x)) for y, x in zip(*utils.isin(self.glyphs, [corpse_glyph]).nonzero())]
                    self.log(f'CORPSE kill {mname} recorded={recorded} was_at={was} bodies_now={body} '
                             f'me={(self.blstats.y, self.blstats.x)}')

        pos_key = (self.blstats.y, self.blstats.x)
        below = self.inventory.items_below_me
        if not below:
            level.corpses_to_eat.pop(pos_key, None)
            self._corpse_debug_pos = None
            return

        old_possible_corpses = level.corpses_to_eat[pos_key].copy()
        del level.corpses_to_eat[pos_key]

        corpses = Counter((item for item in below if item.is_corpse()))
        for item, count in corpses.items():
            if count != 1:
                continue

            level.corpses_to_eat[pos_key][item.monster_id] = \
                old_possible_corpses[item.monster_id]
        if jf_config.CORPSE_DEBUG and corpses and self._corpse_debug_pos != pos_key:
            self._corpse_debug_pos = pos_key
            self.log(f'CORPSE below {[(MON.permonst(it.monster_id + nh.GLYPH_MON_OFF).mname, n, self.blstats.time - old_possible_corpses[it.monster_id]) for it, n in corpses.items()]} '
                     f'hunger={self.blstats.hunger_state}')
        elif not corpses:
            self._corpse_debug_pos = None

    _DIRS = {'n': (-1, 0), 's': (1, 0), 'e': (0, 1), 'w': (0, -1),
             'ne': (-1, 1), 'nw': (-1, -1), 'se': (1, 1), 'sw': (1, -1)}

    def _track_kill_positions(self, mname, level, recorded_now):
        """CORPSE_TRACK: kill squares the glyph-disappearance test above misses. In two jf14 grinds 27% of the
        kills went unrecorded (thrown-dagger kills parsed a few observations later, after the bot's bag check;
        pack monsters with a same-kind neighbour; a remembered non-corpse item on the square), and a corpse
        of unknown age is never eaten: 47 of the 125 edible corpses we stood on had no age, and the pet ate
        most of them. Sources here: our last attack's target square / the first square of that kind along
        the throw, and a square whose victim glyph turned into its corpse.
        Decay is variable (mkobj.c:1193-1199), so keep any existing record until public
        pile inspection clears it; a new kill cannot freshen an older body."""
        glyph = MON.from_name(mname)
        monster_id = glyph - nh.GLYPH_MON_OFF
        corpse_glyph = MON.body_from_name(mname)
        cands = []
        ctx = self._attack_ctx
        if ctx is not None and self.blstats.time - ctx[0] <= 2 and \
                re.search(r'You (?:kill|destroy) ', self.message) is not None:
            _, target, direction, origin, before = ctx
            if target is not None:
                if before[target] == glyph:
                    cands.append((int(target[0]), int(target[1])))
            elif direction in self._DIRS:
                dy, dx = self._DIRS[direction]
                y, x = origin
                for _ in range(13):
                    y, x = y + dy, x + dx
                    if not (0 <= y < before.shape[0] and 0 <= x < before.shape[1]):
                        break
                    if before[y, x] == glyph:
                        cands.append((int(y), int(x)))
                        break
        if self._previous_glyphs is not None:
            for y, x in zip(*((self._previous_glyphs == glyph) & (self.glyphs == corpse_glyph)).nonzero()):
                cands.append((int(y), int(x)))
        added = []
        for y, x in cands:
            if (y, x) in recorded_now or (y, x) in added:
                continue
            if any(item.is_corpse() and item.monster_id == monster_id for item in level.items[y, x]):
                continue
            old = level.corpses_to_eat.get((y, x))
            if old is not None and monster_id in old:
                continue
            level.corpses_to_eat[y, x][monster_id] = self.blstats.time
            added.append((y, x))
        return added

    _PIT_IN = ('You are still in a pit', 'You dig a pit in the', 'You fall into a pit', 'You fall into your pit', 'You land on a set of sharp iron')

    def _update_pit_state(self):
        """PIT_AWARE_FIGHT: where we last were in a pit (trap.c climb_pit: only move attempts get us out)."""
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        msg = self.message
        if any(text in msg for text in ('You crawl to the edge of the pit',
                'You climb from the pit', 'You fly from the pit', 'You escape your pit')):
            self._in_pit_at = None
        elif any(s in msg for s in self._PIT_IN):
            self._in_pit_at = here
        elif getattr(self, '_in_pit_at', None) is not None and self._in_pit_at != here:
            self._in_pit_at = None

    def in_pit(self):
        return getattr(self, '_in_pit_at', None) == (*self.current_level().key(), self.blstats.y, self.blstats.x)

    _WEB_OUT = ('You disentangle yourself.', 'Sting cuts through the web!',
                'You tear through a web!', 'You tear through your web!',
                'You flow through a spider web.', 'You flow through your spider web.',
                'You are no longer stuck in the web.', 'You orient yourself on the web.')

    def _update_web_state(self):
        """Public position-bound holding evidence, not native utrap state.

        trap.c:1312-1394 announces entry; hack.c:1234-1255 announces escape
        but Norep may suppress repeated failed struggles.
        """
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        message = self.message
        if any(text in message for text in self._WEB_OUT) or 'A web bursts into flames!' in message:
            # zap.c:4438-4447 can destroy the holding web. Its unlocated
            # message could also refer to another web: drop cached evidence,
            # but do not treat it as a stationary-move success response.
            # polyself.c:833-845 supplies the personal escape messages above.
            self._web_at = None
        elif ('You are stuck to the web.' in message or re.search(
                r'You (?:stumble into|float into|are caught by) (?:a|your) spider web!', message)):
            self._web_at = here
        elif getattr(self, '_web_at', None) is not None and self._web_at != here:
            self._web_at = None

    def in_web(self):
        return getattr(self, '_web_at', None) == (*self.current_level().key(), self.blstats.y, self.blstats.x)

    def _update_beartrap_state(self):
        """BEARTRAP_ESCAPE: where we are held by a bear trap (trap.c: utrap = rn1(4, 4))."""
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        msg = self.message
        if 'You finally wriggle free' in msg or 'You escape a bear trap' in msg:
            self._beartrap_at = None
        elif 'A bear trap closes on your foot' in msg or 'You are caught in a bear trap' in msg:
            self._beartrap_at = here
        elif getattr(self, '_beartrap_at', None) is not None and self._beartrap_at != here:
            self._beartrap_at = None

    @utils.debug_log('escape_bear_trap')
    @Strategy.wrap
    def escape_bear_trap(self):
        """BEARTRAP_ESCAPE: hack.c trapmove() frees us from a bear trap one step per move attempt -- every diagonal
        attempt, but only 1 in 5 orthogonal ones ('[why does diagonal movement give quickest escape?]'). The
        strategies' go_to kept trying the same orthogonal step: 747 failed attempts, 731 trapped turns in 32
        episodes over 90 base2 games (43 turns once), each a panic; 25 in a row made the panic-loop breaker forbid
        the target square for good (base2-jf25 s11 was then boxed in for 5000+ turns). Try diagonals instead:
        4-7 turns. Below fight2, so an adjacent attacker is fought from the trap first."""
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        # (the dive only: in the spawn-limited grind trapped turns cost little, and the b3 guard's jf14 s0 reshuffled
        # from a Dlvl-1 bear trap at T9)
        if not jf_config.BEARTRAP_ESCAPE or (not self.global_logic.dive.diving and not jf_config.BEARTRAP_ROCK) or \
                getattr(self, '_beartrap_at', None) != here:
            yield False
        level = self.current_level()
        y0, x0 = self.blstats.y, self.blstats.x
        options = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                   if y != y0 and x != x0 and level.walkable[y, x] and not self.monster_tracker.monster_mask[y, x]
                   and not utils.isin(level.objects[y:y + 1, x:x + 1], G.TRAPS).any()
                   and not level.intact_doors[y0, x0] and level.objects[y, x] not in G.DOORS]
        if not options and jf_config.BEARTRAP_ROCK:
            # (2026-10-10) hack.c domove: trapmove() runs before test_move(), so a diagonal attempt into solid rock
            # loosens the trap as well (and costs nothing once free). hunt1 s10902: a Mines corridor with no open
            # diagonal, 440 turns held by one bear trap on orthogonal 1-in-5 tries
            options = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                       if y != y0 and x != x0 and not self.monster_tracker.monster_mask[y, x] and
                       not level.walkable[y, x] and not utils.isin(self.glyphs[y:y + 1, x:x + 1], G.BOULDER).any()]
        if not options:
            yield False
        yield True
        y, x = options[0]
        if getattr(self, '_beartrap_logged', None) != here:
            self._beartrap_logged = here
            self.log(f'BEARTRAP escape: diagonal attempts from {here[2:]}')
        with self.atom_operation():
            self.direction(self.calc_direction(y0, x0, y, x))

    def _update_level_sessile(self, level, _fused_hits=None):
        """SESSILE_MEMORY: remember where the monsters fight2 never melees sit (molds, jellies, floating eyes, gas
        spores: ONLY_RANGED_SLOW_MONSTERS)."""
        t = self.blstats.time
        pm = self.monster_tracker.peaceful_monster_mask
        if _fused_hits is not None or (utils._FG is not None and self.glyphs.flags.c_contiguous and pm.flags.c_contiguous):
            if not self.character.prop.hallu:
                hits = _fused_hits if _fused_hits is not None else utils._FG.find_flagged_hostiles(
                    self.glyphs, pm, self._get_bfs_bflags(), 16
                )
                for y, x, gl in hits:
                    mon = MON.permonst(gl)
                    if (y, x) not in level.sessile:
                        self.log(f'SESSILE {mon.mname} at {(y, x)} remembered')
                    if mon.mmove:
                        for k, v in list(level.sessile.items()):
                            if k != (y, x) and len(v) > 2 and v[2] == mon.mname and \
                                    (pm[k] or self.glyphs[k] not in G.MONS) and \
                                    max(abs(k[0] - y), abs(k[1] - x)) <= 2:
                                del level.sessile[k]
                    level.sessile[y, x] = (t, 1000 if mon.mmove == 0 else 150, mon.mname)
            if level.sessile and not self.character.prop.blind:
                y0, x0 = self.blstats.y, self.blstats.x
                for (y, x), (seen, keep, *_) in list(level.sessile.items()):
                    if (max(abs(y - y0), abs(x - x0)) <= 1 and (pm[y, x] or self.glyphs[y, x] not in G.MONS)) or t - seen > keep:
                        del level.sessile[(y, x)]
            return
        mons = utils.isin(self.glyphs, G.MONS) & ~pm
        if not self.character.prop.hallu:
            for y, x in zip(*mons.nonzero()):
                mon = MON.permonst(self.glyphs[y, x])
                if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS:
                    # molds and jellies never move; a floating eye or gas spore drifts (forget it sooner)
                    if (int(y), int(x)) not in level.sessile:
                        self.log(f'SESSILE {mon.mname} at {(int(y), int(x))} remembered')
                    if mon.mmove:
                        # (bug fix 2026-09-29) a drifting one (gas spore, floating eye, gelatinous cube) is only where
                        # we see it now: drop its older squares. The trail stayed walls for 150 turns each -- dev27rec:
                        # a gelatinous cube's 8-square trail and a gas spore's 2 squares walled off official Sokoban
                        # floor, and both solvers called soko4-2 / soko1-2 dead (levels dropped).
                        for k, v in list(level.sessile.items()):
                            # (2026-10-10) only squares it could have drifted from (within 2): with three floating
                            # eyes about, seeing one erased the other two and the bot walked into one (hunt14 s10986,
                            # frozen, a rock mole bit it from 95 HP to death)
                            if k != (int(y), int(x)) and len(v) > 2 and v[2] == mon.mname and not mons[k] and \
                                    max(abs(k[0] - int(y)), abs(k[1] - int(x))) <= 2:
                                del level.sessile[k]
                    level.sessile[int(y), int(x)] = (t, 1000 if mon.mmove == 0 else 150, mon.mname)
        if level.sessile and not self.character.prop.blind:
            y0, x0 = self.blstats.y, self.blstats.x
            for (y, x), (seen, keep, *_) in list(level.sessile.items()):
                # gone once seen empty from next to it (a monster there would show), or long unseen
                if (max(abs(y - y0), abs(x - x0)) <= 1 and not mons[y, x]) or t - seen > keep:
                    del level.sessile[(y, x)]

    def _get_update_level_gflags(self):
        sink_on = bool(jf_config.SINK_RING_ID)
        cached = getattr(self, '_update_level_gflags_cache', None)
        if cached is not None and cached[0] == sink_on:
            return cached[1]
        max_g = max(
            max(G.FLOOR), max(G.STAIR_UP), max(G.STAIR_DOWN), max(G.DOOR_OPENED),
            max(G.TRAPS), max(G.ALTAR), max(G.FOUNTAIN), max(G.SINK),
            max(G.MONS), max(G.PETS), max(G.BODIES), max(G.OBJECTS), max(G.STATUES),
            max(G.WALL), max(G.DOOR_CLOSED), max(G.BARS),
            max(self._wet_glyphs) if self._wet_glyphs else 0,
        ) + 1
        fl = np.zeros(max_g, dtype=np.uint8)
        for s in (G.FLOOR, G.STAIR_UP, G.STAIR_DOWN, G.DOOR_OPENED, G.TRAPS, G.ALTAR, G.FOUNTAIN):
            for gv in s:
                fl[gv] |= 1
        if sink_on:
            for gv in G.SINK:
                fl[gv] |= 1
        for s in (G.MONS, G.PETS, G.BODIES, G.OBJECTS, G.STATUES):
            for gv in s:
                fl[gv] |= 2
        for s in (G.BODIES, G.OBJECTS):
            for gv in s:
                fl[gv] |= 4
        for s in (G.DOOR_CLOSED, G.WALL):
            for gv in s:
                fl[gv] |= 8
        for s in (G.WALL, G.DOOR_CLOSED, G.BARS):
            for gv in s:
                fl[gv] |= 16
        for gv in self._wet_glyphs:
            fl[gv] |= 32
        self._update_level_gflags_cache = (sink_on, fl)
        return fl

    def _get_update_level_uflags(self):
        sink_on = bool(jf_config.SINK_RING_ID)
        cached = getattr(self, '_update_level_uflags_cache', None)
        if cached is not None and cached[0] == sink_on:
            return cached[1]
        cg = getattr(self, '_cockatrice_mon_glyphs', None)
        if cg is None:
            cg = self._cockatrice_mon_glyphs = frozenset(
                nh.GLYPH_MON_OFF + i for i in range(nh.NUMMONS)
                if MON.permonst(nh.GLYPH_MON_OFF + i).mname in ('cockatrice', 'chickatrice')
            )
        bfl = self._get_bfs_bflags()
        max_g = max(
            len(bfl),
            max(G.FLOOR), max(G.STAIR_UP), max(G.STAIR_DOWN), max(G.DOOR_OPENED),
            max(G.TRAPS), max(G.ALTAR), max(G.FOUNTAIN), max(G.SINK),
            max(G.MONS), max(G.PETS), max(G.BODIES), max(G.OBJECTS), max(G.STATUES),
            max(G.WALL), max(G.DOOR_CLOSED), max(G.BARS), max(G.SWALLOW),
            max(G.SHOPKEEPER), max(G.STONE),
            max(self._wet_glyphs) if self._wet_glyphs else 0,
            max(self._petrifying_bodies) if self._petrifying_bodies else 0,
            max(cg) if cg else 0,
        ) + 1
        fl = np.zeros(max_g, dtype=np.uint16)
        for s in (G.FLOOR, G.STAIR_UP, G.STAIR_DOWN, G.DOOR_OPENED, G.TRAPS, G.ALTAR, G.FOUNTAIN):
            for gv in s:
                fl[gv] |= 1
        if sink_on:
            for gv in G.SINK:
                fl[gv] |= 1
        for s in (G.MONS, G.PETS, G.BODIES, G.OBJECTS, G.STATUES):
            for gv in s:
                fl[gv] |= 2
        for s in (G.BODIES, G.OBJECTS):
            for gv in s:
                fl[gv] |= 4
        for s in (G.DOOR_CLOSED, G.WALL):
            for gv in s:
                fl[gv] |= 8
        for s in (G.WALL, G.DOOR_CLOSED, G.BARS):
            for gv in s:
                fl[gv] |= 16
        for gv in self._wet_glyphs:
            fl[gv] |= 32
        for gv in G.SWALLOW:
            fl[gv] |= 64
        for gv in self._petrifying_bodies:
            fl[gv] |= 128
        for gv in cg:
            fl[gv] |= 256
        for gv in G.PETS:
            fl[gv] |= 512
        for s in (G.MONS, G.PETS):
            for gv in s:
                fl[gv] |= 1024
        for gv in G.ALTAR:
            fl[gv] |= 2048
        for gv in G.SHOPKEEPER:
            fl[gv] |= 4096
        for gv in G.STONE:
            fl[gv] |= 8192
        for gv in range(len(bfl)):
            if bfl[gv] & 16:
                fl[gv] |= 16384
        self._update_level_uflags_cache = (sink_on, fl)
        return fl

    def update_level(self):
        fg = utils._FG
        level = self.current_level()
        specials = self.last_observation['specials']
        pm = self.monster_tracker.peaceful_monster_mask
        if (fg is not None and self.glyphs.flags.c_contiguous and specials.flags.c_contiguous
                and pm.flags.c_contiguous and level.walkable.flags.c_contiguous
                and level.seen.flags.c_contiguous and level.objects.flags.c_contiguous
                and level.item_count.flags.c_contiguous and level.item_disagreement_counter.flags.c_contiguous):
            vg = getattr(level, '_item_ver_glyph', None)
            if vg is None or vg.shape != self.glyphs.shape:
                vg = level._item_ver_glyph = np.full(self.glyphs.shape, -1, dtype=np.int16)
                vp = level._item_ver_pile = np.full(self.glyphs.shape, -1, dtype=np.int8)
            else:
                vp = level._item_ver_pile
            bl = self.blstats
            want_sess = bool(jf_config.SESSILE_MEMORY and not self.character.prop.hallu)
            fused = fg.update_level_fused(
                self.glyphs, specials, pm,
                level.walkable, level.seen, level.objects,
                level.item_count, level.item_disagreement_counter,
                vg, vp,
                self._get_update_level_uflags(), bool(jf_config.DOOR_OBJECT_FIX),
                int(nh.MG_OBJPILE), int(bl.y), int(bl.x), want_sess,
            )
            if fused is None:
                return
            has_petrify, cock_coords, has_pet, item_coords, shopkeepers, altar_coords, sess_hits = fused

            if has_petrify:
                bodies = utils.isin(self.glyphs, self._petrifying_bodies)
                level.petrify_until[bodies] = bl.time + 300
            msg = self.message or ''
            has_cock_msg = bool(msg and ('cockatrice' in msg or 'chickatrice' in msg))
            if jf_config.COCKATRICE_CORPSE_GUARD_V1:
                _ck = self.__dict__.setdefault('_last_cockatrice_seen', {})
                _lvkey = level.key()
                if cock_coords:
                    for _cy, _cx in cock_coords:
                        _ck[(_lvkey, _cy, _cx)] = bl.time
                if (has_cock_msg and not self.character.prop.blind
                        and re.search(r'You kill|is killed|falls|corpse', msg)):
                    _pu = level.petrify_until
                    _y0, _x0 = int(bl.y), int(bl.x)
                    for (_k, _cy, _cx), _ct in list(_ck.items()):
                        if _k == _lvkey and bl.time - _ct <= 2 and (_cy, _cx) != (_y0, _x0):
                            _pu[_cy, _cx] = max(int(_pu[_cy, _cx]), bl.time + 300)
            if has_cock_msg and self.character.prop.blind and re.search(r'You kill (the |it)|(cockatrice|chickatrice) is killed', msg):
                y0, x0 = bl.y, bl.x
                pu = level.petrify_until
                pu[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2] = bl.time + 300
                pu[y0, x0] = 0
                self.log('BLIND kill of a possible cockatrice: neighbours off-limits for 300 turns')

            if has_pet:
                self._last_pet_seen = bl.time

            self._update_level_items(_fused_coords=item_coords, _ver_glyph=vg, _ver_pile=vp)
            self._update_level_shops(_fused_shopkeepers=shopkeepers)
            self._update_level_corpses()
            if jf_config.SESSILE_MEMORY:
                self._update_level_sessile(level, _fused_hits=sess_hits if want_sess else ())
            if jf_config.PIT_AWARE_FIGHT:
                self._update_pit_state()
            self._update_web_state()
            if jf_config.BEARTRAP_ESCAPE:
                self._update_beartrap_state()
            if jf_config.ANGRY_SHK_AVOID and 'cursing shoplifters' in msg:
                if not getattr(level, 'angry_shk', False):
                    level.angry_shk = True
                    self.log('SHOP angry shopkeeper on this level (cursing shoplifters): keeping out of shops')
            if jf_config.SHOP_DOOR_GUARD and 'You read:' in msg and \
                    utils.engraving_could_be(msg.split('You read:', 1)[1].strip(' ".'), 'Closed for inventory'):
                level.__dict__.setdefault('closed_shop_signs', set()).add((bl.y, bl.x))

            for y, x in altar_coords:
                if (y, x) not in level.altars:
                    level.altars[y, x] = Character.UNKNOWN

            first_visit = not level.was_on[bl.y, bl.x]
            level.was_on[bl.y, bl.x] = True
            if (jf_config.SOKO_FIXED_ITEM_INFERENCE or jf_config.SOKO_FIXED_EARTH_ID_V1) and first_visit:
                from .soko_fixed_items import observe_first_visit
                observe_first_visit(self, level, first_visit=True)

            if self.inventory.engraving_below_me and _edit_distance(self.inventory.engraving_below_me,
                                                                    "ad aerarium") <= 6:
                self.stats_logger.log_event('ad_aerarium_below_me')
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    y, x = bl.y + dy, bl.x + dx
                    if (0 <= y < level.forbidden.shape[0] and 0 <= x < level.forbidden.shape[1]) \
                            and not level.walkable[y, x]:
                        level.forbidden[y, x] = True
            return

        if utils.any_in(self.glyphs, G.SWALLOW):
            return

        # hypothesis: stepping onto a cockatrice-family corpse to fetch thrown daggers (or feeling it
        # while blind) petrified an XL9 elite game; astra: never touch the corpse. Without gloves,
        # squares showing such a corpse are off-limits for pathing and item gathering.
        if utils.any_in(self.glyphs, self._petrifying_bodies):
            bodies = utils.isin(self.glyphs, self._petrifying_bodies)
            self.current_level().petrify_until[bodies] = self.blstats.time + 300  # corpses rot in ~250
        if jf_config.COCKATRICE_CORPSE_GUARD_V1:
            _cg = getattr(self, '_cockatrice_mon_glyphs', None)
            if _cg is None:
                _cg = self._cockatrice_mon_glyphs = frozenset(
                    nh.GLYPH_MON_OFF + i for i in range(nh.NUMMONS)
                    if MON.permonst(nh.GLYPH_MON_OFF + i).mname in ('cockatrice', 'chickatrice')
                )
            _ck = self.__dict__.setdefault('_last_cockatrice_seen', {})
            _lvkey = self.current_level().key()
            if utils.any_in(self.glyphs, _cg):
                for _cy, _cx in zip(*utils.isin(self.glyphs, _cg).nonzero()):
                    _ck[(_lvkey, int(_cy), int(_cx))] = self.blstats.time
            if (not self.character.prop.blind
                    and re.search(r'cockatrice|chickatrice', self.message or '')
                    and re.search(r'You kill|is killed|falls|corpse', self.message or '')):
                _pu = self.current_level().petrify_until
                _y0, _x0 = int(self.blstats.y), int(self.blstats.x)
                for (_k, _cy, _cx), _ct in list(_ck.items()):
                    if _k == _lvkey and self.blstats.time - _ct <= 2 and (_cy, _cx) != (_y0, _x0):
                        _pu[_cy, _cx] = max(int(_pu[_cy, _cx]), self.blstats.time + 300)
        # (bug fix 2026-09-29) blind, the corpse isn't shown: rep2 s91386 killed a cockatrice blind, stepped onto its
        # square and felt the corpse (invent.c look_here -> feel_cockatrice: stoned). Kill while blind -> every
        # neighbour square is off-limits for a corpse's lifetime.
        if self.character.prop.blind and re.search(r'You kill (the |it)|(cockatrice|chickatrice) is killed', self.message) \
                and re.search(r'cockatrice|chickatrice', self.message):
            y0, x0 = self.blstats.y, self.blstats.x
            pu = self.current_level().petrify_until
            pu[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2] = self.blstats.time + 300
            pu[y0, x0] = 0
            self.log('BLIND kill of a possible cockatrice: neighbours off-limits for 300 turns')

        if utils.any_in(self.glyphs, G.PETS):
            self._last_pet_seen = self.blstats.time

        level = self.current_level()

        if (utils._FG is not None and self.glyphs.flags.c_contiguous and level.walkable.flags.c_contiguous
                and level.seen.flags.c_contiguous and level.objects.flags.c_contiguous):
            gflags = self._get_update_level_gflags()
            utils._FG.update_level_core(
                self.glyphs, level.walkable, level.seen, level.objects,
                gflags, bool(jf_config.DOOR_OBJECT_FIX),
            )
        else:
            # (2026-10-09) sinks were never mapped (not walkable, absent from level.objects): SINK_RING_ID never saw one
            mask = utils.isin(self.glyphs, G.FLOOR, G.STAIR_UP, G.STAIR_DOWN, G.DOOR_OPENED, G.TRAPS,
                              G.ALTAR, G.FOUNTAIN, *((G.SINK,) if jf_config.SINK_RING_ID else ()))
            level.walkable[mask] = True
            level.seen[mask] = True
            level.objects[mask] = self.glyphs[mask]

            mask = utils.isin(self.glyphs, G.MONS, G.PETS, G.BODIES, G.OBJECTS, G.STATUES)
            level.seen[mask] = True
            level.walkable[mask & (level.objects == -1)] = True
            # B12 (disc17 s10279, 54k turns in a closet): a door remembered closed but now showing an object can't be closed
            # any more (objects never lie in a closed doorway or a wall) -- opened, broken or dug; forget it
            if jf_config.DOOR_OBJECT_FIX:
                stale = utils.isin(self.glyphs, G.BODIES, G.OBJECTS) & utils.isin(level.objects, G.DOOR_CLOSED, G.WALL)
                if stale.any():
                    level.objects[stale] = -1
                    level.walkable[stale] = True

            mask = utils.isin(self.glyphs, G.WALL, G.DOOR_CLOSED, G.BARS)
            level.seen[mask] = True
            level.objects[mask] = self.glyphs[mask]
            level.walkable[mask] = False

            # water and lava are never walkable once seen (a dive on Medusa's level kept walking into the
            # water: a monster or item glyph first shown there had made the square 'walkable'; a jf10 grind
            # fell into a Dlvl 1 pool 30 times in 500 turns, diluting its potions and fading its scrolls)
            mask = utils.isin(self.glyphs, self._wet_glyphs)
            if mask.any():
                level.seen[mask] = True
                level.objects[mask] = self.glyphs[mask]
                level.walkable[mask] = False

        self._update_level_items()
        self._update_level_shops()
        self._update_level_corpses()
        # (the dive only: in the spawn-limited grind the loop costs steps, not score, and a change there reshuffles
        # every game)
        # (2026-09-29) all game long now: the grind's check_items / open_visit_search walked into molds and floating
        # eyes ~300 times per 12 games in disc13 (a reshuffle of the grind no longer matters)
        if jf_config.SESSILE_MEMORY:
            self._update_level_sessile(level)
        if jf_config.PIT_AWARE_FIGHT:
            self._update_pit_state()
        self._update_web_state()
        if jf_config.BEARTRAP_ESCAPE:
            self._update_beartrap_state()
        # (2026-10-10) ANGRY_SHK_AVOID: 'You hear someone cursing shoplifters' = an angry shopkeeper on this level (here
        # because a kicked locked door was his): disc138 s43252 walked into his shop 150 turns later, dead in 2 turns
        if jf_config.ANGRY_SHK_AVOID and 'cursing shoplifters' in (self.message or ''):
            if not getattr(level, 'angry_shk', False):
                level.angry_shk = True
                self.log('SHOP angry shopkeeper on this level (cursing shoplifters): keeping out of shops')
        if jf_config.SHOP_DOOR_GUARD and 'You read:' in (self.message or '') and \
                utils.engraving_could_be(self.message.split('You read:', 1)[1].strip(' ".'), 'Closed for inventory'):
            # the sign square (the message comes on the step onto it; engraving_below_me may not be read yet)
            level.__dict__.setdefault('closed_shop_signs', set()).add((self.blstats.y, self.blstats.x))

        if utils._FG is not None and level.objects.flags.c_contiguous:
            mi, ma, lut = utils._resolve_isin_mask((G.ALTAR,))
            altar_coords = utils._FG.find_glyphs(level.objects, mi, ma, lut)
        else:
            altar_coords = zip(*utils.isin(level.objects, G.ALTAR).nonzero())
        for y, x in altar_coords:
            if (y, x) not in level.altars:
                level.altars[y, x] = Character.UNKNOWN

        first_visit = not level.was_on[self.blstats.y, self.blstats.x]
        level.was_on[self.blstats.y, self.blstats.x] = True
        if (jf_config.SOKO_FIXED_ITEM_INFERENCE or jf_config.SOKO_FIXED_EARTH_ID_V1) and first_visit:
            from .soko_fixed_items import observe_first_visit
            observe_first_visit(self, level, first_visit=True)

        for y, x in self.neighbors(self.blstats.y, self.blstats.x, shuffle=False):
            if self.glyphs[y, x] in G.STONE:
                level.seen[y, x] = True
                level.objects[y, x] = self.glyphs[y, x]
                level.walkable[y, x] = False  # necessary for the exit route from vaults

        # ad aerarium -- avoid valut entrance
        if self.inventory.engraving_below_me and _edit_distance(self.inventory.engraving_below_me,
                                                                "ad aerarium") <= 6:
            self.stats_logger.log_event('ad_aerarium_below_me')
            for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                y, x = self.blstats.y + dy, self.blstats.x + dx
                if (0 <= y < level.forbidden.shape[0] and 0 <= x < level.forbidden.shape[1]) \
                        and not level.walkable[y, x]:
                    level.forbidden[y, x] = True

    ######## TRIVIAL HELPERS

    def current_level(self):
        bl = self.blstats
        if bl is getattr(self, '_cur_level_bl', None):
            return self._cur_level_obj
        key = (bl.dungeon_number, bl.level_number)
        lv = self.levels.get(key)
        if lv is None:
            lv = Level(*key)
            self.levels[key] = lv
        self._cur_level_bl = bl
        self._cur_level_obj = lv
        return lv

    @staticmethod
    def calc_direction(from_y, from_x, to_y, to_x, allow_nonunit_distance=False):
        if allow_nonunit_distance:
            assert from_y == to_y or from_x == to_x or \
                   abs(from_y - to_y) == abs(from_x - to_x), ((from_y, from_x), (to_y, to_x))
            to_y = from_y + np.sign(to_y - from_y)
            to_x = from_x + np.sign(to_x - from_x)

        assert abs(from_y - to_y) <= 1 and abs(from_x - to_x) <= 1, ((from_y, from_x), (to_y, to_x))

        ret = ''
        if to_y == from_y + 1: ret += 's'
        if to_y == from_y - 1: ret += 'n'
        if to_x == from_x + 1: ret += 'e'
        if to_x == from_x - 1: ret += 'w'
        if ret == '': ret = '.'

        return ret

    ######## TRIVIAL ACTIONS

    def check_terrain(self, force):
        """True when NetHack showed the terrain view (it refuses while confused/stunned: 'too disoriented')."""
        shown = False
        if force or self._last_terrain_check is None or self.blstats.time - self._last_terrain_check > 50:
            self._last_terrain_check = self.blstats.time
            with self.atom_operation():
                self.type_text('#te')
                self.step(A.MiscAction.MORE, iter('b'))
                shown = 'known terrain' in bytes(self.last_observation['tty_chars'][0]).decode('latin1')
                if os.environ.get('JF_TERRAIN_DEBUG') == '1':
                    tr = [(int(y), int(x)) for y, x in zip(*utils.isin(self.glyphs, G.TRAPS).nonzero())]
                    self.log(f'TERRAIN view: top={bytes(self.last_observation["tty_chars"][0]).decode("latin1").strip()[:60]!r} '
                             f'traps shown {tr[:12]}')
                self.update_level()
                self.step(A.Command.ESC)
                if shown and jf_config.TERRAIN_BARE:
                    self._terrain_bare_view()
        return shown

    def _terrain_bare_view(self):
        """(2026-09-30, David) #terrain option a: the known map with monsters, objects AND traps hidden -- the real
        floor, doors and stairs under items and monsters (a staircase under a dropped item is invisible on the normal
        screen). Fills only squares the normal screen covers with an object or monster; never touches trap memory."""
        lv = self.current_level()
        before = self.glyphs.copy()
        covered = (utils.isin(before, G.MONS) | np.vectorize(lambda g: bool(nh.glyph_is_object(int(g))))(before)) & \
            ~utils.isin(before, G.BOULDER)      # floor under a boulder is not walkable
        self.type_text('#te')
        self.step(A.MiscAction.MORE, iter('a'))
        if 'known terrain' not in bytes(self.last_observation['tty_chars'][0]).decode('latin1'):
            self.step(A.Command.ESC)
            return
        bare = self.glyphs.copy()
        self.step(A.Command.ESC)
        keep_trap = utils.isin(lv.objects, G.TRAPS)
        feat = utils.isin(bare, G.STAIR_UP, G.STAIR_DOWN, G.ALTAR, G.FOUNTAIN, G.DOOR_OPENED, G.DOOR_CLOSED) & covered & ~keep_trap
        floor = utils.isin(bare, G.FLOOR) & covered & ~keep_trap
        new_feat = feat & (lv.objects != bare)
        if new_feat.any():
            self.log(f'TERRAIN bare view: features under items/monsters at '
                     f'{[(int(y), int(x)) for y, x in zip(*new_feat.nonzero())][:8]}')
        # features only: an item square's background stays 'unknown' (objects == -1) -- exploration and item checks
        # key on it (dev63: writing floor there took 2/22 games to Sokoban instead of 12)
        lv.objects[feat] = bare[feat]
        lv.walkable[feat & ~utils.isin(bare, G.DOOR_CLOSED)] = True
        lv.seen[feat] = True

    def wield_best_melee_weapon(self):
        # TODO: move to inventory
        # HAIKU_ITEMS: keep the weapon Haiku chose while it's in hand (hksmoke2: Haiku wielded a pick-axe over orcish
        # daggers, this rule switched back, three times)
        mh = self.inventory.items.main_hand
        if mh is not None and getattr(self, '_haiku_weapon', None) is not None:
            from .item.inventory import haiku_key
            if haiku_key(mh) == self._haiku_weapon:
                return False
        item = self.inventory.get_best_melee_weapon()
        if item != self.inventory.items.main_hand:
            return self.inventory.wield(item)
        return False

    def type_text(self, text):
        with self.atom_operation():
            for char in text:
                self.step(char)

    def untrap(self, trap_y, trap_x):
        with self.atom_operation():
            self.type_text('#u')
            self.step(A.MiscAction.MORE)
            assert self.single_message == "In what direction?", self.single_message
            self.direction(trap_y, trap_x)
            if self.single_message == 'You know of no traps there.':
                # assert 0, "Trying to untrap already untraped trap"
                return True
            if self.single_message == 'You disarm the trap.':
                self.stats_logger.log_event('untrap_success')
                return True
            return False

    def untrap_container_below_me(self):
        """ Return None if succesfull else fail message """
        with self.atom_operation():
            self.type_text('#u')
            self.step(A.MiscAction.MORE)
            assert self.single_message == "In what direction?", self.single_message
            self.type_text('.')
            # trap.c:4444-4456 uses plural wording for multiple floor boxes.
            # Decline the floor trap before checking the container itself.
            if re.fullmatch(
                    r'There (?:is a container|are containers) and .+ here\.  '
                    r'(?:Disarm|Remove) .+\? \[ynq\] \(q\)\s*',
                    self.single_message):
                self.log('UNTRAP container: declining separate floor trap')
                self.type_text('n')
            if 'You know of no traps there.' in self.message:
                raise AgentPanic('no container below me to untrap')
            if 'You cannot disable this trap.' in self.single_message:
                return
            if 'seem to be too busy' in self.single_message:  # held, or a welded two-hander
                return self.single_message
            assert 'Check it for traps?' in self.single_message, self.single_message
            self.type_text('y')
            if self.message.startswith('You find no traps on the'):
                return
            assert 'Disarm it?' in self.message, self.message
            self.type_text('y')
            if 'You disarm it!' in self.message:
                self.stats_logger.log_event('container_untrap_success')
                return
            self.stats_logger.log_event('container_untrap_fail')
            return self.message

    def is_safe_to_pray(self, limit=500, certain_death=False):
        # pray.c: 'Since you are in Gehennom, Tyr can't help you' -- nothing is fixed, and unless the alignment
        # record is high the god gets angry (angrygods) -- so no prayer at all there, not even for certain death
        if jf_config.GEHENNOM_DIVE and self.current_level().dungeon_number == 1:
            return False
        if getattr(self, '_sim_no_prayers', False):   # dev only: SIM_RESCUE_PRAYER
            return False
        # hack.c:1884-1886 explicitly reports lasting anger, not a guessed
        # elapsed-time penalty. Preserve the existing certain-death gamble.
        if getattr(self, '_public_divine_anger', False) and not certain_death:
            return False
        # (ours) JF_SOKO_DIGBREAK: a broken Sokoban boulder costs Luck -1 (trap.c sokoban_guilt); praying at Luck < 0
        # angers the god (pray.c can_pray p_type 1 -> angrygods). Luck times out toward 0 at moves % 600 == 0.
        if self.blstats.time < getattr(self, '_luck_penalty_until', -1) and \
                not (certain_death and jf_config.CERTAIN_DEATH_LUCK_BYPASS):
            return False
        if jf_config.PRAYER_INTEGRITY_V1 and getattr(self, '_friday13_unluck', False) and not certain_death:
            # timeout.c:488-505 & you.h:362-363: Friday 13th baseluck=-1 fails every prayer
            # unless offset by a carried non-cursed luckstone (+3) or active Luck-restored window.
            if jf_config.EARLY_MECH_FIXES_V1 and int(self.blstats.time) < getattr(self, '_friday13_luck_safe_until', -1):
                pass
            else:
                has_luckstone = any(
                    i.is_unambiguous() and i.object.name == 'luckstone' and i.status != Item.CURSED
                    for i in flatten_items(self.inventory.items)
                )
                if not has_luckstone:
                    return False
        # certain_death (stoning, sliming, ...): a prayer that may fail beats dying, so the holds below
        # don't apply (an s10 dive was petrified during its dwarf-hunt hold; half the time the kill
        # hadn't cost any Luck and the prayer would have worked)
        # the dive's dwarf hunt: a peaceful kill may cost Luck -1, and prayers fail while Luck < 0
        if not certain_death and self.blstats.time < self.prayer_hold_until:
            return False
        # after a failed prayer the god stays angry (pray.c: a too-soon prayer sets ugangr, Luck -3):
        # 45 of 46 prayers made within 500 turns of a failure failed again, some summoning a minion
        # ('Thou durst call upon me? Then die, mortal!'); half of those 2000+ turns later worked
        if not certain_death and self.prayer_failed and self.last_prayer_turn is not None and \
                self.blstats.time - self.last_prayer_turn < self.PRAYER_FAILURE_WAIT:
            return False
        # (2026-10-10, midgame_deaths.md) pray.c: a failed prayer leaves u.ugangr > 0 and can_pray() gives p_type 1
        # (angrygods) to every prayer until a sacrifice mollifies the god -- 11 of 13 bots that died mid-prayer had
        # failed one before. Only certain death justifies the gamble.
        if jf_config.PRAYER_FAIL_PERMANENT and self.prayer_failed and not certain_death:
            return False
        zero = getattr(self, '_prayer_timeout_zero_turn', None)
        if zero is not None and (self.last_prayer_turn is None or self.last_prayer_turn < zero):
            return True     # the game told us the timeout is 0 (SACRIFICE_TIMEOUT_SIGNAL)
        return (
                (self.last_prayer_turn is None and self.blstats.time > (100 if jf_config.EXACT_PRAYER else 300)) or
                (self.last_prayer_turn is not None and self.blstats.time - self.last_prayer_turn > limit)
        )

    # angrygods() messages -- after one of them the god stays angry, so waiting for a safe prayer is pointless
    PRAYER_FAILURE_MESSAGES = ('is displeased', 'is bummed', 'Thou hast angered me', 'Thou must relearn thy lessons',
                               'Thou art arrogant', 'Thou hast strayed', 'Thou durst')

    # prayer timeout is rnz(350) after a successful prayer and hunger is fixed only if it is below 200,
    # so a hunger prayer fails in ~7% of cases after 900 turns but only in ~2% after 1200 turns
    def _tour_gaps_by_xl(self):
        """TOUR_GAPS_BY_XL: [[min_xl, weak_gap, faint_gap], ...] -- the entry with the highest min_xl <= XL (the
        late grind is food-poor: at XL 7 STARVE_DEADLINE fired at gaps 1142-1352 in the 1500/1400 arm)."""
        best = None
        for entry in jf_config.TOUR_GAPS_BY_XL or ():
            if self.blstats.experience_level >= entry[0] and (best is None or entry[0] >= best[0]):
                best = entry
        return best

    def _get_prayer_governor(self):
        gov = getattr(self, '_prayer_governor', None)
        if gov is None:
            from .prayer_governor import PrayerGovernor
            gov = PrayerGovernor(self)
            self._prayer_governor = gov
        return gov

    def _has_mobile_hostile_near(self, radius=6):
        """True iff any visible non-peaceful mobile hostile is within Chebyshev distance `radius`."""
        return self._get_prayer_governor().has_mobile_hostile_near(radius)

    def _calm_for_prayer_delay(self, *, is_fainting):
        """Delegate calm-delay check to PrayerGovernor."""
        return self._get_prayer_governor().is_calm_for_delay(is_fainting=is_fainting)

    @property
    def SAFE_HUNGER_PRAYER_GAP(self):
        # TOUR_WEAK_PRAYER_GAP: a longer Weak gap in the tour only (the dive has no faint guard);
        # DIVE_WEAK_PRAYER_GAP: a shorter one deep in the dive (castle: a faint beside a troll is worse)
        if not self.global_logic.dive.diving:
            by_xl = self._tour_gaps_by_xl()
            if by_xl is not None:
                gap = by_xl[1]
            elif jf_config.TOUR_WEAK_PRAYER_GAP:
                gap = jf_config.TOUR_WEAK_PRAYER_GAP
            else:
                gap = jf_config.WEAK_PRAYER_GAP
        elif self._dive_tool_hunger_gap():
            gap = self._dive_tool_hunger_gap()
        elif jf_config.DIVE_WEAK_PRAYER_GAP and self.blstats.depth >= jf_config.DIVE_GAP_MIN_DEPTH:
            gap = jf_config.DIVE_WEAK_PRAYER_GAP
        else:
            gap = jf_config.WEAK_PRAYER_GAP
        if jf_config.PRESOKO_MACRO_RL_V1:
            from .presoko_rl.controller import get_presoko_rl_controller
            ctrl = get_presoko_rl_controller(self)
            if ctrl is not None:
                return ctrl.hunger_prayer_gap_override(is_fainting=False, base_gap=gap)
        if jf_config.PRAYER_GOVERNOR_MODE:
            return self._get_prayer_governor().target_gap(is_fainting=False, base_gap=gap)
        if jf_config.HUNGER_PRAYER_FLOOR_V2:
            # NetHack 3.6.7 pray.c:1220,1819-1821: u.ublesscnt = rnz(350); major trouble needs <= 200.
            # Avoid repeated 900-1000 gap rnz(350) failures; STARVE_DEADLINE still guards true starvation.
            return max(gap, 1250)
        return gap

    def _dive_tool_hunger_gap(self):
        """DIVE_TOOL_HUNGER_GAP: the Weak and Fainting prayer gap while digging down (a digging tool carried).
        DIVE_PRAYER_GAP starts the dive 800 turns after the last prayer -- usually a hunger prayer that reset
        nutrition to 900 -- so a food-poor dive is Hungry within ~100 turns and Weak/Fainting at gaps 850-1000,
        where the dive's 1200/1100 rules make it faint for another 100-250 turns among Dlvl 10-20's monsters
        (base5+base5arm: 9 of 73 tool dives Weak before gap 1100, 3 of them killed fainted at Dlvl 10-17).
        A prayer then fails 5.5-7.8% of the time (rnz(350)), and the emergency HP prayer it uses up rarely buys
        depth: 1 of 23 HP prayers in those dives led deeper; the rest died on the same level. Stairs dives
        (no tool) last thousands of turns and keep the long gaps."""
        dive = self.global_logic.dive
        if not jf_config.DIVE_TOOL_HUNGER_GAP or not dive.diving:
            return 0
        if dive.digging_tool() is None:
            return 0
        # the dive's first hunger cycle only (no prayer since the dive began): later cycles -- long camps at the
        # castle pray every ~900-1100 turns for thousands of turns -- keep the long gaps and their lower risk
        start = dive.dive_start_turn
        if self.last_prayer_turn is not None and start is not None and self.last_prayer_turn > start:
            return 0
        return jf_config.DIVE_TOOL_HUNGER_GAP

    def _faint_prayer_gap(self):
        if not self.global_logic.dive.diving:
            by_xl = self._tour_gaps_by_xl()
            if by_xl is not None:
                gap = by_xl[2]
            elif jf_config.TOUR_FAINT_PRAYER_GAP:
                gap = jf_config.TOUR_FAINT_PRAYER_GAP
            else:
                gap = jf_config.FAINT_PRAYER_GAP
        elif self._dive_tool_hunger_gap():
            gap = self._dive_tool_hunger_gap()
        elif jf_config.DIVE_FAINT_PRAYER_GAP and self.blstats.depth >= jf_config.DIVE_GAP_MIN_DEPTH:
            gap = jf_config.DIVE_FAINT_PRAYER_GAP
        else:
            gap = jf_config.FAINT_PRAYER_GAP
        if jf_config.PRESOKO_MACRO_RL_V1:
            from .presoko_rl.controller import get_presoko_rl_controller
            ctrl = get_presoko_rl_controller(self)
            if ctrl is not None:
                return ctrl.hunger_prayer_gap_override(is_fainting=True, base_gap=gap)
        if jf_config.PRAYER_GOVERNOR_MODE:
            return self._get_prayer_governor().target_gap(is_fainting=True, base_gap=gap)
        if jf_config.HUNGER_PRAYER_FLOOR_V2:
            # NetHack 3.6.7 pray.c:1220,1819-1821 & eat.c:2989,3004: dwarf Con 16-18 gives
            # 260-280 turns of fainting runway; wait past the 900-1050 rnz(350) failure cliff.
            return max(gap, 1150)
        return gap
    PRAYER_FAILURE_WAIT = 2000
    PRAYER_SUCCESS_MESSAGES = ('is well-pleased', 'is pleased.', 'is satisfied', 'hopeful feeling',
                               'You feel much better', 'stomach feels content')

    def _hunger_threat(self):
        """A hostile close enough to reach us during a faint (THREAT_PRAYER_GAP): within THREAT_RADIUS, able to
        walk up to us (not the stationary / passive-only ones: molds, lichens, floating eyes), and serious:
        difficulty >= THREAT_MIN_DIFFICULTY (hill orc, rothe, giant ant, werejackal: 4), two or more of them,
        one that ignores Elbereth, or our HP below half. A lone iguana (3 tries) at a 1045 gap made a public-7
        prayer fail that the base game made safely at 1101 -- a faint next to one costs little."""
        bl = self.blstats
        near = []
        near_dist = []
        for _, y, x, mon, _ in self.get_visible_monsters():
            d = max(abs(int(y) - bl.y), abs(int(x) - bl.x))
            if d > jf_config.THREAT_RADIUS:
                continue
            if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                continue
            near.append(mon)
            near_dist.append((mon, d))
        if not near:
            return None
        dive = self.global_logic.dive
        # THREAT_DIFF_GAP: the difficulty trigger only from its own (longer) gap -- a rothe circled a Fainting XL5
        # on Dlvl 3 for 90 turns and hit it during a faint once the dust Elbereth had worn (t31/t32-jf16 s14, gap
        # 1607); at 1300+ a prayer fails ~2%, below that the trigger cost more than it saved (gaps 990-1045)
        diff_ok = not jf_config.THREAT_DIFF_GAP or self.is_safe_to_pray(jf_config.THREAT_DIFF_GAP)
        for mon in near:
            if (diff_ok and getattr(mon, 'difficulty', 0) >= jf_config.THREAT_MIN_DIFFICULTY) or \
                    dive._ignores_elbereth(mon):
                return mon.mname
        # THREAT_NO_ELBERETH: Fainting with no intact Elbereth under us (the guard's dust Elbereth wears off --
        # random wipes ~1/85 per turn over a 600-turn hold, 28% typos per write) and a hostile close: g17h2-jf14
        # s13 (sewer rats on 'F|bereth', HP 31->0) and g15h2-jf14 s13 (a rothe, no engraving left) died fainted
        if jf_config.THREAT_NO_ELBERETH and bl.hunger_state >= Hunger.FAINTING and \
                (self.inventory.engraving_below_me or '').lower() != 'elbereth':
            close = [mon for mon, d in near_dist if d <= jf_config.THREAT_NE_RADIUS]
            # not a lone newt/gecko/grid bug/sewer rat (the tsmoke-jf14 version prayed at those): something that
            # kills a fainted character -- difficulty >= THREAT_NE_MIN_DIFFICULTY, faster than us, or two of them
            # (g17r-jf14: a hobgoblin, a little dog, a bat each killed from 58-75 HP during 20-25-turn faints)
            serious = [mon for mon in close if getattr(mon, 'difficulty', 0) >= jf_config.THREAT_NE_MIN_DIFFICULTY or
                       getattr(mon, 'mmove', 12) > 12]
            if serious or len(close) >= 2:
                return f'no-elbereth:{(serious or close)[0].mname}'
        if len(near) >= jf_config.THREAT_MIN_COUNT or bl.hitpoints < jf_config.THREAT_HP_FRAC * bl.max_hitpoints:
            return f'{len(near)}x{near[0].mname}'
        return None

    def uhunger_weak_estimate(self):
        """Nutrition left while Weak: eat.c turns Weak when uhunger drops below 50, then -1 per turn (plus one
        per melee attack). None when not Weak."""
        if self._weak_since is None or self.blstats.hunger_state != Hunger.WEAK:
            return None
        return 49 - (self.blstats.time - self._weak_since)

    def threat_prayer_due(self):
        """THREAT_PRAYER_GAP: the hunger prayer comes early (from that gap instead of 1100/1200) when a hostile is
        close while Fainting, or while Weak within THREAT_WEAK_MARGIN nutrition of Fainting.
        Evidence (base-* 37ad93a, 90 games): 9 of the 10 Dlvl-1 deaths were fainted next to ordinary melee
        monsters at gaps 950-1110, waiting for the 1100-turn Fainting rule; 114 of 268 fainting cycles had a
        hostile attack during the faints and 9 of those died (~8%), while rnz(350) fails a prayer 6.2% of the
        time at a 950 gap, 5.5% at 1000 and 3.9% at 1100 -- and the Weak->Fainting transition always faints
        at once (eat.c newuhs), so an approaching monster gets 10+ free turns."""
        if not jf_config.THREAT_PRAYER_GAP or self.prayer_failed or self.global_logic.dive.diving:
            return False
        bl = self.blstats
        if bl.hunger_state < Hunger.WEAK:
            return False
        if bl.hunger_state == Hunger.WEAK:
            est = self.uhunger_weak_estimate()
            if est is None or est > jf_config.THREAT_WEAK_MARGIN:
                return False
        if not self.is_safe_to_pray(jf_config.THREAT_PRAYER_GAP):
            return False
        if (jf_config.PRAYER_GOVERNOR_MODE == 'calm_1250') and bl.hitpoints * 5 >= bl.max_hitpoints * 3 and \
                (self.inventory.engraving_below_me or '').lower() == 'elbereth':
            prop = getattr(self.character, 'prop', None)
            if prop is not None and not (prop.blind or prop.hallu or prop.confusion or prop.stun or prop.polymorph):
                dive = self.global_logic.dive
                shot = callable(getattr(dive, 'shot_recently', None)) and dive.shot_recently()
                pyro = callable(getattr(dive, 'pyrolisk_gaze_exposed', None)) and dive.pyrolisk_gaze_exposed()
                if not shot and not pyro:
                    ignorer_near = any(
                        max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= jf_config.THREAT_RADIUS
                        and not self.monster_tracker.peaceful_monster_mask[my, mx]
                        and (dive._ignores_elbereth(mon) or getattr(mon, 'mname', '') in ('pyrolisk', 'cockatrice', 'chickatrice'))
                        for _, my, mx, mon, _ in self.get_visible_monsters()
                    )
                    if not ignorer_near:
                        return False
        threat = self._hunger_threat()
        if threat is None:
            return False
        self._pray_reason = f'hunger-threat {threat} est={self.uhunger_weak_estimate()}'
        return True

    def _post_rescue_hunger_prayer_due(self):
        """Opt-in food-empty bridge after a publicly confirmed nonfeeding rescue.

        pray.c:201-202,261-262,365-373: Hungry is minor trouble; an urgent
        rescue can consume cooldown without feeding. This is still a gamble,
        not a hidden-timeout safety claim. Preserve normal public prayer holds.
        """
        if not jf_config.HUNGER_POST_RESCUE_PRAYER or not jf_config.DESPERATE_PRAYER_GAP:
            return False
        bl = self.blstats
        if bl.hunger_state != Hunger.FAINTING or self.prayer_failed or self.last_prayer_turn is None or \
                getattr(self, '_last_prayer_left_hungry_turn', None) != self.last_prayer_turn:
            return False
        if any(self.last_observation['misc']) or self.character.prop.blind or self.character.prop.hallu:
            return False
        level = self.current_level()
        if level.dungeon_number == 1 or (int(bl.y), int(bl.x)) in level.altars:
            return False
        if any(i.category == nh.FOOD_CLASS for i in flatten_items(self.inventory.items)):
            return False
        below = self.inventory.items_below_me
        if below is None or any(i.category == nh.FOOD_CLASS for i in flatten_items(below)):
            return False  # never gamble over known floor food or an unobserved square
        if bl.time - self.last_prayer_turn >= self._faint_prayer_gap():
            return False  # normal hunger rules already cover this interval
        return self.is_safe_to_pray(jf_config.DESPERATE_PRAYER_GAP)

    def fainting_prayer_due(self):
        """A hunger prayer while Fainting: DT6A/s13 rule (a fixed gap) or the starvation clock."""
        bl = self.blstats
        if bl.hunger_state < Hunger.FAINTING:
            return False
        if self._food_first():
            return False
        if self.threat_prayer_due():
            return True
        if self._paralysis_prayer_due():
            return True
        if self._post_rescue_hunger_prayer_due():
            self._pray_reason = 'post-rescue food-empty Fainting'
            return True
        if not jf_config.STARVE_CLOCK:
            if (not jf_config.P35_WAVE_A_V1 or not self.prayer_failed) and self.is_safe_to_pray(self._faint_prayer_gap()):
                return True
            if jf_config.P30_FAINT_DANGER_LIVE_V1 and not self.prayer_failed:
                # Live faint-danger rescue (STARVE_CLOCK is False by default!):
                # when already Fainting (hunger>=4) and an adjacent mobile hostile threatens
                # lethal free hits during a rnd(10) faint, pray from gap 600 (or 500 if lethal).
                if self.is_safe_to_pray(500):
                    dive = self.global_logic.dive
                    engr = (self.inventory.engraving_below_me or '').lower()
                    adj_dpt = 0.0
                    adj_danger = False
                    adj_ignorer = False
                    try:
                        import escalation as _esc
                    except Exception:  # noqa: BLE001
                        _esc = None
                    for _, my, mx, mon, _ in self.get_visible_monsters():
                        if self.monster_tracker.peaceful_monster_mask[my, mx]:
                            continue
                        if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                            continue
                        d = max(abs(int(my) - bl.y), abs(int(mx) - bl.x))
                        if d <= 1:
                            dpt_m = _esc.their_dpt(mon.mname, bl.armor_class) if _esc is not None else float(getattr(mon, 'difficulty', 2)) * 2.5
                            adj_dpt += dpt_m
                            if dive._ignores_elbereth(mon):
                                adj_ignorer = True
                            if dpt_m >= 4.0 or getattr(mon, 'difficulty', 0) >= 3 or getattr(mon, 'mmove', 12) > 12:
                                adj_danger = True
                        elif d <= 2 and engr != 'elbereth' and (dive._ignores_elbereth(mon) or getattr(mon, 'difficulty', 0) >= 4):
                            adj_danger = True
                            if dive._ignores_elbereth(mon):
                                adj_ignorer = True
                    unprotected = (engr != 'elbereth') or adj_ignorer or (bl.hitpoints * 2 < bl.max_hitpoints)
                    if unprotected and (adj_danger or adj_dpt >= 4.0):
                        if self.is_safe_to_pray(700) or (adj_dpt * 4.0 >= bl.hitpoints and self.is_safe_to_pray(600)):
                            self._pray_reason = f'p30-faint-danger dpt={adj_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                            return True
            if ((jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_FAINT_PRAYER_FIX_V1)
                    and not self.prayer_failed
                    and not (callable(getattr(getattr(self, 'character', None), 'poly_hp_is_buffer', None))
                             and self.character.poly_hp_is_buffer())):
                # Zero-churn post-HP-prayer fainting rescue (hun>=4, gap 600..899):
                # When fainting with no food, no burned Elbereth, and an adjacent mobile hostile
                # is actively chewing the hero (e.g. bat/goblin/rat after HP prayer left us hungry),
                # praying at gap>=600 (~90-94% safe) beats certain death over 10-25 turn faints.
                if self.is_safe_to_pray(600):
                    burned_here = getattr(self, '_burned_elbereth', None) == (
                        self.current_level().key(), bl.y, bl.x
                    )
                    if not burned_here:
                        try:
                            import escalation as _esc
                        except Exception:  # noqa: BLE001
                            _esc = None
                        adj_dpt = 0.0
                        adj_mobile = False
                        for _, my, mx, mon, _ in self.get_visible_monsters():
                            if self.monster_tracker.peaceful_monster_mask[my, mx]:
                                continue
                            if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                                continue
                            if max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= 1:
                                adj_mobile = True
                                adj_dpt += (
                                    _esc.their_dpt(mon.mname, bl.armor_class)
                                    if _esc is not None
                                    else float(getattr(mon, 'difficulty', 2)) * 2.5
                                )
                        if adj_mobile and (
                                adj_dpt * 5.0 >= bl.hitpoints
                                or bl.hitpoints * 100 < bl.max_hitpoints * 55):
                            self._pray_reason = (
                                f'eg-faint-chew dpt={adj_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                            )
                            return True
            if jf_config.EARLY_FAINT_CHEW_RESCUE_V1 and not self.prayer_failed:
                # NetHack 3.6.7 eat.c:newuhs: a faint lasts 10 - uhunger/10 (10-25+) helpless turns;
                # pray.c:218 TROUBLE_STARVING outranks HP/polymorph trouble. After an earlier non-feeding
                # HP prayer, praying at gap>=500 (~87% safe) when hurt & adjacent to a mobile hostile,
                # or gap>=700 (~92% safe) when mobile hostiles within d<=2 threaten a lethal 10-25 turn
                # faint without burned Elbereth, avoids certain death from fainting paralysis.
                _cur_lk = None
                try:
                    _cur_lk = self.current_level().key()
                except AttributeError:
                    _cur_lk = None
                burned_here = _cur_lk is not None and getattr(self, '_burned_elbereth', None) == (
                    _cur_lk, bl.y, bl.x
                )
                if not burned_here and self.is_safe_to_pray(500):
                    try:
                        import escalation as _esc
                    except Exception:  # noqa: BLE001
                        _esc = None
                    adj_dpt = 0.0
                    near2_dpt = 0.0
                    adj_mobile = False
                    near2_mobile = False
                    for _, my, mx, mon, _ in self.get_visible_monsters():
                        if self.monster_tracker.peaceful_monster_mask[my, mx]:
                            continue
                        if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS or getattr(mon, 'mmove', 12) <= 3:
                            continue
                        d = max(abs(int(my) - bl.y), abs(int(mx) - bl.x))
                        if d <= 2:
                            dpt_m = (
                                _esc.their_dpt(mon.mname, bl.armor_class)
                                if _esc is not None
                                else float(getattr(mon, 'difficulty', 2)) * 2.5
                            )
                            near2_mobile = True
                            near2_dpt += dpt_m
                            if d <= 1:
                                adj_mobile = True
                                adj_dpt += dpt_m
                    # Already hurt & chewed at d<=1: pray from gap>=500
                    if adj_mobile and (
                            bl.hitpoints * 100 < bl.max_hitpoints * 55
                            or adj_dpt * 6.0 >= bl.hitpoints):
                        self._pray_reason = (
                            f'faint-chew-500 dpt={adj_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                        )
                        return True
                    # Unprotected faint next to d<=2 hostiles that can kill in a 12-turn faint: pray from gap>=700
                    engr_ok = (self.inventory.engraving_below_me or '').lower() == 'elbereth'
                    if self.is_safe_to_pray(700) and near2_mobile and (
                            not engr_ok or adj_mobile) and (
                            near2_dpt * 12.0 >= bl.hitpoints or (adj_mobile and adj_dpt >= 3.0)):
                        self._pray_reason = (
                            f'faint-chew-700 d2_dpt={near2_dpt:.1f} hp={bl.hitpoints}/{bl.max_hitpoints}'
                        )
                        return True
            # STARVE_DEADLINE: with long Fainting gaps (1400-1600) a cycle that began with a prayer that fixed no
            # hunger (an HP prayer while Not Hungry) could starve first: eat.c kills below -(100 + 10 * Con)
            if jf_config.STARVE_DEADLINE and not self.prayer_failed and self._starvation_near():
                self._pray_reason = f'starve-deadline est={self.uhunger_estimate()}'
                return self.is_safe_to_pray(100, certain_death=True)
            return False
        if self.is_safe_to_pray(jf_config.FAINT_PRAYER_GAP_LONG):
            self._pray_reason = 'faint-gap'
            return True
        # waiting out the clock is for quiet moments: a Fainting character wakes up to free hits (a jf8
        # grind fainted on a worn Elbereth next to a pony and a rothe at a 1021-turn gap and died 25
        # turns before its deadline prayer). When actually hurt, or with a monster that Elbereth doesn't
        # stop close by, the old 1000-turn rule applies. (Any hostile in view was too broad: jf9 prayed
        # at 1002-1019-turn gaps three times, where rnz(350) fails ~5.5% of the time.)
        # A hostile within 3 counts too: faints are helpless and a dust Elbereth wears (a jf8 grind
        # fainted next to giant ants on a smudged one).
        # Only real threats count: with any hostile within 3 this rule made 122 of ~480 prayers in jf14/jf16
        # at 1000-1399-turn gaps (3.5-5.4% failure); a newt or jackal can't kill a sheltering character.
        dive = self.global_logic.dive

        def threat(m):
            if m[0] <= 5 and dive._ignores_elbereth(m[3]):
                return True
            # anything adjacent: a dust Elbereth can vanish during a long faint, and then even a bat or a
            # jackal has 15-30 free turns (all 10 tour deaths while fainted in six runs came at 961-1396-turn
            # gaps with a weak monster next to us)
            if m[0] <= 1:
                return True
            return m[0] <= 2 and (combat.monster_utils.is_dangerous_monster(m) or getattr(m[3], 'mlevel', 0) >= 4)

        if self.is_safe_to_pray(jf_config.FAINT_PRAYER_GAP) and \
                (bl.hitpoints < 0.5 * bl.max_hitpoints or any(threat(m) for m in self.get_visible_monsters())):
            self._pray_reason = 'faint-danger'
            return True
        since = self._fainting_since if self._fainting_since is not None else bl.time
        death_line = -(100 + 10 * bl.constitution)
        est = self.uhunger_estimate()
        if est is not None:
            near = est <= death_line + jf_config.FAINT_ESTIMATE_MARGIN
        else:  # no faint measured yet this spell: the worst case, 1 nutrition per turn from 0
            near = bl.time >= since + (-death_line) - jf_config.STARVE_MARGIN
        if near and not self.prayer_failed:
            self._pray_reason = f'faint-deadline est={est}'
            # starving for certain otherwise: a prayer that may fail is the only way out. Once, though:
            # after a failure the god is angry and more prayers only bring his wrath (a clock-jf6 game
            # prayed at gaps of 534, 4, 22, 2 turns and was 'killed by the wrath of Tyr')
            return self.is_safe_to_pray(100, certain_death=True)
        return False

    def _starvation_near(self):
        """The uhunger estimate from the last faint's length (or 1/turn since Fainting began, if no faint was
        measured) is within FAINT_ESTIMATE_MARGIN of eat.c's starvation line -(100 + 10 * Con)."""
        bl = self.blstats
        since = self._fainting_since if self._fainting_since is not None else bl.time
        death_line = -(100 + 10 * bl.constitution)
        est = self.uhunger_estimate()
        if est is not None:
            return est <= death_line + jf_config.FAINT_ESTIMATE_MARGIN
        return bl.time >= since + (-death_line) - jf_config.STARVE_MARGIN

    def _paralysis_prayer_due(self):
        """STARVE_UNMEASURED_GAP: Fainting right after a paralysis ended ('You can move again'): the hunger spent
        while helpless is unknown (no faints measured: eat.c newuhs faints only if multi >= 0) and the next freeze
        may come at once. t31-jf16 s12 was frozen by a floating eye three times running (the stall breaker's melee)
        and starved in the third freeze at gap 1167; the default Fainting rule would have prayed at 1136, between
        freezes. (A first version prayed whenever no faint was measured -- that is also every spell whose first
        faint came during an atom operation -- and cut the long gaps back to 1100.)"""
        if not jf_config.STARVE_UNMEASURED_GAP or self.prayer_failed:
            return False
        bl = self.blstats
        if bl.hunger_state < Hunger.FAINTING or bl.time - self._paralysis_end_turn > 3:
            return False
        if not self.is_safe_to_pray(jf_config.STARVE_UNMEASURED_GAP):
            return False
        self._pray_reason = 'paralysis-faint'
        return True

    def uhunger_estimate(self):
        """From the last measured faint (eat.c: a faint lasts 10 - uhunger/10 moves), decayed by one per
        turn since (the worst case). None if no faint was measured during this Fainting spell."""
        m = self._faint_measure
        if m is None or self._fainting_since is None or m[0] < self._fainting_since:
            return None
        turn, est = m
        return est - (self.blstats.time - turn)

    def _instant_escape_ok(self):
        """A known wand of digging we could zap down here, or a known teleportation scroll/wand (not in Sokoban)."""
        level = self.current_level()
        here = level.objects[self.blstats.y, self.blstats.x]
        dive = self.global_logic.dive
        dig_ok = self._dig_down_possible()
        tele_ok = self._teleport_possible()
        for i in self.inventory.items:
            if not i.is_unambiguous() or i.category not in (nh.WAND_CLASS, nh.SCROLL_CLASS):
                continue
            if i.category == nh.WAND_CLASS and (self.inventory.is_known_empty(i) or i.comment == 'EMPT'):
                continue
            name = i.object.name
            if name == 'digging' and i.category == nh.WAND_CLASS and jf_config.LAST_RESORT_DIG and dig_ok:
                return True
            if name == 'teleportation' and jf_config.LR_TELEPORT and tele_ok:
                return True
        return False

    def _dig_down_possible(self):
        """Port of dig.c zap_dig()/dighole() for a downward zap: the beam bounces off stairs and ladders; the floor is
        too hard on hardfloor or bottom levels (Sokoban's top level, the Castle, Mines' End -- learned from the message);
        thrones, altars, graves, water and lava don't hole (fountains do)."""
        level = self.current_level()
        here = level.objects[self.blstats.y, self.blstats.x]
        if here in G.STAIR_UP or here in G.STAIR_DOWN or here in G.ALTAR or \
                here in (SS.S_throne, SS.S_grave, SS.S_pool, SS.S_lava, SS.S_water):
            return False
        if level.dungeon_number == Level.SOKOBAN or level.key() in self.global_logic.dive.undiggable:
            return False
        castle = self.global_logic.dive.castle.castle_key
        return not (castle is not None and level.key() == castle)

    def _teleport_possible(self):
        """noteleport levels (dat/*.des FLAGS): Sokoban, Medusa, the Castle, Fort Ludios (and Gehennom's special
        levels): a teleport scroll or wand does nothing there ('You feel disoriented')."""
        level = self.current_level()
        dive = self.global_logic.dive
        if level.dungeon_number in (Level.SOKOBAN, 1):   # 1: Gehennom
            return False
        if level.key() in getattr(self, '_noteleport_levels', ()):   # learned: 'A mysterious force prevents you...'
            return False
        castle = dive.castle.castle_key
        if castle is not None and level.key() == castle:
            return False
        try:
            return not dive.on_medusa_level()
        except Exception:  # noqa: BLE001
            return True

    def _critically_low_hp(self):
        """pray.c critically_low_hp(): the only HP level at which prayer fixes anything. DT6A's
        'HP < 12' made an XL1 Valkyrie (18 max HP) pray at 11 HP -- no trouble, so once the timeout
        wasn't zero: 'Tyr is displeased', Luck -3, and every later prayer failed."""
        bl = self.blstats
        xl = bl.experience_level
        maxhp = min(bl.max_hitpoints, 15 * xl)
        divisor = 5 if xl <= 5 else 6 if xl <= 13 else 7 if xl <= 21 else 8 if xl <= 29 else 9
        return bl.hitpoints <= 5 or bl.hitpoints * divisor <= maxhp

    def _hunger_prayer_gap(self):
        # A prayer resets nutrition to 900 and Weak comes ~850 turns later, so DT6A's 1200-turn gap
        # left every Dlvl-1 grind Fainting for hundreds of turns and praying at Fainting on a 400-turn
        # gap (failures, level drain, starvation). With EARLY_FIXES pray at Weak from a 900-turn gap
        # (rnz(350) failure risk ~6%) instead of fainting first.
        # (2026-10-10) 1000: 21% of hunt games had a failed prayer, 15 of 20 first failures at gaps 901-980 (disc128:
        # 750-1000 fail 7%, 1000-1250 4%); 18 of those 20 games died within 3000 turns. STARVE_DEADLINE still prays
        # before eat.c's starvation line.
        return jf_config.HUNGER_PRAYER_MIN_GAP if jf_config.EARLY_FIXES else self.SAFE_HUNGER_PRAYER_GAP

    def _food_first(self):
        """Plenty of food carried (e.g. bought): eat it rather than risk a hunger prayer below FOOD_FIRST_GAP
        (1200-1399 gaps fail ~2.7%, Fainting ones at 1000-1099 ~3-5%), keeping the prayer for HP emergencies."""
        return bool(jf_config.FOOD_FIRST_MIN) and \
            self.inventory.carried_nutrition() >= jf_config.FOOD_FIRST_MIN and \
            not self.is_safe_to_pray(jf_config.FOOD_FIRST_GAP)

    def _eat_before_praying(self, *, report=True):
        if self._food_first():
            return True
        # (2026-10-10) a hunger prayer 750-1250 turns after the last fails 2-7% of the time (rnz(350) timeout tail;
        # disc128: ~90 failed hunger prayers in 396 games, each Luck -3 and an angry god for the rest of the game),
        # >= 1500 ~0%. With real food in the pack, eat it instead of taking that risk (hunt2 s1090x prayed Weak at gap
        # 1044 holding a food ration, failed, then ate the ration)
        if jf_config.EAT_BEFORE_RISKY_PRAYER and self.last_prayer_turn is not None and \
                self.blstats.time - self.last_prayer_turn < 1500:
            if jf_config.SHARED_FOOD_PRAYER_ELIGIBILITY:
                # Candidate: lichen (eat.c:52-53), Weak-only wolfsbane
                # (eat.c:2191-2194). Keep separate from parser repairs.
                if any(item.status != Item.CURSED and not self.inventory.tin_eating_blocked(item, report=report)
                       for item in self.edible_carried_food()):
                    return True
            elif any(item.category == nh.FOOD_CLASS and item.objs and not item.is_glob() and
                   (item.objs[0].name != 'sprig of wolfsbane' or (
                       jf_config.SHOP_FOOD_REVISIT_V1 and self.blstats.hunger_state >= Hunger.WEAK
                   )) and not item.is_corpse() and
                   item.status != Item.CURSED for item in flatten_items(self.inventory.items)):
                return True
        # hypothesis: at XL < 5 the emergency prayer is the only answer to a bad fight (an XL2 elite
        # game spent it on hunger at T1350 and died to a goblin at T1660 with nothing left); eat the
        # food we carry instead of praying for hunger while that weak.
        if self.blstats.experience_level >= 5 or not jf_config.EARLY_FIXES:
            return False
        return any(item.category == nh.FOOD_CLASS and not item.is_glob() and item.objs[0].name != 'sprig of wolfsbane' and
                   not item.is_corpse() for item in flatten_items(self.inventory.items))

    def _step_off_cross_altar_before_pray(self):
        """Step off a non-coaligned (or unknown-alignment) altar before praying.

        NetHack 3.6.7 src/pray.c:1799 sets p_aligntyp = a_align(u.ux, u.uy) on an altar:
        - Neutral altar for a lawful hero (pray.c:938-940): prints well-pleased and
          returns without fixing hunger/HP, while consuming the prayer cooldown.
        - Opposite-alignment altar (pray.c:1812-1824): flips alignment negative and
          forces prayer failure + divine anger.
        """
        if not jf_config.PRAY_OFF_CROSS_ALTAR:
            return False
        bl = self.blstats
        y0, x0 = int(bl.y), int(bl.x)
        level = self.current_level()
        on_altar = (y0, x0) in level.altars or level.objects[y0, x0] in G.ALTAR
        if not on_altar:
            return False
        altar_align = level.altars.get((y0, x0), Character.UNKNOWN)
        if altar_align == self.character.alignment and altar_align != Character.UNKNOWN:
            return False  # co-aligned altar gives a prayer bonus (pray.c:979)
        if self.character.prop.hallu or (int(getattr(bl, 'prop_mask', 0)) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)):
            return False
        H, W = level.walkable.shape
        mt = self.monster_tracker
        mons = list(self.get_visible_monsters())
        cands = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y0 + dy, x0 + dx
                if not (0 <= ny < H and 0 <= nx < W):
                    continue
                if not level.walkable[ny, nx]:
                    continue
                if (ny, nx) in level.altars or level.objects[ny, nx] in G.ALTAR:
                    continue
                if level.objects[ny, nx] in G.TRAPS:
                    continue
                if mt.monster_mask[ny, nx] or int(self.glyphs[ny, nx]) in G.INVISIBLE_MON or int(self.glyphs[ny, nx]) in G.BOULDER:
                    continue
                if dy and dx and (level.objects[y0, x0] in G.DOORS or level.objects[ny, nx] in G.DOORS):
                    continue
                if dy and dx and level.dungeon_number == Level.SOKOBAN:
                    if (not level.walkable[y0 + dy, x0] or int(self.glyphs[y0 + dy, x0]) in G.BOULDER) and \
                            (not level.walkable[y0, x0 + dx] or int(self.glyphs[y0, x0 + dx]) in G.BOULDER):
                        continue
                adj_hostiles = sum(1 for _, my, mx, _, _ in mons if max(abs(int(my) - ny), abs(int(mx) - nx)) <= 1)
                is_diag = int(bool(dy and dx))
                cands.append((adj_hostiles, is_diag, ny, nx))
        if not cands:
            return False
        _, _, ny, nx = min(cands)
        self.log(f'PRAY stepping off non-coaligned altar {(y0, x0)} (align={altar_align}) -> {(ny, nx)}')
        try:
            self.move(ny, nx)
            return (int(self.blstats.y), int(self.blstats.x)) != (y0, x0)
        except (AgentPanic, AssertionError) as e:
            self.log(f'PRAY step off altar aborted: {e}')
            return False

    def pray(self):
        self._step_off_cross_altar_before_pray()
        self._last_prayer_left_hungry_turn = None  # interrupted/unclear prayers never inherit eligibility
        hunger0 = self.blstats.hunger_state
        gap = None if self.last_prayer_turn is None else self.blstats.time - self.last_prayer_turn
        self.log(f'PRAY hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} hunger={self.blstats.hunger_state} '
                 f'gap={gap} reason={self._pray_reason}')
        self._pray_reason = None
        if jf_config.SIM_RESCUE_PRAYER and self.blstats.hunger_state >= Hunger.WEAK and \
                not self.global_logic.dive.diving:
            # dev only (the arena never sets it; ported from rescue's 78a30e1): the Nth tour hunger prayer 'fails'
            # -- it is skipped and no prayer is made again, so every game that gets that far becomes a rescue dive
            self._sim_hunger_prayers = getattr(self, '_sim_hunger_prayers', 0) + 1
            if self._sim_hunger_prayers >= jf_config.SIM_RESCUE_PRAYER:
                self.log('SIM prayer failure: no prayers from here on')
                self._sim_no_prayers = True
                self.prayer_failed = True
                self.last_prayer_turn = self.blstats.time
                self.search()
                return True
        history_len = len(self._message_history)
        hp0, hpmax0 = self.blstats.hitpoints, self.blstats.max_hitpoints
        threats0 = {m[3].mname for m in self.get_visible_monsters() if m[0] <= 5}
        # record the prayer even if the step raises (a were-form prayer that cures lycanthropy raised inside
        # step, the turn was never stored, and the bot prayed again 104 turns later -- angry god, level lost)
        self.last_prayer_turn = self.blstats.time
        self.prayer_count = int(getattr(self, 'prayer_count', 0)) + 1
        if self.blstats.hitpoints * 7 < self.blstats.max_hitpoints or self.blstats.hitpoints < 6:
            self._lowhp_pray_turn = self.blstats.time   # FOF: the fight that forced this prayer is still there
        try:
            self.step(A.Command.PRAY)
        finally:
            self.last_prayer_turn = self.blstats.time
        if getattr(self, '_env_post_pray_escape', False) and hp0 < hpmax0 / 3 and threats0:
            # (ours) 8 of 19 fight deaths came 5-340 turns after a low-HP prayer: healed to full HP, the retreat
            # (HP-based) never fires and the bot walks back into the fight that nearly killed it, now without a
            # prayer for ~1000 turns. Escape from those monsters for that long (dive_logic.retreat_upstairs)
            self._escape_until = self.blstats.time + 1000
            self._escape_threats = threats0
            self.log(f'ESCAPE window after low-HP prayer: avoid {sorted(threats0)} until t{self._escape_until}')
        messages = ' '.join(self._message_history[history_len:] + [self.message])
        wrong_deity = (
            jf_config.PRAY_OFF_CROSS_ALTAR
            and self.character.role == Character.VALKYRIE
            and self.character.alignment == Character.LAWFUL
            and ('You begin praying to Odin' in messages or 'You begin praying to Loki' in messages)
        )
        if any(msg in messages for msg in self.PRAYER_FAILURE_MESSAGES):
            self.prayer_failed = True
            if not getattr(self, '_prayer_fail_info', None):
                self._prayer_fail_info = (
                    f"t={int(self.blstats.time)} gap={int(gap) if gap is not None else -1} "
                    f"xl={int(self.blstats.experience_level)} dw={getattr(getattr(self, 'global_logic', None), 'dive', None) and getattr(self.global_logic.dive, '_dwarves_killed', 0)} "
                    f"msg={messages[:110]}"
                )
            outcome = 'FAILED'
        elif wrong_deity:
            # pray.c:938-940: neutral/opposite altar deity does not fix hunger/HP
            outcome = 'wrong_deity'
        elif any(msg in messages for msg in self.PRAYER_SUCCESS_MESSAGES):
            self.prayer_failed = False  # pleased() only runs with the god appeased and Luck >= 0
            if jf_config.EARLY_MECH_FIXES_V1 and getattr(self, '_friday13_unluck', False):
                t_f13 = int(self.blstats.time)
                self._friday13_luck_safe_until = max(
                    getattr(self, '_friday13_luck_safe_until', -1),
                    ((t_f13 // 600) + 1) * 600,
                )
            else:
                self._friday13_unluck = False
            outcome = 'ok'
            if jf_config.SOKO_NORTH_HOLE_AND_PRAY_ELB_V1:
                self._elbereth_block = None
                self.__dict__.pop('_elb_fails', None)
        else:
            outcome = 'unclear'
        if outcome == 'ok' and hunger0 == Hunger.HUNGRY and self.blstats.hunger_state == Hunger.HUNGRY:
            self._last_prayer_left_hungry_turn = self.last_prayer_turn
        # (2026-10-10) measurable prayer outcomes (early-game hazard work: failed prayers start most early deaths)
        self.log(f'PRAY result {outcome} gap={gap}: {messages[-140:]!r}')
        # TODO: return value
        return True

    def open_door(self, y, x, *, explicit=False):
        with self.panic_if_position_changes():
            assert self.glyphs[y, x] in G.DOOR_CLOSED
            from .door_reach import enforce_zoo_entry
            enforce_zoo_entry(self,(y,x),'OPEN')
            if explicit or (abs(y-self.blstats.y)==1 and abs(x-self.blstats.x)==1):
                assert max(abs(y-self.blstats.y), abs(x-self.blstats.x)) == 1
                # A diagonal bump cannot open a door. The experimental prize
                # owner also uses explicit OPEN as a zero-turn locked probe;
                # lock.c:660-714. Ordinary cardinal bumps remain unchanged.
                # bind its actual native direction question before sending a
                # direction so an unexpected prompt cannot become movement.
                if (not getattr(self.env,'native_interface_enabled',False)
                        or self.env.native_request()['kind']!='command'
                        or int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])):
                    raise AgentPanic('diagonal OPEN requires normal native command and unimpaired direction')
                with self.atom_operation():
                    self.step(A.Command.OPEN)
                    request=self.env.native_request()
                    if not(request['kind']=='question' and request.get('prompt')=='In what direction?'
                           and request.get('choices')==''):
                        raise AgentPanic('diagonal OPEN direction question not confirmed')
                    self.direction(y,x)
            else:
                self.direction(y, x)
            self.current_level().door_open_count[y, x] += 1
            return self.glyphs[y, x] not in G.DOOR_CLOSED

    def _note_attack(self, target=None, direction=None):
        """CORPSE_TRACK: remember where our attack went (and the map before it), so that a kill's corpse gets
        its age even when the kill message is parsed a few observations later or the victim had a
        same-kind neighbour. See _track_kill_positions."""
        if jf_config.CORPSE_TRACK and getattr(self, 'glyphs', None) is not None:
            self._attack_ctx = (self.blstats.time, target, direction, (self.blstats.y, self.blstats.x),
                                self.glyphs.copy())

    def melee_attack(self, y, x):
        if self._is_floating_eye_at(y, x):
            self.log('FLOATING_EYE melee veto: explicit target')
            return False
        bl = self.blstats
        if jf_config.ENGULF_PRAY and (bl.hitpoints < bl.max_hitpoints / 7 or bl.hitpoints < 6) and \
                utils.any_in(self.glyphs, G.SWALLOW):
            # (2026-09-30) every attack path, not just engulfed_fight: dev80 s84308's last blow came from the general
            # fight logic at 12/86 HP inside an ochre jelly (acid splash, dead). pray.c: HP < 1/7 is major trouble
            safe = self.is_safe_to_pray()
            if getattr(self, '_engulf_pray_logged', None) != bl.time:
                self._engulf_pray_logged = bl.time
                self.log(f'ENGULFED at {bl.hitpoints}/{bl.max_hitpoints} HP: prayer safe={safe}')
            if safe:
                self.pray()
                return True
        with self.panic_if_position_changes():
            assert self.glyphs[y, x] in G.MONS or self.glyphs[y, x] in G.INVISIBLE_MON or \
                   self.glyphs[y, x] in G.SWALLOW
            self._note_attack(target=(y, x))
            self.direction(y, x)
            if jf_config.FOOD_NUTRITION_ACCOUNTING_V1 and '_nut' in self.__dict__:
                # NetHack 3.6.7 uhitm.c: initiating a melee swing drains 1 extra nutrition
                # (unless a peaceful attack prompt was declined).
                m = self.message or ''
                if 'Really attack' not in m and any(
                        k in m for k in ('You hit', 'You miss', 'You kill', 'You destroy',
                                         'You strike', 'You barely miss', 'You swing', 'You attack')):
                    self._nut['est'] -= 1.0
        return True

    _FEYE_TOOLS = ('blindfold', 'towel')

    def _feye_safe_attack(self, y, x):
        """Try a ranged eye attack; melee is unconditionally forbidden."""
        dy, dx = y - self.blstats.y, x - self.blstats.x
        if not self.character.prop.polymorph and self.inventory.get_best_ranged_set()[1] is not None:
            monsters = self.get_visible_monsters()
            if combat.fight_heur.ranged_priority(self, dy, dx, monsters) is not None:
                _, ammo = self.inventory.get_best_ranged_set()
                self.log(f'FEYE throwing {ammo.text!r} at the floating eye instead of hitting it')
                return self.fire(ammo, self.calc_direction(self.blstats.y, self.blstats.x, y, x))
        if os.environ.get("JF_FEYE_RANGED") == "1" and not self.character.prop.polymorph:
            junk = self._feye_junk()
            if junk is not None and combat.fight_heur.ranged_priority(
                    self, dy, dx, self.get_visible_monsters()) is not None:
                self.log(f'FEYE throwing junk {junk.text!r} at the floating eye')
                return self.fire(junk, self.calc_direction(self.blstats.y, self.blstats.x, y, x))
        return False

    def _floating_eye_melee_reason(self, action):
        """Known public target only; uhitm.c:2876-2904 passive gaze.

        The user forbids even protected melee. Do not consult hidden native state.
        """
        directions = {A.CompassDirection.N: (-1, 0), A.CompassDirection.S: (1, 0),
                      A.CompassDirection.E: (0, 1), A.CompassDirection.W: (0, -1),
                      A.CompassDirection.NE: (-1, 1), A.CompassDirection.NW: (-1, -1),
                      A.CompassDirection.SE: (1, 1), A.CompassDirection.SW: (1, -1)}
        if (getattr(self, '_farlook_cursor_active', False)
                or (jf_config.FEYE_VETO_FIX_V1 and getattr(self, '_non_melee_direction_active', False))
                or action not in directions or getattr(self, 'blstats', None) is None):
            return None
        obs = getattr(self, '_observation', None)
        if obs is None or (any(obs['misc']) and not getattr(self, '_eye_attack_command', False)):
            return None
        if jf_config.FEYE_VETO_FIX_V1 and not getattr(self, '_eye_attack_command', False):
            env = getattr(self, 'env', None)
            if getattr(env, 'native_interface_enabled', False) and callable(getattr(env, 'native_request', None)):
                req = env.native_request()
                if req is not None and req.get('kind') != 'command':
                    return None
        y, x = self.blstats.y, self.blstats.x
        dy, dx = directions[action]
        if self._is_floating_eye_at(y + dy, x + dx):
            return 'known target'
        if int(obs['blstats'][nh.NLE_BL_CONDITION]) & (nh.BL_MASK_STUN | nh.BL_MASK_CONF):
            if any(self._is_floating_eye_at(yy, xx)
                   for yy in range(max(0, y-1), min(self.glyphs.shape[0], y+2))
                   for xx in range(max(0, x-1), min(self.glyphs.shape[1], x+2))):
                return 'confused/stunned movement beside known eye'
        return None

    def _disoriented_move_reason(self, action):
        """A requested safe direction can still attack a different adjacent tile."""
        if (not jf_config.DISORIENTED_PEACEFUL_GUARD or not isinstance(action, A.CompassDirection)
                or getattr(self, 'blstats', None) is None or self.last_observation is None
                or any(w in (self.single_message or '') + ' '.join(self.single_popup or [])
                       for w in ('direction', 'Where do you want', 'Pick ', 'instructions', 'pick '))
                or any(self._observation['misc'])
                or not int(self._observation['blstats'][nh.NLE_BL_CONDITION])
                & (nh.BL_MASK_STUN | nh.BL_MASK_CONF)):
            return None
        y, x = self.blstats.y, self.blstats.x
        area = np.s_[max(0, y - 1):y + 2, max(0, x - 1):x + 2]
        if self.monster_tracker.peaceful_monster_mask[area].any():
            return 'a peaceful'
        # hack.c:1443-1455 randomizes steps; uhitm.c:2876-2904 then
        # applies the eye's passive gaze. Reflection/free action/blindness
        # permit movement; no route search or RNG is needed for this check.
        if not self._gaze_protected() and any(
                MON.is_monster(glyph) and MON.permonst(glyph).mname == 'floating eye'
                for glyph in self.glyphs[area].flat):
            return 'an unprotected floating eye'
        return None

    def _filter_disoriented_fight_actions(self, actions):
        reason = self._disoriented_move_reason(A.CompassDirection.N)
        if jf_config.P35_WAVE_A_V1:
            if reason is None:
                return actions
            safe = [entry for entry in actions if entry[1][0] not in ('move', 'go_to', 'melee', 'kick')]
        else:
            if reason != 'an unprotected floating eye':
                return actions
            # Keep healing, ranged attacks and escape candidates in contention;
            # replacing the winning movement with SEARCH would hide those options.
            safe = [entry for entry in actions if entry[1][0] not in ('move', 'go_to', 'melee')]
        if len(safe) != len(actions) and getattr(self, '_disoriented_filtered_turn', None) != self.blstats.time:
            self._disoriented_filtered_turn = self.blstats.time
            self.log(f'DISORIENTED filtering random movement/melee near {reason}')
        return safe

    _GAZE_PROTECT = ('amulet of reflection', 'shield of reflection', 'silver dragon scale mail',
                     'silver dragon scales', 'free action')
    _REFLECTION_ITEMS = ('amulet of reflection', 'shield of reflection', 'silver dragon scale mail',
                         'silver dragon scales')
    _LR_USEFUL_WANDS = frozenset((
        'death', 'sleep', 'cold', 'fire', 'lightning', 'magic missile', 'striking',
        'teleportation', 'polymorph', 'slow monster', 'digging', 'cancellation', 'make invisible',
    ))

    def has_reflection(self):
        """Publicly known equipped reflection gear."""
        return any(i.equipped and i.objs and len(i.objs) == 1 and i.objs[0].name in self._REFLECTION_ITEMS
                   for i in self.inventory.items)

    def wand_ray_self_safe(self, wand, wname, dy, dx, monsters=None):
        """True if zapping wand (name wname) along (dy, dx) won't dangerously bounce back onto us."""
        if wname == 'striking':
            return True
        if wname == 'cold' and self.character.role == self.character.VALKYRIE:
            return True
        if self.has_reflection():
            return True
        if not callable(getattr(wand, 'is_ray_wand', None)) or not wand.is_ray_wand():
            return True
        try:
            vis = self.get_visible_monsters() if monsters is None else monsters
            path_hits = list(combat.fight_heur.simulate_wand_path(self, wand, vis, dy, dx))
            if jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1:
                if any(isinstance(h, tuple) and p > 0 and h[3].mname in ('silver dragon', 'baby silver dragon')
                       for _, _, h, p in path_hits):
                    return False
            self_p = sum(p for _, _, h, p in path_hits if h == 'self')
            if jf_config.SOKO_H2H_BUGFIX_V1 and wname in ('death', 'sleep'):
                empty_reach = 15 if jf_config.SOKO_DEATH_RAY_D7_AND_ELB3_SYNC_V1 else None
                empty_hits = list(combat.fight_heur.simulate_wand_path(self, wand, [], dy, dx, reach=empty_reach))
                self_p = max(self_p, sum(p for _, _, h, p in empty_hits if h == 'self'))
        except Exception:  # noqa: BLE001
            return False
        limit = (1e-9 if jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1 else 0.01) if wname in ('death', 'sleep') else 0.05
        return self_p < limit

    def _gaze_protected(self):
        """(ours) uhitm.c passive() AD_PLYS: meleeing a floating eye freezes us only if we can see it, it can see,
        and we have neither reflection nor free action. True if a melee is safe (blind, reflecting, free action)."""
        if self.character.prop.blind:
            return True
        return any(i.equipped and i.objs and len(i.objs) == 1 and i.objs[0].name in self._GAZE_PROTECT
                   for i in self.inventory.items)

    def _feye_junk(self):
        """(ours) JF_FEYE_RANGED: something expendable to throw at a floating eye (a spare weapon, a rock)."""
        for i in self.inventory.items:
            recovery=getattr(self.inventory,'meal_equipment',None)
            if recovery is not None and recovery.protects(i):
                continue
            if i.equipped or i.shop_status == Item.UNPAID or not i.objs:
                continue
            name = i.objs[0].name
            # Artifact throwing needs its own wield/strength/return handling;
            # Mjollnir must not become expendable ammunition (dothrow.c:73-81).
            if 'Mjollnir' in (i.text or ''):
                if not getattr(self, '_junk_mjollnir_logged', False):
                    self.log('JUNK retained Mjollnir: not expendable throwable ammunition')
                    self._junk_mjollnir_logged = True
                continue
            if (jf_config.PROTECT_EXCALIBUR_JUNK_V1 or jf_config.P35_WAVE_A_V1
                    or (jf_config.SOKO_DROP_ELIM_V12_CLEAN and self.current_level().dungeon_number == Level.SOKOBAN)):
                txt_j = i.text or ''
                if ('Excalibur' in txt_j or 'Stormbringer' in txt_j
                        or 'Grayswandir' in txt_j or 'Frost Brand' in txt_j
                        or 'Fire Brand' in txt_j or getattr(i, 'dmg_bonus', None) is not None):
                    continue
                if jf_config.PROTECT_EXCALIBUR_JUNK_V1 or jf_config.P35_WAVE_A_V1:
                    best_m = self.inventory.get_best_melee_weapon()
                    if best_m is not None and i is best_m:
                        continue
            if i.category == nh.WEAPON_CLASS and name not in ('pick-axe', 'dwarvish mattock') or \
                    name in ('rock', 'flint stone'):
                return i
        return None

    def teleport_escape(self, item, scroll=False):
        """Keep destination ownership through an emergency scroll/self-zap.

        Source teleport.c:519-530 and read.c:398-406: canceling the cursor
        can spend a scroll without moving. Other getpos prompts still cancel.
        """
        from .teleport_escape import destination
        before = (self.current_level().key(), int(self.blstats.y), int(self.blstats.x))
        self._escape_teleport_target = destination(self)
        try:
            if scroll:
                with self.atom_operation():
                    self.step(A.Command.READ)
                    self.type_text(self.inventory.items.get_letter(item))
            else:
                self.zap(item, '.')
        finally:
            self._escape_teleport_target = None
        after = (self.current_level().key(), int(self.blstats.y), int(self.blstats.x))
        self.log(f'TELEPORT ESCAPE result moved={before != after} from={before} to={after}')

    def _feye_can_safe_attack(self):
        """(ours) JF_FEYE_RANGED: a floating eye can be killed without meeting its gaze."""
        if self.character.prop.polymorph or self.blstats.time < getattr(self, '_feye_pause_until', 0):
            return False
        return self.inventory.get_best_ranged_set()[1] is not None or self._feye_junk() is not None

    def _feye_blind_melee(self, tool, y, x):
        self.log('FLOATING_EYE melee veto: blindfold helper')
        return False

    def _feye_blind_melee_steps(self, tool, y, x):
        self.log('FLOATING_EYE melee veto: blindfold steps')
        return False

    def zap(self, item, direction):
        # astra: an empty wand prints "Nothing happens" without asking for a direction, and a blindly
        # queued direction key then becomes a move or a melee attack. Only answer the prompt if it's
        # there, and remember wands that turned out empty.
        if item not in self.inventory.items.all_items:
            self.inventory.move_to_inventory(item)
            self.log('ZAP extracted wand; replanning before zap')
            return True
        letter = self.inventory.items.get_letter(item)
        self.log('ZAP protocol: current main-pack letter captured before command')
        with self.atom_operation():
            self.step(A.Command.ZAP)
            if 'carrying so much stuff' in self.message:
                self.step(A.Command.ESC)
                raise AgentPanic('zap: too heavily loaded')
            if 'What do you want to zap?' not in (self.single_message or self.message):
                self.step(A.Command.ESC)
                raise AgentPanic('zap: expected item prompt missing')
            self.type_text(letter)
            if 'What do you want to zap?' in self.single_message or "You don't have that object" in self.message:
                self.step(A.Command.ESC)
                raise AgentPanic('zap: no such wand in the inventory')
            if 'In what direction?' in (self.single_message or self.message):
                if jf_config.FEYE_VETO_FIX_V1:
                    self._non_melee_direction_active = True
                try:
                    self.direction(direction)
                finally:
                    self._non_melee_direction_active = False
                # (2026-10-10) 11 mid-game deaths zapped empty wands again and again: a known wand that does nothing
                # is (almost always) out of charges
                if 'You feel a tingling' not in (self.message or '') and \
                        'Nothing happens' in (self.message or '') and item.is_unambiguous():
                    current = next((i for i in self.inventory.items
                                    if self.inventory.items.get_letter(i) == letter), None)
                    if current is not None:
                        self.inventory.mark_empty(current)
            elif 'Nothing happens' in self.message or 'You wrest' in self.message:
                current = next((i for i in self.inventory.items
                                if self.inventory.items.get_letter(i) == letter), None)
                if current is not None:
                    self.inventory.mark_empty(current)
        return True

    def fire(self, item, direction):
        recovery=getattr(self.inventory,'meal_equipment',None)
        if recovery is not None and recovery.protects(item):
            self.log('FIRE retained weapon owned by pending meal recovery')
            return False
        if 'Mjollnir' in (item.text or '') and item is not self.inventory.items.main_hand:
            self.log('FIRE refused unwielded Mjollnir before native action')
            return False
        if self.character.prop.polymorph:
            # TODO: throwing is not possible if you don't have hands
            # it may be possible depending on creature
            return False

        # Ranged selection includes bag contents. Extraction consumes a turn and
        # replaces Item identities; let combat observe/replan before throwing.
        if item not in self.inventory.items.all_items:
            self.inventory.move_to_inventory(item)
            self.log('FIRE extracted ammunition; replanning before throw')
            return True
        letter = self.inventory.items.get_letter(item)

        self._note_attack(direction=direction)
        with self.atom_operation():
            self.step(A.Command.THROW)
            if 'What do you want to throw?' not in (self.single_message or self.message):
                self.step(A.Command.ESC)
                raise AgentPanic('throw: expected item prompt missing')
            self.type_text(letter)
            non_melee = (jf_config.FEYE_VETO_FIX_V1
                         and 'In what direction?' in (self.single_message or self.message or ''))
            if non_melee:
                self._non_melee_direction_active = True
            try:
                self.direction(direction)
            finally:
                if non_melee:
                    self._non_melee_direction_active = False
        return True

    def cast(self, spell_name, direction):
        with self.atom_operation():
            dy, dx = direction
            direction = self.calc_direction(self.blstats.y, self.blstats.x, self.blstats.y + dy, self.blstats.x + dx)
            success = [False]

            def type_letters():
                # while f'{letter} - ' not in '\n'.join(self.single_popup):
                #     yield A.TextCharacters.SPACE
                # if self.single_message.startswith("You fail to cast the spell correctly."):
                #     return
                if 'You are too impaired' in self.message:
                    return
                yield self.character.known_spells[spell_name]
                for _ in range(3):
                    if 'In what direction?' in self.message:
                        break
                    yield ' '
                if 'In what direction?' in self.message:
                    success[0] = True
                    yield direction

            self.step(A.Command.CAST, type_letters())
            if success[0]:
                self.stats_logger.log_event(f'cast_{spell_name}')
            else:
                self.last_cast_fail_turn[spell_name] = self._last_turn
                self.stats_logger.log_event(f'cast_fail_{spell_name}')

    def _weight_audit(self):
        """Check our weight model against the game: hack.c calc_capacity() gives the encumbrance level from
        inv_weight() - weight_cap() as (excess * 2 / wc) + 1, capped at 5; NLE reports the real level. Log each new
        disagreement (unknown containers / globs are skipped: their weight is a placeholder)."""
        inv_items = self.inventory.items
        wc = self.character.carrying_capacity
        real = int(self.blstats.carrying_capacity)
        all_it = getattr(inv_items, 'all_items', None)
        if all_it is not None:
            fast_k = (id(all_it), inv_items.total_weight, len(all_it), real, wc)
            if getattr(self, '_weight_audit_fast_k', None) == fast_k and real == 0:
                return
            self._weight_audit_fast_k = fast_k
            items = list(all_it)
        else:
            items = list(inv_items)
        ws = [i.weight() for i in items]
        if any(w >= 10000 for w in ws):
            return
        total = sum(ws)
        wc = self.character.carrying_capacity
        excess = total - wc
        est = 0 if excess <= 0 else (5 if wc <= 1 else min((excess * 2 // wc) + 1, 5))
        real = int(self.blstats.carrying_capacity)
        key = (est, real, total)
        n_game = int((self.last_observation['inv_letters'] != 0).sum()) if self.last_observation is not None else -1
        if real > est and est == 0 and total > 0 and len(items) == n_game:
            # the game says we're over capacity (hack.c calc_capacity: inv_weight() > weight_cap()), so the real cap
            # is below what we carry: wounded legs (-100 each) aren't in NLE's status. Keep under that bound a while.
            # B14 (disc17 s10280): only with a fresh inventory (a just-worn plate mail not yet parsed gave bound 358 and
            # the pack planner dropped sword, wands, rings, bag), and never below the cap - 200 (weight_cap: legs only)
            raw = getattr(self, '_cap_raw', wc)
            self._cap_bound = (max(total - 1, raw - 200), self.blstats.time + 100)
        key = (est, real, total)
        if est != real and getattr(self, '_weight_audit_last', None) != key:
            self._weight_audit_last = key
            n = self.__dict__.setdefault('_weight_audit_n', [0])
            n[0] += 1
            if n[0] <= 40:
                heavy = sorted(zip(ws, (i.text for i in items)), reverse=True)
                zero = [t[:30] for w, t in heavy if w <= 0]
                heavy = [(w, t[:40]) for w, t in heavy if w > 0] + [('zero', zero)]
                n_game = int((self.last_observation['inv_letters'] != 0).sum())
                heavy.append(('n_items', len(items), 'n_game', n_game))
                poly = self.character.prop.polymorph
                self.log(f'WEIGHT audit: model says level {est} (carried {total}, cap {wc}) but the game says {real}; '
                         f'poly={poly} legs={self.blstats.time < getattr(self, "_wounded_legs_until", -1)} items {heavy}')

    def kick(self, y, x=None):
        if x is not None and self.glyphs[y,x] in G.DOOR_CLOSED:
            from .door_reach import enforce_zoo_entry
            enforce_zoo_entry(self,(y,x),'KICK_OR_UNLOCK')
        # (2026-10-10) never kick (or unlock) the door of a closed shop: hunt5 s10926 read 'Closed for inventory', then a
        # caller without explore1's sign check kicked it ('How dare you break my door?') and the shopkeeper killed it
        if x is not None and jf_config.SHOP_DOOR_GUARD and self.glyphs[y, x] in G.DOOR_CLOSED and \
                (utils.engraving_could_be(self.inventory.engraving_below_me or '', 'Closed for inventory') or
                 any(max(abs(sy - y), abs(sx - x)) <= 1
                     for sy, sx in self.current_level().__dict__.get('closed_shop_signs', ()))):
            lv = self.current_level()
            lv.forbidden_until[y, x] = self.blstats.time + 100000
            self.log(f'SHOP closed for inventory: not kicking the door at {(y, x)}; the door is off limits')
            raise AgentPanic('closed shop door')
        # (2026-10-10, docs/soko_zoo.md #2) QUIET_UNLOCK: a kick wakes everything nearby (dokick.c wake_nearby) -- the
        # Sokoban zoo woke at once, a pyrolisk took 92 -> 25 HP; a key / lock pick / credit card opens the door
        # silently (lock.c pick_lock, a few turns). Locked doors are only kicked when we carry none.
        if jf_config.QUIET_UNLOCK and x is not None and self.glyphs[y, x] in G.DOOR_CLOSED:
            tool = next((i for i in self.inventory.items if i.is_unambiguous() and
                         i.objs[0].name in ('skeleton key', 'lock pick', 'credit card') and
                         'cursed' not in (i.text or '').replace('uncursed', '')), None)
            tries = self.__dict__.setdefault('_unlock_tries', {})
            k = (*self.current_level().key(), y, x)
            if tool is not None and tries.get(k, 0) < 6:
                tries[k] = tries.get(k, 0) + 1
                with self.atom_operation():
                    self.step(A.Command.APPLY)
                    self.type_text(self.inventory.items.get_letter(tool))
                    if 'direction' in (self.single_message or self.message or ''):
                        self.direction(self.calc_direction(self.blstats.y, self.blstats.x, y, x))
                self.log(f'UNLOCK door at {(y, x)} with {tool.text!r}: {(self.message or "")[:80]!r}')
                if 'succeed in unlocking' in (self.message or '') or 'succeed in picking the lock' in (self.message or '') or 'This door is not locked' in (self.message or ''):
                    try:
                        self.open_door(y, x)   # open it now -- the next kick call would re-lock it ('Lock it?')
                    except (AssertionError, AgentPanic):
                        pass
                return
        if self.blstats.time < self._no_kick_until:
            raise AgentPanic('legs too wounded to kick')
        if int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]) & nh.BL_MASK_LEV:
            # dokick.c: a levitating hero has "nothing to brace yourself against" and the kick takes no time; a
            # quaff-tested potion of levitation made the door loop spin into the turn-inactivity guard (disc10
            # 6621 ended on Dlvl 1). Wait the float out a little and let the caller pick something else.
            self._no_kick_until = self.blstats.time + 15
            self.search(5)
            raise AgentPanic('levitating: cannot kick')
        with self.panic_if_position_changes():
            with self.atom_operation():
                self.step(A.Command.KICK)
                if 'no shape for kicking' in self.message or 'cannot kick effectively' in self.message:
                    # wounded legs: the door-kicking loop retried until the turn-inactivity guard fired
                    self._no_kick_until = self.blstats.time + 100
                    self._wounded_legs_until = self.blstats.time + 100
                    raise AgentPanic('legs too wounded to kick')
                self.direction(self.calc_direction(self.blstats.y, self.blstats.x, y, x))
                if 'nothing to brace yourself against' in self.message:
                    self._no_kick_until = self.blstats.time + 15
                    raise AgentPanic('levitating: cannot kick')

    def _food_search_observation(self, owner, requested):
        # Diagnostic only. Read public cached state; never call BFS, refresh
        # inventory, consume RNG, or expose the independent native evaluator.
        if os.environ.get('JF_FOOD_ROUTE_TRACE') != '1':
            return None
        try:
            bl = self.blstats
            items = self.inventory.items
            if bl.experience_level >= 8 or bl.hitpoints != bl.max_hitpoints or \
                    not getattr(items, '_inventory_valid', True) or \
                    getattr(items, '_refreshing', False):
                return None
            if any(i.category == nh.FOOD_CLASS for i in flatten_items(items)):
                return None
            level = self.current_level()
            stairs = [[int(y), int(x)] for y, x in
                      zip(*utils.isin(level.objects, G.STAIR_DOWN).nonzero())]
            return dict(owner=owner, requested=int(requested), t=int(bl.time),
                        pos=[int(bl.y), int(bl.x)], level=[int(v) for v in level.key()],
                        xl=int(bl.experience_level), hp=int(bl.hitpoints),
                        hunger=int(bl.hunger_state), known_food_units=0,
                        milestone=self.global_logic.milestone.name,
                        known_downstairs=stairs,
                        route_reachability='not evaluated; no BFS',
                        inventory_scope='observed main pack and checked contents only')
        except Exception as error:
            self.log(f'FOODROUTE observation unavailable: {type(error).__name__}')
            return None

    def _record_food_search(self, before):
        if before is None:
            return
        try:
            import json
            state = self.__dict__.setdefault('_food_search_trace', {'last': -1000, 'owners': {}})
            owner = state['owners'].setdefault(before['owner'],
                                              {'calls': 0, 'requested': 0, 'public_elapsed_moves': 0})
            owner['calls'] += 1
            owner['requested'] += before['requested']
            owner['public_elapsed_moves'] += max(0, int(self.blstats.time) - before['t'])
            if int(self.blstats.time) - state['last'] >= 100:
                state['last'] = int(self.blstats.time)
                self.log('FOODROUTE ' + json.dumps(dict(before=before,
                         after_t=int(self.blstats.time), owners=state['owners']), sort_keys=True))
        except Exception as error:
            self.log(f'FOODROUTE receipt unavailable: {type(error).__name__}')

    def search(self, max_count=1, *, strategic_owned=False):
        assert max_count >= 1
        if not getattr(self, '_local_door_loaded', False):
            from .local_door_policy import from_config
            self._local_door_policy = from_config(self)
            self._local_door_loaded = True
        if (not strategic_owned and self._local_door_policy is not None
                and self._local_door_policy.try_search(sys._getframe(1).f_code.co_name)):
            return True
        if not strategic_owned and jf_config.HUNGER_FOOD_EXCURSION and self.global_logic.food_excursion.request_search(
                sys._getframe(1).f_code.co_name):
            self.call_update_functions()
        trace = self._food_search_observation(sys._getframe(1).f_code.co_name, max_count)
        if os.environ.get('JF_PACK_FOOD_TRACE') == '1':
            try:
                import json
                from .exploration_trace import capture_search
                bl = self.blstats
                self.log('SEARCH decision ' + json.dumps(dict(
                    t=int(bl.time), level=list(map(int, self.current_level().key())),
                    position=[int(bl.y), int(bl.x)], requested=int(max_count),
                    owner=sys._getframe(1).f_code.co_name,
                    public_hp=[int(bl.hitpoints), int(bl.max_hitpoints)],
                    public_hunger=int(bl.hunger_state),
                    public_controller_snapshot=capture_search(self)), sort_keys=True))
            except Exception as error:
                if not getattr(self, '_search_decision_trace_error', False):
                    self.log(f'SEARCH decision unavailable: {type(error).__name__}')
                self._search_decision_trace_error = True
        search_trace_start = (int(self.step_count), int(self.blstats.time),
                              int(self.blstats.y), int(self.blstats.x))
        with self.panic_if_position_changes():
            with self.atom_operation():
                if max_count > 1:
                    self.type_text(str(max_count))
                self.step(A.Command.SEARCH)
                # TODO: estimate the real number of searches
                self.current_level().search_count[self.blstats.y, self.blstats.x] += max_count
                if 'You find ' in self.message:
                    self.check_terrain(force=True)
        if os.environ.get('JF_PACK_FOOD_TRACE') == '1':
            import json
            self.log('SEARCH completed ' + json.dumps(dict(
                start_step=search_trace_start[0], start_t=search_trace_start[1],
                start_position=list(search_trace_start[2:]), requested=int(max_count),
                end_step=int(self.step_count), end_t=int(self.blstats.time),
                end_position=[int(self.blstats.y), int(self.blstats.x)],
                observed_message=self.message,
                scope='Public completion boundary; elapsed time is not necessarily search attempts (speed/interruption/preemption).'), sort_keys=True))
        self._record_food_search(trace)
        return True

    def _bind_arrival_stair(self, origin, origin_pos, direction):
        """Bind public reciprocal terrain, not a possibly displaced hero landing.

        NetHack 3.6.7 do.c:1488-1511 places stair arrivals, then
        do.c:1217-1240,1561-1564 can move the hero one square on collision.
        An ambiguous or unobserved endpoint remains unbound.
        """
        arrival = self.current_level()
        landing = (int(self.blstats.y), int(self.blstats.x))
        reciprocal = G.STAIR_UP if direction == '>' else G.STAIR_DOWN
        self.update_level()
        if arrival.objects[landing] not in reciprocal:
            self.check_terrain(force=True)
        if arrival.objects[landing] in reciprocal:
            endpoint = landing
        else:
            candidates = [(int(y), int(x)) for y, x in
                          zip(*utils.isin(arrival.objects, reciprocal).nonzero())
                          if max(abs(int(y) - landing[0]), abs(int(x) - landing[1])) <= 1]
            endpoint = candidates[0] if len(candidates) == 1 else None
        old = origin.stair_destination.pop(origin_pos, None)
        if old is not None and old[0] == arrival.key() and \
                arrival.stair_destination.get(old[1]) == (origin.key(), origin_pos):
            del arrival.stair_destination[old[1]]
        if endpoint is None:
            self.log(f'STAIR binding unresolved: {origin.key()} {origin_pos} -> {arrival.key()} near {landing}')
            return
        origin.stair_destination[origin_pos] = (arrival.key(), endpoint)
        arrival.stair_destination[endpoint] = (origin.key(), origin_pos)
        if endpoint != landing:
            self.log(f'STAIR displaced arrival: landing {landing}, public stair {endpoint}')

    def direction(self, y, x=None):
        if x is not None:
            dir = self.calc_direction(self.blstats.y, self.blstats.x, y, x)
        else:
            dir = y

        action = {
            'n': A.CompassDirection.N, 's': A.CompassDirection.S,
            'e': A.CompassDirection.E, 'w': A.CompassDirection.W,
            'ne': A.CompassDirection.NE, 'se': A.CompassDirection.SE,
            'nw': A.CompassDirection.NW, 'sw': A.CompassDirection.SW,
            '>': A.MiscDirection.DOWN, '<': A.MiscDirection.UP,
            '.': A.MiscDirection.WAIT,
        }[dir]

        self.step(action)
        return True

    def _soko_terrain_refresh(self, lv, push_boundary=False):
        """Reconcile public known holes, never hidden object state.

        Push planning refreshes once per native turn, including the first solver
        decision after a push. Failed views retain a five-turn backoff. Ordinary
        callers retain their original cadence. pager.c:229-230 limits this view
        to known terrain; hack.c:235-239 removes a genuinely plugged hole.
        """
        now = int(self.blstats.time)
        if push_boundary and getattr(lv, '_terrain_push_t', None) == now:
            return False
        last = getattr(lv, '_terrain_failed_t' if push_boundary else '_terrain_try_t', -999)
        if now - last < 5:
            return False
        lv._terrain_try_t = now
        try:
            if self.check_terrain(force=True):
                before = set(getattr(lv, 'soko_holes', ()))
                lv._terrain_holes_t = now
                lv.soko_holes = set((int(yy), int(xx)) for yy, xx in
                                    zip(*utils.isin(lv.objects, G.TRAPS).nonzero()))
                if push_boundary:
                    lv._terrain_push_t = now
                    self.log(f'SOKO push board refreshed: holes {len(before)}->{len(lv.soko_holes)}')
                return True
        except (AgentPanic, AssertionError):
            pass
        lv._terrain_failed_t = now
        return False

    def move(self, y, x=None):
        if x is not None:
            dir = self.calc_direction(self.blstats.y, self.blstats.x, y, x)
        else:
            dir = y

        expected_y = self.blstats.y + ('s' in dir) - ('n' in dir)
        expected_x = self.blstats.x + ('e' in dir) - ('w' in dir)

        lv = self.current_level()
        if jf_config.SOKO_TERRAIN_HOLES and lv.dungeon_number == Level.SOKOBAN and \
                (expected_y, expected_x) != (self.blstats.y, self.blstats.x) and \
                nh.glyph_is_object(int(self.glyphs[expected_y, expected_x])) and \
                self.blstats.time - getattr(lv, '_terrain_holes_t', -999) >= 20:
            # (2026-09-30) an item on the square can hide a hole on screen -- and a monster's wand of digging makes new
            # holes on a solved level (muse.c; s10313 fell through one twice): ask NetHack's memory before stepping
            self._soko_terrain_refresh(lv)
            if lv.objects[expected_y, expected_x] in G.TRAPS:
                self.log(f'SOKO hole under an item at {(expected_y, expected_x)} (#terrain): not stepping there')
                raise AgentPanic('sokoban: hole under an item')

        if (expected_y != self.blstats.y or expected_x != self.blstats.x) \
                and self.monster_tracker.monster_mask[expected_y, expected_x]:
            # TODO: consider handling it in different way, since this situation is sometimes expected
            # (bug fix 2026-09-29) the same blocked tile over and over (disc1 s62801: 304 times at (10,33) over 1100
            # turns of open_visit_search): after 20 blocks within 200 turns keep paths off it for 100 turns
            key = (*self.current_level().key(), expected_y, expected_x)
            cnt = self.__dict__.setdefault('_blocked_tiles', {})
            n, t0 = cnt.get(key, (0, self.blstats.time))
            if self.blstats.time - t0 > 200:
                n, t0 = 0, self.blstats.time
            cnt[key] = (n + 1, t0)
            g = self.glyphs[expected_y, expected_x]
            # (2026-09-30) a floating eye we can hit safely (blindfold / something to throw): after 3 blocks, not 20
            # (dbg129 s10307: an eye drifting in soko1's top corridor, 9 blocks, 1500 turns, 3 elven daggers unused)
            eye_safe = MON.is_monster(g) and MON.permonst(g).mname == 'floating eye' and self._feye_can_safe_attack()
            if (n + 1 >= 20 or (eye_safe and n + 1 >= 3)) and MON.is_monster(g) and \
                    MON.permonst(g).mname in self._FIGHT_PASSIVE:
                # (2026-09-29) a passive blocker (a spotted jelly on Sokoban's top level, sok1 s10033: 6300 turns): attack it
                self._attack_blocker = (*self.current_level().key(), expected_y, expected_x, self.blstats.time)
                cnt.pop(key, None)
            elif n + 1 >= 20 and jf_config.BLOCKED_TILE_FORBID:
                self.current_level().forbidden_until[expected_y, expected_x] = self.blstats.time + 100
                cnt.pop(key, None)
                self.log(f'GOTO tile {(expected_y, expected_x)} blocked by a monster 20 times: avoiding it for 100 turns')
            mname = MON.permonst(g).mname if MON.is_monster(g) else 'invisible/unknown'
            if jf_config.CONFIRMED_BLOCKER_COOLDOWN > 0 and \
                    mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS:
                # A failed route is new public routing evidence, even if the
                # monster disappears behind a wall on the next update. Lighting
                # alone is not visibility (vision.c:703-728). Retain this actual
                # obstruction briefly; do not change combat selection or remove
                # the movement invariant. Slow species still move (monst.c:308,
                # 1696), so this is a bounded routing cooldown, not a permanent wall.
                until = self.blstats.time + jf_config.CONFIRMED_BLOCKER_COOLDOWN
                lv = self.current_level()
                lv.forbidden_until[expected_y, expected_x] = max(
                    lv.forbidden_until[expected_y, expected_x], until)
                self.log(f'GOTO confirmed blocker {(expected_y, expected_x)} {mname}: '
                         f'avoiding for {jf_config.CONFIRMED_BLOCKER_COOLDOWN} turns')
            pea = 'peaceful ' if self.monster_tracker.peaceful_monster_mask[expected_y, expected_x] else ''
            raise AgentPanic(f'Monster on a next tile when moving: ({expected_y},{expected_x}) {pea}{mname}')

        # (ours) JF_SOKO_GUARD: in Sokoban only the solver pushes boulders (it steps with direction(), not move()).
        # Other strategies' moves pushed boulders off the plan: eat_corpses_from_ground walked into one, fight2
        # stepped into one and plugged a hole (s10013, BHOFFPLAN) -- and a Sokoban push can't be undone
        if os.environ.get("JF_SOKO_GUARD") == "1" and self.current_level().dungeon_number == Level.SOKOBAN and \
                (expected_y != self.blstats.y or expected_x != self.blstats.x) and \
                self.global_logic.soko_boulders()[expected_y, expected_x]:
            self.current_level().forbidden_until[expected_y, expected_x] = self.blstats.time + 1
            raise AgentPanic(f'SOKO GUARD: no boulder pushes outside the solver ({expected_y},{expected_x})')

        # (bug fix 2026-09-30) RETREAT_REST: not back down into the level we just fled until HP is (nearly) full --
        # dev118 s10295 fled a black unicorn at 38/57, went back down at 47/57 47 turns later, and died there
        from .movement_admission import retreat_rest_blocks
        if retreat_rest_blocks(self,dir,expected_y,expected_x):
            if getattr(self, '_retreat_rest_logged', None) != self._last_retreat_t:
                self._retreat_rest_logged = self._last_retreat_t
                self.log(f'RETREAT_REST: resting before going back down (hp {self.blstats.hitpoints}/'
                         f'{self.blstats.max_hitpoints})')
            self.search(5)
            raise AgentPanic('resting before going back down to the level we fled')

        # TODO: portals
        if dir in ['<', '>']:
            level = self.current_level()
            # (logging 2026-09-29) who takes the stairs: a Dlvl 7<->8 ping-pong in sok3 couldn't be traced to its strategy
            try:
                names = [f.f_code.co_name for f in [sys._getframe(i) for i in range(1, 7)]]
                names = [n for n in names if n not in ('f', 'f2', 'wrapper', 'move', 'strategy', '<lambda>')][:4]
                self.log(f'STAIRS {dir} from {level.key()} by {"/".join(names)}')
            except Exception:  # noqa: BLE001
                pass
            with self.global_logic.dive.stair_transition(level, (expected_y, expected_x), dir), self.atom_operation():
                self.direction(dir)
                assert self.current_level().key() != level.key(), self.message
                self._bind_arrival_stair(level, (expected_y, expected_x), dir)

        else:
            from_y, from_x = self.blstats.y, self.blstats.x
            was_in_pit = self.in_pit()
            was_in_web = self.in_web()
            move_before = {'t': int(self.blstats.time),
                           'level': list(map(int, self.current_level().key())),
                           'position': [int(from_y), int(from_x)],
                           'condition': int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]),
                           'target_glyph': int(self.glyphs[expected_y, expected_x]),
                           'teleportitis': bool(self.character.teleportitis)}
            self.direction(dir)

            # hack.c:1227-1233: climbing consumes movement without displacement,
            # including the successful climb. The route must retry from this square.
            # Fast/Very_fast allows multiple actions per monster turn; a
            # valid climb response need not advance BL_TIME (hack.c movement).
            pit_response = any(text in self.message for text in
                ('You are still in a pit', 'You crawl to the edge of the pit', 'You climb from the pit'))
            # trap.c:3125-3131 uses Norep for failed climbs: an ambient
            # message may be the only visible text. A position-bound public
            # pit memory remains valid until an observed exit or displacement.
            if (self.blstats.y, self.blstats.x) == (from_y, from_x) and (
                    was_in_pit or pit_response):
                self.log(f'MOVE pit climb without displacement: re-plan from current square; '
                         f'prior_known={was_in_pit} ambient={bool(self.message and not pit_response)} '
                         f'msg={self.message[:80]!r}')
                return False

            web_response = ('You are stuck to the web.' in self.message or
                            any(text in self.message for text in self._WEB_OUT))
            if (self.blstats.y, self.blstats.x) == (from_y, from_x) and (was_in_web or web_response):
                self.log(f'MOVE web struggle without displacement: re-plan from current square; '
                         f'prior_known={was_in_web} other_message={bool(self.message and not web_response)} '
                         f'msg={self.message[:80]!r}')
                return False

            if self.blstats.y != expected_y or self.blstats.x != expected_x:
                import json
                from .movement_admission import public_involuntary_displacement
                from .command_protocol import at_command_boundary
                displaced_after = dict(t=int(self.blstats.time),
                    level=list(map(int,self.current_level().key())),
                    position=[int(self.blstats.y),int(self.blstats.x)],
                    condition=int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]))
                if public_involuntary_displacement(move_before, displaced_after,
                        not any(self.last_observation['misc']) and at_command_boundary(self)):
                    self._public_displacement_epoch = getattr(self,'_public_displacement_epoch',0)+1
                    self.log('MOVE known-teleportitis distant displacement '+json.dumps(dict(
                        before=move_before,after=displaced_after,expected=[int(expected_y),int(expected_x)],
                        limits='Public displacement; hidden cause unproven. Replan from actual position.'),sort_keys=True))
                    return False
                # the map thought this was a doorless doorway, but the door is intact: remember it as a
                # door so BFS stops planning diagonal steps through it (a b5 dive looped on this)
                if 'diagonally out of an intact doorway' in self.message:
                    self.current_level().intact_doors[from_y, from_x] = True
                elif 'diagonally into an intact doorway' in self.message:
                    self.current_level().intact_doors[expected_y, expected_x] = True
                elif 'This door is locked' in (self.message or '') and \
                        (self.blstats.time < self._no_kick_until or
                         int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]) & nh.BL_MASK_LEV):
                    # (bug fix 2026-09-30) levitating (or legs wounded) we can't kick it open, and bumping it takes no
                    # time: dev103 s10293 walked N into it 8271 times (turn-inactivity panics). Path around it a while
                    self.current_level().forbidden_until[expected_y, expected_x] = self.blstats.time + 50
                    self.log(f'GOTO locked door at {(expected_y, expected_x)} and no kick: avoiding it for 50 turns')
                elif jf_config.FROZEN_PET_AVOID and 'is in the way' in (self.message or '') and \
                        (self.message or '').startswith('You stop.'):
                    # uhitm.c: a pet won't swap in a shop or onto rock ('You stop.  Your kitten is in the way!'): ~800 such
                    # bumps in disc36. Path around it for 10 turns.
                    self.current_level().forbidden_until[expected_y, expected_x] = self.blstats.time + 10
                    from .movement_admission import public_pet_refusal
                    from .command_protocol import at_command_boundary
                    after = dict(level=list(map(int, self.current_level().key())),
                                 position=[int(self.blstats.y), int(self.blstats.x)],
                                 condition=int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]))
                    if public_pet_refusal(move_before, after, self.message or '',
                                          not any(self.last_observation['misc']) and at_command_boundary(self)):
                        self.log('MOVE expected pet refusal: no displacement; existing ten-turn avoidance retained')
                        return False
                elif "doesn't seem to move" in (self.message or '') and jf_config.FROZEN_PET_AVOID:
                    # (2026-10-09) uhitm.c: a frozen / paralysed pet (a floating eye's gaze) refuses the swap 5 times in 6.
                    # dev193 s10386 walked into its large dog 976 times over T8801-11653. Path around it a while.
                    self.current_level().forbidden_until[expected_y, expected_x] = self.blstats.time + 20
                    if getattr(self, '_frozen_pet_logged', None) != self.blstats.time:
                        self._frozen_pet_logged = self.blstats.time
                        self.log(f'GOTO frozen pet at {(expected_y, expected_x)}: avoiding it for 20 turns')
                # Exceptional-path public receipt only; no native oracle, extra
                # observation commands, RNG or routing decisions. Retain the
                # starting condition even when stun/confusion ends on this move.
                import json
                self.log('MOVE mismatch public ' + json.dumps({
                    'before': move_before,
                    'expected': [int(expected_y), int(expected_x)],
                    'after': {'t': int(self.blstats.time),
                              'level': list(map(int, self.current_level().key())),
                              'position': [int(self.blstats.y), int(self.blstats.x)],
                              'condition': int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])},
                    'prior_bound_pit': bool(was_in_pit), 'prior_bound_web': bool(was_in_web),
                    'message': self.message or '', 'scope': 'public observations only'}, sort_keys=True))
                raise AgentPanic(f'agent position do not match after "move": '
                                 f'expected ({expected_y}, {expected_x}), got ({self.blstats.y}, {self.blstats.x}) '
                                 f'msg={(self.message or "")[:70]!r}')

    def hands_welded(self):
        """engrave.c/do_wear.c freehand(): a cursed (welded) two-hander, or a cursed weapon with a shield,
        leaves no free hand -- engraving, taking armor off, #untrap and #loot then fail without a turn
        (a welded dwarvish mattock: 2703 'cannot release your weapon' and 270 'no free hand' asserts)."""
        main = self.inventory.items.main_hand
        if main is None or main.status != Item.CURSED:
            return False
        return bool(getattr(main.objs[0], 'bi', False)) or self.inventory.items.off_hand is not None

    def _weld_prayer_due(self):
        """WELD_PRAY: diving with the hands welded to a two-hander, or to a weapon beside a cursed shield -- exactly
        pray.c's TROUBLE_UNUSEABLE_HANDS (welded(uwep) && !freehand()), a major trouble the prayer fixes; a welded
        one-hander beside an uncursed shield is only minor trouble, which a Luck-0 prayer leaves alone."""
        from .global_logic import Milestone
        in_scope = self.global_logic.dive.diving or (
            jf_config.PRE_SOKO_AND_LOWER_DESP_PRAY_V1
            and self.global_logic.milestone >= Milestone.FIND_SOKOBAN
        )
        if self.prayer_failed or not in_scope or self.character.prop.polymorph:
            return False
        main = self.inventory.items.main_hand
        if main is None or main.status != Item.CURSED:
            return False
        shield = self.inventory.items.off_hand
        if not (getattr(main.objs[0], 'bi', False) or (shield is not None and shield.status == Item.CURSED)):
            return False
        return self.is_safe_to_pray(jf_config.WELD_PRAY_GAP)

    def has_free_hand(self):
        """NetHack 3.6.7 engrave.c:431-435 freehand():
        (!uwep || !welded(uwep) || (!bimanual(uwep) && (!uarms || !uarms->cursed))).
        Conservative on unknown shield BUC: require shield absent or known UNCURSED/BLESSED."""
        main = self.inventory.items.main_hand
        if main is None or main.status != Item.CURSED:
            return True
        if bool(getattr(main.objs[0], 'bi', False)):
            return False
        shield = self.inventory.items.off_hand
        return shield is None or shield.status in (Item.UNCURSED, Item.BLESSED)

    def can_engrave(self):
        # engrave.c:574-577: any implement on an altar invokes altar_wrath
        # instead of writing; no protective engraving is made.
        if self.current_level().objects[self.blstats.y, self.blstats.x] == SS.S_altar:
            return False
        if self.character.prop.polymorph:
            return False  # TODO: only for handless monsters (which cannot write)
        if jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_FREEHAND_DEMON_FIX_V1:
            if not self.has_free_hand():
                return False
        elif self.hands_welded():
            return False
        if self.character.prop.blind and os.environ.get("JF_BLIND_NO_ELBERETH") == "1":
            # (ours) engrave.c: blind, each letter garbles 1 in 11 (plus dust's 1 in 25), so only ~1/3 of
            # Elbereths come out right; it also wipes the old engraving, and we can't read it back -- the
            # dig-dive's ravens (claws blind) killed 29/300 games while it re-engraved at low HP
            return False
        return (self.blstats.y, self.blstats.x) != self._forbidden_engrave_position

    def _elbereth_wand(self):
        """(ours) JF_ELBERETH_BURN: a known, not-empty wand of digging or fire to engrave Elbereth with. engrave.c
        wipe_engr_at(): dust (fingers) smudges whenever you are hit or something walks over it; BURN erodes only from
        magic (1/2) or on ice, ENGRAVE (digging) rarely. Never lightning (it blinds). mon.c setmangry(): attacking
        from the square still erases any Elbereth, so the gain is while resting."""
        if os.environ.get("JF_ELBERETH_BURN") != "1" or self.character.prop.blind:
            return None
        # ELBERETH_DIG_WAND (test): False keeps the digging wand's charges for the last resort's dig-down escape.
        # In Sokoban, dig.c:222,582 (!Can_dig_down) forbids digging down anyway, while engrave.c:749-756
        # lets WAN_DIGGING carve zero-smudge ENGRAVE Elbereth during Sokoban combat emergencies.
        names = ('digging', 'fire') if jf_config.ELBERETH_DIG_WAND else ('fire',)
        if ('digging' not in names and self.current_level().dungeon_number == Level.SOKOBAN
                and (jf_config.SOKO_DIG_WAND_ELBERETH_V1 or (
                    (jf_config.SOKO_WAND_CONSERVE_V1 or jf_config.SOKO_ELB_WAND_AND_TYPO_V1 or jf_config.SOKO_DIG_WAND_ONLY_V1)
                    and (self.blstats.hitpoints < (0.70 if (jf_config.SOKO_ELB_WAND_AND_TYPO_V1 or jf_config.SOKO_DIG_WAND_ONLY_V1) else 0.60) * self.blstats.max_hitpoints
                         or self.losing_fight()
                         or (jf_config.SOKO_ELB_WAND_AND_TYPO_V1
                             and bool(self.inventory.engraving_below_me)
                             and (self.inventory.engraving_below_me or '').lower() != 'elbereth'))
                ))):
            names = names + ('digging',)
        if jf_config.ELBERETH_LIGHTNING and self.blstats.hitpoints < 0.5 * self.blstats.max_hitpoints:
            # (2026-09-30, David) lightning burns too (engrave.c), but blinds for up to 50 turns: only in an emergency;
            # the rest keeps going blind on our own burned square (dive_logic elbereth_rest, _burned_elbereth)
            names = names + ('lightning',)
        for name in names:
            for i in self.inventory.items:
                if i.is_wand() and i.is_unambiguous() and i.object.name == name and \
                        not self.inventory.is_known_empty(i) and i.comment != 'EMPT' and \
                        not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit() and
                             int(i.uses.split(':')[1]) <= 0):
                    return i
        return None

    def engrave(self, text):
        if not jf_config.SUSTENANCE_PLAN:
            return self._engrave_with_retries(text)
        from .sustenance_plan import get
        before = (self.current_level().key(), int(self.blstats.y), int(self.blstats.x), int(self.blstats.hitpoints))
        try:
            return self._engrave_with_retries(text)
        finally:
            if text == 'Elbereth':get(self).note_ward(before)

    def _engrave_with_retries(self, text):
        """(2026-09-30) wrapper: an Elbereth that doesn't come out right under attack is not retried forever -- Luna
        autopsies q18esc s10289/10294/10296/10300: re-engraving next to attacking monsters (gargoyle, shark, fire
        ants), each try garbled ('El??'), a free turn of hits every time, dead."""
        ret = self._engrave_impl(text)
        # (2026-10-09) engrave.c:1055 -- each dust character has a 1/25 typo chance: (24/25)^8 = 72% come out right
        # ('El<ereth', 'ElberPth' in the disc83 Sokoban deaths, then the bot meleed from the useless square). When the
        # fight is predicted lost (losing_fight), rewrite at once, up to 3 tries in all (~98%).
        if text == 'Elbereth' and (jf_config.ELBERETH_RETRY_LOSING or (
                jf_config.SOKO_ELB_WAND_AND_TYPO_V1
                and self.current_level().dungeon_number == Level.SOKOBAN)):
            for k in range(2):
                if (self.inventory.engraving_below_me or '').lower() == 'elbereth' or self.character.prop.blind:
                    break
                if jf_config.SOKO_ELB_WAND_AND_TYPO_V1 and not jf_config.ELBERETH_RETRY_LOSING:
                    bl_r = self.blstats
                    impaired_r = (self.character.prop.hallu
                                  or bool(getattr(bl_r, 'prop_mask', 0) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)))
                    if impaired_r or not ret:
                        break
                    adj_r = [m for m in self.get_visible_monsters()
                             if max(abs(m[1] - bl_r.y), abs(m[2] - bl_r.x)) <= 1
                             and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                    dive_r = self.global_logic.dive
                    if any(dive_r._melee_ignores_elbereth(m[3]) for m in adj_r):
                        break
                    if adj_r and not (self.losing_fight() or bl_r.hitpoints * 5 < bl_r.max_hitpoints * 3):
                        break
                elif not self.losing_fight():
                    break
                self.log(f'ELBERETH garbled {self.inventory.engraving_below_me!r} while losing: rewriting (try {k + 2})')
                ret = self._engrave_impl(text)
        if text == 'Elbereth' and (self.inventory.engraving_below_me or '').lower() == 'elbereth':
            self._elbereth_engraved_t = int(self.blstats.time)
            self._elbereth_engraved_hp = int(self.blstats.hitpoints)
        if text == 'Elbereth' and jf_config.ELBERETH_RETRY_CAP:
            ok = (self.inventory.engraving_below_me or '').lower() == 'elbereth'
            if not ok:
                bl = self.blstats
                adj_mons = [m for m in self.get_visible_monsters()
                            if max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 1
                            and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                adj = bool(adj_mons)
                key = (self.current_level().key(), bl.y, bl.x)
                fails = [t for t in self.__dict__.setdefault('_elb_fails', {}).get(key, []) if bl.time - t <= 10]
                fails.append(bl.time)
                self._elb_fails[key] = fails
                cap = 2
                _elb_unimp = (jf_config.ELBERETH_RETRY_UNIMPAIRED_V1
                              or ((jf_config.SOKO_DOMINATION_V1 or jf_config.SOKO_ELB_WAND_AND_TYPO_V1)
                                  and self.current_level().dungeon_number == Level.SOKOBAN))
                if _elb_unimp and adj and ret:
                    # NetHack 3.6.7 engrave.c:1055-1057: unimpaired dust engraving has
                    # (24/25)^8 = 72.1% success per try (7.8% chance of 2 typos in a row,
                    # only 0.6% chance of 4). Do not lock out Elbereth after 2 unlucky dust
                    # typos when unimpaired and every adjacent hostile respects Elbereth
                    # (monmove.c:175-181) on an engravable square.
                    impaired = (self.character.prop.blind or self.character.prop.hallu
                                or bool(getattr(bl, 'prop_mask', 0) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)))
                    dive = self.global_logic.dive
                    all_respect = not any(dive._melee_ignores_elbereth(m[3]) for m in adj_mons)
                    engravable = (self._forbidden_engrave_position != (bl.y, bl.x)
                                  and getattr(self, '_last_engrave_material_refusal', None)
                                  != (self.current_level().key(), int(bl.y), int(bl.x)))
                    if not impaired and all_respect and engravable:
                        cap = 4
                        if 2 <= len(fails) < cap:
                            self.log(f'ELBERETH unimpaired dust typo {len(fails)}/{cap} '
                                     f'({self.inventory.engraving_below_me!r}): allowing retry')
                elif (jf_config.SOKO_EXHAUST_ZAPPER_AND_ELB3_V1 and adj and ret and self.losing_fight()):
                    hp_low_3rd = bl.hitpoints * 5 < bl.max_hitpoints * 2
                    if not hp_low_3rd and jf_config.SOKO_H2H_BUGFIX_V1 and bl.hitpoints * 5 < bl.max_hitpoints * 3:
                        try:
                            import escalation
                            adj_dpt = sum(escalation.their_dpt(m[3].mname, bl.armor_class) for m in adj_mons)
                            hp_low_3rd = adj_dpt > 0 and (bl.hitpoints / adj_dpt) < 3.0
                        except Exception:  # noqa: BLE001
                            hp_low_3rd = False
                    if hp_low_3rd:
                        impaired = (self.character.prop.blind or self.character.prop.hallu
                                    or bool(getattr(bl, 'prop_mask', 0) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)))
                        dive = self.global_logic.dive
                        all_respect = not any(dive._melee_ignores_elbereth(m[3]) for m in adj_mons)
                        engravable = (self._forbidden_engrave_position != (bl.y, bl.x)
                                      and getattr(self, '_last_engrave_material_refusal', None)
                                      != (self.current_level().key(), int(bl.y), int(bl.x)))
                        if not impaired and all_respect and engravable:
                            cap = 3
                            if len(fails) == 2:
                                self.log(f'ELBERETH critical losing dust typo 2/3 '
                                         f'({self.inventory.engraving_below_me!r}, hp {bl.hitpoints}/{bl.max_hitpoints}): allowing 3rd try')
                if jf_config.FAINT_ELB_RETRY_V1 and adj and ret and bl.hunger_state >= Hunger.WEAK and cap < 5:
                    impaired = (self.character.prop.blind or self.character.prop.hallu
                                or bool(getattr(bl, 'prop_mask', 0) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)))
                    dive = self.global_logic.dive
                    all_respect = not any(dive._melee_ignores_elbereth(m[3]) for m in adj_mons)
                    engravable = (self._forbidden_engrave_position != (bl.y, bl.x)
                                  and getattr(self, '_last_engrave_material_refusal', None)
                                  != (self.current_level().key(), int(bl.y), int(bl.x)))
                    if not impaired and all_respect and engravable:
                        cap = 5
                if jf_config.EARLY_WATER_DEMON_FIX_V1 and adj and ret and cap < 6:
                    if any(getattr(m[3], 'mname', '') in ('water demon', 'Juiblex', 'Yeenoghu')
                           for m in adj_mons):
                        impaired = (self.character.prop.blind or self.character.prop.hallu
                                    or bool(getattr(bl, 'prop_mask', 0) & (nh.BL_MASK_CONF | nh.BL_MASK_STUN)))
                        dive = self.global_logic.dive
                        all_respect = not any(dive._melee_ignores_elbereth(m[3]) for m in adj_mons)
                        engravable = (self._forbidden_engrave_position != (bl.y, bl.x)
                                      and getattr(self, '_last_engrave_material_refusal', None)
                                      != (self.current_level().key(), int(bl.y), int(bl.x)))
                        if not impaired and all_respect and engravable:
                            cap = 6
                if adj and len(fails) >= cap:
                    self._elbereth_block = (key, bl.time + 20)
                    self.log(f'ELBERETH failed {len(fails)}x here under attack: no more engraving here for 20 turns')
        return ret

    def elbereth_blocked(self):
        b = getattr(self, '_elbereth_block', None)
        return b is not None and b[0] == (self.current_level().key(), self.blstats.y, self.blstats.x) and \
            self.blstats.time < b[1]

    def _engrave_impl(self, text):
        # Item-test callers can invoke engrave without checking can_engrave.
        if self.current_level().objects[self.blstats.y, self.blstats.x] == SS.S_altar:
            self.log('ENGRAVE refused altar: no protective writing; avoid altar wrath')
            return False
        assert '\r' not in text
        ret = False
        self._last_engrave_material_refusal = None
        def refresh_engraving():
            # invent.c:3567,3573-3585: ':' takes a turn while blind.
            # Don't spend an extra attacked turn inside this atomic action
            # before emergency healing can regain control (seed34128).
            if self.character.prop.blind:
                self.inventory.engraving_below_me = ''  # unverified, not success
                self.log('ELBERETH blind verification deferred: return control without floor LOOK')
            else:
                self.inventory.get_items_below_me()
                if (jf_config.EARLY_GRIND_MECH_V1 or jf_config.EG_ELB_TIMESTAMP_RACE_V1) and \
                        text == 'Elbereth' and (self.inventory.engraving_below_me or '').lower() == 'elbereth':
                    # Record timestamp INSIDE atom_operation() BEFORE __exit__ calls update_state()
                    # and preempts into combat_item_use/last_resort (fixes stale _elbereth_engraved_t race).
                    self._elbereth_engraved_t = int(self.blstats.time)
                    self._elbereth_engraved_hp = int(self.blstats.hitpoints)
        wand = self._elbereth_wand() if text == 'Elbereth' else None
        if wand is not None:
            letter = self.inventory.items.get_letter(wand)

            def wgen():
                nonlocal ret
                if 'What do you want to write with?' not in self.single_message:
                    self._forbidden_engrave_position = (self.blstats.y, self.blstats.x)
                    yield A.Command.ESC
                    return
                yield letter
                for _ in range(8):
                    m = self.single_message or ''
                    if re.search(r'What do you want to (burn|engrave|write)[a-z ]* here\?', m):
                        yield from text
                        yield '\r'
                        ret = True
                        return
                    if 'Do you want to add to the current engraving?' in m:
                        yield 'n'
                    elif self._observation['misc'][2]:
                        yield ' '
                    else:
                        yield A.Command.ESC
                        return

            with self.atom_operation():
                self.step(A.Command.ENGRAVE, wgen())
                if 'Nothing happens' in (self.message or '') or 'too worn out' in (self.message or ''):
                    self.inventory.mark_empty(wand)
                refresh_engraving()
            self.log(f'ELBERETH engraved with {wand.text!r}: ok={ret} msg={(self.message or "")[:80]!r}')
            if ret:
                if wand.object.name in ('fire', 'lightning'):
                    self._burned_elbereth = (self.current_level().key(), self.blstats.y, self.blstats.x)
                self.stats_logger.log_event('elbereth_write')
                return ret
            # fall back to the fingers

        def gen():
            nonlocal ret
            if 'What do you want to write with?' not in self.single_message:
                self._forbidden_engrave_position = (self.blstats.y, self.blstats.x)
                yield A.Command.ESC
                return
            yield '-'
            if 'Do you want to add to the current engraving?' in self.single_message:
                yield 'n'
            while self._observation['misc'][2]:
                yield ' '
            # engrave.c:974-980: dust cannot replace an ENGRAVE/BURN message.
            # This is a completed command, not a bad surface/input transaction.
            if 'You cannot wipe out the message that is' in self.single_message:
                self._last_engrave_material_refusal = (
                    self.current_level().key(), int(self.blstats.y), int(self.blstats.x))
                return
            if 'What do you want to write in the dust here?' not in self.single_message:
                self._forbidden_engrave_position = (self.blstats.y, self.blstats.x)
                yield A.Command.ESC
                return
            yield from text
            yield '\r'
            ret = True

        with self.atom_operation():
            self.step(A.Command.ENGRAVE, gen())
            refresh_engraving()

        if ret and text.lower() == 'elbereth':
            self.stats_logger.log_event('elbereth_write')
        return ret

    ######## NON-TRIVIAL HELPERS

    def neighbors(self, y, x, shuffle=True, diagonal=True):
        ret = []
        for dy in [-1, 0, 1]:
            for dx in [-1, 0, 1]:
                if dy == 0 and dx == 0:
                    continue
                if not diagonal and abs(dy) + abs(dx) > 1:
                    continue
                ny = y + dy
                nx = x + dx
                if 0 <= ny < C.SIZE_Y and 0 <= nx < C.SIZE_X:
                    ret.append((ny, nx))

        if shuffle:
            self.rng.shuffle(ret)
            pass

        return ret

    def _get_bfs_bflags(self):
        fl = getattr(self, '_bfs_bflags_cache', None)
        if fl is not None:
            return fl
        max_g = max(
            max(G.BOULDER), max(G.TRAPS), max(G.DOORS), max(G.MONS),
            max(self.UNSAFE_TRAPS), max(self.LEVEL_EXIT_TRAPS),
        ) + 1
        fl = np.zeros(max_g, dtype=np.uint8)
        for gv in G.BOULDER:
            fl[gv] |= 1
        for gv in G.TRAPS:
            fl[gv] |= 2
        for gv in self.UNSAFE_TRAPS:
            fl[gv] |= 4
        for gv in self.LEVEL_EXIT_TRAPS:
            fl[gv] |= 8
        slow_names = combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS
        for gv in G.MONS:
            if MON.permonst(gv).mname in slow_names:
                fl[gv] |= 16
        for gv in G.DOORS:
            fl[gv] |= 32
        self._bfs_bflags_cache = fl
        return fl

    def bfs(self, y=None, x=None, force_squeeze=False, *, _allow_boulders=False):
        bl = self.blstats
        if y is None:
            y = bl.y
        if x is None:
            x = bl.x

        is_cacheable = (not force_squeeze and not _allow_boulders
                        and y == bl.y and x == bl.x)
        if (is_cacheable and getattr(self, '_in_update_cycle', False) and self.last_bfs_step == self.step_count
                and getattr(self, '_bfs_cycle_cache', None) == (self._update_cycle_id, y, x, self.last_bfs_step)
                and hasattr(self, '_last_bfs_walkable')):
            self._bfs_walkable = self._last_bfs_walkable
            self._bfs_walkable_diagonally = self._last_bfs_walkable_diagonally
            return self.last_bfs_dis.copy()

        level = self.current_level()
        signature = None
        cur_grids = None
        use_fg = utils._FG is not None
        if is_cacheable:
            # These public memories also change the masks below, sometimes without
            # another native step. A distance-only cache must not overlook them.
            sessile = getattr(level, 'sessile', None)
            soko_holes = getattr(level, 'soko_holes', None)
            dig_ref = getattr(level, 'dig_tool_refused', None)
            ref_doors = getattr(level, 'refused_doors', None)
            angry_shk = bool(getattr(level, 'angry_shk', False))
            routing_memory = (
                tuple(sorted(sessile)) if sessile else (),
                tuple(sorted(soko_holes)) if soko_holes else (),
                dig_ref,
                tuple(sorted(ref_doors.items())) if ref_doors else (),
                self._carries_digging_tool() if dig_ref is not None else False,
                angry_shk,
                *((getattr(level, key).tobytes() for key in ('shop', 'shop_interior'))
                  if angry_shk else ()),
            )
            cur_grids = (
                self.glyphs, level.walkable, level.objects, level.forbidden,
                level.forbidden_until, level.petrify_until, level.intact_doors,
                self.monster_tracker.peaceful_monster_mask,
            )
            if use_fg:
                signature = (level.key(), int(y), int(x), self.inventory.items.total_weight,
                             self.inventory.items.gloves is None, self._last_turn,
                             self._allow_walking_through_traps_turn,
                             getattr(self, '_rust_exit_permission', None), routing_memory)
            else:
                signature = (level.key(), int(y), int(x), self.inventory.items.total_weight,
                             self.inventory.items.gloves is None, self._last_turn,
                             self._allow_walking_through_traps_turn,
                             getattr(self, '_rust_exit_permission', None), routing_memory,
                             *(array.tobytes() for array in cur_grids))
        last_grids = getattr(self, '_last_bfs_grids', None)
        if (is_cacheable and self.last_bfs_step == self.step_count
                and signature == getattr(self, '_last_bfs_signature', None)
                and hasattr(self, '_last_bfs_walkable')
                and (not use_fg or (last_grids is not None and utils._FG.grids_equal_tuple(cur_grids, last_grids)))):
            # A query from another origin replaces the working masks. Restore
            # the masks belonging to this cached distance map before path().
            if getattr(self, '_env_path_failure_trace', False) and \
                    not np.array_equal(self._bfs_walkable, self._last_bfs_walkable):
                count = self.__dict__.get('_bfs_mask_restore_count', 0) + 1
                self._bfs_mask_restore_count = count
                if count <= 5:
                    self.log(f'BFS cached route masks restored n={count}')
            self._bfs_walkable = self._last_bfs_walkable
            self._bfs_walkable_diagonally = self._last_bfs_walkable_diagonally
            if self._no_step_calls:
                self._bfs_cycle_cache = (self._update_cycle_id, y, x, self.last_bfs_step)
            return self.last_bfs_dis.copy()
        if getattr(self, '_env_path_failure_trace', False) and self.last_bfs_step == self.step_count:
            count = self.__dict__.get('_bfs_refresh_trace_count', 0) + 1
            self._bfs_refresh_trace_count = count
            if count <= 20 or count % 100 == 0:
                self.log(f'BFS cache refresh n={count}: same-step route inputs changed')

        rust_cell = _rust_permitted_cell(self, level)
        trap_mask = 0
        if self._last_turn - self._allow_walking_through_traps_turn > 50:
            trap_mask = 2
        elif jf_config.SAFE_TRAP_WALK:
            dive = self.global_logic.dive
            exits_ok = dive.diving and not (jf_config.CLIMB_NO_FALL and dive.climbing())
            trap_mask = 4 if exits_ok else (4 | 8)

        if (use_fg and rust_cell is None
                and self.glyphs.flags.c_contiguous and level.walkable.flags.c_contiguous
                and level.objects.flags.c_contiguous and self.monster_tracker.peaceful_monster_mask.flags.c_contiguous
                and level.forbidden.flags.c_contiguous and level.forbidden_until.flags.c_contiguous
                and level.petrify_until.flags.c_contiguous):
            bflags = self._get_bfs_bflags()
            walkable = utils._FG.bfs_build_walkable(
                self.glyphs, level.walkable, level.objects,
                self.monster_tracker.peaceful_monster_mask, level.forbidden,
                level.forbidden_until, level.petrify_until, bflags,
                int(self.blstats.time), bool(jf_config.TEMP_FORBID),
                bool(jf_config.HAZARD_FIXES and self.inventory.items.gloves is None),
                bool(_allow_boulders), int(trap_mask),
            )
            if (not _allow_boulders and level.dungeon_number == Level.SOKOBAN
                    and os.environ.get("JF_SOKO_GUARD") == "1"):
                walkable &= ~self.global_logic.soko_boulders()
            if level.dungeon_number == Level.SOKOBAN and jf_config.SOKO_HOLE_MEMORY:
                holes = level.__dict__.setdefault('soko_holes', set())
                for hy, hx in zip(*utils.isin(self.glyphs, G.TRAPS).nonzero()):
                    holes.add((int(hy), int(hx)))
                for hy, hx in list(holes):
                    g = self.glyphs[hy, hx]
                    if g in G.FLOOR or g in G.BOULDER:
                        holes.discard((hy, hx))
                    elif (hy, hx) != (y, x):
                        walkable[hy, hx] = False
            if level.dig_tool_refused is not None and self.blstats.time - level.dig_tool_refused < 5000 and \
                    self._carries_digging_tool():
                for (dy, dx), (iy, ix) in level.refused_doors.items():
                    if (dy, dx) != (y, x):
                        walkable[dy, dx] = False
                        continue
                    for ny, nx in {(dy + iy, dx + ix), (dy + iy, dx + (ix or 1)), (dy + iy, dx - (ix or 1)),
                                   (dy + (iy or 1), dx + ix), (dy - (iy or 1), dx + ix)}:
                        if (ny, nx) != (dy, dx) and 0 <= ny < walkable.shape[0] and 0 <= nx < walkable.shape[1] and \
                                max(abs(ny - dy - iy), abs(nx - dx - ix)) <= 1 and \
                                (ny - dy) * iy + (nx - dx) * ix > 0:
                            walkable[ny, nx] = False
        else:
            boulders = utils.isin(self.glyphs, G.BOULDER)
            if os.environ.get("JF_SOKO_GUARD") == "1" and level.dungeon_number == Level.SOKOBAN:
                boulders = boulders | self.global_logic.soko_boulders()   # remembered under monsters
            if _allow_boulders:
                boulders = np.zeros_like(boulders)
            walkable = level.walkable & ~boulders & \
                       ~self.monster_tracker.peaceful_monster_mask & \
                       ~level.forbidden
            if jf_config.TEMP_FORBID:
                walkable &= ~(level.forbidden_until > self.blstats.time)
            if jf_config.HAZARD_FIXES and self.inventory.items.gloves is None:
                walkable &= ~(level.petrify_until > self.blstats.time)
            # (bug fix 2026-09-29) SOKO_HOLE_MEMORY: a Sokoban hole under dropped items shows the items, not '^' -- sok1 s10029
            # fell through one right after a gold golem died on it and lost its plan. Remember holes until seen filled.
            if level.dungeon_number == Level.SOKOBAN and jf_config.SOKO_HOLE_MEMORY:
                holes = level.__dict__.setdefault('soko_holes', set())
                for hy, hx in zip(*utils.isin(self.glyphs, G.TRAPS).nonzero()):
                    holes.add((int(hy), int(hx)))
                for hy, hx in list(holes):
                    g = self.glyphs[hy, hx]
                    if g in G.FLOOR or g in G.BOULDER:   # plugged (floor) or a boulder sitting in it
                        holes.discard((hy, hx))
                    elif (hy, hx) != (y, x):
                        walkable[hy, hx] = False

            rust_was_walkable = bool(walkable[rust_cell]) if rust_cell is not None else False
            if trap_mask == 2:
                walkable &= ~utils.isin(level.objects, G.TRAPS)
            elif trap_mask == 4:
                walkable &= ~utils.isin(level.objects, self.UNSAFE_TRAPS)
            elif trap_mask == (4 | 8):
                walkable &= ~utils.isin(level.objects, self.UNSAFE_TRAPS | self.LEVEL_EXIT_TRAPS)

            # A bounded recovery can admit one necessary rust-trap tile, never
            # another trap type or foreign level. Preserve all other path masks.
            if rust_cell is not None:
                walkable[rust_cell] = rust_was_walkable

            if level.dig_tool_refused is not None and self.blstats.time - level.dig_tool_refused < 5000 and \
                    self._carries_digging_tool():
                for (dy, dx), (iy, ix) in level.refused_doors.items():
                    if (dy, dx) != (y, x):
                        walkable[dy, dx] = False
                        continue
                    for ny, nx in {(dy + iy, dx + ix), (dy + iy, dx + (ix or 1)), (dy + iy, dx - (ix or 1)),
                                   (dy + (iy or 1), dx + ix), (dy - (iy or 1), dx + ix)}:
                        if (ny, nx) != (dy, dx) and 0 <= ny < walkable.shape[0] and 0 <= nx < walkable.shape[1] and \
                                max(abs(ny - dy - iy), abs(nx - dx - ix)) <= 1 and \
                                (ny - dy) * iy + (nx - dx) * ix > 0:
                            walkable[ny, nx] = False

            for my, mx in list(zip(*np.nonzero(utils.isin(self.glyphs, G.MONS)))):
                mon = MON.permonst(self.glyphs[my][mx])
                if mon.mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS:
                    walkable[my, mx] = False
        if jf_config.SESSILE_MEMORY and level.sessile:
            # ...also while out of sight (see _update_level_sessile) -- but not in Sokoban (lit throughout: a monster
            # there would show), where a stale square cut the solver's pushes off (2026-09-29)
            soko_lit = level.dungeon_number == Level.SOKOBAN
            for (my, mx) in level.sessile:
                if (my, mx) != (y, x) and not soko_lit:
                    walkable[my, mx] = False

        if use_fg and walkable.flags.c_contiguous and level.objects.flags.c_contiguous and level.intact_doors.flags.c_contiguous:
            walkable_diagonally = utils._FG.bfs_build_diag(
                walkable, level.objects, level.intact_doors, self._get_bfs_bflags(),
            )
        else:
            walkable_diagonally = walkable & ~utils.isin(level.objects, G.DOORS) & (level.objects != -1) \
                & ~level.intact_doors
        # (2026-09-30) kept for the Sokoban solver: it plans walks on exactly what go_to will walk (a plan through a
        # square this BFS refuses sent the bot after unreachable stand squares for thousands of turns)
        self._bfs_walkable = walkable
        self._bfs_walkable_diagonally = walkable_diagonally
        if jf_config.ANGRY_SHK_AVOID and getattr(self.current_level(), 'angry_shk', False):
            lvl_ = self.current_level()
            keep = lvl_.shop | lvl_.shop_interior
            keep[self.blstats.y, self.blstats.x] = False   # never strand ourselves
            walkable = walkable & ~keep
            walkable_diagonally = walkable_diagonally & ~keep
            self._bfs_walkable = walkable
            self._bfs_walkable_diagonally = walkable_diagonally
        can_squeeze = (force_squeeze or self.inventory.items.total_weight <= 600) and \
            self.current_level().dungeon_number != Level.SOKOBAN
        dis = utils.bfs(y, x,
                        walkable=walkable,
                        walkable_diagonally=walkable_diagonally,
                        can_squeeze=can_squeeze,
                        )

        if is_cacheable:
            self.last_bfs_dis = dis
            self.last_bfs_step = self.step_count
            self._last_bfs_signature = signature
            if use_fg and cur_grids is not None:
                prev = getattr(self, '_last_bfs_grids', None)
                if prev is not None and len(prev) == len(cur_grids) and all(
                    a.dtype == b.dtype and a.shape == b.shape for a, b in zip(cur_grids, prev)
                ):
                    utils._FG.copy_grids_into(cur_grids, prev)
                else:
                    self._last_bfs_grids = tuple(a.copy() for a in cur_grids)
            self._last_bfs_walkable = self._bfs_walkable.copy()
            self._last_bfs_walkable_diagonally = self._bfs_walkable_diagonally.copy()
            if self._no_step_calls:
                self._bfs_cycle_cache = (self._update_cycle_id, y, x, self.last_bfs_step)

        return dis.copy()

    UNSAFE_TRAPS = frozenset({SS.S_polymorph_trap, SS.S_fire_trap, SS.S_sleeping_gas_trap, SS.S_magic_trap,
                              SS.S_anti_magic_trap, SS.S_rust_trap})
    LEVEL_EXIT_TRAPS = frozenset({SS.S_trap_door, SS.S_hole, SS.S_level_teleporter})

    def _diagonal_step_ok(self, masks, y, x, ty, tx):
        """The BFS rule for a diagonal step (y, x) -> (ty, tx) (utils.bfs)."""
        walkable, walkable_diagonally, can_squeeze = masks
        return bool(walkable_diagonally[ty, tx] and walkable_diagonally[y, x] and
                    (can_squeeze or walkable[ty, x] or walkable[y, tx]))

    def path(self, from_y, from_x, to_y, to_x, dis=None):
        if from_y == to_y and from_x == to_x:
            return [(to_y, to_x)]

        if dis is None or dis[from_y, from_x] != 0:
            # (bug fix 2026-09-29) a distance map from another origin (a stale BFS cache after a displacement) made
            # the walk back find no neighbour one step closer: 'assert chosen is not None' 45 times in disc12
            if dis is not None:
                self.last_bfs_step = -1
            dis = self.bfs(from_y, from_x)

        assert dis[to_y, to_x] != -1

        # Reconstruct only edges allowed by the graph used for BFS.
        # Known doors matter before any refusal; mention_walls may suppress
        # the engine warning. Keep learned-door exclusions as a fallback.
        masks = None
        if jf_config.PATH_DIAG_FIX and self.current_level().intact_doors.any():
            # (walkable, walkable diagonally, can squeeze): a diagonal step is refused only at those doorways
            refused = self.current_level().intact_doors
            masks = (~refused, ~refused, True)
        # (2026-10-10) ... and squeezes between two rock corners with > 600 carried (hack.c cant_squeeze_thru): the BFS
        # forbids them but the walk back could still pick one -- 'You are carrying too much to get through.' 7844
        # panics in one disc128 game, 2175 in another (105/396 games hit it). Use the BFS's own masks.
        bw = getattr(self, '_bfs_walkable', None)
        bwd = getattr(self, '_bfs_walkable_diagonally', None)
        if bw is not None and bwd is not None and bw.shape == dis.shape:
            can_sq = self.inventory.items.total_weight <= 600 and \
                self.current_level().dungeon_number != Level.SOKOBAN
            if masks is not None:
                masks = (bw & masks[0], bwd & masks[1], can_sq)
            else:
                # Reconstruct the SAME graph searched by BFS, including known
                # open doors at low weight. hack.c:820-831,877-884 rejects a
                # diagonal doorway step even when mention_walls hides the
                # refusal, so waiting for a message cannot establish legality.
                masks = (bw, bwd, can_sq)

        cur_y, cur_x = to_y, to_x
        path_rev = [(cur_y, cur_x)]
        while cur_y != from_y or cur_x != from_x:
            chosen = None
            for y, x in self.neighbors(cur_y, cur_x):
                if dis[y, x] == dis[cur_y, cur_x] - 1 and dis[y, x] >= 0:
                    if masks is None or y == cur_y or x == cur_x or \
                            self._diagonal_step_ok(masks, y, x, cur_y, cur_x):
                        chosen = (y, x)
                        break
                    if os.environ.get('JF_PACK_FOOD_TRACE') == '1':
                        count = self.__dict__.get('_path_bfs_edge_filter_count', 0) + 1
                        self._path_bfs_edge_filter_count = count
                        if count <= 10 or count % 100 == 0:
                            self.log(f'PATH BFS diagonal filtered n={count} '
                                     f'edge=({y},{x})->({cur_y},{cur_x})')
            # Filtering adds no RNG call; changed routes can still change the
            # number of reconstructed nodes and subsequent controller RNG.
            if chosen is None:
                raise AgentPanic('BFS path has no legal predecessor; re-plan before movement')
            path_rev.append(chosen)
            cur_y, cur_x = chosen

        assert dis[cur_y, cur_x] == 0 and from_y == cur_y and from_x == cur_x
        path = path_rev[::-1]
        assert path[0] == (from_y, from_x) and path[-1] == (to_y, to_x)
        return path

    ######## NON-TRIVIAL ACTIONS

    def _critical_healing_potion(self):
        """Existing emergency HP threshold, shared with the early priority guard."""
        if jf_config.LYCAN_FIXES and self.character.poly_hp_is_buffer():
            return None
        bl = self.blstats
        if not (bl.hitpoints < bl.max_hitpoints / 3 or bl.hitpoints < 8):
            return None
        return next((item for item in flatten_items(self.inventory.items)
                     if item.is_unambiguous() and item.category == nh.POTION_CLASS and
                     item.object.name in ('healing', 'extra healing', 'full healing')), None)

    @utils.debug_log('critical_healing')
    @Strategy.wrap
    def critical_healing(self):
        """Do not repeatedly cure blindness while a carried heal goes unused.

        potion.c:993-1011,1162-1185: healing restores HP; noncursed healing also
        cures timed blindness. Leave deadly-status horn/prayer ordering intact.
        """
        condition = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
        deadly = condition & (nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL |
                              nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        potion = self._critical_healing_potion() if not deadly else None
        if potion is None:
            yield False
        yield True
        self.log(f'CRITICAL healing before status maintenance: {potion.text!r} '
                 f'hp {self.blstats.hitpoints}/{self.blstats.max_hitpoints}, condition {condition:#x}')
        self.inventory.quaff(potion)
        self.log(f'CRITICAL healing result: hp {self.blstats.hitpoints}/{self.blstats.max_hitpoints}, '
                 f'condition {int(self.last_observation["blstats"][nh.NLE_BL_CONDITION]):#x}')

    @utils.debug_log('blind_combat_escape')
    @Strategy.wrap
    def blind_combat_escape(self):
        """A losing unseen fight outranks repeatedly curing combat blindness.

        Reuse the existing measured-loss signal, not hallucinated monster names.
        apply.c:1970-1973,2027-2044: a horn can fail or be immediately undone;
        zap.c:2234-2248,2438-2440: self zaps work without sight.
        """
        bl = self.blstats
        condition = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
        deadly = condition & (nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL |
                              nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        if (not jf_config.UNSEEN_LOSING or not self.character.prop.blind or deadly
                or self.character.prop.polymorph or bl.carrying_capacity >= 4):
            yield False
        level = self.current_level()
        if level.shop[bl.y, bl.x] or level.shop_interior[bl.y, bl.x]:
            yield False
        gl = self.global_logic
        dig = next(iter(gl._known(nh.WAND_CLASS, ('digging',), wand=True, top=True)), None) \
            if jf_config.LAST_RESORT_DIG and self._dig_down_possible() else None
        tele = next(iter(gl._known(nh.WAND_CLASS, ('teleportation',), wand=True, top=True)), None) \
            if jf_config.LR_TELEPORT and self._teleport_possible() else None
        # Reading a teleport scroll while blind cannot provide this escape.
        item = dig or tele
        if item is None or not self._losing_to_unseen_attacks(record=False, max_age=1):
            yield False
        yield True
        self.log(f'BLIND COMBAT escape before horn: {item.text!r} '
                 f'hp {bl.hitpoints}/{bl.max_hitpoints}')
        before = (bl.dungeon_number, bl.level_number, bl.y, bl.x)
        if dig is not None:
            self.zap(item, '>')
        else:
            self.teleport_escape(item)
        after = (self.blstats.dungeon_number, self.blstats.level_number,
                 self.blstats.y, self.blstats.x)
        self.log(f'BLIND COMBAT escape result: moved={before != after} '
                 f'from={before} to={after} msg={(self.message or "")[:100]!r}')

    @utils.debug_log('unihorn')
    @Strategy.wrap
    def unihorn(self):
        """(2026-10-09, item strategy) UNIHORN: apply a non-cursed unicorn horn for confusion, stun, hallucination,
        blindness (not our own blindfold/towel) or sickness (apply.c use_unicorn_horn; a cursed one makes it worse).
        14/132 disc71 games died carrying one -- it was only ever thrown as a spare. Before the emergency prayer, so
        food poisoning / illness no longer costs the prayer when a horn is carried."""
        if not jf_config.UNIHORN or self.character.prop.polymorph:
            yield False
        cond = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
        if jf_config.P35_WAVE_A_V1:
            if self.blstats.carrying_capacity >= 4:
                yield False
            if cond & (nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL):
                yield False
            if (not (cond & (nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL))
                    and self._critically_low_hp()
                    and not self.prayer_failed
                    and self.is_safe_to_pray(500)):
                yield False
        own_blind = any(i.equipped and i.objs and i.objs[0].name in self._FEYE_TOOLS for i in self.inventory.items)
        trouble = cond & (nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        if (cond & nh.BL_MASK_BLIND) and not own_blind:
            trouble |= nh.BL_MASK_BLIND
        if not trouble or self.blstats.time - getattr(self, '_unihorn_turn', -9) < 1:
            yield False
        from .item_id_horn import known_noncursed_owned_horns, _owned_horns
        horn = next((item for _, item in known_noncursed_owned_horns(self)), None)
        if horn is None and jf_config.UNIHORN_UNID_OK_V1:
            bad_h = getattr(self, '_cursed_horn_refs', set())
            horn = next((
                item for ref, item in _owned_horns(self)
                if item.status != Item.CURSED and ref not in bad_h
            ), None)
        if horn is None:
            yield False
        yield True
        self._unihorn_turn = self.blstats.time
        letter = self.inventory.items.get_letter(horn)
        with self.atom_operation():
            self.step(A.Command.APPLY)
            if 'What do you want to use or apply' in (self.single_message or self.message or ''):
                self.type_text(letter)
        self.log(f'UNIHORN applied for condition {trouble:#x} -> {(self.message or "")[:80]!r}')
        m_uh = (self.message or '').lower()
        cursed_uh = any(w in m_uh for w in ('worse', 'sicker', 'more confused', 'vibrates ominously', 'black light', 'dizzy'))
        if jf_config.P35_WAVE_A_V1 and not cursed_uh:
            # NetHack 3.6.7 apply.c:1919-1950 real cursed unicorn horn messages + newly gained ailment bits
            cursed_uh = any(w in m_uh for w in (
                'deathly sick', 'suddenly feel', 'gets dark', 'you stagger', 'so cosmic', 'seems quiet',
            ))
            if not cursed_uh and self.last_observation is not None:
                cond_after = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION])
                new_ailments = (cond_after & ~cond) & (
                    nh.BL_MASK_CONF | nh.BL_MASK_STUN | nh.BL_MASK_HALLU | nh.BL_MASK_BLIND | nh.BL_MASK_TERMILL | nh.BL_MASK_DEAF
                )
                if new_ailments:
                    cursed_uh = True
        if cursed_uh:
            horn.status = Item.CURSED     # a cursed horn: don't use it again
            self.__dict__.setdefault('_cursed_horn_refs', set()).add(letter)

    @utils.debug_log('buy_protection')
    @Strategy.wrap
    def buy_protection(self):
        """(2026-10-09, review #3 AC programme) BUY_PROTECTION: priest.c priest_talk -- an offer of 400..600 x XL gold to a
        temple priest grants intrinsic protection (first time 2-4 AC, then +1 while < 9). Deep games died with up to 6000
        gold. When an aligned priest is in view, no hostile within 6, and gold >= 400 x XL: walk next to it, #chat, offer
        exactly 400 x XL. At most 8 donations a game."""
        bl = self.blstats
        n = getattr(self, '_protection_bought', 0)
        need = 400 * bl.experience_level
        _mp_bp = bool(
            jf_config.MINES_COMPETENCY_V1
            or (jf_config.MINETOWN_EARLY_PROG_V1 and getattr(self, 'global_logic', None) is not None
                and self.global_logic._mines_prog_active())
        )
        if not (jf_config.BUY_PROTECTION or _mp_bp) or n >= 8 or bl.gold < need or self.character.prop.polymorph or \
                self.hostile_near(6) or self.blstats.time < getattr(self, '_protection_wait', -1):
            yield False
        pri = []
        if _mp_bp:
            pm_bp = self.monster_tracker.peaceful_monster_mask
            if pm_bp is not None and pm_bp.any():
                for py_, px_ in zip(*pm_bp.nonzero()):
                    g_id = int(self.glyphs[py_, px_])
                    if MON.is_monster(g_id):
                        pm_obj = MON.permonst(g_id)
                        if getattr(pm_obj, 'mname', '') in ('aligned priest', 'high priest'):
                            pri.append((g_id, int(py_), int(px_), pm_obj))
        else:
            pri = [m for m in self.get_visible_monsters() if getattr(m[3], 'mname', '') in ('aligned priest', 'high priest')
                   and self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        if not pri:
            yield False
        dis = self.bfs()
        pri = [m for m in pri if any(dis[y, x] != -1 for y, x in self.neighbors(m[1], m[2], shuffle=False))]
        if not pri:
            yield False
        yield True
        m = pri[0]
        self._protection_wait = self.blstats.time + 30
        if not utils.adjacent((bl.y, bl.x), (m[1], m[2])):
            self.go_to(m[1], m[2], stop_one_before=True)
            return
        self._offer_amount = need
        ac0 = bl.armor_class
        with self.atom_operation():
            self.step(A.Command.CHAT)
            self.direction(m[1], m[2])
        msg = self.message or ''
        self._offer_amount = None
        if 'rewarded for thy devotion' in msg:
            self._protection_bought = n + 1
        self.log(f'PROTECTION offered {need} (gold was {bl.gold}, AC {ac0} -> {self.blstats.armor_class}): {msg[:90]!r}')

    def fight_outlook(self, monsters=None):
        """(2026-10-09, priority redesign step 1) Predicted HP fraction at the end of the current melee: kill the adjacent
        hostiles in order of time-to-kill (their HP ~ 4.5/level, our hits from character.get_melee_bonus with the
        wielded weapon vs their AC), taking escalation.their_dpt x FIGHT_OUTLOOK_CAL from the ones still alive.
        Offline on disc63/67 tails: '< 0.2' at a fight's start flags 54% of fatal fights and 18% of survived ones.
        None when no hostile is adjacent. Cached per turn; one shared model for the survival layers."""
        bl = self.blstats
        cache = getattr(self, '_outlook_cache', None)
        if monsters is None and cache is not None and cache[0] == bl.time:
            return cache[1]
        out = None
        try:
            import escalation
            adj = [m for m in (self.get_visible_monsters() if monsters is None else monsters)
                   if (monsters is not None or utils.adjacent((m[1], m[2]), (bl.y, bl.x))) and
                   not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            mons = [(m[3], escalation.their_dpt(m[3].mname, bl.armor_class)) for m in adj]
            mons = [(pm, d) for pm, d in mons if d > 0]
            if mons:
                weapon = self.inventory.items.main_hand
                try:
                    roll, dmg = self.character.get_melee_bonus(weapon)
                except AssertionError:      # an unidentified weapon (xo1 T17763): judge it as bare hands + XL
                    roll, dmg = self.character.get_melee_bonus(None)
                    dmg = max(dmg, 5)
                def ttk(pm):
                    ours = utils.calc_dps(roll + getattr(pm, 'ac', 5), max(dmg, 1))
                    return max(2.5, getattr(pm, 'mlevel', 1) * 4.5) / max(ours, 0.1)
                order = sorted(mons, key=lambda md: ttk(md[0]))
                alive = list(order)
                taken = 0.0
                for pm, d in order:
                    taken += ttk(pm) * sum(dd for _, dd in alive) * jf_config.FIGHT_OUTLOOK_CAL
                    alive.remove((pm, d))
                # (2026-10-09, doctrine audit gap 4) a pyrolisk's gaze (mhitu.c gazemu AD_FIRE 2d6, speed 6 vs our 12:
                # ~3.5 HP a turn) reaches us anywhere in view and through Elbereth: it burns for the whole fight plus
                # the walk to it and its own kill time
                if jf_config.GAZE_OUTLOOK and monsters is None:
                    for m in self.get_visible_monsters():
                        if m[3].mname == 'pyrolisk' and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]:
                            dist = max(abs(m[1] - bl.y), abs(m[2] - bl.x))
                            taken += 3.5 * (sum(ttk(pm) for pm, _ in order) + dist + ttk(m[3]))
                out = (bl.hitpoints - taken) / max(1, bl.max_hitpoints)
        except Exception as e:  # noqa: BLE001
            if getattr(self, '_outlook_err', None) != bl.time // 1000:
                self._outlook_err = bl.time // 1000
                self.log(f'OUTLOOK failed: {type(e).__name__}: {str(e)[:80]}')
            out = None
        if monsters is None:
            self._outlook_cache = (bl.time, out)
        return out

    @utils.debug_log('fight_or_flight')
    @Strategy.wrap
    def fight_or_flight(self):
        """(2026-10-10, docs/midgame_deaths.md) FOF v1 -- the 'leave' half of a single fight-or-flight owner. Stairs shake
        every non-stalker (mondata.c levl_follower: only M2_STALK monsters, the steed, pets and shopkeepers follow), yet
        the bot retreated only from <= 2 squares and never in Sokoban; 21 deaths came within 15 turns of a successful HP
        prayer that restarted the same fight. When the fight is lost (outlook < FOF_LOSING), right after an HP prayer, or
        against 3+ hostiles within 2: take the stairs we stand on, or walk to stairs reachable before death."""
        if not jf_config.FOF:
            yield False
        bl = self.blstats
        if self.character.prop.polymorph or self.character.prop.blind:
            yield False
        y, x = int(bl.y), int(bl.x)
        mons = [m for m in self.get_visible_monsters() if not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        near3 = [m for m in mons if max(abs(m[1] - y), abs(m[2] - x)) <= 3]
        if not near3:
            yield False
        adj = [m for m in near3 if utils.adjacent((m[1], m[2]), (y, x))]
        near2 = [m for m in near3 if max(abs(m[1] - y), abs(m[2] - x)) <= 2]
        try:
            outlook = self.fight_outlook()
        except Exception:  # noqa: BLE001
            outlook = None
        post_prayer = bl.time - getattr(self, '_lowhp_pray_turn', -999) <= 30
        frac = bl.hitpoints / max(1, bl.max_hitpoints)
        # fofsm1: the crowd rule fled lichens and rats at full HP (3505 stair hops) -- a crowd counts only when it hurts
        crowd = len(near2) >= 3 and frac < 0.7 and outlook is not None and outlook < 0.7
        losing = (outlook is not None and outlook < jf_config.FOF_LOSING) or crowd or \
            (post_prayer and adj and (outlook is None or outlook < 0.9))
        if not losing or bl.time < getattr(self, '_fof_cooldown_until', -1):
            yield False
        level = self.current_level()
        here = level.objects[y, x]
        stalker_adj = any(getattr(m[3], 'mflags2', 0) & 0x01000000 for m in adj)   # M2_STALK (monflag.h)
        if stalker_adj:
            yield False
        soko = level.dungeon_number == Level.SOKOBAN
        top = level.key() == (Level.DUNGEONS_OF_DOOM, 1)
        def usable(g):
            # no '<' on Dlvl 1 (leaves the dungeon); in Sokoban '<' leads further in -- only '>' (back out)
            return (g in G.STAIR_DOWN) or (g in G.STAIR_UP and not top and not soko)
        if usable(here):
            yield True
            up = here in G.STAIR_UP
            self.log(f'FOF leave by {"<" if up else ">"} at hp {bl.hitpoints}/{bl.max_hitpoints} outlook={outlook} '
                     f'adj={[m[3].mname for m in adj]} near2={len(near2)} post_prayer={post_prayer}')
            self.step(A.MiscDirection.UP if up else A.MiscDirection.DOWN)
            self._fof_cooldown_until = int(self.blstats.time) + 50   # don't bounce back and forth
            return
        dis = self.bfs()
        try:
            import escalation
            dpt = sum(escalation.their_dpt(m[3].mname, bl.armor_class) for m in adj) or 1.0
        except Exception:  # noqa: BLE001
            dpt = 5.0
        ttd = bl.hitpoints / max(dpt, 0.5)
        reach = int(min(jf_config.FOF_MAX_STEPS, max(0, ttd - 1)))
        if reach < 1:
            yield False
        stairs = [(int(sy), int(sx)) for sy, sx in zip(*utils.isin(level.objects, G.STAIR_UP, G.STAIR_DOWN).nonzero())
                  if usable(level.objects[sy, sx]) and 0 < dis[sy, sx] <= reach]
        if not stairs:
            yield False
        ty, tx = min(stairs, key=lambda p: dis[p])
        yield True
        self.log(f'FOF to stairs at {(ty, tx)} dist {int(dis[ty, tx])} (reach {reach}) hp {bl.hitpoints}/{bl.max_hitpoints} '
                 f'outlook={outlook} adj={[m[3].mname for m in adj]}')
        try:
            self.go_to(ty, tx, max_steps=1)
        except AgentPanic:
            self._fof_cooldown_until = int(self.blstats.time) + 3   # path blocked by a monster: fight this turn

    def _losing_to_unseen_attacks(self, *, record=True, max_age=2):
        """Existing public damage-history signal, without BFS or monster prediction."""
        if jf_config.FIGHT_OUTLOOK_BELOW is None:
            return False
        m = self.message or ''
        hit_t = getattr(self, '_unseen_hit_t', -99)
        if jf_config.UNSEEN_LOSING and re.search(r'\bIt (hits|bites|stings|butts|kicks|claws|touches|smites)', m):
            hit_t = self.blstats.time
            if record:
                self._unseen_hit_t = hit_t
        if jf_config.UNSEEN_LOSING and self.blstats.time - hit_t <= max_age:
            hist = getattr(getattr(self.global_logic, 'dive', None), '_hp_history', None) or []
            old = [h for t_, h in hist if self.blstats.time - 3 <= t_ < self.blstats.time]
            if old and max(old) - self.blstats.hitpoints >= 0.2 * self.blstats.max_hitpoints and \
                    self.blstats.hitpoints < 0.7 * self.blstats.max_hitpoints:
                if record and getattr(self, '_outlook_logged', None) != self.blstats.time:
                    self._outlook_logged = self.blstats.time
                    self.log(f'OUTLOOK losing: unseen attacker, {max(old) - self.blstats.hitpoints} HP in 3 turns')
                return True
        return False

    def losing_fight(self):
        """FIGHT_OUTLOOK_BELOW: the shared 'disengage now' signal for elbereth_rest and retreat_upstairs."""
        thr = jf_config.FIGHT_OUTLOOK_BELOW
        if thr is None:
            return False
        # (2026-10-10) an unseen attacker ('It hits!') has no outlook: hunt11 s10967 went 88 -> 0 HP in 4 turns on Dlvl 2
        # without Elbereth or a wand. Heavy recent damage from 'It' counts as losing.
        if self._losing_to_unseen_attacks():
            return True
        o = self.fight_outlook()
        if o is not None and o < thr:
            if getattr(self, '_outlook_logged', None) != self.blstats.time:
                self._outlook_logged = self.blstats.time
                self.log(f'OUTLOOK losing: predicted end HP {o:.2f} of max (hp {self.blstats.hitpoints}/{self.blstats.max_hitpoints})')
            return True
        if ((jf_config.TACTICAL_MLP_DISENGAGE_V1 and jf_config.TACTICAL_VALUE_MLP_PATH)
                or jf_config.P30_MLP_DISENGAGE_SPLIT_V1):
            bl = self.blstats
            in_soko_d = (self.current_level().dungeon_number == Level.SOKOBAN)
            if jf_config.P30_MLP_DISENGAGE_SPLIT_V1:
                m_path = (
                    (jf_config.P30_MLP_DISENGAGE_SOKO_PATH or jf_config.P30_MLP_SOKO_PATH)
                    if in_soko_d else
                    (jf_config.P30_MLP_DISENGAGE_PRE_PATH or jf_config.P30_MLP_PRE_PATH)
                ) or jf_config.TACTICAL_VALUE_MLP_PATH
                d_thr = float(jf_config.P30_MLP_DISENGAGE_SOKO_THR if in_soko_d else jf_config.P30_MLP_DISENGAGE_PRE_THR)
            else:
                m_path = jf_config.TACTICAL_VALUE_MLP_PATH
                d_thr = float(jf_config.TACTICAL_MLP_DISENGAGE_THR)
            if m_path and d_thr > 0.0 and not self.character.prop.hallu:
                cache_k = (int(bl.time), int(bl.y), int(bl.x), int(bl.hitpoints), in_soko_d)
                cached = getattr(self, '_tactical_disengage_cache', None)
                if cached is not None and cached[0] == cache_k:
                    return cached[1]
                res = False
                if bl.hitpoints * 10 < bl.max_hitpoints * 8:
                    from .combat.tactical_mlp import get_cached_model
                    tmodel = get_cached_model(m_path)
                    if tmodel is not None:
                        mons = self.fight_monsters()
                        if mons and any(max(abs(int(m[1]) - int(bl.y)), abs(int(m[2]) - int(bl.x))) <= 2 for m in mons):
                            from .combat.tactical_features import capture_public_tactical_snapshot, extract_base_features
                            snap = capture_public_tactical_snapshot(self, monsters=mons)
                            p_surv = float(tmodel.predict_batch(extract_base_features(snap)[None, :])[0][0])
                            if p_surv < d_thr:
                                res = True
                                if getattr(self, '_mlp_disengage_logged', None) != bl.time:
                                    self._mlp_disengage_logged = bl.time
                                    self.log(f'TACTICAL_MLP_DISENGAGE losing: p_surv={p_surv:.3f} < {d_thr:.2f} (hp {bl.hitpoints}/{bl.max_hitpoints})')
                self._tactical_disengage_cache = (cache_k, res)
                return res
        if jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1 and jf_config.P33_NHSIM_MACRO_DISENGAGE_V1:
            from .combat.nhsim.macro_supervisor import nhsim_pre_soko_disengage
            if nhsim_pre_soko_disengage(self):
                return True
        return False

    def _mobile_hostile_adjacent(self, radius=1):
        """A non-peaceful monster within `radius` (default: next to us) that can move (mmove > 3: not a mold, jelly or
        floating eye)."""
        bl = self.blstats
        return any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= radius and getattr(m[3], 'mmove', 12) > 3 and
                   not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] for m in self.get_visible_monsters())

    def hostile_near(self, radius=6):
        """(2026-09-30) a non-peaceful monster within `radius`. The old 'get_visible_monsters()' checks counted the
        shopkeeper, the watch and peaceful gnomes -- shopping, the pick-axe drop and price identification never ran."""
        bl = self.blstats
        return any(max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= radius and
                   not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] for m in self.get_visible_monsters())

    def farlook(self, y, x):
        """(2026-09-30, David: 'just have the bot look') NetHack's own Far Look (';') at (y, x): the game's description
        of that square ('small mimic', 'small mimic corpse', 'remembered, unseen, creature', 'boulder', ...). No game
        time. Returns the text or '' when the cursor could not be placed."""
        text = ''
        with self.atom_operation():
            self.step(A.Command.GLANCE)
            top = bytes(self.last_observation['tty_chars'][0]).decode('latin1')
            if 'Pick an object' not in top:
                self.step(A.Command.ESC)
                return ''
            ok = False
            try:
                for _ in range(120):
                    py, px = (int(v) for v in self.cursor_pos)   # uint8: 15 - 16 wrapped to 255
                    if (py, px) == (y, x):
                        ok = True
                        break
                    dy, dx = int(np.sign(y - py)), int(np.sign(x - px))
                    # Cursor directions are not hero movement. Keep the eye-melee
                    # veto for actual commands, not NetHack's look interface.
                    self._farlook_cursor_active = True
                    try:
                        self.direction(self.calc_direction(py, px, py + dy, px + dx))
                    finally:
                        self._farlook_cursor_active = False
                    if self.cursor_pos == (py, px):
                        break  # Refused cursor move: never repeat keys at command input.
                if ok:
                    self.direction('.')
                    text = ' '.join(filter(None, [self.single_message or '', self.message or '']))[:200]
            finally:
                top = bytes(self.last_observation['tty_chars'][0]).decode('latin1')
                if not ok or 'Pick an object' in top:
                    self.step(A.Command.ESC)
        self.log(f'FARLOOK {(y, x)}: {text[:120]!r}')
        return text

    def soko_travel(self, y, x):
        """(2026-09-30) '_' travel to (y, x) (NetHack's own findtravelpath). Re-reads the cursor after every key and
        always closes the prompt: _fast_go_to's cursor assert left 'Where do you want to travel to?' open when it
        failed, every later key went into it ('Can't find dungeon feature', 'Unknown direction') and 5 dev45 games
        ended on the inactivity guard. True: we stand at (y, x)."""
        top = lambda: bytes(self.last_observation['tty_chars'][0]).decode('latin1')
        with self.atom_operation():
            self.step(A.Command.TRAVEL)
            # the prompt is on the tty's top line (single_message/message didn't carry it: every travel was ESCed at
            # once -- dev46: 580 TRAVEL + 600 ESC per 500 turns and no progress)
            if 'travel to' not in top() and 'travel to' not in (self.single_message or '') + (self.message or ''):
                self.log(f'TRAVEL no prompt: top={top().strip()[:70]!r}')
                self.step(A.Command.ESC)
                return (self.blstats.y, self.blstats.x) == (y, x)
            ok = False
            try:
                for _ in range(120):
                    py, px = (int(v) for v in self.cursor_pos)   # uint8: 15 - 16 wrapped to 255
                    if (py, px) == (y, x):
                        ok = True
                        break
                    dy, dx = int(np.sign(y - py)), int(np.sign(x - px))
                    if jf_config.FEYE_VETO_FIX_V1:
                        self._non_melee_direction_active = True
                    try:
                        self.direction(self.calc_direction(py, px, py + dy, px + dx))
                    finally:
                        self._non_melee_direction_active = False
                    if jf_config.FEYE_VETO_FIX_V1 and self.cursor_pos == (py, px):
                        break  # Refused cursor move or canceled travel: never send keys at command input.
                if ok:
                    self.direction('.')
            finally:
                if not ok or 'travel to' in top():
                    self.step(A.Command.ESC)
        return (self.blstats.y, self.blstats.x) == (y, x)

    def _fast_go_to(self, y, x):
        with self.atom_operation():
            self.step(A.Command.TRAVEL)
            py, px = self.cursor_pos
            while py != y or px != x:
                dy, dx = np.sign(y - py), np.sign(x - px)
                if jf_config.FEYE_VETO_FIX_V1:
                    self._non_melee_direction_active = True
                try:
                    self.direction(self.calc_direction(py, px, py + dy, px + dx))
                finally:
                    self._non_melee_direction_active = False
                py += dy
                px += dx
                assert (py, px) == self.cursor_pos
            self.direction('.')

        if (self.blstats.y, self.blstats.x) == (y, x):
            return True

    def go_to(self, y, x, stop_one_before=False, max_steps=None,
              debug_tiles_args=None, callback=lambda: False, fast=False):
        # STATUS heartbeat: which strategy keeps walking where (stall diagnoses)
        self._hb_gotos[(y, x, sys._getframe(1).f_code.co_name)] += 1
        lv = self.current_level()
        if jf_config.SOKO_TERRAIN_HOLES and lv.dungeon_number == Level.SOKOBAN and not self.in_atom_operation and \
                self.blstats.time - getattr(lv, '_terrain_holes_t', -999) >= 50:
            # (2026-09-30) every walk in Sokoban knows NetHack's holes (#terrain shows a hole under an item; the screen
            # doesn't): vision audit a60 s48402 walked into a hole NetHack knew about twice ('There's a gaping hole
            # under you!') -- the refresh only ran inside the solver
            self._soko_terrain_refresh(lv)
        assert not stop_one_before or (self.blstats.y != y or self.blstats.x != x)
        assert max_steps is None or not fast

        if stop_one_before and self.bfs()[y, x] == -1:
            dis = self.bfs()
            best_p = None
            for ny, nx in self.neighbors(y, x):
                if dis[ny, nx] != -1 and (best_p is None or dis[best_p] > dis[ny, nx]):
                    best_p = ny, nx
            if best_p is None:
                assert 0, 'no reachable neighbor'
            y, x = best_p
            stop_one_before = False

        assert self.bfs()[y, x] != -1

        if callback():
            return
        steps_taken = 0
        stuck_replans = 0   # GOTO_TARGET_FIX re-plans that took no step (see below)
        cont = True
        while cont and (self.blstats.y, self.blstats.x) != (y, x):
            dis = self.bfs()
            if dis[y, x] == -1:
                if os.environ.get('JF_PATH_FAILURE_TRACE') == '1':
                    count = self.__dict__.get('_path_failure_trace_count', 0) + 1
                    self._path_failure_trace_count = count
                    if os.environ.get('JF_PATH_FAILURE_CAPTURE') == '1':
                        try:
                            from .path_capture import capture
                            with self.disallow_step_calling():
                                capture(self, (y, x), dis, count)
                        except Exception as error:
                            self.log(f'PATH capture failed: {type(error).__name__}: {error}')
                    if count <= 20 or count % 100 == 0:
                        self.log(f'PATHFAIL n={count} target=({int(y)},{int(x)}) '
                                 f'from=({int(self.blstats.y)},{int(self.blstats.x)}) '
                                 f'walkable={bool(self._bfs_walkable[y, x])} '
                                 f'monster={bool(self.monster_tracker.monster_mask[y, x])} '
                                 f'peaceful={bool(self.monster_tracker.peaceful_monster_mask[y, x])} '
                                 f'caller={"/".join(getattr(self.env, "dbg_stack", [])[-6:])}')
                raise RouteUnavailable('end point is no longer accessible')
            path = self.path(self.blstats.y, self.blstats.x, y, x)
            orig_path = path
            path = path[1:]
            if stop_one_before:
                path = path[:-1]

            if fast and len(path) > 2:
                my_y, my_x = self.blstats.y, self.blstats.x
                self._fast_go_to(*path[-1])
                if (my_y, my_x) != (self.blstats.y, self.blstats.x):
                    continue

            with self.env.debug_tiles(orig_path, **debug_tiles_args) \
                    if debug_tiles_args is not None else contextlib.suppress():
                # GOTO_TARGET_FIX: the loop variables were (y, x), overwriting the target, so a path blocked
                # mid-way (a peaceful stepping in, a square found unwalkable) made the next round head for the
                # blocked square itself: 'end point is no longer accessible', a panic and a restart of the
                # strategy instead of a new route to the real target (Mines peacefuls; jf26 s9 looped on it)
                ty, tx = y, x
                steps_before = steps_taken
                for y, x in path:
                    if self.monster_tracker.peaceful_monster_mask[y, x]:
                        cont = True
                        break
                    if not self.current_level().walkable[y, x]:
                        cont = True
                        break
                    moved = self.move(y, x)
                    if callback():
                        return
                    steps_taken += 1
                    if max_steps is not None and steps_taken >= max_steps:
                        cont = False
                        break
                    if moved is False:
                        cont = True
                        break
                else:
                    cont = False
                if jf_config.GOTO_TARGET_FIX:
                    if cont and (y, x) != (ty, tx):
                        self.log(f'GOTO path blocked at {(int(y), int(x))}: re-planning to {(int(ty), int(tx))}')
                        # blocked at the very first step (the BFS and the walkable/peaceful masks disagree about
                        # that square), the same path came back every round without a step taken: base7-public
                        # s7 livelocked on Dlvl 25 until the driver's hang guard fired. After 3 such rounds, the
                        # panic the loop raised before GOTO_TARGET_FIX restarts the strategy instead.
                        stuck_replans = stuck_replans + 1 if steps_taken == steps_before else 0
                        if stuck_replans >= 3:
                            raise AgentPanic('go_to: path blocked at its first step')
                    y, x = ty, tx

    ######## LOW-LEVEL STRATEGIES

    class _DummyPermonst:
        mname = 'unknown'
        mlet = '0'
        mmove = 12

    def get_visible_monsters(self):
        """ Returns list of tuples (distance, y, x, permonst, monster_glyph)
        """
        in_cyc = getattr(self, '_in_update_cycle', False)
        if in_cyc:
            bl = self.blstats
            gvm_k = (self.step_count, bl.y, bl.x, self.last_bfs_step)
            cached = getattr(self, '_gvm_cache', None)
            if cached is not None and cached[0] == gvm_k:
                res = cached[1]
                return [] if not res else list(res)
        mm = self.monster_tracker.monster_mask
        pm = self.monster_tracker.peaceful_monster_mask
        if utils._FG is not None and mm.flags.c_contiguous and pm.flags.c_contiguous:
            if not utils._FG.has_hostile(mm, pm):
                if in_cyc:
                    self._gvm_cache = ((self.step_count, self.blstats.y, self.blstats.x, self.last_bfs_step), ())
                return []
            dis = self.bfs()
            raw = utils._FG.visible_hostiles(mm, pm, dis, self.glyphs)
            if not raw:
                if in_cyc:
                    self._gvm_cache = ((self.step_count, self.blstats.y, self.blstats.x, self.last_bfs_step), ())
                return []
            ret = []
            by, bx = self.blstats.y, self.blstats.x
            for d, y, x, gl in raw:
                if gl == nh.GLYPH_INVISIBLE or not MON.is_monster(gl):
                    if utils.adjacent((by, bx), (y, x)):
                        ret.append((d, y, x, self._DummyPermonst(), gl))
                else:
                    ret.append((d, y, x, MON.permonst(gl), gl))
            ret.sort()
            if in_cyc:
                self._gvm_cache = ((self.step_count, by, bx, self.last_bfs_step), tuple(ret))
            return ret

        mask = mm & ~pm
        if not mask.any():
            return []

        dis = self.bfs()
        ret = []
        for y, x in zip(*mask.nonzero()):
            if (dis[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2] != -1).any():
                if self.glyphs[y, x] == nh.GLYPH_INVISIBLE or \
                        not MON.is_monster(self.glyphs[y, x]):  # TODO: some ghost are not visible in glyphs (?)
                    if utils.adjacent((self.blstats.y, self.blstats.x), (y, x)):
                        ret.append((dis[y][x], y, x, self._DummyPermonst(), self.glyphs[y][x]))
                else:
                    ret.append((dis[y][x], y, x, MON.permonst(self.glyphs[y][x]), self.glyphs[y][x]))
        ret.sort()
        return ret

    def _hurt_recently(self, turns=3):
        hist = self.global_logic.dive._hp_history
        now = self.blstats.time
        recent = [hp for t, hp in hist if t >= now - turns]
        return bool(recent) and max(recent) > self.blstats.hitpoints

    def _defer_soko_corpse(self):
        # NetHack 3.6.7 mhitu.c:2286-2307: a visible fire gaze can damage
        # from across the room and interrupt a meal (stop_occupation()).
        if not jf_config.SOKO_DEFER_CORPSE_AFTER_GAZE:
            return False
        exposure = getattr(self, '_soko_gaze_exposure', None)
        if exposure is None:
            return False
        turn, y, x = exposure
        bl = self.blstats
        return (self.current_level().key() == (Level.SOKOBAN, 1)
                and (bl.y, bl.x) == (y, x) and 0 <= bl.time - turn <= 1
                and bl.hunger_state < Hunger.HUNGRY and self._hurt_recently(2))

    def _soko_top_solved(self):
        """Cached public check that all official top-board Sokoban holes are floor.

        NetHack 3.6.7 src/hack.c:224-240 removes the hole trap on a successful push.
        Never issues a terrain command from combat or strategy conditions.
        """
        level = self.current_level()
        if level.key() != (Level.SOKOBAN, 1):
            return False
        if jf_config.SOKO_TOP_RESCUE_V1 and getattr(self.global_logic, '_soko_breakthrough', None) == (Level.SOKOBAN, 1):
            return True
        board = getattr(self.global_logic, '_soko_official', {}).get(level.key())
        holes = board[3] if board else None
        return bool(holes and all(level.objects[square] in G.FLOOR for square in holes))

    def _fight_stall_turns(self):
        """jf_config.FIGHT_STALL_TURNS; in the Valley of the Dead (GEHENNOM_DIVE) VALLEY_FIGHT_STALL_TURNS when that
        is 0: its graveyards' sleeping undead, seen across their boundaries, held fight2 dancing between two
        squares for 1300-2500 turns in 3 of 15 valley-x10 scenario games (they starved)."""
        if jf_config.FIGHT_STALL_TURNS:
            return jf_config.FIGHT_STALL_TURNS
        return jf_config.VALLEY_FIGHT_STALL_TURNS if self.global_logic.dive.in_valley() else 0

    # monsters fight2 never melees and that don't come at us: once let go, they stay let go even when adjacent
    # (rescue's public/6 run: fight2 stepped away from an adjacent gas spore, the explorer walked back beside it,
    # and the stall breaker re-fired every ~30 turns, 54 times)
    _FIGHT_PASSIVE = frozenset(combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS) - {'gelatinous cube', 'Oracle'}

    def fight_monsters(self):
        """get_visible_monsters() without those a stalled fight let go of (jf_config.FIGHT_STALL_TURNS). They count
        again once adjacent (unless passive), after FIGHT_IGNORE_TURNS, or when something hurts us (only those
        within 3 when any is: a sleeping zoo further off stays let go)."""
        monsters = self.get_visible_monsters()
        # the Valley's graveyards: their sleepers are left alone unless they attack (dive.VALLEY_GRAVE_FILTER)
        monsters = self.global_logic.dive.valley_fight_filter(monsters)
        bl = self.blstats
        if jf_config.SOKO_ZOO_STALL_HANDOFF:
            yield_until = getattr(self, '_soko_zoo_stall_yield_until', -1)
            if bl.time <= yield_until:
                if jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1:
                    adj_any = any(
                        utils.adjacent((bl.y, bl.x), (m[1], m[2]))
                        and m[3].mname not in self._FIGHT_PASSIVE
                        for m in monsters
                    )
                else:
                    adj_any = any(utils.adjacent((bl.y, bl.x), (m[1], m[2])) for m in monsters)
                gaze_visible = any(m[3].mname == 'pyrolisk' for m in monsters)
                impaired = bool(getattr(bl, 'prop_mask', 0)) or self.character.prop.hallu or self.character.prop.blind
                if (not self._soko_top_solved() or impaired or adj_any or gaze_visible
                        or bl.hitpoints * 5 < bl.max_hitpoints * 4
                        or self._hurt_recently(2) or self.global_logic.dive.shot_recently()):
                    self._soko_zoo_stall_yield_until = -1
                else:
                    return []
        if self._fight_stall_turns() <= 0 or not self._fight_ignored:
            return monsters
        bl = self.blstats
        near = lambda m: max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 3
        hurt = self._hurt_recently(3)
        # Recent HP loss need not come from a monster (for example prayer
        # punishment). Passive contact defenses do not become active attacks:
        # monst.c:308-311; uhitm.c:2875-2909. Preserve their existing suppression,
        # not its expiry, while still reconsidering every active threat.
        # Hallucinated species cannot establish this safety distinction.
        def passive_identity(glyph):
            if jf_config.SOKO_SAFETY_AND_WAND_BOUNCE_V1 and not nh.glyph_is_monster(int(glyph)):
                return False
            return (not self.character.prop.hallu
                    and MON.permonst(glyph).mname in self._FIGHT_PASSIVE)
        if hurt and not any(near(m) for m in monsters):
            # hurt by something unseen or from afar: it may be one we let go
            self._fight_ignored = {k: ent for k, ent in self._fight_ignored.items()
                                   if passive_identity(k[1])}
        key = self.current_level().key()
        kept = []
        for m in monsters:
            _, y, x, mon, glyph = m
            ent = self._fight_ignored.get((key, glyph))
            if ent is not None and ent[2] >= bl.time and (ent[3] or max(abs(y - ent[0]), abs(x - ent[1])) <= 2) and \
                    (mon.mname in self._FIGHT_PASSIVE or not utils.adjacent((bl.y, bl.x), (y, x))) and \
                    not (hurt and near(m) and not passive_identity(glyph)):
                ent[0], ent[1] = int(y), int(x)   # a slow drifter (a floating eye) stays let go
                continue
            kept.append(m)
        return kept

    def _note_fight_stall(self, best_action, monsters):
        """FIGHT_STALL_TURNS: fight2's 'strike first' heatmap parks us two squares from a monster and waits for
        it to step in; one that never comes (asleep, immobile, trapped, out of throwing line with the missiles
        spent) kept fight2 -- which preempts the dive plan, exploration and eating -- dancing between two
        squares: public s9 (a sleeping nymph held the XL8 dive on Dlvl 4 for 3300 turns and three hunger
        prayers), jf26 s3 (4000 turns on Dlvl 3, died there), public s11 (a starving rescue stepped W/E beside
        zombies for ~1500 turns until it starved). In a 45-game profile, 67 fight2 stalls lasted 150+ turns.
        Two triggers (merged with rescue's FIGHT_STALL_BREAK):
        - the dance itself: FIGHT_STALL_MOVES consecutive moves among at most 3 squares (over >= n/2 turns);
        - FIGHT_STALL_TURNS turns with no contact (melee/kick/zap, or holding out on Elbereth), kill or damage
          while above half HP (legitimate fights resolve sooner: most 40-149-turn ones ended in a kill).
        Then the monsters fight2 faces are let go (FIGHT_IGNORE_TURNS, see fight_monsters)."""
        bl = self.blstats
        st = self._fight_stall
        key = self.current_level().key()
        if jf_config.PASSIVE_LET_GO:
            self._note_passive_blockers(key)
        # contact, or deliberately holding out on Elbereth / hurt: not a stall to break
        contact = best_action[0] in ('melee', 'kick', 'zap', 'wait', 'elbereth') or \
            bl.hitpoints < 0.5 * bl.max_hitpoints
        names = frozenset(m[3].mname for m in monsters if not utils.adjacent((bl.y, bl.x), (m[1], m[2])))
        ended = None if st is None else 'gap' if bl.time - st[2] > jf_config.FIGHT_STALL_GAP else 'contact' if contact else \
            'kill' if bl.experience_points != st[1] else 'hurt' if self._hurt_recently(3) else None
        if st is None or ended:
            if st is not None and st[2] - st[0] >= 20:
                # diagnostics (also with FIGHT_STALL_TURNS < 0: log only, no behaviour change)
                self.log(f'FIGHT stall of {st[2] - st[0]} turns ended ({ended}): {sorted(st[3])}')
            self._fight_stall = (bl.time, bl.experience_points, bl.time, names)
            self._fight_moves = []
            return
        self._fight_stall = (st[0], st[1], bl.time, st[3] | names)
        n = jf_config.FIGHT_STALL_MOVES
        if best_action[0] in ('move', 'go_to'):
            self._fight_moves = (self._fight_moves + [(bl.time, key, (bl.y, bl.x))])[-max(n, 1):]
        else:
            self._fight_moves = []   # a throw or a pickup: not (yet) a dance
        dance = bool(n) and len(self._fight_moves) >= n and len({m[1:] for m in self._fight_moves}) <= 3 and \
            bl.time - self._fight_moves[0][0] >= n // 2
        if self._fight_stall_turns() < 0:
            mark = (bl.time - st[0]) // 500
            if mark and mark != getattr(self, '_fight_stall_mark', None):
                self._fight_stall_mark = mark
                self.log(f'FIGHT stall ongoing {bl.time - st[0]} turns: {sorted(st[3] | names)}')
            if dance:
                self.log(f'FIGHT dance (log only): {n} moves among {len({m[1:] for m in self._fight_moves})} squares')
                self._fight_moves = []
            return
        # the tour's grind (spawn-limited: its turns cost little) only lets go of the long stalls: the dance trigger
        # there fired on molds and floating eyes within ~40 turns and just reshuffled games (6 of 15 public games)
        diving = self.global_logic.dive.diving
        from .global_logic import Milestone
        travel_stall = diving or (jf_config.SOKO_FIND_STALL_FIX and self.global_logic.milestone == Milestone.FIND_SOKOBAN)
        solved_top = jf_config.SOKO_ZOO_STALL_HANDOFF and self._soko_top_solved()
        if solved_top:
            # NetHack 3.6.7 hack.c:2562-2580, monmove.c:209: stealthy heroes can see
            # sleeping/stationary zoo monsters through the open gate without waking them.
            # Do not apply the early-game 400-turn grind cap on a solved top board.
            short_moves = self._fight_moves[-10:]
            short_dance = (len(short_moves) >= 10 and len({m[1:] for m in short_moves}) <= 3
                           and bl.time - short_moves[0][0] >= 5)
            dance = dance or short_dance
            stall_limit = 40
        else:
            if not travel_stall:
                dance = False
            stall_limit = self._fight_stall_turns() if travel_stall else jf_config.FIGHT_STALL_TOUR_TURNS
        if not dance and bl.time - st[0] < stall_limit:
            return
        until = bl.time + jf_config.FIGHT_IGNORE_TURNS
        let_go = []
        for _, y, x, mon, glyph in monsters:
            if mon.mname in self._FIGHT_PASSIVE or not utils.adjacent((bl.y, bl.x), (y, x)):
                # let go twice on this level: anywhere on it from now on (a leprechaun that keeps its distance and
                # hops around re-engaged fight2 every 40 turns: 649 let-go events in 45 games)
                again = (key, glyph) in self._fight_ignored
                self._fight_ignored[(key, glyph)] = [int(y), int(x), until, again]
                let_go.append((mon.mname, int(y), int(x)))
        impaired = bool(getattr(bl, 'prop_mask', 0)) or self.character.prop.hallu or self.character.prop.blind
        if (solved_top and not impaired and bl.hitpoints * 5 >= bl.max_hitpoints * 4
                and not self._hurt_recently(3) and not self.global_logic.dive.shot_recently()
                and not any(utils.adjacent((bl.y, bl.x), (m[1], m[2])) for m in monsters)
                and not any(m[3].mname == 'pyrolisk' for m in monsters)):
            # Bounded handoff so the prize router can cross the open doorway without fight2
            # immediately reversing north on the next visible species in the 20+ monster zoo.
            self._soko_zoo_stall_yield_until = bl.time + 12
            self._soko_zoo_stall_last_t = bl.time
            self.log(f'SOKO_ZOO_STALL_HANDOFF yielding non-adjacent combat for 12 turns at T{bl.time}')
        self.log(f'FIGHT stalled ({"dance" if dance else f"{bl.time - st[0]} turns"}, no contact, kill or damage): '
                 f'letting go of {let_go}')
        self._fight_stall = None
        self._fight_moves = []

    def _note_passive_blockers(self, key):
        """PASSIVE_LET_GO (bug fix 2026-09-29): a passive monster fight2 won't melee (a floating eye) that stays in
        view near one spot for PASSIVE_LET_GO turns is let go on this level. rep1 s10042: a floating eye in the
        corridor to a sleeping throne room kept fight2 stepping N/S for 3900 turns -- the FIGHT_STALL breaker
        never fired, since the passers-by it killed meanwhile counted as contact."""
        bl = self.blstats
        seen = self.__dict__.setdefault('_passive_seen', {})
        # display.h:305-306 maps species to glyphs, not individual monsters.
        # Two separated eyes otherwise reset the same timer on every pass.
        # Match public positions one-to-one to bounded, local observation tracks;
        # these slots are not engine identities.  BotHack dungeon.clj:126-131
        # likewise keeps distinct monsters at distinct public positions.
        for k, ent in list(seen.items()):
            if len(k) == 4 and k[0] == 'passive' and k[1] == key and bl.time - ent[3] > 60:
                del seen[k]
        used_passive = set()
        # (also any monster that stays out of reach near one spot -- the throne room's sleepers behind that eye kept
        # the dance going: FIGHT_STALL_TOUR_TURNS in the tour, the dive's stall turns while diving)
        far_limit = self._fight_stall_turns() if self.global_logic.dive.diving else jf_config.FIGHT_STALL_TOUR_TURNS
        for _, y, x, mon, glyph in self.get_visible_monsters():
            passive = mon.mname in self._FIGHT_PASSIVE
            if not passive and (far_limit <= 0 or utils.adjacent((bl.y, bl.x), (y, x))):
                seen.pop((key, glyph, int(y) // 3, int(x) // 3), None)
                continue
            if passive:
                candidates = [k for k, ent in seen.items()
                              if len(k) == 4 and k[:3] == ('passive', key, glyph)
                              and k not in used_passive and bl.time - ent[3] <= 60
                              and max(abs(y - ent[1]), abs(x - ent[2])) <= 2]
                if candidates:
                    k = min(candidates, key=lambda k: (
                        max(abs(y - seen[k][1]), abs(x - seen[k][2])), k[3]))
                else:
                    slot = 0
                    while ('passive', key, glyph, slot) in seen:
                        slot += 1
                    k = ('passive', key, glyph, slot)
                used_passive.add(k)
            else:
                k = (key, glyph, int(y) // 3, int(x) // 3)
            ent = seen.get(k)
            if ent is None or bl.time - ent[3] > 60 or max(abs(y - ent[1]), abs(x - ent[2])) > 2:
                seen[k] = [bl.time, int(y), int(x), bl.time]
                continue
            ent[3] = bl.time
            if bl.time - ent[0] >= (jf_config.PASSIVE_LET_GO if passive else far_limit):
                k = (key, glyph)
                cur = self._fight_ignored.get(k)
                if cur is None or cur[2] < bl.time:
                    self._fight_ignored[k] = [int(y), int(x), bl.time + jf_config.FIGHT_IGNORE_TURNS, passive]
                    track_note = (f' public_track_slots={sum(
                        len(s) == 4 and s[:3] == ("passive", key, glyph) for s in seen)}' if passive else '')
                    self.log(f'FIGHT letting go of {"passive " if passive else "unreached "}{mon.mname} at {(int(y), int(x))} '
                             f'after {bl.time - ent[0]} turns in view{track_note}')

    def _passive_eye_corpse_ready(self):
        """Public, query-free admission to the existing fresh-corpse service.

        Floating eyes have no active attack; their gaze is a melee passive
        (NetHack3.6.7 uhitm.c:2875-2909). This never permits eye melee.
        """
        if not jf_config.PASSIVE_EYE_CORPSE_CLAIM or not jf_config.CLAIM_CORPSES:
            return False
        b = self.blstats
        if (self.global_logic.milestone.name != 'BE_ON_FIRST_LEVEL'
                or self.global_logic.dive.diving or b.prop_mask
                or any(self.last_observation['misc']) or self.character.prop.blind
                or self.character.prop.hallu or self.character.prop.polymorph
                or not self.corpse_appetite()):
            return False
        mask = self.monster_tracker.monster_mask & ~self.monster_tracker.peaceful_monster_mask
        if not mask.any() or not all(self._is_floating_eye_at(y, x)
                                     for y, x in zip(*mask.nonzero())):
            return False
        level = self.current_level()
        for (y, x), corpses in level.corpses_to_eat.items():
            if (level.shop[y, x] or
                    max(abs(y - b.y), abs(x - b.x)) > jf_config.CLAIM_DIST):
                continue
            for monster_id, age in corpses.items():
                if (0 <= b.time - age <= jf_config.CLAIM_MAX_AGE
                        and not self.reserve_corpse(monster_id)
                        and self._is_corpse_editable(monster_id, age)):
                    return True
        return False

    def _service_passive_eye_corpse(self):
        if not self._passive_eye_corpse_ready():
            return False
        before = self.step_count
        self.eat_corpses_from_ground(only_below_me=False, max_dist=jf_config.CLAIM_DIST,
                                     max_age=jf_config.CLAIM_MAX_AGE).run()
        acted = self.step_count > before
        if acted:
            self.log('FEYE corpse service: existing fresh-corpse routine ran before passive wait')
        return acted  # No action must not restart a zero-input fight loop.

    @utils.debug_log('fight2')
    @Strategy.wrap
    def fight2(self):
        yielded = False
        wait_counter = 0
        feye_empty_turns = 0
        while 1:
            monsters = self.fight_monsters()
            feye_melee = []   # JF_FEYE_UNSTICK
            # hallucinating, every monster looks hostile: in the Mines (peaceful to a dwarf; Minetown's Watch)
            # the bot attacked peacefuls and was arrested (~half of 13 angry-Watch games after a yellow light).
            # Only fight back when something is actually hurting us; otherwise wait it out.
            # (everywhere, not only the Mines: a hallucinating XL9 angered a peaceful on the Oracle's level,
            # then hit the Oracle and died to her passive magic missiles)
            if monsters and self.character.prop.hallu and \
                    (not self._hurt_recently() or
                     self.current_level().key() == self.global_logic.minetown_level):
                # in Minetown not even when hurt: a hallucinating XL10 hit a peaceful there, killed four
                # angry watchmen ('You murderer!' x4 = Luck -8, every later prayer failed) and starved;
                # dive_logic.leave_minetown_hallucinating takes the stairs out instead
                if (jf_config.SOKO_HALLU_FIX_V1
                        and self.current_level().dungeon_number == Level.SOKOBAN
                        and any(dis <= 1 for dis, *_ in monsters)):
                    monsters = [m for m in monsters if m[0] <= 1]
                else:
                    monsters = []
            allow_attack_all = self._last_turn - self._allow_attack_all_turn < 3
            # (ours) JF_FEYE_IGNORE: a floating eye never attacks, so it is no fight: with FEYE_FIX filtering its
            # melee, fight2 held control with nothing to do (search loop, eat preempt starved: s10027). Leave it
            # to the stall breaker (allow_attack_all keeps it, with FEYE_FIX's safe-melee rule)
            if getattr(self, '_env_feye_ignore', False) and not allow_attack_all and not self.character.prop.blind:
                monsters = [m for m in monsters if not self._is_floating_eye_at(m[1], m[2])]
            # A nearby active slow attacker still owns combat; ranged-only does not mean harmless.
            # Preserve the legacy close-cube exception and existing melee scoring.
            only_ranged_slow_monsters = all([monster[3].mname in combat.monster_utils.ONLY_RANGED_SLOW_MONSTERS
                                             and not combat.monster_utils.consider_melee_only_ranged_if_hp_full(self,
                                                                                                                monster)
                                             and not (monster[3].mname == 'gelatinous cube' and monster[0] <= 3)
                                             and not (jf_config.ACTIVE_SLOW_FIGHT_OWNERSHIP and
                                                      combat.monster_utils.close_active_slow_threat(self, monster))
                                             for monster in monsters])

            dis = self.bfs()

            if not monsters or all(dis > 7 for dis, *_ in monsters) or \
                    (only_ranged_slow_monsters and not combat.fight_heur.ranged_planning_available(self)
                     and np.sum(dis != -1) > 1 and not allow_attack_all):
                if wait_counter:
                    self.search()
                    wait_counter -= 1
                    continue
                if not yielded:
                    yield False
                return

            if not yielded:
                yielded = True
                yield True
                self.character.parse_enhance_view()
                # UI commands can be preempted and the fight can end meanwhile.
                # Re-enter selection with fresh state after this command boundary.
                continue

            if self._service_passive_eye_corpse():
                continue  # Rebind threats and state after the ordinary meal/approach.

            move_priority_heatmap, actions = combat.fight_heur.get_priorities(self, monsters=monsters)
            actions.extend(combat.fight_heur.get_move_actions(self, dis, move_priority_heatmap))
            actions = self._filter_disoriented_fight_actions(actions)

            if ((jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_EMERGENCY_WAND_STAIR_V1)
                    and self.character.prop.hallu
                    and self.current_level().key() == (Level.SOKOBAN, 1)
                    and self.blstats.hitpoints * 100 < self.blstats.max_hitpoints * 45):
                # Never step forward into the 4:1 zoo interior while hallucinating at low HP (s037: (15,50)->(14,50) at 21/94 HP)
                hy_h, hx_h = int(self.blstats.y), int(self.blstats.x)
                def _hallu_zoo_advance(entry):
                    act = entry[1]
                    if act[0] == 'move':
                        ny, nx = hy_h + int(act[1]), hx_h + int(act[2])
                    elif act[0] == 'go_to':
                        ny, nx = int(act[1]), int(act[2])
                    else:
                        return False
                    if 12 <= ny <= 18 and 43 <= nx <= 49:
                        return True
                    if hy_h == 15 and hx_h == 50 and ny <= 14 and nx <= 50:
                        return True
                    return False
                non_adv = [a for a in actions if not _hallu_zoo_advance(a)]
                if non_adv:
                    actions = non_adv

            if self.character.prop.polymorph:
                actions = list(filter(lambda x: x[1][0] != 'ranged', actions))
            # (ours) JF_SOKO_SAVE_AMMO: in Sokoban a missile thrown in an ordinary fight often ends in a hole or
            # behind a boulder; keep them for monsters trapped behind boulders (bots had 0-1 missiles there).
            if os.environ.get("JF_SOKO_SAVE_AMMO") == "1" and self.current_level().dungeon_number == Level.SOKOBAN \
                    and self.blstats.hitpoints >= 0.5 * self.blstats.max_hitpoints:
                actions = list(filter(lambda x: x[1][0] != 'ranged', actions))

            dive = self.global_logic.dive
            if os.environ.get("JF_PIT_DIG") == "1" and dive.diving and self.in_pit() and \
                    self.blstats.hitpoints >= 0.3 * self.blstats.max_hitpoints and \
                    self.current_level().key() not in dive.undiggable and not dive.in_valley() and \
                    dive.dig_gate_open() and dive.digging_tool() is not None and \
                    not any(dive._melee_ignores_elbereth(m[3]) and m[3].mname != 'unknown' for m in monsters):
                # (ours) dig.c: a dwarf digs ~32 effort/turn, pit > 50, hole > 250 -- from our own dig pit the hole
                # is ~6 turns away, while fighting from it (blind, vs Medusa-3's raven flock) lost 30/300 dives
                if getattr(self, '_pit_dig_logged', None) != self.blstats.time // 50:
                    self._pit_dig_logged = self.blstats.time // 50
                    self.log('PIT dig: finishing the hole instead of fighting from the pit')
                dive.dig_with_tool(dive.digging_tool())
                return
            if jf_config.PIT_AWARE_FIGHT and (jf_config.P35_WAVE_A_V1 or self.global_logic.dive.diving) and self.in_pit() and \
                    any(utils.adjacent((self.blstats.y, self.blstats.x), (m[1], m[2])) for m in monsters):
                # B001: climbing out of a pit takes several tries ('You are still in a pit'), each a turn the
                # attacker gets for free (jf16 s11: in our dig pit beside a Grey-elf and a werewolf, 90 -> 38 HP
                # while fight2 kept stepping). With an attacker next to us, fight from the pit.
                stay = [a for a in actions if a[1][0] not in ('move', 'go_to')]
                if stay:
                    if len(stay) < len(actions) and getattr(self, '_pit_fight_logged', None) != self.blstats.time // 50:
                        self._pit_fight_logged = self.blstats.time // 50
                        self.log('PIT fight: in a pit beside an attacker, no stepping out')
                    actions = stay

            # Absolute policy: no melee/kick, including stall-breaker overrides.
            feye_melee = [entry for entry in actions if entry[1][0] in ('melee', 'kick') and
                          self._is_floating_eye_at(self.blstats.y + entry[1][1],
                                                   self.blstats.x + entry[1][2])]
            actions = [entry for entry in actions if entry not in feye_melee]
            if feye_melee and getattr(self, '_eye_filter_logged_turn', None) != self.blstats.time:
                self._eye_filter_logged_turn = self.blstats.time
                self.log('FLOATING_EYE melee veto: combat candidates filtered')
            if jf_config.SPORE_SAFE:
                # a gas spore whose blast would reach a pet, a peaceful or any @ is never hit: its -200 melee
                # priority was still picked when the stall breaker below kept only attacks (see B006)
                actions = [a for a in actions if not (
                    a[1][0] in ('melee', 'kick') and self._spore_unsafe_at(self.blstats.y + a[1][1],
                                                                          self.blstats.x + a[1][2]))]
            if allow_attack_all:
                attack_actions = [a for a in actions if a[1][0] in ('melee', 'kick', 'ranged', 'zap')]
                if attack_actions:
                    actions = attack_actions

            if not actions and os.environ.get("JF_FEYE_UNSTICK") == "1" and feye_melee and \
                    all(self._is_floating_eye_at(m[1], m[2]) for m in monsters):
                # (ours) JF_FEYE_UNSTICK: boxed in by floating eyes (FEYE_FIX filtered every melee) the search
                # below looped inside fight2 for ~4000 turns, so the eat preempt never ran: s10027 starved on
                # Dlvl 3 with a food ration in the pack between eyes at (6,44) and (6,46). Eat what we carry
                # when Hungry; otherwise preserve the absolute no-melee rule.
                bl = self.blstats
                food = [i for i in self.edible_carried_food()
                        if not self.inventory.tin_eating_blocked(i)]
                if food and bl.hunger_state >= Hunger.HUNGRY:
                    self.log(f'FEYE_UNSTICK eating {food[0].text!r} between floating eyes')
                    self.inventory.eat(food[0])
                    continue
            if not actions:
                if (jf_config.SOKO_STALL_FEYE_FIX_V1 and feye_melee and monsters
                        and all(self._is_floating_eye_at(m[1], m[2]) for m in monsters)):
                    key = self.current_level().key()
                    feye_empty_turns += 1
                    in_soko = key[0] == Level.SOKOBAN
                    soko_stuck = in_soko and feye_empty_turns >= 150
                    faint_stuck = feye_empty_turns >= 20 and self.blstats.hunger_state >= Hunger.FAINTING
                    dive = getattr(self.global_logic, 'dive', None)
                    under_fire = (
                        jf_config.SOKO_FEYE_RANGED_AND_ITEMUSE_V1
                        and feye_empty_turns >= 2
                        and (self._hurt_recently(5)
                             or (dive is not None and (dive.shot_recently() or dive.pyrolisk_gaze_exposed())))
                    )
                    if soko_stuck or faint_stuck or under_fire:
                        use_long = (soko_stuck
                                    or (jf_config.FRESH_ELBERETH_HOLD_AND_SOKO_FEYE_V1 and in_soko and faint_stuck))
                        dur = jf_config.FIGHT_IGNORE_TURNS if use_long else (30 if under_fire else 15)
                        for _, y, x, _mon, glyph in monsters:
                            self._fight_ignored[(key, glyph)] = [int(y), int(x), self.blstats.time + dur, True]
                        self.log(f'FEYE_VETO_UNSTICK yielding fight2 after {feye_empty_turns} empty-action turns '
                                 f'(hunger={self.blstats.hunger_state}, under_fire={under_fire}, ignore={dur}t)')
                        return
                else:
                    feye_empty_turns = 0
                # nothing possible (cornered, inventory unknown): let a turn pass instead of a panic loop
                # that freezes the game clock until the no-progress timeout (an s6 dive, T38441)
                self.search()
                continue
            feye_empty_turns = 0

            tlog = getattr(self, '_tactical_logger', None)
            if tlog is None and os.environ.get('JF_TACTICAL_LOG_DIR'):
                from .combat.tactical_logger import TacticalEpisodeLogger, tactical_log_dir
                ldir = tactical_log_dir()
                if ldir:
                    tlog = self._tactical_logger = TacticalEpisodeLogger(ldir)
            use_tactical_mlp = bool(jf_config.TACTICAL_VALUE_MLP_V1 and jf_config.TACTICAL_VALUE_MLP_PATH)
            tactical_snap = None
            tactical_cand_X = None
            if actions and (use_tactical_mlp or tlog is not None):
                from .combat.tactical_features import capture_public_tactical_snapshot, extract_action_features
                enc_turns = (
                    tlog.turns_in_current_encounter(int(self.blstats.time), self.current_level().key())
                    if tlog is not None else 0
                )
                tactical_snap = capture_public_tactical_snapshot(
                    self, monsters=monsters, dis=dis, turns_in_encounter=enc_turns,
                )
                tactical_cand_X = extract_action_features(tactical_snap, [a[1] for a in actions])
                if use_tactical_mlp:
                    from .combat.tactical_mlp import get_cached_model
                    tmodel = get_cached_model(jf_config.TACTICAL_VALUE_MLP_PATH)
                    if tmodel is not None:
                        ml_vals = tmodel.score_actions(
                            tactical_cand_X,
                            alpha_surv=float(jf_config.TACTICAL_VALUE_MLP_ALPHA_SURV),
                            alpha_hp=float(jf_config.TACTICAL_VALUE_MLP_ALPHA_HP),
                        )
                        w_ml = float(jf_config.TACTICAL_VALUE_MLP_WEIGHT)
                        actions = [
                            (float(pri) + w_ml * float(ml_vals[idx]), act)
                            for idx, (pri, act) in enumerate(actions)
                        ]

            priority, best_action = max(actions, key=lambda x: x[0]) if actions else None
            _unified_acted = False
            if jf_config.UNIFIED_COMBAT_MODE and actions:
                from .combat.unified_combat import UnifiedCombatController
                u_ctrl = getattr(self, '_unified_combat_ctrl', None)
                if u_ctrl is None or u_ctrl.mode != jf_config.UNIFIED_COMBAT_MODE:
                    u_ctrl = self._unified_combat_ctrl = UnifiedCombatController(jf_config.UNIFIED_COMBAT_MODE)
                priority, best_action, actions = u_ctrl.choose(
                    self, monsters, actions, allow_attack_all=allow_attack_all,
                )
                _unified_acted = True
            _ls_solo_acted = _unified_acted
            if not _unified_acted and jf_config.P32_LIGHTSPEED_SOLO_COMBAT_V1 and actions and not allow_attack_all and not self.character.prop.hallu:
                from .combat.lightspeed.solo_commander import choose_solo_lightspeed_action
                ls_act = choose_solo_lightspeed_action(self, monsters, allow_attack_all=allow_attack_all, dis=dis)
                if ls_act is not None:
                    best_action = ls_act
                    _ls_solo_acted = True
            if not _ls_solo_acted and jf_config.TACTICAL_ENGINE_V2 and actions and (
                jf_config.TACTICAL_ENGINE_V2_SOKO
                or jf_config.TACTICAL_ENGINE_V2_SOKO_RESCUE
                or self.current_level().dungeon_number != Level.SOKOBAN
            ):
                from .combat.monster_hp_tracker import MonsterHPTracker
                from .combat.tactical_engine_v2 import augment_candidates_v2, choose_action_v2
                hp_tr = getattr(self, '_te2_hp_tracker', None)
                if hp_tr is None:
                    hp_tr = self._te2_hp_tracker = MonsterHPTracker()
                cand_actions = augment_candidates_v2(self, monsters, actions) if not allow_attack_all else actions
                te2_res = choose_action_v2(self, monsters, cand_actions, hp_tracker=hp_tr)
                if te2_res is not None:
                    best_idx, b_sc, h_sc, dbg = te2_res
                    old_act = best_action[0] if best_action is not None else None
                    priority, best_action = cand_actions[best_idx]
                    actions = cand_actions
                    if old_act != best_action[0] and getattr(self, '_te2_log_t', -1) != self.blstats.time:
                        self._te2_log_t = self.blstats.time
                        self.log(dbg)
            elif not _unified_acted and jf_config.TACTICAL_SEARCH_V1 and len(actions) >= 2:
                from .combat.tactical_search import evaluate_actions_3ply
                sim_res = evaluate_actions_3ply(self, monsters, actions)
                if sim_res is not None:
                    best_heur_idx = max(range(len(actions)), key=lambda idx: actions[idx][0])
                    h_sc, h_ps, h_ehp, _ = sim_res[best_heur_idx]
                    best_sim_idx = max(range(len(actions)), key=lambda idx: (sim_res[idx][0], actions[idx][0]))
                    s_sc, s_ps, s_ehp, _ = sim_res[best_sim_idx]
                    # Override 1-ply heuristic ONLY when it faces lethal/high-risk 3-ply survival
                    # AND another safe legal action provides a decisive survival/HP gain.
                    if best_sim_idx != best_heur_idx and (
                        (h_ps < 0.72 and s_ps >= h_ps + 0.20)
                        or (h_ehp < 0.22 and s_ehp >= h_ehp + 0.22 and s_ps >= h_ps + 0.12)
                    ):
                        old_act = best_action[0]
                        priority, best_action = actions[best_sim_idx]
                        if getattr(self, '_tsearch_log_t', -1) != self.blstats.time:
                            self._tsearch_log_t = self.blstats.time
                            self.log(
                                f'TACTICAL_SEARCH override {old_act}->{best_action[0]} '
                                f'(p_surv {h_ps:.2f}->{s_ps:.2f}, end_hp {h_ehp:.2f}->{s_ehp:.2f})'
                            )
            if not _unified_acted and jf_config.P30_MLP_GATED_OVERRIDE_V1 and actions and len(actions) >= 2 and not self.character.prop.hallu:
                lvl_g = self.current_level()
                in_soko_g = (lvl_g.dungeon_number == Level.SOKOBAN)
                in_soko41_g = in_soko_g and (int(getattr(lvl_g, 'dungeon_level', 0)) == 1)
                if in_soko41_g and (jf_config.P30_MLP_SOKO41_PATH or float(jf_config.P30_MLP_SOKO41_GATE_CUT) > 0.0):
                    g_cut = float(jf_config.P30_MLP_SOKO41_GATE_CUT) if float(jf_config.P30_MLP_SOKO41_GATE_CUT) > 0.0 else float(jf_config.P30_MLP_SOKO_GATE_CUT)
                    g_delta = float(jf_config.P30_MLP_SOKO41_GATE_DELTA) if float(jf_config.P30_MLP_SOKO41_GATE_CUT) > 0.0 else float(jf_config.P30_MLP_SOKO_GATE_DELTA)
                    g_path = jf_config.P30_MLP_SOKO41_PATH or jf_config.P30_MLP_SOKO_PATH or jf_config.TACTICAL_VALUE_MLP_PATH
                else:
                    g_cut = float(jf_config.P30_MLP_SOKO_GATE_CUT if in_soko_g else jf_config.P30_MLP_PRE_GATE_CUT)
                    g_delta = float(jf_config.P30_MLP_SOKO_GATE_DELTA if in_soko_g else jf_config.P30_MLP_PRE_GATE_DELTA)
                    g_path = (jf_config.P30_MLP_SOKO_PATH if in_soko_g else jf_config.P30_MLP_PRE_PATH) or jf_config.TACTICAL_VALUE_MLP_PATH
                if g_cut > 0.0 and g_path:
                    from .combat.tactical_mlp import get_cached_model
                    g_model = get_cached_model(g_path)
                    if g_model is not None:
                        if tactical_snap is None:
                            from .combat.tactical_features import capture_public_tactical_snapshot
                            enc_turns_g = (
                                tlog.turns_in_current_encounter(int(self.blstats.time), self.current_level().key())
                                if tlog is not None else 0
                            )
                            tactical_snap = capture_public_tactical_snapshot(
                                self, monsters=monsters, dis=dis, turns_in_encounter=enc_turns_g,
                            )
                        from .combat.tactical_features import extract_action_features
                        cand_X_g = (
                            tactical_cand_X
                            if (tactical_cand_X is not None and len(tactical_cand_X) == len(actions))
                            else extract_action_features(tactical_snap, [a[1] for a in actions])
                        )
                        p_surv_g, hp_pred_g = g_model.predict_batch(cand_X_g)
                        cur_idx_g = 0
                        for idx_g, (_, act_g) in enumerate(actions):
                            if act_g is best_action or act_g == best_action:
                                cur_idx_g = idx_g
                                break
                        cur_ps = float(p_surv_g[cur_idx_g])
                        cur_kind_g = actions[cur_idx_g][1][0]
                        safe_pick = (cur_kind_g == 'pickup' and self.blstats.hitpoints * 5 >= self.blstats.max_hitpoints * 2 and cur_ps >= 0.85)
                        if not safe_pick and (1.0 - cur_ps) >= g_cut:
                            alpha_hp_g = float(jf_config.P30_MLP_GATE_ALPHA_HP)
                            best_idx_g = max(
                                range(len(actions)),
                                key=lambda i: (float(p_surv_g[i]) + alpha_hp_g * float(np.clip(hp_pred_g[i], -1.0, 0.5)), actions[i][0]),
                            )
                            if best_idx_g != cur_idx_g and float(p_surv_g[best_idx_g]) >= cur_ps + g_delta:
                                old_act_g = best_action[0] if best_action is not None else None
                                priority, best_action = actions[best_idx_g]
                                if getattr(self, '_mlp_gate_log_t', -1) != self.blstats.time:
                                    self._mlp_gate_log_t = self.blstats.time
                                    self.log(
                                        f'P30_MLP_GATE override {old_act_g}->{best_action[0]} '
                                        f'(p_surv {cur_ps:.3f}->{float(p_surv_g[best_idx_g]):.3f}, '
                                        f'hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)})'
                                    )
            # Controlled safe tactical exploration during self-play data generation ONLY
            # (strictly post-veto safe actions, within heuristic margin <= 8.0, HP > 35%).
            exp_p_raw = os.environ.get('JF_TACTICAL_EXPLORE_P', '')
            if exp_p_raw and len(actions) >= 2 and self.blstats.hitpoints * 20 > self.blstats.max_hitpoints * 7:
                try:
                    exp_p = float(exp_p_raw)
                except ValueError:
                    exp_p = 0.0
                if exp_p > 0.0:
                    rng_exp = getattr(self, '_tactical_exp_rng', None)
                    if rng_exp is None:
                        rng_exp = self._tactical_exp_rng = np.random.default_rng(
                            (os.getpid() * 1000003 + int(self.blstats.time)) & 0xFFFFFFFF
                        )
                    if rng_exp.random() < exp_p:
                        ranked = sorted(actions, key=lambda x: x[0], reverse=True)
                        if ranked[0][0] - ranked[1][0] <= 8.0:
                            priority, best_action = ranked[1]
            if not _ls_solo_acted and (jf_config.SOKO_TOP_RESCUE_V1
                    and best_action is not None
                    and best_action[0] == 'move'
                    and self.current_level().key() == (Level.SOKOBAN, 1)
                    and (
                        (best_action[2] > 0 and (int(self.blstats.y), int(self.blstats.x)) in ((15, 49), (16, 49)))
                        or (jf_config.SOKO_ZOO_MELEE_UNSTICK_V2
                            and 12 <= int(self.blstats.y) <= 18 and 43 <= int(self.blstats.x) <= 49)
                    )
                    and self.blstats.time - getattr(self, '_soko_zoo_stall_last_t', -999) <= 20
                    and self.blstats.hitpoints * 10 >= self.blstats.max_hitpoints * 7
                    and not self.losing_fight()):
                # movement_priority.py:164 sums -9 per adjacent monster, so 2-3 sleeping zoo
                # monsters behind the 4:1 doorway/room give +18..+32 to step out, beating
                # melee (+16) and causing 50-290x bounce loops until starvation.
                melees = [a for a in actions if a[1][0] == 'melee' and a[0] >= 10]
                if melees:
                    priority, best_action = max(melees, key=lambda a: (a[1][1] == 0 and a[1][2] == -1, a[0]))
                    self.log(f'SOKO_TOP_RESCUE doorway melee {best_action} instead of retreating '
                             f'at {(int(self.blstats.y), int(self.blstats.x))} '
                             f'hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
            if jf_config.P33_NHSIM_COMBAT_V1 and not jf_config.P33_NHSIM_SUPERVISOR_V1 and actions and best_action is not None and not allow_attack_all and not self.character.prop.hallu:
                from .combat.nhsim.commander import choose_nhsim_combat_action
                nhsim_act = choose_nhsim_combat_action(
                    self,
                    monsters,
                    baseline_action=best_action,
                    base_actions=actions,
                    allow_attack_all=allow_attack_all,
                    dis=dis,
                )
                if nhsim_act is not None:
                    best_action = nhsim_act
            if tlog is not None and tactical_snap is not None and best_action is not None:
                try:
                    chosen_vec = None
                    if not getattr(tlog, 'use_v2', False) and tactical_cand_X is not None and len(tactical_cand_X) == len(actions):
                        for idx, (_, act) in enumerate(actions):
                            if act is best_action or act == best_action:
                                chosen_vec = tactical_cand_X[idx]
                                break
                    tlog.record_combat_step(tactical_snap, chosen_action=best_action, chosen_vec=chosen_vec, agent=self)
                except Exception:  # noqa: BLE001
                    pass
            if jf_config.SLOW_MONSTER_PREPARATION and best_action[0] in ('move', 'go_to', 'wait'):
                from .combat.slow_preparation import SlowPreparation
                owner=getattr(self,'_slow_preparation',None)
                if owner is None:owner=self._slow_preparation=SlowPreparation(self)
                proposal=owner.choose(monsters)
                if proposal is not None and owner.execute(proposal,monsters):
                    wait_counter=0
                    continue  # Existing combat reassesses; outer emergencies keep priority.

            with self.env.debug_tiles(move_priority_heatmap, color='turbo', is_heatmap=True):
                actions_str = '|'.join([combat.utils.action_str(self, a) for a in sorted(actions, key=lambda x: x[0])])
                with self.env.debug_log(actions_str):
                    wait_counter = self._fight2_perform_action(best_action, wait_counter)
            if self._fight_stall_turns():
                self._note_fight_stall(best_action, monsters)

    _GAS_SPORE = None

    def _spore_unsafe_at(self, y, x):
        if Agent._GAS_SPORE is None:
            Agent._GAS_SPORE = MON.from_name('gas spore')
        return 0 <= y < self.glyphs.shape[0] and 0 <= x < self.glyphs.shape[1] and \
            self.glyphs[y, x] == Agent._GAS_SPORE and combat.fight_heur.spore_blast_hits_friend(self, y, x)

    _FLOATING_EYE = None

    def _is_floating_eye_at(self, y, x):
        if Agent._FLOATING_EYE is None:
            Agent._FLOATING_EYE = MON.from_name('floating eye')
        return 0 <= y < self.glyphs.shape[0] and 0 <= x < self.glyphs.shape[1] and \
            self.glyphs[y, x] == Agent._FLOATING_EYE

    @Strategy.wrap
    def unsqueeze(self):
        """UNSQUEEZE: a diagonal step between two rock corners needs <= 600 carried (hack.c cant_squeeze_thru), and the
        item logic fills up to ~950. Picking up loot in a corridor bend left a base2-public s9 Valkyrie with no
        way out of its square for 8000 turns (the whole XL7-8 grind, then 4700 turns of its dive; STALL
        reachable=1, both exits diagonal squeezes); base-public s10, base-jf16 s0 and base-jf26 s12 (Dlvl 1) and
        base2-public s1 (Mines 1) were boxed in the same way. When a squeeze would open up the level, drop to 550
        for a while and leave the dropped pile alone."""
        # the dive only (the b3 guard fired it in 3 public grinds on boxes that resolve themselves, reshuffling them),
        # and only once boxed in on one square for UNSQUEEZE_TURNS
        if not jf_config.UNSQUEEZE or self.inventory.items.total_weight <= 600 or \
                not self.global_logic.dive.diving or \
                self.blstats.time < getattr(self, '_squeeze_cap_until', -1) or \
                self.current_level().dungeon_number == Level.SOKOBAN:
            yield False
        here = (*self.current_level().key(), self.blstats.y, self.blstats.x)
        reach = int((self.bfs() != -1).sum())
        if reach > 5:
            self._boxed_since = None
            yield False
        boxed = getattr(self, '_boxed_since', None)
        if boxed is None or boxed[0] != here:
            self._boxed_since = (here, self.blstats.time)
            yield False
        if self.blstats.time - boxed[1] < jf_config.UNSQUEEZE_TURNS:
            yield False
        wide = int((self.bfs(force_squeeze=True) != -1).sum())
        if wide < reach + 10:
            yield False
        # never at the price of the essentials: what we wear and wield and the digging tool must fit under the cap
        # (the b3 guard's grind version dropped a pick-axe in jf16 s6 -- the split keeps it only while diving -- and
        # the dive, 0.602 in base3, had no tool: 0.075)
        tool = self.global_logic.dive.digging_tool()
        essential = sum(i.weight() for i in self.inventory.items.all_items if i.equipped or i is tool)
        if essential > 540:
            yield False
        yield True
        self._boxed_since = None
        self.log(f'UNSQUEEZE: boxed in ({reach} squares) carrying {self.inventory.items.total_weight}; a squeeze '
                 f'reaches {wide}: dropping to 550')
        self._squeeze_cap_until = self.blstats.time + 300
        self.inventory.arrange_items().run()
        self.inventory.unreachable_items_until[self.inventory._here()] = self.blstats.time + 5000

    @utils.debug_log('feye_blocker')
    @Strategy.wrap
    def feye_blocker(self):
        """Try ranged clearance of an eye blocker; never permit melee."""
        if not jf_config.FEYE_BLOCKER or self.character.prop.blind or self.character.prop.polymorph:
            yield False
        # (2026-10-09, early_deaths.md B) only in Sokoban (no other way through): elsewhere 4 early deaths came from
        # this melee -- frozen up to 127 turns, killed by a bat/kitten/hobbit; outside Sokoban go around or leave
        if jf_config.FEYE_BLOCKER_SOKO_ONLY and self.current_level().dungeon_number != Level.SOKOBAN:
            yield False
        bl = self.blstats
        here = (*self.current_level().key(), bl.y, bl.x)
        st = getattr(self, '_feye_block_since', None)
        blk = getattr(self, '_attack_blocker', None)
        forced = blk is not None and tuple(blk[:2]) == tuple(self.current_level().key()) and bl.time - blk[4] < 100 and \
            utils.adjacent((bl.y, bl.x), (blk[2], blk[3]))
        if st is None or st[0] != here:
            self._feye_block_since = (here, bl.time)
            st = self._feye_block_since
        area_pinned = False
        if jf_config.FEYE_DEADEND_FIX_V1:
            ast = getattr(self, '_feye_area_since', None)
            if (ast is None or ast[0][:2] != here[:2]
                    or max(abs(int(ast[0][2]) - int(bl.y)), abs(int(ast[0][3]) - int(bl.x))) > 2):
                self._feye_area_since = (here, bl.time)
                ast = self._feye_area_since
            wait_thr = 40 if bl.hunger_state >= Hunger.HUNGRY else 120
            area_pinned = (bl.time - ast[1] >= wait_thr)
        weak_pinned = False
        if jf_config.SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 or jf_config.FEYE_COIN_STARVE_V1:
            if bl.hunger_state >= Hunger.WEAK:
                wst = getattr(self, '_feye_weak_since', None)
                if (wst is None or wst[0][:2] != here[:2]
                        or max(abs(int(wst[0][2]) - int(bl.y)), abs(int(wst[0][3]) - int(bl.x))) > 2):
                    self._feye_weak_since = (here, bl.time)
                    wst = self._feye_weak_since
                if jf_config.FEYE_COIN_STARVE_V1:
                    weak_pinned = (bl.hunger_state >= Hunger.FAINTING) or (bl.time - wst[1] >= 25)
                else:
                    weak_pinned = (bl.time - wst[1] >= 200)
            else:
                self._feye_weak_since = None
        if (bl.time - st[1] < 300 and not forced and not weak_pinned and not area_pinned) or bl.hitpoints < bl.max_hitpoints / 2:
            yield False
        mons = self.get_visible_monsters()
        if forced:
            g = self.glyphs[blk[2], blk[3]]
            eye = MON.is_monster(g) and MON.permonst(g).mname == 'floating eye'
            # (bug fix 2026-09-30) an eye: blind/throw first, and the unsafe melee only with no mobile hostile within 7
            # (dev115 s? top level: forced melee of an eye at full HP, paralysed and killed)
            busy = any(m[3].mname not in self._FIGHT_PASSIVE and getattr(m[3], 'mmove', 12) > 3 and
                       not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] and
                       max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 7 for m in mons)
            if eye and self._feye_can_safe_attack():
                yield True
                self.log(f'PASSIVE_BLOCKER floating eye at {(blk[2], blk[3])}: safe attack')
                if not self._feye_safe_attack(blk[2], blk[3]):
                    self.search()
                return
            if MON.is_monster(g) and MON.permonst(g).mname in self._FIGHT_PASSIVE and \
                    (not eye and bl.hitpoints >= 40):
                yield True
                self.log(f'PASSIVE_BLOCKER {MON.permonst(g).mname} at {(blk[2], blk[3])} blocked us 20 times: attacking it')
                with self.atom_operation():
                    self.step(A.Command.FIGHT)
                    self.direction(blk[2], blk[3])
                return
            self._attack_blocker = None
        # an eye in a dark corridor flickers in and out of view (disc7 s10093 never fired): remember where one was seen
        seen = self.__dict__.setdefault('_eye_seen', {})
        key = self.current_level().key()
        for m in mons:
            if m[3].mname == 'floating eye':
                seen[(key, int(m[1]), int(m[2]))] = bl.time
        eyes = [(None, y, x, None, None) for (k, y, x), t in seen.items()
                if k == key and bl.time - t <= 50 and utils.adjacent((bl.y, bl.x), (y, x))]
        # (only mobile hostiles within 3 count: disc6 s10093 never fired -- Sokoban's monsters behind boulders are 'near')
        # only hostiles that can reach us veto it: disc9 trace of s10093 -- a 1-wide dead-end corridor, the eye below us and a
        # queue of monsters (x v i d i) stuck behind it, all 'within 3' -- the bot waited there until it starved
        if not eyes or any(m[3].mname not in self._FIGHT_PASSIVE and utils.adjacent((bl.y, bl.x), (m[1], m[2]))
                           for m in mons):
            yield False
        # (bug fix 2026-09-30) not while resting/fainting next to it (that isn't 'pinned'), and only with HP to spare and
        # no mobile hostile within 7 that can walk up while we're frozen: dev103 s10317 (39/78 HP, bats + homunculus +
        # rock mole about) and s10284 (fainting, kitten + rock mole) were killed during the paralysis
        # Note: under FEYE_DEADEND_FIX_V1, feye_blocker NEVER melees (ranged throws/zaps only, 0 paralysis risk),
        # so mobile hostiles trapped behind the eye at d=2..7 must not veto safe ranged clearance (d<=1 already vetoed above).
        if ((not jf_config.FEYE_VETO_FIX_V1 and bl.hunger_state >= Hunger.WEAK)
                or (not jf_config.FEYE_DEADEND_FIX_V1 and not (jf_config.FEYE_COIN_STARVE_V1 and weak_pinned) and bl.hitpoints < 0.75 * bl.max_hitpoints)
                or (not jf_config.FEYE_DEADEND_FIX_V1 and not (jf_config.FEYE_COIN_STARVE_V1 and weak_pinned) and any(
                    m[3].mname not in self._FIGHT_PASSIVE and getattr(m[3], 'mmove', 12) > 3 and
                    not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] and
                    max(abs(m[1] - bl.y), abs(m[2] - bl.x)) <= 7 for m in mons))):
            yield False
        _, y, x, _, _ = eyes[0]
        # Admission must be read-only. A blocker with no executable ranged
        # action must not preempt navigation merely to SEARCH indefinitely.
        # The melee veto remains unconditional (uhitm.c:2876-2904).
        ranged_available = self.inventory.get_best_ranged_set()[1] is not None or (
            os.environ.get("JF_FEYE_RANGED") == "1" and self._feye_junk() is not None)
        safe_ranged = ranged_available and combat.fight_heur.ranged_priority(
            self, y - bl.y, x - bl.x, mons) is not None
        # (2026-10-10) adjacent and pinned: throw any missile straight at it (no line to check past one square) --
        # hunt7 s10945 meleed with 5 darts in the pack (ranged_priority said no), was frozen, an Uruk-hai killed it
        _, ammo = self.inventory.get_best_ranged_set()
        if ammo is None:
            ammo = next((i for i in self.inventory.items if not i.equipped and i.is_unambiguous() and
                         i.object.name in ('dart', 'dagger', 'orcish dagger', 'elven dagger', 'knife', 'shuriken',
                                           'flint stone', 'rock')), None)
        if ammo is None:
            # any junk: a thrown non-weapon still does 1-2 (dmgval), a floating eye has ~9 HP (hunt7 s10941: meleed it,
            # frozen 30+ turns, a hobbit beat it to death from 77 HP)
            from . import item_values
            junk = [i for i in self.inventory.items if not i.equipped and
                    i.category in (nh.TOOL_CLASS, nh.WEAPON_CLASS, nh.ARMOR_CLASS) and
                    not i.is_possible_container() and not i.is_container() and item_values.value(i) < 6 and
                    i.shop_status != Item.UNPAID and i.unit_weight(with_content=False) <= 400 and
                    i.status != Item.CURSED and
                    not (i.objs and i.objs[0].name in ('mirror', 'crystal ball', 'expensive camera', 'magic lamp',
                                                       'magic marker'))]   # hunt8 s10946: one dagger thrown, nothing else allowed
            # (2026-10-10) never anything that breaks: a thrown mirror shatters, Luck -2 (dothrow.c breakobj) -- disc137
            # threw looking glasses 7 times in 6 games, then hunger prayers failed at 1000-1700-turn gaps
            ammo = min(junk, key=lambda i: (item_values.value(i), i.unit_weight(with_content=False)), default=None)
        if (ammo is None and (jf_config.SOKO_NORTH_HOLE_AND_PRAY_ELB_V1 or jf_config.FEYE_DEADEND_FIX_V1 or jf_config.FEYE_COIN_STARVE_V1)
                and (bl.hunger_state >= Hunger.WEAK or (jf_config.FEYE_DEADEND_FIX_V1 and area_pinned))
                and (bl.time - st[1] >= 300 or weak_pinned or area_pinned)):
            # Starvation emergency pinned next to a 9-HP floating eye: throw any non-fragile
            # unequipped item (picked right back up 1 tile away once the eye dies) instead of starving.
            from . import item_values
            _ban = ('mirror', 'crystal ball', 'expensive camera', 'magic lamp', 'magic marker',
                    'luckstone', 'loadstone', 'touchstone', 'egg')
            desp = [
                i for i in self.inventory.items
                if not i.equipped
                and i.category in (nh.TOOL_CLASS, nh.WEAPON_CLASS, nh.ARMOR_CLASS, nh.GEM_CLASS,
                                   nh.SCROLL_CLASS, nh.RING_CLASS, nh.AMULET_CLASS, nh.FOOD_CLASS,
                                   nh.SPBOOK_CLASS)
                and not i.is_possible_container() and not i.is_container()
                and i.shop_status != Item.UNPAID
                and i.unit_weight(with_content=False) <= 400
                and i.status != Item.CURSED
                and not (i.objs and any(o.name in _ban for o in i.objs))
            ]
            ammo = min(desp, key=lambda i: (item_values.value(i), i.unit_weight(with_content=False)), default=None)
            if ammo is None and (jf_config.FEYE_DEADEND_FIX_V1 or (jf_config.FEYE_COIN_STARVE_V1 and weak_pinned)):
                # Throw single gold coins (1d2 dmg) or non-cursed non-artifact wielded weapon (picked right back up!)
                ammo = next((i for i in self.inventory.items if i.category == nh.COIN_CLASS and i.count > 0), None)
            if ammo is None and (jf_config.FEYE_DEADEND_FIX_V1 or (jf_config.FEYE_COIN_STARVE_V1 and weak_pinned)) and not self.hands_welded():
                mh = self.inventory.items.main_hand
                if (mh is not None and mh.status != Item.CURSED and mh.shop_status != Item.UNPAID
                        and 'Excalibur' not in (mh.text or '') and 'Mjollnir' not in (mh.text or '')
                        and mh.unit_weight(with_content=False) <= 100):
                    ammo = mh
        # a miss flies on past the eye: not with a pet or a peaceful within 8 behind it
        dy_, dx_ = y - self.blstats.y, x - self.blstats.x
        behind_friend = False
        by_, bx_ = y, x
        for _ in range(8):
            by_, bx_ = by_ + dy_, bx_ + dx_
            if not (0 <= by_ < self.glyphs.shape[0] and 0 <= bx_ < self.glyphs.shape[1]) or \
                    not self.current_level().walkable[by_, bx_]:
                break
            if self.glyphs[by_, bx_] in G.PETS or self.monster_tracker.peaceful_monster_mask[by_, bx_]:
                behind_friend = True
                break
        fallback_ready = ammo is not None and not behind_friend and \
                not self.monster_tracker.peaceful_monster_mask[y, x] and self.glyphs[y, x] not in G.PETS
        wand_fallback = None
        if (jf_config.FEYE_PINNED_WAND_V1 and not safe_ranged and not fallback_ready
                and not behind_friend
                and not self.monster_tracker.peaceful_monster_mask[y, x]
                and self.glyphs[y, x] not in G.PETS):
            ok_wands = ('striking', 'magic missile', 'cold', 'fire', 'lightning', 'teleportation')
            for wi in self.inventory.items:
                if not wi.is_wand() or not wi.objs or self.inventory.is_known_empty(wi) or wi.comment == 'EMPT':
                    continue
                if not all(o.name in ok_wands for o in wi.objs):
                    continue
                if wi.uses and ':' in wi.uses and wi.uses.split(':')[1].isdigit() and int(wi.uses.split(':')[1]) <= 0:
                    continue
                if callable(getattr(wi, 'has_known_empty_charges', None)) and wi.has_known_empty_charges():
                    continue
                wand_fallback = wi
                break
        if not safe_ranged and not fallback_ready and wand_fallback is None:
            yield False
        yield True
        self._feye_block_since = (here, bl.time - 290)
        self.log(f'FEYE_BLOCKER pinned {bl.time - st[1]} turns next to the floating eye at {(y, x)}: ranged attack')
        if safe_ranged and self._feye_safe_attack(y, x):
            return
        if fallback_ready:
            self.log(f'FEYE_BLOCKER throwing {ammo.text!r} at the floating eye instead of hitting it')
            if self.fire(ammo, self.calc_direction(self.blstats.y, self.blstats.x, y, x)):
                return
        if wand_fallback is not None:
            self.log(f'FEYE_BLOCKER zapping {wand_fallback.text!r} at the floating eye instead of stalling')
            if self.zap(wand_fallback, self.calc_direction(self.blstats.y, self.blstats.x, y, x)):
                return
        self.log('FLOATING_EYE melee veto: blocker has no safe ranged attack')
        self.search()

    @utils.debug_log('gas_escape')
    @Strategy.wrap
    def gas_escape(self):
        """(bug fix 2026-09-29) GAS_ESCAPE: inside a stinking cloud (region.c: 'Something is burning your lungs!', 'You cough
        and spit blood!' blind; the cloud glyph S_poisoncloud when seen) walk out -- disc4 s75121 stood blind in one
        until dead. Target: the nearest reachable square 4+ from where the gas hit us and not under a visible cloud."""
        if not jf_config.GAS_ESCAPE:
            yield False
        bl = self.blstats
        msg = self.message or ''
        cloud = self.glyphs == SS.S_poisoncloud
        y0, x0 = bl.y, bl.x
        near_cloud = cloud[max(y0 - 1, 0):y0 + 2, max(x0 - 1, 0):x0 + 2].any()
        if 'burning your lungs' in msg or 'You cough' in msg or near_cloud:
            if bl.time > getattr(self, '_gas_until', -1):
                self._gas_origin = (y0, x0)
            self._gas_until = bl.time + 8
        if bl.time > getattr(self, '_gas_until', -1):
            yield False
        oy, ox = self._gas_origin
        if max(abs(y0 - oy), abs(x0 - ox)) >= 4 and not near_cloud:
            yield False
        dis = self.bfs()
        cand = (dis > 0) & ~cloud
        ys, xs = np.nonzero(cand)
        far = [(int(dis[y, x]), int(y), int(x)) for y, x in zip(ys, xs) if max(abs(y - oy), abs(x - ox)) >= 4]
        if not far:
            yield False
        yield True
        _, ty, tx = min(far)
        self.log(f'GAS escaping the cloud: {(y0, x0)} -> {(ty, tx)}')
        self.go_to(ty, tx, max_steps=3)

    @utils.debug_log('unstick_blindfold')
    @Strategy.wrap
    def unstick_blindfold(self):
        """(bug fix 2026-09-29) a blindfold/towel still worn after a FEYE blind attack: b22_0 s49718 put on a cursed towel,
        '_feye_blindfold_stuck' was set once and never retried, and it stayed blind for ~10000 turns (its towel was
        uncursed by then). Retry REMOVE every 50 turns; while it's cursed, pray when safe (pray.c: TROUBLE_CURSED_BLINDFOLD
        is a major trouble)."""
        if not jf_config.UNSTICK_BLINDFOLD or self.character.prop.polymorph:
            yield False
        worn = next((i for i in self.inventory.items if i.objs and i.objs[0].name in self._FEYE_TOOLS and i.equipped),
                    None)
        if worn is None or self.blstats.time - getattr(self, '_unstick_try', -999) < 50:
            yield False
        yield True
        self._unstick_try = self.blstats.time
        if worn.status == Item.CURSED:
            if not self.prayer_failed and self.is_safe_to_pray(800):
                self.log(f'UNSTICK praying for the cursed {worn.text!r}')
                self._pray_reason = 'cursed blindfold'
                self.pray()
                # pray.c:463-465,501-511 uncurses but does not remove the tool.
                # Finish the public-confirmed recovery before the 50-turn retry.
                self.inventory.items.update(force=True)
                worn = next((i for i in self.inventory.items if i.objs and
                             i.objs[0].name in self._FEYE_TOOLS and i.equipped), None)
                if worn is None or worn.status not in (Item.UNCURSED, Item.BLESSED):
                    return
            else:
                return
        letter = self.inventory.items.get_letter(worn)

        def remove():
            if 'What do you want to remove?' in self.single_message:
                yield letter

        self.step(A.Command.REMOVE, remove())
        self.inventory.items.update(force=True)
        if not any(i.objs and i.objs[0].name in self._FEYE_TOOLS and i.equipped for i in self.inventory.items):
            self._feye_blindfold_stuck = False
            self.log(f'UNSTICK removed {worn.text!r}')
        elif 'cursed' in (self.message or ''):
            worn.status = Item.CURSED
            self.log(f'UNSTICK {worn.text!r} is cursed')

    def _boulder_exit_obstruction(self, component, *, _dis=None, _exits=None):
        """Use the existing public route guards, relaxing boulders only."""
        level = self.current_level()
        if level.dungeon_number == Level.SOKOBAN:
            return None
        exits = _exits if _exits is not None else (set(level.get_stairs(all=True)) - set(component))
        if not exits or not utils.any_in(self.glyphs, G.BOULDER):
            return None
        boulders = utils.isin(self.glyphs, G.BOULDER)
        try:
            self.bfs(_allow_boulders=True)
            walkable = self._bfs_walkable.copy()
        finally:
            # The hypothetical query must not leave routing masks paired with
            # the normal cached distance map. Normal bfs restores that cache.
            self.bfs()
        # Never plan destructive recovery through shop merchandise.
        walkable[boulders & (level.shop | level.shop_interior)] = False
        if (utils._FG is not None and _dis is not None and _dis.flags.c_contiguous
                and walkable.flags.c_contiguous and boulders.flags.c_contiguous):
            return utils._FG.exit_obstruction(_dis, exits, walkable, boulders)
        from .boulder_recovery import exit_obstruction
        return exit_obstruction(component, exits, walkable, boulders)

    @Strategy.wrap
    def recover_rust_exit(self):
        from .rust_exit_recovery import plan, execute
        proposal = plan(self)
        if proposal is None:
            yield False
            return
        yield True
        return execute(self, proposal)

    @utils.debug_log('unbox_boulders')
    @Strategy.wrap
    def unbox_boulders(self):
        """UNBOX (bug fix 2026-09-29): boulders on every walkable neighbour leave the BFS one square (it never
        pushes), and the bot searched in place: rep 216 had 5 games stuck 3500-38000 turns (STALL reachable=1,
        neighbours all boulders; Sokoban 4:1/4:4 and Dlvl 10/17). After 100 turns boxed in, push each boulder
        in turn (hack.c moverock; in Sokoban only orthogonally), else break one with a pick-axe (dig.c)."""
        if not jf_config.UNBOX:
            yield False
        level = self.current_level()
        dis = self.bfs()
        soko = level.dungeon_number == Level.SOKOBAN
        n_reach = utils._FG.count_reachable(dis) if (utils._FG is not None and dis.flags.c_contiguous) else int((dis != -1).sum())
        if soko:
            if n_reach > 1:
                self._unbox_since = None
                yield False
            component = tuple(zip(*((dis != -1).nonzero())))
            exit_plan = None
        else:
            # Fast-path: when >2 tiles are reachable and either no boulder is visible or all
            # known stairs are already reachable, exit_plan is guaranteed None!
            unreach_exits = None
            if utils.any_in(self.glyphs, G.BOULDER):
                unreach_exits = [p for p in level.get_stairs(all=True) if dis[p[0], p[1]] == -1]
            if n_reach > 2 and not unreach_exits:
                self._unbox_since = None
                yield False
            if unreach_exits:
                exit_plan = self._boulder_exit_obstruction(None, _dis=dis, _exits=unreach_exits)
            else:
                exit_plan = None
            if n_reach > 2 and exit_plan is None:
                self._unbox_since = None
                yield False
            component = tuple(zip(*((dis != -1).nonzero())))
        # Recorded two-square pocket alternated search targets across an own pit.
        # Bind the wait to the component, not the current square. Keep the
        # existing Sokoban solver/recovery boundary unchanged.
        here = (*level.key(), component)
        since = getattr(self, '_unbox_since', None)
        if since is None or since[0] != here:
            self._unbox_since = (here, self.blstats.time)
            self._unbox_evals = 0
            if not getattr(self, '_unbox_now', False):
                yield False
            since = self._unbox_since
        # (fix 2026-09-29) also after 20 checks with no turn passing, or right after a scroll of earth: boxed in, the
        # exploration spun without acting (no turns -> the 100-turn wait never ended; id1 s10151 hung until abandoned)
        self._unbox_evals = getattr(self, '_unbox_evals', 0) + 1
        if self.blstats.time - since[1] < 100 and self._unbox_evals < 20 and not getattr(self, '_unbox_now', False):
            yield False
        self._unbox_now = False
        y0, x0 = self.blstats.y, self.blstats.x
        stance = (y0, x0)
        if exit_plan is not None:
            stance = exit_plan['stance']
            boulders = [exit_plan['boulder']]
        elif len(component) == 2:
            # Prefer an observed free destination outside the pocket. Native
            # moverock still owns legality (hack.c:105-156); a monster or a
            # changed square can refuse the push. Never infer unseen terrain.
            exits = []
            for sy, sx in component:
                for by, bx in self.neighbors(sy, sx, shuffle=False):
                    dy, dx = 2 * by - sy, 2 * bx - sx
                    if (self.glyphs[by, bx] in G.BOULDER
                            and 0 <= dy < level.objects.shape[0]
                            and 0 <= dx < level.objects.shape[1]
                            and level.walkable[dy, dx]
                            and self.glyphs[dy, dx] not in G.BOULDER
                            and (dy, dx) not in component):
                        exits.append((int(self.bfs()[sy, sx]), (sy, sx), (by, bx)))
            if not exits:
                yield False
            _, stance, boundary = min(exits)
            boulders = [boundary]
        else:
            boulders = [(y, x) for y, x in self.neighbors(y0, x0, shuffle=False)
                        if self.glyphs[y, x] in G.BOULDER and (not soko or y == y0 or x == x0)]
        if not boulders:
            yield False
        yield True
        _unbox_was_stuck = getattr(self, '_unbox_evals', 0) >= 20
        self._unbox_since = (here, self.blstats.time)   # one round per 100 turns
        if jf_config.SOKO_STALL_AND_TERRAIN_FIX_V1 or jf_config.SOKO_DROP_ELIM_V9:
            self._unbox_evals = 0
        if stance != (y0, x0):
            self.go_to(*stance)
            if (self.blstats.y, self.blstats.x) != stance or self.current_level() is not level:
                return
            y0, x0 = stance
        if any(self.glyphs[y, x] not in G.BOULDER for y, x in boulders):
            return
        if exit_plan is not None:
            self.log(f'UNBOX restoring known exit {exit_plan["exit"]}: '
                     f'{exit_plan["obstruction_count"]} public boulder obstruction(s)')
        if soko and jf_config.SOKO_RECOVER:
            # (bug fix 2026-09-29) boxed in on a Sokoban level is just a board position: the whole-board solver plans
            # from here. dev27rec s10283: UNBOX pushed one boulder blind and broke another (Luck -1), the level was
            # never touched again and the game sat 10000 turns on it until a leocrotta killed it.
            try:
                r = self.global_logic._soko_endgame_push()
            except (AgentPanic, AssertionError):
                r = None
            if r is not None and (not jf_config.SOKO_STALL_AND_TERRAIN_FIX_V1 or r is True or (self.blstats.y, self.blstats.x) != (y0, x0)):
                self.log(f'UNBOX boxed in on a Sokoban level at {(y0, x0)}: following the solver plan instead')
                return
        self.log(f'UNBOX boxed in by {len(boulders)} boulder(s) at {(y0, x0)}: pushing')
        for y, x in boulders:
            try:
                self.direction(y, x)
            except (AgentPanic, AssertionError):
                pass
            if (self.blstats.y, self.blstats.x) != (y0, x0):
                self.log(f'UNBOX pushed the boulder at {(y, x)}')
                return
        if soko and jf_config.SOKO_RECOVER and len(boulders) > 1:
            # (2026-09-30) break a boulder whose loss leaves the board solvable, if there is one (dev33 s10315: blind
            # breaks left 1 boulder for 2 holes); if none, the level is lost either way and getting out comes first
            ok = [b for b in boulders if self.global_logic._soko_solvable_without(b)]
            boulders = ok + [b for b in boulders if b not in ok]
            self.log(f'UNBOX Sokoban: {len(ok)} of {len(boulders)} boulders can go without losing the level')
        _unbox_ext = bool((soko and jf_config.SOKO_DROP_ELIM_V8) or (jf_config.SOKO_DROP_ELIM_V9 and (soko or _unbox_was_stuck)))
        _unbox_pool = list(flatten_items(self.inventory.items)) if _unbox_ext else self.inventory.items
        pick = next((i for i in _unbox_pool if i.is_unambiguous() and i.status != Item.CURSED and
                     i.object.name == 'pick-axe'), None)
        if pick is None:
            pick = next((i for i in _unbox_pool if i.is_unambiguous() and i.status != Item.CURSED and
                         i.object.name == 'dwarvish mattock'), None)
        _shield_unbox = self.inventory.items.off_hand
        _mattock_ok = (
            pick is not None and pick.object.name == 'dwarvish mattock'
            and (_shield_unbox is None or (_unbox_ext and _shield_unbox.status != Item.CURSED))
        )
        if pick is None or self.hands_welded() or (pick.object.name == 'dwarvish mattock' and not _mattock_ok):
            # (bug fix 2026-09-29) zap.c bhito(): a wand of striking at a boulder -- 'The boulder falls apart.'
            # (disc5 s76680: boxed in by 2 Sokoban boulders for ~28000 turns with no pick, then starved)
            _ok_wands = ('striking', 'digging') if _unbox_ext else ('striking',)
            wand = next((i for i in _unbox_pool if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                         i.object.name in _ok_wands and not self.inventory.is_known_empty(i) and
                         i.comment != 'EMPT'), None)
            if wand is not None:
                if _unbox_ext and not any(x is wand for x in self.inventory.items):
                    try:
                        wand = self.inventory.move_to_inventory(wand)
                        self.inventory.items.update(force=True)
                    except (AgentPanic, AssertionError):
                        wand = None
            if wand is not None:
                y, x = boulders[0]
                self.log(f'UNBOX zapping {wand.text!r} at the boulder at {(y, x)}')
                try:
                    self.zap(wand, self.calc_direction(y0, x0, y, x))
                except (AgentPanic, AssertionError) as e:
                    self.log(f'UNBOX zap failed: {e}')
                return
            # (2026-10-10) pray.c stuck_in_wall(): all 8 neighbours rock/wall or unpushable boulders is a major trouble
            # (TROUBLE_STUCK_IN_WALL) -- the god teleports us out, even on a no-teleport level. disc133 s10xxx sat 30000
            # turns boxed in on Sokoban's top level with no pick or wand of striking.
            lvl_ = self.current_level()
            walled = all(not (0 <= yy < lvl_.objects.shape[0] and 0 <= xx < lvl_.objects.shape[1]) or
                         self.glyphs[yy, xx] in G.BOULDER or
                         (not lvl_.walkable[yy, xx] and lvl_.objects[yy, xx] not in G.DOORS)
                         for yy in range(y0 - 1, y0 + 2) for xx in range(x0 - 1, x0 + 2) if (yy, xx) != (y0, x0))
            if jf_config.UNBOX_PRAY and walled and self.is_safe_to_pray(500):
                self._pray_reason = 'stuck in wall (boxed in)'
                self.log('UNBOX walled in on all 8 sides with no way to break out: praying (TROUBLE_STUCK_IN_WALL)')
                self.pray()
                return
            self.log('UNBOX no boulder moved and no usable pick')
            if jf_config.SOKO_DROP_ELIM_V12_CLEAN and self.current_level().dungeon_number == Level.SOKOBAN:
                self.search(1)
            return
        if _unbox_ext and not any(x is pick for x in self.inventory.items):
            try:
                pick = self.inventory.move_to_inventory(pick)
                self.inventory.items.update(force=True)
            except (AgentPanic, AssertionError) as e:
                self.log(f'UNBOX extract pick failed: {e}')
                return
        _took_off_sh = False
        if (_unbox_ext and pick.object.name == 'dwarvish mattock'
                and _shield_unbox is not None and _shield_unbox.is_armor() and _shield_unbox.equipped):
            try:
                self.inventory.takeoff(_shield_unbox)
                self.inventory.items.update(force=True)
                _took_off_sh = True
                pick = next((i for i in self.inventory.items if i.is_unambiguous()
                             and i.object.name == 'dwarvish mattock'), None)
                if pick is None:
                    return
            except (AgentPanic, AssertionError) as e:
                self.log(f'UNBOX shield takeoff failed: {e}')
                return
        y, x = boulders[0]
        d = self.calc_direction(y0, x0, y, x)
        self.log(f'UNBOX breaking the boulder at {(y, x)} with the {pick.object.name}')
        try:
            with self.atom_operation():
                self.step(A.Command.APPLY)
                self.type_text(self.inventory.items.get_letter(pick))
                for _ in range(4):
                    m = self.single_message or ''
                    if 'In what direction do you want to dig' in m:
                        self.direction(d)
                        break
                    if 'You are now wielding' in m or '--More--' in m or self._observation['misc'][2]:
                        self.type_text(' ')
                    else:
                        break
        except (AgentPanic, AssertionError) as e:
            self.log(f'UNBOX dig failed: {e}')
        self.inventory.items.update(force=True)
        try:
            self.wield_best_melee_weapon()
            if _took_off_sh:
                sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                           and i.is_unambiguous() and getattr(i.object, 'sub', None) == O.ARM_SHIELD), None)
                if sh is not None:
                    self.inventory.wear(sh)
        except (AgentPanic, AssertionError):
            pass

    @utils.debug_log('unseen_threat')
    @Strategy.wrap
    def unseen_threat(self):
        """(2026-10-10) UNSEEN_LOSING reaction: every other defence keys on a visible monster, so an invisible hitter got
        nothing (hunt12 s10967: 'OUTLOOK losing: unseen attacker' three turns running, 88 -> 0 HP). Engrave Elbereth;
        hit again while standing on it -> dig down / read teleportation if we can."""
        bl = self.blstats
        # (2026-10-10) an unseen wand user ('You hear a nearby zap.  The wand hits you!', disc138 s42926 died at T2168):
        # Elbereth doesn't stop wands -- step off the line of fire diagonally (a diagonal step leaves every straight line
        # through our square), at most every other turn
        m_ = self.message or ''
        if jf_config.UNSEEN_LOSING and re.search(r'(The wand hits you|missile hits you|bolt of [a-z]+ hits you|'
                                                  r'ray hits you)', m_) and \
                not any(not self.monster_tracker.peaceful_monster_mask[m[1], m[2]] for m in self.get_visible_monsters()) and \
                bl.time - getattr(self, '_unseen_dodge_t', -9) >= 2:
            lvl_ = self.current_level()
            opts = [(y, x) for y, x in self.neighbors(bl.y, bl.x, shuffle=False)
                    if y != bl.y and x != bl.x and lvl_.walkable[y, x] and not self.monster_tracker.monster_mask[y, x]
                    and lvl_.objects[y, x] not in G.DOORS and lvl_.objects[bl.y, bl.x] not in G.DOORS]
            if opts:
                yield True
                self._unseen_dodge_t = bl.time
                self.log(f'UNSEEN zapper: stepping off the line to {opts[0]}')
                try:
                    self.move(*opts[0])
                except AgentPanic:
                    pass
                return
        in_soko_zapper = (
            self.current_level().key() == (Level.SOKOBAN, 1)
            or (jf_config.SOKO_ZAPPER_AND_PINNED_V4
                and self.current_level().dungeon_number == Level.SOKOBAN
                and not self.has_reflection())
            or (jf_config.SOKO_EXHAUST_ZAPPER_AND_ELB3_V1
                and self.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM
                and not self.has_reflection())
        )
        if (jf_config.SOKO_41_COMBAT_FIX_V1 and in_soko_zapper
                and re.search(r'(The wand hits you|bolt of [a-z]+ hits you|ray hits you)', m_)
                and not self._mobile_hostile_adjacent()
                and bl.time - getattr(self, '_unseen_dodge_t', -9) >= 2):
            lvl_ = self.current_level()
            vis_h = [m for m in self.get_visible_monsters()
                     if not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            aligned = [(int(m[1]), int(m[2])) for m in vis_h
                       if max(abs(int(m[1]) - int(bl.y)), abs(int(m[2]) - int(bl.x))) >= 2
                       and (int(m[1]) == int(bl.y) or int(m[2]) == int(bl.x)
                            or abs(int(m[1]) - int(bl.y)) == abs(int(m[2]) - int(bl.x)))]
            if aligned:
                boulders_ = utils.isin(self.glyphs, G.BOULDER)
                traps_ = utils.isin(lvl_.objects, G.TRAPS)
                opts = []
                for ny, nx in self.neighbors(bl.y, bl.x, shuffle=False):
                    if (not lvl_.walkable[ny, nx] or self.monster_tracker.monster_mask[ny, nx]
                            or boulders_[ny, nx] or traps_[ny, nx]):
                        continue
                    if ny != bl.y and nx != bl.x and (
                            lvl_.objects[ny, nx] in G.DOORS or lvl_.objects[bl.y, bl.x] in G.DOORS):
                        continue
                    on_line = any(ny == my or nx == mx or abs(ny - my) == abs(nx - mx) for my, mx in aligned)
                    if not on_line:
                        adj_h = any(max(abs(ny - int(m[1])), abs(nx - int(m[2]))) <= 1 for m in vis_h)
                        opts.append((int(adj_h), ny, nx))
                if opts:
                    opts.sort()
                    _, ny, nx = opts[0]
                    yield True
                    self._unseen_dodge_t = bl.time
                    self.log(f'SOKO_41_COMBAT zapper sidestep: stepping off ray line to {(ny, nx)}')
                    try:
                        self.move(ny, nx)
                    except AgentPanic:
                        pass
                    return
        losing = jf_config.UNSEEN_LOSING and self.losing_fight()   # first: it records the unseen hit
        if not losing or self.blstats.time - getattr(self, '_unseen_hit_t', -99) > 1 or \
                self.character.prop.polymorph:
            yield False
        engr = (self.inventory.engraving_below_me or '').lower()
        unseen_impaired = False
        if jf_config.L1_COMBAT_WAND_FIX_V1:
            # engrave.c:1055-1057 & invent.c:3573: dust Elbereth while blind/hallu/stun/conf fails
            # 60%-99.6%, and blind verification defers ':' look so engr stays '' and loops under attack.
            pmask = int(getattr(bl, 'prop_mask', 0))
            unseen_impaired = bool(self.character.prop.blind or self.character.prop.hallu) or bool(
                pmask & (nh.BL_MASK_HALLU | nh.BL_MASK_CONF | nh.BL_MASK_STUN)
            )
        if (jf_config.SOKO_41_COMBAT_FIX_V1
                and (jf_config.P35_WAVE_A_V1 or self.current_level().key() == (Level.SOKOBAN, 1))
                and self.character.prop.blind and self._elbereth_wand() is None):
            # Blind dust Elbereth fails >90% and never verifies via ':', causing lethal engrave loops.
            unseen_impaired = True
        if engr != 'elbereth' and not unseen_impaired and not self.elbereth_blocked() and self.can_engrave():
            yield True
            self.log(f'UNSEEN threat at {bl.hitpoints}/{bl.max_hitpoints}: engraving Elbereth')
            self.engrave('Elbereth')
            return
        # already on Elbereth (or can't write) and still hit: leave
        if self._instant_escape_ok() and (not jf_config.P35_WAVE_A_V1 or (
                bl.carrying_capacity < 4 and not self.current_level().shop[bl.y, bl.x])):
            gl = self.global_logic
            dig = next(iter(gl._known(nh.WAND_CLASS, ('digging',), wand=True, top=True)), None) \
                if self._dig_down_possible() else None
            tele = next(iter(gl._known(nh.SCROLL_CLASS, ('teleportation',), top=True)), None) \
                if self._teleport_possible() else None
            twand = (
                next(iter(gl._known(nh.WAND_CLASS, ('teleportation',), wand=True, top=True)), None)
                if (jf_config.P35_WAVE_A_V1 and self._teleport_possible()) else None
            )
            if dig is not None or tele is not None or twand is not None:
                yield True
                self.log(f'UNSEEN threat at {bl.hitpoints}/{bl.max_hitpoints}: escaping with '
                         f'{(dig or tele or twand).text!r}')
                if dig is not None:
                    self.zap(dig, '>')
                elif tele is not None:
                    if jf_config.P35_WAVE_A_V1:
                        self.teleport_escape(tele, scroll=True)
                    else:
                        with self.atom_operation():
                            self.step(A.Command.READ)
                            self.type_text(self.inventory.items.get_letter(tele))
                else:
                    self.teleport_escape(twand)
                return
        yield False

    def finish_unplanned_scroll_read(self):
        """Settle follow-ups without inventing an unbound recharge target.

        NetHack3.6.7 read.c:1514-1546 consumes charging before getobj.
        ESC completes the spent scroll; ENHANCE is not a completion key.
        Planned charging continues to use its separate bound executor.
        """
        self.answer_cloud_prompt()
        if 'What do you want to charge?' in (self.single_message or ''):
            self.log('READ unplanned charging: cancelling unbound target prompt')
            self.step(A.Command.ESC)

    def answer_cloud_prompt(self):
        """(2026-10-10) read.c stinking cloud: 'Where do you want to center the cloud?' (getpos). Unanswered, the cursor
        stays on us and the gas hits us (hunt14 s10987, at 2 HP on a working Elbereth). Put it on a hostile 2-5 squares
        away (distu < 32 and in view), else ESC (the scroll is used up, nothing happens)."""
        if 'center the cloud' not in (self.message or '') + (self.single_message or ''):
            return
        bl = self.blstats
        cands = [m for m in self.get_visible_monsters()
                 if 2 <= max(abs(m[1] - bl.y), abs(m[2] - bl.x)) and (m[1] - bl.y) ** 2 + (m[2] - bl.x) ** 2 < 32
                 and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
        if not cands:
            self.log('CLOUD: no target 2-5 squares away, cancelling')
            self.step(A.Command.ESC)
            return
        _, my, mx, mon, _ = cands[0]
        keys = []
        # Public coordinates can be NumPy scalars; boolean subtraction is
        # undefined for numpy.bool_. Keep cursor arithmetic in Python ints.
        dy, dx = int(my) - int(bl.y), int(mx) - int(bl.x)
        while dy or dx:
            sy, sx = (dy > 0) - (dy < 0), (dx > 0) - (dx < 0)
            keys.append({(-1, 0): 'k', (1, 0): 'j', (0, -1): 'h', (0, 1): 'l', (-1, -1): 'y', (-1, 1): 'u',
                         (1, -1): 'b', (1, 1): 'n'}[(sy, sx)])
            dy -= sy
            dx -= sx
        self.log(f'CLOUD: centering on the {mon.mname} at {(int(my), int(mx))}')
        for k in keys:
            self.type_text(k)
        self.type_text('.')

    @utils.debug_log('soko_exit_break')
    @Strategy.wrap
    def soko_exit_break(self, stair_target=None):
        """(2026-10-10) SOKO_EXIT_BREAK: leaving a dropped Sokoban level, the way back to its '>' is sealed by boulders
        (hunt4 s10923: 'return to main dungeon' stuck 30000 turns on Sokoban level 1 with a pick-axe and a wand of
        striking in the pack; UNBOX only acts when boxed into one square). After 300 turns with the stairs unreachable,
        plan a path through boulders, walk to the first one and break it (dig.c / zap.c fracture_rock, Luck -1)."""
        # Reuse this bounded executor for a directly blocked ordinary staircase.
        # Never use that shortcut on Sokoban: its solver/recovery owns the boulders.
        label = 'DIVE stair' if stair_target is not None else 'SOKO exit'
        level = self.current_level()
        targeted = stair_target is not None
        if self.character.prop.polymorph or self.hands_welded():
            yield False
        if targeted:
            if level.dungeon_number == Level.SOKOBAN or not utils.adjacent(
                    (self.blstats.y, self.blstats.x), stair_target) or self.glyphs[stair_target] not in G.BOULDER:
                yield False
            stairs = np.zeros(level.objects.shape, dtype=bool)
            stairs[stair_target] = True
        else:
            if not jf_config.SOKO_EXIT_BREAK or level.dungeon_number != Level.SOKOBAN or not self.global_logic.dive.diving:
                yield False
            stairs = utils.isin(level.objects, G.STAIR_DOWN)
            if not stairs.any():
                yield False
            dis = self.bfs()
            if (dis[stairs] != -1).any():
                self._soko_exit_since = None
                yield False
            since = getattr(self, '_soko_exit_since', None)
            if since is None or since[0] != level.key():
                self._soko_exit_since = (level.key(), self.blstats.time)
                yield False
            if self.blstats.time - since[1] < 300:
                yield False
        pick = next((i for i in self.inventory.items if i.is_unambiguous() and i.status != Item.CURSED and
                     i.object.name == 'pick-axe'), None)
        if pick is None and jf_config.SOKO_STALL_FEYE_FIX_V1:
            shield = self.inventory.items.off_hand
            if shield is None or shield.status != Item.CURSED:
                pick = next((i for i in self.inventory.items if i.is_unambiguous() and i.status != Item.CURSED and
                             i.object.name == 'dwarvish mattock'), None)
        wand = next((i for i in self.inventory.items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                     i.object.name == 'striking' and not self.inventory.is_known_empty(i) and
                     i.comment != 'EMPT'), None)
        if pick is None and wand is None:
            yield False
        boulders = utils.isin(self.glyphs, G.BOULDER)
        w = self._bfs_walkable | boulders
        wd = self._bfs_walkable_diagonally & ~boulders
        y0, x0 = self.blstats.y, self.blstats.x
        dis2 = utils.bfs(y0, x0, walkable=w, walkable_diagonally=wd, can_squeeze=False)
        sy, sx = np.nonzero(stairs & (dis2 != -1))
        if len(sy) == 0:
            yield False
        i = int(np.argmin(dis2[sy, sx]))
        ty, tx = int(sy[i]), int(sx[i])
        # walk the path back from the stairs; the boulder nearest to us on it is the one to break
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in self.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1 and (ny == cy or nx == cx or not boulders[ny, nx])), None)
            if nxt is None:
                yield False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if boulders[py, px]), None)
        if first is None or first == 0:
            yield False
        yield True
        stand, (by, bx) = path[first - 1], path[first]
        if stand != (y0, x0):
            self.log(f'{label}: walking to {stand} to break the boulder at {(by, bx)} on the way to {(ty, tx)}')
            self.go_to(*stand)
            return
        d = self.calc_direction(y0, x0, by, bx)
        if not targeted:
            self._soko_exit_since = (level.key(), self.blstats.time - 250)   # retry after 50 turns
        if pick is not None:
            from .meal_equipment import identity
            primary = self.inventory.items.main_hand
            expected_primary = identity(primary) if primary is not None else None
            took_off_shield = False
            shield = self.inventory.items.off_hand
            if (jf_config.SOKO_STALL_FEYE_FIX_V1 and pick.object.name == 'dwarvish mattock'
                    and shield is not None and shield.is_armor() and shield.equipped):
                try:
                    self.inventory.takeoff(shield)
                    self.inventory.items.update(force=True)
                    took_off_shield = True
                    pick = next((i for i in self.inventory.items if i.is_unambiguous()
                                 and i.object.name == 'dwarvish mattock'), None)
                    if pick is None:
                        return
                except (AgentPanic, AssertionError) as e:
                    self.log(f'{label}: shield takeoff failed for mattock: {e}')
                    return
            self.log(f'{label}: breaking the boulder at {(by, bx)} with {pick.text!r}')
            try:
                with self.atom_operation():
                    self.step(A.Command.APPLY)
                    self.type_text(self.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = self.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            self.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or self._observation['misc'][2]:
                            self.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                self.log(f'{label}: dig failed: {e}')
            self.inventory.items.update(force=True)
            try:
                if expected_primary is not None:
                    matches = [i for i in self.inventory.items if identity(i) == expected_primary]
                    if len(matches) == 1:
                        self.inventory.wield(matches[0])
                        self.inventory.items.update(force=True)
                        current = self.inventory.items.main_hand
                        restored = current is not None and identity(current) == expected_primary
                        self.log(f'{label}: primary restoration verified={restored}')
                    else:
                        self.log(f'{label}: primary restoration unresolved: identity matches={len(matches)}')
                else:
                    self.wield_best_melee_weapon()
                if took_off_shield:
                    if jf_config.SOKO_BUGFIX_QUARTET_V1:
                        sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                                   and i.is_unambiguous() and getattr(i.object, 'sub', None) == O.ARM_SHIELD), None)
                    else:
                        sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                                   and i.is_unambiguous() and i.object.is_shield()), None)
                    if sh is not None:
                        self.inventory.wear(sh)
            except (AgentPanic, AssertionError) as error:
                self.log(f'{label}: primary restoration interrupted: {error}')
        else:
            self.log(f'{label}: zapping {wand.text!r} at the boulder at {(by, bx)}')
            try:
                self.zap(wand, d)
            except (AgentPanic, AssertionError) as e:
                self.log(f'{label}: zap failed: {e}')

    def _soko_break_boulder_toward_stairs(self, level, targets):
        """SOKO_DROP_ELIM_V8: During SOKO_41_HOLE_RESCUE_V1 fetch_44/return_41, break a single boulder
        blocking the shortest path to Sokoban stairs instead of aborting rescue with a pick-axe in hand."""
        if (not targets or level.dungeon_number != Level.SOKOBAN
                or self.character.prop.polymorph or self.hands_welded()
                or self.blstats.hunger_state >= Hunger.FAINTING):
            return False
        self.inventory.items.update(force=True)
        pool = list(flatten_items(self.inventory.items))
        pick = next((i for i in pool if i.is_unambiguous() and i.status != Item.CURSED
                     and i.object.name == 'pick-axe'), None)
        shield = self.inventory.items.off_hand
        if pick is None and (shield is None or shield.status != Item.CURSED):
            pick = next((i for i in pool if i.is_unambiguous() and i.status != Item.CURSED
                         and i.object.name == 'dwarvish mattock'), None)
        wand = None
        if pick is None:
            wand = next((i for i in pool if i.category == nh.WAND_CLASS and i.is_unambiguous()
                         and i.object.name in ('striking', 'digging')
                         and not self.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
        if pick is None and wand is None:
            return False
        boulders = (
            (utils.isin(self.glyphs, G.BOULDER) | utils.isin(level.objects, G.BOULDER))
            if jf_config.SOKO_DROP_ELIM_V12_CLEAN
            else utils.isin(self.glyphs, G.BOULDER)
        )
        w = self._bfs_walkable | boulders
        wd = self._bfs_walkable_diagonally & ~boulders
        y0, x0 = int(self.blstats.y), int(self.blstats.x)
        dis2 = utils.bfs(y0, x0, walkable=w, walkable_diagonally=wd, can_squeeze=False)
        reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            return False
        ty, tx = min(reach2, key=lambda q: int(dis2[q]))
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in self.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1 and (ny == cy or nx == cx or not boulders[ny, nx])), None)
            if nxt is None:
                return False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if boulders[py, px]), None)
        if first is None or first == 0:
            return False
        stand, (by, bx) = path[first - 1], path[first]
        if stand != (y0, x0):
            if int(self.bfs()[stand]) < 0:
                return False
            self.log(f'SOKO_DROP_ELIM_V8 stair-path: walking to {stand} to break boulder at {(by, bx)} toward {(ty, tx)}')
            try:
                self.go_to(*stand)
            except (AgentPanic, AssertionError):
                return False
            return True
        d = self.calc_direction(y0, x0, by, bx)
        if pick is not None:
            if not any(x is pick for x in self.inventory.items):
                try:
                    pick = self.inventory.move_to_inventory(pick)
                    self.inventory.items.update(force=True)
                except (AgentPanic, AssertionError):
                    return False
            from .meal_equipment import identity
            primary = self.inventory.items.main_hand
            expected_primary = identity(primary) if primary is not None else None
            took_off_shield = False
            shield = self.inventory.items.off_hand
            if pick.object.name == 'dwarvish mattock' and shield is not None and shield.is_armor() and shield.equipped:
                try:
                    self.inventory.takeoff(shield)
                    self.inventory.items.update(force=True)
                    took_off_shield = True
                    pick = next((i for i in self.inventory.items if i.is_unambiguous()
                                 and i.object.name == 'dwarvish mattock'), None)
                    if pick is None:
                        return False
                except (AgentPanic, AssertionError):
                    return False
            self.log(f'SOKO_DROP_ELIM_V8 stair-path: breaking boulder at {(by, bx)} with {pick.text!r}')
            try:
                with self.atom_operation():
                    self.step(A.Command.APPLY)
                    self.type_text(self.inventory.items.get_letter(pick))
                    for _ in range(4):
                        m = self.single_message or ''
                        if 'In what direction do you want to dig' in m:
                            self.direction(d)
                            break
                        if 'You are now wielding' in m or '--More--' in m or self._observation['misc'][2]:
                            self.type_text(' ')
                        else:
                            break
            except (AgentPanic, AssertionError) as e:
                self.log(f'SOKO_DROP_ELIM_V8 stair-path dig failed: {e}')
            self.inventory.items.update(force=True)
            try:
                if expected_primary is not None:
                    matches = [i for i in self.inventory.items if identity(i) == expected_primary]
                    if len(matches) == 1:
                        self.inventory.wield(matches[0])
                        self.inventory.items.update(force=True)
                else:
                    self.wield_best_melee_weapon()
                if took_off_shield:
                    sh = next((i for i in self.inventory.items if i.is_armor() and not i.equipped
                               and i.is_unambiguous() and getattr(i.object, 'sub', None) == O.ARM_SHIELD), None)
                    if sh is not None:
                        self.inventory.wear(sh)
            except (AgentPanic, AssertionError):
                pass
            return True
        if not any(x is wand for x in self.inventory.items):
            try:
                wand = self.inventory.move_to_inventory(wand)
                self.inventory.items.update(force=True)
            except (AgentPanic, AssertionError):
                return False
        self.log(f'SOKO_DROP_ELIM_V8 stair-path: zapping {wand.text!r} at boulder {(by, bx)}')
        try:
            self.zap(wand, d)
        except (AgentPanic, AssertionError):
            return False
        return True

    def _soko_clear_monster_toward_stairs(self, level, targets):
        """SOKO_DROP_ELIM_V8: During SOKO_41_HOLE_RESCUE_V1 fetch_44/return_41, clear a monster
        blocking the shortest corridor path to Sokoban stairs instead of aborting rescue."""
        if (not targets or level.dungeon_number != Level.SOKOBAN
                or self.character.prop.polymorph or self.blstats.hitpoints * 2 < self.blstats.max_hitpoints):
            return False
        mons = self.monster_tracker.monster_mask & ~self.monster_tracker.peaceful_monster_mask
        if not mons.any():
            return False
        w = self._bfs_walkable | mons
        wd = self._bfs_walkable_diagonally | mons
        y0, x0 = int(self.blstats.y), int(self.blstats.x)
        dis2 = utils.bfs(y0, x0, walkable=w, walkable_diagonally=wd, can_squeeze=False)
        reach2 = [q for q in targets if dis2[q] != -1]
        if not reach2:
            return False
        ty, tx = min(reach2, key=lambda q: int(dis2[q]))
        path = [(ty, tx)]
        cy, cx = ty, tx
        while dis2[cy, cx] > 0:
            nxt = next(((ny, nx) for ny, nx in self.neighbors(cy, cx, shuffle=False)
                        if dis2[ny, nx] == dis2[cy, cx] - 1), None)
            if nxt is None:
                return False
            path.append(nxt)
            cy, cx = nxt
        path = path[::-1]
        first = next((k for k, (py, px) in enumerate(path) if mons[py, px]), None)
        if first is None or first == 0:
            return False
        stand, (my, mx) = path[first - 1], path[first]
        if stand != (y0, x0):
            if int(self.bfs()[stand]) < 0:
                return False
            self.log(f'SOKO_DROP_ELIM_V8 stair-path: walking to {stand} to clear monster at {(my, mx)} toward {(ty, tx)}')
            try:
                self.go_to(*stand)
            except (AgentPanic, AssertionError):
                return False
            return True
        if self._is_floating_eye_at(my, mx):
            return False
        self.log(f'SOKO_DROP_ELIM_V8 stair-path: attacking corridor blocker at {(my, mx)}')
        try:
            self.melee_attack(my, mx)
        except (AgentPanic, AssertionError):
            return False
        return True

    def _fight2_perform_action(self, best_action, wait_counter):
        if best_action[0] == 'move':
            _, dy, dx = best_action
            target_y, target_x = self.blstats.y + dy, self.blstats.x + dx
            with self.env.debug_tiles([[self.blstats.y, self.blstats.x],
                                       [target_y, target_x]], color=(0, 255, 0), is_path=True):
                wait_counter = 5
                self.move(target_y, target_x)
                return wait_counter
        elif best_action[0] == 'melee':
            _, dy, dx = best_action
            target_y = self.blstats.y + dy
            target_x = self.blstats.x + dx
            if self.wield_best_melee_weapon():
                return wait_counter
            with self.env.debug_tiles([[self.blstats.y, self.blstats.x],
                                       [target_y, target_x]], color=(255, 0, 255), is_path=True):
                self.melee_attack(target_y, target_x)
                wait_counter = 0
                return wait_counter

        elif best_action[0] == 'kick':
            _, dy, dx = best_action
            self.kick(self.blstats.y + dy, self.blstats.x + dx)
            wait_counter = 0
            return wait_counter

        elif best_action[0] == 'ranged':
            _, dy, dx = best_action
            target_y = self.blstats.y + dy
            target_x = self.blstats.x + dx
            launcher, ammo = self.inventory.get_best_ranged_set()
            assert ammo is not None
            if launcher is not None and not launcher.equipped:
                if self.inventory.wield(launcher):
                    return wait_counter
            with self.env.debug_tiles([[target_y, target_x]], (0, 0, 255, 255), mode='frame'):
                dir = self.calc_direction(self.blstats.y, self.blstats.x, target_y, target_x,
                                          allow_nonunit_distance=True)
                reserve_shot = (launcher is None and self.current_level().dungeon_number == Level.SOKOBAN
                                and ammo in self.inventory.items and not getattr(self, '_soko_prize_logged', False)
                                and self.blstats.hitpoints >= 0.5 * self.blstats.max_hitpoints
                                and sum(i.count for i in self.inventory.items if i.is_thrown_projectile())
                                <= (max(jf_config.SOKO_AMMO_RESERVE, 12) if jf_config.SOKO_AMMO_HOARD_V2 else jf_config.SOKO_AMMO_RESERVE))
                reserve_letter = self.inventory.items.get_letter(ammo) if reserve_shot else None
                reserve_text = ammo.text
                range_bounds = self.character.get_range_bounds(launcher, ammo)
                fired = self.fire(ammo, dir)
                assert fired, (ammo, dir)
                if range_bounds != (7, 7):
                    self.log(f'PROJECTILE range {range_bounds}: {reserve_text!r}; '
                             f'observed {self.message[:180]!r}')
                if reserve_shot:
                    observed = {chr(int(l)): bytes(t).split(b'\0')[0].decode(errors='replace')
                                for l, t in zip(self.last_observation['inv_letters'], self.last_observation['inv_strs'])
                                if l}
                    self.log(f'SOKO ammo reserve shot {reserve_letter}: {reserve_text!r} -> '
                             f'{observed.get(reserve_letter)!r}; observed {self.message[:180]!r}')
                return wait_counter

        elif best_action[0] == 'elbereth':
            assert self.inventory.engraving_below_me.lower() != 'elbereth'
            self.engrave("Elbereth")
            return wait_counter
        elif best_action[0] == 'bait':
            # (bundle 6) BAIT_WAIT: let the monster at distance 2 step up to us (fight_heur.bait_action)
            self.search()
            return wait_counter
        elif best_action[0] == 'wait':
            assert self.inventory.engraving_below_me.lower() == 'elbereth'
            self.stats_logger.log_event('wait_in_fight')
            self.search()
            return wait_counter
        elif best_action[0] == 'zap':
            if len(best_action) == 5:
                _, dy, dx, wand, targeted_monsters = best_action
            else:
                _, dy, dx, = best_action
                for item in self.inventory.items:
                    if item.is_offensive_usable_wand() and not self.inventory.is_known_empty(item):
                        wand = item
                        break
                else:
                    assert 0
                targeted_monsters = []
            dir = self.calc_direction(self.blstats.y, self.blstats.x, self.blstats.y + dy, self.blstats.x + dx,
                                      allow_nonunit_distance=True)

            # Publicly identified species only: postmortem charge-use audit, no action changes.
            targets = sorted((int(my), int(mx), mon[3].mname,
                              int(mon[3].mresists) if hasattr(mon[3], 'mresists') else None)
                             for my, mx, mon in targeted_monsters)
            self.log(f'WAND combat chosen {wand.text!r} dir={dir} targets={targets}')
            with self.env.debug_tiles([[my, mx] for my, mx, _ in targeted_monsters],
                                      (255, 0, 255, 255), mode='frame'):
                self.zap(wand, dir)
            return wait_counter

        elif best_action[0] == 'pickup':
            if len(best_action) == 2:
                _, items_to_pickup = best_action
            else:
                items_to_pickup = combat.fight_heur.decide_what_to_pickup(self)
            self.inventory.pickup(items_to_pickup)
            return wait_counter
        elif best_action[0] == 'go_to':
            _, target_y, target_x = best_action
            self.go_to(target_y, target_x, stop_one_before=True, max_steps=1,
                       debug_tiles_args=dict(color=(255, 0, 0), is_path=True))
            return wait_counter
        elif best_action[0] == 'quaff':
            pot = best_action[1]
            if pot in self.inventory.items:
                self.log(f'TACTICAL_ENGINE_V2 quaff {getattr(pot, "text", "")!r} '
                         f'at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
                self.inventory.quaff(pot)
            return wait_counter
        elif best_action[0] == 'read':
            scr = best_action[1]
            if scr in self.inventory.items:
                self.log(f'NHSIM read {getattr(scr, "text", "")!r} '
                         f'at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
                self.inventory.read(scr)
            return wait_counter
        elif best_action[0] == 'stairs':
            direction = best_action[1]
            self.log(f'TACTICAL_ENGINE_V2 stairs escape {"<" if direction == "up" else ">"} '
                     f'at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
            self.step(A.MiscDirection.UP if direction == 'up' else A.MiscDirection.DOWN)
            self._te2_stair_cd_until = int(self.blstats.time) + 30
            return 0
        elif best_action[0] == 'pray':
            self.log(f'LIGHTSPEED_SOLO emergency pray at hp={int(self.blstats.hitpoints)}/{int(self.blstats.max_hitpoints)}')
            self.pray()
            return 0
        raise NotImplementedError(best_action)

    @utils.debug_log('engulfed_fight')
    @Strategy.wrap
    def engulfed_fight(self):
        if not utils.any_in(self.glyphs, G.SWALLOW):
            yield False
        yield True
        if jf_config.ENGULF_WIELD:
            # a dig-diver is swallowed with the pick-axe in hand (base-jf25 s13: 'You begin bashing monsters
            # with your pick-axe' inside a fire vortex, dead 2 turns later): every blow from inside hits, so
            # one turn to take up the real weapon pays for itself
            best = self.inventory.get_best_melee_weapon()
            main = self.inventory.items.main_hand
            if best is not None and main is not best and (main is None or main.status != Item.CURSED):
                self.log(f'ENGULFED: wielding {best.text!r} instead of {main.text if main else None!r}')
                self.inventory.wield(best)
        while True:
            mask = utils.isin(self.glyphs, G.SWALLOW)
            if not mask.any():
                break
            bl = self.blstats
            if jf_config.ENGULF_PRAY and (bl.hitpoints < bl.max_hitpoints / 7 or bl.hitpoints < 6) and \
                    self.is_safe_to_pray():
                # (2026-09-30) pray.c: HP < 1/7 max (or < 6) is major trouble, fixed by prayer even while engulfed --
                # dev79 s83029 hit the ochre jelly from inside at 12/86 HP and its acid splash killed us
                self.log(f'ENGULFED at {bl.hitpoints}/{bl.max_hitpoints} HP: praying instead of attacking')
                self.pray()
                continue
            assert self.melee_attack(*list(zip(*mask.nonzero()))[0])

    _NUT_FINISH = re.compile(r"You finish eating (?:the |a |an )?(.+?)[.!]")

    def _nutrition_rate(self):
        """eat.c gethungry(): nutrition used per turn with what we wear (averaged over odd/even turns and moves%20)."""
        worn = {i.objs[0].name for i in self.inventory.items if i.equipped and i.objs and len(i.objs) == 1}
        rings = sum(1 for i in self.inventory.items if i.equipped and i.category == nh.RING_CLASS)
        amulet = any(i.equipped and i.category == nh.AMULET_CLASS for i in self.inventory.items)
        rate = 0.0 if 'slow digestion' in worn else 1.0
        if 'regeneration' in worn:
            rate += 0.5
        if self.blstats.carrying_capacity >= 2:      # Stressed or worse (near_capacity() > SLT_ENCUMBER)
            rate += 0.5
        if 'hunger' in worn:
            rate += 0.5
        if 'conflict' in worn:
            rate += 0.5
        return rate + rings / 20.0 + (1.0 / 20.0 if amulet else 0.0)

    def _food_nutrition(self, what):
        what = what.strip()
        partly = what.startswith('partly eaten ')
        what = what.replace('partly eaten ', '')
        val = None
        if what.endswith(' corpse'):
            mname = what[:-len(' corpse')]
            try:
                val = MON.permonst(MON.from_name(mname)).cnutrit
            except Exception:
                val = None
        else:
            try:
                val = O.from_name(what, nh.FOOD_CLASS).nutrition
            except Exception:
                val = None
            if (jf_config.FOOD_NUTRITION_ACCOUNTING_V1 and what == 'cram ration'
                    and getattr(getattr(self, 'character', None), 'race', None) == Character.DWARF):
                val = 700
        if val is None:
            return None
        return val / 2 if partly else val

    def _nutrition_update(self):
        """(ours) JF_NUTRITION: estimate u.uhunger from the source's rules (eat.c): start 900, gethungry() per turn,
        meals add their nutrition, a hunger prayer resets to 900 (pray.c fix_worst_trouble), and every hunger
        status change re-anchors to newuhs()'s exact threshold (Satiated >1000, Not hungry >150, Hungry >50,
        Weak >0). NUT lines log each anchor's error so the estimate is checked in every game."""
        if not hasattr(self, 'blstats'):
            return
        t = int(self.blstats.time)
        hs = min(int(self.blstats.hunger_state), 4)    # 5 fainted / 6 starved count as Fainting
        st = self.__dict__.get('_nut')
        if st is None:
            st = self._nut = {'est': 900.0, 't': t, 'hs': hs, 'eating_since': None}
        if t > st['t']:
            st['est'] -= (t - st['t']) * self._nutrition_rate()
            st['t'] = t
        msg = self.message or ''
        acc_v1 = jf_config.FOOD_NUTRITION_ACCOUNTING_V1
        meal = getattr(self, '_nutrition_food_transaction', None)
        if meal is not None and 'Blecch!  Rotten' in msg:
            meal['rotten'] = True
        if acc_v1 and 'Blecch!  Rotten' in msg:
            st['rotten_meal_t'] = t
        if 'tastes' in msg or 'You resume your meal' in msg or 'This food really hits the spot' in msg:
            if st['eating_since'] is None:
                st['eating_since'] = t
        for m in self._NUT_FINISH.finditer(msg):
            what = m.group(1)
            v = self._food_nutrition(what)
            if meal is not None and meal['credited']:
                continue
            if acc_v1 and meal is None:
                # Fix atom_operation / post-eat() double-crediting: when eat() returns while
                # self.message still holds the exact same finish line, meal is already None
                # and the old code credited +200/+800 a second time (s975200037, s979000020).
                last_cf = st.get('last_credited_finish')
                if last_cf is not None and last_cf[1] == what and last_cf[2] == msg and t - last_cf[0] <= 20:
                    continue
            if v is not None:
                rotten_resumed = (
                    acc_v1 and 'You resume your meal' in msg
                    and st.get('rotten_meal_t') is not None
                    and 0 <= t - st['rotten_meal_t'] <= 60
                )
                if meal is not None and meal['full'] and meal['rotten']:
                    # eat.c:1668-1688 quarters a rotten corpse's oeaten;
                    # eat.c:2674-2684 halves ordinary rotten food. Only a full
                    # meal with a public rotten receipt has a known starting value.
                    v = v / 2 if meal['noncorpse'] else int(v) // 4
                    self.log(f'NUT observed rotten full meal: credit={v:g}')
                elif rotten_resumed:
                    is_corp = what.strip().endswith(' corpse')
                    v = int(v) // 4 if is_corp else v / 2
                    st['rotten_meal_t'] = None
                    self.log(f'NUT observed rotten resumed meal: credit={v:g}')
                st['est'] += v
                if meal is not None:
                    meal['credited'] = True
                if acc_v1:
                    st['last_credited_finish'] = (t, what, msg)
                    if not rotten_resumed and 'Blecch!  Rotten' not in msg:
                        st['rotten_meal_t'] = None
            st['eating_since'] = None
        if acc_v1:
            # Tins, potions, and vomiting (NetHack 3.6.7 eat.c / potion.c)
            if ('It contains spinach.' in msg and 'You stop opening' not in msg
                    and st.get('last_tin_msg') != (t, msg)):
                st['est'] += 600.0
                st['last_tin_msg'] = (t, msg)
                st['grace_until'] = max(st.get('grace_until', -1), t + 15)
            elif ('You consume ' in msg and 'It contains spinach.' not in msg
                    and st.get('last_tin_msg') != (t, msg)):
                st['est'] += 100.0
                st['last_tin_msg'] = (t, msg)
                st['grace_until'] = max(st.get('grace_until', -1), t + 15)
            if st.get('last_pot_msg') != (t, msg):
                if 'This tastes like fruit juice.' in msg or 'That was a refreshing drink.' in msg:
                    st['est'] += 50.0
                    st['last_pot_msg'] = (t, msg)
                    st['grace_until'] = max(st.get('grace_until', -1), t + 15)
                elif 'Ooph!  This tastes like liquid fire!' in msg or 'This tastes like booze.' in msg:
                    st['est'] += 40.0
                    st['last_pot_msg'] = (t, msg)
                    st['grace_until'] = max(st.get('grace_until', -1), t + 15)
            if 'You vomit' in msg and st.get('last_vomit_msg') != (t, msg):
                st['est'] -= 20.0
                st['last_vomit_msg'] = (t, msg)
        if 'You stop eating' in msg:
            st['eating_since'] = None      # partial meal: the next status change re-anchors
        if 'stomach feels content' in msg:
            st['est'] = 900.0
            self.log('NUT prayer fixed hunger: est = 900')
        # eat.c newuhs(): Satiated >1000, Not hungry 151..1000, Hungry 51..150, Weak 1..50, Fainting <= 0. The shown
        # status is a range; a drop from burning (not eating) is exact at the boundary. While eating (and until the
        # status line catches up after a meal or a prayer) the shown status lags, so only raise the estimate then.
        lo = {0: 1001, 1: 151, 2: 51, 3: 1, 4: -10 ** 6}[hs]
        hi = {0: 10 ** 6, 1: 1000, 2: 150, 3: 50, 4: 0}[hs]
        if 'You finish eating' in msg or 'stomach feels content' in msg:
            st['grace_until'] = t + 15
        in_grace = st['eating_since'] is not None or t <= st.get('grace_until', -1)
        if acc_v1 and not in_grace:
            # Message-level exact anchors: blstats.hunger_state can lag 1 turn behind the message
            if 'You are beginning to feel hungry.' in msg and st.get('last_msg_anchor') != (t, 2):
                st['est'] = min(st['est'], 150.0)
                st['last_msg_anchor'] = (t, 2)
            elif 'You are beginning to feel weak.' in msg and st.get('last_msg_anchor') != (t, 3):
                st['est'] = min(st['est'], 50.0)
                st['last_msg_anchor'] = (t, 3)
            elif 'You faint from lack of food.' in msg and st.get('last_msg_anchor') != (t, 4):
                st['est'] = min(st['est'], 0.0)
                st['last_msg_anchor'] = (t, 4)
        if hs != st['hs']:
            old = st['hs']
            if hs > old and not in_grace:   # hungrier by burning: exactly at the new state's top
                self.log(f'NUT anchor {old}->{hs}: est {st["est"]:.0f} vs {hi} (err {st["est"] - hi:+.0f})')
                if acc_v1 and hs == 4:
                    # On Weak->Fainting the hero faints ~10t immediately, so est is already < 0;
                    # never clamp upward to 0.0.
                    st['est'] = min(st['est'], 0.0)
                else:
                    st['est'] = float(hi)
            st['hs'] = hs
        if st['est'] < lo:
            st['est'] = float(lo)
        elif st['est'] > hi and not in_grace:
            st['est'] = float(hi)

    def nutrition(self):
        """(ours) the JF_NUTRITION estimate of u.uhunger (None when the tracker is off)."""
        st = self.__dict__.get('_nut')
        return None if st is None else st['est']

    @Strategy.wrap
    def eat_staple_from_ground(self, *, _floor_index=None):
        """Use a known owned staple already underfoot during calm hungry travel."""
        if _floor_index is None and not legacy_allowed(self,'eat_staple_from_ground'):
            yield False
        from .item.hunger import STAPLES
        bl = self.blstats
        if bl.hunger_state not in (Hunger.HUNGRY, Hunger.WEAK, Hunger.FAINTING) or \
                bl.hitpoints != bl.max_hitpoints or bl.prop_mask or bl.carrying_capacity >= 4 or \
                any(self._observation['misc']) or self.character.prop.polymorph or \
                self.hostile_near(6) or bl.time < getattr(self, '_eat_blocked_until', -1):
            yield False
        # Preserve normal carried-meal and last-cure handling. No route search,
        # inventory transfer or sale: eat.c:3088-3104,3142-3169 handles floor food.
        if _floor_index is None and any(not i.is_corpse() for i in self.edible_carried_food()):
            yield False
        food = next((i for index,i in enumerate(self.inventory.items_below_me or [])
                     if (_floor_index is None or index==_floor_index) and i.category == nh.FOOD_CLASS and i.is_unambiguous() and
                     not i.is_corpse() and not i.is_glob() and i.object.name in STAPLES and
                     i.shop_status == Item.NOT_SHOP and i.status != Item.CURSED), None)
        if food is None:
            yield False
        yield True
        self.log(f'FOOD underfoot staple handoff: {food.text!r}')
        self.inventory.eat(food)

    def corpse_appetite(self):
        """(ours) JF_EAT_SATIATED: eat floor corpses Satiated too (eat.c: no choking unless the meal starts Satiated
        and nutrition reaches 2000; the 'Continue eating?' at 1500 is answered no). A corpse bite is <= ~40
        nutrition, so the stop always comes in time. Otherwise the old rule: not while Satiated."""
        if getattr(self, '_env_eat_satiated', False):
            est = self.nutrition()
            # with the tracker: never start a corpse at >= 1450 (the game's own stop comes at 1500, choking at 2000)
            return est is None or est < 1450 or self.blstats.hunger_state >= Hunger.NOT_HUNGRY
        return self.blstats.hunger_state >= Hunger.NOT_HUNGRY

    def _is_corpse_editable(self, monster_id, age_turn):
        permonst = MON.permonst(monster_id)

        # hypothesis: starving (Weak or worse) with HP to spare, poison (-1d4 Str, -1d15 HP) or acid
        # (-1d15 HP) beats fainting next to a monster -- two XL11 dives died that way in the Mines
        starving = jf_config.STARVING_EATS and self.blstats.hunger_state >= Hunger.WEAK and \
            self.blstats.hitpoints > 40 and (jf_config.LATE_FIXES or self.global_logic.dive.diving)

        # POISON_EATS: kobolds are ~15% of the grind's corpse nutrition that nobody eats (a pet won't touch them
        # either); eat.c: 4 times in 5 -1d4 Str (18/xx points: barely matters) and -1d15 HP -- fine at high HP
        poison_ok = jf_config.POISON_EATS and not self.global_logic.dive.diving and \
            self.blstats.hitpoints >= max(jf_config.POISON_EATS_MIN_HP, 0.6 * self.blstats.max_hitpoints) and \
            getattr(permonst, 'cnutrit', 0) >= 50

        # (2026-10-10) POISON_RES_SEEK: poison killed several disc133 games (poisoned arrows, spikes, stings: instadeath
        # 1/30, Str loss). eat.c givit: corpses that convey poison resistance (mconveys MR_POISON 0x20: killer bee,
        # soldier ant, scorpion, centipede...) give it ~20-30% per corpse. Until resistant, eat them at decent HP (cost:
        # 1d4 Str 4 times in 5 and 1d15 HP); once resistant, poisonous corpses are harmless.
        poison_res = 'poison resistance' in getattr(self, '_intrinsics_logged', set())
        if jf_config.POISON_RES_SEEK and permonst.mflags1 & MON.M1_POIS != 0 and (
                poison_res or (getattr(permonst, 'mconveys', 0) & 0x20 and
                               self.blstats.hitpoints >= max(25, 0.6 * self.blstats.max_hitpoints))):
            poison_ok = True
        if self.character.race != Character.ORC and permonst.mflags1 & MON.M1_POIS != 0 and not starving and \
                not poison_ok:
            return False

        # TODO: read intrinsics
        if permonst.mflags1 & MON.M1_ACID != 0 and not starving:
            return False

        if permonst.mflags2 & MON.M2_WERE != 0:
            return False

        # polymorph
        if monster_id in [MON.id_from_name(name) for name in ['chameleon', 'doppelganger', 'sandestin']]:
            return False

        # remove random intrinsic
        if monster_id in [MON.id_from_name(name) for name in ['disenchanter']]:
            return False

        # hallucination
        if monster_id in [MON.id_from_name(name) for name in ['abbot', 'violet fungus', 'yellow mold']]:
            return False

        # stun
        if monster_id in [MON.id_from_name(name) for name in ['bat', 'giant bat']]:
            return False

        # aggravate monster
        if monster_id in [MON.id_from_name(name) for name in ['dog', 'little dog', 'large dog',
                                                              'kitten', 'housecat', 'large cat']]:
            return False

        # teleportitis
        # if ord(permonst.mlet) in [MON.S_LEPRECHAUN, MON.S_NYMPH]:
        #     return False

        # petrification
        if ord(permonst.mlet) == MON.S_COCKATRICE or monster_id == MON.id_from_name('Medusa'):
            return False

        # temporary prevents movement
        if ord(permonst.mlet) == MON.S_MIMIC:
            return False

        # cannibalism
        race_flag = {
            Character.HUMAN: MON.M2_HUMAN,
            Character.DWARF: MON.M2_DWARF,
            Character.ELF: MON.M2_ELF,
            Character.GNOME: MON.M2_GNOME,
            Character.ORC: 0,
        }[self.character.race]
        if self.character.role == Character.CAVEMAN:
            race_flag = 0
        if permonst.mflags2 & race_flag:
            return False

        # a lycanthrope eating its own were family is a cannibal too (eat.c maybe_cannibal: were_beastie(pm)
        # == u.ulycn): Luck -2..-5 and permanent aggravate monster. Public s13 ate three jackal corpses right
        # after a werejackal bite and its next prayer failed ('Thou art arrogant'), so did jf25 s10's
        if jf_config.LYCAN_FIXES and permonst.mname in self.character.were_family():
            return False

        # corpse aging: eat.c taints at rotted = age / (10 + rn2(20)) > 5 (a cursed corpse gets +2) and
        # "rotten" (vomiting, passing out) from rotted > 3 -- 30 turns keeps clear of both
        if self.blstats.time - age_turn >= jf_config.CORPSE_MAX_AGE and \
                monster_id not in [MON.id_from_name('lizard'), MON.id_from_name('lichen')]:
            return False

        return True

    RESERVE_CORPSE_IDS = frozenset(MON.id_from_name(n) for n in ('lichen', 'lizard'))

    def carried_reserve_corpses(self):
        return sum(item.count for item in flatten_items(self.inventory.items)
                   if item.is_corpse() and item.monster_id in self.RESERVE_CORPSE_IDS)

    def reserve_corpse(self, monster_id):
        """LICHEN_RESERVE enables storing lichen without a count cap; capacity still governs.
        Keep a lichen/lizard corpse (they never rot) instead of eating it off the floor while
        not Weak. Eaten at once it only lengthens whatever cycle we are in; carried, eat_from_inventory spends it
        when Weak before a safe prayer gap -- the starved cycles (31% of the base grinds' prayer cycles turned
        Weak 800-899 turns after the last prayer, 26% fainted, and all 9 fainting deaths came in cycles that
        had eaten 0-100 nutrition). We ate ~9 lichen corpses per grind (~1800 nutrition)."""
        # (2026-10-09, doctrine audit gap 2) always carry one lizard corpse -- the stoning cure (eat.c fix_petrification),
        # in the dive too (15 of 396 recent deaths were petrifications)
        if jf_config.KEEP_LIZARD and monster_id == MON.from_name('lizard') - nh.GLYPH_MON_OFF and \
                not any(i.is_corpse() and i.monster_id == monster_id for i in flatten_items(self.inventory.items)):
            return True
        if not (jf_config.LICHEN_RESERVE and monster_id in self.RESERVE_CORPSE_IDS and
                self.blstats.hunger_state < Hunger.WEAK and not self.global_logic.dive.diving and
                (monster_id == MON.id_from_name('lichen') or
                 self.carried_reserve_corpses() < jf_config.LICHEN_RESERVE)):
            return False
        # only if the item priority can keep it (it keeps items in order within character.carrying_capacity):
        # a heavy pack left a jf14 lichen corpse neither picked up nor eaten while we walked over it for 400 turns
        try:
            if monster_id == MON.id_from_name('lichen') and self.global_logic.milestone <= Milestone.SOLVE_SOKOBAN:
                # The early pack allocator puts lichen ahead of droppable loot.
                # Do not eat it merely because that loot currently fills the pack.
                lichen_density = MON.permonst(monster_id + nh.GLYPH_MON_OFF).cnutrit / max(
                    MON.permonst(monster_id + nh.GLYPH_MON_OFF).cwt, 1)
                density = self.global_logic.item_priority.early_food_density
                weight = sum(item.weight() for item in flatten_items(self.inventory.items)
                             if not self.inventory._droppable(item) or item.equipped or
                             density(item) is not None and density(item) >= lichen_density)
                return weight + MON.permonst(monster_id + nh.GLYPH_MON_OFF).cwt <= self.character.carrying_capacity
            weight = sum(item.weight() for item in flatten_items(self.inventory.items))
        except Exception:
            return False
        return weight + 2 * MON.permonst(monster_id + nh.GLYPH_MON_OFF).cwt <= self.character.carrying_capacity

    _GIANTS = ('giant', 'stone giant', 'hill giant', 'fire giant', 'frost giant', 'storm giant', 'ettin', 'titan',
               'minotaur')

    def power_corpse_ids(self):
        """(2026-10-09, character_improvement.md #3) POWER_CORPSES: corpses worth a detour whatever the hunger (eat.c
        cpostfx): wraith (+1 XL, 0 nutrition: never chokes), floating eye until telepathic, giants (+Str, gain
        strength) while Str < 18/100 and not Satiated. Only with nothing hostile in view and HP >= 50%."""
        bl = self.blstats
        if not jf_config.POWER_CORPSES or self.get_visible_monsters() or bl.hitpoints < 0.5 * bl.max_hitpoints or \
                self.character.prop.hallu or self.character.prop.polymorph:
            return frozenset()
        ids = {MON.id_from_name('wraith')}
        if not getattr(self.character, 'telepathic', False):
            ids.add(MON.id_from_name('floating eye'))
        str_max = bl.strength >= 18 and bl.strength_percentage >= 100 or bl.strength > 18
        if not str_max and bl.hunger_state >= Hunger.NOT_HUNGRY:
            ids.update(MON.id_from_name(n) for n in self._GIANTS if n != 'minotaur')
        if (jf_config.EAT_POISON_RES_POWER_V1
                and 'poison resistance' not in getattr(self, '_intrinsics_logged', set())
                and bl.hunger_state >= Hunger.NOT_HUNGRY
                and bl.hitpoints >= max(30, 0.65 * bl.max_hitpoints)):
            pois_ids = getattr(self, '_poison_res_corpse_ids', None)
            if pois_ids is None:
                pois_ids = frozenset(
                    mid for mid in range(nh.NUMMONS)
                    if (getattr(MON.permonst(mid + nh.GLYPH_MON_OFF), 'mconveys', 0) & 0x20)
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags1 & MON.M1_ACID)
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags2 & (MON.M2_WERE | MON.M2_DWARF))
                    and ord(MON.permonst(mid + nh.GLYPH_MON_OFF).mlet) not in (MON.S_COCKATRICE, MON.S_MIMIC)
                )
                self._poison_res_corpse_ids = pois_ids
            ids.update(pois_ids)
        if (jf_config.EAT_FIRE_RES_POWER_V1
                and 'fire resistance' not in getattr(self, '_intrinsics_logged', set())
                and not (
                    ('fire resistance' in self.character.known_passive_intrinsics())
                    if (jf_config.P35_WAVE_A_V1 and callable(getattr(self.character, 'known_passive_intrinsics', None)))
                    else getattr(self.character.prop, 'observed_passive_intrinsics', {}).get('fire resistance')
                )
                and bl.hunger_state >= Hunger.NOT_HUNGRY
                and bl.hitpoints >= 0.5 * bl.max_hitpoints):
            fire_ids = getattr(self, '_fire_res_corpse_ids', None)
            if fire_ids is None:
                fire_ids = frozenset(
                    mid for mid in range(nh.NUMMONS)
                    if (getattr(MON.permonst(mid + nh.GLYPH_MON_OFF), 'mconveys', 0) & 0x01)
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags1 & (MON.M1_ACID | MON.M1_POIS))
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags2 & (MON.M2_WERE | MON.M2_DWARF | MON.M2_HUMAN | MON.M2_UNDEAD))
                    and ord(MON.permonst(mid + nh.GLYPH_MON_OFF).mlet) not in (MON.S_COCKATRICE, MON.S_MIMIC)
                )
                self._fire_res_corpse_ids = fire_ids
            ids.update(fire_ids)
        return frozenset(ids)

    def zero_risk_intrinsic_corpse_ids(self):
        """Zero-risk (non-poisonous, non-acidic, non-undead, non-cannibal) MR_POISON/MR_FIRE corpses
        eaten ONLY at max_dist <= 1 while not Satiated and calm (0 detour churn, 0 HP/Str/choke risk)."""
        bl = self.blstats
        if (not jf_config.ZERO_RISK_INTRINSICS_V1
                or self.get_visible_monsters()
                or bl.hunger_state < Hunger.NOT_HUNGRY
                or bl.hitpoints < 0.6 * bl.max_hitpoints
                or self.character.prop.hallu
                or self.character.prop.polymorph):
            return frozenset()
        ids = set()
        logged = getattr(self, '_intrinsics_logged', set())
        if 'poison resistance' not in logged:
            safe_pois = getattr(self, '_zero_risk_poison_corpse_ids', None)
            if safe_pois is None:
                safe_pois = frozenset(
                    mid for mid in range(nh.NUMMONS)
                    if (getattr(MON.permonst(mid + nh.GLYPH_MON_OFF), 'mconveys', 0) & 0x20)
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags1 & (MON.M1_ACID | MON.M1_POIS))
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags2 & (MON.M2_WERE | MON.M2_DWARF | MON.M2_HUMAN | MON.M2_UNDEAD))
                    and ord(MON.permonst(mid + nh.GLYPH_MON_OFF).mlet) not in (MON.S_COCKATRICE, MON.S_MIMIC)
                )
                self._zero_risk_poison_corpse_ids = safe_pois
            ids.update(safe_pois)
        if ('fire resistance' not in logged
                and not (
                    ('fire resistance' in self.character.known_passive_intrinsics())
                    if (jf_config.P35_WAVE_A_V1 and callable(getattr(self.character, 'known_passive_intrinsics', None)))
                    else getattr(self.character.prop, 'observed_passive_intrinsics', {}).get('fire resistance')
                )):
            safe_fire = getattr(self, '_zero_risk_fire_corpse_ids', None)
            if safe_fire is None:
                safe_fire = frozenset(
                    mid for mid in range(nh.NUMMONS)
                    if (getattr(MON.permonst(mid + nh.GLYPH_MON_OFF), 'mconveys', 0) & 0x01)
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags1 & (MON.M1_ACID | MON.M1_POIS))
                    and not (MON.permonst(mid + nh.GLYPH_MON_OFF).mflags2 & (MON.M2_WERE | MON.M2_DWARF | MON.M2_HUMAN | MON.M2_UNDEAD))
                    and ord(MON.permonst(mid + nh.GLYPH_MON_OFF).mlet) not in (MON.S_COCKATRICE, MON.S_MIMIC)
                )
                self._zero_risk_fire_corpse_ids = safe_fire
            ids.update(safe_fire)
        return frozenset(ids)

    @utils.debug_log('eat_corpses_from_ground')
    @Strategy.wrap
    def eat_corpses_from_ground(self, only_below_me=True, max_dist=None, max_age=None, only_ids=None, *, _target=None):
        if _target is None and not legacy_allowed(self,'eat_corpses_from_ground'):
            yield False
        if self._defer_soko_corpse():
            yield False
        # max_dist / max_age (CLAIM_CORPSES): only fresh corpses a few steps away
        if self.blstats.time < getattr(self, '_eat_blocked_until', -1):
            yield False
        if (jf_config.PRE_SOKO_SURVIVAL_V1 and only_ids is None and _target is None
                and self.blstats.hunger_state <= Hunger.NOT_HUNGRY):
            mons = self.get_visible_monsters()
            if mons:
                y0, x0 = int(self.blstats.y), int(self.blstats.x)
                near2 = any(max(abs(int(m[1]) - y0), abs(int(m[2]) - x0)) <= 2 for m in mons)
                low_hp = self.blstats.hitpoints < 0.65 * max(1, self.blstats.max_hitpoints)
                if near2 or low_hp:
                    yield False
        yielded = False
        level = self.current_level()
        to_eat = []  # (y, x, monster_id)
        trace = getattr(self, '_env_eat_trace', False)
        if trace:
            self.__dict__.setdefault('_eat_calls', []).append((self.blstats.time, only_below_me))
            near = []
            for (cy, cx), mp in level.corpses_to_eat.items():
                if max(abs(cy - self.blstats.y), abs(cx - self.blstats.x)) <= 3:
                    for mid, age in mp.items():
                        why = []
                        if level.shop[cy, cx]: why.append('shop')
                        if self.reserve_corpse(mid): why.append('reserve')
                        if not self._is_corpse_editable(mid, age): why.append('rules/age')
                        if only_below_me and (cy, cx) != (self.blstats.y, self.blstats.x): why.append('not below')
                        if max_dist is not None and max(abs(cy - self.blstats.y), abs(cx - self.blstats.x)) > max_dist:
                            why.append('max_dist')
                        if max_age is not None and self.blstats.time - age > max_age: why.append('max_age')
                        near.append(f'{MON.permonst(mid + nh.GLYPH_MON_OFF).mname}@{int(cy)},{int(cx)} age{self.blstats.time - age}'
                                    f'{"[" + ",".join(why) + "]" if why else "[ok]"}')
            if near:
                self.log(f'EATTRACE call below={only_below_me} max_dist={max_dist} max_age={max_age} '
                         f'hunger={self.blstats.hunger_state} me=({self.blstats.y},{self.blstats.x}) near={near}')

        if only_below_me:
            y, x = self.blstats.y, self.blstats.x
            if (y, x) not in level.corpses_to_eat:
                yield False
            corpse_mapping = level.corpses_to_eat[y, x]
            for monster_id, corpse_age in corpse_mapping.items():
                if level.shop[y, x]:
                    continue
                if self.reserve_corpse(monster_id):
                    continue
                if self._is_corpse_editable(monster_id, corpse_age):
                    to_eat.append((y, x, monster_id))

        else:
            for (y, x), corpse_mapping in level.corpses_to_eat.items():
                if max_dist is not None and max(abs(y - self.blstats.y), abs(x - self.blstats.x)) > max_dist:
                    continue
                for monster_id, corpse_age in corpse_mapping.items():
                    if level.shop[y, x]:
                        continue
                    if max_age is not None and self.blstats.time - corpse_age > max_age:
                        continue
                    if self.reserve_corpse(monster_id):
                        continue
                    if self._is_corpse_editable(monster_id, corpse_age):
                        to_eat.append((y, x, monster_id))

        if only_ids is not None:
            ids = only_ids() if callable(only_ids) else only_ids   # evaluated now (the strategy list is built once)
            to_eat = [e for e in to_eat if e[2] in ids]
        if _target is not None:
            key,y,x,species,born = _target
            to_eat = [e for e in to_eat if tuple(level.key())==tuple(key) and e==(y,x,species)
                      and level.corpses_to_eat.get((y,x),{}).get(species)==born]
        if not to_eat:
            yield False

        dis = self.bfs()
        # (ours) JF_EAT_OLDEST: after a pack kill the nearest-first order let the rest pass CORPSE_MAX_AGE while we ate
        # the first (a hill orc takes ~18 turns, eat.c reqtime 3 + cwt/64): 69% of the real, near, allowed corpses
        # that aged out did so while we ate another. Among corpses within 8 steps, eat the oldest first
        oldest = os.environ.get("JF_EAT_OLDEST") == "1"
        age_of = lambda e: level.corpses_to_eat.get((e[0], e[1]), {}).get(e[2], self.blstats.time)
        order = (lambda e: (dis[e[0], e[1]] > 8, age_of(e), dis[e[0], e[1]])) if oldest else (lambda e: dis[e[0], e[1]])
        cand = to_eat
        to_eat = sorted(filter(lambda e: dis[e[0], e[1]] != -1 and (max_dist is None or dis[e[0], e[1]] <= max_dist),
                               to_eat), key=order)
        if trace:
            self.log(f'EATTRACE pick max_dist={max_dist}: cand={[(int(y), int(x), int(dis[y, x])) for y, x, _ in cand]} '
                     f'-> {[(int(y), int(x)) for y, x, _ in to_eat[:3]]}')
        if not to_eat:
            yield False

        target_y, target_x, monster_id = to_eat[0]

        if (target_y, target_x) != (self.blstats.y, self.blstats.x):
            if not yielded:
                yielded = True
                yield True
            try:
                self.go_to(target_y, target_x, debug_tiles_args=dict(color=(255, 255, 0), is_path=True))
            except AgentPanic as e:
                if trace:
                    self.log(f'EATTRACE go_to ({target_y},{target_x}) interrupted: {str(e)[:80]}')
                raise

        if self._defer_soko_corpse():
            return
        if jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1:
            from .combat.nhsim.macro_supervisor import nhsim_safe_eat
            if not nhsim_safe_eat(self, is_corpse=True):
                if not yielded:
                    yield False
                return
        # TODO: checking level.corpses_to_eat again (moving to non-existing corpses often)
        if (target_y, target_x) in level.corpses_to_eat and monster_id in level.corpses_to_eat[target_y, target_x]:
            corpse_age = level.corpses_to_eat[target_y, target_x][monster_id]
            if _target is not None and (tuple(self.current_level().key())!=tuple(_target[0]) or corpse_age!=_target[4]):
                return  # Route/observation changed the selected public corpse binding.
            if level.shop[target_y, target_x]:
                del level.corpses_to_eat[target_y, target_x]
                return
            if trace:
                self.log(f'EATTRACE at ({target_y},{target_x}) age {self.blstats.time - corpse_age}: below='
                         f'{[(i.text[:30], i.count) for i in self.inventory.items_below_me if i.is_corpse()]}')
            for item in self.inventory.items_below_me:
                # a stack of same-kind corpses has one merged (averaged) age we can't know: 'There are 2
                # raven corpses here; eat one?' -> 'Ulch - that meat was tainted!', dead at Dlvl 22
                # EAT_STACKS (B1): our record is the FIRST kill's turn (later kills on the square aren't recorded) and
                # invent.c merged() averages ages by quantity, so the stack is never older than the record
                if item.is_corpse() and item.monster_id == monster_id and \
                        (item.count == 1 or jf_config.EAT_STACKS):
                    if self._is_corpse_editable(monster_id, corpse_age):
                        if not yielded:
                            yielded = True
                            yield True
                        try:
                            self.inventory.eat(item)
                        except (AgentPanic, AssertionError) as e:
                            # (2026-10-10) a stale corpse record (pet ate it, it was picked up...) was retried forever:
                            # disc132 s10. had 529 'no such food ... lichen corpse' panics. Forget it and move on
                            if 'no such food' not in str(e) and 'nested containers' not in str(e):
                                raise
                            level.corpses_to_eat.get((target_y, target_x), {}).pop(monster_id, None)
                            self.log(f'EAT: corpse record at {(target_y, target_x)} was stale, dropped')
                            # eat() leaves the game's 'What do you want to eat? [..]' prompt open (hunt1: the next
                            # keys went into it, 'You don't have that object.')
                            for _ in range(3):
                                if 'want to eat' in (self.single_message or '') + (self.message or ''):
                                    self.step(A.Command.ESC)
                                else:
                                    break
                            self.inventory.get_items_below_me()   # eat() cleared the below-me state: look again
                            return
                        finally:
                            if jf_config.SOKO_BUGFIX_QUARTET_V1:
                                m_eat = (self.message or '').lower()
                                if 'tainted' in m_eat:
                                    level.corpses_to_eat.get((target_y, target_x), {}).pop(monster_id, None)
                                    self.log(f'EAT: purged tainted corpse id={monster_id} at {(target_y, target_x)}')
                        return

            if not yielded:
                del level.corpses_to_eat[target_y, target_x][monster_id]

        if not yielded:
            yield False

    def should_cast_heal(self):
        # TODO: consider casting for other classes
        if self.character.role != self.character.HEALER:
            return False
        if 'healing' not in self.character.known_spells:
            return False
        if self.blstats.hunger_state >= Hunger.FAINTING:
            return False
        if self._last_turn - self.last_cast_fail_turn['healing'] < 2:
            return False
        if self.character.spell_fail_chance['healing'] > 0.2:
            return False
        hp_ratio = self.blstats.hitpoints / self.blstats.max_hitpoints
        low_hp = hp_ratio < 0.5 or (self.blstats.hitpoints < 10 and self.blstats.max_hitpoints > 10)
        return self.blstats.energy >= 5 and low_hp

    def should_cast_extra_heal(self):
        if 'extra healing' not in self.character.known_spells:
            return False
        if self.blstats.hunger_state >= Hunger.FAINTING:
            return False
        if self._last_turn - self.last_cast_fail_turn['extra healing'] < 2:
            return False
        if self.character.spell_fail_chance['extra healing'] > 0.15:
            return False
        hp_ratio = self.blstats.hitpoints / self.blstats.max_hitpoints
        low_hp = hp_ratio < 0.5 and (self.blstats.max_hitpoints - self.blstats.hitpoints > 25)
        return self.blstats.energy >= 15 and low_hp

    @utils.debug_log('emergency_strategy')
    @Strategy.wrap
    def emergency_strategy(self):

        # if self.should_cast_extra_heal():
        #     yield True
        #     self.cast('extra healing', direction=(0, 0))
        #     return

        # if self.should_cast_heal():
        #     yield True
        #     self.cast('healing', direction=(0, 0))
        #     return

        # hypothesis (astra guard.py stop list): stoning, sliming, strangling and food poisoning /
        # terminal illness kill within a few turns; prayer fixes all of them, so a riskier-than-usual
        # prayer beats certain death. Stoning: a carried lizard corpse cures it without prayer.
        deadly = int(self.last_observation['blstats'][nh.NLE_BL_CONDITION]) & (
            nh.BL_MASK_STONE | nh.BL_MASK_SLIME | nh.BL_MASK_STRNGL | nh.BL_MASK_FOODPOIS | nh.BL_MASK_TERMILL)
        # Only fires when death is otherwise certain within a few turns, so it can never lower a
        # max-progress score: on in every configuration (the elite's early game is untouched).
        if deadly:
            if deadly & nh.BL_MASK_STONE:
                lizards = [item for item in flatten_items(self.inventory.items) if item.is_corpse() and
                           item.monster_id == MON.from_name('lizard') - nh.GLYPH_MON_OFF]
                if lizards:
                    yield True
                    self.log('EMERGENCY stoning: eating a lizard corpse')
                    self.inventory.eat(lizards[0])
                    return
            if deadly & nh.BL_MASK_STRNGL and jf_config.STRANGLE_REMOVE:
                # (2026-10-09) disc35 s10360: wear_unknown_amulet's PUTON -> 'It constricts your throat!' and this
                # emergency prayed at gap 345 ('Tyr is displeased', strangled) before the amulet came off. do_wear.c:
                # a non-cursed amulet comes straight off with R; only a cursed one needs the prayer.
                amu = next((i for i in self.inventory.items if i.category == nh.AMULET_CLASS and i.equipped), None)
                tried = self.__dict__.setdefault('_strangle_remove_tried', set())
                # (2026-10-09, early_deaths.md B') one try only: 'You can't. It is cursed.' and the next turns went to more
                # remove attempts instead of the prayer (s10426) -- 6 turns to live
                if amu is not None and amu.status != Item.CURSED and not getattr(self, '_strangle_cursed', False) and \
                        not tried:
                    yield True
                    tried.add(self.blstats.time)
                    letter = self.inventory.items.get_letter(amu)

                    def gen():
                        if 'What do you want to remove?' in self.single_message:
                            yield letter

                    with self.atom_operation():
                        self.step(A.Command.REMOVE, gen())
                    self.log(f'EMERGENCY strangulation: removing {amu.text!r} -> {(self.message or "")[:80]!r}')
                    if 'cursed' in (self.message or ''):
                        self._strangle_cursed = True
                    self.inventory.items.update(force=True)
                    return
            # Stoning can finish before any 100-turn retry floor. Preserve the
            # existing last-chance response even after a recent rescue prayer;
            # pray.c:191,1819-1824 admits major trouble at cooldown <=200.
            if self.current_level().dungeon_number != 1 and self.is_safe_to_pray(
                    0 if deadly & nh.BL_MASK_STONE else 100, certain_death=True):
                yield True
                self.log(f'EMERGENCY deadly status {deadly:#x}: praying')
                self.pray()
                return

        # a were form's HP is only a buffer: at 0 we rehumanize with the HP we had before (polyself.c), so
        # low form HP is no reason to spend healing, a prayer or the last resort (jf16 s11 and jf25 s9 prayed
        # at 1/11 and 2/13 in rat form: the prayer fixed only the rat's HP, reset the prayer timeout without
        # fixing hunger, and both starved before the next safe prayer; jf25 s10 zapped its wands and drank
        # a full healing as a 6-HP jackal)
        poly_buffer = jf_config.LYCAN_FIXES and self.character.poly_hp_is_buffer()

        healing = self._critical_healing_potion()
        if healing is not None:
            yield True
            self.inventory.quaff(healing)
            return

        if self.blstats.hunger_state >= Hunger.FAINTING:
            items = [item for item in flatten_items(self.inventory.items) if item.is_unambiguous() and
                     item.category == nh.POTION_CLASS and item.object.name == 'fruit juice' and
                     item.shop_status != Item.UNPAID]
            if items:
                yield True
                pot = items[0]
                if jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or (jf_config.PF_PURE_RESCUE_V1 and self.prayer_failed):
                    from .curse_unlock import ensure_in_main_inventory
                    pot = ensure_in_main_inventory(self, pot) or pot
                self.inventory.quaff(pot)
                return

        # LOWHP_EXACT: only where pray.c sees TROUBLE_HIT -- the DT6A 'HP < 12' rule prayed at 10/49 HP (no HP
        # trouble: base2-jf26 s8 got its lycanthropy cured, stayed at 10 HP with the timeout reset, and died)
        if jf_config.EARLY_FIXES or jf_config.EXACT_PRAYER or jf_config.LOWHP_EXACT:
            low_hp = self._critically_low_hp()
        else:
            # DT6A's absolute 'HP < 12' never at full HP or polymorphed: turned into a wererat (8 max HP), an
            # XL6 prayed at 8/8 -- no trouble per pray.c, 538 turns after its last prayer: failed, god angry
            low_hp = (self.blstats.hitpoints < 1 / (5 if self.blstats.experience_level < 6 else 6)
                      * self.blstats.max_hitpoints or
                      (self.blstats.hitpoints < (12 if self.character.role != Character.MONK or
                                                 self._monk_meat_meals == 0 else 8) and
                       self.blstats.hitpoints < self.blstats.max_hitpoints and
                       not self.character.prop.polymorph))
        if poly_buffer:
            low_hp = False
        # (bug fix 2026-09-29) polymorphed and unhurt: pray.c counts u.mh <= 5 as trouble even at full HP, but the prayer only
        # 'heals' the form and resets the timeout -- disc6 s78435/s78512 prayed at 3/3 as wererats (gaps 736, 501); the next
        # hunger prayer then failed and they starved
        if self.character.prop.polymorph and self.blstats.hitpoints >= self.blstats.max_hitpoints:
            low_hp = False
        # (bug fix 2026-09-29) ESCAPE_BEFORE_RISKY_PRAYER: a prayer < 1000 turns after the last fails ~1 in 8 (rnz(350) >
        # gap + 200); a known teleport/dig-down escape is near-certain -- disc8 s82227 prayed at 4/110 HP (gap 529) with a
        # teleport scroll, the prayer failed and the elf-lord killed it. With a hostile adjacent, let the last resort go first.
        if low_hp and jf_config.ESCAPE_BEFORE_RISKY_PRAYER and self.last_prayer_turn is not None and \
                self.blstats.hitpoints <= max(5, self.blstats.max_hitpoints // 10) and \
                self.blstats.time - self.last_prayer_turn < 1000 and self._instant_escape_ok() and \
                (not jf_config.P35_WAVE_A_V1 or (self.blstats.carrying_capacity < 4 and self.blstats.time - getattr(self, '_lr_teleport_turn', -99) > 2)) and \
                any(utils.adjacent((m[1], m[2]), (self.blstats.y, self.blstats.x)) for m in self.get_visible_monsters()):
            self.log(f'EMERGENCY escape before a risky prayer (gap {self.blstats.time - self.last_prayer_turn})')
            low_hp = False
        # Seven full-HP stocked-food hunger prayers in disc194 failed: five
        # bypassed food at gaps >=1500, two excluded nonrotting lichens. A
        # known ready meal should precede a hunger-only prayer, independently
        # of that guessed safe gap. Deadly conditions above and HP rescue keep
        # priority. Execute here so another prayer branch cannot bypass eating.
        if not low_hp and _initial_food_refill_due(self):
            self.log('HUNGER initial refill: retaining ready food for the next prayer gap')
            self._pray_reason = 'initial low-reserve food bridge'
            yield True
            self.pray()
            return
        meal = _before_hunger_prayer_meal(self) if not low_hp else None
        if meal is not None:
            yield True
            meal = _before_hunger_prayer_meal(self)
            if meal is None:
                return
            self.log(f'HUNGER meal before prayer: {meal.text!r}')
            self.inventory.eat(meal)
            return
        if (
                (low_hp and (not jf_config.P35_WAVE_A_V1 or not self.prayer_failed) and self.is_safe_to_pray(500))
                or self.fainting_prayer_due()
                or self.threat_prayer_due()
                or (not self.prayer_failed and self.blstats.hunger_state >= Hunger.WEAK and
                    self.is_safe_to_pray(self._hunger_prayer_gap()) and not self._eat_before_praying())
        ):
            yield True
            self.pray()
            return

        if ((jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 or (jf_config.PF_PURE_RESCUE_V1 and self.prayer_failed))
                and not low_hp
                and not self.character.prop.polymorph
                and self.blstats.hunger_state >= Hunger.WEAK
                and not self.edible_carried_food()
                and (
                    self.prayer_failed
                    or (jf_config.PF_RESCUE_AND_TAINT_SHIELD_V1 and self.blstats.hunger_state >= Hunger.FAINTING and not self.is_safe_to_pray(900))
                )):
            from .curse_unlock import ensure_in_main_inventory
            all_pack = list(flatten_items(self.inventory.items))
            juice = next((
                i for i in all_pack
                if i.category == nh.POTION_CLASS and i.is_unambiguous()
                and i.object.name == 'fruit juice' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
            ), None)
            if juice is not None:
                yield True
                juice = ensure_in_main_inventory(self, juice)
                if juice is not None:
                    self.log(f'PF_RESCUE quaffing {juice.text!r} after failed/unavailable hunger prayer')
                    self.inventory.quaff(juice)
                return
            lv_now = self.current_level()
            here_obj = lv_now.objects[int(self.blstats.y), int(self.blstats.x)]
            booze_safe = (
                not self.hostile_near(4)
                and here_obj not in (G.STAIR_UP | G.STAIR_DOWN)
                and here_obj not in (SS.S_pool, SS.S_water, SS.S_lava)
            )
            booze = next((
                i for i in all_pack
                if booze_safe and i.category == nh.POTION_CLASS and i.is_unambiguous()
                and i.object.name == 'booze' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
            ), None)
            if booze is not None:
                yield True
                booze = ensure_in_main_inventory(self, booze)
                if booze is not None:
                    self.log(f'PF_RESCUE quaffing {booze.text!r} in calm room after failed/unavailable hunger prayer')
                    self.inventory.quaff(booze)
                return
            exhausted_horns = getattr(self, '_food_horn_exhausted', set())
            horn = next((
                i for i in all_pack
                if not self.hostile_near(3) and not self.hands_welded()
                and self.blstats.time > getattr(self, '_pf_horn_cooldown_until', -1)
                and i.category == nh.TOOL_CLASS and i.is_unambiguous()
                and i.object.name == 'horn of plenty' and i.status != Item.CURSED
                and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
                and not self.inventory.is_known_empty(i)
                and tuple(sorted(map(int, i.glyphs))) not in exhausted_horns
            ), None)
            if horn is not None:
                yield True
                horn = ensure_in_main_inventory(self, horn)
                if horn is not None and any(x is horn for x in self.inventory.items):
                    h_let = self.inventory.items.get_letter(horn)
                    h_key = tuple(sorted(map(int, horn.glyphs)))
                    self._pf_horn_cooldown_until = int(self.blstats.time) + 5
                    with self.atom_operation():
                        self.step(A.Command.APPLY)
                        if 'What do you want to use or apply?' in ((self.single_message or '') + ' ' + (self.message or '')):
                            self.type_text(h_let)
                        else:
                            self.step(A.Command.ESC)
                    if 'Nothing happens' in (self.message or ''):
                        self._food_horn_exhausted = set(exhausted_horns) | {h_key}
                    self.inventory.items.update(force=True)
                    self.log(f'PF_RESCUE applied {horn.text!r} -> {(self.message or "")[:60]!r}')
                return

        if jf_config.WELD_PRAY and self._weld_prayer_due():
            yield True
            self._pray_reason = 'welded hands'
            self.pray()
            return

        # Last resort (LAST_RESORT): about to die, no safe prayer, a hostile adjacent. The game is
        # usually lost here, so gambles have positive value for a max-progress score: stairs (down
        # also banks depth), unknown wands at the attacker, unknown potions, unknown scrolls.
        # Overtaxed or worse: NetHack refuses zapping, reading and quaffing without using a turn, and the last
        # resort looped on it (330 turn-inactivity asserts in one jf24 game)
        if self._critically_low_hp() and getattr(self, '_lr_gate_logged', -1) != self.blstats.time:
            # (diagnostic) why the last resort does or doesn't fire: b22_0 had 17 deaths at critical HP with an
            # identified escape item and no LAST RESORT line
            self._lr_gate_logged = self.blstats.time
            try:
                adj = [m[3].mname for m in self.get_visible_monsters()
                       if utils.adjacent((m[1], m[2]), (self.blstats.y, self.blstats.x))]
                self.log(f'LR gate hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} cap={self.blstats.carrying_capacity} '
                         f'poly_buffer={poly_buffer} adj={adj} escape={self._instant_escape_ok()} '
                         f'engr={(self.inventory.engraving_below_me or "")[:10]!r} can_engrave={self.can_engrave()} '
                         f'safe500={self.is_safe_to_pray(500)} lpt={self.last_prayer_turn} '
                         f'luck_until={getattr(self, "_luck_penalty_until", -1)} hold={self.prayer_hold_until} '
                         f'failed={self.prayer_failed}')
            except Exception as e:  # noqa: BLE001
                self.log(f'LR gate log failed: {type(e).__name__}: {e}')
        # EARLY_ESCAPE (B2: 3 deaths with a known teleport scroll, 5 with a wand of digging in disc16-17): a fast hitter
        # kills from well above the critical-HP gate (disc17 s10278: a leocrotta, 76/113 -> dead in ~2 turns). With a
        # known instant escape and the adjacent monsters' expected damage (escalation.their_dpt: mhitu.c to-hit x
        # attacks x speed) able to kill within EARLY_ESCAPE_TTD turns, leave now: dig down, else teleport.
        # (2026-10-10, David: 'did you even fix the item stuff?') ESCDIAG: why a known escape isn't used -- every turn with
        # HP < 60%, a hostile adjacent and a known digging wand / teleport scroll or wand, log each gate's value
        if getattr(self, '_env_escdiag', False) and self.blstats.hitpoints * 10 < self.blstats.max_hitpoints * 6:
            try:
                _y, _x = self.blstats.y, self.blstats.x
                _adj = [m for m in self.get_visible_monsters() if utils.adjacent((m[1], m[2]), (_y, _x))]
                _esc = [i.object.name + ('/w' if i.category == nh.WAND_CLASS else '/s') for i in self.inventory.items
                        if i.is_unambiguous() and i.category in (nh.WAND_CLASS, nh.SCROLL_CLASS) and
                        i.object.name in ('digging', 'teleportation') and
                        not (i.category == nh.WAND_CLASS and (self.inventory.is_known_empty(i) or i.comment == 'EMPT'))]
                if _adj and _esc and getattr(self, '_escdiag_t', -1) != self.blstats.time:
                    self._escdiag_t = self.blstats.time
                    import escalation as _esc_mod
                    _dpt = sum(_esc_mod.their_dpt(m[3].mname, self.blstats.armor_class) for m in _adj)
                    try:
                        _lose = self.losing_fight()
                    except Exception:  # noqa: BLE001
                        _lose = None
                    self.log(f'ESCDIAG hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} esc={_esc} '
                             f'adj={[m[3].mname for m in _adj]} dpt={_dpt:.1f} crit={self._critically_low_hp()} '
                             f'cap={self.blstats.carrying_capacity} poly={poly_buffer} '
                             f'hp<75={self.blstats.hitpoints * 4 < self.blstats.max_hitpoints * 3} losing={_lose} '
                             f'ttd_ok={self.blstats.hitpoints < jf_config.EARLY_ESCAPE_TTD * _dpt} '
                             f'shop={bool(self.current_level().shop[_y, _x])} inst_ok={self._instant_escape_ok()} '
                             f'dig_ok={self._dig_down_possible()} tele_ok={self._teleport_possible()} '
                             f'lvl={self.current_level().key()} since_last={self.blstats.time - getattr(self, "_early_escape_turn", -99)}')
            except Exception as _e:  # noqa: BLE001
                self.log(f'ESCDIAG failed: {type(_e).__name__}: {_e}')
        from .ranged_knowledge import recent as recent_zapper, lethal_ray_warning
        known_lethal_ray = jf_config.ESCAPE_ZAPPERS and lethal_ray_warning(self)
        if jf_config.EARLY_ESCAPE and not self._critically_low_hp() and self.blstats.carrying_capacity < 4 and \
                not poly_buffer and (self.blstats.hitpoints * 4 < self.blstats.max_hitpoints * 3 or
                                     known_lethal_ray or
                                     (jf_config.ESCAPE_CROWD and self.losing_fight())) and \
                not (self.character.prop.hallu and self.blstats.hitpoints * 2 >= self.blstats.max_hitpoints) and \
                self.blstats.time - getattr(self, '_early_escape_turn', -99) > 20:   # hallucinated names: HP only
            try:
                import escalation
                y, x = self.blstats.y, self.blstats.x
                # (2026-10-09) ESCAPE_CROWD: count every hostile within 2 squares, not just adjacent ones -- 56 of the
                # disc111 deaths holding a known escape went from > 50% HP to dead within 30 turns, mostly in crowds
                # (ogre lord + mumak + rust monster, gremlin packs) that close in one or two at a time
                rad = 2 if jf_config.ESCAPE_CROWD else 1
                adj = [m for m in self.get_visible_monsters()
                       if max(abs(m[1] - y), abs(m[2] - x)) <= rad and
                       not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
                dpt = sum(escalation.their_dpt(m[3].mname, self.blstats.armor_class) for m in adj)
            except Exception:  # noqa: BLE001
                adj, dpt = [], 0
            # Fainting: helpless for turns at a time, any attacker lands free hits (dev7 s20? 37602: Uruk-hai, 80 -> 9 HP
            # while Fainting, died holding a wand of digging and a teleport scroll)
            fainting = self.blstats.hunger_state >= Hunger.FAINTING
            if jf_config.ESCAPE_ZAPPERS:
                # (2026-09-30) smoke loop q15threat s10284: a hill orc zapping a WAND OF STRIKING from range killed us at
                # 15 HP holding a wand of digging -- only adjacent melee counted (2.5/turn). A monster seen zapping an
                # attack wand at us in the last 15 turns and still within 8 squares adds that wand's damage
                zp = recent_zapper(self)
                if zp is not None and (zp[1] != 'death' or known_lethal_ray):
                    near = [m for m in self.get_visible_monsters()
                            if m[3].mname == zp[0] and max(abs(m[1] - y), abs(m[2] - x)) <= 8]
                    if near:
                        dpt += {'striking': 13, 'magic missile': 7, 'fire': 21, 'cold': 21, 'lightning': 21,
                                'sleep': 40, 'death': 999}[zp[1]]
                        adj = adj or near
            if adj and dpt > 0 and (fainting or self.blstats.hitpoints < jf_config.EARLY_ESCAPE_TTD * dpt or
                                    (jf_config.OUTLOOK_ESCAPE and self.losing_fight())) and \
                    not self.current_level().shop[y, x] and self._instant_escape_ok():
                items = list(self.inventory.items)
                dig = next((i for i in items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                            i.object.name == 'digging' and not self.inventory.is_known_empty(i) and
                            i.comment != 'EMPT'), None) if jf_config.LAST_RESORT_DIG and self._dig_down_possible() else None
                tele_ok = jf_config.LR_TELEPORT and self._teleport_possible()
                scroll = next((i for i in items if i.category == nh.SCROLL_CLASS and i.is_unambiguous() and
                               i.object.name == 'teleportation'), None) if tele_ok else None
                twand = next((i for i in items if i.category == nh.WAND_CLASS and i.is_unambiguous() and
                              i.object.name == 'teleportation' and not self.inventory.is_known_empty(i) and
                              i.comment != 'EMPT'), None) if tele_ok else None
                if jf_config.FIND_SOKO_DIG_GUARD_V1 and dig is not None:
                    gl_ = getattr(self, 'global_logic', None)
                    ms_name = getattr(getattr(gl_, 'milestone', None), 'name', '')
                    if ms_name == 'FIND_SOKOBAN' and self.current_level().dungeon_number == Level.DUNGEONS_OF_DOOM:
                        dt_dig = int(self.blstats.time) - int(getattr(self, '_last_dig_down_escape_t', -99))
                        if (dt_dig <= 10 or int(self.blstats.depth) >= 12) and (scroll is not None or twand is not None):
                            dig = None
                        elif dt_dig <= 3 and int(self.blstats.depth) >= 11:
                            dig = None
                        elif (jf_config.EARLY_MECH_FIXES_V1
                              and int(self.blstats.depth) >= 11
                              and not fainting
                              and self.blstats.hitpoints * 3 >= self.blstats.max_hitpoints
                              and self.blstats.hitpoints >= 2.0 * dpt):
                            dig = None
                if dig is not None or scroll is not None or twand is not None:
                    yield True
                    self._early_escape_turn = self.blstats.time
                    if known_lethal_ray:
                        self.log('ZAPPER escape: remembered death-ray warning, without waiting for HP loss')
                    self.log(f'EARLY ESCAPE hp={self.blstats.hitpoints}/{self.blstats.max_hitpoints} dpt={dpt:.1f} '
                             f'adj={[m[3].mname for m in adj]}')
                    if dig is not None:
                        self._last_resort_dig_turn = self.blstats.time
                        self._last_dig_down_escape_t = int(self.blstats.time)
                        self.zap(dig, '>')
                        if 'too hard to dig' in (self.message or ''):
                            self.global_logic.dive.undiggable.add(self.current_level().key())
                    elif scroll is not None:
                        self.teleport_escape(scroll, scroll=True)
                    else:
                        self.teleport_escape(twand)
                    self.log(f'EARLY ESCAPE used {(dig or scroll or twand).text!r}: {(self.message or "")[:90]!r} '
                             f'now d{self.blstats.depth} ({self.blstats.y},{self.blstats.x})')
                    return
                elif (jf_config.PRESOKO_CRISIS_UNLEASH_V1
                      and self.blstats.hitpoints > dpt + 2
                      and not self.hands_welded()
                      and self.blstats.carrying_capacity < 2
                      and self.blstats.time - getattr(self, '_bag_escape_turn', -99) > 10):
                    from .curse_unlock import ensure_in_main_inventory, item_in_container
                    all_esc = [
                        i for i in flatten_items(self.inventory.items)
                        if item_in_container(self, i) and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
                    ]
                    bag_esc = next((
                        i for i in all_esc
                        if jf_config.LAST_RESORT_DIG and self._dig_down_possible()
                        and i.category == nh.WAND_CLASS and i.is_unambiguous() and i.object.name == 'digging'
                        and not self.inventory.is_known_empty(i) and i.comment != 'EMPT'
                    ), None)
                    if bag_esc is None and tele_ok:
                        bag_esc = next((
                            i for i in all_esc
                            if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                            and i.object.name == 'teleportation' and i.status != Item.CURSED
                        ), None)
                    if bag_esc is None and tele_ok:
                        bag_esc = next((
                            i for i in all_esc
                            if i.category == nh.WAND_CLASS and i.is_unambiguous() and i.object.name == 'teleportation'
                            and not self.inventory.is_known_empty(i) and i.comment != 'EMPT'
                        ), None)
                    if bag_esc is not None:
                        yield True
                        self._bag_escape_turn = self.blstats.time
                        self.log(f'EARLY ESCAPE unpacking bagged {bag_esc.text!r} at hp={self.blstats.hitpoints} dpt={dpt:.1f}')
                        try:
                            ensure_in_main_inventory(self, bag_esc)
                        except (AgentPanic, AssertionError):
                            pass
                        return
        # (2026-10-09, David: 'are you using any item strategy?!') HEAL_POTIONS: disc111 -- 49 of 396 bots died holding a
        # KNOWN potion of healing / extra healing and never drank one (0 emergency quaffs in 396 games). potion.c:
        # healing d(6+2*bcsign,4) (max HP +1 at full), extra 6d4/8d4, full 400; any BUC heals. Drink the best one when HP
        # < 1/3 with a hostile adjacent, or < 1/7 when the HP prayer isn't safe
        if jf_config.HEAL_POTIONS and not self.character.prop.polymorph:
            bl_ = self.blstats
            adj_ = [m for m in self.get_visible_monsters() if utils.adjacent((m[1], m[2]), (bl_.y, bl_.x)) and
                    not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]]
            low = bl_.hitpoints * 3 < bl_.max_hitpoints and adj_
            very_low = bl_.hitpoints * 7 < bl_.max_hitpoints and not self.is_safe_to_pray(500)
            zapper_low = False
            if jf_config.SOKO_41_COMBAT_FIX_V1 and bl_.hitpoints * 2 < bl_.max_hitpoints:
                zp_ = recent_zapper(self)
                if zp_ is not None and int(bl_.time) - zp_[2] <= 5 and zp_[1] != 'sleep':
                    zapper_low = any(
                        m[3].mname == zp_[0] and not self.monster_tracker.peaceful_monster_mask[m[1], m[2]]
                        for m in self.get_visible_monsters()
                    )
            if low or very_low or zapper_low:
                order = {'full healing': 0, 'extra healing': 1, 'healing': 2}
                pots = sorted((i for i in flatten_items(self.inventory.items) if i.category == nh.POTION_CLASS and
                               i.is_unambiguous() and i.object.name in order),
                              key=lambda i: order[i.object.name])
                if pots and not (bl_.hitpoints * 7 < bl_.max_hitpoints and self.is_safe_to_pray(500)):
                    yield True
                    pot = self.inventory.move_to_inventory(pots[0])
                    self.log(f'HEAL quaffing {pot.text!r} at hp {bl_.hitpoints}/{bl_.max_hitpoints} adj={[m[3].mname for m in adj_]}')
                    self.inventory.quaff(pot)
                    self.log(f'HEAL result: {(self.message or "")[:80]!r} hp now {self.blstats.hitpoints}')
                    return
        if jf_config.LAST_RESORT and self._critically_low_hp() and self.blstats.carrying_capacity < 4 and \
                not poly_buffer:
            y, x = self.blstats.y, self.blstats.x
            adjacent = [m for m in self.get_visible_monsters() if utils.adjacent((m[1], m[2]), (y, x))]
            # LR_ELBERETH: with every monster close by respecting Elbereth, the Elbereth rest (below us) is the
            # safer answer: a scared monster doesn't melee, while a zap from the square erases it ('You feel
            # like a hypocrite') and an unknown ray can bounce back (base2-jf25 s1: a wand of cold at an adjacent
            # jackal at 2 HP; base2-public s3: zapped from a fresh Elbereth, then a potion of sickness killed
            # at 3 HP)
            # (bug fix 2026-09-29) at a hit or two from death, an instant escape beats Elbereth (engraving costs the turn and
            # monsters sometimes ignore it): b21_0 s43725 engraved at 2/79 HP carrying a wand of digging and was bitten
            # to death while engraving
            desperate = (self.blstats.hitpoints <= max(5, self.blstats.max_hitpoints // 10) or
                         (jf_config.EARLY_ESCAPE and self.blstats.hunger_state >= Hunger.FAINTING)) and \
                self._instant_escape_ok()
            if adjacent and jf_config.LR_ELBERETH and self.current_level().dungeon_number != 1 and not desperate:
                dive = self.global_logic.dive
                close = dive._near_hostiles(radius=3)
                engraving = (self.inventory.engraving_below_me or '').lower()
                corrupted_dust_futile = (
                    jf_config.P30_TYPO_LR_UNBLOCK_V1
                    and self.current_level().dungeon_number != Level.SOKOBAN
                    and self.blstats.hitpoints <= max(4, self.blstats.max_hitpoints // 10)
                    and engraving not in ('', 'elbereth')
                )
                if not corrupted_dust_futile and not any(dive._ignores_elbereth(m[3]) for m in close) and not self.character.prop.blind and \
                        (engraving == 'elbereth' or self.can_engrave()) and not self.elbereth_blocked():
                    adjacent = []
            from .global_logic import Milestone
            cur_lv_lr = self.current_level()
            lr_soko_or_find = (
                (jf_config.SOKO_41_COMBAT_FIX_V1 and cur_lv_lr.key() == (Level.SOKOBAN, 1))
                or (jf_config.PRE_SOKO_AND_LOWER_DESP_PRAY_V1
                    and (cur_lv_lr.dungeon_number == Level.SOKOBAN
                         or (self.global_logic.milestone >= Milestone.FIND_SOKOBAN and self.blstats.depth >= 5)))
            )
            ranged_lr = bool(
                lr_soko_or_find
                and not adjacent
                and self._hurt_recently(2)
                and (self.global_logic.dive.shot_recently() or recent_zapper(self) is not None)
            )
            p35_lof_lr = None
            if ((jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_EMERGENCY_WAND_STAIR_V1)
                    and not adjacent
                    and getattr(cur_lv_lr, 'walkable', None) is not None
                    and getattr(self, 'glyphs', None) is not None
                    and self.blstats.hitpoints <= max(8, self.blstats.max_hitpoints // 10)
                    and not combat.fight_heur.missiles_risk_the_watch(self)):
                # Death's door non-adjacent hostile in clear cardinal/diagonal line-of-fire (s059: 4/104 HP vs Woodland-elf)
                for m_lof in self.get_visible_monsters():
                    _, my_l, mx_l, mon_l, _ = m_lof
                    if self.monster_tracker.peaceful_monster_mask[my_l, mx_l]:
                        continue
                    dy_l, dx_l = int(my_l) - y, int(mx_l) - x
                    dist_l = max(abs(dy_l), abs(dx_l))
                    if 2 <= dist_l <= 6 and (dy_l == 0 or dx_l == 0 or abs(dy_l) == abs(dx_l)):
                        sy_l = 0 if dy_l == 0 else (1 if dy_l > 0 else -1)
                        sx_l = 0 if dx_l == 0 else (1 if dx_l > 0 else -1)
                        clear = True
                        for step_k in range(1, dist_l):
                            ty_l, tx_l = y + sy_l * step_k, x + sx_l * step_k
                            if not cur_lv_lr.walkable[ty_l, tx_l] or self.glyphs[ty_l, tx_l] in G.PETS:
                                clear = False
                                break
                        if clear:
                            p35_lof_lr = (m_lof, sy_l, sx_l)
                            break
            if adjacent or ranged_lr or p35_lof_lr is not None:
                level = self.current_level()
                here = level.objects[y, x]
                # the stairs once: after that the same crowd followed us (an s9 rescue dive ping-ponged
                # down/retreat-up at 15 HP until it died, never trying its wands or potions)
                stairs_ok = self.blstats.time - self._last_resort_stairs_turn > 20
                dive = self.global_logic.dive
                # LAST_RESORT_DIG: a known wand of digging zapped down is a way out that also banks a level
                # (dig.c zap_dig: a hole at once where the floor can be dug; not on stairs, where the beam
                # bounces). ~12% of castle arrivals carried one, engrave-identified.
                if jf_config.LAST_RESORT_DIG and self._dig_down_possible():
                    wand = next((i for i in self.inventory.items if i.category == nh.WAND_CLASS and
                                 i.is_unambiguous() and i.object.name == 'digging' and
                                 not self.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
                    if wand is not None and self._last_resort_dig_turn != self.blstats.time:
                        yield True
                        self._last_resort_dig_turn = self.blstats.time
                        self.log(f'LAST RESORT: zapping {wand.text!r} down')
                        self.zap(wand, '>')
                        if 'too hard to dig' in (self.message or ''):
                            dive.undiggable.add(level.key())   # Mines' End, the Castle...: not again here
                        return
                if stairs_ok and here in G.STAIR_DOWN and level.dungeon_number != Level.SOKOBAN:
                    yield True
                    self.log('LAST RESORT: down the stairs')
                    self._last_resort_stairs_turn = self.blstats.time
                    dive._retreat_blocked_until = self.blstats.time + 20
                    self.move('>')
                    return
                # (not the Valley's '<': it leads to the castle's east edge, with no way back down to Gehennom)
                castle_key = dive.castle.castle_key
                if stairs_ok and here in G.STAIR_UP and self.blstats.depth > 1 and \
                        (not jf_config.P35_WAVE_A_V1 or self.blstats.carrying_capacity <= 1) and \
                        level.dungeon_number != Level.SOKOBAN and not dive.in_valley() and \
                        not (jf_config.CASTLE_NO_RETREAT and castle_key is not None and level.key() == castle_key):
                    yield True
                    self.log('LAST RESORT: up the stairs')
                    self._last_resort_stairs_turn = self.blstats.time
                    self.move('<')
                    return
                if ((jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_EMERGENCY_WAND_STAIR_V1)
                        and stairs_ok and self.blstats.depth > 1
                        and level.dungeon_number != Level.SOKOBAN and not dive.in_valley()
                        and not (jf_config.CASTLE_NO_RETREAT and castle_key is not None and level.key() == castle_key)
                        and self.blstats.time - getattr(self, '_lr_stair_step_turn', -99) > 3
                        and getattr(level, 'walkable', None) is not None):
                    stair_adj = None
                    H_s, W_s = level.walkable.shape
                    for dy_s in (-1, 0, 1):
                        for dx_s in (-1, 0, 1):
                            if dy_s == 0 and dx_s == 0:
                                continue
                            ny_s, nx_s = y + dy_s, x + dx_s
                            if not (0 <= ny_s < H_s and 0 <= nx_s < W_s):
                                continue
                            if not level.walkable[ny_s, nx_s] or self.monster_tracker.monster_mask[ny_s, nx_s]:
                                continue
                            if level.objects[ny_s, nx_s] not in G.STAIR_UP:
                                continue
                            if dy_s and dx_s and (level.objects[y, x] in G.DOORS or level.objects[ny_s, nx_s] in G.DOORS):
                                continue
                            stair_adj = (ny_s, nx_s)
                            break
                        if stair_adj is not None:
                            break
                    if stair_adj is not None:
                        yield True
                        self._lr_stair_step_turn = self.blstats.time
                        self.log(f'LAST RESORT: stepping 1 tile onto adjacent STAIR_UP {stair_adj}')
                        try:
                            self.move(*stair_adj)
                        except (AgentPanic, AssertionError):
                            pass
                        return
                # DESPERATE_PRAYER_GAP: a prayer that may come too soon beats dying. pray.c fixes critically low HP
                # while the timeout is <= 200; after a successful prayer it is rnz(350), which leaves ~62% of
                # prayers working 250 turns later and ~77% after 400 (the usual rule waits 500: ~87%). A failure
                # costs Luck -3 and an angry god -- about what dying here costs. In base/base2, 14 deaths came
                # 250-499 turns after a prayer that had worked, 7 of them with this last resort firing.
                # (only in the dive below Dlvl 4: the grind's jackals at low HP are usually beaten, and a failed
                # prayer there ruins the game; and only when Elbereth can't help: against trolls a 12-HP XL8 sat
                # it out on Elbereth in 8 of 10 harness games -- dive-mid-desperate, off arm)
                # (hurt while standing on Elbereth counts too: wands and breath ignore it -- base2-jf14 s12 read
                # five unknown scrolls at 4 HP while a bugbear zapped magic missiles, 364 turns after a prayer)
                elbereth_futile = ranged_lr or any(dive._ignores_elbereth(m[3]) for m in adjacent) or \
                    self.character.prop.blind or not self.can_engrave() or self.elbereth_blocked() or \
                    ((self.inventory.engraving_below_me or '').lower() == 'elbereth' and self._hurt_recently(2))
                # LR_TELEPORT (bug fix 2026-09-29): a known scroll of teleportation (read.c: a random spot on the level,
                # a level teleport if confused) or wand of teleportation zapped at ourselves (zap.c) leaves the crowd
                # behind; 40 of 216 rep deaths carried an identified scroll, several at < 10% HP for many turns.
                # Sokoban is a no-teleport level (the scroll only makes us feel disoriented).
                if jf_config.LR_TELEPORT and self._teleport_possible():
                    scroll = next((i for i in self.inventory.items if i.category == nh.SCROLL_CLASS and
                                   i.is_unambiguous() and i.object.name == 'teleportation'), None)
                    wand = next((i for i in self.inventory.items if i.category == nh.WAND_CLASS and
                                 i.is_unambiguous() and i.object.name == 'teleportation' and
                                 not self.inventory.is_known_empty(i) and i.comment != 'EMPT'), None)
                    if (scroll is not None or wand is not None) and \
                            self.blstats.time - getattr(self, '_lr_teleport_turn', -99) > 2:
                        yield True
                        self._lr_teleport_turn = self.blstats.time
                        if scroll is not None:
                            self.log(f'LAST RESORT: reading {scroll.text!r}')
                            self.teleport_escape(scroll, scroll=True)
                        else:
                            self.log(f'LAST RESORT: zapping {wand.text!r} at ourselves')
                            self.teleport_escape(wand)
                        return
                if jf_config.DESPERATE_PRAYER_GAP and not self.prayer_failed and level.dungeon_number != 1 and \
                        ((dive.diving and self.blstats.depth >= 5) or lr_soko_or_find) and \
                        elbereth_futile and \
                        self.is_safe_to_pray(jf_config.DESPERATE_PRAYER_GAP):
                    yield True
                    gap = None if self.last_prayer_turn is None else self.blstats.time - self.last_prayer_turn
                    self.log(f'LAST RESORT: desperate prayer (gap {gap})')
                    self.pray()
                    return
                # top-level items only: a wand inside a bag has no inventory letter, and zapping one left the
                # 'What do you want to zap?' prompt looping at 9 HP until a goblin finished the XL6
                items = list(self.inventory.items)
                # in Minetown (or with the Watch in view) a ray or an area scroll can hit the Watch (a
                # scroll of earth dropped a boulder on a watch captain): only the potions, which touch us
                watch = (not adjacent) or combat.fight_heur.missiles_risk_the_watch(self)
                if adjacent:
                    _, my, mx, _, _ = adjacent[0]
                # (2026-10-10) an intact Elbereth that every adjacent monster respects is holding: no random zaps or
                # scrolls from it (hunt14 s10987: a stinking cloud read at 2 HP drove us off a working Elbereth)
                elb_holds = (
                    jf_config.LR_TRUST_ELBERETH
                    and (self.inventory.engraving_below_me or '').lower() == 'elbereth'
                    and not any(self.global_logic.dive._ignores_elbereth(m[3]) for m in self.get_visible_monsters()
                                if max(abs(m[1] - y), abs(m[2] - x)) <= 1)
                )
                if elb_holds:
                    watch = True   # suppresses the zap and read loops below; potions stay allowed
                p35_lof_ok = (
                    p35_lof_lr is not None
                    and not adjacent
                    and not combat.fight_heur.missiles_risk_the_watch(self)
                    and not (elb_holds and not self.global_logic.dive.shot_recently() and recent_zapper(self) is None)
                )
                if jf_config.SOKO_COMBAT_WAND_V1 and (not watch or p35_lof_ok):
                    from .combat.wand_safety import safe_striking_path, wand_affects_species
                    if adjacent:
                        try:
                            import escalation
                            lr_target = max(
                                adjacent,
                                key=lambda m: (
                                    bool(dive._melee_ignores_elbereth(m[3])),
                                    escalation.their_dpt(getattr(m[3], 'mname', ''), self.blstats.armor_class),
                                ),
                            )
                        except Exception:  # noqa: BLE001
                            lr_target = max(adjacent, key=lambda m: bool(dive._melee_ignores_elbereth(m[3])))
                        _, my, mx, lr_mon, _ = lr_target
                        dy_lr, dx_lr = int(my - y), int(mx - x)
                    else:
                        lr_target, dy_lr, dx_lr = p35_lof_lr
                        _, my, mx, lr_mon, _ = lr_target
                    in_soko_lr = level.dungeon_number == Level.SOKOBAN
                    safe_str_lr = (not in_soko_lr) or safe_striking_path(self, dy_lr, dx_lr)
                    lr_pref = ('death', 'cold', 'fire', 'lightning', 'magic missile', 'striking', 'sleep')
                    vis_lr = self.get_visible_monsters()
                    known_cands = []
                    for item in items:
                        if (item.category != nh.WAND_CLASS or self.inventory.is_known_empty(item)
                                or item.comment == 'EMPT'
                                or (callable(getattr(item, 'has_known_empty_charges', None))
                                    and item.has_known_empty_charges())):
                            continue
                        if item.is_unambiguous():
                            wname = item.object.name
                            if wname not in lr_pref:
                                continue
                            if not wand_affects_species(wname, lr_mon):
                                continue
                            if wname == 'striking' and not safe_str_lr:
                                continue
                            if not self.wand_ray_self_safe(item, wname, dy_lr, dx_lr, vis_lr):
                                continue
                            known_cands.append((lr_pref.index(wname), item))
                        elif item.objs and {o.name for o in item.objs} <= {'death', 'sleep'}:
                            if not (wand_affects_species('death', lr_mon) or wand_affects_species('sleep', lr_mon)):
                                continue
                            if not self.wand_ray_self_safe(item, 'death', dy_lr, dx_lr, vis_lr):
                                continue
                            known_cands.append((lr_pref.index('sleep'), item))
                    if known_cands:
                        known_cands.sort(key=lambda pair: pair[0])
                        chosen = known_cands[0][1]
                        yield True
                        self.log(f'LAST RESORT: zapping known {chosen.text!r} at {getattr(lr_mon, "mname", "?")}')
                        self.zap(chosen, self.calc_direction(y, x, y + dy_lr, x + dx_lr))
                        return
                if not adjacent and not ranged_lr:
                    yield False
                for item in items:
                    if item.category == nh.WAND_CLASS and not item.is_unambiguous() and not watch and \
                            not self.inventory.is_known_empty(item) and item.comment != 'EMPT':
                        if (jf_config.SOKO_COMBAT_WAND_V1 and item.objs
                                and not any(o.name in self._LR_USEFUL_WANDS for o in item.objs)):
                            continue
                        # LR_WAND_ONCE: an attack wand names itself when zapped at a monster (zap.c learn_it),
                        # so one still unknown after a zap does nothing useful here -- a castle guard game zapped
                        # the same uranium wand 7 times at 2-3 HP and never reached its potions
                        if jf_config.LR_WAND_ONCE and item.glyphs[0] in self._last_resort_zapped:
                            continue
                        yield True
                        self._last_resort_zapped.add(item.glyphs[0])
                        self.log(f'LAST RESORT: zapping unknown {item.text!r}')
                        self.zap(item, self.calc_direction(y, x, my, mx))
                        return
                if jf_config.PRESOKO_CRISIS_UNLEASH_V1:
                    if not self.character.prop.polymorph:
                        gl_pot = next((
                            i for i in items
                            if i.category == nh.POTION_CLASS and i.is_unambiguous()
                            and i.object.name == 'gain level' and i.status != Item.CURSED
                            and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
                        ), None)
                        if gl_pot is not None:
                            yield True
                            self.log(f'LAST RESORT: quaffing known {gl_pot.text!r} for emergency HP+XL')
                            self.inventory.quaff(gl_pot)
                            return
                    scare_dropped = getattr(self, '_lr_scare_dropped', None)
                    if scare_dropped is None:
                        scare_dropped = set()
                        self._lr_scare_dropped = scare_dropped
                    if (adjacent
                            and any(not dive._ignores_elbereth(m[3]) for m in adjacent)
                            and here not in (G.STAIR_UP | G.STAIR_DOWN | G.TRAPS)
                            and here not in (SS.S_pool, SS.S_water, SS.S_lava)
                            and not level.shop[y, x]
                            and (level.key(), y, x) not in scare_dropped):
                        scare_scr = next((
                            i for i in items
                            if i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                            and i.object.name == 'scare monster' and i.status != Item.CURSED
                            and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
                        ), None)
                        if scare_scr is not None:
                            ltr = self.inventory.items.get_letter(scare_scr)
                            if ltr:
                                yield True
                                scare_dropped.add((level.key(), y, x))
                                self.log(f'LAST RESORT: dropping {scare_scr.text!r} to scare adjacent hostiles')
                                with self.atom_operation():
                                    self.step(A.Command.DROP)
                                    if 'What do you want to drop?' in ((self.single_message or '') + ' ' + (self.message or '')):
                                        prefix = '1' if int(getattr(scare_scr, 'count', 1)) > 1 else ''
                                        self.type_text(prefix + ltr)
                                    else:
                                        self.step(A.Command.ESC)
                                self.inventory.items.update(force=True)
                                return
                for item in items:
                    if item.category == nh.POTION_CLASS and not item.is_unambiguous():
                        yield True
                        self.log(f'LAST RESORT: quaffing unknown {item.text!r}')
                        self.inventory.quaff(item)
                        return
                for item in items:
                    if item.category == nh.SCROLL_CLASS and not item.is_unambiguous() and not watch:
                        yield True
                        self.log(f'LAST RESORT: reading unknown {item.text!r}')
                        with self.atom_operation():
                            self.step(A.Command.READ)
                            self.type_text(self.inventory.items.get_letter(item))
                            self.finish_unplanned_scroll_read()
                        return
                if (jf_config.PRESOKO_CRISIS_UNLEASH_V1
                        and not self.hands_welded()
                        and self.blstats.carrying_capacity < 2
                        and self.blstats.time - getattr(self, '_lr_bag_turn', -99) > 5):
                    from .curse_unlock import ensure_in_main_inventory, item_in_container
                    bag_cands = [
                        i for i in flatten_items(self.inventory.items)
                        if item_in_container(self, i) and i.shop_status not in (Item.UNPAID, Item.FOR_SALE)
                    ]
                    bag_pick = next((
                        i for i in bag_cands
                        if (
                            (i.category == nh.WAND_CLASS and i.is_unambiguous()
                             and i.object.name in ('digging', 'teleportation', 'death', 'cold', 'sleep', 'striking')
                             and not self.inventory.is_known_empty(i) and i.comment != 'EMPT')
                            or (i.category == nh.POTION_CLASS and i.is_unambiguous()
                                and i.object.name == 'gain level' and i.status != Item.CURSED)
                            or (i.category == nh.SCROLL_CLASS and i.is_unambiguous()
                                and i.object.name in ('teleportation', 'scare monster') and i.status != Item.CURSED)
                        )
                    ), None)
                    if bag_pick is not None:
                        yield True
                        self._lr_bag_turn = self.blstats.time
                        self.log(f'LAST RESORT: extracting bagged lifesaver {bag_pick.text!r}')
                        try:
                            ensure_in_main_inventory(self, bag_pick)
                        except (AgentPanic, AssertionError):
                            pass
                        return

        # if self.inventory.engraving_below_me.lower() != 'elbereth' and self.can_engrave() and \
        #         (self.blstats.hitpoints < 1 / 5 * self.blstats.max_hitpoints or self.blstats.hitpoints < 5):
        #     yield True
        #     self.engrave('Elbereth')
        #     for _ in range(8):
        #         if self.inventory.engraving_below_me.lower() != 'elbereth':
        #             break
        #         self.direction('.')
        #     return

        yield False

    def carried_meal_proposal(self, *, _meal_ref=None):
        """Pure existing meal policy: public candidate or None, no commands/logs.

        Keep the same grind/reserve/prayer and fallback-food rules. Reporting
        belongs to execution; an assessment may call this repeatedly.
        """
        if not self.inventory.items._inventory_valid:
            return None
        if self.blstats.time < getattr(self, '_eat_blocked_until', -1):
            return None
        if self.blstats.hunger_state < Hunger.HUNGRY:
            return None
        grind = jf_config.GRIND_HOARD and self.global_logic.milestone == self.global_logic.milestone.__class__.BE_ON_FIRST_LEVEL
        diving = self.global_logic.dive.diving or (os.environ.get("JF_EAT_WHEN_HUNGRY") == "1" and not grind)
        if jf_config.FOOD_RESERVE_NORMAL and not self.global_logic.dive.diving:
            diving = False
        if _meal_ref is None and not diving and not self.prayer_failed and self.blstats.hunger_state < Hunger.FAINTING and \
                (self.blstats.hunger_state == Hunger.HUNGRY or self.is_safe_to_pray(self.SAFE_HUNGER_PRAYER_GAP)) and \
                not (self.blstats.hunger_state >= Hunger.WEAK and self._eat_before_praying(report=False)):
            return None
        return next((item for item in self.edible_carried_food()
                     if (_meal_ref is None or self.inventory.items.get_letter(item)==_meal_ref)
                     and not self.inventory.tin_eating_blocked(item, report=False)), None)

    @utils.debug_log('eat_from_inventory')
    @Strategy.wrap
    def eat_from_inventory(self, *, _meal_ref=None):
        if _meal_ref is None and not legacy_allowed(self,'eat_from_inventory'):
            yield False
        item = self.carried_meal_proposal(_meal_ref=_meal_ref)
        if (self.blstats.time >= getattr(self, '_eat_blocked_until', -1)
                and self.blstats.hunger_state >= Hunger.HUNGRY):
            if (_meal_ref is None and jf_config.FOOD_RESERVE_NORMAL and not self.global_logic.dive.diving
                    and self.blstats.hunger_state == Hunger.HUNGRY and self.edible_carried_food()
                    and not getattr(self, '_food_reserve_logged', False)):
                self._food_reserve_logged = True
                self.log('FOOD reserve normal: deferring early meal; food available for unsafe prayer gaps')
            if os.environ.get("JF_EAT_DEBUG") == "1" and self.blstats.hunger_state >= Hunger.WEAK:
                self.log(f'EATDBG hunger={self.blstats.hunger_state} food={[str(i) for i in self.edible_carried_food()]}')
        if item is None:
            yield False
        if jf_config.P33_NHSIM_MACRO_SUPERVISOR_V1:
            from .combat.nhsim.macro_supervisor import nhsim_safe_eat
            if not nhsim_safe_eat(self, item=item, is_corpse=False):
                yield False
        yield True
        # Inventory, hunger and prayer facts may change at the scheduler yield.
        item = self.carried_meal_proposal(_meal_ref=_meal_ref)
        if item is None:
            return
        if item.objs[0].name == 'sprig of wolfsbane':
            self.log(f'HUNGER emergency wolfsbane: hunger={self.blstats.hunger_state}')
        self.inventory.eat(item)

    @utils.debug_log('were_unload')
    @Strategy.wrap
    def were_unload(self):
        """In a were form, drop what the form can't carry so we can eat (LYCAN_FIXES).

        polyself.c polymon() keeps the form for rn1(500, 500) turns unless its HP runs out, and weight_cap()
        scales with the form's corpse weight: a wererat (cwt 40) carries ~27, so the whole pack Overloads
        it ('You can't even move a handspan with this load!') and eat.c refuses to eat above Strained ('You
        can't do that while carrying so much stuff'). Public s4 (5 food items) and jf16 s11 starved that
        way. arrange_items() is off while polymorphed, so nothing is picked up again until we change back;
        then the usual pickup logic collects the pile."""
        # LYCAN_UNLOAD_ALWAYS: Overtaxed/Overloaded in a were form whatever the hunger: an Overloaded rat can't
        # move at all, and the bot's move attempts ('You collapse under your load') panicked for ~1100 turns
        # at one square until it died on Dlvl 2 (robustness, base3arm-jf25 s1: only Hungry, so no unload)
        always = jf_config.LYCAN_UNLOAD_ALWAYS
        if not jf_config.LYCAN_FIXES or not self.character.prop.polymorph or \
                self.blstats.carrying_capacity < 4 or (self.blstats.hunger_state < Hunger.WEAK and not always):
            yield False
        food = self.edible_carried_food()
        if not food and not always:
            yield False
        keep = set(id(i) for i in food)
        to_drop = [item for item in self.inventory.items
                   if id(item) not in keep and item.can_be_dropped_from_inventory() and
                   item.category != nh.COIN_CLASS and
                   not (item.is_container() and any(id(i) in keep for i in flatten_items([item]))) and
                   # CASTLE_POLY: the wand of polymorph is our way over the castle moat (castle_power)
                   not (jf_config.CASTLE_POLY and item.is_wand() and item.is_unambiguous() and
                        item.object.name == 'polymorph')]
        if not to_drop:
            yield False
        # (bug fix 2026-09-30) a drop the game refuses (dev103 s21162: 'dropping 1 items' 7861x in 370 turns, 107k
        # steps): the same pack size after the last try -> leave it for 100 turns
        n_inv, t = len(self.inventory.items.all_items), self.blstats.time
        last = getattr(self, '_were_drop_last', None)
        if last is not None and last[0] == n_inv and t - last[1] < 100 and last[2] >= 2:
            yield False
        self._were_drop_last = (n_inv, t if last is None or last[0] != n_inv or t - last[1] >= 100 else last[1],
                                1 if last is None or last[0] != n_inv or t - last[1] >= 100 else last[2] + 1)
        yield True
        self.log(f'LYCAN were form Overloaded (hunger {self.blstats.hunger_state}): dropping {len(to_drop)} items')
        self.inventory.drop(to_drop, smart=False)
        # WERE_REFETCH: remember the pile; were_refetch walks back for it once we are ourselves again (the t35 loss of
        # LYCAN_UNLOAD_ALWAYS: a were form dropped all 20 items and never went back for them)
        self.__dict__.setdefault('_were_piles', []).append(
            (*self.current_level().key(), self.blstats.y, self.blstats.x, self.blstats.time))

    @utils.debug_log('unload_to_eat')
    @Strategy.wrap
    def unload_to_eat(self):
        """Make carried food usable by reducing the native encumbrance.

        Meals are refused at Overtaxed or worse (eat.c:2458, hack.c:3131-3140).
        The normal-form policy keeps its conservative Burdened target; small
        forms use the fallback only when native encumbrance actually blocks food.
        Keep the lightest meal if surplus food itself is the remaining load.
        """
        bl = self.blstats
        if getattr(self, '_env_unload_debug', False) and bl.carrying_capacity >= 2 and bl.hunger_state >= Hunger.HUNGRY:
            self.log(f'UNLOADDBG cap={bl.carrying_capacity} hunger={bl.hunger_state} food={len(self.edible_carried_food())} '
                     f'items={[(i.text[:20], i.equipped, i.can_be_dropped_from_inventory()) for i in self.inventory.items][:8]}')
        # were_unload preserves every edible item. A small form can still be
        # Overloaded by food alone, so it also needs this last-resort fallback.
        # eat.c:2458 / hack.c:3131-3140 refuse meals at Overtaxed (4), not
        # merely Stressed. In a form, do not discard food below that boundary.
        polymorphed = self.character.prop.polymorph
        if not jf_config.UNLOAD_TO_EAT or bl.carrying_capacity < (4 if polymorphed else 2) or \
                bl.hunger_state < Hunger.HUNGRY or not self.edible_carried_food():
            yield False
        dig = self.global_logic.dive.digging_tool()
        cand = [i for i in self.inventory.items
                if not i.equipped and i.can_be_dropped_from_inventory() and i.category not in (nh.FOOD_CLASS, nh.COIN_CLASS)
                and not i.is_container() and i is not dig]
        if not cand:
            # xx10456: a were form whose pack is already only gold + food (3 food rations, pears...) is still Overloaded:
            # drop the gold, then the heaviest food, keeping the lightest edible item to eat
            top_items_set = set(self.inventory.items) if jf_config.P35_WAVE_A_V1 else None
            food = sorted(
                (i for i in self.edible_carried_food() if top_items_set is None or i in top_items_set),
                key=lambda i: i.weight(),
            )
            cand = [i for i in self.inventory.items if i.category == nh.COIN_CLASS and i.can_be_dropped_from_inventory()]
            if not cand:
                cand = [i for i in food[1:] if not i.equipped and i.can_be_dropped_from_inventory()]
            if not cand and jf_config.P35_WAVE_A_V1 and polymorphed and bl.carrying_capacity >= 4:
                cand = [i for i in self.inventory.items if i.is_container() and not i.equipped and i.can_be_dropped_from_inventory()]
        if not cand:
            yield False
        yield True
        cand.sort(key=lambda i: -i.weight())
        self.log(f'UNLOAD_TO_EAT capacity {bl.carrying_capacity} small_form={polymorphed}: '
                 f'dropping {cand[0].text!r} ({cand[0].weight()})')
        self.inventory.drop([cand[0]], smart=False)
        if polymorphed:
            # Recover surplus food with the existing were-pile mechanism once
            # normal again, rather than permanently abandoning the reserve.
            pile = (*self.current_level().key(), bl.y, bl.x, bl.time)
            piles = self.__dict__.setdefault('_were_piles', [])
            if not any(p[:4] == pile[:4] for p in piles):
                piles.append(pile)

    @utils.debug_log('were_refetch')
    @Strategy.wrap
    def were_refetch(self):
        piles = getattr(self, '_were_piles', [])
        if not jf_config.WERE_REFETCH or not piles or self.character.prop.polymorph:
            yield False
        # (2026-10-09, early_deaths.md C) never walk back for the pile with a hostile next to us: the refetch looped
        # ('Monster on a next tile') while a rothe hit the bot from 20 to 9 HP (edsm1 s10350); fight first.
        _lycan_rec = bool(jf_config.SHOP_SAFE_LYCAN_V1)
        _refetch_rad = 1 if (_lycan_rec and int(self.blstats.armor_class) >= 8
                             and self.blstats.hitpoints * 2 >= self.blstats.max_hitpoints) else 2
        if self._mobile_hostile_adjacent(_refetch_rad):
            yield False
        if (jf_config.TRACK_A_SAFETY_V1
                and self.blstats.hitpoints * 4 < self.blstats.max_hitpoints
                and self.hostile_near(4)):
            yield False
        cur_lv_wr = self.current_level()
        key = cur_lv_wr.key()
        dis = self.bfs()
        here = [
            p for p in piles
            if (p[0], p[1]) == key and dis[p[2], p[3]] != -1
            and not (jf_config.SOKO_GEAR_AND_COCKATRICE_V1 and key[0] == Level.SOKOBAN
                     and (self.glyphs[p[2], p[3]] in G.BOULDER or cur_lv_wr.objects[p[2], p[3]] in G.BOULDER))
        ]
        if not here:
            _gr_lycan = False
            if jf_config.GEAR_RECOVERY_MODE:
                from .gear_recovery import lycan_recovery_enabled
                _gr_lycan = lycan_recovery_enabled()
            p35_poly = bool(jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_POLY_GEAR_RECOVER_V1 or _gr_lycan or _lycan_rec)
            need_gear = (
                int(self.blstats.armor_class) >= 6
                or self.inventory.items.main_hand is None
                or (getattr(self.inventory.items.main_hand, 'is_unambiguous', lambda: False)()
                    and getattr(getattr(self.inventory.items.main_hand, 'object', None), 'name', '') in ('knife', 'dagger', 'orcish dagger'))
            )
            max_lvl_delta = 4 if (p35_poly and need_gear) else 2
            max_xl_tries = 5 if (p35_poly and need_gear) else 3
            if (jf_config.WERE_REFETCH_CROSS_LEVEL_V1
                    and key[0] == Level.DUNGEONS_OF_DOOM
                    and not self.hostile_near(3)
                    and self.blstats.hitpoints * 2 >= self.blstats.max_hitpoints):
                tries_xl = self.__dict__.setdefault('_were_refetch_xl_tries', {})
                cands = [
                    p for p in reversed(piles)
                    if p[0] == Level.DUNGEONS_OF_DOOM and abs(p[1] - key[1]) <= max_lvl_delta
                    and tries_xl.get(p[:4], 0) < max_xl_tries
                ]
                for p in cands:
                    path = self.exploration.get_path_to_level(p[0], p[1])
                    if path:
                        yield True
                        tries_xl[p[:4]] = tries_xl.get(p[:4], 0) + 1
                        self.log(f'WERE refetch cross-level: heading from {key} to {(p[0], p[1])} for pile at {(p[2], p[3])}')
                        try:
                            self.exploration.follow_level_path_strategy(path, self.exploration.go_to_strategy).run()
                        except (AgentPanic, AssertionError):
                            pass
                        return
            yield False
        yield True
        pile = min(here, key=lambda p: dis[p[2], p[3]])
        dn, ln, y, x, t0 = pile
        self.log(f'WERE refetch: back to the pile at ({y}, {x}) dropped T{t0}')
        if (self.blstats.y, self.blstats.x) != (y, x):
            try:
                self.go_to(y, x)
            except (AgentPanic, AssertionError):
                if jf_config.SOKO_GEAR_AND_COCKATRICE_V1 and dn == Level.SOKOBAN and pile in piles:
                    piles.remove(pile)
                    return
                raise
            if (self.blstats.y, self.blstats.x) != (y, x):
                if _lycan_rec or (jf_config.SOKO_GEAR_AND_COCKATRICE_V1 and dn == Level.SOKOBAN):
                    gf = self.__dict__.setdefault('_were_goto_fails', {})
                    gf[pile[:4]] = gf.get(pile[:4], 0) + 1
                    if gf[pile[:4]] >= 4 and pile in piles:
                        piles.remove(pile)
                return
        _gr_lycan = False
        if jf_config.GEAR_RECOVERY_MODE:
            from .gear_recovery import lycan_recovery_enabled
            _gr_lycan = lycan_recovery_enabled()
        p35_poly = bool(jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_POLY_GEAR_RECOVER_V1 or _gr_lycan or _lycan_rec)
        if not jf_config.PRE_SOKO_STALL_AND_LYCAN_V1 and not p35_poly:
            piles.remove(pile)
        self.inventory.unreachable_items_until.pop((dn, ln, y, x), None)
        self.inventory.get_items_below_me()
        if jf_config.SHOP_SAFE_LYCAN_V1:
            items = [
                i for i in self.inventory.items_below_me
                if not i.is_corpse() and i.shop_status not in (Item.FOR_SALE, Item.UNPAID)
            ]
        else:
            items = [i for i in self.inventory.items_below_me if not i.is_corpse()]
        self.log(f'LYCAN back to normal: picking up the {len(items)} items dropped at t{t0}')
        if items:
            self.inventory.pickup(items)
        elif jf_config.TRACK_A_SAFETY_V1:
            # Empty tile (looted or second empty morph): drop all duplicate records for this tile
            piles[:] = [p for p in piles if p[:4] != pile[:4]]
        if p35_poly:
            visits = self.__dict__.setdefault('_were_pile_visits', {})
            v_cnt = visits.get(pile[:4], 0) + 1
            visits[pile[:4]] = v_cnt
            self.inventory.get_items_below_me()
            rem_gear = [
                i for i in self.inventory.items_below_me
                if not i.is_corpse() and (i.is_armor() or i.is_weapon())
                and (not jf_config.SHOP_SAFE_LYCAN_V1 or i.shop_status not in (Item.FOR_SALE, Item.UNPAID))
            ]
            if (not rem_gear or v_cnt >= 3) and pile in piles:
                piles.remove(pile)
        elif jf_config.PRE_SOKO_STALL_AND_LYCAN_V1 and pile in piles:
            piles.remove(pile)
        _soko_gear_rec = bool(jf_config.SOKO_GEAR_AND_COCKATRICE_V1 and dn == Level.SOKOBAN)
        if (jf_config.LYCAN_AND_ORACLE_V1 or jf_config.LYCAN_RECOVER_ONLY_V1 or jf_config.WERE_INSTANT_REWEAR_V1 or _soko_gear_rec) and not self.character.prop.polymorph and (not self._mobile_hostile_adjacent(1) or jf_config.P30_NAKED_RECOVERY_V1 or p35_poly or _soko_gear_rec):
            try:
                if self.inventory.items.main_hand is None or _soko_gear_rec:
                    best_wep = self.inventory.get_best_melee_weapon()
                    if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
                        self.inventory.wield(best_wep)
                if not self._mobile_hostile_adjacent(1):
                    self.inventory.wear_best_stuff().run()
            except (AgentPanic, AssertionError):
                pass

    @utils.debug_log('naked_combat_recovery')
    @Strategy.wrap
    def naked_combat_recovery(self):
        """P30_NAKED_RECOVERY_V1: strictly when human, unarmed, and (AC>=9 or _were_piles) with a hostile within 2:
        (1) 1-turn wield(best_wep) from pack instead of punching with 1d2 fists;
        (2) when AC>=9 and a same-floor _were_piles tile is <=6 BFS steps away with safe HP, step/pick up/wield."""
        _gr_naked = False
        if jf_config.GEAR_RECOVERY_MODE:
            from .gear_recovery import naked_combat_recovery_enabled
            _gr_naked = naked_combat_recovery_enabled()
        _lycan_rec = bool(jf_config.SHOP_SAFE_LYCAN_V1)
        if not (jf_config.P30_NAKED_RECOVERY_V1 or jf_config.P35_AUTOPSY_FIXES_V1 or jf_config.P35_POLY_GEAR_RECOVER_V1 or _gr_naked or _lycan_rec) or self.character.prop.polymorph:
            yield False
        mh = self.inventory.items.main_hand
        weak_mh = (
            _lycan_rec
            and mh is not None
            and mh.is_unambiguous()
            and getattr(getattr(mh, 'object', None), 'name', '') in ('knife', 'dagger', 'orcish dagger')
        )
        if mh is not None and not weak_mh:
            yield False
        bl = self.blstats
        if self._critically_low_hp() or self.character.prop.blind or self.character.prop.stun or self.character.prop.confusion:
            yield False
        piles = getattr(self, '_were_piles', [])
        ac_naked = int(bl.armor_class) >= 9
        if not ac_naked:
            yield False
        if not self._mobile_hostile_adjacent(2):
            yield False
        # Avoid wielding into a floating eye stun-lock
        for _, my, mx, mon, _ in self.get_visible_monsters():
            if getattr(mon, 'mname', '') == 'floating eye' and max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= 1:
                yield False
        # 1) Immediate 1-turn wield from pack if a non-cursed melee weapon is already carried
        best_wep = self.inventory.get_best_melee_weapon()
        if best_wep is not None and not best_wep.equipped and best_wep.status != Item.CURSED:
            if bl.time != getattr(self, '_p30_naked_wield_t', -1):
                yield True
                self._p30_naked_wield_t = int(bl.time)
                self.log(f'P30_NAKED_RECOVERY wield {best_wep.text} while unarmed (AC={bl.armor_class})')
                try:
                    self.inventory.wield(best_wep)
                except (AgentPanic, AssertionError):
                    pass
                return
        # 2) If naked (AC>=9) and a same-floor _were_piles tile is within <=6 BFS steps, fetch & wield safely
        if not ac_naked or not piles:
            yield False
        key = self.current_level().key()
        dis = self.bfs()
        here = [p for p in piles if (p[0], p[1]) == key and 0 <= dis[p[2], p[3]] <= 6]
        if not here:
            yield False
        # Safety gate: require HP > 2 * adjacent hostile dpt before walking to pile
        adj_dpt = 0.0
        try:
            import escalation as _esc
        except Exception:  # noqa: BLE001
            _esc = None
        for _, my, mx, mon, _ in self.get_visible_monsters():
            if self.monster_tracker.peaceful_monster_mask[my, mx]:
                continue
            if max(abs(int(my) - bl.y), abs(int(mx) - bl.x)) <= 1:
                adj_dpt += _esc.their_dpt(mon.mname, bl.armor_class) if _esc is not None else float(getattr(mon, 'difficulty', 2)) * 2.5
        if adj_dpt > 0 and bl.hitpoints <= 2.0 * adj_dpt:
            yield False
        pile = min(here, key=lambda p: dis[p[2], p[3]])
        dn, ln, py, px, t0 = pile
        if bl.time - getattr(self, '_p30_pile_try_t', -999) < 2:
            yield False
        yield True
        self._p30_pile_try_t = int(bl.time)
        self.log(f'P30_NAKED_RECOVERY fetching pile ({py},{px}) dist={dis[py, px]} (AC={bl.armor_class}, HP={bl.hitpoints}/{bl.max_hitpoints})')
        try:
            if (bl.y, bl.x) != (py, px):
                self.go_to(py, px, max_steps=1)
                return
            self.inventory.unreachable_items_until.pop((dn, ln, py, px), None)
            self.inventory.get_items_below_me()
            if jf_config.SHOP_SAFE_LYCAN_V1:
                items = [
                    i for i in self.inventory.items_below_me
                    if not i.is_corpse() and i.shop_status not in (Item.FOR_SALE, Item.UNPAID)
                ]
            else:
                items = [i for i in self.inventory.items_below_me if not i.is_corpse()]
            if items:
                self.inventory.pickup(items)
            if pile in piles:
                piles.remove(pile)
            bw = self.inventory.get_best_melee_weapon()
            if bw is not None and not bw.equipped and bw.status != Item.CURSED:
                self.inventory.wield(bw)
        except (AgentPanic, AssertionError):
            pass

    _TIN_SMELL = re.compile(r'It smells like (?:the )?([A-Za-z -]+?)\.')
    _BAD_TIN_WORDS = ('cockatrice', 'chickatrice', 'Medusa', 'green slime', 'were', 'little dog', 'large dog',
                      'dogs', 'kitten', 'housecat', 'large cat', 'chameleon', 'doppelganger', 'sandestin',
                      'genetic engineer')
    _CANNIBAL_WORDS = {Character.HUMAN: ('human',),
                       Character.DWARF: ('dwar',), Character.ELF: ('elf', 'elves', 'Woodland-el', 'Green-el',
                                                                    'Grey-el', 'Elvenking'),
                       Character.GNOME: ('gnom',), Character.ORC: ()}

    def _tin_smell_unreliable(self):
        observation = getattr(self, '_observation', None)
        flags = (int(observation['blstats'][nh.NLE_BL_CONDITION])
                 if observation is not None and 'blstats' in observation
                 else int(getattr(getattr(self, 'blstats', None), 'prop_mask', 0)))
        return bool(flags & nh.BL_MASK_HALLU)

    def _bad_tin(self, message):
        # eat.c:1330-1335 randomizes meat smells while hallucinating;
        # footrice smells like "chicken" even without stone resistance.
        # Spinach has its own explicit, non-randomized message (1391-1398).
        if self._tin_smell_unreliable() and 'It contains spinach.' not in message:
            return True
        m = self._TIN_SMELL.search(message)
        if m is None:
            return False
        what = m.group(1)
        if any(w in what for w in self._BAD_TIN_WORDS):
            return True
        if jf_config.EARLY_MECH_FIXES_V1 and any(w in what for w in ('yellow mold', 'violet fung')):
            return True
        # a lycanthrope's own were family is cannibalism in a tin as well (eat.c maybe_cannibal)
        if jf_config.LYCAN_FIXES and \
                any(name in what for name in ('jackal', 'fox', 'coyote', 'rat', 'wolf', 'warg')
                    if any(name in f for f in self.character.were_family())):
            return True
        return any(w in what for w in self._CANNIBAL_WORDS.get(self.character.race, ()))

    def carried_food_nutrition(self):
        """Nominal full-unit nutrition of policy-eligible carried food.

        Corpses use monster nutrition; unidentified types count as zero. This is
        not guaranteed remaining nutrition or survival turns: eat.c:2675-2701
        reduces rotten/partly eaten meals, and gethungry adds conditional drains.
        Container contents may also require extraction before eating.
        """
        total = 0
        for item in self.edible_carried_food():
            if item.is_corpse():
                total += getattr(MON.permonst(item.monster_id + nh.GLYPH_MON_OFF), 'cnutrit', 0) * item.count
            elif item.is_unambiguous():
                total += getattr(item.object, 'nutrition', 0) * item.count
        return total

    def edible_carried_food(self):
        """Ready supported meals first; retain all existing emergency fallbacks."""
        lizard = MON.from_name('lizard') - nh.GLYPH_MON_OFF
        # Keep the last stoning cure normally. Release it while Weak if no other
        # ready meal and no eligible hunger prayer (or a known failed prayer):
        # eat.c:2966-2987 can make the first Fainting transition unconscious.
        keep_lizard = jf_config.KEEP_LIZARD and self.blstats.hunger_state < Hunger.FAINTING and \
            sum(i.count for i in flatten_items(self.inventory.items) if i.is_corpse() and i.monster_id == lizard) <= 1
        if keep_lizard and self.blstats.hunger_state == Hunger.WEAK:
            from .item.hunger import last_lizard_food_due
            keep_lizard = not last_lizard_food_due(self)
        items = list(flatten_items(self.inventory.items))
        food = [item for item in items
                if item.category == nh.FOOD_CLASS and not item.is_glob() and item.objs[0].name != 'sprig of wolfsbane' and
                (not item.is_corpse() or
                 item.monster_id in [MON.from_name(n) - nh.GLYPH_MON_OFF for n in ['lizard', 'lichen']]) and
                not (keep_lizard and item.is_corpse() and item.monster_id == lizard)]
        # objects.c:765: 40 nutrition; eat.c:2191-2194 also cures lycanthropy.
        # Reserve the cure normally, but never exclude our last food while Weak.
        if self.blstats.hunger_state >= Hunger.WEAK:
            food.extend(i for i in items if i.category == nh.FOOD_CLASS and
                        i.objs[0].name == 'sprig of wolfsbane')
        # Use the same public calm-meal contract as the bounded item interface.
        # Inventory letter order must not choose tripe (eat.c:1806-1820) or an
        # old egg (eat.c:1875-1880) ahead of a ready normal meal. Keep fallback
        # foods available, and preserve order within each group.
        from .item.hunger import _meal_type_refusal
        return sorted(food, key=lambda item: _meal_type_refusal(self, item) is not None)

    @utils.debug_log('cure_disease')
    @Strategy.wrap
    def cure_disease(self):
        if self.character.is_lycanthrope:
            # spring of wolfsbane
            for item in flatten_items(self.inventory.items):
                if item.objs[0].name == 'sprig of wolfsbane':
                    yield True
                    self.inventory.eat(item)
                    return

            # holy water
            for item in flatten_items(self.inventory.items):
                if item.objs[0].name == 'water' and item.status == Item.BLESSED:
                    yield True
                    self.inventory.quaff(item)
                    return

            # pray: lycanthropy is a nuisance, not an emergency -- wait for the gap where prayers fail ~1%
            # (at the old 500-turn gap rnz(350) leaves ~12% of these too soon)
            # pray.c fixes the worst trouble first: in a were form at <= 5 HP (or 1/7) that is TROUBLE_HIT
            # (7), above TROUBLE_LYCANTHROPE (6), and with Luck 0 only half the prayers fix more than one
            # trouble -- wait until the form's HP is back up, or it dies and we rehumanize
            if jf_config.LYCAN_FIXES and self.character.prop.polymorph and \
                    (self.blstats.hitpoints <= 5 or self.blstats.hitpoints * 7 <= self.blstats.max_hitpoints):
                yield False
            # Hungry (minor trouble, not fixed at Luck 0): a cure prayer now restarts the prayer timeout just
            # before the hunger runs out, so the next ~1000 turns are spent Weak/Fainting with no prayer (gc-lf2
            # public s4 cured at T10201 while Hungry, fainted at gap 445 among werejackals and died). Wait for
            # Weak: that hunger prayer fixes starvation and, half the time, the lycanthropy too (pray.c pleased)
            # (food or not: a lichen corpse let a Hungry cure prayer through at gap 1204 with ~120 nutrition
            # left; Weak 75 turns later, a Fainting hold until the 1400 gap, dead at XL 6 -- grind-food's
            # t2smoke public s0). The dive eats when Hungry, so there the cure may come early.
            # Not Hungry is no better: that prayer fixes no hunger either and restarts the timer, so with ~500
            # nutrition left the next hunger prayer comes after ~600+ turns of Fainting (grind-food). Only with
            # a food ration's worth carried is the early cure free.
            # (B9, disc16 s10259/s10265) the dive exception and the carried-food-only test let cure prayers through
            # that left <1000 turns of food: Weak with no prayer, fainted, dead. Pray only when the nutrition
            # estimate plus carried food lasts until the next prayer is safe (Weak below 50: eat.c newuhs).
            # (dev2 smoke: waiting while Not Hungry kept 2 games lycanthropic for 600+ turns -- rat form at 10 HP, pack
            # dropped, an HP prayer, dead as a rat. Wait only while Hungry: Weak is ~100 turns off (eat.c: 150 -> 50))
            if jf_config.LYCAN_CURE_WAIT and (
                    self.blstats.hunger_state == Hunger.HUNGRY
                    or (jf_config.LYCAN_CURE_RUNWAY_V1 and self.blstats.hunger_state == Hunger.NOT_HUNGRY)):
                est = self.nutrition()
                if est is None:
                    est = 150 if self.blstats.hunger_state >= Hunger.HUNGRY else 500
                runway = est + self.inventory.carried_nutrition() - 50
                need_runway = 950 if (jf_config.LYCAN_CURE_RUNWAY_V1 and self.blstats.hunger_state == Hunger.NOT_HUNGRY) else jf_config.WEAK_PRAYER_GAP
                if runway < need_runway:
                    if self.__dict__.get('_lycan_wait_logged') != self.blstats.time // 500:
                        self._lycan_wait_logged = self.blstats.time // 500
                        self.log(f'LYCAN cure prayer waits: food runway {runway:.0f} < {need_runway} turns')
                    yield False
            cure_gap = (900 if ((jf_config.LYCAN_AND_ORACLE_V1 or jf_config.LYCAN_RECOVER_ONLY_V1)
                                and self.blstats.hunger_state <= Hunger.NOT_HUNGRY)
                        else jf_config.WEAK_PRAYER_GAP)
            if self.is_safe_to_pray(cure_gap):
                yield True
                self.pray()
                return

        yield False

    ####### MAIN

    def handle_exception(self, exc):
        if isinstance(exc, (KeyboardInterrupt, AgentFinished, SystemExit)):
            raise exc
        if isinstance(exc, BaseException):
            # hypothesis: many games end early because the bot crashes, not because the
            # character dies. The Sokoban map strings were indented, so every scripted push
            # failed an assertion, and other errors (unhandled prompts, hallucination missed on
            # the abbreviated status line, weightless items, stale-state assertions) were
            # re-raised. Either way the AutoAscend thread died, the arena only got ESC fallbacks
            # and NLE aborted ~29% of games with a healthy character. Fixing those crash sources
            # and recovering from every error like an AgentPanic (letting a turn pass when the
            # same error repeats) keeps the games alive to gain more experience levels and depth.
            if not isinstance(exc, AgentPanic):
                self._drop_state_after_error()
            self.stats_logger.log_event('agent_panic')
            self.all_panics.append(exc)
            self.all_panics = self.all_panics[-50:]
            if jf_log.enabled():
                import traceback
                deep = type(exc).__name__ == 'AgentHang'
                tb = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__,
                                                        limit=None if deep else -6))
                self.log(f'PANIC {type(exc).__name__}: {str(exc)[:300]}\n{tb[-(12000 if deep else 1500):]}')
            self._note_repeated_panic(exc)
            if self.verbose:
                print(f'PANIC!!!! : {exc}')

    def _note_repeated_panic(self, exc):
        """The same panic over and over (a move that never lands, a target it can't reach) can
        burn the rest of the game while turns trickle by. Break the loop: forbid the square the
        failing move aims at, or walk randomly for a few steps."""
        signature = f'{type(exc).__name__}:{str(exc)[:120]}'
        if signature == self._last_panic_signature:
            self._panic_repeats += 1
        else:
            self._last_panic_signature = signature
            self._panic_repeats = 1
        if self._panic_repeats < 25:
            return
        self._panic_repeats = 0
        m = re.search(r'expected \((\d+), (\d+)\)', str(exc))
        if m is not None:
            y, x = int(m.group(1)), int(m.group(2))
            try:
                if jf_config.TEMP_FORBID:
                    # TEMP_FORBID: the moves usually fail because of our own state -- caught in a bear trap, stuck in
                    # a web, a were form overloaded -- not because of the square: a permanent forbid boxed a
                    # base2-jf25 s11 dive in on Mines 6 for 5000+ turns after it wriggled out of a bear trap
                    self.current_level().forbidden_until[y, x] = self.blstats.time + 100
                else:
                    self.current_level().forbidden[y, x] = True
            except Exception:
                pass
            self.log(f'panic loop: forbidding {(y, x)} ({signature})')
        else:
            self.log(f'panic loop: random walk ({signature})')
        self._random_walk_steps = 8

    def _random_walk(self):
        y, x = self.blstats.y, self.blstats.x
        level = self.current_level()
        options = [(ny, nx) for ny, nx in self.neighbors(y, x)
                   if level.walkable[ny, nx] and not self.monster_tracker.monster_mask[ny, nx]]
        if options:
            ny, nx = options[self.rng.randint(len(options))]
            self.direction(self.calc_direction(y, x, ny, nx))
        else:
            self.step(A.Command.SEARCH)

    def _drop_state_after_error(self):
        # An unexpected error can leave caches half-updated (e.g. the items below the agent
        # cleared but never re-read). The recovery ESC steps run update() before on_panic()
        # gets a chance to reset them, so drop them here (without stepping) to have them rebuilt.
        if self._inactivity_counter >= 199:
            # the 'turn inactivity' guard fired: the strategies loop without the game advancing
            self._pass_turn_after_error = True
        self._inactivity_counter = 0
        self._is_reading_message_or_popup = False
        self.inventory.items_below_me = None
        self.inventory.letters_below_me = None
        self.inventory.engraving_below_me = None
        self.inventory._previous_blstats = None
        self.inventory.items.on_panic()
        self.monster_tracker.on_panic()

    def main(self):
        try:
            init_finished = False
            try:
                with self.atom_operation():
                    self.step(A.Command.ESC)
                    self.step(A.Command.ESC)

                    # a new game starts on Dlvl 1's up stairs (they leave the dungeon); a dev scenario
                    # (dev/scenario.py, JF_SCENARIO) starts wherever the harness put us
                    if not self.resumed_game and not jf_scenario.active():
                        self.current_level().stair_destination[self.blstats.y, self.blstats.x] = \
                            ((Level.PLANE, 1), (None, None))  # TODO: check level num
                    try:
                        self.character.parse()
                    except Exception:
                        # a fresh agent taking over mid-game: the identity can't change, reuse it
                        prev = getattr(self, 'previous_character', None)
                        if prev is None:
                            raise
                        for field in ('role', 'race', 'alignment', 'gender', 'self_glyph'):
                            setattr(self.character, field, getattr(prev, field))
                    self.character.parse_enhance_view()
                    # self.character.parse_spellcast_view()
                    self.step(A.Command.AUTOPICKUP)
                    if 'Autopickup: ON' in self.message:
                        self.step(A.Command.AUTOPICKUP)
                    init_finished = True
            except BaseException as e:
                self.handle_exception(e)

            assert init_finished
            jf_scenario.apply(self)

            last_step = self.step_count
            inactivity_counter = 0
            forced_turns = 0
            turn_after_forced = None
            clock_cycles, clock_seen = 0, None
            while 1:
                inactivity_counter += 1
                if self.step_count != last_step:
                    inactivity_counter = 0
                # (ours) a panic loop that does take steps (ESC, ESC, retry) but never lets game time pass: the
                # inactivity rule above never fires. Sokoban games sat in 'no such food is lying here' / 'items below
                # me changed' loops until the hang watchdog ended them at full HP. 8 cycles on one turn -> pass a turn.
                t_now = getattr(getattr(self, 'blstats', None), 'time', None)
                clock_cycles = clock_cycles + 1 if t_now == clock_seen else 0
                clock_seen = t_now
                if clock_cycles >= 8:
                    self._pass_turn_after_error = True
                    clock_cycles = 0

                if self._random_walk_steps > 0:
                    self._random_walk_steps -= 1
                    try:
                        self.step(A.Command.ESC)
                        self._random_walk()
                    except BaseException as e:
                        self.handle_exception(e)
                    last_step = self.step_count
                    continue

                if inactivity_counter >= 5 or self._pass_turn_after_error:
                    try:
                        panics = sorted({p.args[0] for p in self.all_panics[-5:]})
                    except (TypeError, IndexError):
                        panics = 'UNKNOWN'

                    # The same error keeps recurring without the game advancing. Let a turn pass
                    # (so e.g. a monster in the way or a temporary status can change) instead of
                    # giving up at once, unless nothing else has advanced the game for too long.
                    if turn_after_forced is None or self.blstats.time != turn_after_forced:
                        forced_turns = 0
                    if forced_turns >= 300:
                        raise RuntimeError(f'Cyclic Panic: {panics}')
                    forced_turns += 1
                    inactivity_counter = 0
                    self._pass_turn_after_error = False
                    try:
                        self.step(A.Command.SEARCH)
                    except BaseException as e:
                        self.handle_exception(e)
                    turn_after_forced = self.blstats.time
                    last_step = self.step_count

                try:
                    try:
                        self.step(A.Command.ESC)
                        self.step(A.Command.ESC)
                        self.on_panic()
                    finally:
                        last_step = self.step_count

                    if (jf_config.PRESOKO_ARBITRATOR_V1
                            and not getattr(self, '_presoko_handed_off', False)
                            and self.current_level().dungeon_number != Level.SOKOBAN):
                        if getattr(self, '_presoko_arbitrator', None) is None:
                            from .presoko import PreSokoArbitrator
                            self._presoko_arbitrator = PreSokoArbitrator(self)
                        self._presoko_arbitrator.run_until_sokoban()

                    self.global_logic.global_strategy().run()
                    assert 0
                except BaseException as e:
                    self.handle_exception(e)
        except AgentFinished:
            pass
        finally:
            tlog = getattr(self, '_tactical_logger', None)
            if tlog is not None:
                try:
                    tlog.flush(reason='agent_main_finally')
                except Exception:  # noqa: BLE001
                    pass
            from .item_id_opportunity_audit import flush
            flush(self)
