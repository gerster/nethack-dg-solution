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
from .item.hunger import before_hunger_prayer_meal as _before_hunger_prayer_meal
from .item.inventory import Inventory
from .level import Level
from .calm_ownership import legacy_allowed
from .monster_tracker import MonsterTracker, disappearance_mask
from .ranged_knowledge import observe as _observe_zaps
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


from .combat.agent_combat import AgentCombatMixin
from .prayer import PrayerHungerMixin
from .survival import SurvivalMixin


class Agent(PrayerHungerMixin, SurvivalMixin, AgentCombatMixin):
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
        self._env_fast_train = os.environ.get('JF_FAST_TRAIN') == '1'
        self._env_tactical_log_dir = os.environ.get('JF_TACTICAL_LOG_DIR') or ''
        self._env_path_failure_trace = os.environ.get('JF_PATH_FAILURE_TRACE') == '1'
        self._env_log_events = os.environ.get("JF_LOG_EVENTS") == "1"
        self._env_nutrition = True
        self._env_eat_trace = os.environ.get("JF_EAT_TRACE") == "1"
        self._env_escdiag = os.environ.get('JF_ESCDIAG') == '1'
        self._env_unload_debug = bool(os.environ.get('JF_UNLOAD_DEBUG'))
        self._env_arrange_fix = True
        self._env_nodig_no_hunt = False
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
        if getattr(self, 'blstats', None) is not None:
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
            if getattr(self, '_friday13_unluck', False):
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
        if self.message and getattr(self, 'blstats', None) is not None:
            for message, amount in self._BAD_LUCK_MSGS:
                if message == 'You feel guilty' and pet_guilt in self.message:
                    continue
                if message in self.message and getattr(self, '_bad_luck_seen', None) != (self.blstats.time, message):
                    self._bad_luck_seen = (self.blstats.time, message)
                    self.add_bad_luck(amount, message)
            m_low = self.message.lower()
            if ('looking glass' in m_low or 'mirror' in m_low) and 'shatter' in m_low and \
                    getattr(self, '_bad_luck_seen', None) != (self.blstats.time, 'mirror shatter'):
                self._bad_luck_seen = (self.blstats.time, 'mirror shatter')
                self.add_bad_luck(2, 'mirror shatter')
        if getattr(self, '_friday13_unluck', False):
            sm_low = (self.single_message or self.message or '').lower()
            # pray.c:1699,1706,1733,1740,1774 & dothrow.c:1825: public Luck-restoring receipts
            if any(k in sm_low for k in (
                'seems mollified', 'feeling of reconciliation', 'hopeful feeling',
                'four-leaf clover', 'gratefully accepts',
            )):
                if getattr(self, 'blstats', None) is not None:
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
        if last != t - 1:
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
        if not hasattr(self, '_soko_lightning_retreat'):
            from .combat.soko_lightning_retreat import LightningRetreat
            self._soko_lightning_retreat = LightningRetreat()
        self._soko_lightning_retreat.observe(observation)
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
        if getattr(self, 'blstats', None) is not None and self.prayer_failed and not getattr(self, '_public_divine_anger', False) and ('seems mollified' in (self.single_message or '') or
                 'feeling of reconciliation' in (self.single_message or '')):
            self.prayer_failed = False
            self._luck_penalty_until = -1
            if getattr(self, '_friday13_unluck', False):
                t_f13 = int(self.blstats.time)
                self._friday13_luck_safe_until = max(
                    getattr(self, '_friday13_luck_safe_until', -1),
                    ((t_f13 // 600) + 1) * 600,
                )
            else:
                self._friday13_unluck = False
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
        if getattr(self, 'blstats', None) is not None and getattr(self, 'inventory', None) is not None:
            try:
                self._regen_watch()
            except Exception:  # noqa: BLE001 -- observation only
                pass
        # SHOP_RULES (shk.c): usage fees and gold picked up in a shop are debt (eshk->debit); leaving with it is robbery
        if self.message:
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
        self._observe_prayer_misfortune()
        if self.message and any(m in self.message for m in self._TIMEOUT_ZERO_MSGS) and getattr(self, 'blstats', None) is not None:
            if getattr(self, '_prayer_timeout_zero_turn', None) != self.blstats.time:
                self._prayer_timeout_zero_turn = self.blstats.time
                self._luck_penalty_until = -1
                self.log('PRAYER timeout is 0 (sacrifice message): prayer safe')
        if self.message and 'Use my gift wisely' in self.message and getattr(self, 'blstats', None) is not None:
            # NetHack 3.6.7 pray.c:1409 (dosacrifice): granting an artifact gift sets u.ublesscnt = rnz(300).
            # Reset last_prayer_turn and clear any stale zero-timeout signal so the next prayer doesn't smite us.
            if self.last_prayer_turn != self.blstats.time:
                self.last_prayer_turn = self.blstats.time
                self._prayer_timeout_zero_turn = None
                self.log(f'PRAYER timeout reset by sacrifice gift (pray.c:1409) at t={self.blstats.time}')
        if getattr(self, '_env_log_events', False):
            self._log_events()
        elif self.message and hasattr(self, 'blstats'):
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

        if getattr(self.env, 'native_interface_enabled', False):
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
        elif (not getattr(self.env, 'native_interface_enabled', False) and getattr(self, 'inventory', None) is not None):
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
                    (power.wish_text(self, purpose, ask=True))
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
            if 'Shall I remove your' in self.single_message:
                self.type_text('n')
                return
            # Dlvl 1's up stairs leave the dungeon and end the game (a jf11 agent that took over mid-game
            # hadn't recorded them, explored them as unknown stairs and said 'y': score 0.018 at T875)
            # (ours) JF_EAT_SATIATED: eat.c lesshungry(): a meal begun Satiated chokes at 2000 nutrition; at 1500 the game
            # asks this -- stopping is always safe (the corpse stays, partly eaten)
            if 'Continue eating?' in self.single_message:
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
            if 'Really attack' in self.single_message and not ('dwarf' in self.single_message):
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
        if not name:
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
                    if self.glyphs[y, x] != corpse_glyph:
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
                if not self.global_logic.dive.diving:
                    recorded += self._track_kill_positions(mname, level, recorded)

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
        if not corpses:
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
        cached = getattr(self, '_update_level_gflags_cache', None)
        if cached is not None and cached[0] == True:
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
        self._update_level_gflags_cache = (True, fl)
        return fl

    def _get_update_level_uflags(self):
        cached = getattr(self, '_update_level_uflags_cache', None)
        if cached is not None and cached[0] == True:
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
        self._update_level_uflags_cache = (True, fl)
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
            want_sess = bool(not self.character.prop.hallu)
            fused = fg.update_level_fused(
                self.glyphs, specials, pm,
                level.walkable, level.seen, level.objects,
                level.item_count, level.item_disagreement_counter,
                vg, vp,
                self._get_update_level_uflags(), True,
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
            self._update_level_sessile(level, _fused_hits=sess_hits if want_sess else ())
            self._update_pit_state()
            self._update_web_state()
            self._update_beartrap_state()
            if 'You read:' in msg and utils.engraving_could_be(msg.split('You read:', 1)[1].strip(' ".'), 'Closed for inventory'):
                level.__dict__.setdefault('closed_shop_signs', set()).add((bl.y, bl.x))

            for y, x in altar_coords:
                if (y, x) not in level.altars:
                    level.altars[y, x] = Character.UNKNOWN

            first_visit = not level.was_on[bl.y, bl.x]
            level.was_on[bl.y, bl.x] = True
            if first_visit:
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
                gflags, True,
            )
        else:
            # (2026-10-09) sinks were never mapped (not walkable, absent from level.objects): SINK_RING_ID never saw one
            mask = utils.isin(self.glyphs, G.FLOOR, G.STAIR_UP, G.STAIR_DOWN, G.DOOR_OPENED, G.TRAPS,
                              G.ALTAR, G.FOUNTAIN, *((G.SINK,)))
            level.walkable[mask] = True
            level.seen[mask] = True
            level.objects[mask] = self.glyphs[mask]

            mask = utils.isin(self.glyphs, G.MONS, G.PETS, G.BODIES, G.OBJECTS, G.STATUES)
            level.seen[mask] = True
            level.walkable[mask & (level.objects == -1)] = True
            # B12 (disc17 s10279, 54k turns in a closet): a door remembered closed but now showing an object can't be closed
            # any more (objects never lie in a closed doorway or a wall) -- opened, broken or dug; forget it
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
        self._update_level_sessile(level)
        self._update_pit_state()
        self._update_web_state()
        self._update_beartrap_state()
        # (2026-10-10) ANGRY_SHK_AVOID: 'You hear someone cursing shoplifters' = an angry shopkeeper on this level (here
        # because a kicked locked door was his): disc138 s43252 walked into his shop 150 turns later, dead in 2 turns
        if 'You read:' in (self.message or '') and utils.engraving_could_be(self.message.split('You read:', 1)[1].strip(' ".'), 'Closed for inventory'):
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
        if first_visit:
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
        if getattr(self, 'glyphs', None) is not None:
            self._attack_ctx = (self.blstats.time, target, direction, (self.blstats.y, self.blstats.x),
                                self.glyphs.copy())

    def melee_attack(self, y, x):
        if self._is_floating_eye_at(y, x):
            self.log('FLOATING_EYE melee veto: explicit target')
            return False
        bl = self.blstats
        if (bl.hitpoints < bl.max_hitpoints / 7 or bl.hitpoints < 6) and utils.any_in(self.glyphs, G.SWALLOW):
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
            if '_nut' in self.__dict__:
                # NetHack 3.6.7 uhitm.c: initiating a melee swing drains 1 extra nutrition
                # (unless a peaceful attack prompt was declined).
                m = self.message or ''
                if 'Really attack' not in m and any(
                        k in m for k in ('You hit', 'You miss', 'You kill', 'You destroy',
                                         'You strike', 'You barely miss', 'You swing', 'You attack')):
                    self._nut['est'] -= 1.0
        return True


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
            non_melee = ('In what direction?' in (self.single_message or self.message or ''))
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
        if x is not None and self.glyphs[y, x] in G.DOOR_CLOSED and (utils.engraving_could_be(self.inventory.engraving_below_me or '', 'Closed for inventory') or
                 any(max(abs(sy - y), abs(sx - x)) <= 1
                     for sy, sx in self.current_level().__dict__.get('closed_shop_signs', ()))):
            lv = self.current_level()
            lv.forbidden_until[y, x] = self.blstats.time + 100000
            self.log(f'SHOP closed for inventory: not kicking the door at {(y, x)}; the door is off limits')
            raise AgentPanic('closed shop door')
        # (2026-10-10, docs/soko_zoo.md #2) QUIET_UNLOCK: a kick wakes everything nearby (dokick.c wake_nearby) -- the
        # Sokoban zoo woke at once, a pyrolisk took 92 -> 25 HP; a key / lock pick / credit card opens the door
        # silently (lock.c pick_lock, a few turns). Locked doors are only kicked when we carry none.
        if x is not None and self.glyphs[y, x] in G.DOOR_CLOSED:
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
        if lv.dungeon_number == Level.SOKOBAN and (expected_y, expected_x) != (self.blstats.y, self.blstats.x) and nh.glyph_is_object(int(self.glyphs[expected_y, expected_x])) and self.blstats.time - getattr(lv, '_terrain_holes_t', -999) >= 20:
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
            elif n + 1 >= 20:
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
        if self.current_level().dungeon_number == Level.SOKOBAN and (expected_y != self.blstats.y or expected_x != self.blstats.x) and self.global_logic.soko_boulders()[expected_y, expected_x]:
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
                elif 'is in the way' in (self.message or '') and (self.message or '').startswith('You stop.'):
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
                elif "doesn't seem to move" in (self.message or ''):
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
        if not self.has_free_hand():
            return False
        if (self.blstats.y, self.blstats.x) == self._forbidden_engrave_position:
            return False
        # engrave.c:971-978: dust cannot overwrite an existing BURN/ENGRAVE message; retrying dust
        # on the same tile wastes another combat turn and triggers 'ELBERETH failed 2x'.
        mat_ref = getattr(self, '_last_engrave_material_refusal', None)
        if mat_ref is not None:
            lv_k = self.current_level().key() if callable(getattr(self.current_level(), 'key', None)) else None
            if lv_k is not None and mat_ref == (lv_k, int(self.blstats.y), int(self.blstats.x)) and self._elbereth_wand() is None:
                return False
        return True

    def _elbereth_wand(self, *, allow_wand=True):
        """(ours) JF_ELBERETH_BURN: a known, non-empty permanent engraving implement (athame, fire, Sokoban
        digging, or emergency lightning). engrave.c:749-795,819-826,1055,1084-1086: uncursed/blessed athame
        and WAN_DIGGING/WAN_FIRE/WAN_LIGHTNING write ENGRAVE/BURN in 1 turn with 0% dust-typo chance and
        resist monster-hit smudging (wipe_engr_at)."""
        if self.character.prop.blind:
            return None
        # Priority 1 (0 charges, works everywhere, even for calm item-testing): uncursed/blessed athame > -3
        for i in self.inventory.items:
            if (i.is_weapon() and i.is_unambiguous() and i.object.name == 'athame'
                    and i.status in (Item.UNCURSED, Item.BLESSED)
                    and (i.enchantment is None or i.enchantment > -3)):
                return i
        if not allow_wand or getattr(self, '_engrave_no_wand', False):
            return None
        # Priority 2: fire wand, Sokoban digging wand (dig.c:222,582 forbids digging down in Sokoban),
        # and emergency lightning (<50% HP, blinds rnd(50) turns).
        names = ('fire',)
        if (self.current_level().dungeon_number == Level.SOKOBAN
                and jf_config.SOKO_DIG_WAND_ELBERETH_V1):
            # In Sokoban, prefer digging over fire so fire charges remain available for combat rays too
            names = ('digging', 'fire')
        emergency_hp = self.blstats.hitpoints < 0.5 * self.blstats.max_hitpoints
        if emergency_hp:
            names = names + ('lightning',)
        for name in names:
            for i in self.inventory.items:
                if i.is_wand() and i.is_unambiguous() and i.object.name == name and \
                        not self.inventory.is_known_empty(i) and i.comment != 'EMPT' and \
                        (emergency_hp or i.status != Item.CURSED) and \
                        not (i.uses and ':' in i.uses and i.uses.split(':')[1].isdigit() and
                             int(i.uses.split(':')[1]) <= 0):
                    return i
        return None

    def engrave(self, text, *, allow_wand=True):
        if allow_wand:
            return self._engrave_with_retries(text)
        prev = getattr(self, '_engrave_no_wand', False)
        self._engrave_no_wand = True
        try:
            return self._engrave_with_retries(text)
        finally:
            self._engrave_no_wand = prev

    def _engrave_with_retries(self, text):
        """(2026-09-30) wrapper: an Elbereth that doesn't come out right under attack is not retried forever -- Luna
        autopsies q18esc s10289/10294/10296/10300: re-engraving next to attacking monsters (gargoyle, shark, fire
        ants), each try garbled ('El??'), a free turn of hits every time, dead."""
        ret = self._engrave_impl(text)
        # (2026-10-09) engrave.c:1055 -- each dust character has a 1/25 typo chance: (24/25)^8 = 72% come out right
        # ('El<ereth', 'ElberPth' in the disc83 Sokoban deaths, then the bot meleed from the useless square). When the
        # fight is predicted lost (losing_fight), rewrite at once, up to 3 tries in all (~98%).
        if text == 'Elbereth' and (self.inventory.engraving_below_me or '').lower() == 'elbereth':
            self._elbereth_engraved_t = int(self.blstats.time)
            self._elbereth_engraved_hp = int(self.blstats.hitpoints)
        if text == 'Elbereth':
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
                if (adj and ret and self.losing_fight()):
                    hp_low_3rd = bl.hitpoints * 5 < bl.max_hitpoints * 2
                    if not hp_low_3rd and bl.hitpoints * 5 < bl.max_hitpoints * 3:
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
                if adj and ret and cap < 6:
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
                if text == 'Elbereth' and (self.inventory.engraving_below_me or '').lower() == 'elbereth':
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

            wand_empty_turn_spent = False
            with self.atom_operation():
                self.step(A.Command.ENGRAVE, wgen())
                _wmsg = self.message or ''
                if 'Nothing happens' in _wmsg or 'too worn out' in _wmsg:
                    self.inventory.mark_empty(wand)
                    wand_empty_turn_spent = True
                refresh_engraving()
            self.log(f'ELBERETH engraved with {wand.text!r}: ok={ret} msg={(self.message or "")[:80]!r}')
            if ret:
                if wand.object.name in ('fire', 'lightning', 'digging', 'athame'):
                    self._burned_elbereth = (self.current_level().key(), self.blstats.y, self.blstats.x)
                self.stats_logger.log_event('elbereth_write')
                return ret
            if wand_empty_turn_spent:
                # engrave.c:814: worn-out wand already spent 1 full combat turn; return immediately so
                # emergency healing/prayer can act before spending a 2nd attacked turn on dust engraving.
                return False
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

        trap_mask = 0
        if self._last_turn - self._allow_walking_through_traps_turn > 50:
            trap_mask = 2
        else:
            dive = self.global_logic.dive
            exits_ok = dive.diving and not (dive.climbing())
            trap_mask = 4 if exits_ok else (4 | 8)

        if (use_fg
                and self.glyphs.flags.c_contiguous and level.walkable.flags.c_contiguous
                and level.objects.flags.c_contiguous and self.monster_tracker.peaceful_monster_mask.flags.c_contiguous
                and level.forbidden.flags.c_contiguous and level.forbidden_until.flags.c_contiguous
                and level.petrify_until.flags.c_contiguous):
            bflags = self._get_bfs_bflags()
            walkable = utils._FG.bfs_build_walkable(
                self.glyphs, level.walkable, level.objects,
                self.monster_tracker.peaceful_monster_mask, level.forbidden,
                level.forbidden_until, level.petrify_until, bflags,
                int(self.blstats.time), True,
                bool(self.inventory.items.gloves is None),
                bool(_allow_boulders), int(trap_mask),
            )
            if (not _allow_boulders and level.dungeon_number == Level.SOKOBAN):
                walkable &= ~self.global_logic.soko_boulders()
            if level.dungeon_number == Level.SOKOBAN:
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
            if level.dungeon_number == Level.SOKOBAN:
                boulders = boulders | self.global_logic.soko_boulders()   # remembered under monsters
            if _allow_boulders:
                boulders = np.zeros_like(boulders)
            walkable = level.walkable & ~boulders & \
                       ~self.monster_tracker.peaceful_monster_mask & \
                       ~level.forbidden
            walkable &= ~(level.forbidden_until > self.blstats.time)
            if self.inventory.items.gloves is None:
                walkable &= ~(level.petrify_until > self.blstats.time)
            # (bug fix 2026-09-29) SOKO_HOLE_MEMORY: a Sokoban hole under dropped items shows the items, not '^' -- sok1 s10029
            # fell through one right after a gold golem died on it and lost its plan. Remember holes until seen filled.
            if level.dungeon_number == Level.SOKOBAN:
                holes = level.__dict__.setdefault('soko_holes', set())
                for hy, hx in zip(*utils.isin(self.glyphs, G.TRAPS).nonzero()):
                    holes.add((int(hy), int(hx)))
                for hy, hx in list(holes):
                    g = self.glyphs[hy, hx]
                    if g in G.FLOOR or g in G.BOULDER:   # plugged (floor) or a boulder sitting in it
                        holes.discard((hy, hx))
                    elif (hy, hx) != (y, x):
                        walkable[hy, hx] = False

            if trap_mask == 2:
                walkable &= ~utils.isin(level.objects, G.TRAPS)
            elif trap_mask == 4:
                walkable &= ~utils.isin(level.objects, self.UNSAFE_TRAPS)
            elif trap_mask == (4 | 8):
                walkable &= ~utils.isin(level.objects, self.UNSAFE_TRAPS | self.LEVEL_EXIT_TRAPS)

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
        if level.sessile:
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
        if self.current_level().intact_doors.any():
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
        if n >= 8 or bl.gold < need or self.character.prop.polymorph or self.hostile_near(6) or self.blstats.time < getattr(self, '_protection_wait', -1):
            yield False
        pri = []
        pm_bp = self.monster_tracker.peaceful_monster_mask
        if pm_bp is not None and pm_bp.any():
            for py_, px_ in zip(*pm_bp.nonzero()):
                g_id = int(self.glyphs[py_, px_])
                if MON.is_monster(g_id):
                    pm_obj = MON.permonst(g_id)
                    if getattr(pm_obj, 'mname', '') in ('aligned priest', 'high priest'):
                        pri.append((g_id, int(py_), int(px_), pm_obj))
        if not pri:
            yield False
        dis = self.bfs()
        pri = [m for m in pri if any(dis[y, x] != -1 for y, x in self.neighbors(m[1], m[2], shuffle=False))]
        if not pri:
            yield False
        yield True
        m = pri[0]
        if not utils.adjacent((bl.y, bl.x), (m[1], m[2])):
            pos0 = (int(bl.y), int(bl.x))
            try:
                self.go_to(m[1], m[2], stop_one_before=True)
            except (AgentPanic, AssertionError):
                pass
            if (int(self.blstats.y), int(self.blstats.x)) == pos0:
                self._protection_wait = self.blstats.time + 30
            return
        self._protection_wait = self.blstats.time + 30
        self._offer_amount = need
        ac0 = bl.armor_class
        with self.atom_operation():
            self.step(A.Command.CHAT)
            self.direction(m[1], m[2])
        msg = self.message or ''
        self._offer_amount = None
        if 'rewarded for thy devotion' in msg:
            self._protection_bought = n + 1
            if self.blstats.gold >= 400 * self.blstats.experience_level:
                self._protection_wait = self.blstats.time + 2
        self.log(f'PROTECTION offered {need} (gold was {bl.gold}, AC {ac0} -> {self.blstats.armor_class}): {msg[:90]!r}')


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
                    self._non_melee_direction_active = True
                    try:
                        self.direction(self.calc_direction(py, px, py + dy, px + dx))
                    finally:
                        self._non_melee_direction_active = False
                    if self.cursor_pos == (py, px):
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
        if lv.dungeon_number == Level.SOKOBAN and not self.in_atom_operation and self.blstats.time - getattr(lv, '_terrain_holes_t', -999) >= 50:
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
                self.current_level().forbidden_until[y, x] = self.blstats.time + 100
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
