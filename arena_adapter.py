from __future__ import annotations

import contextlib
import ctypes
import math
import os
import queue
import threading
import time
import traceback
from collections.abc import Mapping
from typing import Any

import nle.nethack as nh
from autoascend import agent as autoascend_agent
from autoascend import jf_config
from autoascend.item_id_limits import DEEPSEEK_HANDOFF_TIMEOUT
from autoascend import jf_log

_ACTIONS = tuple(nh.ACTIONS)
_ACTION_TO_INDEX = {int(action): index for index, action in enumerate(_ACTIONS)}
_ADVISOR_WAIT_MARGIN = 0.5


def _finite_nonnegative(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value >= 0)


def _positive_finite(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def _deepseek_advisor_enabled():
    return (getattr(jf_config, 'ITEM_ADVISOR_PROVIDER', 'anthropic') == 'deepseek'
            or (getattr(jf_config, 'GEMINI_ITEM_ID', False)
                and getattr(jf_config, 'ITEM_ID_PROVIDER', None) == 'deepseek'))


def _configured_advisor_timeout():
    # Item-ID publishes the same bounded deadline/wait receipts as the broad
    # advisor, but has its own enable/provider flags and fixed request timeout.
    if (getattr(jf_config, 'GEMINI_ITEM_ID', False)
            and getattr(jf_config, 'ITEM_ID_PROVIDER', None) == 'deepseek'):
        return DEEPSEEK_HANDOFF_TIMEOUT
    value = getattr(jf_config, 'DEEPSEEK_TIMEOUT', None)
    return float(value) if _positive_finite(value) else None


class AgentHang(autoascend_agent.AgentPanic):
    """Injected into an agent thread that stopped producing actions (a livelock)."""


def _copy_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    copied: dict[str, Any] = {}
    for key, value in observation.items():
        copy = getattr(value, "copy", None)
        copied[key] = copy() if callable(copy) else value
    return copied


def _action_index(action: Any) -> int:
    try:
        return _ACTION_TO_INDEX[int(action)]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"AutoAscend produced invalid action {action!r}") from error


def _raise_in_thread(thread: threading.Thread, exc_type: type) -> bool:
    ident = thread.ident
    if ident is None:
        return False
    res = ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), ctypes.py_object(exc_type))
    if res > 1:  # affected more than one thread: undo
        ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(ident), None)
        return False
    return res == 1


class ArenaEnvAdapter:
    """Minimal env-like object for AutoAscend.

    AutoAscend's blocking env.step(action) call is translated into one action returned from
    Bot.act(...), then resumed when the arena supplies the next observation.
    """

    def __init__(self) -> None:
        self._actions: queue.Queue[Any] = queue.Queue(maxsize=1)
        self._observations: queue.Queue[Mapping[str, Any] | None] = queue.Queue(maxsize=1)
        self._closed = threading.Event()
        self.native_interface_enabled = False
        self._native_current = None
        self._native_binding = None

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, dict[str, Any]]:
        if self._closed.is_set():
            raise autoascend_agent.AgentFinished()
        if self._native_binding is not None:
            expected, intended = self._native_binding
            self._native_binding = None
            if expected != self.native_request() or int(action) != intended:
                raise ValueError('Stale native request or wrong bound action')
        self._actions.put(action)
        observation = self._observations.get()
        if observation is None or self._closed.is_set():
            raise autoascend_agent.AgentFinished()
        from native_interface.transport import decode
        request = decode(observation)
        if self.native_interface_enabled and request is None:
            raise ValueError('Native interface disappeared during game')
        self.native_interface_enabled = request is not None
        self._native_current = request
        return _copy_observation(observation), 0.0, False, {}

    def native_request(self):
        import copy
        if self._native_current is None:
            raise ValueError('No public native request delivered')
        return copy.deepcopy(self._native_current)

    def bind_native_input(self, expected, action):
        if self._native_binding is not None or expected != self.native_request():
            raise ValueError('Stale or overlapping native binding')
        self._native_binding = (self.native_request(), int(action))

    def next_action_index(self, timeout: float) -> int:
        action = self._actions.get(timeout=timeout)
        return _action_index(action)

    def provide_observation(self, observation: Mapping[str, Any]) -> bool:
        if self._closed.is_set():
            return False
        try:
            self._observations.put_nowait(observation)
        except queue.Full:
            return False
        return True

    def close(self) -> None:
        self._closed.set()
        with contextlib.suppress(queue.Full):
            self._observations.put_nowait(None)

    def debug_tiles(self, *args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[None]:
        return contextlib.nullcontext()

    def debug_log(self, *args: Any, **kwargs: Any) -> contextlib.AbstractContextManager[None]:
        # (ours) JF_STACK_TRACE='t0-t1': keep the strategy stack so agent.step can log who moves
        if not os.environ.get("JF_STACK_TRACE"):
            return contextlib.nullcontext()
        return self._dbg_push(kwargs.get('txt', args[0] if args else '?'))

    @contextlib.contextmanager
    def _dbg_push(self, txt):
        stack = self.__dict__.setdefault('dbg_stack', [])
        stack.append(txt)
        try:
            yield
        finally:
            stack.pop()


class AutoAscendDriver:
    """Runs AutoAscend in a thread and keeps it alive for the whole episode.

    - The first action after a (re)start may include a cold numba JIT compile, so it gets
      ``action_timeout`` (just under the arena's 120s hang guard).
    - Afterwards an action that takes longer than ``hang_timeout`` is treated as a livelock:
      an AgentHang panic is injected into the agent thread, which recovers like any panic.
    - If the thread still does not answer, or dies, a fresh agent takes over the same game.
    Every fallback returns ESC, which is always a legal, harmless action.
    """

    # `nethackers eval` kills the whole batch after 3600 s per wave: one runaway episode would void
    # every score. Past this budget the driver only sends ESC, so NLE's no-progress cutoff ends the
    # game within seconds and the progress reached so far is kept.
    WALL_BUDGET_SECONDS = int(os.environ.get("JF_WALL_BUDGET", 20 * 60))   # (ours) was 50 min; normal games take 3-5 min

    # Timing: the arena kills a bot (and zeroes the episode) when one act() takes over 120 s.
    # Only the episode's first action may need a cold numba JIT compile (up to FIRST_ACTION_TIMEOUT);
    # afterwards the worst case is HANG + RECOVER + RESTART = 20 + 5 + 20 = 45 s. The hang threshold
    # stays well above slow-but-legit actions under CPU contention (p99 of per-episode max ~16 s,
    # mostly the cold first action), so it only fires on real livelocks.
    FIRST_ACTION_TIMEOUT = 100.0
    RECOVER_TIMEOUT = 5.0
    RESTART_TIMEOUT = 20.0

    def __init__(self, action_timeout: float = 100.0, hang_timeout: float = 20.0) -> None:
        self._action_timeout = action_timeout
        self._hang_timeout = hang_timeout
        self._warm = False  # set once any agent in this process produced an action
        self._episode_start = time.monotonic()
        self._gave_up = False
        self._env: ArenaEnvAdapter | None = None
        self._agent: autoascend_agent.Agent | None = None
        self._thread: threading.Thread | None = None
        self._thread_error: str | None = None
        self._sent_first_action = False
        self._restarts = 0
        self._fallback_action = _ACTION_TO_INDEX[int(autoascend_agent.A.Command.ESC)]
        self._advisor_wait_total = 0.0
        self._advisor_wait_agent = None
        self._advisor_wait_seen = 0.0

    def reset(self, initial_observation: Mapping[str, Any]) -> None:
        del initial_observation
        self.close()
        self._restarts = 0
        self._episode_start = time.monotonic()
        self._gave_up = False
        self._advisor_wait_total = 0.0
        self._advisor_wait_agent = None
        self._advisor_wait_seen = 0.0
        self._start(fresh_game=True)

    def _start(self, fresh_game: bool) -> None:
        previous = self._agent
        self._thread_error = None
        self._sent_first_action = False
        self._env = ArenaEnvAdapter()
        self._agent = autoascend_agent.Agent(self._env, panic_on_errors=True)
        self._agent.resumed_game = not fresh_game
        if not fresh_game and previous is not None:
            self._agent.previous_character = previous.character
        self._thread = threading.Thread(target=self._run_agent, args=(self._agent,), name="autoascend",
                                        daemon=True)
        self._thread.start()

    def _restart(self, reason: str) -> None:
        jf_log.log(f"DRIVER restart #{self._restarts + 1}: {reason}")
        if self._env is not None:
            self._env.close()
        old = self._thread
        if old is not None and old.is_alive():
            _raise_in_thread(old, SystemExit)  # a livelocked thread would keep burning CPU
        self._restarts += 1
        self._start(fresh_game=False)

    def _advisor_wait_seconds(self) -> float:
        """Cumulative bounded actual DeepSeek request wait for this game."""
        if not (_deepseek_advisor_enabled() or getattr(self._agent,'_decision1_wait_accounted',False)):
            return 0.0
        agent = self._agent
        if agent is None:
            return self._advisor_wait_total
        value = getattr(agent, '_advisor_wait_seconds', 0.0)
        if not _finite_nonnegative(value):
            value = 0.0
        value = float(value)
        if agent is not self._advisor_wait_agent:
            self._advisor_wait_agent = agent
            self._advisor_wait_seen = 0.0
            self._advisor_wait_total += value
        elif value > self._advisor_wait_seen:
            self._advisor_wait_total += value - self._advisor_wait_seen
        self._advisor_wait_seen = max(self._advisor_wait_seen, value)
        return self._advisor_wait_total

    def _trusted_advisor_deadline(self, now: float) -> float | None:
        if not _deepseek_advisor_enabled() or self._agent is None:
            return None
        deadline = getattr(self._agent, '_advisor_request_deadline', None)
        if not _positive_finite(deadline) or deadline <= now:
            return None
        timeout = _configured_advisor_timeout()
        if timeout is None or deadline - now > timeout + _ADVISOR_WAIT_MARGIN:
            return None
        return float(deadline)

    def _decision1_service_deadline(self, now):
        if self._agent is None:
            return None
        value = getattr(self._agent, '_decision1_service_deadline', None)
        if _positive_finite(value) and now < value <= now+90.5:
            return float(value)
        finished = getattr(self._agent, '_decision1_service_finished', None)
        if _positive_finite(finished) and now < finished+5.:
            return float(finished+5.)
        return None

    def _await_advisor_deadline(self):
        # A renewable, bounded service lease is distinct from native livelock.
        # Re-read it rather than injecting AgentHang at the old attempt deadline.
        while True:
            now = time.monotonic()
            service = self._decision1_service_deadline(now)
            deadline = service or self._trusted_advisor_deadline(now)
            if deadline is None:
                return None
            try:
                return self._env.next_action_index(timeout=(min(5.,deadline+_ADVISOR_WAIT_MARGIN-now)
                    if service is not None else deadline+_ADVISOR_WAIT_MARGIN-now))
            except queue.Empty:
                if service is None:
                    return None
                # A stale/cleared service lease cannot mask a native hang.

    def trusted_advisor_finished(self, now: float) -> float | None:
        if not _deepseek_advisor_enabled() or self._agent is None:
            return None
        if _configured_advisor_timeout() is None:
            return None
        if getattr(self._agent, '_advisor_request_deadline', None) is not None:
            return None
        finished = getattr(self._agent, '_advisor_request_finished', None)
        if not _positive_finite(finished):
            return None
        if finished > now + _ADVISOR_WAIT_MARGIN:
            return None
        return float(finished)

    def act(self, observation: Mapping[str, Any]) -> int:
        try:
            return self._act(observation)
        except Exception:
            jf_log.log("DRIVER error: " + traceback.format_exc(limit=5))
            return self._fallback_action

    def _act(self, observation: Mapping[str, Any]) -> int:
        if self._env is None or self._gave_up:
            return self._fallback_action
        now = time.monotonic()
        if now - self._episode_start - self._advisor_wait_seconds() > self.WALL_BUDGET_SECONDS:
            jf_log.log("DRIVER wall-clock budget exhausted: ending the episode")
            self._gave_up = True
            self.close()
            return self._fallback_action
        if self._thread is None or not self._thread.is_alive() or self._thread_error is not None:
            if self._restarts >= 50:
                return self._fallback_action
            self._restart(f"agent thread died: {(self._thread_error or '')[-500:]}")
        if self._sent_first_action and not self._env.provide_observation(observation):
            self._restart("observation not accepted")
        if not self._sent_first_action:
            timeout = self.RESTART_TIMEOUT if self._warm else self._action_timeout
        else:
            timeout = self._hang_timeout
        try:
            action = self._env.next_action_index(timeout=timeout)
        except queue.Empty:
            advisor_action = self._await_advisor_deadline()
            if advisor_action is not None:
                self._sent_first_action = True
                self._warm = True
                return advisor_action
            if not self._sent_first_action:
                return self._fallback_action
            # livelock: interrupt the agent thread and give it a moment to recover
            jf_log.log("DRIVER hang: injecting AgentHang")
            if self._thread is not None:
                _raise_in_thread(self._thread, AgentHang)
            try:
                action = self._env.next_action_index(timeout=self.RECOVER_TIMEOUT)
            except queue.Empty:
                self._restart("agent did not recover from hang")
                try:
                    action = self._env.next_action_index(timeout=self.RESTART_TIMEOUT)
                except queue.Empty:
                    return self._fallback_action
                self._sent_first_action = True
                return action
            # the recovered agent's ESC answers the observation it already has
        self._sent_first_action = True
        self._warm = True
        return action

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
        # Closing the observation queue wakes Agent.main's finally block.
        # Its daemon must finish terminal receipts before the worker process
        # exits; clearing the handle alone can leave a partially written audit.
        thread = self._thread
        if thread is not None and thread is not threading.current_thread() and thread.is_alive():
            thread.join(timeout=2.0)
            if thread.is_alive():
                jf_log.log('DRIVER terminal agent still running after close grace; final audit may be incomplete')
        self._env = None
        self._agent = None
        self._thread = None

    @property
    def thread_error(self) -> str | None:
        return self._thread_error

    def _run_agent(self, agent: autoascend_agent.Agent) -> None:
        try:
            agent.main()
        except autoascend_agent.AgentFinished:
            pass
        except BaseException:
            if agent is self._agent:
                self._thread_error = traceback.format_exc(limit=20)[-8_000:]
