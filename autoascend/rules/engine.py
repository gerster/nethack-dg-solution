"""Declarative Rule, RuleLayer, Tier, OrderingInvariant, and RuleTable engine.

A `RuleTable` represents the bot's top-level arbitration priority stack as plain Python
data ordered **highest-priority first** (top-to-bottom), grouped into explicit semantic
`Tier` bands.

Compilation semantics:
  - Rules inside the same `RuleLayer` are peers evaluated in declared order (a peer does
    not preempt another peer's body while it executes).
  - A higher-priority `RuleLayer` wraps every lower-priority `RuleLayer` via
    `Strategy.preempt()`, so it can interrupt lower layers mid-execution on any update tick.
  - When `trace=False` (default), `RuleTable.compile()` passes the exact underlying
    `Strategy` objects straight to `Strategy.preempt()`, keeping 100% of the C++
    `_fastgrid.make_preempt_checker` fast path and zero runtime overhead.
  - When `trace=True` (`JF_RULE_TRACE=1`), each rule emits structured `[RULE_TRACE]`
    entries (and records into `agent._rule_trace_events`) with `StateFacts.summary()`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from ..strategy import Strategy
from .facts import StateFacts


class Tier(IntEnum):
    """Explicit semantic priority bands (lower value = higher priority)."""

    OBSERVER = 0
    CRITICAL_SURVIVAL = 10
    IMMEDIATE_ACTION = 20
    TACTICAL_ESCAPE = 30
    COMBAT_SURVIVAL = 40
    COMBAT_PREP_AND_ENGAGE = 50
    SUSTENANCE_AND_ECONOMY = 60
    BRANCH_ROUTING = 70
    BASE_PLAN = 80


@dataclass(frozen=True)
class Rule:
    """Single declarative arbitration rule."""

    name: str
    tier: Tier
    factory: Callable[[Any], Optional[Strategy]]
    tags: FrozenSet[str] = field(default_factory=frozenset)
    summary: str = ''
    enabled: Optional[Callable[[Any], bool]] = None


@dataclass(frozen=True)
class RuleLayer:
    """One preemption layer containing 1+ peer rules evaluated in declared order."""

    name: str
    tier: Tier
    rules: Tuple[Rule, ...]
    continue_after_preemption: bool = True


@dataclass(frozen=True)
class OrderingInvariant:
    """Declarative priority invariant verified statically against a RuleTable.

    If `must_preempt=True`, `higher` must live in a strictly higher-priority `RuleLayer`
    than `lower` (so `higher` can interrupt `lower` mid-execution).
    If `must_preempt=False`, `higher` may either be in a strictly higher `RuleLayer` OR
    earlier in the same `RuleLayer` peer list.
    """

    id: str
    higher: str
    lower: str
    must_preempt: bool = False
    reason: str = ''


def _wrap_traced_strategy(agent: Any, layer_name: str, rule: Rule, strat: Strategy) -> Strategy:
    """Wrap `strat` to record rule activations when `JF_RULE_TRACE=1` is enabled."""
    def _traced():
        it = strat._start()
        if it is None:
            yield False
            return
        yield True
        facts = StateFacts.for_agent(agent)
        ev = {
            'turn': facts.turn,
            'step': facts.step_count,
            'layer': layer_name,
            'rule': rule.name,
            'tier': rule.tier.name,
            'hp': facts.hp,
            'hp_max': facts.hp_max,
            'hunger': facts.hunger_state,
            'level': facts.level_key,
        }
        buf = getattr(agent, '_rule_trace_events', None)
        if buf is None:
            buf = []
            agent._rule_trace_events = buf
        buf.append(ev)
        if callable(getattr(agent, 'log', None)):
            agent.log(f'[RULE_TRACE] {layer_name}/{rule.name} ({facts.summary()})')
        try:
            next(it)
            assert 0, it
        except StopIteration as e:
            return e.value

    return Strategy(_traced, config={'rule': rule.name, 'layer': layer_name, 'inner': strat.config})


class RuleTable:
    """Ordered top-to-bottom declarative arbitration table."""

    def __init__(self, layers: Sequence[RuleLayer]):
        self.layers: Tuple[RuleLayer, ...] = tuple(layers)
        self._index: dict[str, Tuple[int, int]] = {}
        self._rule_by_name: dict[str, Rule] = {}
        self._layer_by_rule: dict[str, RuleLayer] = {}
        for l_idx, layer in enumerate(self.layers):
            for r_idx, rule in enumerate(layer.rules):
                if rule.name not in self._index:
                    self._index[rule.name] = (l_idx, r_idx)
                    self._rule_by_name[rule.name] = rule
                    self._layer_by_rule[rule.name] = layer

    def all_rules(self) -> List[Rule]:
        return [rule for layer in self.layers for rule in layer.rules]

    def rules_with_tag(self, tag: str) -> List[Rule]:
        return [r for r in self.all_rules() if tag in r.tags]

    def index_of(self, rule_name: str) -> Tuple[int, int]:
        if rule_name not in self._index:
            raise KeyError(f'Unknown rule {rule_name!r}')
        return self._index[rule_name]

    def outranks(self, higher_name: str, lower_name: str) -> bool:
        """True iff `higher_name` has strictly higher priority than `lower_name`."""
        return self.index_of(higher_name) < self.index_of(lower_name)

    def can_preempt(self, higher_name: str, lower_name: str) -> bool:
        """True iff `higher_name` sits in a strictly higher preempt layer than `lower_name`."""
        return self.index_of(higher_name)[0] < self.index_of(lower_name)[0]

    def validate_invariants(
        self,
        invariants: Iterable[OrderingInvariant] = (),
        known_inversions: Iterable[str] = (),
    ) -> List[str]:
        """Return list of invariant violation messages (empty list = all valid)."""
        errors: List[str] = []
        seen_layers: set[str] = set()
        seen_rules: set[str] = set()
        prev_tier: Optional[Tier] = None

        for layer in self.layers:
            if layer.name in seen_layers:
                errors.append(f'Duplicate layer name: {layer.name!r}')
            seen_layers.add(layer.name)
            if not layer.rules:
                errors.append(f'Empty rule layer: {layer.name!r}')
            if prev_tier is not None and layer.tier < prev_tier:
                errors.append(
                    f'Non-monotonic tier ordering: layer {layer.name!r} ({layer.tier.name}) '
                    f'appears below {prev_tier.name}'
                )
            prev_tier = layer.tier
            for rule in layer.rules:
                if rule.name in seen_rules:
                    errors.append(f'Duplicate rule name: {rule.name!r}')
                seen_rules.add(rule.name)
                if rule.tier != layer.tier:
                    errors.append(
                        f'Rule {rule.name!r} tier {rule.tier.name} != layer '
                        f'{layer.name!r} tier {layer.tier.name}'
                    )

        known_set = set(known_inversions)
        seen_inv_ids: set[str] = set()
        for inv in invariants:
            if inv.id in seen_inv_ids:
                errors.append(f'Duplicate invariant id: {inv.id!r}')
            seen_inv_ids.add(inv.id)
            if inv.higher not in seen_rules:
                errors.append(f'Invariant {inv.id!r} references unknown rule {inv.higher!r}')
                continue
            if inv.lower not in seen_rules:
                errors.append(f'Invariant {inv.id!r} references unknown rule {inv.lower!r}')
                continue
            ok = self.can_preempt(inv.higher, inv.lower) if inv.must_preempt else self.outranks(inv.higher, inv.lower)
            if not ok and inv.id not in known_set:
                op = 'preempt' if inv.must_preempt else 'outrank'
                errors.append(
                    f'Invariant {inv.id!r} FAILED: {inv.higher!r} {self.index_of(inv.higher)} '
                    f'must {op} {inv.lower!r} {self.index_of(inv.lower)} ({inv.reason})'
                )
            elif ok and inv.id in known_set:
                errors.append(
                    f'Stale KNOWN_INVERSIONS entry {inv.id!r}: invariant now passes and should be removed'
                )

        unknown_known = known_set - seen_inv_ids
        for uk in sorted(unknown_known):
            errors.append(f'KNOWN_INVERSIONS references unknown invariant id: {uk!r}')

        return errors

    def compile(
        self,
        logic: Any,
        base_strategy: Strategy,
        *,
        trace: bool = False,
    ) -> Strategy:
        """Compile this top-to-bottom RuleTable into the exact nested `.preempt()` Strategy."""
        agent = logic.agent
        strategy = base_strategy
        # Apply layers bottom-up (lowest priority first, highest priority outermost)
        for layer in reversed(self.layers):
            layer_strats: List[Strategy] = []
            for rule in layer.rules:
                if rule.enabled is not None and not rule.enabled(logic):
                    continue
                built = rule.factory(logic)
                if built is None:
                    continue
                if trace:
                    built = _wrap_traced_strategy(agent, layer.name, rule, built)
                layer_strats.append(built)
            if layer_strats:
                strategy = strategy.preempt(
                    agent,
                    layer_strats,
                    continue_after_preemption=layer.continue_after_preemption,
                )
        return strategy

    def format_table(self) -> str:
        """Return a readable top-to-bottom priority table of all layers and rules."""
        lines: List[str] = []
        for l_idx, layer in enumerate(self.layers):
            lines.append(f'[{l_idx:02d}] {layer.tier.name:<22} layer={layer.name}')
            for r_idx, rule in enumerate(layer.rules):
                tags = ','.join(sorted(rule.tags))
                lines.append(f'     .{r_idx:02d} {rule.name:<34} [{tags}] {rule.summary}')
        return '\n'.join(lines)
