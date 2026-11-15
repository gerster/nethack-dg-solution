"""Bounded native route/exploration skills without the legacy tour policy.

Stair admission/commands reuse CalmNavigation's public source-backed physical
guards (NetHack3.6.7 do.c:940-946,1095-1137). No XP/training destination gate.
"""
from dataclasses import asdict, dataclass
from autoascend.calm_navigation import CalmNavigation
from autoascend.level import Level
from .loot import boundary, public_binding


@dataclass(frozen=True)
class RouteOperation:
    id: str
    kind: str
    target: tuple | None
    direction: str | None
    destination: tuple | None
    binding: str

    def public(self):
        return asdict(self)


class NavigationAdapter:
    def __init__(self, agent, loot, journal):
        self.agent, self.loot, self.journal = agent, loot, journal
        self.physical = CalmNavigation(agent.global_logic)
        self.no_input = set()
        self.pending_stair = None

    def observe(self):
        a = self.agent
        binding = public_binding(a)
        stairs = self.physical.proposals()
        operations = {}
        if self.loot.ready() and a.current_level().dungeon_number != Level.SOKOBAN:
            for stair in stairs:
                y, x = stair['target']
                oid = f'stair:{y}:{x}:{stair["direction"]}'
                operations[oid] = RouteOperation(oid, 'stair', tuple(stair['target']), stair['direction'],
                    None if stair['known_destination'] is None else tuple(stair['known_destination']), binding)
            explore = a.exploration.explore1(gather_items=False, check_altar_alignment=False)
            if explore.check_condition():
                operations['explore_floor'] = RouteOperation('explore_floor', 'explore', None, None, None, binding)
            operations['search_here'] = RouteOperation('search_here', 'search', None, None, None, binding)
        operations = {k:v for k,v in operations.items() if (binding, k) not in self.no_input}
        graph = []
        for key, level in sorted(a.levels.items()):
            graph.append(dict(level=list(map(int, key)), stairs=[dict(position=list(map(int, pos)),
                destination=None if dest is None else list(map(int, dest[0])))
                for pos, dest in sorted(level.get_stairs(all=True).items())]))
        return dict(binding=binding, stairs=stairs, known_graph=graph,
                    pending_stair=self.pending_stair,
                    current_floor=dict(known_walkable=int(a.current_level().walkable.sum()),
                                       visited_known=int((a.current_level().walkable & a.current_level().was_on).sum())),
                    operations={k:v.public() for k,v in operations.items()},
                    limits='Explore is a bounded native frontier/door skill with gathering and altar work disabled. '
                           'Search spends up to five turns here, with no guaranteed discovery/encounter. '
                           'Known graph contains observed destinations only.'), operations

    def execute(self, operation):
        a = self.agent
        _, offered = self.observe()
        if offered.get(operation.id) != operation:
            self.journal(dict(event='navigation_rejected_stale', operation=operation.public(), boundary=boundary(a)))
            return dict(status='stale', native_inputs=0, traversed=False)
        before = boundary(a)
        receipt = dict(event='navigation_returned', before=before, operation=operation.public(),
                       status='interrupted', traversed=False)
        old = getattr(a, '_haiku_item_transaction', False)
        a._haiku_item_transaction = True
        try:
            if operation.kind == 'stair':
                if self.pending_stair is not None and self.pending_stair['target'] != list(operation.target):
                    self.journal(dict(event='model_revised_stair_target', previous=self.pending_stair,
                                      selected=operation.public()))
                self.pending_stair = dict(origin=before['here'][:2], target=list(operation.target),
                                          direction=operation.direction)
                if tuple(before['here'][-2:]) != operation.target:
                    a.go_to(*operation.target, max_steps=1)
                else:
                    a.move(operation.direction)
                receipt['traversed'] = boundary(a)['here'][:2] != before['here'][:2]
                if receipt['traversed']:
                    self.pending_stair = None
            elif operation.kind == 'explore':
                if self.pending_stair is not None:
                    self.journal(dict(event='model_revised_stair_to_exploration', previous=self.pending_stair))
                    self.pending_stair = None
                start = a.step_count
                origin = tuple(a.current_level().key())
                # Readiness intentionally omits transaction ownership inside
                # this physical skill; native emergency callbacks still preempt.
                stop = lambda: (a.step_count-start >= 12 or tuple(a.current_level().key()) != origin
                                or self.loot.near_threat())
                a.exploration.explore1(gather_items=False, check_altar_alignment=False).until(a, stop).run()
            elif operation.kind == 'search':
                a.search(max_count=5, strategic_owned=True)
            else:
                raise ValueError('unknown route operation')
            receipt['status'] = 'returned'
        except BaseException as error:
            receipt['error_type'] = type(error).__name__
            raise
        finally:
            a._haiku_item_transaction = old
            receipt['after'] = boundary(a)
            receipt['native_inputs'] = receipt['after']['step'] - before['step']
            if receipt['native_inputs'] == 0:
                self.no_input.add((operation.binding, operation.id))
            self.journal(receipt)
        return receipt
