"""Opt-in public pack-allocation receipts; never changes item decisions."""
import json
import os
from pathlib import Path
import nle.nethack as nh


def record_food_loss(agent, pool, forced, free_count, split, capacity):
    """Observe already-computed quantities, without refresh, BFS or game commands."""
    if not getattr(agent, '_env_pack_food_trace', False):
        return
    try:
        retained = [sum(int(counts[i]) for counts in split.values()) for i in range(len(pool))]
        losses = [i for i, item in enumerate(pool[:free_count])
                  if item.category == nh.FOOD_CLASS and retained[i] < item.count]
        floor_omissions = [i for i, item in enumerate(pool)
                           if i >= free_count and item.category == nh.FOOD_CLASS and retained[i] < item.count]
        if not losses and not floor_omissions:
            return
        key = (int(agent.blstats.time), int(agent.blstats.dungeon_number),
               int(agent.blstats.level_number), int(agent.blstats.y), int(agent.blstats.x),
               int(free_count), float(capacity),
               tuple((item.text, int(item.count), n) for item, n in zip(pool, retained)))
        if getattr(agent, '_pack_food_trace_last', None) == key:
            return
        def public_item(item):
            return dict(text=item.text, count=int(item.count), category=int(item.category),
                        modeled_weight=float(item.weight()), equipped=bool(item.equipped),
                        public_buc=int(item.status), shop_status=int(item.shop_status))
        bl = agent.blstats
        receipt = dict(schema=2, scope='Public parsed items and already-computed policy output only; no engine truth or edibility claim.',
                       t=int(bl.time), level=[int(bl.dungeon_number), int(bl.level_number)],
                       position=[int(bl.y), int(bl.x)], public_hunger=int(bl.hunger_state),
                       public_burden=int(bl.carrying_capacity), effective_capacity=float(capacity),
                       raw_capacity=getattr(agent, '_cap_raw', None),
                       temporary_capacity_bound=getattr(agent, '_cap_bound', None),
                       squeeze_cap_until=getattr(agent, '_squeeze_cap_until', None),
                       forced=[public_item(item) for item in forced],
                       pool=[dict(public_item(item), source='carried' if i < free_count else 'floor',
                                  retained_total=retained[i],
                                  retained_main_pack=int(split[None][i])) for i, item in enumerate(pool)],
                       food_loss_indices=losses,
                       floor_food_omission_indices=floor_omissions,
                       allocation=[dict(destination='main_pack' if dest is None else dest.text,
                                        counts=list(map(int, counts))) for dest, counts in split.items()])
        folder = Path(os.environ.get('JF_LOG_DIR', '.'))
        with (folder / f'pack-food-{os.getpid()}.jsonl').open('a') as stream:
            stream.write(json.dumps(receipt, default=lambda v: v.item()) + '\n')
        agent._pack_food_trace_last = key
    except Exception as error:
        # A failed diagnostic must never trigger recovery or a different action.
        if not getattr(agent, '_pack_food_trace_error', False):
            agent._pack_food_trace_error = True
            agent.log(f'PACK food trace unavailable: {type(error).__name__}')
