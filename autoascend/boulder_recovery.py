"""Find a public boulder obstruction separating the hero from known stairs.

This is an obstruction plan, not a claim that the boulder can be pushed.
Native moverock/digging own execution and may refuse (hack.c:105-156;
dig.c:375-385). No unseen terrain or Sokoban board is inferred.
"""
import heapq


def exit_obstruction(component, exits, walkable, boulders):
    """Return the first boulder on the least-obstructed known orthogonal route.

    Masks come from the normal routing guards, with only boulders relaxed.
    Orthogonal routes conservatively avoid inventing diagonal push/squeeze
    feasibility. The normal executor still navigates to a reachable stance.
    """
    seeds = set(component)
    goals = set(exits) - seeds
    if not goals or not boulders.any():
        return None
    height, width = walkable.shape
    costs = {p: (0, 0) for p in seeds}
    parents = {}
    queue = [(0, 0, *p) for p in seeds]
    heapq.heapify(queue)
    while queue:
        blocks, steps, y, x = heapq.heappop(queue)
        position = (y, x)
        if costs.get(position) != (blocks, steps):
            continue
        if position in goals:
            path = [position]
            while path[-1] not in seeds:
                path.append(parents[path[-1]])
            path.reverse()
            if len(path) > 1 and boulders[path[1]]:
                return dict(stance=path[0], boulder=path[1], exit=position,
                            obstruction_count=blocks)
            return None
        for dy, dx in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            target = (y + dy, x + dx)
            if not (0 <= target[0] < height and 0 <= target[1] < width and walkable[target]):
                continue
            candidate = (blocks + int(boulders[target]), steps + 1)
            if candidate < costs.get(target, (height * width, height * width)):
                costs[target] = candidate
                parents[target] = position
                heapq.heappush(queue, (*candidate, *target))
    return None
