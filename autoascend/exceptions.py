class AgentFinished(Exception):
    pass


class AgentPanic(Exception):
    pass


class AgentChangeStrategy(Exception):
    pass


class RouteUnavailable(AgentPanic):
    """A previously planned public destination is no longer BFS-reachable."""
    pass
