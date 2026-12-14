from functools import partial, wraps


def _every_reset_wrap(counter, it):
    def _gen():
        yield True
        counter.reset()
        try:
            next(it)
            assert 0
        except StopIteration as e:
            return e.value
    g = _gen()
    next(g)
    return g


def _resume_before_seq(seq, first_idx, first_it):
    def _gen():
        yield True
        results = [None] * len(seq)
        try:
            next(first_it)
            assert 0, first_it
        except StopIteration as e:
            results[first_idx] = e.value
        for j in range(first_idx + 1, len(seq)):
            it_j = seq[j]._start()
            if it_j is not None:
                try:
                    next(it_j)
                    assert 0, it_j
                except StopIteration as e:
                    results[j] = e.value
        # Reconstruct exact left-nested 2-tuple return value ((r0, r1), r2)...
        acc = (results[0], results[1])
        for k in range(2, len(results)):
            acc = (acc, results[k])
        return acc
    g = _gen()
    next(g)
    return g


def _resume_repeat(inner_strat, first_it):
    def _gen():
        yield True
        try:
            next(first_it)
            assert 0, first_it
        except StopIteration as e:
            val = e.value
        while True:
            it = inner_strat._start()
            if it is None:
                return val
            try:
                next(it)
                assert 0, it
            except StopIteration as e:
                val = e.value
    g = _gen()
    next(g)
    return g


class Strategy:
    """
    A class representing strategy together with the condition for entering.

    A strategy is defined as a function returning a generator which yields exactly once.
    An yielded value indicate the condition for entering the strategy. Before the first yield no agent actions
    should be called!

    For example (pseudocode):
    ```
    Strategy.wrap
    def brutal_fight_strategy(agent, max_distance):
        # check condition
        y, x = find_closest_monster()
        if y == -1:  # no monster on the map
            yield False
        if max(abs(y - agent.blstats.y), abs(x - agent.blstats.x)) > max_distance:
            yield False

        yield True
        # execute action
        agent.go_to(y, x, stop_one_before=True)
        agent.fight(y, x)
    ```
    """

    @classmethod
    def wrap(cls, func):
        fname = getattr(func, '__name__', str(func))
        return lambda *a, **k: Strategy(partial(func, *a, **k), fname)

    def __init__(self, strategy, config=None, _prechecks=(), _inner_start=None,
                 _leaf_fn=None, _every_meta=None, _before_seq=None):
        self.strategy = strategy
        self._orig_strategy = strategy
        self._prechecks = _prechecks
        self._inner_start = _inner_start
        self._leaf_fn = _leaf_fn
        self._every_meta = _every_meta
        self._before_seq = _before_seq
        if config is None:
            self.config = str(self.strategy)
        else:
            self.config = config

    def _start(self):
        """Fast check-and-start: returns a generator positioned after its first True yield,
        or None if any condition fails — avoiding wrapper generator allocations on the common False path."""
        if self.strategy is not self._orig_strategy:
            it = self.strategy()
            return it if next(it) else None
        pre = self._prechecks
        if pre:
            for cond in pre:
                if not cond():
                    return None
        leaf = self._leaf_fn
        if leaf is not None:
            it = leaf()
            return it if next(it) else None
        inner = self._inner_start
        if inner is not None:
            return inner()
        it = self.strategy()
        return it if next(it) else None

    def run(self, return_condition=False):
        gen = self._start()
        if gen is None:
            if return_condition:
                return False
            return None
        try:
            next(gen)
            assert 0
        except StopIteration as e:
            if return_condition:
                return True
            return e.value

    def check_condition(self):
        return self._start() is not None

    def condition(self, condition):
        """ Add additional condition for entering the strategy """
        def f(self=self, condition=condition):
            if not condition():
                yield False
                assert 0
            it = self.strategy()
            yield next(it)
            try:
                next(it)
                assert 0
            except StopIteration as e:
                return e.value

        if self.strategy is self._orig_strategy:
            prechecks = (condition,) + self._prechecks
            if self._leaf_fn is not None:
                leaf_fn = self._leaf_fn
                inner_start = None
            elif self._inner_start is None:
                leaf_fn = self._orig_strategy
                inner_start = None
            else:
                leaf_fn = None
                inner_start = self._inner_start
            every_meta = self._every_meta
        else:
            prechecks = (condition,)
            leaf_fn = self.strategy
            inner_start = None
            every_meta = None
        return Strategy(f, {'strategy': self.config, 'condition': str(condition)},
                        _prechecks=prechecks, _inner_start=inner_start,
                        _leaf_fn=leaf_fn, _every_meta=every_meta)

    def _start_leaf(self):
        it = self.strategy()
        return it if next(it) else None

    def build_preempt_checker(self, iden, exc_cls):
        """Build a native C++ PreemptChecker (or specialized Python closure fallback)."""
        from . import utils as _utils
        fg = _utils._FG
        if fg is not None:
            if self.strategy is not self._orig_strategy:
                return fg.make_preempt_checker(iden, exc_cls, None, 0, None, None, None, None, self.strategy, None)
            em = self._every_meta
            if em is not None:
                every_n, every_counter, every_unless, inner_strat = em
                if (every_counter is not None
                        and inner_strat.strategy is inner_strat._orig_strategy
                        and inner_strat._every_meta is None):
                    outer_pre = self._prechecks or None
                    inner_pre = inner_strat._prechecks or None
                    if inner_strat._leaf_fn is not None:
                        leaf_fn, inner_start = inner_strat._leaf_fn, None
                    elif inner_strat._inner_start is None:
                        leaf_fn, inner_start = inner_strat._orig_strategy, None
                    else:
                        leaf_fn, inner_start = None, inner_strat._inner_start
                    return fg.make_preempt_checker(
                        iden, exc_cls, outer_pre, int(every_n), every_counter, every_unless,
                        _every_reset_wrap, inner_pre, leaf_fn, inner_start,
                    )
                return fg.make_preempt_checker(
                    iden, exc_cls, self._prechecks or None, 0, None, None, None, None, None, self._inner_start,
                )
            outer_pre = self._prechecks or None
            if self._leaf_fn is not None:
                leaf_fn, inner_start = self._leaf_fn, None
            elif self._inner_start is None:
                leaf_fn, inner_start = self._orig_strategy, None
            else:
                leaf_fn, inner_start = None, self._inner_start
            return fg.make_preempt_checker(
                iden, exc_cls, outer_pre, 0, None, None, None, None, leaf_fn, inner_start,
            )

        # Pure-Python fallback
        if self.strategy is not self._orig_strategy:
            strat = self
            def f():
                it = strat.strategy()
                if next(it):
                    raise exc_cls(iden, it)
            return f

        pre = self._prechecks
        leaf = self._leaf_fn
        inner = self._inner_start
        orig_fn = self._orig_strategy
        if leaf is None and inner is None:
            leaf = orig_fn

        if leaf is not None:
            if not pre:
                def f():
                    it = leaf()
                    if next(it):
                        raise exc_cls(iden, it)
                return f
            if len(pre) == 1:
                c0 = pre[0]
                def f():
                    if not c0():
                        return
                    it = leaf()
                    if next(it):
                        raise exc_cls(iden, it)
                return f
            def f():
                for cond in pre:
                    if not cond():
                        return
                it = leaf()
                if next(it):
                    raise exc_cls(iden, it)
            return f

        if not pre:
            def f():
                it = inner()
                if it is not None:
                    raise exc_cls(iden, it)
            return f
        if len(pre) == 1:
            c0 = pre[0]
            def f():
                if not c0():
                    return
                it = inner()
                if it is not None:
                    raise exc_cls(iden, it)
            return f
        def f():
            for cond in pre:
                if not cond():
                    return
            it = inner()
            if it is not None:
                raise exc_cls(iden, it)
        return f

    def until(self, agent, condition):
        """ Run the strategy until condition """
        def f():
            if not condition():
                yield False
                assert 0
            yield True

        strategy = self.condition(lambda: not condition()).preempt(agent, [Strategy(f)],
                                                                   continue_after_preemption=False)
        strategy.config = {'strategy': self.config, 'until': str(condition)}
        return strategy

    def before(self, strategy):
        """ Stack sequentially two strategies """
        def f(self=self, strategy=strategy):
            yielded = False
            r1, r2 = None, None

            v1 = self.strategy()
            if next(v1):
                if not yielded:
                    yielded = True
                    yield True
                try:
                    next(v1)
                    assert 0, v1
                except StopIteration as e:
                    r1 = e.value

            v2 = strategy.strategy()
            if next(v2):
                if not yielded:
                    yielded = True
                    yield True
                try:
                    next(v2)
                    assert 0, v2
                except StopIteration as e:
                    r2 = e.value

            if not yielded:
                yield False

            return (r1, r2)

        # Flatten left-nested .before() chains into a single flat tuple (zero generator alloc on False)
        if self._before_seq is not None and self.strategy is self._orig_strategy:
            seq = self._before_seq + (strategy,)
        else:
            seq = (self, strategy)

        def _before_start():
            for idx, s in enumerate(seq):
                it = s._start()
                if it is not None:
                    return _resume_before_seq(seq, idx, it)
            return None

        return Strategy(f, {'1': self.config, '2': strategy.config},
                        _inner_start=_before_start, _before_seq=seq)

    def preempt(self, agent, strategies, continue_after_preemption=True):
        """ Specify other strategies that may preempt the strategy """
        if not strategies:
            return self

        def f(self=self, agent=agent, strategies=strategies):
            prev_no_step = agent._no_step_calls
            agent._no_step_calls = True
            try:
                gen = self._start()
            finally:
                agent._no_step_calls = prev_no_step

            if gen is None:
                yield False
            yield True

            assert not agent._no_step_calls

            def f2():
                try:
                    next(gen)
                    assert 0, gen
                except StopIteration as e:
                    return e.value

            return agent.preempt(strategies, self, first_func=f2, continue_after_preemption=continue_after_preemption)

        return Strategy(f, {'strategy': self.config, 'preempt': [s.config for s in strategies]})

    def repeat(self):
        """ Repeat strategy until the condition is true """
        def f(self=self):
            yielded = False
            val = None
            while 1:
                gen = self.strategy()
                if not next(gen):
                    if not yielded:
                        yield False
                    return

                if not yielded:
                    yielded = True
                    yield True

                try:
                    next(gen)
                    assert 0, gen
                except StopIteration as e:
                    val = e.value
            return val

        def _repeat_start():
            it = self._start()
            if it is None:
                return None
            return _resume_repeat(self, it)

        return Strategy(f, {'repeat': self.config}, _inner_start=_repeat_start)

    def every(self, num_of_iterations, *, unless=None):
        """
        Check the condition only every `num_of_iterations` iterations. Otherwise assume false.
        Used for execution time optimization.
        """
        from . import utils as _utils
        fg = _utils._FG
        if fg is not None:
            counter = fg.make_every_counter()

            def f():
                if not counter.inc_check(num_of_iterations) and not (unless and unless()):
                    yield False
                    assert 0
                it = self.strategy()
                yield next(it)
                counter.reset()
                try:
                    next(it)
                    assert 0
                except StopIteration as e:
                    return e.value

            def _every_start():
                if not counter.inc_check(num_of_iterations) and not (unless and unless()):
                    return None
                it = self._start()
                if it is None:
                    return None
                return _every_reset_wrap(counter, it)

            return Strategy(f, {'strategy': self.config, 'every': num_of_iterations},
                            _inner_start=_every_start,
                            _every_meta=(num_of_iterations, counter, unless, self))

        current_num = -1

        def f():
            nonlocal current_num
            current_num += 1
            if current_num % num_of_iterations != 0 and not (unless and unless()):
                yield False
                assert 0
            it = self.strategy()
            yield next(it)
            current_num = -1
            try:
                next(it)
                assert 0
            except StopIteration as e:
                return e.value

        def _every_run(it):
            nonlocal current_num
            yield True
            current_num = -1
            try:
                next(it)
                assert 0
            except StopIteration as e:
                return e.value

        def _every_start():
            nonlocal current_num
            current_num += 1
            if current_num % num_of_iterations != 0 and not (unless and unless()):
                return None
            it = self._start()
            if it is None:
                return None
            g = _every_run(it)
            next(g)
            return g

        return Strategy(f, {'strategy': self.config, 'every': num_of_iterations},
                        _inner_start=_every_start,
                        _every_meta=(num_of_iterations, None, unless, self))

    def __repr__(self):
        return str(self.config)
