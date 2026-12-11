"""Tests for the two overnight Mac v4 pipeline bugs (Dec 11 handoff).

Bug #1: BC label smoothing put target mass on -1e9 masked logits (tr_ce = 1.46e7).
Bug #2: one crashed NLE worker raised BrokenProcessPool for all ~2,150 pending
        track_a_train futures, which were then cached as real episode errors.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from autoascend.soko_rl.harvest_router_and_bc import is_pool_broken_error, run_pool_resilient  # noqa: E402

import _soko41_pool_helpers as H  # noqa: E402


class TestMaskedLabelSmoothing(unittest.TestCase):
    def setUp(self):
        try:
            import torch  # noqa: F401
        except Exception:  # pragma: no cover
            self.skipTest('torch unavailable')

    def test_eps0_matches_cross_entropy_and_eps_is_finite(self):
        import torch
        import torch.nn.functional as F
        from autoascend.soko_rl.train_bc_ppo import masked_label_smoothed_ce

        g = torch.Generator().manual_seed(0)
        B, T, K = 4, 5, 27
        raw = torch.randn(B, T, K, generator=g)
        m = torch.rand(B, T, K, generator=g) < 0.4
        a = torch.randint(0, K, (B, T), generator=g)
        m[torch.arange(B)[:, None], torch.arange(T)[None, :], a] = True  # taken action is legal
        logits = raw.masked_fill(~m, -1e9)

        ref = F.cross_entropy(logits.reshape(-1, K), a.reshape(-1), reduction='none').reshape(B, T)
        out0 = masked_label_smoothed_ce(logits, a, m, 0.0)
        self.assertTrue(torch.allclose(out0, ref, atol=1e-5))

        # Old buggy path explodes; fixed path stays O(1).
        old = F.cross_entropy(logits.reshape(-1, K), a.reshape(-1), reduction='none', label_smoothing=0.02)
        self.assertGreater(float(old.mean()), 1e5)
        out = masked_label_smoothed_ce(logits, a, m, 0.02)
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float(out.mean()), 10.0)

        # Exact target check: gradient wrt raw logits == p - y with y zero on illegal actions.
        raw_g = raw.clone().requires_grad_(True)
        lg = raw_g.masked_fill(~m, -1e9)
        masked_label_smoothed_ce(lg, a, m, 0.1).sum().backward()
        p = torch.softmax(lg.detach(), -1)
        y = 0.1 * m.float() / m.float().sum(-1, keepdim=True)
        y = y + 0.9 * F.one_hot(a, K).float()
        expect = torch.where(m, p - y, torch.zeros_like(p))
        self.assertTrue(torch.allclose(raw_g.grad, expect, atol=1e-5))


class TestResilientPool(unittest.TestCase):
    def test_pool_broken_error_detection(self):
        self.assertTrue(is_pool_broken_error(
            'A process in the process pool was terminated abruptly while the future was running or pending.'))
        self.assertFalse(is_pool_broken_error('premature_replay_end'))
        self.assertFalse(is_pool_broken_error(''))

    def test_single_crash_does_not_poison_pending_tasks(self):
        with tempfile.TemporaryDirectory() as td:
            marker = str(Path(td) / 'crashed.flag')
            tasks = [{'id': i, 'mode': 'ok'} for i in range(12)]
            tasks[3] = {'id': 3, 'mode': 'crash_once', 'marker': marker}
            tasks[7] = {'id': 7, 'mode': 'raise'}
            tasks[9] = {'id': 9, 'mode': 'always_crash'}
            ok, errs = {}, {}
            stats = run_pool_resilient(
                H.crash_once_worker, tasks, 3,
                on_result=lambda t, r: ok.__setitem__(t['id'], r),
                on_error=lambda t, e: errs.__setitem__(t['id'], str(e)),
                max_attempts=2,
            )
            # Every healthy task (incl. the one that crashed once) eventually succeeds.
            self.assertEqual(sorted(ok), [i for i in range(12) if i not in (7, 9)])
            self.assertEqual(sorted(errs), [7, 9])
            self.assertIn('real worker error', errs[7])
            self.assertEqual(stats['crashes'], 1 + 2)  # crash_once x1 + always_crash x2 attempts
            self.assertEqual(stats['gave_up'], 1)
            # max_tasks_per_child=1 -> each successful task ran in its own process.
            self.assertEqual(len({r['pid'] for r in ok.values()}), len(ok))


if __name__ == '__main__':
    unittest.main()
