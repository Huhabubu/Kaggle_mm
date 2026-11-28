"""Unit tests for Route A v4 anti-churn invariant, trend/vol Reduce-Only permissions, and FIFO."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_a_glft import compute_quotes, regime_permissions, should_cancel_v4
from route_a_task import compute_order_qty, fifo_pnl_split, infer_lot, infer_tick


class TestRouteAV4(unittest.TestCase):
    def test_exact_match_never_self_cancels(self):
        # Regression test: even if skew pulled want_ask inside hard_min_dist, order_tick == want_tick MUST NOT cancel!
        self.assertEqual(should_cancel_v4(False, 101, 101, 100.0, True, 2, 3, 2.0, 0, 5_000_000_000), (False, 0))
        self.assertEqual(should_cancel_v4(True, 99, 99, 100.0, True, 2, 3, 2.0, 0, 5_000_000_000), (False, 0))
        # Not allowed still cancels immediately even if order_tick == want_tick
        self.assertEqual(should_cancel_v4(True, 99, 99, 100.0, False, 2, 3, 2.0, 0, 5_000_000_000), (True, 1))

    def test_deadband_and_min_life(self):
        # Threat inside hard safety breach (99 > 98 and 99 > want=96): cancels immediately even at age=0
        self.assertEqual(should_cancel_v4(True, 99, 96, 100.0, True, 2, 3, 2.0, 0, 5_000_000_000), (True, 1))
        # Non-emergency threat at age=1s < 5s: kept
        self.assertEqual(should_cancel_v4(True, 98, 95, 100.0, True, 2, 3, 2.0, 1_000_000_000, 5_000_000_000), (False, 0))
        # Same at age=6s >= 5s and diff=3 > tol_threat=2: cancels
        self.assertEqual(should_cancel_v4(True, 98, 95, 100.0, True, 2, 3, 2.0, 6_000_000_000, 5_000_000_000), (True, 1))

    def test_regime_permissions(self):
        # Normal flat: both allowed, no tighten
        self.assertEqual(regime_permissions(0.0, 5.0, 0, False), (True, True, False, False))
        # Down-trend while flat: block buy, allow sell
        self.assertEqual(regime_permissions(0.0, 5.0, -1, False), (False, True, False, False))
        # Down-trend while long (+2): block buy, allow sell AND tighten ask unwind!
        self.assertEqual(regime_permissions(2.0, 5.0, -1, False), (False, True, False, True))
        # Down-trend while short (-2): allow buy to take profit!
        self.assertEqual(regime_permissions(-2.0, 5.0, -1, False), (True, True, False, False))
        # Up-trend while flat: allow buy, block sell
        self.assertEqual(regime_permissions(0.0, 5.0, +1, False), (True, False, False, False))
        # Up-trend while short (-2): allow buy & tighten bid, block sell
        self.assertEqual(regime_permissions(-2.0, 5.0, +1, False), (True, False, True, False))
        # Vol spike while flat: block BOTH sides (pure Reduce-Only)
        self.assertEqual(regime_permissions(0.0, 5.0, 0, True), (False, False, False, False))
        # Vol spike while long (+2): only allow sell & tighten ask
        self.assertEqual(regime_permissions(2.0, 5.0, 0, True), (False, True, False, True))

    def test_fifo_and_specs(self):
        f = np.array([[1, +1.0, 100.0, 2.0, 100.0, 100.0], [2, -1.0, 102.0, 1.0, 102.0, 102.0]])
        real, unreal, net_q = fifo_pnl_split(f, 101.0)
        self.assertAlmostEqual(real, 2.0)
        self.assertAlmostEqual(unreal, 1.0)
        self.assertAlmostEqual(infer_tick(np.array([0.07120, 0.07121, 0.07123])), 1e-5)
        self.assertAlmostEqual(compute_order_qty(80.0, 0.001, 100.0), 1.25)


if __name__ == '__main__':
    unittest.main()
