"""Unit tests for Route A v2 band hysteresis, GTX bounds, FIFO accounting, and specs."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_a_glft import compute_quotes, should_cancel_band
from route_a_task import compute_order_qty, fifo_pnl_split, infer_lot, infer_tick


class TestRouteAV2(unittest.TestCase):
    def test_band_hysteresis_buy(self):
        # Fair=100, want=96 (d=4), tol_threat=1, tol_safe=2, hard_min=2.0 (so >98 always cancels)
        # Resting at 97 (1 tick threat, <= tol_threat=1, and 97 <= 98): KEEP!
        self.assertEqual(should_cancel_band(True, 97, 96, 100.0, True, 1, 2, 2.0), (False, 0))
        # Resting at 98 (2 ticks threat > tol_threat=1): CANCEL!
        self.assertEqual(should_cancel_band(True, 98, 96, 100.0, True, 1, 2, 2.0), (True, 1))
        # Hard safety guard: even if tol_threat=5, resting at 99 > 100-2=98 MUST cancel!
        self.assertEqual(should_cancel_band(True, 99, 96, 100.0, True, 5, 5, 2.0), (True, 1))
        # Safe side: resting at 94 (2 ticks below want=96, <= tol_safe=2): KEEP!
        self.assertEqual(should_cancel_band(True, 94, 96, 100.0, True, 1, 2, 2.0), (False, 0))
        # Safe side: resting at 93 (3 ticks below want=96, > tol_safe=2): CANCEL to tighten!
        self.assertEqual(should_cancel_band(True, 93, 96, 100.0, True, 1, 2, 2.0), (True, 2))
        # Not allowed: always cancel
        self.assertEqual(should_cancel_band(True, 96, 96, 100.0, False, 5, 5, 0.0), (True, 1))

    def test_band_hysteresis_sell(self):
        # Fair=100, want=104 (d=4), tol_threat=1, tol_safe=2, hard_min=2.0 (so <102 always cancels)
        self.assertEqual(should_cancel_band(False, 103, 104, 100.0, True, 1, 2, 2.0), (False, 0))
        self.assertEqual(should_cancel_band(False, 102, 104, 100.0, True, 1, 2, 2.0), (True, 1))
        self.assertEqual(should_cancel_band(False, 101, 104, 100.0, True, 5, 5, 2.0), (True, 1))
        self.assertEqual(should_cancel_band(False, 106, 104, 100.0, True, 1, 2, 2.0), (False, 0))
        self.assertEqual(should_cancel_band(False, 107, 104, 100.0, True, 1, 2, 2.0), (True, 2))

    def test_compute_quotes_strict_gtx(self):
        b, a, c = compute_quotes(101.0, 0.0, 3.0, 3.0, 0.5, 100, 102, True)
        self.assertEqual((b, a, c), (98, 104, 0))
        b, a, c = compute_quotes(101.0, 0.0, 3.0, 3.0, 0.5, 90, 95, True)
        self.assertEqual((b, a, c), (94, 104, 1))
        self.assertLess(b, a)

    def test_fifo_pnl_split(self):
        # Buy 2 @ 100, Sell 1 @ 102 -> realized +2, open +1 @ 100; end_mid=101 -> unrealized +1, total +3
        f = np.array([
            [1, +1.0, 100.0, 2.0, 100.0, 100.0],
            [2, -1.0, 102.0, 1.0, 102.0, 102.0],
        ])
        real, unreal, net_q = fifo_pnl_split(f, 101.0)
        self.assertAlmostEqual(real, 2.0)
        self.assertAlmostEqual(unreal, 1.0)
        self.assertAlmostEqual(net_q, 1.0)

    def test_specs(self):
        self.assertAlmostEqual(infer_tick(np.array([0.07120, 0.07121, 0.07123])), 1e-5)
        self.assertAlmostEqual(infer_lot(np.array([10.0, 25.0]), 'UNIUSDC'), 1.0)
        self.assertAlmostEqual(infer_lot(np.array([0.5, 1.2]), 'AAVEUSDC'), 0.1)
        self.assertAlmostEqual(compute_order_qty(80.0, 0.001, 100.0), 1.25)


if __name__ == '__main__':
    unittest.main()
