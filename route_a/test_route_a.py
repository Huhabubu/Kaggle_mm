"""Unit tests for Route A v3 deadband+min-life cancel, avg entry tracking, and FIFO accounting."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_a_glft import compute_quotes, should_cancel_v3, update_avg_entry
from route_a_task import compute_order_qty, fifo_pnl_split, infer_lot, infer_tick


class TestRouteAV3(unittest.TestCase):
    def test_min_life_and_hard_safety_override(self):
        # Fair=100, want=96, tol_threat=1, tol_safe=2, hard_min=2.0 (hard limit 98), min_life=5s
        # Young order (age=1s < 5s) with non-emergency 2-tick threat (98 <= 98): KEEP due to min_life!
        self.assertEqual(should_cancel_v3(True, 98, 96, 100.0, True, 1, 2, 2.0, 1_000_000_000, 5_000_000_000), (False, 0))
        # Young order (age=1s < 5s) breaching hard safety (99 > 98): CANCEL IMMEDIATELY!
        self.assertEqual(should_cancel_v3(True, 99, 96, 100.0, True, 1, 2, 2.0, 1_000_000_000, 5_000_000_000), (True, 1))
        # Mature order (age=6s >= 5s) with 2-tick threat (> tol_threat=1): CANCEL!
        self.assertEqual(should_cancel_v3(True, 98, 96, 100.0, True, 1, 2, 2.0, 6_000_000_000, 5_000_000_000), (True, 1))
        # Mature order with 1-tick threat (<= tol_threat=1): KEEP!
        self.assertEqual(should_cancel_v3(True, 97, 96, 100.0, True, 1, 2, 2.0, 6_000_000_000, 5_000_000_000), (False, 0))
        # Mature order with 3-tick safe deviation (> tol_safe=2): CANCEL to tighten!
        self.assertEqual(should_cancel_v3(True, 93, 96, 100.0, True, 1, 2, 2.0, 6_000_000_000, 5_000_000_000), (True, 2))
        # Sell side hard safety breach overrides min_life
        self.assertEqual(should_cancel_v3(False, 101, 104, 100.0, True, 1, 2, 2.0, 1_000_000_000, 5_000_000_000), (True, 1))

    def test_update_avg_entry(self):
        p, a = update_avg_entry(0.0, 0.0, 1.0, 10.0, 100.0)
        self.assertEqual((p, a), (10.0, 100.0))
        p, a = update_avg_entry(p, a, 1.0, 10.0, 102.0)
        self.assertEqual((p, a), (20.0, 101.0))
        p, a = update_avg_entry(p, a, -1.0, 5.0, 105.0)
        self.assertEqual((p, a), (15.0, 101.0))
        p, a = update_avg_entry(p, a, -1.0, 20.0, 104.0)
        self.assertEqual((p, a), (-5.0, 104.0))
        p, a = update_avg_entry(p, a, 1.0, 5.0, 100.0)
        self.assertEqual((p, a), (0.0, 0.0))

    def test_fifo_and_specs(self):
        f = np.array([[1, +1.0, 100.0, 2.0, 100.0, 100.0], [2, -1.0, 102.0, 1.0, 102.0, 102.0]])
        real, unreal, net_q = fifo_pnl_split(f, 101.0)
        self.assertAlmostEqual(real, 2.0)
        self.assertAlmostEqual(unreal, 1.0)
        self.assertAlmostEqual(net_q, 1.0)
        self.assertAlmostEqual(infer_tick(np.array([0.07120, 0.07121, 0.07123])), 1e-5)
        self.assertAlmostEqual(infer_lot(np.array([0.005, 0.012]), 'LTCUSDC'), 0.001)
        self.assertAlmostEqual(compute_order_qty(80.0, 0.001, 100.0), 1.25)


if __name__ == '__main__':
    unittest.main()
