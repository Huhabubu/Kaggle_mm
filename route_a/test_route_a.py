"""Unit tests for Route A USDT-anchored GLFT mechanics."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_a_glft import compute_quotes, should_cancel
from route_a_task import compute_order_qty, infer_lot, infer_tick


class TestRouteA(unittest.TestCase):
    def test_should_cancel_asymmetric_hysteresis_buy(self):
        self.assertEqual(should_cancel(True, 101, 100, True, 2), (True, 1))
        self.assertEqual(should_cancel(True, 100, 100, True, 2), (False, 0))
        self.assertEqual(should_cancel(True, 98, 100, True, 2), (False, 0))
        self.assertEqual(should_cancel(True, 97, 100, True, 2), (True, 2))
        self.assertEqual(should_cancel(True, 99, 100, False, 2), (True, 1))
        self.assertEqual(should_cancel(True, 99, 100, True, 0), (True, 2))

    def test_should_cancel_asymmetric_hysteresis_sell(self):
        self.assertEqual(should_cancel(False, 99, 100, True, 2), (True, 1))
        self.assertEqual(should_cancel(False, 100, 100, True, 2), (False, 0))
        self.assertEqual(should_cancel(False, 102, 100, True, 2), (False, 0))
        self.assertEqual(should_cancel(False, 103, 100, True, 2), (True, 2))

    def test_compute_quotes_strict_gtx(self):
        b, a, c = compute_quotes(101.0, 0.0, 3.0, 3.0, 0.5, 100, 102, True)
        self.assertEqual((b, a, c), (98, 104, 0))
        b, a, c = compute_quotes(101.0, 0.0, 3.0, 3.0, 0.5, 90, 95, True)
        self.assertEqual((b, a, c), (94, 104, 1))
        self.assertLess(b, a)
        self.assertLessEqual(b, 94)
        self.assertGreaterEqual(a, 91)
        b, a, c = compute_quotes(101.0, 0.0, 3.0, 3.0, 0.5, 90, 91, True)
        self.assertEqual((b, a, c), (90, 104, 1))
        b, a, c = compute_quotes(101.0, 0.0, 0.5, 0.5, 0.0, 98, 104, False)
        self.assertEqual((b, a, c), (98, 104, 1))

    def test_infer_specs_and_order_qty(self):
        self.assertAlmostEqual(infer_tick(np.array([0.07120, 0.07121, 0.07123])), 1e-5)
        self.assertAlmostEqual(infer_lot(np.array([10.0, 25.0, 100.0]), 'BIOUSDC'), 1.0)
        self.assertAlmostEqual(infer_lot(np.array([0.005, 0.012, 1.0]), 'LTCUSDC'), 0.001)
        self.assertAlmostEqual(compute_order_qty(80.0, 0.001, 100.0), 1.25)
        self.assertEqual(compute_order_qty(0.07, 1.0, 100.0), 1429.0)


if __name__ == '__main__':
    unittest.main()
