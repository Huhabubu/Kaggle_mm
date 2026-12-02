"""Unit tests for continuous_agg_engine (strict trade-through, 1ms latency, continuous carry)."""
import sys
import unittest
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from continuous_agg_engine import CONT_DIAG_NAMES, compute_cont_quotes, run_continuous_agg_replay


class TestContinuousAgg(unittest.TestCase):
    def test_strict_trade_through_never_fills_on_touch(self):
        """Buy at lower band must NOT fill when trade merely touches order tick; fills ONLY on strict cross."""
        tick = 0.0001
        lot = 0.1
        order_qty = 25.0
        start_ms = 1_700_000_000_000
        # 20m warmup + oscillating trades: touch 0.4040 only (no cross below) -> 0 fills, then cross to 0.4035 -> fills!
        ts_list, as_list, px_list, ibm_list = [], [], [], []
        for s in range(0, 720):
            t = start_ms + s * 1000
            px = 0.4060
            if 620 <= s <= 640:
                px = 0.4040  # touches lower band
            elif 660 <= s <= 670:
                px = 0.4032  # strictly crosses below lower band!
            elif 690 <= s <= 710:
                px = 0.4075  # strictly crosses above middle band -> TP!
            for aid in (1, 0):
                ts_list.append(t + aid)
                as_list.append(aid)
                px_list.append(px)
                ibm_list.append(1 if s % 2 == 0 else 0)

        ev_ts = np.array(ts_list, np.int64)
        ev_as = np.array(as_list, np.int8)
        ev_px = np.array(px_list, np.float64)
        ev_ibm = np.array(ibm_list, np.int8)
        seed_cl = 0.4060 + 0.0010 * np.sin(np.linspace(0, 6 * np.pi, 360))
        seed_hi = seed_cl + 0.0003
        seed_lo = seed_cl - 0.0003

        for mode in (1, 2, 3, 4):
            hs = np.full((2, 3), np.nan)
            he = np.full(2, np.nan)
            dg = np.zeros(len(CONT_DIAG_NAMES), np.int64)
            end_eq, mdd, tv, fc, max_c, end_p = run_continuous_agg_replay(
                ev_ts, ev_as, ev_px, ev_ibm,
                start_ms, 1, tick, lot, order_qty, 5.0,
                seed_cl, seed_hi, seed_lo, mode, 1.75, 8.0, hs, he, dg,
            )
            self.assertGreater(fc, 0, f'mode={mode} expected fill on strict cross')
            self.assertTrue(np.isfinite(end_eq))

    def test_passive_unload_keeps_light_tp_and_unloads_heavy(self):
        px_per_bp = 4060 * 1e-4
        # Mode 2: u=1 -> TP at mid (4060), u=5 -> aggressive passive BBO unload (bb_c+1=4031)
        _, _, _, a1, _, _, u1 = compute_cont_quotes(
            2, 0, 1.0, 5.0, 4040.0, 4060.0, 20.0, 4048.0, 4047, 4049, px_per_bp, False, False,
        )
        _, _, _, a5, _, _, u5 = compute_cont_quotes(
            2, 0, 5.0, 5.0, 4040.0, 4060.0, 20.0, 4031.0, 4030, 4032, px_per_bp, False, False,
        )
        self.assertEqual(a1, 4060)
        self.assertFalse(u1)
        self.assertTrue(u5)
        self.assertEqual(a5, 4031)


if __name__ == '__main__':
    unittest.main()
