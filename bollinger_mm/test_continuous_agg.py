"""Unit & regression tests for continuous_agg_engine v1.1 (Bug 1 live anchor + Bug 2 unload lock)."""
import sys
import unittest
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from continuous_agg_engine import (
    CONT_DIAG_NAMES, compute_cont_quotes, run_continuous_agg_replay, update_unload_locks,
)


class TestContinuousAggV11(unittest.TestCase):
    def test_bug1_soft_unload_tracks_live_market_on_crash(self):
        """Bug #1 regression: avg_entry=5000 while market crashed 30% to 3500 -> u=4 tracks mid_band, u=5 unloads at BBO."""
        px_per_bp = 3500 * 1e-4
        # u=4: must anchor to live mid_band=3500 (NOT 5000!)
        _, _, aa4, a4, _, _, _ = compute_cont_quotes(
            3, 0, 4.0, 5.0, 5000.0, 3500.0, 20.0, 3491.0, 3490, 3492, px_per_bp,
            False, False, False, False, False, False,
        )
        self.assertTrue(aa4)
        self.assertLessEqual(a4, 3505)

        # u=5 with unloading_l=True: must quote live BBO (3491), NOT 4998!
        ab5, _, aa5, a5, _, _, u5 = compute_cont_quotes(
            3, 0, 5.0, 5.0, 5000.0, 3500.0, 20.0, 3491.0, 3490, 3492, px_per_bp,
            False, False, True, False, False, False,
        )
        self.assertFalse(ab5)
        self.assertTrue(aa5 and u5)
        self.assertEqual(a5, 3491)

    def test_bug2_unload_hysteresis_lock_prevents_5_to_4_sawtooth(self):
        """Bug #2 regression: hitting u=5 locks out buy opens all the way through 4->3->2 until u<=1."""
        ts = 1_700_000_000_000
        ul, us, cdl, cds = update_unload_locks(2, 0, 5.0, False, False, ts, False, False, 0, 0)
        self.assertTrue(ul)
        # After unloading 1 unit (5 -> 4), lock MUST STAY ON and block new buys!
        ul, us, cdl, cds = update_unload_locks(2, 0, 4.0, False, False, ts + 5000, ul, us, cdl, cds)
        self.assertTrue(ul)
        ab, _, aa, a4, _, _, u4 = compute_cont_quotes(
            2, 0, 4.0, 5.0, 4040.0, 4000.0, 20.0, 3990.0, 3989, 3991, 0.4,
            False, False, ul, us, False, False,
        )
        self.assertFalse(ab, 'must NOT re-buy during 5->4 unload lock!')
        self.assertTrue(aa and u4)
        self.assertEqual(a4, 3990)

        # Still locked at u=2
        ul, us, cdl, cds = update_unload_locks(2, 0, 2.0, False, False, ts + 10000, ul, us, cdl, cds)
        self.assertTrue(ul)
        # Released at u=1 with 10m cooldown
        ul, us, cdl, cds = update_unload_locks(2, 0, 1.0, False, False, ts + 20000, ul, us, cdl, cds)
        self.assertFalse(ul)
        self.assertGreater(cdl, ts + 20000)

    def test_strict_trade_through_e2e_all_modes(self):
        tick, lot, order_qty, start_ms = 0.0001, 0.1, 25.0, 1_700_000_000_000
        ts_list, as_list, px_list, ibm_list = [], [], [], []
        for s in range(0, 720):
            t = start_ms + s * 1000
            px = 0.4060
            if 620 <= s <= 640: px = 0.4040
            elif 660 <= s <= 670: px = 0.4032
            elif 690 <= s <= 710: px = 0.4075
            for aid in (1, 0):
                ts_list.append(t + aid); as_list.append(aid); px_list.append(px); ibm_list.append(1 if s % 2 == 0 else 0)
        ev_ts, ev_as, ev_px, ev_ibm = np.array(ts_list, np.int64), np.array(as_list, np.int8), np.array(px_list, np.float64), np.array(ibm_list, np.int8)
        seed_cl = 0.4060 + 0.0010 * np.sin(np.linspace(0, 6 * np.pi, 360))
        for mode in (1, 2, 3, 4):
            hs, he, dg = np.full((2, 3), np.nan), np.full(2, np.nan), np.zeros(len(CONT_DIAG_NAMES), np.int64)
            end_eq, mdd, tv, fc, max_c, end_p = run_continuous_agg_replay(
                ev_ts, ev_as, ev_px, ev_ibm, start_ms, 1, tick, lot, order_qty, 5.0,
                seed_cl, seed_cl + 0.0003, seed_cl - 0.0003, mode, 1.75, 8.0, hs, he, dg,
            )
            self.assertGreater(fc, 0)
            self.assertTrue(np.isfinite(end_eq))


if __name__ == '__main__':
    unittest.main()
