"""Unit, causality, Route 1/Route 2 quote & strict_partial E2E tests for bollinger_mm v2."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_DIR / 'portfolio_mm'))

from bb_signals import (
    BARS_15M_MAX, BB15_WIN, BB1_WIN, BB_DIAG_NAMES, H15_WIN,
    MIN_LIFE_DEFAULT_NS, SR_MAX, WARMUP,
    classify_15m_regime, seed_bollinger_state, should_cancel_bb_order,
)
from bollinger_glft import compute_bollinger_quotes, piecewise_tp_mult, run_bollinger_mm
from ou_glft import compute_ou_glft_quotes, run_ou_glft
from portfolio_task import build_l1_hbt_array


class TestBollingerMMV2(unittest.TestCase):
    def test_route1_piecewise_skew_and_red_light(self):
        # Monotonic decrease in TP multiplier as inventory grows 1 -> 5 units
        self.assertGreater(piecewise_tp_mult(1.0), piecewise_tp_mult(2.0))
        self.assertGreater(piecewise_tp_mult(2.0), piecewise_tp_mult(3.0))
        self.assertGreater(piecewise_tp_mult(3.0), piecewise_tp_mult(4.0))
        self.assertLess(piecewise_tp_mult(5.0), 0.0)

        z = np.zeros(SR_MAX, np.float64)
        zi = np.zeros(SR_MAX, np.int64)
        z8 = np.zeros(SR_MAX, np.int8)
        px_per_bp = 4060 * 1e-4

        # Route 1 (mode=5), long 1u at 4040 -> TP at mid=4060
        _, _, _, a1, _, _, _ = compute_bollinger_quotes(
            5, 0, 1.0, 5.0, 4040.0, 4060.0, 20.0, 4048.0, 4047, 4049, px_per_bp,
            False, False, False, False, False, False, 0.0001, 0.0, z, zi, z8, z, zi, z8,
        )
        # Route 1 (mode=5), long 5u at 4040 -> TP leans aggressively below entry (4037), clamped to bb_c+1=4031
        _, _, _, a5, _, _, _ = compute_bollinger_quotes(
            5, 0, 5.0, 5.0, 4040.0, 4060.0, 20.0, 4031.0, 4030, 4032, px_per_bp,
            False, False, False, False, False, False, 0.0001, 0.0, z, zi, z8, z, zi, z8,
        )
        self.assertEqual(a1, 4060)
        self.assertLess(a5, 4040)

        # Red light down (reg == -3) blocks new long opens
        ab, _, _, _, _, _, _ = compute_bollinger_quotes(
            5, -3, 1.0, 5.0, 4040.0, 4060.0, 20.0, 4030.0, 4029, 4031, px_per_bp,
            False, False, True, False, False, False, 0.0001, 0.0, z, zi, z8, z, zi, z8,
        )
        self.assertFalse(ab)

    def test_route2_ou_glft_quotes_and_breakout_collapse(self):
        px_per_bp = 4060 * 1e-4
        # Range (reg=0), price dipped to 4045 below mid_band=4060 -> alpha_eff=0.65 pulls fair up
        ab, bt, aa, at, _, aeff = compute_ou_glft_quotes(
            0, 0.0, 5.0, 4045.0, 4060.0, 20.0, 5.0, 2.0, 0.65, 0.90, 8.0, 4044, 4046, px_per_bp,
        )
        self.assertTrue(ab and aa)
        self.assertAlmostEqual(aeff, 0.65)
        self.assertLess(bt, 4045)
        self.assertGreater(at, 4060)

        # Breakout down (reg=-3) -> alpha_eff collapses to 0.0 and new long opens disabled!
        ab2, _, aa2, at2, _, aeff2 = compute_ou_glft_quotes(
            -3, 3.0, 5.0, 4020.0, 4060.0, 20.0, 5.0, 2.0, 0.65, 0.90, 8.0, 4019, 4021, px_per_bp,
        )
        self.assertAlmostEqual(aeff2, 0.0)
        self.assertFalse(ab2)
        self.assertTrue(aa2)
        self.assertLess(at2, 4025)  # heavy skew pulls closing ask down near BBO

    def test_synthetic_hbt_strict_partial_route1_and_route2(self):
        """End-to-end strict_partial (risk_adverse + partial_fill) test with ZERO hang."""
        from hftbacktest import (
            BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT,
            BacktestAsset, ROIVectorMarketDepthBacktest,
        )
        from hftbacktest.types import event_dtype

        t0 = 1_700_000_000_000_000_000
        tick = 0.0001
        lot = 0.1
        order_qty = 25.0
        n_sec = 720
        secs = np.arange(n_sec, dtype=np.int64)
        mids = np.full(n_sec, 0.4060, np.float64)
        for s in range(605, 635):
            mids[s] = 0.4060 - 0.0025 * np.sin(np.pi * (s - 605) / 30.0)
        for s in range(635, 690):
            mids[s] = 0.4060 + 0.0025 * np.sin(np.pi * (s - 635) / 55.0)
        mids = np.round(mids / tick) * tick

        ex_u = t0 + secs * 1_000_000_000
        loc_u = ex_u + 500_000
        bid_u = mids - tick
        ask_u = mids + tick
        bq_u = np.full(n_sec, 1000.0)
        aq_u = np.full(n_sec, 1000.0)

        with tempfile.TemporaryDirectory() as td:
            t_csv = Path(td) / 'u_trades.csv'
            pd.DataFrame({
                'timestamp': [(t0 + 620 * 1_000_000_000) // 1000],
                'local_timestamp': [(t0 + 620 * 1_000_000_000) // 1000 + 500],
                'side': ['sell'], 'price': [0.4040], 'amount': [100.0],
            }).to_csv(t_csv, index=False)
            usdt_arr, _ = build_l1_hbt_array(ex_u, loc_u, bid_u, ask_u, bq_u, aq_u, t_csv)

            def mk(ev, ts, px, qty):
                a = np.zeros(1, dtype=event_dtype)
                a['ev'] = ev
                a['exch_ts'] = ts
                a['local_ts'] = ts + 500_000
                a['px'] = px
                a['qty'] = qty
                return a[0]

            ev_c = []
            for s in range(n_sec):
                ts = t0 + s * 1_000_000_000
                ev_c.append(mk(DEPTH_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT, ts, mids[s] - tick, 200.0))
                ev_c.append(mk(DEPTH_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 1000, mids[s] + tick, 200.0))
                if s == 620:
                    ev_c.append(mk(TRADE_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 2000, 0.4030, 500.0))
                if s == 662:
                    ev_c.append(mk(TRADE_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 2000, 0.4088, 500.0))
            arr_c = np.array(ev_c, dtype=event_dtype)
            arr_c = arr_c[np.argsort(arr_c['local_ts'], kind='mergesort')]

            grid = np.array([t0 + s * 5_000_000_000 for s in range(0, 150)], np.int64)
            basis = np.zeros_like(grid, dtype=np.float64)
            bsigma = np.full_like(grid, 0.0001, dtype=np.float64)
            seed_cl = 0.4060 + 0.0010 * np.sin(np.linspace(0, 6 * np.pi, 360))
            seed_hi = seed_cl + 0.0003
            seed_lo = seed_cl - 0.0003

            for label in ('bb_mode2_strict', 'r1_mode5_strict', 'r2_ou_strict'):
                ac = (BacktestAsset().data(arr_c).linear_asset(1.0)
                      .constant_order_latency(1_000_000, 1_000_000)
                      .trading_value_fee_model(0.0, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(0.35).roi_ub(0.45).last_trades_capacity(1000)
                      .risk_adverse_queue_model().partial_fill_exchange())
                au = (BacktestAsset().data(usdt_arr).linear_asset(1.0)
                      .constant_order_latency(1_000_000, 1_000_000)
                      .trading_value_fee_model(0.0002, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(0.35).roi_ub(0.45).last_trades_capacity(1000)
                      .risk_adverse_queue_model().partial_fill_exchange())
                hbt = ROIVectorMarketDepthBacktest([ac, au])
                max_steps = 7100
                mid_arr = np.full(max_steps, np.nan)
                eq_tot = np.full(max_steps, np.nan)
                pos_c = np.full(max_steps, np.nan)
                eq_utc_1m = np.full(1440, np.nan)
                hour_snaps = np.full((25, 4), np.nan)
                diag = np.zeros(len(BB_DIAG_NAMES), np.int64)
                if label == 'r2_ou_strict':
                    res = run_ou_glft(
                        hbt, max_steps, t0, tick, tick, lot, order_qty, 5.0,
                        grid, basis, bsigma, seed_cl, seed_hi, seed_lo,
                        0.015, 0.65, 0.90, 1.75, 8.0, MIN_LIFE_DEFAULT_NS,
                        mid_arr, eq_tot, pos_c, eq_utc_1m, hour_snaps, diag,
                    )
                else:
                    m = 2 if label == 'bb_mode2_strict' else 5
                    res = run_bollinger_mm(
                        hbt, max_steps, t0, tick, tick, lot, order_qty, 5.0,
                        grid, basis, bsigma, seed_cl, seed_hi, seed_lo,
                        m, 1.75, 8.0, MIN_LIFE_DEFAULT_NS,
                        mid_arr, eq_tot, pos_c, eq_utc_1m, hour_snaps, diag,
                    )
                hbt.close()
                steps, _mc, tv_c, fee_c, tr_c, end_eq, _ep = res
                self.assertGreater(steps, WARMUP)
                self.assertTrue(np.isfinite(end_eq))
                if label != 'r1_mode5_strict':
                    self.assertAlmostEqual(fee_c, 0.0, places=9)


if __name__ == '__main__':
    unittest.main()
