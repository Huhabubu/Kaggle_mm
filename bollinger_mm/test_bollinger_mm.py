"""Unit, causality, quote-placement, and synthetic HBT E2E tests for bollinger_mm."""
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

from bollinger_glft import (
    BARS_15M_MAX, BB15_WIN, BB1_WIN, BB_DIAG_NAMES, H15_WIN,
    MIN_LIFE_DEFAULT_NS, SR_MAX, WARMUP,
    classify_15m_regime, compute_bollinger_quotes, run_bollinger_mm,
    seed_bollinger_state, should_cancel_bb_order,
)
from portfolio_task import build_l1_hbt_array


class TestBollingerMM(unittest.TestCase):
    def test_causal_seeding_ignores_future_bars(self):
        n = 360
        base = 0.4050 + 0.0020 * np.sin(np.linspace(0, 8 * np.pi, n))
        hi = base + 0.0005
        lo = base - 0.0005
        lo[120:135] = 0.4000

        def run_seed(cl_a, hi_a, lo_a):
            bb1 = np.zeros(BB1_WIN, np.float64)
            bb15 = np.zeros(BB15_WIN, np.float64)
            m15 = np.zeros(H15_WIN, np.float64)
            s15 = np.zeros(H15_WIN, np.float64)
            bh = np.zeros(BARS_15M_MAX, np.float64)
            bl = np.zeros(BARS_15M_MAX, np.float64)
            spx = np.zeros(SR_MAX, np.float64)
            st = np.zeros(SR_MAX, np.int64)
            sa = np.zeros(SR_MAX, np.int8)
            rpx = np.zeros(SR_MAX, np.float64)
            rt = np.zeros(SR_MAX, np.int64)
            ra = np.zeros(SR_MAX, np.int8)
            seed_bollinger_state(cl_a, hi_a, lo_a, bb1, bb15, m15, s15, bh, bl, spx, st, sa, rpx, rt, ra)
            return bb1, bb15, spx, sa

        bb1_a, bb15_a, spx_a, sa_a = run_seed(base[:240], hi[:240], lo[:240])
        base2 = base.copy()
        base2[240:] = 9.9999
        bb1_b, bb15_b, spx_b, _ = run_seed(base2[:240], hi[:240], lo[:240])
        np.testing.assert_allclose(bb1_a, bb1_b)
        np.testing.assert_allclose(bb15_a, bb15_b)
        np.testing.assert_allclose(spx_a, spx_b)
        self.assertGreater(int(np.sum(sa_a)), 0, 'expected confirmed causal Swing Low')

    def test_regime_classification(self):
        self.assertEqual(classify_15m_regime(0.2, 0.05, 1.00), 0)
        self.assertEqual(classify_15m_regime(0.8, 0.40, 1.02), 1)
        self.assertEqual(classify_15m_regime(-0.8, -0.40, 1.02), -1)
        self.assertEqual(classify_15m_regime(2.3, 0.60, 1.15), 3)
        self.assertEqual(classify_15m_regime(-2.3, -0.60, 1.15), -3)

    def test_quote_placement_modes_a_b_c(self):
        spx = np.zeros(SR_MAX, np.float64)
        st = np.zeros(SR_MAX, np.int64)
        sa = np.zeros(SR_MAX, np.int8)
        rpx = np.zeros(SR_MAX, np.float64)
        rt = np.zeros(SR_MAX, np.int64)
        ra = np.zeros(SR_MAX, np.int8)
        tick_c = 0.0001
        px_per_bp = 4060 * 1e-4

        ab, bt, aa, at, _, _, _ = compute_bollinger_quotes(
            1, 0, 0.0, 5.0, 0.0, 4060.0, 20.0, 4060.0, 4059, 4061, px_per_bp,
            False, False, False, False, tick_c, 0.0, spx, st, sa, rpx, rt, ra,
        )
        self.assertTrue(ab and aa)
        self.assertEqual(bt, 4040)
        self.assertEqual(at, 4080)

        ab, bt, aa, at, _, _, _ = compute_bollinger_quotes(
            1, 0, 1.0, 5.0, 4040.0, 4060.0, 20.0, 4048.0, 4047, 4049, px_per_bp,
            False, False, False, False, tick_c, 0.0, spx, st, sa, rpx, rt, ra,
        )
        self.assertEqual(at, 4060)
        self.assertLess(bt, 4040)

        ab, bt, aa, at, mb, ma, _ = compute_bollinger_quotes(
            2, 0, 0.0, 5.0, 0.0, 4060.0, 20.0, 4070.0, 4069, 4071, px_per_bp,
            False, False, False, False, tick_c, 0.0, spx, st, sa, rpx, rt, ra,
        )
        self.assertTrue(ab and aa and mb and not ma)
        self.assertEqual(bt, 4060)
        self.assertEqual(at, 4080)

        ab, bt, aa, at, _, _, _ = compute_bollinger_quotes(
            2, 0, 1.0, 5.0, 4060.0, 4060.0, 20.0, 4063.0, 4062, 4064, px_per_bp,
            False, False, False, False, tick_c, 0.0, spx, st, sa, rpx, rt, ra,
        )
        self.assertGreaterEqual(at, 4077)
        self.assertEqual(bt, 4040)

        ab, bt, aa, at, mb, _, _ = compute_bollinger_quotes(
            3, 1, 0.0, 5.0, 0.0, 4060.0, 20.0, 4070.0, 4069, 4071, px_per_bp,
            False, False, False, False, tick_c, 0.0, spx, st, sa, rpx, rt, ra,
        )
        self.assertTrue(ab and mb)
        self.assertFalse(aa)
        self.assertEqual(bt, 4060)

        cxl = should_cancel_bb_order(
            True, 4040, 4039, True, True, 4042.0, 2.0, 20.0, 5_000_000_000, MIN_LIFE_DEFAULT_NS,
        )
        self.assertFalse(cxl)

    def test_synthetic_hbt_oscillating_round_trips(self):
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
                if s == 700:
                    ev_c.append(mk(TRADE_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 2000, 0.4055, 500.0))
            arr_c = np.array(ev_c, dtype=event_dtype)
            arr_c = arr_c[np.argsort(arr_c['local_ts'], kind='mergesort')]

            grid = np.array([t0 + s * 5_000_000_000 for s in range(0, 150)], np.int64)
            basis = np.zeros_like(grid, dtype=np.float64)
            bsigma = np.full_like(grid, 0.0001, dtype=np.float64)
            seed_cl = 0.4060 + 0.0010 * np.sin(np.linspace(0, 6 * np.pi, 360))
            seed_hi = seed_cl + 0.0003
            seed_lo = seed_cl - 0.0003

            for mode in (1, 2, 3, 4):
                ac = (BacktestAsset().data(arr_c).linear_asset(1.0)
                      .constant_order_latency(1_000_000, 1_000_000)
                      .trading_value_fee_model(0.0, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(0.35).roi_ub(0.45).last_trades_capacity(1000)
                      .power_prob_queue_model(2.0).no_partial_fill_exchange())
                au = (BacktestAsset().data(usdt_arr).linear_asset(1.0)
                      .constant_order_latency(1_000_000, 1_000_000)
                      .trading_value_fee_model(0.0002, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(0.35).roi_ub(0.45).last_trades_capacity(1000)
                      .power_prob_queue_model(2.0).no_partial_fill_exchange())
                hbt = ROIVectorMarketDepthBacktest([ac, au])
                max_steps = 7100
                mid_arr = np.full(max_steps, np.nan)
                eq_tot = np.full(max_steps, np.nan)
                pos_c = np.full(max_steps, np.nan)
                eq_utc_1m = np.full(1440, np.nan)
                hour_snaps = np.full((25, 4), np.nan)
                diag = np.zeros(len(BB_DIAG_NAMES), np.int64)
                res = run_bollinger_mm(
                    hbt, max_steps, t0, tick, tick, order_qty, 5.0,
                    grid, basis, bsigma, seed_cl, seed_hi, seed_lo,
                    mode, 1.75, 8.0, MIN_LIFE_DEFAULT_NS,
                    mid_arr, eq_tot, pos_c, eq_utc_1m, hour_snaps, diag,
                )
                hbt.close()
                steps, _mc, tv_c, fee_c, tr_c, end_eq, _ep = res
                self.assertGreater(steps, WARMUP)
                self.assertGreater(tr_c, 0, f'mode={mode} expected fills')
                if mode in (1, 2, 3):
                    self.assertAlmostEqual(fee_c, 0.0, places=9, msg=f'mode={mode} must be 0% GTX')
                self.assertTrue(np.isfinite(end_eq))


if __name__ == '__main__':
    unittest.main()
