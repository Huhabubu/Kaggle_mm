"""Audit-fixed unit + regression + end-to-end tests for portfolio_mm v6.1."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from portfolio_glft import (
    DIAG_NAMES, MAX_LAYERS, WARMUP,
    asym_layer_policy, compute_asym_ladder, compute_vol_cap, run_portfolio_glft, update_flow_shields,
)
from rolling_select import compute_agg_metrics, prior_dates
from portfolio_task import (
    build_l1_hbt_array, compute_causal_init_mid, compute_common_qty, ffill_utc_1m, lag_hbt_array,
)


class TestPortfolioMMV61(unittest.TestCase):
    def test_causal_init_mid_ignores_future(self):
        # Fix #1 regression: huge future price jump after t=60s MUST NOT affect init_mid or order_qty
        ts = np.array([0, 10, 30, 60, 120, 3600, 7200], np.int64) * 1_000_000_000
        mid = np.array([10.0, 10.1, 9.9, 10.0, 500.0, 900.0, 1000.0], np.float64)
        init_m = compute_causal_init_mid(ts, mid, 60 * 1_000_000_000)
        self.assertAlmostEqual(init_m, 10.0, places=4)
        self.assertAlmostEqual(compute_common_qty(init_m, 0.1, 10.0), 1.0)

    def test_flow_shield_hysteresis_hold(self):
        # Fix #8 regression: enter=-0.45, exit=-0.25, hold=3s
        t0 = 10_000_000_000
        hold = 3_000_000_000
        # Trigger bid shield at t0
        sb, sbu, sa, sau = update_flow_shields(t0, -0.50, 0.45, 0.25, hold, False, 0, False, 0)
        self.assertTrue(sb)
        self.assertFalse(sa)
        # At t0 + 1s (< 3s hold), even if flow recovers to 0.0, shield stays LOCKED ON
        sb, sbu, sa, sau = update_flow_shields(t0 + 1_000_000_000, 0.0, 0.45, 0.25, hold, sb, sbu, sa, sau)
        self.assertTrue(sb)
        # At t0 + 4s (>= 3s hold), if flow is -0.30 (still worse than exit=-0.25), stays ON
        sb, sbu, sa, sau = update_flow_shields(t0 + 4_000_000_000, -0.30, 0.45, 0.25, hold, sb, sbu, sa, sau)
        self.assertTrue(sb)
        # At t0 + 4s, once flow recovers to -0.20 (> -0.25), turns OFF cleanly
        sb, sbu, sa, sau = update_flow_shields(t0 + 4_000_000_000, -0.20, 0.45, 0.25, hold, sb, sbu, sa, sau)
        self.assertFalse(sb)

    def test_rolling_select_causality_and_metrics(self):
        # Strictly prior dates: NEVER includes target_day!
        ds = prior_dates('2026-06-01', 7)
        self.assertEqual(len(ds), 7)
        self.assertEqual(ds[0], '2026-05-25')
        self.assertEqual(ds[-1], '2026-05-31')
        self.assertNotIn('2026-06-01', ds)

        # Synthetic aggTrades: alternating bid=9.995 (ibm=True) & ask=10.005 (ibm=False) -> 10 bp eff spread & positive maker markout!
        n = 40
        ts = np.arange(n, dtype=np.int64) * 1000
        ibm = (np.arange(n) % 2 == 0)
        px = np.where(ibm, 9.995, 10.005)
        qty = np.full(n, 10.0)
        m = compute_agg_metrics(ts, px, qty, ibm)
        self.assertIsNotNone(m)
        self.assertAlmostEqual(m['eff_spread_bp'], 10.0, places=1)
        self.assertGreater(m['maker_mk_5s_bp'], 0.0)

    def test_vol_cap_scaling_and_reduce_only(self):
        # px_per_bp = 1.0 -> sigma_eff directly in bp/sqrt(s)
        # Normal vol (<= 1.5 bp/sqrt(s), <= ema_ref): full 10 units
        q, r = compute_vol_cap(10.0, 1, 1.2, 1.2, 1.0, 1.5, 1.0, 0.0)
        self.assertEqual((q, r), (10.0, 1.0))
        # 2x spike -> 5 units
        q, r = compute_vol_cap(10.0, 1, 3.0, 1.5, 1.0, 1.5, 1.0, 0.0)
        self.assertEqual((q, r), (5.0, 2.0))
        # 3x spike -> 3 units
        q, r = compute_vol_cap(10.0, 1, 4.5, 1.5, 1.0, 1.5, 1.0, 0.0)
        self.assertEqual((q, r), (3.0, 3.0))
        # 12x extreme storm with q_min=1 -> floored at 1 unit
        q, r = compute_vol_cap(10.0, 1, 18.0, 1.5, 1.0, 1.5, 1.0, 0.0)
        self.assertEqual(q, 1.0)
        # 4.5x storm with zero_thr=4.0 -> 0.0 (Reduce-Only!)
        q, r = compute_vol_cap(10.0, 1, 6.75, 1.5, 1.0, 1.5, 1.0, 4.0)
        self.assertEqual(q, 0.0)
        # Disabled mode (0) -> always 10.0
        q, r = compute_vol_cap(10.0, 0, 18.0, 1.5, 1.0, 1.5, 1.0, 4.0)
        self.assertEqual((q, r), (10.0, 1.0))

    def test_asym_layer_policy(self):
        self.assertEqual(asym_layer_policy(2, 0.0, False, False, 1, 2.0, 1.4), (2, 2, 1.0, 1.0))
        self.assertEqual(asym_layer_policy(2, 0.0, True, False, 1, 2.0, 1.4), (1, 2, 1.4, 1.0))
        self.assertEqual(asym_layer_policy(2, 2.0, False, False, 1, 2.0, 1.4), (1, 2, 1.0, 1.0))
        self.assertEqual(asym_layer_policy(2, -2.0, False, False, 1, 2.0, 1.4), (2, 1, 1.0, 1.0))

    def test_same_ts_multi_jump_zero_ghost_levels_and_valid_order(self):
        """Fix #2 & #3 regression: identical-timestamp multi-tick jump + stale packet + skewed trades -> ZERO ghost BBO."""
        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        from hftbacktest.data.validation import validate_event_order

        t0_us = 1_700_000_000_000_000
        # Row 0: bid=10.00, ask=10.05
        # Rows 1,2,3: IDENTICAL local_ts=T1 & exch_ts=E1 jumping bid 10.01 -> 10.02 -> 10.03!
        # Row 4: STALE out-of-order exch_ts (E1 - 10) -> must be dropped!
        # Row 5: bid drops back to 9.99, ask drops to 10.01!
        T1 = t0_us + 1_000_000
        T2 = t0_us + 2_000_000
        ex_u = np.array([t0_us, T1, T1, T1, T1 - 10, T2], np.int64) * 1000
        loc_u = np.array([t0_us + 500, T1 + 500, T1 + 500, T1 + 500, T1 + 600, T2 + 500], np.int64) * 1000
        bid_u = np.array([10.00, 10.01, 10.02, 10.03, 10.04, 9.99], np.float64)
        bq_u = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 42.0], np.float64)
        ask_u = np.array([10.05, 10.06, 10.07, 10.08, 10.09, 10.01], np.float64)
        aq_u = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 33.0], np.float64)

        with tempfile.TemporaryDirectory() as td:
            t_csv = Path(td) / 'trades.csv'
            # Inject trade whose exch_ts is BEFORE T1 but local_ts is AFTER T1 (tests EXCH/LOCAL split!)
            pd.DataFrame({
                'timestamp': [T1 - 500, T2 + 100],
                'local_timestamp': [T1 + 700, T2 + 900],
                'side': ['buy', 'sell'],
                'price': [10.02, 9.99],
                'amount': [5.0, 5.0],
            }).to_csv(t_csv, index=False)

            arr, dropped = build_l1_hbt_array(ex_u, loc_u, bid_u, ask_u, bq_u, aq_u, t_csv)
            self.assertEqual(dropped, 1)
            validate_event_order(arr)

            # Verify lagged array also passes official validate_event_order
            arr_lag = lag_hbt_array(arr, 5_000_000)
            validate_event_order(arr_lag)

            asset = (BacktestAsset().data(arr).linear_asset(1.0)
                     .constant_order_latency(1_000_000, 1_000_000)
                     .trading_value_fee_model(0.0002, 0.0005)
                     .tick_size(0.01).lot_size(0.1).roi_lb(9.0).roi_ub(11.0))
            hbt = ROIVectorMarketDepthBacktest([asset])
            hbt.elapse(0)
            hbt.elapse(3_000_000_000)
            book = hbt.depth(0)
            # CRITICAL ASSERTIONS: ZERO ghost levels at 10.00, 10.01, 10.02, 10.03, 10.04!
            self.assertEqual(book.best_bid_tick, 999)
            self.assertEqual(book.best_ask_tick, 1001)
            self.assertAlmostEqual(book.bid_qty_at_tick(999), 42.0)
            self.assertAlmostEqual(book.ask_qty_at_tick(1001), 33.0)
            for ghost_tick in (1000, 1001, 1002, 1003, 1004):
                self.assertEqual(book.bid_qty_at_tick(ghost_tick), 0.0, f'ghost bid left at tick {ghost_tick}!')
            for ghost_tick in (1005, 1006, 1007, 1008, 1009):
                self.assertEqual(book.ask_qty_at_tick(ghost_tick), 0.0, f'ghost ask left at tick {ghost_tick}!')
            hbt.close()

    def test_end_to_end_audit_fixed_arms(self):
        from hftbacktest import (
            BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT,
            BacktestAsset, ROIVectorMarketDepthBacktest,
        )
        from hftbacktest.types import event_dtype

        t0 = 1_700_000_000_000_000_000
        tick = 0.01
        lot = 0.1
        order_qty = 1.0

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bbo_rows = []
            for sec in range(0, 631, 5):
                ts_us = (t0 + sec * 1_000_000_000) // 1000
                bbo_rows.append((ts_us, ts_us + 500, 9.99, 100.0, 10.01, 100.0))
            ex_u = np.array([r[0] for r in bbo_rows], np.int64) * 1000
            loc_u = np.array([r[1] for r in bbo_rows], np.int64) * 1000
            bid_u = np.array([r[2] for r in bbo_rows], np.float64)
            bq_u = np.array([r[3] for r in bbo_rows], np.float64)
            ask_u = np.array([r[4] for r in bbo_rows], np.float64)
            aq_u = np.array([r[5] for r in bbo_rows], np.float64)

            t_csv = tdp / 'usdt_trades.csv'
            pd.DataFrame({
                'timestamp': [(t0 + 608 * 1_000_000_000) // 1000],
                'local_timestamp': [(t0 + 608 * 1_000_000_000) // 1000 + 500],
                'side': ['sell'],
                'price': [9.99],
                'amount': [200.0],
            }).to_csv(t_csv, index=False)

            usdt_arr, _ = build_l1_hbt_array(ex_u, loc_u, bid_u, ask_u, bq_u, aq_u, t_csv)

            def make_ev(ev_type, ts, px, qty):
                a = np.zeros(1, dtype=event_dtype)
                a['ev'] = ev_type
                a['exch_ts'] = ts
                a['local_ts'] = ts + 500_000
                a['px'] = px
                a['qty'] = qty
                return a[0]

            ev_c = []
            for sec in range(0, 631, 5):
                ts = t0 + sec * 1_000_000_000
                ev_c.append(make_ev(DEPTH_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT, ts, 9.99, 50.0))
                ev_c.append(make_ev(DEPTH_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 1000, 10.01, 50.0))
            ev_c.append(make_ev(TRADE_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, t0 + 610 * 1_000_000_000, 9.80, 200.0))
            arr_c = np.array(ev_c, dtype=event_dtype)
            arr_c = arr_c[np.argsort(arr_c['local_ts'], kind='mergesort')]

            grid = np.array([t0 + s * 5_000_000_000 for s in range(0, 127)], np.int64)
            basis = np.zeros_like(grid, dtype=np.float64)
            bsigma = np.full_like(grid, 0.001, dtype=np.float64)

            for label, lag_ns, lat_ns, strict in (
                ('a3_asym_hyst', 0, 1_000_000, False),
                ('a3_strict_partial', 0, 1_000_000, True),
                ('a3_lag5ms_rtt4ms', 5_000_000, 4_000_000, False),
            ):
                u_feed = lag_hbt_array(usdt_arr, lag_ns)
                ac = (BacktestAsset().data(arr_c).linear_asset(1.0)
                      .constant_order_latency(lat_ns, lat_ns)
                      .trading_value_fee_model(0.0, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(9.0).roi_ub(11.0).last_trades_capacity(1000))
                au = (BacktestAsset().data(u_feed).linear_asset(1.0)
                      .constant_order_latency(lat_ns, lat_ns)
                      .trading_value_fee_model(0.0002, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(9.0).roi_ub(11.0).last_trades_capacity(1000))
                if strict:
                    ac = ac.risk_adverse_queue_model().partial_fill_exchange()
                    au = au.risk_adverse_queue_model().partial_fill_exchange()
                else:
                    ac = ac.power_prob_queue_model(2.0).no_partial_fill_exchange()
                    au = au.power_prob_queue_model(2.0).no_partial_fill_exchange()

                hbt = ROIVectorMarketDepthBacktest([ac, au])
                max_steps = 6250
                mid_arr = np.full(max_steps, np.nan)
                eq_tot = np.full(max_steps, np.nan)
                eq_c = np.full(max_steps, np.nan)
                eq_u = np.full(max_steps, np.nan)
                pos_c = np.full(max_steps, np.nan)
                pos_u = np.full(max_steps, np.nan)
                eq_utc_1m = np.full(1440, np.nan)
                hour_snaps = np.full((25, 4), np.nan)
                diag = np.zeros(len(DIAG_NAMES), np.int64)

                res = run_portfolio_glft(
                    hbt, max_steps, t0, tick, tick, lot, order_qty, 10.0,
                    grid + np.int64(lag_ns), basis, bsigma,
                    True, 0.5, 0.01, 3.0, 2.5, 3.5,
                    0.30, 0.55, 0.50, 2, 3, 5_000_000_000,
                    2, 1.50, True, 1, 0.45, 0.25, 3_000_000_000, 2.0, 1.40,
                    1, 1.5, 1.0, 0.0, 4.0, 6.0,
                    0, 99.0, 0.0, 99.0,
                    mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, eq_utc_1m, hour_snaps, diag,
                )
                hbt.close()
                (steps, _, _, tv_c, fee_c, tr_c, _, _, _,
                 end_eq_tot, end_eq_c, end_eq_u, end_pos_c, _) = res
                self.assertGreater(steps, WARMUP)
                self.assertGreater(tr_c, 0, f'{label} expected USDC fill')
                self.assertAlmostEqual(fee_c, 0.0, places=9)
                self.assertTrue(np.isfinite(end_eq_tot))
                self.assertGreater(diag[9], 0, f'{label} expected bid flow shield trigger')
                # Verify UTC-minute buckets & hourly funding snapshots were populated
                self.assertTrue(np.isfinite(eq_utc_1m[10]))
                self.assertTrue(np.isfinite(hour_snaps[0, 2]))
                self.assertTrue(np.isfinite(hour_snaps[24, 2]))
                clean_1m = ffill_utc_1m(eq_utc_1m)
                self.assertEqual(len(clean_1m), 1440)
                self.assertTrue(np.all(np.isfinite(clean_1m)))


if __name__ == '__main__':
    unittest.main()
