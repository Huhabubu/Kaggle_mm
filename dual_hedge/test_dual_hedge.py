"""Unit + end-to-end dual-asset HBT smoke tests for dual_hedge."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_glft import (
    DIAG_NAMES, MAX_LAYERS, STEP_NS, WARMUP,
    compute_ladder_ticks, match_ladder_side, run_dual_glft, should_cancel_order,
)
from dual_task import compute_common_qty


class TestDualHedgeUnit(unittest.TestCase):
    def test_common_order_qty_10usdc(self):
        # HBAR ~$0.20, lot=1 -> 50 HBAR = $10.00
        q_hbar = compute_common_qty(0.20, 1.0, 10.0)
        self.assertAlmostEqual(q_hbar, 50.0)
        self.assertAlmostEqual(q_hbar * 0.20, 10.0)
        # LTC ~$80.00, lot=0.001 -> 0.125 LTC = $10.00
        q_ltc = compute_common_qty(80.0, 0.001, 10.0)
        self.assertAlmostEqual(q_ltc, 0.125)
        # High price coin ~$500, lot=0.01 -> min >= $6 notional floor
        q_hi = compute_common_qty(500.0, 0.01, 10.0)
        self.assertGreaterEqual(q_hi * 500.0, 6.0)

    def test_exact_match_never_self_cancels(self):
        self.assertFalse(should_cancel_order(True, 99, 99, 100.0, True, 2, 3, 2.0, 0, 5_000_000_000))
        self.assertFalse(should_cancel_order(False, 101, 101, 100.0, True, 2, 3, 2.0, 0, 5_000_000_000))
        self.assertTrue(should_cancel_order(True, 99, 99, 100.0, False, 2, 3, 2.0, 0, 5_000_000_000))

    def test_ladder_ticks_passive_and_ordered(self):
        wb = np.zeros(MAX_LAYERS, np.int64)
        wa = np.zeros(MAX_LAYERS, np.int64)
        nb, na = compute_ladder_ticks(1000.0, 0.0, 5.0, 1.0, 999, 1001, True, 2, 4, wb, wa)
        self.assertEqual((nb, na), (2, 2))
        self.assertEqual(list(wb[:nb]), [995, 991])
        self.assertEqual(list(wa[:na]), [1005, 1009])
        # Clamp strictly passive when fair wants to cross
        nb2, na2 = compute_ladder_ticks(1000.0, 0.0, 0.2, 0.0, 999, 1001, False, 2, 3, wb, wa)
        self.assertEqual(list(wb[:nb2]), [999, 996])
        self.assertEqual(list(wa[:na2]), [1001, 1004])

    def test_queue_preserving_shift_keeps_buy2_as_new_buy1(self):
        # User's core idea: resting bids at [100, 98]; fair drops so desired bids become [98, 96].
        # 100 violates hard guard (res_tick=100.5, hard_min=2.0 -> 100 > 98.5), while 98 matches new buy1!
        ord_px = np.array([100, 98, 0, 0, 0, 0, 0, 0], np.int64)
        ord_cxl = np.array([1, 1, 0, 0, 0, 0, 0, 0], np.int8)
        ord_age = np.array([6_000_000_000, 6_000_000_000, 0, 0, 0, 0, 0, 0], np.int64)
        want_px = np.array([98, 96, 0, 0], np.int64)
        out_cxl = np.zeros(MAX_LAYERS * 2, np.int8)
        out_sub = np.zeros(MAX_LAYERS, np.int8)

        ex, hy, nc, ns = match_ladder_side(
            True, ord_px, ord_cxl, ord_age, 2,
            want_px, 2, 100.5, 2, 3, 2.0, 5_000_000_000,
            out_cxl, out_sub,
        )
        # 98 MUST be preserved via Pass 1 exact match (not cancelled!)
        self.assertEqual(ex, 1)
        self.assertEqual(hy, 0)
        self.assertEqual(nc, 1)
        self.assertEqual(out_cxl[0], 1)  # cancel 100
        self.assertEqual(out_cxl[1], 0)  # KEEP 98!
        # Next tick after 100 cancels (only 98 left): 98 kept, 96 submitted!
        ord_px2 = np.array([98, 0, 0, 0, 0, 0, 0, 0], np.int64)
        ord_cxl2 = np.array([1, 0, 0, 0, 0, 0, 0, 0], np.int8)
        ex2, hy2, nc2, ns2 = match_ladder_side(
            True, ord_px2, ord_cxl2, ord_age, 1,
            want_px, 2, 100.5, 2, 3, 2.0, 5_000_000_000,
            out_cxl, out_sub,
        )
        self.assertEqual((ex2, hy2, nc2, ns2), (1, 0, 0, 1))
        self.assertEqual(out_cxl[0], 0)
        self.assertEqual(out_sub[1], 1)  # submit 96

    def test_inventory_cap_shrinks_ladder(self):
        ord_px = np.array([100, 98, 0, 0, 0, 0, 0, 0], np.int64)
        ord_cxl = np.array([1, 1, 0, 0, 0, 0, 0, 0], np.int8)
        ord_age = np.array([1_000_000_000, 1_000_000_000, 0, 0, 0, 0, 0, 0], np.int64)
        want_px = np.array([100, 0, 0, 0], np.int64)
        out_cxl = np.zeros(MAX_LAYERS * 2, np.int8)
        out_sub = np.zeros(MAX_LAYERS, np.int8)
        ex, hy, nc, ns = match_ladder_side(
            True, ord_px, ord_cxl, ord_age, 2,
            want_px, 1, 103.0, 2, 3, 2.0, 5_000_000_000,
            out_cxl, out_sub,
        )
        self.assertEqual((ex, nc, ns), (1, 1, 0))
        self.assertEqual(out_cxl[0], 0)
        self.assertEqual(out_cxl[1], 1)

    def test_end_to_end_dual_asset_hbt_backtest(self):
        """Real 2-asset ROIVectorMarketDepthBacktest smoke test (maker & taker hedge + strict_partial)."""
        from hftbacktest import (
            BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT,
            BacktestAsset, ROIVectorMarketDepthBacktest,
        )
        from hftbacktest.types import event_dtype

        t0 = 1_700_000_000_000_000_000
        tick = 0.01
        lot = 0.1
        order_qty = 1.0  # $10 at $10.00

        def make_ev(ev_type, ts, px, qty):
            arr = np.zeros(1, dtype=event_dtype)
            arr['ev'] = ev_type
            arr['exch_ts'] = ts
            arr['local_ts'] = ts + 500_000
            arr['px'] = px
            arr['qty'] = qty
            return arr[0]

        ev_c = []
        ev_u = []
        # Populate 630s of stable BBO around $10.00 on both USDC and USDT
        for sec in range(0, 631, 5):
            ts = t0 + sec * 1_000_000_000
            ev_c.append(make_ev(DEPTH_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT, ts, 9.99, 50.0))
            ev_c.append(make_ev(DEPTH_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 1000, 10.01, 50.0))
            ev_u.append(make_ev(DEPTH_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT, ts, 9.99, 100.0))
            ev_u.append(make_ev(DEPTH_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts + 1000, 10.01, 100.0))

        # At t = 610s (after 600s warmup): sell sweep hits our USDC bid (9.97..9.99) -> fills us LONG on USDC!
        ts_fill = t0 + 610 * 1_000_000_000
        ev_c.append(make_ev(TRADE_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, ts_fill, 9.90, 200.0))
        # At t = 612s: buy trade sweeps USDT ask (10.01) -> fills our passive USDT SELL hedge!
        ts_hedge = t0 + 612 * 1_000_000_000
        ev_u.append(make_ev(TRADE_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT, ts_hedge, 10.02, 500.0))

        arr_c = np.array(ev_c, dtype=event_dtype)
        arr_u = np.array(ev_u, dtype=event_dtype)
        arr_c = arr_c[np.argsort(arr_c['local_ts'], kind='mergesort')]
        arr_u = arr_u[np.argsort(arr_u['local_ts'], kind='mergesort')]

        grid = np.array([t0 + s * 5_000_000_000 for s in range(0, 127)], np.int64)
        basis = np.zeros_like(grid, dtype=np.float64)
        bsigma = np.full_like(grid, 0.001, dtype=np.float64)

        for h_mode, strict in ((1, False), (2, False), (1, True)):
            ac = (BacktestAsset().data(arr_c).linear_asset(1.0)
                  .constant_order_latency(1_000_000, 1_000_000)
                  .trading_value_fee_model(0.0, 0.0005)
                  .tick_size(tick).lot_size(lot).roi_lb(9.0).roi_ub(11.0).last_trades_capacity(1000))
            au = (BacktestAsset().data(arr_u).linear_asset(1.0)
                  .constant_order_latency(1_000_000, 1_000_000)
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
            diag = np.zeros(len(DIAG_NAMES), np.int64)

            res = run_dual_glft(
                hbt, max_steps, tick, tick, lot, order_qty, 10.0,
                grid, basis, bsigma,
                True, 0.5, 0.01, 2.5, 2.5, 3.5,
                0.30, 0.55, 0.50, 2, 3, 5_000_000_000,
                2, 0.70, True, h_mode, 1.0, 4.0,
                mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, diag,
            )
            hbt.close()
            steps, max_c, max_net, tv_c, fee_c, tr_c, tv_u, fee_u, tr_u = res
            self.assertGreater(steps, WARMUP)
            self.assertGreater(tr_c, 0, f'expected USDC fill in mode {h_mode} strict={strict}')
            self.assertGreater(tr_u, 0, f'expected USDT hedge fill in mode {h_mode} strict={strict}')
            self.assertAlmostEqual(fee_c, 0.0, places=9)  # 0% USDC maker fee
            self.assertGreater(fee_u, 0.0)                # VIP0 USDT fee charged
            # End net position must be flattened to 0 by the USDT hedger!
            self.assertAlmostEqual(pos_c[steps - 1] + pos_u[steps - 1], 0.0, places=6)


if __name__ == '__main__':
    unittest.main()
