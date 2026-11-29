"""Unit + end-to-end dual-asset smoke tests for portfolio_mm (Route A v6 + Route B)."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _c in (THIS_DIR.parent / 'mm' / 'code', Path('/tmp/mm/code')):
    if _c.is_dir():
        sys.path.insert(0, str(_c))
        break
from portfolio_glft import (
    DIAG_NAMES, MAX_LAYERS, WARMUP,
    asym_layer_policy, compute_asym_ladder, match_ladder_side, run_portfolio_glft,
)
from portfolio_task import build_l1_hbt_npz, compute_common_qty


class TestPortfolioMM(unittest.TestCase):
    def test_asym_layer_policy(self):
        # Neutral: symmetric 2 layers
        self.assertEqual(asym_layer_policy(2, 0.0, 0.1, 1, 0.45, 2.0, 1.4), (2, 2, 1.0, 1.0, 0, 0))
        # Strong sell waterfall on USDT -> bid collapses to 1 layer & widens 1.4x; ask stays 2 layers
        self.assertEqual(asym_layer_policy(2, 0.0, -0.60, 1, 0.45, 2.0, 1.4), (1, 2, 1.4, 1.0, 1, 0))
        # Strong buy waterfall on USDT -> ask collapses to 1 layer & widens 1.4x; bid stays 2 layers
        self.assertEqual(asym_layer_policy(2, 0.0, +0.60, 1, 0.45, 2.0, 1.4), (2, 1, 1.0, 1.4, 0, 1))
        # Heavy long inventory (q=+2) -> bid capped at 1 layer even in neutral flow
        self.assertEqual(asym_layer_policy(2, 2.0, 0.0, 1, 0.45, 2.0, 1.4), (1, 2, 1.0, 1.0, 0, 0))
        # Heavy short inventory (q=-2) -> ask capped at 1 layer
        self.assertEqual(asym_layer_policy(2, -2.0, 0.0, 1, 0.45, 2.0, 1.4), (2, 1, 1.0, 1.0, 0, 0))
        # asym_mode=0 disables flow/inventory asymmetry
        self.assertEqual(asym_layer_policy(2, 5.0, -0.90, 0, 0.45, 2.0, 1.4), (2, 2, 1.0, 1.0, 0, 0))

    def test_wide_ladder_prevents_tight_overlap(self):
        wb = np.zeros(MAX_LAYERS, np.int64)
        wa = np.zeros(MAX_LAYERS, np.int64)
        nb, na = compute_asym_ladder(1000.0, 0.0, 5.0, 5.0, 0.0, 999, 1001, True, 2, 2, 9, 9, wb, wa)
        self.assertEqual((nb, na), (2, 2))
        self.assertEqual(list(wb[:nb]), [995, 986])
        self.assertEqual(list(wa[:na]), [1005, 1014])

    def test_build_l1_npz_and_end_to_end_arms(self):
        from hftbacktest import (
            BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT,
            BacktestAsset, ROIVectorMarketDepthBacktest,
        )
        from hftbacktest.types import event_dtype

        t0 = 1_700_000_000_000_000_000
        tick = 0.01
        lot = 0.1
        order_qty = 1.0

        # Build synthetic USDT CSVs to verify build_l1_hbt_npz clears stale BBO levels accurately
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            bbo_rows = []
            for sec in range(0, 631, 5):
                ts_us = (t0 + sec * 1_000_000_000) // 1000
                # Move BBO up & down once during warmup to verify clear-old-before-set-new
                shift = 0.02 if sec == 100 else 0.0
                bbo_rows.append((ts_us, ts_us + 500, 9.99 + shift, 100.0, 10.01 + shift, 100.0))
            ex_u = np.array([r[0] for r in bbo_rows], np.int64) * 1000
            loc_u = np.array([r[1] for r in bbo_rows], np.int64) * 1000
            bid_u = np.array([r[2] for r in bbo_rows], np.float64)
            bq_u = np.array([r[3] for r in bbo_rows], np.float64)
            ask_u = np.array([r[4] for r in bbo_rows], np.float64)
            aq_u = np.array([r[5] for r in bbo_rows], np.float64)

            # Heavy USDT sell flow ($2000) at t=608s to trigger flow_shield_bid!
            t_csv = tdp / 'usdt_trades.csv'
            pd.DataFrame({
                'timestamp': [(t0 + 608 * 1_000_000_000) // 1000, (t0 + 612 * 1_000_000_000) // 1000],
                'local_timestamp': [(t0 + 608 * 1_000_000_000) // 1000 + 500, (t0 + 612 * 1_000_000_000) // 1000 + 500],
                'side': ['sell', 'buy'],
                'price': [9.99, 10.01],
                'amount': [200.0, 500.0],
            }).to_csv(t_csv, index=False)

            usdt_npz = tdp / 'usdt_l1.npz'
            n_ev = build_l1_hbt_npz(ex_u, loc_u, bid_u, ask_u, bq_u, aq_u, t_csv, usdt_npz)
            self.assertGreater(n_ev, len(bbo_rows) * 2)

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
            # Deep 200bp sweep at t=610s hits both normal and 15bp pin-arb USDC bids
            ev_c.append(make_ev(TRADE_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT, t0 + 610 * 1_000_000_000, 9.50, 200.0))
            arr_c = np.array(ev_c, dtype=event_dtype)
            arr_c = arr_c[np.argsort(arr_c['local_ts'], kind='mergesort')]

            grid = np.array([t0 + s * 5_000_000_000 for s in range(0, 127)], np.int64)
            basis = np.zeros_like(grid, dtype=np.float64)
            bsigma = np.full_like(grid, 0.001, dtype=np.float64)

            # Test (a3_asym, a4_tail_no_fire_at_1u, b1_pin_arb_15bp, a3_strict_partial)
            cases = [
                ('a3_asym',  3.0, 2, 1, 0, 99.0, 0.0, 99.0, False),
                ('a4_tail',  3.0, 2, 1, 1,  7.0, 4.0,  9.5, False),
                ('b1_pin15', 15.0, 1, 0, 2, 1.0, 0.0,  1.0, False),
                ('a3_strict', 3.0, 2, 1, 0, 99.0, 0.0, 99.0, True),
            ]
            for label, min_bp, nl, asym, hm, ht, hs, mut, strict in cases:
                ac = (BacktestAsset().data(arr_c).linear_asset(1.0)
                      .constant_order_latency(1_000_000, 1_000_000)
                      .trading_value_fee_model(0.0, 0.0005)
                      .tick_size(tick).lot_size(lot).roi_lb(9.0).roi_ub(11.0).last_trades_capacity(1000))
                au = (BacktestAsset().data(str(usdt_npz)).linear_asset(1.0)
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

                res = run_portfolio_glft(
                    hbt, max_steps, tick, tick, lot, order_qty, 10.0,
                    grid, basis, bsigma,
                    True, 0.5, 0.01, min_bp, 2.5, 3.5,
                    0.30, 0.55, 0.50, 2, 3, 5_000_000_000,
                    nl, 1.50, True, asym, 0.45, 2.0, 1.40,
                    hm, ht, hs, mut,
                    mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, diag,
                )
                hbt.close()
                steps, _, _, _, fee_c, tr_c, _, fee_u, tr_u = res
                self.assertGreater(steps, WARMUP)
                self.assertGreater(tr_c, 0, f'{label} expected USDC fill')
                self.assertAlmostEqual(fee_c, 0.0, places=9)
                if asym == 1:
                    self.assertGreater(diag[9], 0, f'{label} expected USDT sell flow to trigger flow_shield_bid')
                if label == 'a4_tail':
                    # Only 1-2 units filled < hedge_trig=7.0 -> ZERO USDT fees paid!
                    self.assertEqual(tr_u, 0)
                    self.assertAlmostEqual(fee_u, 0.0, places=9)
                if label == 'b1_pin15':
                    # Route B 15bp pin catcher MUST hedge immediately on USDT taker and flatten net pos!
                    self.assertGreater(tr_u, 0)
                    self.assertGreater(fee_u, 0.0)
                    self.assertAlmostEqual(pos_c[steps - 1] + pos_u[steps - 1], 0.0, places=6)


if __name__ == '__main__':
    unittest.main()
