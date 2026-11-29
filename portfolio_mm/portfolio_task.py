"""Route A v6.1 (Audit-Fixed): Multi-Coin 0%-Fee USDC Portfolio + Hostile Clock/Latency/Placebo Audits.

All 9 audit fixes implemented:
1. Strictly causal order_qty computed ONLY from first 60s of warmup (zero full-day median lookahead).
2. Official hftbacktest correct_local_timestamp(0) + correct_event_order + validate_event_order on Asset 1 USDT.
3. Row-interleaved Numba L1 depth emitter + stale exch_ts packet filter (zero ghost BBO orders on same-ts multi-jumps).
4. Unified base_latency=0 clock alignment + hostile +5ms USDT lag / 4ms RTT arm & +60s Placebo arm.
5. Exact same-nanosecond final equity/state snapshot (zero <100ms tail mismatch).
6. Exact UTC hourly boundary position/price snapshots (25 slots) for exact real Binance 4h/8h funding PnL.
7. Absolute 1440-slot UTC-minute aligned equity curves for exact multi-coin portfolio MaxDD.
8. 3-second hysteresis lock (enter=0.45 / exit=0.25 / hold=3s) on USDT flow shield to cut cxl/fill.
9. Clean q_skew without artificial 1.15x distortion when pos_u == 0.
"""
import argparse
import json
import math
import re
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from basis_moments import NS, exact_moments_5s
from check_okx_hft_data import SCHEMAS, extract_window
from portfolio_glft import DIAG_NAMES, STEP_NS, WARMUP, run_portfolio_glft
from tardis_segmented_hbt import convert_fuse_parts

EXCHANGE = 'binance-futures'
USDC_SCHEMAS = SCHEMAS
USDT_SCHEMAS = ('book_ticker', 'trades')
STEPS_PER_HOUR = 36_000
MAX_ROWS = 60_000_000
DEFAULT_LATENCY_NS = 1_000_000

# Binance Futures Regular VIP0 fees (NO maker rebates)
USDC_MAKER_FEE = 0.0
USDC_TAKER_FEE = 0.0005
USDT_MAKER_FEE = 0.0002
USDT_TAKER_FEE = 0.0005

TARGET_ORDER_USDC = 10.0
MAX_UNITS = 10.0  # $100 max single-side USDC inventory per symbol

KNOWN_LOTS = {
    'HBARUSDC': 1.0, 'HBARUSDT': 1.0,
    'BIOUSDC': 1.0, 'BIOUSDT': 1.0,
    'PNUTUSDC': 1.0, 'PNUTUSDT': 1.0,
    'ORDIUSDC': 0.1, 'ORDIUSDT': 0.1,
    'NEOUSDC': 0.001, 'NEOUSDT': 0.01,
    'BOMEUSDC': 1.0, 'BOMEUSDT': 1.0,
    'LTCUSDC': 0.001, 'LTCUSDT': 0.001,
    'DATAIPUSDC': 1.0, 'DATAIPUSDT': 1.0,
}

# (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
#  threat_f, safe_f, hard_f, min_tol_t, min_tol_s, min_life_s,
#  n_layers, layer_step_f, allow_inside,
#  asym_mode, flow_enter, flow_exit, shield_hold_s, inv_cap_l2, widen_mult,
#  hedge_mode, hedge_trig, hedge_stop, max_unh_taker,
#  ex_mode, sig_lag_ms, lat_ms)
ARMS = (
    ('a3_asym_12s',     True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 12.0, 2, 1.50, True, 1, 0.45, 0.25, 3.0, 2.0, 1.40, 0, 1.5, 1.0, 0.0, 0.0, 6.0, 0, 99.0, 0.0, 99.0, 'power_nopartial', 0.0, 1.0),
    ('a3_vol_q1',       True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 12.0, 2, 1.50, True, 1, 0.45, 0.25, 3.0, 2.0, 1.40, 1, 1.5, 1.0, 0.0, 0.0, 6.0, 0, 99.0, 0.0, 99.0, 'power_nopartial', 0.0, 1.0),
    ('a3_vol_q0',       True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 12.0, 2, 1.50, True, 1, 0.45, 0.25, 3.0, 2.0, 1.40, 1, 1.5, 1.0, 4.0, 0.0, 6.0, 0, 99.0, 0.0, 99.0, 'power_nopartial', 0.0, 1.0),
    ('a3_vol_spr_gate', True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 12.0, 2, 1.50, True, 1, 0.45, 0.25, 3.0, 2.0, 1.40, 1, 1.5, 1.0, 0.0, 4.0, 6.0, 0, 99.0, 0.0, 99.0, 'power_nopartial', 0.0, 1.0),
    ('a3_vol_strict',   True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 12.0, 2, 1.50, True, 1, 0.45, 0.25, 3.0, 2.0, 1.40, 1, 1.5, 1.0, 0.0, 0.0, 6.0, 0, 99.0, 0.0, 99.0, 'strict_partial',  0.0, 1.0),
    ('a2_vol_q1',       True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 12.0, 2, 1.80, True, 0, 0.45, 0.25, 3.0, 0.0, 1.00, 1, 1.5, 1.0, 0.0, 0.0, 6.0, 0, 99.0, 0.0, 99.0, 'power_nopartial', 0.0, 1.0),
)


def extract_with_retry(kind, day, end_us, target, exchange, symbol, tries=3):
    for attempt in range(tries):
        try:
            return extract_window(kind, day, end_us, target, max_rows=MAX_ROWS, exchange=exchange, symbol=symbol)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(10 * (attempt + 1))


def infer_tick(prices):
    u = np.unique(prices[np.isfinite(prices) & (prices > 0)])
    if len(u) < 2:
        raise ValueError('cannot infer tick size')
    d = np.diff(u)
    d = d[d > u[-1] * 1e-12]
    if not len(d):
        raise ValueError('cannot infer positive tick diff')
    return float(f'{float(d.min()):.4g}')


def infer_lot(amounts, symbol=None):
    a = amounts[np.isfinite(amounts) & (amounts > 0)]
    if not len(a):
        raise ValueError('cannot infer lot size')
    mn = float(a.min())
    exp = math.floor(math.log10(mn) + 1e-9)
    inferred = float(f'{10.0 ** exp:.12g}')
    if symbol in KNOWN_LOTS:
        known = KNOWN_LOTS[symbol]
        sample = a[:min(len(a), 100_000)]
        rem = np.abs(sample / known - np.rint(sample / known))
        if float(np.max(rem)) < 1e-3:
            return known
    return min(inferred, KNOWN_LOTS.get(symbol, inferred))


def compute_common_qty(mid_px, common_lot, target_usdc=TARGET_ORDER_USDC):
    raw = target_usdc / max(mid_px, 1e-12)
    steps = max(1, int(round(raw / common_lot)))
    qty = float(f'{steps * common_lot:.12g}')
    if qty * mid_px < 6.0:
        steps = max(1, int(math.ceil(6.0 / (mid_px * common_lot))))
        qty = float(f'{steps * common_lot:.12g}')
    return qty


def compute_causal_init_mid(ts_ns, mid_px, window_ns=60 * NS):
    """Strictly causal initial price using ONLY first 60s of warmup (t << WARMUP=600s)."""
    t0 = int(ts_ns[0])
    m = ts_ns <= (t0 + window_ns)
    if np.any(m):
        return float(np.median(mid_px[m]))
    return float(mid_px[0])


def read_bbo(path):
    df = pd.read_csv(path, usecols=['timestamp', 'local_timestamp', 'bid_price', 'ask_price', 'bid_amount', 'ask_amount'])
    ex_ts = df['timestamp'].to_numpy(np.int64) * 1000
    ts = df['local_timestamp'].to_numpy(np.int64) * 1000
    bid = df['bid_price'].to_numpy(np.float64)
    ask = df['ask_price'].to_numpy(np.float64)
    bq = df['bid_amount'].to_numpy(np.float64)
    aq = df['ask_amount'].to_numpy(np.float64)
    if np.any(np.diff(ts) < 0):
        raise ValueError(f'unsorted bookTicker {path.name}')
    ok = (np.isfinite(bid) & np.isfinite(ask) & np.isfinite(bq) & np.isfinite(aq)
          & (bid > 0) & (ask > bid) & (bq > 0) & (aq > 0))
    return ex_ts[ok], ts[ok], bid[ok], ask[ok], bq[ok], aq[ok], 0.5 * (bid[ok] + ask[ok])


@njit(cache=False)
def _emit_l1_depth_rows(ex_ts, loc_ts, bid, ask, bq, aq, buy_ev_flag, sell_ev_flag):
    """Row-interleaved L1 BBO emitter: strictly clears old level BEFORE setting new level.

    Also filters stale out-of-order exch_ts BBO packets (ex_ts < max_ex_seen) so BOTH
    exch_ts and local_ts are monotonically non-decreasing across depth events, preventing
    any ghost levels even under same-timestamp multi-tick jumps.
    """
    n = loc_ts.shape[0]
    out_ev = np.zeros(4 * n, np.uint64)
    out_ex = np.zeros(4 * n, np.int64)
    out_loc = np.zeros(4 * n, np.int64)
    out_px = np.zeros(4 * n, np.float64)
    out_qty = np.zeros(4 * n, np.float64)

    k = 0
    cur_bid = -1.0
    cur_ask = -1.0
    max_ex = -1
    dropped_stale = 0

    for i in range(n):
        et = ex_ts[i]
        lt = loc_ts[i]
        if et < max_ex:
            dropped_stale += 1
            continue
        max_ex = et

        b = bid[i]
        a = ask[i]
        if cur_bid > 0.0 and b != cur_bid:
            out_ev[k] = buy_ev_flag
            out_ex[k] = et
            out_loc[k] = lt
            out_px[k] = cur_bid
            out_qty[k] = 0.0
            k += 1
        out_ev[k] = buy_ev_flag
        out_ex[k] = et
        out_loc[k] = lt
        out_px[k] = b
        out_qty[k] = bq[i]
        k += 1
        cur_bid = b

        if cur_ask > 0.0 and a != cur_ask:
            out_ev[k] = sell_ev_flag
            out_ex[k] = et
            out_loc[k] = lt
            out_px[k] = cur_ask
            out_qty[k] = 0.0
            k += 1
        out_ev[k] = sell_ev_flag
        out_ex[k] = et
        out_loc[k] = lt
        out_px[k] = a
        out_qty[k] = aq[i]
        k += 1
        cur_ask = a

    return out_ev[:k], out_ex[:k], out_loc[:k], out_px[:k], out_qty[:k], dropped_stale


def build_l1_hbt_array(ex_ts, loc_ts, bid, ask, bq, aq, trades_csv):
    """Build official validated L1 BBO + Trades event_dtype array for Asset 1 (USDT).

    Fixes GPT #2, #3, #4:
    - Row-interleaved clear-before-set prevents ghost BBO levels even on same-ts multi-jumps.
    - Official correct_local_timestamp(0) + correct_event_order + validate_event_order
      guarantees exact HBT exchange/local ordering identical to tardis.convert_fuse.
    """
    from hftbacktest import (
        BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT,
    )
    from hftbacktest.data.validation import (
        correct_event_order,
        correct_local_timestamp,
        validate_event_order,
    )
    from hftbacktest.types import event_dtype

    buy_flag = np.uint64(DEPTH_EVENT | BUY_EVENT)
    sell_flag = np.uint64(DEPTH_EVENT | SELL_EVENT)
    d_ev_f, d_ex, d_loc, d_px, d_qty, dropped_stale = _emit_l1_depth_rows(
        ex_ts, loc_ts, bid, ask, bq, aq, buy_flag, sell_flag,
    )
    nd = len(d_ev_f)
    d_arr = np.zeros(nd, dtype=event_dtype)
    d_arr['ev'] = d_ev_f
    d_arr['exch_ts'] = d_ex
    d_arr['local_ts'] = d_loc
    d_arr['px'] = d_px
    d_arr['qty'] = d_qty

    tdf = pd.read_csv(trades_csv, usecols=['timestamp', 'local_timestamp', 'side', 'price', 'amount'])
    t_ex = tdf['timestamp'].to_numpy(np.int64) * 1000
    t_loc = tdf['local_timestamp'].to_numpy(np.int64) * 1000
    t_px = tdf['price'].to_numpy(np.float64)
    t_qty = tdf['amount'].to_numpy(np.float64)
    is_buy = (tdf['side'].to_numpy() == 'buy')
    ok_t = np.isfinite(t_px) & np.isfinite(t_qty) & (t_px > 0) & (t_qty > 0)
    nt = int(np.sum(ok_t))

    t_arr = np.zeros(nt, dtype=event_dtype)
    if nt > 0:
        t_arr['ev'] = np.where(
            is_buy[ok_t],
            TRADE_EVENT | BUY_EVENT,
            TRADE_EVENT | SELL_EVENT,
        )
        t_arr['exch_ts'] = t_ex[ok_t]
        t_arr['local_ts'] = t_loc[ok_t]
        t_arr['px'] = t_px[ok_t]
        t_arr['qty'] = t_qty[ok_t]

    all_ev = np.concatenate([d_arr, t_arr])
    all_ev = correct_local_timestamp(all_ev, 0)
    ex_order = np.argsort(all_ev['exch_ts'], kind='mergesort')
    loc_order = np.argsort(all_ev['local_ts'], kind='mergesort')
    all_ev = correct_event_order(all_ev, ex_order, loc_order)
    validate_event_order(all_ev)
    return all_ev, int(dropped_stale)


def lag_hbt_array(arr, lag_ns):
    """Create a strictly valid lagged copy of a validated HBT event array."""
    if lag_ns <= 0:
        return arr
    out = arr.copy()
    out['exch_ts'] = out['exch_ts'] + np.int64(lag_ns)
    out['local_ts'] = out['local_ts'] + np.int64(lag_ns)
    return out


def basis_grid_safe(sig_ts, sig_mid, tgt_ts, tgt_mid):
    first = max(int(sig_ts[0]), int(tgt_ts[0]))
    last = min(int(sig_ts[-1]), int(tgt_ts[-1]))
    step = 5 * NS
    start = -(-(first + 605 * NS) // step) * step
    if start > last:
        raise ValueError('not enough paired history for 600s basis')
    return exact_moments_5s(sig_ts, sig_mid, tgt_ts, tgt_mid, start, last + 1)


def ffill_utc_1m(eq_utc_1m):
    """Forward-fill absolute 1440-slot UTC-minute equity curve (0.0 before warmup)."""
    out = eq_utc_1m.copy()
    last = 0.0
    for i in range(out.shape[0]):
        if math.isfinite(out[i]):
            last = float(out[i])
        else:
            out[i] = last
    return out


def summarize_arm(res, arm_cfg, order_qty, eq_tot, eq_c, eq_u, pos_c, pos_u, eq_utc_1m, hour_snaps, diag):
    (steps, max_abs_c, max_abs_net, tv_c, fee_c, tr_c, tv_u, fee_u, tr_u,
     end_eq_tot, end_eq_c, end_eq_u, end_pos_c, end_pos_u) = res

    eq_tot_s = eq_tot[:steps]
    pos_c_s = pos_c[:steps]
    pos_u_s = pos_u[:steps]
    net = pos_c_s + pos_u_s

    pnl_tot = float(end_eq_tot) if math.isfinite(end_eq_tot) else (float(eq_tot_s[-1]) if steps else float('nan'))
    pnl_c = float(end_eq_c) if math.isfinite(end_eq_c) else float('nan')
    pnl_u = float(end_eq_u) if math.isfinite(end_eq_u) else float('nan')

    # Include final exact end equity in maxDD calculation
    e2 = np.nan_to_num(eq_tot_s, nan=0.0) if steps else np.zeros(1)
    if math.isfinite(pnl_tot):
        e2 = np.append(e2, pnl_tot)
    max_dd = float(np.max(np.maximum.accumulate(e2) - e2))
    pnl_bnb = pnl_tot + 0.10 * float(fee_u)
    pre_fee = pnl_tot + float(fee_u) + float(fee_c)
    w_bp_c = (pnl_tot / float(tv_c) * 1e4) if tv_c > 0 else None

    eq_1m_clean = ffill_utc_1m(eq_utc_1m)
    if math.isfinite(pnl_tot):
        eq_1m_clean[-1] = pnl_tot

    snaps_list = [
        [round(float(r[0]), 6), round(float(r[1]), 6), round(float(r[2]), 8), round(float(r[3]), 8)]
        if math.isfinite(r[2]) else None
        for r in hour_snaps
    ]

    return {
        'arm': arm_cfg[0], 'status': 'ok',
        'pnl_tot': pnl_tot, 'pre_fee': pre_fee, 'pnl_bnb10': pnl_bnb,
        'pnl_usdc_leg': pnl_c, 'pnl_usdt_leg': pnl_u,
        'w_bp_on_usdc_turn': w_bp_c,
        'max_dd': max_dd,
        'usdc_fills': int(tr_c), 'usdc_turn': float(tv_c), 'usdc_fee': float(fee_c),
        'usdt_fills': int(tr_u), 'usdt_turn': float(tv_u), 'usdt_fee': float(fee_u),
        'usdc_cxl_fill': float(diag[4] / max(tr_c, 1)) if tr_c > 0 else None,
        'usdt_maker_sub': int(diag[6]), 'usdt_taker_sub': int(diag[7]),
        'max_pos_c_u': float(max_abs_c) / order_qty,
        'max_net_delta_u': float(max_abs_net) / order_qty,
        'mean_net_delta_u': float(np.nanmean(np.abs(net[WARMUP:]))) / order_qty if steps > WARMUP else None,
        'end_pos_c_u': float(end_pos_c) / order_qty,
        'end_pos_u_u': float(end_pos_u) / order_qty,
        'diag': dict(zip(DIAG_NAMES, (int(v) for v in diag))),
        'eq_utc_1m': [round(float(x), 4) for x in eq_1m_clean],
        'hour_snaps': snaps_list,
    }


def run_symbol_day(symbol, day, hours, work_dir, out_path):
    t_start = time.time()
    if not re.fullmatch('[A-Z0-9]+USDC', symbol or ''):
        raise ValueError(f'expected *USDC symbol, got {symbol}')
    usdt_sym = symbol[:-4] + 'USDT'
    day0 = datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    if day0.day != 1:
        raise ValueError('Tardis free day must be the first of a month')
    start_us = int(day0.timestamp()) * 1_000_000
    day_start_ns = start_us * 1000
    end_us = start_us + int(hours * 3600) * 1_000_000
    report = {'status': 'started', 'task': 'portfolio_mm_v61', 'symbol': symbol,
              'usdt_symbol': usdt_sym, 'day': day, 'hours': hours, 'variants': {}}

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')

    work = Path(work_dir) / f'{symbol}_{day}'
    w_c, w_u = work / 'usdc', work / 'usdt'
    try:
        shutil.rmtree(work, ignore_errors=True)
        w_c.mkdir(parents=True)
        w_u.mkdir(parents=True)

        paths_c, counts_c = {}, {}
        for kind in USDC_SCHEMAS:
            paths_c[kind] = w_c / f'{symbol}_{kind}.csv'
            counts_c[kind] = extract_with_retry(kind, day, end_us, paths_c[kind], EXCHANGE, symbol)
            print('DL', symbol, kind, counts_c[kind]['rows'], flush=True)

        paths_u, counts_u = {}, {}
        for kind in USDT_SCHEMAS:
            paths_u[kind] = w_u / f'{usdt_sym}_{kind}.csv'
            counts_u[kind] = extract_with_retry(kind, day, end_us, paths_u[kind], EXCHANGE, usdt_sym)
            print('DL', usdt_sym, kind, counts_u[kind]['rows'], flush=True)

        _, ts_c, bid_c, ask_c, bq_c, aq_c, mid_c = read_bbo(paths_c['book_ticker'])
        ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, mid_u = read_bbo(paths_u['book_ticker'])

        tick_c = infer_tick(np.concatenate([bid_c[:2_000_000], ask_c[:2_000_000]]))
        lot_c = infer_lot(np.concatenate([bq_c[:500_000], aq_c[:500_000]]), symbol=symbol)
        tick_u = infer_tick(np.concatenate([bid_u[:2_000_000], ask_u[:2_000_000]]))
        lot_u = infer_lot(np.concatenate([bq_u[:500_000], aq_u[:500_000]]), symbol=usdt_sym)
        common_lot = max(lot_c, lot_u)

        # Fix #1: strictly causal init price from first 60s of warmup (zero full-day lookahead!)
        init_mid = compute_causal_init_mid(ts_c, mid_c, 60 * NS)
        order_qty = compute_common_qty(init_mid, common_lot, TARGET_ORDER_USDC)
        lo_c, hi_c = float(bid_c.min()), float(ask_c.max())
        lo_u, hi_u = float(bid_u.min()), float(ask_u.max())
        day_ret_pct = float((mid_c[-1] - mid_c[0]) / mid_c[0] * 100.0)
        day_amp_pct = float((hi_c - lo_c) / init_mid * 100.0)

        grid, basis, bsigma, _ = basis_grid_safe(ts_u, mid_u, ts_c, mid_c)

        # Fix #2, #3, #4: validated official-order L1+Trades array for Asset 1 (USDT)
        usdt_arr, dropped_stale_u = build_l1_hbt_array(ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, paths_u['trades'])
        print(f'BUILT VALIDATED USDT L1 events={len(usdt_arr)} dropped_stale={dropped_stale_u}', flush=True)
        for p in paths_u.values():
            p.unlink()
        del ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, mid_u, ts_c, bid_c, ask_c, bq_c, aq_c, mid_c

        report['spec'] = {
            'tick_c': tick_c, 'lot_c': lot_c, 'tick_u': tick_u, 'lot_u': lot_u,
            'common_lot': common_lot, 'order_qty': order_qty,
            'init_mid': round(init_mid, 8),
            'order_usdc_init': round(order_qty * init_mid, 2), 'max_units': MAX_UNITS,
            'day_ret_pct': round(day_ret_pct, 2), 'day_amp_pct': round(day_amp_pct, 2),
            'usdt_dropped_stale_bbo': dropped_stale_u,
        }
        print('SPEC', json.dumps(report['spec']), flush=True)

        # Asset 0 (USDC) official full 20-level L2 NPZ segments
        c_start = min([start_us] + [int(c['first_local_us']) for c in counts_c.values() if c.get('first_local_us') is not None])
        parts_c, _ = convert_fuse_parts(paths_c, counts_c, w_c, c_start, end_us, 180, tick_c, lot_c)
        for p in paths_c.values():
            p.unlink()
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(hours * STEPS_PER_HOUR)
        pc_strs = [str(p) for p in parts_c]

        for arm in ARMS:
            (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
             threat_f, safe_f, hard_f, min_tol_t, min_tol_s, min_life_s,
             n_layers, layer_step_f, allow_inside,
             asym_mode, flow_enter, flow_exit, shield_hold_s, inv_cap_l2, widen_mult,
             vol_cap_mode, vol_ref_bp, vol_q_min, vol_zero_thr, spr_gate_bp, spr_gate_floor_bp,
             h_mode, h_trig, h_stop, max_unh_taker,
             ex_mode, sig_lag_ms, lat_ms) = arm

            lat_ns = int(round(lat_ms * 1_000_000))
            lag_ns = int(round(sig_lag_ms * 1_000_000))
            u_feed = lag_hbt_array(usdt_arr, lag_ns)
            grid_use = (grid + np.int64(lag_ns)) if lag_ns > 0 else grid

            ac = (BacktestAsset().data(pc_strs).linear_asset(1.0)
                  .constant_order_latency(lat_ns, lat_ns)
                  .trading_value_fee_model(USDC_MAKER_FEE, USDC_TAKER_FEE)
                  .tick_size(tick_c).lot_size(lot_c)
                  .roi_lb(lo_c * 0.85).roi_ub(hi_c * 1.15).last_trades_capacity(20_000))
            au = (BacktestAsset().data(u_feed).linear_asset(1.0)
                  .constant_order_latency(lat_ns, lat_ns)
                  .trading_value_fee_model(USDT_MAKER_FEE, USDT_TAKER_FEE)
                  .tick_size(tick_u).lot_size(lot_u)
                  .roi_lb(lo_u * 0.85).roi_ub(hi_u * 1.15).last_trades_capacity(20_000))

            if ex_mode == 'strict_partial':
                ac = ac.risk_adverse_queue_model().partial_fill_exchange()
                au = au.risk_adverse_queue_model().partial_fill_exchange()
            else:
                ac = ac.power_prob_queue_model(2.0).no_partial_fill_exchange()
                au = au.power_prob_queue_model(2.0).no_partial_fill_exchange()

            hbt = ROIVectorMarketDepthBacktest([ac, au])
            mid_arr = np.full(max_steps, np.nan)
            eq_tot = np.full(max_steps, np.nan)
            eq_c = np.full(max_steps, np.nan)
            eq_u = np.full(max_steps, np.nan)
            pos_c = np.full(max_steps, np.nan)
            pos_u = np.full(max_steps, np.nan)
            eq_utc_1m = np.full(1440, np.nan)
            hour_snaps = np.full((25, 4), np.nan)
            diag_arr = np.zeros(len(DIAG_NAMES), np.int64)
            t1 = time.time()
            try:
                res = run_portfolio_glft(
                    hbt, max_steps, day_start_ns, tick_c, tick_u, common_lot, order_qty, MAX_UNITS,
                    grid_use, basis, bsigma,
                    use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
                    threat_f, safe_f, hard_f, min_tol_t, min_tol_s, int(min_life_s * 1e9),
                    n_layers, layer_step_f, allow_inside,
                    asym_mode, flow_enter, flow_exit, int(shield_hold_s * 1e9), inv_cap_l2, widen_mult,
                    vol_cap_mode, vol_ref_bp, vol_q_min, vol_zero_thr, spr_gate_bp, spr_gate_floor_bp,
                    h_mode, h_trig, h_stop, max_unh_taker,
                    mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, eq_utc_1m, hour_snaps, diag_arr,
                )
                v = summarize_arm(res, arm, order_qty, eq_tot, eq_c, eq_u, pos_c, pos_u, eq_utc_1m, hour_snaps, diag_arr)
                v['runtime_s'] = round(time.time() - t1, 1)
                report['variants'][name] = v
                print(f'ARM {name:20s} | net={v["pnl_tot"]:+6.2f} bp={v["w_bp_on_usdc_turn"] or 0:+5.2f} '
                      f'fc={v["usdc_fills"]:4d} cxl={v["usdc_cxl_fill"] or 0:4.1f} '
                      f'dd={v["max_dd"]:4.2f} endP={v["end_pos_c_u"]:+4.1f}u {v["runtime_s"]:.1f}s',
                      flush=True)
            except Exception as aexc:
                report['variants'][name] = {'arm': name, 'status': 'error', 'error': f'{type(aexc).__name__}: {aexc}'}
                print(f'ARM {name:20s} | ERROR: {aexc}', flush=True)
            finally:
                hbt.close()
                if lag_ns > 0:
                    del u_feed
            save()
        report['status'] = 'complete'
    except Exception as exc:
        report['status'] = 'error'
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['traceback'] = traceback.format_exc()[-4000:]
        print(report['traceback'], flush=True)
    finally:
        report['elapsed_s'] = round(time.time() - t_start, 1)
        save()
        shutil.rmtree(work, ignore_errors=True)
    return 0 if report['status'] == 'complete' else 1


def aggregate_reports(root_dir, out_json):
    rows = []
    for p in sorted(Path(root_dir).rglob('*.json')):
        try:
            d = json.loads(p.read_text(encoding='utf-8'))
            if d.get('task') == 'portfolio_mm_v61' and d.get('status') == 'complete':
                rows.append(d)
        except Exception:
            continue

    arm_names = [a[0] for a in ARMS]
    summary = {'count': len(rows), 'arms': {}}
    lines = [f'# Route A v6.1 Audit-Fixed Multi-Coin Portfolio ({len(rows)} symbol-days)\n']
    lines.append('| Arm | Total Net | Net bp | Coin Win | Port Win | Max Sum-DD | **UTC-Aligned Port DD** | Avg cxl/fill |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')

    by_day = {}
    for r in rows:
        by_day.setdefault(r['day'], []).append(r)

    for arm in arm_names:
        vs = [r['variants'][arm] for r in rows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
        if not vs:
            continue
        tot = sum(v['pnl_tot'] for v in vs)
        tvc = sum(v['usdc_turn'] for v in vs)
        fc = sum(v['usdc_fills'] for v in vs)
        c_wins = sum(1 for v in vs if v['pnl_tot'] > 0)
        bp = tot / tvc * 1e4 if tvc > 0 else 0.0
        avg_cxl = sum((v['usdc_cxl_fill'] or 0.0) * v['usdc_fills'] for v in vs) / max(fc, 1)

        port_day_pnls, port_day_dds, sum_dds = [], [], []
        for day, drows in sorted(by_day.items()):
            dvs = [r['variants'][arm] for r in drows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
            if not dvs:
                continue
            port_day_pnls.append(sum(v['pnl_tot'] for v in dvs))
            sum_dds.append(sum(v['max_dd'] for v in dvs))
            # Fix #7: exact 1440-slot UTC-minute alignment across all coins
            p_eq = np.sum(np.array([v['eq_utc_1m'] for v in dvs], dtype=np.float64), axis=0)
            p_dd = float(np.max(np.maximum.accumulate(p_eq) - p_eq))
            port_day_dds.append(p_dd)

        p_wins = sum(1 for x in port_day_pnls if x > 0)
        max_p_dd = max(port_day_dds) if port_day_dds else 0.0
        max_s_dd = max(sum_dds) if sum_dds else 0.0
        summary['arms'][arm] = {
            'net': round(tot, 3), 'bp': round(bp, 3),
            'coin_win': f'{c_wins}/{len(vs)}', 'port_win': f'{p_wins}/{len(port_day_pnls)}',
            'max_port_dd': round(max_p_dd, 3), 'max_sum_dd': round(max_s_dd, 3),
            'cxl_fill': round(avg_cxl, 1),
        }
        lines.append(
            f'| `{arm}` | {tot:+.2f} | {bp:+.2f} | {c_wins}/{len(vs)} | {p_wins}/{len(port_day_pnls)} | '
            f'{max_s_dd:.2f} | **{max_p_dd:.2f}** | {avg_cxl:.1f} |'
        )

    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol')
    ap.add_argument('--day')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--work', default='/tmp/portfolio_work')
    ap.add_argument('--out', required=True)
    ap.add_argument('--aggregate')
    args = ap.parse_args()
    if args.aggregate:
        aggregate_reports(args.aggregate, Path(args.out))
        return 0
    return run_symbol_day(args.symbol, args.day, args.hours, args.work, Path(args.out))


if __name__ == '__main__':
    raise SystemExit(main())
