"""Route A v6 (Multi-Coin 0%-fee USDC Portfolio + Microstructure Asymmetric Ladder) & Route B Benchmark."""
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

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
for _cand in (THIS_DIR.parent / 'mm' / 'code', Path('/tmp/mm/code')):
    if _cand.is_dir():
        sys.path.insert(0, str(_cand))
        break

from hbt_convert import convert_fuse_parts
from glft_signal import exact_moments_5s
from portfolio_glft import DIAG_NAMES, STEP_NS, WARMUP, run_portfolio_glft
from tardis_stream import extract_window

EXCHANGE = 'binance-futures'
USDC_SCHEMAS = ('book_ticker', 'trades', 'incremental_book_L2')
USDT_SCHEMAS = ('book_ticker', 'trades')
NS = 1_000_000_000
STEPS_PER_HOUR = 36_000
MAX_ROWS = 60_000_000
LATENCY_NS = 1_000_000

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
#  asym_mode, flow_thr, inv_cap_l2, widen_mult,
#  hedge_mode, hedge_trig, hedge_stop, max_unh_taker, ex_mode)
ARMS = (
    ('a1_single_1ord',       True, 0.5, 0.01,  3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 1, 1.50, True, 0, 0.45, 0.0, 1.00, 0, 99.0, 0.0, 99.0, 'power_nopartial'),
    ('a2_ladder_wide',       True, 0.5, 0.01,  3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 1.80, True, 0, 0.45, 0.0, 1.00, 0, 99.0, 0.0, 99.0, 'power_nopartial'),
    ('a3_ladder_micro_asym', True, 0.5, 0.01,  3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 1.50, True, 1, 0.45, 2.0, 1.40, 0, 99.0, 0.0, 99.0, 'power_nopartial'),
    ('a4_micro_tail_hedge',  True, 0.5, 0.01,  3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 1.50, True, 1, 0.45, 2.0, 1.40, 1,  7.0, 4.0,  9.5, 'power_nopartial'),
    ('b1_pin_arb_15bp',      True, 0.5, 0.01, 15.0, 4.0, 5.0, 0.30, 0.55, 0.50, 2, 3, 5.0, 1, 1.50, True, 0, 0.45, 0.0, 1.00, 2,  1.0, 0.0,  1.0, 'power_nopartial'),
    ('a3_strict_partial',    True, 0.5, 0.01,  3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 1.50, True, 1, 0.45, 2.0, 1.40, 0, 99.0, 0.0, 99.0, 'strict_partial'),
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


def build_l1_hbt_npz(ex_ts, loc_ts, bid, ask, bq, aq, trades_csv, out_npz):
    """Build exact Level-1 BBO + market trades HBT event_dtype NPZ for Asset 1 (USDT).

    50x smaller/faster than 20-level USDT incremental_book_L2 while 100% exact at BBO
    for $10 passive GTX maker hedging, crossing taker hedging, microprice, and 3s trade flow.
    """
    from hftbacktest import (
        BUY_EVENT, DEPTH_EVENT, EXCH_EVENT, LOCAL_EVENT, SELL_EVENT, TRADE_EVENT,
    )
    from hftbacktest.types import event_dtype

    n = len(loc_ts)
    bid_chg = np.zeros(n, dtype=np.bool_)
    ask_chg = np.zeros(n, dtype=np.bool_)
    if n > 1:
        bid_chg[1:] = bid[1:] != bid[:-1]
        ask_chg[1:] = ask[1:] != ask[:-1]
    n_bc = int(np.sum(bid_chg))
    n_ac = int(np.sum(ask_chg))

    # Build depth events (clear-old-BBO before set-new-BBO at identical local_ts)
    # Order: [bid_clear, bid_set, ask_clear, ask_set] then stable mergesort by local_ts
    # Wait: if we interleave via sub-order key (clear=0, set=1, trade=2), mergesort guarantees exact ordering!
    tot_depth = n_bc + n + n_ac + n
    d_ev = np.zeros(tot_depth, dtype=event_dtype)
    pos = 0

    if n_bc > 0:
        idx = np.flatnonzero(bid_chg)
        d_ev['ev'][pos:pos + n_bc] = DEPTH_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT
        d_ev['exch_ts'][pos:pos + n_bc] = ex_ts[idx]
        d_ev['local_ts'][pos:pos + n_bc] = loc_ts[idx]
        d_ev['px'][pos:pos + n_bc] = bid[idx - 1]
        d_ev['qty'][pos:pos + n_bc] = 0.0
        pos += n_bc

    d_ev['ev'][pos:pos + n] = DEPTH_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT
    d_ev['exch_ts'][pos:pos + n] = ex_ts
    d_ev['local_ts'][pos:pos + n] = loc_ts
    d_ev['px'][pos:pos + n] = bid
    d_ev['qty'][pos:pos + n] = bq
    pos += n

    if n_ac > 0:
        idx = np.flatnonzero(ask_chg)
        d_ev['ev'][pos:pos + n_ac] = DEPTH_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT
        d_ev['exch_ts'][pos:pos + n_ac] = ex_ts[idx]
        d_ev['local_ts'][pos:pos + n_ac] = loc_ts[idx]
        d_ev['px'][pos:pos + n_ac] = ask[idx - 1]
        d_ev['qty'][pos:pos + n_ac] = 0.0
        pos += n_ac

    d_ev['ev'][pos:pos + n] = DEPTH_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT
    d_ev['exch_ts'][pos:pos + n] = ex_ts
    d_ev['local_ts'][pos:pos + n] = loc_ts
    d_ev['px'][pos:pos + n] = ask
    d_ev['qty'][pos:pos + n] = aq
    pos += n

    # Read USDT market trades
    tdf = pd.read_csv(trades_csv, usecols=['timestamp', 'local_timestamp', 'side', 'price', 'amount'])
    t_ex = tdf['timestamp'].to_numpy(np.int64) * 1000
    t_loc = tdf['local_timestamp'].to_numpy(np.int64) * 1000
    t_px = tdf['price'].to_numpy(np.float64)
    t_qty = tdf['amount'].to_numpy(np.float64)
    is_buy = (tdf['side'].to_numpy() == 'buy')
    ok_t = np.isfinite(t_px) & np.isfinite(t_qty) & (t_px > 0) & (t_qty > 0)
    nt = int(np.sum(ok_t))

    t_ev = np.zeros(nt, dtype=event_dtype)
    if nt > 0:
        t_ev['ev'] = np.where(
            is_buy[ok_t],
            TRADE_EVENT | BUY_EVENT | EXCH_EVENT | LOCAL_EVENT,
            TRADE_EVENT | SELL_EVENT | EXCH_EVENT | LOCAL_EVENT,
        )
        t_ev['exch_ts'] = t_ex[ok_t]
        t_ev['local_ts'] = t_loc[ok_t]
        t_ev['px'] = t_px[ok_t]
        t_ev['qty'] = t_qty[ok_t]

    all_ev = np.concatenate([d_ev, t_ev])
    order = np.argsort(all_ev['local_ts'], kind='mergesort')
    all_ev = all_ev[order]
    np.savez(out_npz, data=all_ev)
    return len(all_ev)


def basis_grid_safe(sig_ts, sig_mid, tgt_ts, tgt_mid):
    first = max(int(sig_ts[0]), int(tgt_ts[0]))
    last = min(int(sig_ts[-1]), int(tgt_ts[-1]))
    step = 5 * NS
    start = -(-(first + 605 * NS) // step) * step
    if start > last:
        raise ValueError('not enough paired history for 600s basis')
    return exact_moments_5s(sig_ts, sig_mid, tgt_ts, tgt_mid, start, last + 1)


def summarize_arm(res, arm_cfg, order_qty, eq_tot, eq_c, eq_u, pos_c, pos_u, diag):
    (steps, max_abs_c, max_abs_net, tv_c, fee_c, tr_c, tv_u, fee_u, tr_u) = res
    eq_tot = eq_tot[:steps]
    eq_c = eq_c[:steps]
    eq_u = eq_u[:steps]
    pos_c = pos_c[:steps]
    pos_u = pos_u[:steps]
    net = pos_c + pos_u

    pnl_tot = float(eq_tot[-1]) if steps else float('nan')
    pnl_c = float(eq_c[-1]) if steps else float('nan')
    pnl_u = float(eq_u[-1]) if steps else float('nan')
    e2 = np.nan_to_num(eq_tot, nan=0.0) if steps else np.zeros(1)
    max_dd = float(np.max(np.maximum.accumulate(e2) - e2))
    pnl_bnb = pnl_tot + 0.10 * float(fee_u)
    pre_fee = pnl_tot + float(fee_u) + float(fee_c)
    w_bp_c = (pnl_tot / float(tv_c) * 1e4) if tv_c > 0 else None

    # Save 1-minute downsampled equity curve (every 600 steps = 60s) for true multi-coin portfolio curve
    eq_1m = [round(float(x), 4) for x in e2[::600]]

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
        'end_pos_c_u': float(pos_c[-1]) / order_qty if steps else 0.0,
        'end_pos_u_u': float(pos_u[-1]) / order_qty if steps else 0.0,
        'diag': dict(zip(DIAG_NAMES, (int(v) for v in diag))),
        'eq_1m': eq_1m,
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
    end_us = start_us + int(hours * 3600) * 1_000_000
    report = {'status': 'started', 'task': 'portfolio_mm_v6', 'symbol': symbol,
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

        med_mid = float(np.median(mid_c))
        order_qty = compute_common_qty(med_mid, common_lot, TARGET_ORDER_USDC)
        lo_c, hi_c = float(bid_c.min()), float(ask_c.max())
        lo_u, hi_u = float(bid_u.min()), float(ask_u.max())
        day_ret_pct = float((mid_c[-1] - mid_c[0]) / mid_c[0] * 100.0)
        day_amp_pct = float((hi_c - lo_c) / med_mid * 100.0)

        report['spec'] = {
            'tick_c': tick_c, 'lot_c': lot_c, 'tick_u': tick_u, 'lot_u': lot_u,
            'common_lot': common_lot, 'order_qty': order_qty,
            'order_usdc': round(order_qty * med_mid, 2), 'max_units': MAX_UNITS,
            'day_ret_pct': round(day_ret_pct, 2), 'day_amp_pct': round(day_amp_pct, 2),
        }
        print('SPEC', json.dumps(report['spec']), flush=True)

        grid, basis, bsigma, _ = basis_grid_safe(ts_u, mid_u, ts_c, mid_c)

        # Build Asset 1 (USDT) fast exact L1+Trades NPZ
        usdt_npz = w_u / f'{usdt_sym}_l1.npz'
        n_u_ev = build_l1_hbt_npz(ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, paths_u['trades'], usdt_npz)
        print('BUILT USDT L1 NPZ events:', n_u_ev, flush=True)
        for p in paths_u.values():
            p.unlink()
        del ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, mid_u, ts_c, bid_c, ask_c, bq_c, aq_c, mid_c

        # Build Asset 0 (USDC) full 20-level L2 NPZ segments
        c_start = min([start_us] + [int(c['first_local_us']) for c in counts_c.values() if c.get('first_local_us') is not None])
        parts_c, _ = convert_fuse_parts(paths_c, counts_c, w_c, c_start, end_us, 180, tick_c, lot_c)
        for p in paths_c.values():
            p.unlink()
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(hours * STEPS_PER_HOUR)
        pc_strs = [str(p) for p in parts_c]
        pu_strs = [str(usdt_npz)]

        for arm in ARMS:
            (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
             threat_f, safe_f, hard_f, min_tol_t, min_tol_s, min_life_s,
             n_layers, layer_step_f, allow_inside,
             asym_mode, flow_thr, inv_cap_l2, widen_mult,
             h_mode, h_trig, h_stop, max_unh_taker, ex_mode) = arm

            ac = (BacktestAsset().data(pc_strs).linear_asset(1.0)
                  .constant_order_latency(LATENCY_NS, LATENCY_NS)
                  .trading_value_fee_model(USDC_MAKER_FEE, USDC_TAKER_FEE)
                  .tick_size(tick_c).lot_size(lot_c)
                  .roi_lb(lo_c * 0.85).roi_ub(hi_c * 1.15).last_trades_capacity(20_000))
            au = (BacktestAsset().data(pu_strs).linear_asset(1.0)
                  .constant_order_latency(LATENCY_NS, LATENCY_NS)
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
            diag_arr = np.zeros(len(DIAG_NAMES), np.int64)
            t1 = time.time()
            try:
                res = run_portfolio_glft(
                    hbt, max_steps, tick_c, tick_u, common_lot, order_qty, MAX_UNITS,
                    grid, basis, bsigma,
                    use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
                    threat_f, safe_f, hard_f, min_tol_t, min_tol_s, int(min_life_s * 1e9),
                    n_layers, layer_step_f, allow_inside,
                    asym_mode, flow_thr, inv_cap_l2, widen_mult,
                    h_mode, h_trig, h_stop, max_unh_taker,
                    mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, diag_arr,
                )
                v = summarize_arm(res, arm, order_qty, eq_tot, eq_c, eq_u, pos_c, pos_u, diag_arr)
                v['runtime_s'] = round(time.time() - t1, 1)
                report['variants'][name] = v
                print(f'ARM {name:20s} | net={v["pnl_tot"]:+6.2f} pre={v["pre_fee"]:+6.2f} ufee={v["usdt_fee"]:4.2f} '
                      f'bp={v["w_bp_on_usdc_turn"] or 0:+5.2f} fc={v["usdc_fills"]:4d} fu={v["usdt_fills"]:4d} '
                      f'cxl={v["usdc_cxl_fill"] or 0:4.1f} dd={v["max_dd"]:4.2f} {v["runtime_s"]:.1f}s',
                      flush=True)
            except Exception as aexc:
                report['variants'][name] = {'arm': name, 'status': 'error', 'error': f'{type(aexc).__name__}: {aexc}'}
                print(f'ARM {name:20s} | ERROR: {aexc}', flush=True)
            finally:
                hbt.close()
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
            if d.get('task') == 'portfolio_mm_v6' and d.get('status') == 'complete':
                rows.append(d)
        except Exception:
            continue

    arm_names = [a[0] for a in ARMS]
    summary = {'count': len(rows), 'arms': {}, 'by_symbol': {}, 'portfolio_by_day': {}}
    lines = [f'# Route A v6 Multi-Coin Portfolio + Route B Benchmark ({len(rows)} symbol-days)\n']

    # Overall & true portfolio intraday maxDD
    lines.append('## Portfolio & Aggregate Summary\n')
    lines.append('| Arm | Total Net | Pre-Fee | USDT Fee | Net bp | Win Days (Port) | Sum-of-DDs | **True Portfolio DD** | Avg cxl/fill |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')

    by_day = {}
    for r in rows:
        by_day.setdefault(r['day'], []).append(r)

    for arm in arm_names:
        vs = [r['variants'][arm] for r in rows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
        if not vs:
            continue
        tot = sum(v['pnl_tot'] for v in vs)
        pre = sum(v['pre_fee'] for v in vs)
        ufee = sum(v['usdt_fee'] for v in vs)
        tvc = sum(v['usdc_turn'] for v in vs)
        fc = sum(v['usdc_fills'] for v in vs)
        bp = tot / tvc * 1e4 if tvc > 0 else 0.0
        avg_cxl = sum((v['usdc_cxl_fill'] or 0.0) * v['usdc_fills'] for v in vs) / max(fc, 1)

        # Compute true portfolio intraday DD across coins sharing each calendar day
        port_day_pnls = []
        port_day_dds = []
        sum_dds = []
        for day, drows in sorted(by_day.items()):
            dvs = [r['variants'][arm] for r in drows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
            if not dvs:
                continue
            port_day_pnls.append(sum(v['pnl_tot'] for v in dvs))
            sum_dds.append(sum(v['max_dd'] for v in dvs))
            min_len = min(len(v.get('eq_1m', [])) for v in dvs)
            if min_len > 0:
                p_eq = np.sum(np.array([v['eq_1m'][:min_len] for v in dvs], dtype=np.float64), axis=0)
                p_dd = float(np.max(np.maximum.accumulate(p_eq) - p_eq))
                port_day_dds.append(p_dd)

        p_wins = sum(1 for x in port_day_pnls if x > 0)
        max_p_dd = max(port_day_dds) if port_day_dds else 0.0
        max_sum_dd = max(sum_dds) if sum_dds else 0.0
        summary['arms'][arm] = {
            'net': round(tot, 3), 'pre_fee': round(pre, 3), 'usdt_fee': round(ufee, 3),
            'bp': round(bp, 3), 'port_win_days': f'{p_wins}/{len(port_day_pnls)}',
            'max_port_dd': round(max_p_dd, 3), 'max_sum_dd': round(max_sum_dd, 3),
            'cxl_fill': round(avg_cxl, 1),
        }
        lines.append(
            f'| `{arm}` | {tot:+.2f} | {pre:+.2f} | {ufee:.2f} | {bp:+.2f} | {p_wins}/{len(port_day_pnls)} | '
            f'{max_sum_dd:.2f} | **{max_p_dd:.2f}** | {avg_cxl:.1f} |'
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
