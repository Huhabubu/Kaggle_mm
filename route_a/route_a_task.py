#!/usr/bin/env python3
"""Route A v2: 10-symbol 3-month L2 backtest + hostile forensic audits (partial fill, lag stress, 60s placebo)."""
import argparse
import json
import math
import re
import shutil
import statistics
import time
import traceback
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from basis_moments import NS, exact_moments_5s
from check_okx_hft_data import SCHEMAS, extract_window
from route_a_glft import DIAG_NAMES, REFIT_EVERY, STEP_NS, WARMUP, run_route_a_glft
from tardis_segmented_hbt import convert_fuse_parts

EXCHANGE = 'binance-futures'
MAX_ROWS = 75_000_000
STEPS_PER_HOUR = 36_000
TAKER_FEE = 0.0005
SIGNAL_EXTRA_NS = 1
TARGET_ORDER_USDC = 100.0
MAX_UNITS = 5.0
MARKOUT_STEPS = (('100ms', 1), ('1s', 10), ('5s', 50), ('30s', 300), ('60s', 600), ('5m', 3000), ('15m', 9000))
FEE_SCENARIOS_BP = (-0.5, 0.0, 0.5, 1.0, 2.0)

KNOWN_LOTS = {
    'BIOUSDC': 1.0, 'HBARUSDC': 1.0, 'ORDIUSDC': 0.1, 'LTCUSDC': 0.001,
    'NEARUSDC': 1.0, 'AVAXUSDC': 0.01, 'ARBUSDC': 0.1, 'BOMEUSDC': 1.0,
    '1000BONKUSDC': 1.0, '1000SHIBUSDC': 1.0, 'PNUTUSDC': 1.0, 'UNIUSDC': 1.0,
    'AAVEUSDC': 0.1, 'ETHUSDC': 0.001, 'BTCUSDC': 0.001, 'SOLUSDC': 0.01,
    'XRPUSDC': 0.1, 'ADAUSDC': 1.0,
}

# (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig, threat_f, safe_f, hard_f,
#  allow_inside, latency_ns, sig_mode, exchange_mode)
# sig_mode: 'live' (+1ns), 'lag5ms' (+5ms), 'placebo60s' (+60s shifted USDT + recomputed basis)
# exchange_mode: 'power_nopartial' (power_prob(2.0)+no_partial), 'strict_partial' (risk_adverse+partial_fill),
#                'power_partial' (power_prob(2.0)+partial_fill)
ARMS = (
    ('glft_base',            False, 0.0, 0.05, 0.0, 0.0, 0.0, 0.00, 0.00, 0.00, False, 1_000_000, 'live',       'power_nopartial'),
    ('v2_adapt_k2p5',        True,  0.5, 0.01, 2.5, 2.5, 3.5, 0.25, 0.40, 0.50, True,  1_000_000, 'live',       'power_nopartial'),
    ('v2_adapt_k3p5',        True,  0.5, 0.01, 3.5, 3.5, 4.5, 0.25, 0.40, 0.50, True,  1_000_000, 'live',       'power_nopartial'),
    ('v2_band_tight',        True,  0.5, 0.01, 2.5, 2.5, 3.5, 0.15, 0.25, 0.60, True,  1_000_000, 'live',       'power_nopartial'),
    ('v2_band_wide',         True,  0.5, 0.01, 2.5, 2.5, 3.5, 0.35, 0.60, 0.45, True,  1_000_000, 'live',       'power_nopartial'),
    ('AUDIT_partial_strict', True,  0.5, 0.01, 2.5, 2.5, 3.5, 0.25, 0.40, 0.50, True,  1_000_000, 'live',       'strict_partial'),
    ('AUDIT_lag5ms',         True,  0.5, 0.01, 2.5, 2.5, 3.5, 0.25, 0.40, 0.50, True,  2_000_000, 'lag5ms',     'power_partial'),
    ('AUDIT_placebo_60s',    True,  0.5, 0.01, 2.5, 2.5, 3.5, 0.25, 0.40, 0.50, True,  1_000_000, 'placebo60s', 'power_nopartial'),
)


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


def compute_order_qty(mid_px, lot, target_usdc=TARGET_ORDER_USDC):
    raw = target_usdc / max(mid_px, 1e-12)
    steps = max(1, int(round(raw / lot)))
    qty = float(f'{steps * lot:.12g}')
    if qty * mid_px < 10.0:
        steps = max(1, int(math.ceil(10.0 / (mid_px * lot))))
        qty = float(f'{steps * lot:.12g}')
    return qty


def read_bbo_full(path):
    df = pd.read_csv(path, usecols=['local_timestamp', 'bid_price', 'ask_price', 'bid_amount', 'ask_amount'])
    ts = df['local_timestamp'].to_numpy(np.int64) * 1000
    bid = df['bid_price'].to_numpy(np.float64)
    ask = df['ask_price'].to_numpy(np.float64)
    bq = df['bid_amount'].to_numpy(np.float64)
    aq = df['ask_amount'].to_numpy(np.float64)
    if np.any(np.diff(ts) < 0):
        raise ValueError(f'unsorted bookTicker {path.name}')
    ok = (np.isfinite(bid) & np.isfinite(ask) & np.isfinite(bq) & np.isfinite(aq)
          & (bid > 0) & (ask > bid) & (bq > 0) & (aq > 0))
    ts, bid, ask, bq, aq = ts[ok], bid[ok], ask[ok], bq[ok], aq[ok]
    mid = 0.5 * (bid + ask)
    mp_dev = (ask * bq + bid * aq) / (bq + aq) - mid
    return ts, bid, ask, bq, aq, mid, mp_dev, int((~ok).sum())


def basis_grid_safe(sig_ts, sig_mid, tgt_ts, tgt_mid):
    first = max(int(sig_ts[0]), int(tgt_ts[0]))
    last = min(int(sig_ts[-1]), int(tgt_ts[-1]))
    step = 5 * NS
    start = -(-(first + 605 * NS) // step) * step
    if start > last:
        raise ValueError('not enough paired history for 600s basis')
    return exact_moments_5s(sig_ts, sig_mid, tgt_ts, tgt_mid, start, last + 1)


def fifo_pnl_split(f, end_mid):
    """Exact FIFO split into realized closed round-trip PnL vs unrealized EOD mark-to-market."""
    lots = deque()  # [signed_qty, price]
    realized = 0.0
    for k in range(len(f)):
        side = float(f[k, 1])
        px = float(f[k, 2])
        qty = float(f[k, 3])
        rem = side * qty
        while lots and (lots[0][0] * rem < 0):
            lq, lpx = lots[0]
            close_mag = min(abs(lq), abs(rem))
            if lq > 0:
                realized += close_mag * (px - lpx)
                lq -= close_mag
                rem += close_mag
            else:
                realized += close_mag * (lpx - px)
                lq += close_mag
                rem -= close_mag
            if abs(lq) < 1e-12:
                lots.popleft()
            else:
                lots[0][0] = lq
        if abs(rem) > 1e-12:
            lots.append([rem, px])
    unrealized = 0.0
    net_qty = 0.0
    if math.isfinite(end_mid):
        for lq, lpx in lots:
            unrealized += lq * (end_mid - lpx)
            net_qty += lq
    return realized, unrealized, net_qty


def markout_table(f, mid, steps, t0):
    mk = {}
    if not len(f):
        return {lab: None for lab, _ in MARKOUT_STEPS}
    first = np.maximum(np.ceil((f[:, 0] - t0) / STEP_NS).astype(np.int64) - 1, 0)
    for label, h in MARKOUT_STEPS:
        idx = first + h
        ok = idx < steps
        if not ok.any():
            mk[label] = None
            continue
        px = f[ok, 2]
        v = f[ok, 1] * (mid[idx[ok]] - px) / px * 1e4
        w = f[ok, 3]
        okv = np.isfinite(v) & np.isfinite(w) & (w > 0)
        if not okv.any():
            mk[label] = None
            continue
        vv, ww = v[okv], w[okv]
        mk[label] = {
            'n': int(okv.sum()),
            'mean_bp': float(np.mean(vv)),
            'median_bp': float(np.median(vv)),
            'qty_weighted_bp': float(np.sum(vv * ww) / np.sum(ww)),
        }
    return mk


def summarize_arm(res, arm_cfg, order_qty, mid, eq, pos, fills, fits, diag):
    (steps, n_fill, n_fit, submits, cancels, max_pos, n_sig, n_feed, n_resp,
     turnover, fee, n_trades, t0) = res
    mid, eq, pos, f = mid[:steps], eq[:steps], pos[:steps], fills[:n_fill]
    pnl = float(eq[-1]) if steps else float('nan')
    end_mid = float(mid[-1]) if steps else float('nan')
    end_pos = float(pos[-1]) if steps else 0.0
    pnl_bp = (pnl / float(turnover) * 1e4) if turnover > 0 else None

    realized, unrealized, fifo_net_q = fifo_pnl_split(f, end_mid)
    fill_turn = float(np.sum(f[:, 2] * f[:, 3])) if n_fill else 0.0
    rec_turn_err_pct = abs(fill_turn - float(turnover)) / max(float(turnover), 1.0) * 100.0
    rec_pos_err_units = abs(fifo_net_q - end_pos) / order_qty
    rec_pnl_err = abs((realized + unrealized - float(fee)) - pnl) if math.isfinite(pnl) else None

    mean_abs_pos = float(np.nanmean(np.abs(pos[WARMUP:]))) if steps > WARMUP else None
    quoting_s = max(steps - WARMUP, 0) * 0.1
    tot_qty = float(np.sum(f[:, 3])) if n_fill else 0.0
    avg_hold_s = (mean_abs_pos * quoting_s / (0.5 * tot_qty)) if (mean_abs_pos is not None and tot_qty > 0) else None

    hourly, max_dd = [], None
    if steps:
        ends = list(range(STEPS_PER_HOUR - 1, steps, STEPS_PER_HOUR))
        if not ends or ends[-1] != steps - 1:
            ends.append(steps - 1)
        prev = 0.0
        for e in ends:
            cur = float(np.nan_to_num(eq[e]))
            hourly.append(round(cur - prev, 4))
            prev = cur
        e2 = np.nan_to_num(eq, nan=0.0)
        max_dd = float(np.max(np.maximum.accumulate(e2) - e2))
    pos_hours = sum(1 for x in hourly if x > 0)
    nz_hours = sum(1 for x in hourly if abs(x) > 1e-9)

    edge_u = None
    if n_fill:
        ok_u = np.isfinite(f[:, 5]) & (f[:, 2] > 0)
        if ok_u.any():
            e = f[ok_u, 1] * (f[ok_u, 5] - f[ok_u, 2]) / f[ok_u, 2] * 1e4
            edge_u = float(np.mean(e))

    return {
        'arm': arm_cfg[0],
        'pnl_usdc': pnl,
        'fifo_realized_usdc': realized,
        'fifo_unrealized_usdc': unrealized,
        'pnl_bp': pnl_bp,
        'pnl_by_maker_fee_bp': {str(bp): pnl - bp * 1e-4 * float(turnover) for bp in FEE_SCENARIOS_BP},
        'taker_fee_usdc': float(fee),
        'fills': int(n_trades),
        'fill_records': int(n_fill),
        'turnover_usdc': float(turnover),
        'submits': int(submits),
        'cancels': int(cancels),
        'cancel_to_fill': float(cancels / max(n_trades, 1)) if n_trades > 0 else None,
        'avg_hold_s': avg_hold_s,
        'max_abs_pos_units': float(max_pos) / order_qty,
        'mean_abs_pos_units': mean_abs_pos / order_qty if mean_abs_pos is not None else None,
        'end_pos_units': end_pos / order_qty,
        'max_drawdown_usdc': max_dd,
        'positive_hours': f'{pos_hours}/{nz_hours}',
        'edge_vs_usdt_bp': edge_u,
        'audit': {
            'reconcile_turn_err_pct': round(rec_turn_err_pct, 5),
            'reconcile_pos_err_units': round(rec_pos_err_units, 5),
            'reconcile_pnl_err_usdc': round(rec_pnl_err, 5) if rec_pnl_err is not None else None,
        },
        'markout': markout_table(f, mid, steps, t0),
        'diag': dict(zip(DIAG_NAMES, (int(v) for v in diag))),
    }


def run_symbol_day(symbol, day, hours, chunk_minutes, work_dir, out_path):
    t_start = time.time()
    if not re.fullmatch('[A-Z0-9]+USDC', symbol or ''):
        raise ValueError(f'expected *USDC symbol, got {symbol}')
    signal = symbol[:-4] + 'USDT'
    day0 = datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    if day0.day != 1:
        raise ValueError('Tardis free day must be the first of a month')
    start_us = int(day0.timestamp()) * 1_000_000
    end_us = start_us + int(hours * 3600) * 1_000_000
    report = {'status': 'started', 'task': 'route_a_v2', 'symbol': symbol,
              'signal': signal, 'day': day, 'hours': hours, 'exchange': EXCHANGE, 'variants': {}}

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')

    work = Path(work_dir) / f'{symbol}_{day}'
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        paths, counts = {}, {}
        for kind in SCHEMAS:
            paths[kind] = work / f'{symbol}_{kind}.csv'
            counts[kind] = extract_window(kind, day, end_us, paths[kind], max_rows=MAX_ROWS,
                                          exchange=EXCHANGE, symbol=symbol)
            print('DOWNLOADED', symbol, kind, counts[kind]['rows'], flush=True)
        sig_bbo = work / f'{signal}_book_ticker.csv'
        sig_cnt = extract_window('book_ticker', day, end_us, sig_bbo, max_rows=MAX_ROWS,
                                 exchange=EXCHANGE, symbol=signal)
        print('DOWNLOADED', signal, 'book_ticker', sig_cnt['rows'], flush=True)
        report['download_s'] = round(time.time() - t_start, 1)

        sig_ts_raw, _, _, _, _, sig_mid, sig_mp_dev, _ = read_bbo_full(sig_bbo)
        tgt_ts, tgt_bid, tgt_ask, tgt_bq, tgt_aq, tgt_mid, _, _ = read_bbo_full(paths['book_ticker'])
        sig_bbo.unlink()

        tick = infer_tick(np.concatenate([tgt_bid[:2_000_000], tgt_ask[:2_000_000]]))
        lot = infer_lot(np.concatenate([tgt_bq[:500_000], tgt_aq[:500_000]]), symbol=symbol)
        med_mid = float(np.median(tgt_mid))
        order_qty = compute_order_qty(med_mid, lot, TARGET_ORDER_USDC)
        lo, hi = float(tgt_bid.min()), float(tgt_ask.max())
        day_ret_bp = float((tgt_mid[-1] - tgt_mid[0]) / tgt_mid[0] * 1e4)
        report['spec'] = {
            'tick': tick, 'lot': lot, 'mid_median': med_mid, 'tick_bp': tick / med_mid * 1e4,
            'spread_bp_mean': float(np.mean((tgt_ask - tgt_bid) / tgt_mid) * 1e4),
            'day_ret_bp': day_ret_bp, 'order_qty': order_qty,
            'order_notional_usdc': order_qty * med_mid, 'max_units': MAX_UNITS,
        }

        sig_mid = np.ascontiguousarray(sig_mid, np.float64)
        sig_mp_dev = np.ascontiguousarray(sig_mp_dev, np.float64)
        sig_ts_live = np.ascontiguousarray(sig_ts_raw + SIGNAL_EXTRA_NS, np.int64)
        sig_ts_lag5 = np.ascontiguousarray(sig_ts_raw + 5_000_000, np.int64)
        sig_ts_plc = np.ascontiguousarray(sig_ts_raw + 60 * NS, np.int64)

        grid_live, basis_live, bsig_live, _ = basis_grid_safe(sig_ts_live, sig_mid, tgt_ts, tgt_mid)
        grid_plc, basis_plc, bsig_plc, _ = basis_grid_safe(sig_ts_plc, sig_mid, tgt_ts, tgt_mid)
        report['basis'] = {
            'basis_bp_p50': float(np.median(basis_live) / med_mid * 1e4),
            'sigma_bp_p50': float(np.median(bsig_live) / med_mid * 1e4),
        }
        del tgt_ts, tgt_bid, tgt_ask, tgt_bq, tgt_aq, tgt_mid, sig_ts_raw

        conv_start = min([start_us] + [int(c['first_local_us']) for c in counts.values()
                                       if c.get('first_local_us') is not None])
        parts, _ = convert_fuse_parts(paths, counts, work, conv_start, end_us, chunk_minutes, tick, lot)
        for p in paths.values():
            p.unlink()
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(hours * STEPS_PER_HOUR)
        part_strs = [str(p) for p in parts]

        for arm in ARMS:
            (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
             threat_f, safe_f, hard_f, allow_inside, latency_ns, sig_mode, ex_mode) = arm

            if sig_mode == 'live':
                sts, gr, bs, bsg = sig_ts_live, grid_live, basis_live, bsig_live
            elif sig_mode == 'lag5ms':
                sts, gr, bs, bsg = sig_ts_lag5, grid_live, basis_live, bsig_live
            else:
                sts, gr, bs, bsg = sig_ts_plc, grid_plc, basis_plc, bsig_plc

            asset = (
                BacktestAsset().data(part_strs).linear_asset(1.0)
                .constant_order_latency(latency_ns, latency_ns)
                .trading_value_fee_model(0.0, TAKER_FEE)
                .tick_size(tick).lot_size(lot)
                .roi_lb(lo * 0.90).roi_ub(hi * 1.10).last_trades_capacity(20_000)
            )
            if ex_mode == 'strict_partial':
                asset = asset.risk_adverse_queue_model().partial_fill_exchange()
            elif ex_mode == 'power_partial':
                asset = asset.power_prob_queue_model(2.0).partial_fill_exchange()
            else:
                asset = asset.power_prob_queue_model(2.0).no_partial_fill_exchange()

            hbt = ROIVectorMarketDepthBacktest([asset])
            mid_arr = np.full(max_steps, np.nan)
            eq_arr = np.full(max_steps, np.nan)
            pos_arr = np.full(max_steps, np.nan)
            fills_arr = np.zeros((max_steps, 6))
            fits_arr = np.full((max_steps // REFIT_EVERY + 2, 5), np.nan)
            diag_arr = np.zeros(len(DIAG_NAMES), np.int64)
            t1 = time.time()
            try:
                res = run_route_a_glft(
                    hbt, max_steps, tick, order_qty, MAX_UNITS,
                    sts, sig_mid, sig_mp_dev, gr, bs, bsg,
                    use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
                    threat_f, safe_f, hard_f, allow_inside,
                    mid_arr, eq_arr, pos_arr, fills_arr, fits_arr, diag_arr,
                )
            finally:
                hbt.close()
            v = summarize_arm(res, arm, order_qty, mid_arr, eq_arr, pos_arr, fills_arr, fits_arr, diag_arr)
            v['runtime_s'] = round(time.time() - t1, 1)
            report['variants'][name] = v
            print(f'ARM {name:20s} | pnl={v["pnl_usdc"]:+7.2f} (real={v["fifo_realized_usdc"]:+7.2f}) '
                  f'bp={v["pnl_bp"] or 0:+6.2f} fills={v["fills"]:4d} cxl/f={v["cancel_to_fill"] or 0:5.1f} '
                  f'hold={v["avg_hold_s"] or 0:5.0f}s err={v["audit"]["reconcile_pnl_err_usdc"]} {v["runtime_s"]:.1f}s',
                  flush=True)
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


def _fmt(v, fmt='{:.2f}', na='-'):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return na
    return fmt.format(v)


def aggregate_reports(root_dir, out_json):
    reports = []
    for p in sorted(Path(root_dir).rglob('*.json')):
        if p.name == 'summary.json':
            continue
        r = json.loads(p.read_text(encoding='utf-8'))
        if r.get('task') == 'route_a_v2':
            reports.append(r)

    rows, grouped = [], defaultdict(list)
    for r in reports:
        sym, day, st = r.get('symbol'), r.get('day'), r.get('status')
        if st != 'complete':
            rows.append({'symbol': sym, 'day': day, 'arm': 'ALL', 'status': st, 'error': r.get('error')})
            continue
        for arm_name, v in (r.get('variants') or {}).items():
            mk = v.get('markout') or {}
            aud = v.get('audit') or {}
            row = {
                'symbol': sym, 'day': day, 'arm': arm_name, 'status': 'complete',
                'pnl_usdc': v.get('pnl_usdc'),
                'realized_usdc': v.get('fifo_realized_usdc'),
                'pnl_bp': v.get('pnl_bp'),
                'pnl_fee0p5': (v.get('pnl_by_maker_fee_bp') or {}).get('0.5'),
                'fills': v.get('fills'), 'turnover_k': (v.get('turnover_usdc') or 0.0) / 1e3,
                'mk_1s': (mk.get('1s') or {}).get('qty_weighted_bp'),
                'mk_60s': (mk.get('60s') or {}).get('qty_weighted_bp'),
                'mk_5m': (mk.get('5m') or {}).get('qty_weighted_bp'),
                'mk_15m': (mk.get('15m') or {}).get('qty_weighted_bp'),
                'cxl_fill': v.get('cancel_to_fill'),
                'hold_s': v.get('avg_hold_s'),
                'max_dd': v.get('max_drawdown_usdc'),
                'rec_pnl_err': aud.get('reconcile_pnl_err_usdc'),
                'taker_fee': v.get('taker_fee_usdc'),
            }
            rows.append(row)
            grouped[(sym, arm_name)].append(row)

    arm_order = [a[0] for a in ARMS]
    agg = []
    for (sym, arm), lst in sorted(grouped.items(), key=lambda kv: (kv[0][0], arm_order.index(kv[0][1]) if kv[0][1] in arm_order else 99)):
        def avg(k):
            xs = [x[k] for x in lst if x.get(k) is not None and math.isfinite(x[k])]
            return statistics.mean(xs) if xs else None
        tot_pnl = sum(x['pnl_usdc'] for x in lst if x.get('pnl_usdc') is not None)
        tot_real = sum(x['realized_usdc'] for x in lst if x.get('realized_usdc') is not None)
        tot_turn = sum(x['turnover_k'] for x in lst if x.get('turnover_k') is not None)
        pos_days = sum(1 for x in lst if (x.get('pnl_usdc') or 0) > 0)
        max_rec = max((x['rec_pnl_err'] or 0.0) for x in lst)
        agg.append({
            'symbol': sym, 'arm': arm, 'days': len(lst), 'pos_days': f'{pos_days}/{len(lst)}',
            'total_pnl': tot_pnl, 'total_realized': tot_real,
            'w_bp': (tot_pnl / (tot_turn * 1e3) * 1e4) if tot_turn > 0 else None,
            'fills_d': avg('fills'), 'turn_k_d': avg('turnover_k'), 'cxl_fill': avg('cxl_fill'),
            'hold_s': avg('hold_s'), 'mk_1s': avg('mk_1s'), 'mk_60s': avg('mk_60s'),
            'mk_5m': avg('mk_5m'), 'mk_15m': avg('mk_15m'), 'max_dd': avg('max_dd'),
            'max_rec_err': max_rec,
            'pnl_by_day': [round(x['pnl_usdc'], 2) for x in sorted(lst, key=lambda y: y['day'])],
        })

    out_json.write_text(json.dumps({'aggregate': agg, 'runs': rows}, indent=2), encoding='utf-8')

    # Table 1: Highlight Audit & Best Arms per symbol
    lines = [
        '## Route A v2: 10-Symbol 3-Month L2 Summary + Hostile Audits (0% Maker Fee, $100/order)', '',
        '| symbol | arm | +/n | totalPnL | FIFOreal | w-bp | fills/d | cxl/fill | hold(s) | mk1s | mk60s | mk5m | maxDD | recErr | PnL(9/10/11) |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for a in agg:
        lines.append(
            f"| {a['symbol']} | {a['arm']} | {a['pos_days']} | {_fmt(a['total_pnl'], '{:+.2f}')} | "
            f"{_fmt(a['total_realized'], '{:+.2f}')} | {_fmt(a['w_bp'], '{:+.2f}')} | "
            f"{_fmt(a['fills_d'], '{:.0f}')} | {_fmt(a['cxl_fill'], '{:.1f}')} | "
            f"{_fmt(a['hold_s'], '{:.0f}')} | {_fmt(a['mk_1s'], '{:+.2f}')} | "
            f"{_fmt(a['mk_60s'], '{:+.2f}')} | {_fmt(a['mk_5m'], '{:+.2f}')} | "
            f"{_fmt(a['max_dd'], '{:.2f}')} | {_fmt(a['max_rec_err'], '{:.3f}')} | {a['pnl_by_day']} |"
        )
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol')
    ap.add_argument('--day', default='2026-11-01')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--chunk-minutes', type=int, default=180)
    ap.add_argument('--work', type=Path, default=Path('/tmp/kmm_route_a_v2'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--aggregate', type=Path)
    args = ap.parse_args()
    if args.aggregate:
        print(aggregate_reports(args.aggregate, args.out))
        return 0
    if not args.symbol:
        ap.error('--symbol is required unless --aggregate is set')
    return run_symbol_day(args.symbol, args.day, args.hours, args.chunk_minutes, args.work, args.out)


if __name__ == '__main__':
    raise SystemExit(main())
