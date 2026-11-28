#!/usr/bin/env python3
"""Route A multi-symbol / multi-day full L2 replay & aggregator."""
import argparse
import json
import math
import re
import shutil
import statistics
import time
import traceback
from collections import defaultdict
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
MARKOUT_STEPS = (('100ms', 1), ('1s', 10), ('5s', 50), ('30s', 300), ('60s', 600))
FEE_SCENARIOS_BP = (-0.5, 0.0, 0.5, 1.0, 2.0)

KNOWN_LOTS = {
    'BIOUSDC': 1.0, 'HBARUSDC': 1.0, 'ORDIUSDC': 0.1, 'LTCUSDC': 0.001,
    'NEARUSDC': 1.0, 'AVAXUSDC': 0.01, 'ARBUSDC': 0.1, 'BOMEUSDC': 1.0,
    '1000BONKUSDC': 1.0, 'PNUTUSDC': 1.0, 'UNIUSDC': 0.01, 'ETHUSDC': 0.001,
    'BTCUSDC': 0.001, 'SOLUSDC': 0.01, 'XRPUSDC': 0.1, 'ADAUSDC': 1.0,
}

# (name, use_usdt_fair, w_mp, gamma, min_half_bp, hyst_ticks, use_fast_vol, tox_step_bp, allow_inside, latency_ns)
ARMS = (
    ('glft_base',         False, 0.0, 0.05, 0.0, 0, False, 0.0, False, 1_000_000),
    ('usdt_fair_glft',    True,  0.0, 0.05, 0.0, 0, False, 0.0, True,  1_000_000),
    ('usdt_hyst',         True,  0.0, 0.05, 0.0, 1, False, 0.0, True,  1_000_000),
    ('route_a_w2bp',      True,  0.5, 0.01, 2.0, 1, False, 0.0, True,  1_000_000),
    ('route_a_w4bp',      True,  0.5, 0.01, 4.0, 1, False, 0.0, True,  1_000_000),
    ('route_a_w6bp',      True,  0.5, 0.01, 6.0, 1, False, 0.0, True,  1_000_000),
    ('route_a_tox_w4bp',  True,  0.5, 0.01, 4.0, 1, True,  1.5, True,  1_000_000),
    ('route_a_tox_0p5ms', True,  0.5, 0.01, 4.0, 1, True,  1.5, True,    500_000),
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


def edge_vs_fair_stats(f):
    if not len(f):
        return None
    side, px, usdc_mid, usdt_fair = f[:, 1], f[:, 2], f[:, 4], f[:, 5]
    ok_u = np.isfinite(usdt_fair) & (px > 0)
    ok_c = np.isfinite(usdc_mid) & (px > 0)
    out = {}
    if ok_u.any():
        e = side[ok_u] * (usdt_fair[ok_u] - px[ok_u]) / px[ok_u] * 1e4
        out['edge_vs_usdt_fair_bp'] = {
            'mean': float(np.mean(e)), 'p25': float(np.percentile(e, 25)),
            'p50': float(np.percentile(e, 50)), 'p75': float(np.percentile(e, 75)),
            'frac_positive': float(np.mean(e > 0)),
        }
    if ok_c.any():
        e = side[ok_c] * (usdc_mid[ok_c] - px[ok_c]) / px[ok_c] * 1e4
        out['edge_vs_usdc_mid_bp'] = {'mean': float(np.mean(e)), 'p50': float(np.percentile(e, 50))}
    return out


def summarize_arm(res, arm_cfg, order_qty, mid, eq, pos, fills, fits, diag):
    (steps, n_fill, n_fit, submits, cancels, max_pos, n_sig, n_feed, n_resp,
     turnover, fee, n_trades, t0) = res
    mid, eq, pos, f = mid[:steps], eq[:steps], pos[:steps], fills[:n_fill]
    pnl = float(eq[-1]) if steps else float('nan')
    pnl_bp = (pnl / float(turnover) * 1e4) if turnover > 0 else None
    hourly = []
    max_dd = None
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
    return {
        'arm': arm_cfg[0],
        'params': {
            'use_usdt_fair': arm_cfg[1], 'w_mp': arm_cfg[2], 'gamma': arm_cfg[3],
            'min_half_bp': arm_cfg[4], 'hyst_ticks': arm_cfg[5], 'use_fast_vol': arm_cfg[6],
            'tox_step_bp': arm_cfg[7], 'allow_inside_spread': arm_cfg[8], 'latency_ns': arm_cfg[9],
        },
        'pnl_usdc': pnl, 'pnl_bp': pnl_bp,
        'pnl_by_maker_fee_bp': {str(bp): pnl - bp * 1e-4 * float(turnover) for bp in FEE_SCENARIOS_BP},
        'taker_fee_usdc': float(fee), 'fills': int(n_trades), 'fill_records': int(n_fill),
        'buy_fills': int((f[:, 1] > 0).sum()) if n_fill else 0,
        'sell_fills': int((f[:, 1] < 0).sum()) if n_fill else 0,
        'turnover_usdc': float(turnover), 'submits': int(submits), 'cancels': int(cancels),
        'cancel_to_fill': float(cancels / n_fill) if n_fill > 0 else None,
        'max_abs_pos_units': float(max_pos) / order_qty,
        'mean_abs_pos_units': float(np.nanmean(np.abs(pos[WARMUP:]))) / order_qty if steps > WARMUP else None,
        'end_pos_units': float(pos[-1]) / order_qty if steps else None,
        'max_drawdown_usdc': max_dd, 'positive_hours': f'{pos_hours}/{nz_hours}',
        'hourly_pnl_usdc': hourly, 'markout': markout_table(f, mid, steps, t0),
        'fill_edge': edge_vs_fair_stats(f), 'diag': dict(zip(DIAG_NAMES, (int(v) for v in diag))),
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
    report = {'status': 'started', 'task': 'route_a_usdt_anchored_glft', 'symbol': symbol,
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
        report['rows'] = {f'{symbol}_{k}': v['rows'] for k, v in counts.items()}
        report['rows'][f'{signal}_book_ticker'] = sig_cnt['rows']

        sig_ts, _, _, _, _, sig_mid, sig_mp_dev, sig_bad = read_bbo_full(sig_bbo)
        tgt_ts, tgt_bid, tgt_ask, tgt_bq, tgt_aq, tgt_mid, _, tgt_bad = read_bbo_full(paths['book_ticker'])
        sig_bbo.unlink()

        tick = infer_tick(np.concatenate([tgt_bid[:2_000_000], tgt_ask[:2_000_000]]))
        lot = infer_lot(np.concatenate([tgt_bq[:500_000], tgt_aq[:500_000]]), symbol=symbol)
        med_mid = float(np.median(tgt_mid))
        order_qty = compute_order_qty(med_mid, lot, TARGET_ORDER_USDC)
        lo, hi = float(tgt_bid.min()), float(tgt_ask.max())
        report['spec'] = {
            'tick': tick, 'lot': lot, 'mid_median': med_mid, 'tick_bp': tick / med_mid * 1e4,
            'spread_bp_mean': float(np.mean((tgt_ask - tgt_bid) / tgt_mid) * 1e4),
            'order_qty': order_qty, 'order_notional_usdc': order_qty * med_mid,
            'max_units': MAX_UNITS, 'roi_price': [lo, hi],
            'invalid_bbo_rows': {signal: sig_bad, symbol: tgt_bad},
        }
        print('SPEC', json.dumps(report['spec']), flush=True)

        sig_ts = np.ascontiguousarray(sig_ts + SIGNAL_EXTRA_NS, np.int64)
        sig_mid = np.ascontiguousarray(sig_mid, np.float64)
        sig_mp_dev = np.ascontiguousarray(sig_mp_dev, np.float64)
        grid, basis, bsigma, cov = basis_grid_safe(sig_ts, sig_mid, tgt_ts, tgt_mid)
        report['basis'] = {
            'grid_points': int(len(grid)), 'min_coverage': float(cov.min()),
            'basis_bp_p50': float(np.median(basis) / med_mid * 1e4),
            'sigma_bp_p50': float(np.median(bsigma) / med_mid * 1e4),
        }
        del tgt_ts, tgt_bid, tgt_ask, tgt_bq, tgt_aq, tgt_mid

        conv_start = min([start_us] + [int(c['first_local_us']) for c in counts.values()
                                       if c.get('first_local_us') is not None])
        parts, _ = convert_fuse_parts(paths, counts, work, conv_start, end_us, chunk_minutes, tick, lot)
        for p in paths.values():
            p.unlink()
        report['conversion'] = {'parts': len(parts), 'chunk_minutes': chunk_minutes}
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(hours * STEPS_PER_HOUR)
        part_strs = [str(p) for p in parts]

        for arm in ARMS:
            (name, use_usdt_fair, w_mp, gamma, min_half_bp, hyst_ticks,
             use_fast_vol, tox_step_bp, allow_inside, latency_ns) = arm
            asset = (
                BacktestAsset().data(part_strs).linear_asset(1.0)
                .constant_order_latency(latency_ns, latency_ns)
                .power_prob_queue_model(2.0).no_partial_fill_exchange()
                .trading_value_fee_model(0.0, TAKER_FEE)
                .tick_size(tick).lot_size(lot)
                .roi_lb(lo * 0.90).roi_ub(hi * 1.10).last_trades_capacity(20_000)
            )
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
                    sig_ts, sig_mid, sig_mp_dev, grid, basis,
                    use_usdt_fair, w_mp, gamma, min_half_bp, hyst_ticks,
                    use_fast_vol, tox_step_bp, allow_inside,
                    mid_arr, eq_arr, pos_arr, fills_arr, fits_arr, diag_arr,
                )
            finally:
                hbt.close()
            v = summarize_arm(res, arm, order_qty, mid_arr, eq_arr, pos_arr, fills_arr, fits_arr, diag_arr)
            v['runtime_s'] = round(time.time() - t1, 1)
            report['variants'][name] = v
            mk1 = (v['markout'].get('1s') or {}).get('qty_weighted_bp')
            mk60 = (v['markout'].get('60s') or {}).get('qty_weighted_bp')
            print(f'ARM {name:18s} | pnl={v["pnl_usdc"]:+8.2f} ({v["pnl_bp"] or 0:+6.2f}bp) '
                  f'fills={v["fills"]:5d} turn=${v["turnover_usdc"]/1e3:6.1f}k '
                  f'mk1s={mk1 if mk1 is not None else float("nan"):+6.2f}bp '
                  f'mk60s={mk60 if mk60 is not None else float("nan"):+6.2f}bp '
                  f'dd=${v["max_drawdown_usdc"] or 0:5.2f} {v["runtime_s"]:.1f}s', flush=True)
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
        if r.get('task') == 'route_a_usdt_anchored_glft':
            reports.append(r)

    rows, grouped = [], defaultdict(list)
    for r in reports:
        sym, day, st = r.get('symbol'), r.get('day'), r.get('status')
        if st != 'complete':
            rows.append({'symbol': sym, 'day': day, 'arm': 'ALL', 'status': st, 'error': r.get('error')})
            continue
        for arm_name, v in (r.get('variants') or {}).items():
            mk = v.get('markout') or {}
            fe = (v.get('fill_edge') or {}).get('edge_vs_usdt_fair_bp') or {}
            row = {
                'symbol': sym, 'day': day, 'arm': arm_name, 'status': 'complete',
                'pnl_usdc': v.get('pnl_usdc'), 'pnl_bp': v.get('pnl_bp'),
                'fills': v.get('fills'), 'turnover_k': (v.get('turnover_usdc') or 0.0) / 1e3,
                'mk_100ms': (mk.get('100ms') or {}).get('qty_weighted_bp'),
                'mk_1s': (mk.get('1s') or {}).get('qty_weighted_bp'),
                'mk_5s': (mk.get('5s') or {}).get('qty_weighted_bp'),
                'mk_60s': (mk.get('60s') or {}).get('qty_weighted_bp'),
                'edge_usdt_bp': fe.get('mean'), 'cancel_to_fill': v.get('cancel_to_fill'),
                'max_dd': v.get('max_drawdown_usdc'), 'pos_hours': v.get('positive_hours'),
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
        tot_turn = sum(x['turnover_k'] for x in lst if x.get('turnover_k') is not None)
        pos_days = sum(1 for x in lst if (x.get('pnl_usdc') or 0) > 0)
        agg.append({
            'symbol': sym, 'arm': arm, 'days': len(lst), 'pos_days': f'{pos_days}/{len(lst)}',
            'total_pnl_usdc': tot_pnl,
            'weighted_pnl_bp': (tot_pnl / (tot_turn * 1e3) * 1e4) if tot_turn > 0 else None,
            'mean_fills': avg('fills'), 'mean_turn_k': avg('turnover_k'),
            'mk_100ms': avg('mk_100ms'), 'mk_1s': avg('mk_1s'), 'mk_5s': avg('mk_5s'), 'mk_60s': avg('mk_60s'),
            'edge_usdt_bp': avg('edge_usdt_bp'), 'cancel_to_fill': avg('cancel_to_fill'),
            'mean_max_dd': avg('max_dd'),
            'pnl_by_day': [round(x['pnl_usdc'], 2) for x in sorted(lst, key=lambda y: y['day'])],
        })

    out_json.write_text(json.dumps({'aggregate': agg, 'runs': rows}, indent=2), encoding='utf-8')
    lines = [
        '## Route A Multi-Day L2 Summary (0% Maker Fee, $100/order, max 5 units)', '',
        '| symbol | arm | days (+/n) | total PnL ($) | w-PnL (bp) | fills/d | turn ($k/d) | mk 100ms | mk 1s | mk 5s | mk 60s | edge vs USDT | cxl/fill | maxDD ($) | PnL by day |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for a in agg:
        lines.append(
            f"| {a['symbol']} | {a['arm']} | {a['pos_days']} | {_fmt(a['total_pnl_usdc'], '{:+.2f}')} | "
            f"{_fmt(a['weighted_pnl_bp'], '{:+.2f}')} | {_fmt(a['mean_fills'], '{:.0f}')} | "
            f"{_fmt(a['mean_turn_k'], '{:.1f}')} | {_fmt(a['mk_100ms'], '{:+.2f}')} | "
            f"{_fmt(a['mk_1s'], '{:+.2f}')} | {_fmt(a['mk_5s'], '{:+.2f}')} | {_fmt(a['mk_60s'], '{:+.2f}')} | "
            f"{_fmt(a['edge_usdt_bp'], '{:+.2f}')} | {_fmt(a['cancel_to_fill'], '{:.1f}')} | "
            f"{_fmt(a['mean_max_dd'], '{:.2f}')} | {a['pnl_by_day']} |"
        )
    lines.extend([
        '', '### Per-Day Detail', '',
        '| symbol | day | arm | PnL ($) | PnL (bp) | fills | turn ($k) | mk 1s | mk 60s | edge vs USDT | maxDD ($) | +hrs | status |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|',
    ])
    for r in rows:
        if r.get('status') != 'complete':
            lines.append(f"| {r['symbol']} | {r['day']} | {r['arm']} | | | | | | | | | | {r['status']}: {str(r.get('error'))[:60]} |")
        else:
            lines.append(
                f"| {r['symbol']} | {r['day']} | {r['arm']} | {_fmt(r['pnl_usdc'], '{:+.2f}')} | "
                f"{_fmt(r['pnl_bp'], '{:+.2f}')} | {r['fills']} | {_fmt(r['turnover_k'], '{:.1f}')} | "
                f"{_fmt(r['mk_1s'], '{:+.2f}')} | {_fmt(r['mk_60s'], '{:+.2f}')} | "
                f"{_fmt(r['edge_usdt_bp'], '{:+.2f}')} | {_fmt(r['max_dd'], '{:.2f}')} | {r['pos_hours']} | ok |"
            )
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol')
    ap.add_argument('--day', default='2026-11-01')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--chunk-minutes', type=int, default=180)
    ap.add_argument('--work', type=Path, default=Path('/tmp/kmm_route_a'))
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
