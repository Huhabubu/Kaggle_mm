#!/usr/bin/env python3
"""Dual-Asset Backtest Runner & Aggregator:
Asset 0 = Binance USDC-M Perp (VIP0: 0 bp Maker / 5 bp Taker)
Asset 1 = Binance USDT-M Perp (VIP0: 2 bp Maker / 5 bp Taker)
Sizing: $10/order, max 10 units ($100) per side.
"""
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
from dual_glft import DIAG_NAMES, STEP_NS, WARMUP, run_dual_glft
from tardis_segmented_hbt import convert_fuse_parts

EXCHANGE = 'binance-futures'
MAX_ROWS = 75_000_000
STEPS_PER_HOUR = 36_000
USDC_MAKER_FEE = 0.0
USDC_TAKER_FEE = 0.0005
USDT_MAKER_FEE = 0.0002   # Binance VIP0: 2.0 bp maker
USDT_TAKER_FEE = 0.0005   # Binance VIP0: 5.0 bp taker
TARGET_ORDER_USDC = 10.0
MAX_UNITS = 10.0          # Max $100 inventory per side
LATENCY_NS = 1_000_000

KNOWN_LOTS = {
    'BIOUSDC': 1.0, 'BIOUSDT': 1.0,
    'HBARUSDC': 1.0, 'HBARUSDT': 1.0,
    'LTCUSDC': 0.001, 'LTCUSDT': 0.001,
}

# (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
#  threat_f, safe_f, hard_f, min_tol_t, min_tol_s, min_life_s,
#  n_layers, layer_step_f, allow_inside, hedge_mode, hedge_trig, max_unhedged_taker, ex_mode)
ARMS = (
    ('single_1ord',          True, 0.5, 0.01, 2.5, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 1, 0.70, True, 0,  1.0, 99.0, 'power_nopartial'),
    ('single_2ord_ladder',   True, 0.5, 0.01, 2.5, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 0.70, True, 0,  1.0, 99.0, 'power_nopartial'),
    ('dual_2ord_maker_h1',   True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 0.70, True, 1,  1.0,  4.0, 'power_nopartial'),
    ('dual_2ord_thresh_h2',  True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 0.70, True, 1,  2.0,  5.0, 'power_nopartial'),
    ('dual_2ord_taker_arb',  True, 0.5, 0.01, 7.0, 3.5, 4.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 0.60, True, 2,  1.0,  1.0, 'power_nopartial'),
    ('dual_strict_partial',  True, 0.5, 0.01, 3.0, 2.5, 3.5, 0.30, 0.55, 0.50, 2, 3, 5.0, 2, 0.70, True, 1,  2.0,  5.0, 'strict_partial'),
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
    return ts[ok], bid[ok], ask[ok], bq[ok], aq[ok], 0.5 * (bid[ok] + ask[ok])


def basis_grid_safe(sig_ts, sig_mid, tgt_ts, tgt_mid):
    first = max(int(sig_ts[0]), int(tgt_ts[0]))
    last = min(int(sig_ts[-1]), int(tgt_ts[-1]))
    step = 5 * NS
    start = -(-(first + 605 * NS) // step) * step
    if start > last:
        raise ValueError('not enough paired history for 600s basis')
    return exact_moments_5s(sig_ts, sig_mid, tgt_ts, tgt_mid, start, last + 1)


def summarize_dual_arm(res, arm_cfg, order_qty, eq_tot, eq_c, eq_u, pos_c, pos_u, diag):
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
    # BNB 10% fee discount on USDT saves 10% of fee_u
    pnl_bnb = pnl_tot + 0.10 * float(fee_u)
    w_bp_c = (pnl_tot / float(tv_c) * 1e4) if tv_c > 0 else None

    return {
        'arm': arm_cfg[0], 'status': 'ok',
        'pnl_tot': pnl_tot, 'pnl_bnb10': pnl_bnb,
        'pnl_usdc_leg': pnl_c, 'pnl_usdt_leg': pnl_u,
        'w_bp_on_usdc_turn': w_bp_c,
        'max_dd': max_dd,
        'usdc_fills': int(tr_c), 'usdc_turn': float(tv_c), 'usdc_fee': float(fee_c),
        'usdt_fills': int(tr_u), 'usdt_turn': float(tv_u), 'usdt_fee': float(fee_u),
        'usdc_cxl_fill': float(diag[4] / max(tr_c, 1)) if tr_c > 0 else None,
        'usdt_cxl_fill': float(diag[8] / max(tr_u, 1)) if tr_u > 0 else None,
        'usdt_maker_sub': int(diag[6]), 'usdt_taker_sub': int(diag[7]),
        'max_pos_c_u': float(max_abs_c) / order_qty,
        'max_net_delta_u': float(max_abs_net) / order_qty,
        'mean_net_delta_u': float(np.nanmean(np.abs(net[WARMUP:]))) / order_qty if steps > WARMUP else None,
        'end_pos_c_u': float(pos_c[-1]) / order_qty if steps else 0.0,
        'end_pos_u_u': float(pos_u[-1]) / order_qty if steps else 0.0,
        'diag': dict(zip(DIAG_NAMES, (int(v) for v in diag))),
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
    report = {'status': 'started', 'task': 'dual_hedge_v1', 'symbol': symbol,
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

        # Download BOTH USDC and USDT full L2 feeds
        paths_c, counts_c = {}, {}
        for kind in SCHEMAS:
            paths_c[kind] = w_c / f'{symbol}_{kind}.csv'
            counts_c[kind] = extract_with_retry(kind, day, end_us, paths_c[kind], EXCHANGE, symbol)
            print('DL', symbol, kind, counts_c[kind]['rows'], flush=True)

        paths_u, counts_u = {}, {}
        for kind in SCHEMAS:
            paths_u[kind] = w_u / f'{usdt_sym}_{kind}.csv'
            counts_u[kind] = extract_with_retry(kind, day, end_us, paths_u[kind], EXCHANGE, usdt_sym)
            print('DL', usdt_sym, kind, counts_u[kind]['rows'], flush=True)

        ts_c, bid_c, ask_c, bq_c, aq_c, mid_c = read_bbo(paths_c['book_ticker'])
        ts_u, bid_u, ask_u, bq_u, aq_u, mid_u = read_bbo(paths_u['book_ticker'])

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
        del ts_c, bid_c, ask_c, bq_c, aq_c, mid_c, ts_u, bid_u, ask_u, bq_u, aq_u, mid_u

        # Convert BOTH USDC and USDT to HBT NPZ segments
        c_start = min([start_us] + [int(c['first_local_us']) for c in counts_c.values() if c.get('first_local_us') is not None])
        parts_c, _ = convert_fuse_parts(paths_c, counts_c, w_c, c_start, end_us, 180, tick_c, lot_c)
        for p in paths_c.values():
            p.unlink()

        u_start = min([start_us] + [int(c['first_local_us']) for c in counts_u.values() if c.get('first_local_us') is not None])
        parts_u, _ = convert_fuse_parts(paths_u, counts_u, w_u, u_start, end_us, 60, tick_u, lot_u)
        for p in paths_u.values():
            p.unlink()
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(hours * STEPS_PER_HOUR)
        pc_strs = [str(p) for p in parts_c]
        pu_strs = [str(p) for p in parts_u]

        for arm in ARMS:
            (name, use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
             threat_f, safe_f, hard_f, min_tol_t, min_tol_s, min_life_s,
             n_layers, layer_step_f, allow_inside, h_mode, h_trig, max_unh_taker, ex_mode) = arm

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
                res = run_dual_glft(
                    hbt, max_steps, tick_c, tick_u, common_lot, order_qty, MAX_UNITS,
                    grid, basis, bsigma,
                    use_usdt_fair, w_mp, gamma, min_bp, k_spr, k_bsig,
                    threat_f, safe_f, hard_f, min_tol_t, min_tol_s, int(min_life_s * 1e9),
                    n_layers, layer_step_f, allow_inside, h_mode, h_trig, max_unh_taker,
                    mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, diag_arr,
                )
                v = summarize_dual_arm(res, arm, order_qty, eq_tot, eq_c, eq_u, pos_c, pos_u, diag_arr)
                v['runtime_s'] = round(time.time() - t1, 1)
                report['variants'][name] = v
                print(f'ARM {name:20s} | tot={v["pnl_tot"]:+6.2f} (c={v["pnl_usdc_leg"]:+6.2f} u={v["pnl_usdt_leg"]:+6.2f} ufee={v["usdt_fee"]:4.2f}) '
                      f'bp={v["w_bp_on_usdc_turn"] or 0:+5.2f} fc={v["usdc_fills"]:4d} fu={v["usdt_fills"]:4d} '
                      f'cxl={v["usdc_cxl_fill"] or 0:4.1f} netMax={v["max_net_delta_u"]:4.1f} dd={v["max_dd"]:4.2f} {v["runtime_s"]:.1f}s',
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
        if r.get('task') == 'dual_hedge_v1':
            reports.append(r)

    rows, grouped = [], defaultdict(list)
    for r in reports:
        sym, day, st = r.get('symbol'), r.get('day'), r.get('status')
        sp = r.get('spec') or {}
        if st != 'complete':
            rows.append({'symbol': sym, 'day': day, 'arm': 'ALL', 'status': st, 'error': r.get('error')})
            continue
        for arm_name, v in (r.get('variants') or {}).items():
            if v.get('status') != 'ok':
                rows.append({'symbol': sym, 'day': day, 'arm': arm_name, 'status': 'error', 'error': v.get('error')})
                continue
            row = dict(v, symbol=sym, day=day, day_ret_pct=sp.get('day_ret_pct', 0.0), day_amp_pct=sp.get('day_amp_pct', 0.0))
            rows.append(row)
            grouped[(sym, arm_name)].append(row)

    arm_order = [a[0] for a in ARMS]
    agg = []
    for (sym, arm), lst in sorted(grouped.items(), key=lambda kv: (kv[0][0], arm_order.index(kv[0][1]) if kv[0][1] in arm_order else 99)):
        def avg(k):
            xs = [x[k] for x in lst if x.get(k) is not None and math.isfinite(x[k])]
            return statistics.mean(xs) if xs else None
        tot_pnl = sum(x['pnl_tot'] for x in lst)
        tot_bnb = sum(x['pnl_bnb10'] for x in lst)
        tot_c_turn = sum(x['usdc_turn'] for x in lst)
        tot_u_fee = sum(x['usdt_fee'] for x in lst)
        pos_days = sum(1 for x in lst if x['pnl_tot'] > 0)
        agg.append({
            'symbol': sym, 'arm': arm, 'pos_days': f'{pos_days}/{len(lst)}',
            'tot_pnl': tot_pnl, 'tot_bnb': tot_bnb,
            'w_bp': (tot_pnl / tot_c_turn * 1e4) if tot_c_turn > 0 else None,
            'worst_day': min(x['pnl_tot'] for x in lst),
            'worst_dd': max(x['max_dd'] for x in lst),
            'fc_d': avg('usdc_fills'), 'fu_d': avg('usdt_fills'),
            'tot_u_fee': tot_u_fee, 'cxl_c': avg('usdc_cxl_fill'),
            'mean_net_d': avg('mean_net_delta_u'), 'max_net_d': max(x['max_net_delta_u'] for x in lst),
            'pnl_by_day': [round(x['pnl_tot'], 2) for x in sorted(lst, key=lambda y: y['day'])],
        })

    out_json.write_text(json.dumps({'aggregate': agg, 'runs': rows}, indent=2), encoding='utf-8')
    lines = [
        '## Dual-Asset Joint L2 Backtest Summary (VIP0: USDC 0/5bp + USDT 2/5bp, $10/order, max 10 units = $100)', '',
        '| symbol | arm | +/n | totalPnL ($) | BNB10% ($) | w-bp (USDC) | worstDay | worstDD | usdcF/d | usdtF/d | totUfee | cxl/f | avg|netΔ| | max|netΔ| | PnL by day |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for a in agg:
        lines.append(
            f"| {a['symbol']} | {a['arm']} | {a['pos_days']} | {a['tot_pnl']:+.2f} | {a['tot_bnb']:+.2f} | "
            f"{_fmt(a['w_bp'], '{:+.2f}')} | {a['worst_day']:+.2f} | {a['worst_dd']:.2f} | "
            f"{_fmt(a['fc_d'], '{:.0f}')} | {_fmt(a['fu_d'], '{:.0f}')} | {a['tot_u_fee']:.2f} | "
            f"{_fmt(a['cxl_c'], '{:.1f}')} | {_fmt(a['mean_net_d'], '{:.2f}')} | {a['max_net_d']:.1f} | {a['pnl_by_day']} |"
        )
    lines.extend([
        '', '### Per-Day Detail', '',
        '| symbol | day | ret% | amp% | single_1ord | 2ord_ladder | maker_h1 | thresh_h2 | taker_arb | strict_part |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ])
    by_sd = defaultdict(dict)
    for r in rows:
        if r.get('status') == 'ok':
            by_sd[(r['symbol'], r['day'])][r['arm']] = r
    for (sym, day) in sorted(by_sd):
        d = by_sd[(sym, day)]
        ref = next(iter(d.values()))
        gp = lambda k: _fmt(d[k]['pnl_tot'], '{:+.2f}') if k in d else 'ERR'
        lines.append(
            f"| {sym} | {day} | {ref['day_ret_pct']:+.1f}% | {ref['day_amp_pct']:.1f}% | "
            f"{gp('single_1ord')} | {gp('single_2ord_ladder')} | {gp('dual_2ord_maker_h1')} | "
            f"{gp('dual_2ord_thresh_h2')} | {gp('dual_2ord_taker_arb')} | {gp('dual_strict_partial')} |"
        )
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol')
    ap.add_argument('--day', default='2026-11-01')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--work', type=Path, default=Path('/tmp/kmm_dual_hedge'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--aggregate', type=Path)
    args = ap.parse_args()
    if args.aggregate:
        print(aggregate_reports(args.aggregate, args.out))
        return 0
    if not args.symbol:
        ap.error('--symbol is required unless --aggregate is set')
    return run_symbol_day(args.symbol, args.day, args.hours, args.work, args.out)


if __name__ == '__main__':
    raise SystemExit(main())
