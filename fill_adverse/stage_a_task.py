#!/usr/bin/env python3
"""Stage A task: replay the mm T4 baseline once (mm@1bc0e4f modules, unchanged), then evaluate per-fill
adverse-selection filters offline. Raw CSV / NPZ stay in /tmp; only report.json is written to cwd."""
import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import kaggle_task as kt
from alpha_study import read_book, run_alpha_study
from check_okx_hft_data import SCHEMAS, extract_window
from fill_features import run_stage_a
from origin_glft import DIAG_NAMES, LOT, ORDER_QTY, REFIT_EVERY, STEP_NS, TICK, run_origin_glft
from sweep_study import read_trades
from tardis_segmented_hbt import convert_fuse_parts

WORK = Path('/tmp/kaggle_mm_fill_adverse')
MM_SHA = '1bc0e4f33ddb30357f2e57ebff8cc7e439945755'
EXPECTED_BASELINE = {'day': '2026-11-01', 'hours': 24.0, 'pnl_usdc': -25.69, 'fills': 6625,
                     'source': 'mm Actions 45980300836 (code 7b840a9)'}
EMBARGO_NS = 65 * 1_000_000_000
BASE_KEYS = ('pnl_usdc', 'fills', 'fill_records', 'buy_fills', 'sell_fills', 'turnover_usdc', 'submits', 'cancels',
             'max_abs_position_units', 'max_drawdown_usdc', 'markout', 'hourly_pnl_usdc', 'test_half')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', default='2026-11-01')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--chunk-minutes', type=int, default=60)
    ap.add_argument('--no-gbm', action='store_true')
    args = ap.parse_args()
    t_start = time.time()
    report = {'status': 'started', 'task': 'stage_a_fill_adverse', 'mm_sha': MM_SHA, 'day': args.day,
              'hours': args.hours, 'exchange': kt.EXCHANGE, 'target': kt.TARGET, 'signal': kt.SIGNAL,
              'config': {'latency_ns': kt.LATENCY_NS, 'gamma': kt.GAMMA, 'order_qty_eth': ORDER_QTY,
                         'queue_model': 'power_prob(2.0)', 'fill_model': 'no_partial', 'maker_fee': 0.0,
                         'taker_fee': kt.TAKER_FEE, 'train_end': 'alpha test start - embargo',
                         'embargo_ns': EMBARGO_NS,
                         'alpha_note': 'alpha B predictions are in-sample on the first half (ridge fit there)'},
              'expected_baseline': EXPECTED_BASELINE}
    out_path = Path('report.json')

    def save():
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')

    try:
        day0 = datetime.strptime(args.day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        if day0.day != 1:
            raise ValueError('Tardis free day must be the first of a month')
        start_us = int(day0.timestamp()) * 1_000_000
        end_us = start_us + int(args.hours * 3600) * 1_000_000
        shutil.rmtree(WORK, ignore_errors=True)
        WORK.mkdir(parents=True)
        paths, counts = {}, {}
        for kind in SCHEMAS:
            paths[kind] = WORK / f'{kt.TARGET}_{kind}.csv'
            counts[kind] = extract_window(kind, args.day, end_us, paths[kind], max_rows=kt.MAX_ROWS,
                                          exchange=kt.EXCHANGE, symbol=kt.TARGET)
            print('DOWNLOADED', kt.TARGET, kind, json.dumps(counts[kind]), flush=True)
        sig_bbo = WORK / f'{kt.SIGNAL}_book_ticker.csv'
        sig_tr = WORK / f'{kt.SIGNAL}_trades.csv'
        report['feed_counts'] = {f'{kt.TARGET}_{k}': v for k, v in counts.items()}
        for kind, p in (('book_ticker', sig_bbo), ('trades', sig_tr)):
            report['feed_counts'][f'{kt.SIGNAL}_{kind}'] = extract_window(
                kind, args.day, end_us, p, max_rows=kt.MAX_ROWS, exchange=kt.EXCHANGE, symbol=kt.SIGNAL)
            print('DOWNLOADED', kt.SIGNAL, kind, flush=True)
        report['download_s'] = round(time.time() - t_start, 1)
        save()

        alpha_pred = {}
        a = run_alpha_study(paths['trades'], sig_tr, paths['book_ticker'], sig_bbo, TICK,
                            names=(kt.TARGET, kt.SIGNAL), gbm=False, pred_out=alpha_pred)
        report['alpha_study'] = {k: a.get(k) for k in ('grid', 'checks', 'ridge', 'runtime_s')}
        print('ALPHA_STUDY', a.get('runtime_s'), flush=True)
        books = {'c': read_book(paths['book_ticker']), 'u': read_book(sig_bbo)}
        trades = {}
        for key, p in (('c', paths['trades']), ('u', sig_tr)):
            tr = read_trades(p, TICK)
            trades[key] = {k: tr[k] for k in ('loc', 'sg', 'cum_notional')}
        sig_ts, sig_mid, _, _, sig_bad = kt.read_bbo(sig_bbo)
        tgt_ts, tgt_mid, lo, hi, tgt_bad = kt.read_bbo(paths['book_ticker'])
        sig_bbo.unlink()
        sig_tr.unlink()
        sig_ts = sig_ts + kt.SIGNAL_EXTRA_NS
        grid, basis, bsigma, coverage = kt.basis_grid(sig_ts, sig_mid, tgt_ts, tgt_mid)
        report['basis'] = {'grid_points': int(len(grid)), 'min_coverage': float(coverage.min()),
                           'invalid_bbo_rows': {kt.SIGNAL: sig_bad, kt.TARGET: tgt_bad}}
        del tgt_ts, tgt_mid
        conv_start = min([start_us] + [int(c['first_local_us']) for c in counts.values()
                                       if c.get('first_local_us') is not None])
        parts, details = convert_fuse_parts(paths, counts, WORK, conv_start, end_us, args.chunk_minutes, TICK, LOT)
        for p in paths.values():
            p.unlink()
        report['conversion'] = {'parts': len(parts), 'roi_price': [lo, hi]}
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(args.hours * kt.STEPS_PER_HOUR)
        asset = (BacktestAsset().data([str(p) for p in parts]).linear_asset(1.0)
                 .constant_order_latency(kt.LATENCY_NS, kt.LATENCY_NS)
                 .power_prob_queue_model(2.0).no_partial_fill_exchange()
                 .trading_value_fee_model(0.0, kt.TAKER_FEE)
                 .tick_size(TICK).lot_size(LOT)
                 .roi_lb(lo * 0.97).roi_ub(hi * 1.03).last_trades_capacity(20_000))
        hbt = ROIVectorMarketDepthBacktest([asset])
        mid = np.full(max_steps, np.nan)
        eq = np.full(max_steps, np.nan)
        pos = np.full(max_steps, np.nan)
        fills = np.zeros((max_steps, 4))
        fits = np.full((max_steps // REFIT_EVERY + 2, 5), np.nan)
        diag = np.zeros(len(DIAG_NAMES), np.int64)
        intervals = np.zeros((kt.INTERVAL_CAP, 2), np.int64)
        t1 = time.time()
        try:
            res = run_origin_glft(hbt, max_steps, sig_ts, sig_mid, grid, basis, bsigma, 0.0, 0, kt.GAMMA,
                                  mid, eq, pos, fills, fits, diag, intervals,
                                  np.zeros(0, np.int64), np.zeros(0, np.float64), 0.0)
        finally:
            hbt.close()
        steps, n_fill, t0 = int(res[0]), int(res[1]), int(res[-1])
        test_ns = int(alpha_pred['test_start_ns'])
        v = kt.summarize(res, 'baseline', 0.0, 0, mid, eq, pos, fills, fits, diag, intervals)
        v['test_half'] = kt.second_half(fills[:n_fill], eq, steps, t0, test_ns, mid)
        report['baseline'] = {k: v.get(k) for k in BASE_KEYS}
        report['baseline']['runtime_s'] = round(time.time() - t1, 1)
        print('BASELINE', json.dumps({k: v.get(k) for k in ('pnl_usdc', 'fills', 'turnover_usdc')}), flush=True)
        save()

        alpha = {h: (alpha_pred['grid_ns'], alpha_pred[f'B_{h}']) for h in ('100ms', '1s', '5s')
                 if f'B_{h}' in alpha_pred}
        report['stage_a'] = run_stage_a(fills[:n_fill].copy(), mid[:steps], pos[:steps], steps, t0, STEP_NS,
                                        kt.LATENCY_NS, TICK, ORDER_QTY, books, trades, alpha,
                                        (grid, basis, bsigma), test_ns - EMBARGO_NS, test_ns,
                                        gbm=not args.no_gbm)
        print('STAGE_A', json.dumps(report['stage_a'].get('verdict') or report['stage_a'].get('skipped')),
              flush=True)
        report['status'] = 'complete'
    except Exception as exc:
        report['status'] = 'error'
        report['error'] = f'{type(exc).__name__}: {exc}'
        report['traceback'] = traceback.format_exc()[-4000:]
        print(report['traceback'], flush=True)
    finally:
        report['elapsed_s'] = round(time.time() - t_start, 1)
        save()
        shutil.rmtree(WORK, ignore_errors=True)
    return 0 if report['status'] == 'complete' else 1


if __name__ == '__main__':
    sys.exit(main())