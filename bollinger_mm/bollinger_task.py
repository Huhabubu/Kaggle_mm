"""Multi-Coin Route 1 (Piecewise-Skew Bollinger) vs Route 2 (OU-GLFT) + strict_partial L2 Runner."""
import argparse
import io
import json
import math
import re
import shutil
import sys
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_DIR / 'portfolio_mm'))

from bb_signals import BB_DIAG_NAMES, MIN_LIFE_DEFAULT_NS
from bollinger_glft import run_bollinger_mm
from ou_glft import run_ou_glft
from portfolio_glft import DIAG_NAMES as GLFT_DIAG_NAMES, run_portfolio_glft
from portfolio_task import (
    EXCHANGE, STEPS_PER_HOUR, TARGET_ORDER_USDC,
    USDC_MAKER_FEE, USDC_SCHEMAS, USDC_TAKER_FEE,
    USDT_MAKER_FEE, USDT_SCHEMAS, USDT_TAKER_FEE,
    basis_grid_safe, build_l1_hbt_array, compute_causal_init_mid,
    compute_common_qty, extract_with_retry, ffill_utc_1m,
    infer_lot, infer_tick, read_bbo,
)
from basis_moments import NS
from tardis_segmented_hbt import convert_fuse_parts

MAX_UNITS = 5.0
LAT_NS = 1_000_000

# (name, engine, cfg, ex_mode)
ARMS = (
    ('ref_a1_strict',      'glft', 'a1_single_12s', 'strict_partial'),
    ('bb_b_raw_strict',    'bb',   2,               'strict_partial'),
    ('r1_bb_skew',         'bb',   5,               'power_nopartial'),
    ('r1_bb_skew_strict',  'bb',   5,               'strict_partial'),
    ('r2_ou_glft',         'ou',   (0.65, 0.90),    'power_nopartial'),
    ('r2_ou_glft_strict',  'ou',   (0.65, 0.90),    'strict_partial'),
    ('r2_ou_half_strict',  'ou',   (0.70, 0.55),    'strict_partial'),
)


def fetch_prev_day_1m_klines(usdt_sym, target_day, day_start_ns):
    d0 = datetime.strptime(target_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    prev_day = (d0 - timedelta(days=1)).strftime('%Y-%m-%d')
    url = f'https://data.binance.vision/data/futures/um/daily/klines/{usdt_sym}/1m/{usdt_sym}-1m-{prev_day}.zip'
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    df = pd.read_csv(f, header=None)
            if not str(df.iloc[0, 0]).isdigit():
                df = df.iloc[1:].reset_index(drop=True)
            close_time_ms = df.iloc[:, 6].astype(np.int64).to_numpy()
            hi = df.iloc[:, 2].astype(np.float64).to_numpy()
            lo = df.iloc[:, 3].astype(np.float64).to_numpy()
            cl = df.iloc[:, 4].astype(np.float64).to_numpy()
            ok = (close_time_ms * 1_000_000 < day_start_ns) & np.isfinite(cl) & (cl > 0)
            hi, lo, cl = hi[ok], lo[ok], cl[ok]
            if len(cl) > 720:
                hi, lo, cl = hi[-720:], lo[-720:], cl[-720:]
            print(f'SEED D-1 {prev_day} {usdt_sym} 1m klines: {len(cl)} bars', flush=True)
            return cl.astype(np.float64), hi.astype(np.float64), lo.astype(np.float64)
        except Exception as exc:
            if attempt == 2:
                print(f'WARN: failed to fetch D-1 klines {url}: {exc}', flush=True)
                empty = np.zeros(0, np.float64)
                return empty, empty, empty
            time.sleep(2 * (attempt + 1))


def _summarize_bb(name, res, order_qty, eq_tot, eq_utc_1m, hour_snaps, diag):
    steps, max_abs_c, tv_c, fee_c, tr_c, end_eq_c, end_pos_c = res
    eq_s = eq_tot[:steps]
    pnl_tot = float(end_eq_c) if math.isfinite(end_eq_c) else (float(eq_s[-1]) if steps else float('nan'))
    e2 = np.nan_to_num(eq_s, nan=0.0) if steps else np.zeros(1)
    if math.isfinite(pnl_tot):
        e2 = np.append(e2, pnl_tot)
    max_dd = float(np.max(np.maximum.accumulate(e2) - e2))
    w_bp = (pnl_tot / float(tv_c) * 1e4) if tv_c > 0 else None
    eq_1m = ffill_utc_1m(eq_utc_1m)
    if math.isfinite(pnl_tot):
        eq_1m[-1] = pnl_tot
    snaps = [
        [round(float(r[0]), 6), round(float(r[1]), 6), round(float(r[2]), 8), round(float(r[3]), 8)]
        if math.isfinite(r[2]) else None
        for r in hour_snaps
    ]
    dmap = dict(zip(BB_DIAG_NAMES, (int(v) for v in diag)))
    return {
        'arm': name, 'status': 'ok',
        'pnl_tot': pnl_tot, 'w_bp_on_usdc_turn': w_bp, 'max_dd': max_dd,
        'usdc_fills': int(tr_c), 'usdc_turn': float(tv_c), 'usdc_fee': float(fee_c),
        'usdc_cxl_fill': float(dmap['usdc_cancels'] / max(tr_c, 1)) if tr_c > 0 else None,
        'max_pos_c_u': float(max_abs_c) / order_qty,
        'end_pos_c_u': float(end_pos_c) / order_qty,
        'total_trips': dmap['total_trips'], 'win_trips': dmap['win_trips'],
        'diag': dmap,
        'eq_utc_1m': [round(float(x), 4) for x in eq_1m],
        'hour_snaps': snaps,
    }


def _summarize_glft(name, res, order_qty, eq_tot, eq_utc_1m, hour_snaps, diag):
    (steps, max_abs_c, _mn, tv_c, fee_c, tr_c, _tvu, _fu, _tru,
     end_eq_tot, _ec, _eu, end_pos_c, _pu) = res
    eq_s = eq_tot[:steps]
    pnl_tot = float(end_eq_tot) if math.isfinite(end_eq_tot) else (float(eq_s[-1]) if steps else float('nan'))
    e2 = np.nan_to_num(eq_s, nan=0.0) if steps else np.zeros(1)
    if math.isfinite(pnl_tot):
        e2 = np.append(e2, pnl_tot)
    max_dd = float(np.max(np.maximum.accumulate(e2) - e2))
    w_bp = (pnl_tot / float(tv_c) * 1e4) if tv_c > 0 else None
    eq_1m = ffill_utc_1m(eq_utc_1m)
    if math.isfinite(pnl_tot):
        eq_1m[-1] = pnl_tot
    snaps = [
        [round(float(r[0]), 6), round(float(r[1]), 6), round(float(r[2]), 8), round(float(r[3]), 8)]
        if math.isfinite(r[2]) else None
        for r in hour_snaps
    ]
    dmap = dict(zip(GLFT_DIAG_NAMES, (int(v) for v in diag)))
    return {
        'arm': name, 'status': 'ok',
        'pnl_tot': pnl_tot, 'w_bp_on_usdc_turn': w_bp, 'max_dd': max_dd,
        'usdc_fills': int(tr_c), 'usdc_turn': float(tv_c), 'usdc_fee': float(fee_c),
        'usdc_cxl_fill': float(dmap['usdc_cancels'] / max(tr_c, 1)) if tr_c > 0 else None,
        'max_pos_c_u': float(max_abs_c) / order_qty,
        'end_pos_c_u': float(end_pos_c) / order_qty,
        'total_trips': 0, 'win_trips': 0,
        'diag': dmap,
        'eq_utc_1m': [round(float(x), 4) for x in eq_1m],
        'hour_snaps': snaps,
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

    report = {
        'status': 'started', 'task': 'bollinger_mm_v2',
        'symbol': symbol, 'usdt_symbol': usdt_sym, 'day': day, 'hours': hours,
        'variants': {},
    }

    def save():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')

    work = Path(work_dir) / f'{symbol}_{day}'
    w_c, w_u = work / 'usdc', work / 'usdt'
    try:
        shutil.rmtree(work, ignore_errors=True)
        w_c.mkdir(parents=True)
        w_u.mkdir(parents=True)

        seed_cl, seed_hi, seed_lo = fetch_prev_day_1m_klines(usdt_sym, day, day_start_ns)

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

        init_mid = compute_causal_init_mid(ts_c, mid_c, 60 * NS)
        order_qty = compute_common_qty(init_mid, common_lot, TARGET_ORDER_USDC)
        lo_c, hi_c = float(bid_c.min()), float(ask_c.max())
        lo_u, hi_u = float(bid_u.min()), float(ask_u.max())
        day_ret_pct = float((mid_c[-1] - mid_c[0]) / mid_c[0] * 100.0)
        day_amp_pct = float((hi_c - lo_c) / init_mid * 100.0)

        grid, basis, bsigma, _ = basis_grid_safe(ts_u, mid_u, ts_c, mid_c)
        usdt_arr, dropped_stale_u = build_l1_hbt_array(ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, paths_u['trades'])
        for p in paths_u.values():
            p.unlink()
        del ex_u, ts_u, bid_u, ask_u, bq_u, aq_u, mid_u, ts_c, bid_c, ask_c, bq_c, aq_c, mid_c

        report['spec'] = {
            'tick_c': tick_c, 'lot_c': lot_c, 'tick_u': tick_u, 'lot_u': lot_u,
            'common_lot': common_lot, 'order_qty': order_qty,
            'init_mid': round(init_mid, 8), 'order_usdc_init': round(order_qty * init_mid, 2),
            'max_units': MAX_UNITS, 'day_ret_pct': round(day_ret_pct, 2),
            'day_amp_pct': round(day_amp_pct, 2), 'seed_bars': int(len(seed_cl)),
            'usdt_dropped_stale_bbo': dropped_stale_u,
        }
        print('SPEC', json.dumps(report['spec']), flush=True)

        c_start = min([start_us] + [int(c['first_local_us']) for c in counts_c.values() if c.get('first_local_us') is not None])
        parts_c, _ = convert_fuse_parts(paths_c, counts_c, w_c, c_start, end_us, 180, tick_c, lot_c)
        for p in paths_c.values():
            p.unlink()
        save()

        from hftbacktest import BacktestAsset, ROIVectorMarketDepthBacktest
        max_steps = int(hours * STEPS_PER_HOUR)
        pc_strs = [str(p) for p in parts_c]

        for name, engine, cfg, ex_mode in ARMS:
            ac = (BacktestAsset().data(pc_strs).linear_asset(1.0)
                  .constant_order_latency(LAT_NS, LAT_NS)
                  .trading_value_fee_model(USDC_MAKER_FEE, USDC_TAKER_FEE)
                  .tick_size(tick_c).lot_size(lot_c)
                  .roi_lb(lo_c * 0.85).roi_ub(hi_c * 1.15).last_trades_capacity(20_000))
            au = (BacktestAsset().data(usdt_arr).linear_asset(1.0)
                  .constant_order_latency(LAT_NS, LAT_NS)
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
            pos_c = np.full(max_steps, np.nan)
            eq_utc_1m = np.full(1440, np.nan)
            hour_snaps = np.full((25, 4), np.nan)
            t1 = time.time()
            try:
                if engine == 'glft':
                    eq_c = np.full(max_steps, np.nan)
                    eq_u = np.full(max_steps, np.nan)
                    pos_u = np.full(max_steps, np.nan)
                    diag_arr = np.zeros(len(GLFT_DIAG_NAMES), np.int64)
                    res = run_portfolio_glft(
                        hbt, max_steps, day_start_ns, tick_c, tick_u, common_lot, order_qty, MAX_UNITS,
                        grid, basis, bsigma,
                        True, 0.5, 0.01, 3.0, 2.5, 3.5,
                        0.30, 0.55, 0.50, 2, 3, int(12.0 * 1e9),
                        1, 1.50, True, 0, 0.45, 0.25, int(3.0 * 1e9), 0.0, 1.0,
                        0, 1.5, 1.0, 0.0, 0.0, 6.0, 0, 99.0, 0.0, 99.0,
                        mid_arr, eq_tot, eq_c, eq_u, pos_c, pos_u, eq_utc_1m, hour_snaps, diag_arr,
                    )
                    v = _summarize_glft(name, res, order_qty, eq_tot, eq_utc_1m, hour_snaps, diag_arr)
                elif engine == 'bb':
                    diag_arr = np.zeros(len(BB_DIAG_NAMES), np.int64)
                    res = run_bollinger_mm(
                        hbt, max_steps, day_start_ns, tick_c, tick_u, lot_c, order_qty, MAX_UNITS,
                        grid, basis, bsigma, seed_cl, seed_hi, seed_lo,
                        int(cfg), 1.75, 8.0, MIN_LIFE_DEFAULT_NS,
                        mid_arr, eq_tot, pos_c, eq_utc_1m, hour_snaps, diag_arr,
                    )
                    v = _summarize_bb(name, res, order_qty, eq_tot, eq_utc_1m, hour_snaps, diag_arr)
                else:
                    alpha_ou, bb_scale = cfg
                    diag_arr = np.zeros(len(BB_DIAG_NAMES), np.int64)
                    res = run_ou_glft(
                        hbt, max_steps, day_start_ns, tick_c, tick_u, lot_c, order_qty, MAX_UNITS,
                        grid, basis, bsigma, seed_cl, seed_hi, seed_lo,
                        0.015, float(alpha_ou), float(bb_scale), 1.75, 8.0, MIN_LIFE_DEFAULT_NS,
                        mid_arr, eq_tot, pos_c, eq_utc_1m, hour_snaps, diag_arr,
                    )
                    v = _summarize_bb(name, res, order_qty, eq_tot, eq_utc_1m, hour_snaps, diag_arr)
                v['runtime_s'] = round(time.time() - t1, 1)
                report['variants'][name] = v
                print(
                    f'ARM {name:20s} | net={v["pnl_tot"]:+6.2f} bp={v["w_bp_on_usdc_turn"] or 0:+5.2f} '
                    f'fc={v["usdc_fills"]:4d} trips={v["win_trips"]}/{v["total_trips"]} '
                    f'cxl={v["usdc_cxl_fill"] or 0:4.1f} dd={v["max_dd"]:4.2f} endP={v["end_pos_c_u"]:+4.1f}u '
                    f'fee={v["usdc_fee"]:.4f} {v["runtime_s"]:.1f}s',
                    flush=True,
                )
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
            if d.get('task') == 'bollinger_mm_v2' and d.get('status') == 'complete':
                rows.append(d)
        except Exception:
            continue

    rows.sort(key=lambda r: (r['symbol'], r['day']))
    arm_names = [a[0] for a in ARMS]
    by_day = {}
    by_sym = {}
    for r in rows:
        by_day.setdefault(r['day'], []).append(r)
        by_sym.setdefault(r['symbol'], []).append(r)

    summary = {'count': len(rows), 'arms': {}, 'by_symbol': {}, 'by_day': {}}
    lines = [
        f'# Multi-Coin Route 1 vs Route 2 (OU-GLFT) + strict_partial Audit ({len(rows)} coin-days)\n',
        '| Arm | Total Net ($) | Net bp | Coin-Day Win | Port-Day Win | Trip Win | Fills | Max Coin DD | **5-Coin Port DD** | cxl/fill | Fee ($) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]

    for arm in arm_names:
        tot = tvc = cxl_w = fee = max_s_dd = 0.0
        fc = cw = cc = tt = tw = 0
        for r in rows:
            v = r.get('variants', {}).get(arm)
            if not v or v.get('status') != 'ok':
                continue
            tot += v['pnl_tot']
            tvc += v['usdc_turn']
            fc += v['usdc_fills']
            fee += v['usdc_fee']
            cxl_w += (v['usdc_cxl_fill'] or 0.0) * v['usdc_fills']
            if v['pnl_tot'] > 0:
                cw += 1
            cc += 1
            max_s_dd = max(max_s_dd, v['max_dd'])
            tt += int(v.get('total_trips', 0))
            tw += int(v.get('win_trips', 0))

        p_pnls, p_dds = [], []
        for day, drows in sorted(by_day.items()):
            dvs = [r['variants'][arm] for r in drows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
            if not dvs:
                continue
            p_pnls.append(sum(v['pnl_tot'] for v in dvs))
            peq = np.sum(np.array([v['eq_utc_1m'] for v in dvs], dtype=np.float64), axis=0)
            p_dds.append(float(np.max(np.maximum.accumulate(peq) - peq)))
        pw = sum(1 for x in p_pnls if x > 0)
        max_p_dd = max(p_dds) if p_dds else 0.0
        bp = (tot / tvc * 1e4) if tvc > 0 else 0.0
        avg_cxl = cxl_w / max(fc, 1)
        tstr = f'{tw}/{tt} ({100.0 * tw / tt:.0f}%)' if tt > 0 else '—'
        summary['arms'][arm] = {
            'net': round(tot, 3), 'bp': round(bp, 3),
            'coin_win': f'{cw}/{cc}', 'port_win': f'{pw}/{len(p_pnls)}',
            'trip_win': tstr, 'fills': fc,
            'max_coin_dd': round(max_s_dd, 3), 'max_port_dd': round(max_p_dd, 3),
            'cxl_fill': round(avg_cxl, 1), 'fee': round(fee, 4),
        }
        lines.append(
            f'| `{arm}` | {tot:+.2f} | {bp:+.2f} | {cw}/{cc} | {pw}/{len(p_pnls)} | {tstr} | '
            f'{fc} | {max_s_dd:.2f} | **{max_p_dd:.2f}** | {avg_cxl:.1f} | {fee:.3f} |'
        )

    lines.append('\n## Per-Coin Breakdown (Sum Net PnL $ across 6 months)\n')
    lines.append('| Symbol | ' + ' | '.join(f'`{a}`' for a in arm_names) + ' |')
    lines.append('|---|' + '---:|' * len(arm_names))
    for sym, srows in sorted(by_sym.items()):
        cells = [sym]
        summary['by_symbol'][sym] = {}
        for arm in arm_names:
            vs = [r['variants'][arm] for r in srows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
            val = sum(v['pnl_tot'] for v in vs)
            dd = max((v['max_dd'] for v in vs), default=0.0)
            summary['by_symbol'][sym][arm] = {'net': round(val, 3), 'max_dd': round(dd, 3), 'n': len(vs)}
            cells.append(f'{val:+.2f} (dd {dd:.2f})')
        lines.append('| ' + ' | '.join(cells) + ' |')

    lines.append('\n## Per-Day 5-Coin Portfolio Breakdown (Net PnL $)\n')
    lines.append('| Day | ' + ' | '.join(f'`{a}`' for a in arm_names) + ' |')
    lines.append('|---|' + '---:|' * len(arm_names))
    for day, drows in sorted(by_day.items()):
        cells = [day]
        summary['by_day'][day] = {}
        for arm in arm_names:
            vs = [r['variants'][arm] for r in drows if arm in r.get('variants', {}) and r['variants'][arm].get('status') == 'ok']
            val = sum(v['pnl_tot'] for v in vs)
            summary['by_day'][day][arm] = round(val, 3)
            cells.append(f'{val:+.2f}')
        lines.append('| ' + ' | '.join(cells) + ' |')

    out_json.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\n'.join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--symbol')
    ap.add_argument('--day')
    ap.add_argument('--hours', type=float, default=24.0)
    ap.add_argument('--work', default='/tmp/bollinger_work')
    ap.add_argument('--out', required=True)
    ap.add_argument('--aggregate')
    args = ap.parse_args()
    if args.aggregate:
        aggregate_reports(args.aggregate, Path(args.out))
        return 0
    return run_symbol_day(args.symbol, args.day, args.hours, args.work, Path(args.out))


if __name__ == '__main__':
    raise SystemExit(main())
