"""Stage 1 (L2 Calibration) + Stage 2 (Continuous 30-Day Non-Stop aggTrades Backtest) Runner."""
import argparse
import io
import json
import math
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_DIR / 'portfolio_mm'))

from continuous_agg_engine import CONT_DIAG_NAMES, run_continuous_agg_replay
from rolling_select import USDC_SPECS

TARGET_ORDER_USDC = 10.0
MAX_UNITS = 5.0

ARMS = (
    ('bb_b_raw',            1),
    ('bb_b_passive_unload', 2),
    ('bb_b_soft_unload',    3),
    ('r2_ou_glft',          4),
)

# Exact archived 20-level L2 strict_partial reference values (from bollinger_mm/results/latest_summary.json)
CALIB_DAYS = (
    ('ETHFIUSDC', '2026-02-01', +1.66, 1.50),
    ('ETHFIUSDC', '2026-08-01', -1.74, 2.76),
    ('ETHFIUSDC', '2026-09-01', +2.89, 1.20),
    ('ENAUSDC',   '2026-01-01', -3.67, 4.22),
    ('ENAUSDC',   '2026-02-01', +3.39, 1.10),
    ('ENAUSDC',   '2026-09-01', -0.98, 2.20),
)


def _fetch_zip_csv(url, usecols=None):
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    df = pd.read_csv(f, header=None, usecols=usecols)
            if len(df) > 0 and not str(df.iloc[0, 0]).replace('-', '').isdigit():
                df = df.iloc[1:].reset_index(drop=True)
            return df
        except Exception:
            if attempt == 2:
                return None
            time.sleep(1.5 * (attempt + 1))


def fetch_seed_1m_klines(usdt_sym, prev_day, start_ms):
    url = f'https://data.binance.vision/data/futures/um/daily/klines/{usdt_sym}/1m/{usdt_sym}-1m-{prev_day}.zip'
    df = _fetch_zip_csv(url, usecols=[0, 2, 3, 4, 6])
    if df is None or len(df) == 0:
        z = np.zeros(0, np.float64)
        return z, z, z
    ct = df.iloc[:, 4].astype(np.int64).to_numpy()
    hi = df.iloc[:, 1].astype(np.float64).to_numpy()
    lo = df.iloc[:, 2].astype(np.float64).to_numpy()
    cl = df.iloc[:, 3].astype(np.float64).to_numpy()
    ok = (ct < start_ms) & np.isfinite(cl) & (cl > 0)
    hi, lo, cl = hi[ok], lo[ok], cl[ok]
    if len(cl) > 720:
        hi, lo, cl = hi[-720:], lo[-720:], cl[-720:]
    return cl.astype(np.float64), hi.astype(np.float64), lo.astype(np.float64)


def fetch_agg_day(sym, day):
    # Columns: 0=agg_id, 1=price, 2=qty, 3=first_id, 4=last_id, 5=transact_time, 6=is_buyer_maker
    url = f'https://data.binance.vision/data/futures/um/daily/aggTrades/{sym}/{sym}-aggTrades-{day}.zip'
    df = _fetch_zip_csv(url, usecols=[1, 5, 6])
    if df is None or len(df) == 0:
        return None
    px = df.iloc[:, 0].astype(np.float64).to_numpy()
    ts = df.iloc[:, 1].astype(np.int64).to_numpy()
    raw_ibm = df.iloc[:, 2].astype(str).str.lower().to_numpy()
    ibm = (raw_ibm == 'true').astype(np.int8)
    ok = np.isfinite(px) & (px > 0)
    return ts[ok], px[ok], ibm[ok]


def fetch_monthly_funding(sym, start_day, end_day):
    """Fetch real monthly fundingRate CSV from data.binance.vision (works on US GitHub runners!)."""
    d0 = datetime.strptime(start_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    d1 = datetime.strptime(end_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    months = sorted({(d0 + timedelta(days=k)).strftime('%Y-%m') for k in range((d1 - d0).days + 1)})
    start_ms = int(d0.timestamp()) * 1000
    end_ms = int((d1 + timedelta(days=1)).timestamp()) * 1000
    rates = {}
    for ym in months:
        url = f'https://data.binance.vision/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip'
        df = _fetch_zip_csv(url, usecols=[0, 2])
        if df is None or len(df) == 0:
            continue
        ts_arr = df.iloc[:, 0].astype(np.int64).to_numpy()
        rt_arr = df.iloc[:, 1].astype(np.float64).to_numpy()
        for t, r in zip(ts_arr, rt_arr):
            if start_ms <= t <= end_ms and math.isfinite(r):
                hr = int(round((t - start_ms) / 3_600_000))
                rates[hr] = float(r)
    return rates


def load_merged_stream(symbol, days):
    usdt_sym = symbol[:-4] + 'USDT'
    jobs = [(symbol, d, 0) for d in days] + [(usdt_sym, d, 1) for d in days]
    ts_list, as_list, px_list, ibm_list = [], [], [], []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [(sym, d, aid, ex.submit(fetch_agg_day, sym, d)) for sym, d, aid in jobs]
        for sym, d, aid, fut in futs:
            res = fut.result()
            if res is None:
                print(f'WARN: missing aggTrades {sym} {d}', flush=True)
                continue
            ts, px, ibm = res
            ts_list.append(ts)
            as_list.append(np.full(len(ts), aid, np.int8))
            px_list.append(px)
            ibm_list.append(ibm)
    if not ts_list:
        raise RuntimeError(f'no aggTrades loaded for {symbol}')
    ts_all = np.concatenate(ts_list)
    as_all = np.concatenate(as_list)
    px_all = np.concatenate(px_list)
    ibm_all = np.concatenate(ibm_list)
    order = np.argsort(ts_all, kind='mergesort')
    return ts_all[order], as_all[order], px_all[order], ibm_all[order]


def compute_order_qty(init_mid, lot_c):
    raw = TARGET_ORDER_USDC / max(init_mid, 1e-12)
    steps = max(1, int(round(raw / lot_c)))
    qty = steps * lot_c
    if qty * init_mid < 6.0:
        steps = max(1, int(math.ceil(6.0 / (init_mid * lot_c))))
        qty = steps * lot_c
    return float(f'{qty:.12g}')


def run_continuous_symbol(symbol, start_day, end_day, out_path):
    t0 = time.time()
    tick_c, lot_c, _lu, _ob = USDC_SPECS[symbol]
    usdt_sym = symbol[:-4] + 'USDT'
    d0 = datetime.strptime(start_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    d1 = datetime.strptime(end_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    n_days = (d1 - d0).days + 1
    days = [(d0 + timedelta(days=k)).strftime('%Y-%m-%d') for k in range(n_days)]
    prev_day = (d0 - timedelta(days=1)).strftime('%Y-%m-%d')
    start_ms = int(d0.timestamp()) * 1000
    n_hours = n_days * 24

    seed_cl, seed_hi, seed_lo = fetch_seed_1m_klines(usdt_sym, prev_day, start_ms)
    ts_all, as_all, px_all, ibm_all = load_merged_stream(symbol, days)
    c_mask = (as_all == 0)
    c_px = px_all[c_mask]
    c_ts = ts_all[c_mask]
    init_m = float(np.median(c_px[c_ts <= start_ms + 60_000])) if np.any(c_ts <= start_ms + 60_000) else float(c_px[0])
    order_qty = compute_order_qty(init_m, lot_c)
    period_ret = float((c_px[-1] - c_px[0]) / c_px[0] * 100.0)
    period_amp = float((c_px.max() - c_px.min()) / init_m * 100.0)
    rates = fetch_monthly_funding(symbol, start_day, end_day)

    print(f'{symbol} {start_day}..{end_day} ({n_days}d): events={len(ts_all):,} (USDC={int(np.sum(c_mask)):,}) '
          f'seed={len(seed_cl)} fund_pts={len(rates)} ret={period_ret:+.1f}% amp={period_amp:.1f}%', flush=True)

    rep = {
        'status': 'complete', 'task': 'continuous_agg_v1',
        'symbol': symbol, 'start_day': start_day, 'end_day': end_day, 'n_days': n_days,
        'spec': {
            'tick_c': tick_c, 'lot_c': lot_c, 'order_qty': order_qty,
            'init_mid': round(init_m, 8), 'period_ret_pct': round(period_ret, 2),
            'period_amp_pct': round(period_amp, 2), 'events': int(len(ts_all)),
            'funding_points': len(rates),
        },
        'variants': {},
    }

    for name, mode in ARMS:
        t1 = time.time()
        h_snaps = np.full((n_hours + 1, 3), np.nan, np.float64)
        h_eq = np.full(n_hours + 1, np.nan, np.float64)
        diag = np.zeros(len(CONT_DIAG_NAMES), np.int64)
        end_eq, max_dd, turn_c, fills_c, max_abs_c, end_pos = run_continuous_agg_replay(
            ts_all, as_all, px_all, ibm_all,
            start_ms, n_hours, tick_c, lot_c, order_qty, MAX_UNITS,
            seed_cl, seed_hi, seed_lo, mode, 1.75, 8.0,
            h_snaps, h_eq, diag,
        )
        # Apply cumulative real funding along the continuous hourly equity curve!
        cum_fund = np.zeros(n_hours + 1, np.float64)
        run_f = 0.0
        for hr in range(n_hours + 1):
            if hr in rates and math.isfinite(h_snaps[hr, 0]) and math.isfinite(h_snaps[hr, 1]):
                run_f += -h_snaps[hr, 0] * h_snaps[hr, 1] * rates[hr]
            cum_fund[hr] = run_f
        h_eq_clean = np.nan_to_num(h_eq, nan=0.0) + cum_fund
        true_dd = float(np.max(np.maximum.accumulate(h_eq_clean) - h_eq_clean))
        net_tot = float(end_eq + run_f)
        bp = (net_tot / turn_c * 1e4) if turn_c > 0 else 0.0
        day_pnls = [float(h_eq_clean[(d + 1) * 24] - h_eq_clean[d * 24]) for d in range(n_days)]
        win_days = sum(1 for x in day_pnls if x > 0)
        dmap = dict(zip(CONT_DIAG_NAMES, (int(v) for v in diag)))
        rep['variants'][name] = {
            'trade_pnl': round(float(end_eq), 3),
            'funding_pnl': round(float(run_f), 4),
            'net_pnl': round(net_tot, 3),
            'bp': round(bp, 3),
            'max_dd': round(max(float(max_dd), true_dd), 3),
            'fills': int(fills_c),
            'turn': round(float(turn_c), 2),
            'win_days': win_days, 'n_days': n_days,
            'max_pos_u': round(float(max_abs_c) / order_qty, 2),
            'end_pos_u': round(float(end_pos) / order_qty, 2),
            'cxl_fill': round(dmap['cancels'] / max(fills_c, 1), 1),
            'diag': dmap,
            'hour_eq_net': [round(float(x), 4) for x in h_eq_clean],
            'day_pnls': [round(x, 3) for x in day_pnls],
            'runtime_s': round(time.time() - t1, 2),
        }
        print(
            f'  {name:20s} | net={net_tot:+6.2f} (fd={run_f:+.3f}) bp={bp:+5.2f} '
            f'days={win_days:2d}/{n_days} trips={dmap["win_trips"]}/{dmap["total_trips"]} '
            f'fc={fills_c:5d} dd={max(max_dd, true_dd):5.2f} stuckMax={dmap["max_stuck_streak_h"]:3d}h '
            f'endP={end_pos/order_qty:+4.1f}u {time.time()-t1:.2f}s',
            flush=True,
        )

    rep['elapsed_s'] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding='utf-8')
    return 0


def run_calibration(out_path):
    """Compare aggTrades strict trade-through directly against archived 20-level L2 strict_partial."""
    results = []
    lines = [
        '# Stage 1: Same-Day Accuracy Calibration (`aggTrades` Strict Trade-Through vs 20-Level L2 `strict_partial`)\n',
        'Arm: `bb_b_raw` (`$10/order`, `max_units=5`, `0%` Maker).\n',
        '| Symbol | Day | L2 `strict_partial` Net ($) | `aggTrades` Strict-Through Net ($) | Diff ($) | `agg` Fills | `agg` MaxDD ($) |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    l2_sum = agg_sum = 0.0
    for sym, day, l2_net, _ in CALIB_DAYS:
        tick_c, lot_c, _, _ = USDC_SPECS[sym]
        usdt_sym = sym[:-4] + 'USDT'
        d0 = datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        prev_day = (d0 - timedelta(days=1)).strftime('%Y-%m-%d')
        start_ms = int(d0.timestamp()) * 1000
        seed_cl, seed_hi, seed_lo = fetch_seed_1m_klines(usdt_sym, prev_day, start_ms)
        ts_all, as_all, px_all, ibm_all = load_merged_stream(sym, [day])
        c_mask = (as_all == 0)
        c_px, c_ts = px_all[c_mask], ts_all[c_mask]
        init_m = float(np.median(c_px[c_ts <= start_ms + 60_000])) if np.any(c_ts <= start_ms + 60_000) else float(c_px[0])
        order_qty = compute_order_qty(init_m, lot_c)
        h_snaps = np.full((25, 3), np.nan, np.float64)
        h_eq = np.full(25, np.nan, np.float64)
        diag = np.zeros(len(CONT_DIAG_NAMES), np.int64)
        end_eq, max_dd, turn_c, fills_c, _, end_pos = run_continuous_agg_replay(
            ts_all, as_all, px_all, ibm_all,
            start_ms, 24, tick_c, lot_c, order_qty, MAX_UNITS,
            seed_cl, seed_hi, seed_lo, 1, 1.75, 8.0, h_snaps, h_eq, diag,
        )
        rates = fetch_monthly_funding(sym, day, day)
        f_tot = sum(-h_snaps[h, 0] * h_snaps[h, 1] * rt for h, rt in rates.items() if h <= 24 and math.isfinite(h_snaps[h, 0]))
        agg_net = float(end_eq + f_tot)
        l2_sum += l2_net
        agg_sum += agg_net
        results.append({
            'symbol': sym, 'day': day, 'l2_strict_net': l2_net,
            'agg_net': round(agg_net, 3), 'diff': round(agg_net - l2_net, 3),
            'agg_fills': int(fills_c), 'agg_dd': round(float(max_dd), 3),
        })
        lines.append(f'| {sym} | {day} | {l2_net:+.2f} | {agg_net:+.2f} | {agg_net - l2_net:+.2f} | {fills_c} | {max_dd:.2f} |')
    lines.append(f'| **6-Day Sum** | — | **{l2_sum:+.2f}** | **{agg_sum:+.2f}** | **{agg_sum - l2_sum:+.2f}** | — | — |')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({'task': 'calib_v1', 'rows': results, 'l2_sum': round(l2_sum, 3), 'agg_sum': round(agg_sum, 3), 'md': '\n'.join(lines)}, indent=2), encoding='utf-8')
    print('\n'.join(lines))
    return 0


def aggregate_all(root_dir, out_json, out_md):
    calib_md = ''
    calib_obj = None
    rows = []
    for p in sorted(Path(root_dir).rglob('*.json')):
        d = json.loads(p.read_text(encoding='utf-8'))
        if d.get('task') == 'calib_v1':
            calib_obj = d
            calib_md = d.get('md', '')
        elif d.get('task') == 'continuous_agg_v1' and d.get('status') == 'complete':
            rows.append(d)
    rows.sort(key=lambda r: r['symbol'])

    arm_names = [a[0] for a in ARMS]
    summary = {'count': len(rows), 'calibration': calib_obj, 'arms': {}, 'by_symbol': {}}
    lines = []
    if calib_md:
        lines.append(calib_md)
        lines.append('\n---\n')

    if rows:
        sd, ed, nd = rows[0]['start_day'], rows[0]['end_day'], rows[0]['n_days']
        lines.append(f'# Stage 2: Continuous {nd}-Day Uninterrupted Multi-Coin Backtest ({sd} to {ed}, {len(rows)} Coins, ZERO Overnight Inventory Reset)\n')
        lines.append('- Specs: `$10/order`, `max_units=5` (`$50`/coin, `$250` total 5-coin cap), `0%` USDC Maker fee, `1ms` latency, strict trade-through fills, real Binance funding rates included.\n')
        lines.append('| Arm | Trade PnL | Funding | **30d Net PnL ($)** | Net bp | Coin Win | Trip Win | Fills | Max Coin DD | **5-Coin Cont. Port DD** | Max Stuck >=4.5u | cxl/fill |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
        for arm in arm_names:
            tr = sum(r['variants'][arm]['trade_pnl'] for r in rows)
            fd = sum(r['variants'][arm]['funding_pnl'] for r in rows)
            net = sum(r['variants'][arm]['net_pnl'] for r in rows)
            tv = sum(r['variants'][arm]['turn'] for r in rows)
            fc = sum(r['variants'][arm]['fills'] for r in rows)
            cw = sum(1 for r in rows if r['variants'][arm]['net_pnl'] > 0)
            tt = sum(r['variants'][arm]['diag']['total_trips'] for r in rows)
            tw = sum(r['variants'][arm]['diag']['win_trips'] for r in rows)
            max_s_dd = max(r['variants'][arm]['max_dd'] for r in rows)
            max_stuck = max(r['variants'][arm]['diag']['max_stuck_streak_h'] for r in rows)
            tot_stuck = sum(r['variants'][arm]['diag']['stuck_hours_ge45'] for r in rows)
            cxl_w = sum(r['variants'][arm]['cxl_fill'] * r['variants'][arm]['fills'] for r in rows)
            peq = np.sum(np.array([r['variants'][arm]['hour_eq_net'] for r in rows], dtype=np.float64), axis=0)
            port_dd = float(np.max(np.maximum.accumulate(peq) - peq))
            bp = (net / tv * 1e4) if tv > 0 else 0.0
            tstr = f'{tw}/{tt} ({100.0 * tw / tt:.0f}%)' if tt > 0 else '—'
            summary['arms'][arm] = {
                'trade_pnl': round(tr, 3), 'funding_pnl': round(fd, 4), 'net_pnl': round(net, 3),
                'bp': round(bp, 3), 'coin_win': f'{cw}/{len(rows)}', 'trip_win': tstr,
                'fills': fc, 'max_coin_dd': round(max_s_dd, 3), 'max_port_dd': round(port_dd, 3),
                'max_stuck_h': max_stuck, 'total_stuck_h': tot_stuck,
                'cxl_fill': round(cxl_w / max(fc, 1), 1),
            }
            lines.append(
                f'| `{arm}` | {tr:+.2f} | {fd:+.3f} | **{net:+.2f}** | {bp:+.2f} | {cw}/{len(rows)} | {tstr} | '
                f'{fc} | {max_s_dd:.2f} | **{port_dd:.2f}** | {max_stuck}h ({tot_stuck}h tot) | {cxl_w/max(fc,1):.1f} |'
            )

        lines.append('\n## Per-Coin 30-Day Continuous Breakdown (Net PnL $ / Continuous MaxDD $ / Max Stuck Hours)\n')
        lines.append('| Symbol | 30d Ret% | 30d Amp% | `bb_b_raw` | `bb_b_passive_unload` | `bb_b_soft_unload` | `r2_ou_glft` |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for r in rows:
            sp = r['spec']
            sym = r['symbol']
            summary['by_symbol'][sym] = {'ret_pct': sp['period_ret_pct'], 'amp_pct': sp['period_amp_pct'], 'arms': {}}
            cells = [f'**{sym}**', f"{sp['period_ret_pct']:+.1f}%", f"{sp['period_amp_pct']:.1f}%"]
            for arm in arm_names:
                v = r['variants'][arm]
                summary['by_symbol'][sym]['arms'][arm] = {
                    'net': v['net_pnl'], 'dd': v['max_dd'], 'fills': v['fills'],
                    'win_days': v['win_days'], 'max_stuck_h': v['diag']['max_stuck_streak_h'],
                    'end_pos_u': v['end_pos_u'],
                }
                cells.append(f"{v['net_pnl']:+.2f} (dd {v['max_dd']:.2f}, {v['diag']['max_stuck_streak_h']}h)")
            lines.append('| ' + ' | '.join(cells) + ' |')

    md_text = '\n'.join(lines) + '\n'
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    Path(out_md).write_text(md_text, encoding='utf-8')
    print(md_text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--symbol')
    ap.add_argument('--start-day', default='2026-11-01')
    ap.add_argument('--end-day', default='2026-11-30')
    ap.add_argument('--out', required=True)
    ap.add_argument('--out-md')
    ap.add_argument('--aggregate')
    args = ap.parse_args()
    if args.calibrate:
        return run_calibration(Path(args.out))
    if args.aggregate:
        aggregate_all(args.aggregate, args.out, args.out_md or str(Path(args.out).with_suffix('.md')))
        return 0
    return run_continuous_symbol(args.symbol, args.start_day, args.end_day, Path(args.out))


if __name__ == '__main__':
    raise SystemExit(main())
