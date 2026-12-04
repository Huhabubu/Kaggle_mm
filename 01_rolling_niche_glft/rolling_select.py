"""Strictly causal T-7..T-1 rolling coin selector using Binance public data.binance.vision archives.

No L2 data needed for coin selection:
- Uses 1m klines over [D-7, D-1] for daily USDC quote volume, volume surge, and 3-day max amplitude.
- Uses aggTrades over [D-3, D-1] for realized effective spread (eff_spread_bp) and 5-second maker markout.
- Strictly excludes target day D (zero lookahead); identical code runs live at 00:00 UTC daily.
"""
import argparse
import io
import json
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Paired active Binance USDC-M perpetuals: symbol -> (tick_c, lot_c, lot_u, onboard_date)
USDC_SPECS = {
    '1000BONKUSDC': (1e-06, 1.0, 1.0, '2024-05-02'),
    '1000PEPEUSDC': (1e-07, 1.0, 1.0, '2024-03-07'),
    '1000SHIBUSDC': (1e-06, 1.0, 1.0, '2024-03-28'),
    'AAVEUSDC': (0.01, 0.1, 0.1, '2025-06-16'),
    'ADAUSDC': (0.0001, 0.1, 1.0, '2025-03-06'),
    'ARBUSDC': (1e-05, 0.1, 0.1, '2024-04-18'),
    'AVAXUSDC': (0.001, 0.01, 1.0, '2024-03-20'),
    'BCHUSDC': (0.01, 0.001, 0.001, '2024-04-04'),
    'BIOUSDC': (1e-05, 1.0, 1.0, '2025-08-25'),
    'BNBUSDC': (0.01, 0.01, 0.01, '2024-01-03'),
    'BOMEUSDC': (1e-07, 1.0, 1.0, '2024-04-25'),
    'BTCUSDC': (0.1, 0.001, 0.001, '2024-01-03'),
    'CRVUSDC': (0.0001, 0.1, 0.1, '2024-07-04'),
    'DATAIPUSDC': (0.0001, 1.0, 1.0, '2026-07-03'),
    'DOGEUSDC': (1e-05, 1.0, 1.0, '2024-01-18'),
    'ENAUSDC': (1e-05, 1.0, 1.0, '2024-05-02'),
    'ETHFIUSDC': (0.0001, 0.1, 0.1, '2024-05-02'),
    'ETHUSDC': (0.01, 0.001, 0.001, '2024-01-03'),
    'FILUSDC': (0.0001, 0.1, 0.1, '2024-04-18'),
    'HBARUSDC': (1e-05, 1.0, 1.0, '2025-03-07'),
    'HYPEUSDC': (0.001, 0.01, 0.01, '2026-11-16'),
    'KAITOUSDC': (0.0001, 0.1, 0.1, '2025-03-05'),
    'LINKUSDC': (0.001, 0.01, 0.01, '2024-02-16'),
    'LTCUSDC': (0.01, 0.001, 0.001, '2024-04-11'),
    'NEARUSDC': (0.001, 1.0, 1.0, '2024-04-11'),
    'NEOUSDC': (0.001, 0.001, 0.01, '2024-04-18'),
    'ORDIUSDC': (0.001, 0.1, 0.1, '2024-02-22'),
    'PENGUUSDC': (1e-06, 1.0, 1.0, '2025-07-23'),
    'PNUTUSDC': (1e-05, 1.0, 1.0, '2025-03-07'),
    'SOLUSDC': (0.01, 0.01, 0.01, '2024-01-03'),
    'SUIUSDC': (0.0001, 0.1, 0.1, '2024-02-08'),
    'TIAUSDC': (0.0001, 1.0, 1.0, '2024-04-25'),
    'TRUMPUSDC': (0.001, 0.01, 0.01, '2025-03-06'),
    'TRXUSDC': (1e-05, 1.0, 1.0, '2026-11-16'),
    'UNIUSDC': (0.001, 1.0, 1.0, '2025-06-16'),
    'WIFUSDC': (0.0001, 0.1, 0.1, '2024-04-04'),
    'WLDUSDC': (0.0001, 0.1, 1.0, '2024-03-14'),
    'WLFIUSDC': (1e-05, 1.0, 1.0, '2025-09-08'),
    'XRPUSDC': (0.0001, 0.1, 0.1, '2024-01-03'),
    'ZECUSDC': (0.01, 0.001, 0.001, '2025-11-19'),
}

SKIP_MAJORS = {'BTCUSDC', 'ETHUSDC', 'SOLUSDC', 'XRPUSDC', 'BNBUSDC'}

# Frozen selection thresholds (set strictly BEFORE Walk-Forward L2 execution)
VOL_MIN_USDC = 150_000.0
VOL_MAX_USDC = 3_500_000.0
MAX_VOL_SURGE = 2.5
MAX_AMP_3D_PCT = 12.0
MIN_EFF_SPREAD_BP = 4.0
MIN_AGG_3D = 300


def prior_dates(target_day, n_days):
    """Return strictly prior UTC date strings [D-n_days, ..., D-1] (never includes D!)."""
    d0 = datetime.strptime(target_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    return [(d0 - timedelta(days=k)).strftime('%Y-%m-%d') for k in range(n_days, 0, -1)]


def _download_zip_csv(url, tries=3):
    for attempt in range(tries):
        try:
            raw = urllib.request.urlopen(url, timeout=15).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                fn = zf.namelist()[0]
                return zf.read(fn)
        except urllib.error.HTTPError as he:
            if he.code == 404:
                return None
            if attempt == tries - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            if attempt == tries - 1:
                return None
            time.sleep(1.5 * (attempt + 1))
    return None


def _parse_kline_day(raw_bytes):
    if not raw_bytes:
        return None
    first = raw_bytes[:32].decode('ascii', errors='ignore')
    hdr = 0 if first and first[0].isalpha() else None
    df = pd.read_csv(io.BytesIO(raw_bytes), header=hdr, usecols=[1, 2, 3, 4, 7, 8])
    if df.empty:
        return None
    o = float(df.iloc[0, 0])
    h = float(df.iloc[:, 1].max())
    l = float(df.iloc[:, 2].min())
    c = float(df.iloc[-1, 3])
    qv = float(df.iloc[:, 4].sum())
    nt = int(df.iloc[:, 5].sum())
    if o <= 0 or c <= 0:
        return None
    amp_pct = (h - l) / o * 100.0
    return {'open': o, 'close': c, 'quote_vol': qv, 'n_trades': nt, 'amp_pct': amp_pct}


def compute_agg_metrics(ts_ms, px, qty, is_buyer_maker):
    """Compute realized effective spread & 5-second maker markout strictly from aggTrades.

    - is_buyer_maker == True  -> taker SOLD into maker's BID -> maker bought (+1) at px.
    - is_buyer_maker == False -> taker BOUGHT maker's ASK   -> maker sold  (-1) at px.
    """
    n = len(ts_ms)
    if n < 20:
        return None

    # 1. Realized effective bid-ask spread from opposite-side consecutive trades <= 10s apart
    opp = is_buyer_maker[1:] != is_buyer_maker[:-1]
    dt = ts_ms[1:] - ts_ms[:-1]
    ok = opp & (dt >= 0) & (dt <= 10_000)
    if np.sum(ok) >= 10:
        p0 = px[:-1][ok]
        p1 = px[1:][ok]
        m0 = is_buyer_maker[:-1][ok]
        # ask_px is where is_buyer_maker == False; bid_px is where is_buyer_maker == True
        ask_px = np.where(m0, p1, p0)
        bid_px = np.where(m0, p0, p1)
        mid = 0.5 * (ask_px + bid_px)
        spr_bp = (ask_px - bid_px) / np.maximum(mid, 1e-12) * 1e4
        pos_spr = spr_bp[spr_bp > 0.0]
        eff_spread_bp = float(np.median(pos_spr)) if len(pos_spr) >= 5 else float(np.median(np.abs(spr_bp)))
    else:
        eff_spread_bp = 0.0

    # 2. Volume-weighted 5-second Maker Markout (using last trade price at/before t + 5000ms)
    horizon_ms = 5_000
    t_end = ts_ms[-1] - horizon_ms
    valid_m = ts_ms <= t_end
    if np.sum(valid_m) < 10:
        return None
    idx_f = np.searchsorted(ts_ms, ts_ms[valid_m] + horizon_ms, side='right') - 1
    idx_f = np.clip(idx_f, 0, n - 1)
    p_now = px[valid_m]
    p_fut = px[idx_f]
    sign = np.where(is_buyer_maker[valid_m], 1.0, -1.0)
    notional = p_now * qty[valid_m]
    mk_bp = sign * (p_fut - p_now) / np.maximum(p_now, 1e-12) * 1e4
    # Winsorize extreme outliers (+/- 100 bp) to prevent 1 fat-finger dominating 3-day score
    mk_bp = np.clip(mk_bp, -100.0, 100.0)
    w_sum = float(np.sum(notional))
    maker_mk_5s_bp = float(np.sum(mk_bp * notional) / w_sum) if w_sum > 0 else 0.0

    return {
        'n_agg': int(n),
        'eff_spread_bp': round(eff_spread_bp, 3),
        'maker_mk_5s_bp': round(maker_mk_5s_bp, 3),
    }


def _fetch_agg_3d(symbol, days_3):
    ts_list, px_list, qty_list, ibm_list = [], [], [], []
    for d in days_3:
        url = f'https://data.binance.vision/data/futures/um/daily/aggTrades/{symbol}/{symbol}-aggTrades-{d}.zip'
        raw = _download_zip_csv(url)
        if not raw:
            continue
        first = raw[:32].decode('ascii', errors='ignore')
        hdr = 0 if first and first[0].isalpha() else None
        df = pd.read_csv(io.BytesIO(raw), header=hdr, usecols=[1, 2, 5, 6])
        if df.empty:
            continue
        px_list.append(df.iloc[:, 0].to_numpy(np.float64))
        qty_list.append(df.iloc[:, 1].to_numpy(np.float64))
        ts_list.append(df.iloc[:, 2].to_numpy(np.int64))
        ibm = df.iloc[:, 3].astype(str).str.lower().isin(['true', '1']).to_numpy(np.bool_)
        ibm_list.append(ibm)
    if not ts_list:
        return None
    ts = np.concatenate(ts_list)
    px = np.concatenate(px_list)
    qty = np.concatenate(qty_list)
    ibm = np.concatenate(ibm_list)
    order = np.argsort(ts, kind='mergesort')
    return compute_agg_metrics(ts[order], px[order], qty[order], ibm[order])


def screen_month(target_day, top_k=5):
    """Run strictly causal T-7..T-1 screening for target_day."""
    d_target = datetime.strptime(target_day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    cutoff_onboard = (d_target - timedelta(days=14)).strftime('%Y-%m-%d')
    days_7 = prior_dates(target_day, 7)
    days_3 = days_7[-3:]

    cands = [
        sym for sym, (_, _, _, ob) in sorted(USDC_SPECS.items())
        if sym not in SKIP_MAJORS and ob <= cutoff_onboard
    ]

    # Stage 1A: 7-day 1m klines (parallel)
    def eval_klines(sym):
        res = []
        for d in days_7:
            url = f'https://data.binance.vision/data/futures/um/daily/klines/{sym}/1m/{sym}-1m-{d}.zip'
            info = _parse_kline_day(_download_zip_csv(url))
            if info:
                res.append(info)
        if len(res) < 5:
            return None
        vols = [r['quote_vol'] for r in res]
        vol_med = float(np.median(vols))
        prev_med = float(np.median(vols[:-1])) if len(vols) > 1 else vol_med
        vol_surge = vols[-1] / max(prev_med, 1.0)
        amp_3d_max = float(max(r['amp_pct'] for r in res[-3:]))
        tr_med = float(np.median([r['n_trades'] for r in res]))
        close_t1 = res[-1]['close']
        tick_c = USDC_SPECS[sym][0]
        tick_bp = tick_c / close_t1 * 1e4
        return {
            'symbol': sym, 'vol_7d_med': round(vol_med, 0),
            'vol_surge': round(vol_surge, 2), 'amp_3d_max': round(amp_3d_max, 2),
            'trades_7d_med': round(tr_med, 0), 'tick_bp': round(tick_bp, 3),
        }

    stage1 = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for row in ex.map(eval_klines, cands):
            if row is not None:
                stage1.append(row)

    survivors = [
        r for r in stage1
        if (VOL_MIN_USDC <= r['vol_7d_med'] <= VOL_MAX_USDC
            and r['vol_surge'] <= MAX_VOL_SURGE
            and r['amp_3d_max'] <= MAX_AMP_3D_PCT)
    ]
    # Fallback if unusually quiet/volatile market leaves < top_k survivors
    if len(survivors) < top_k:
        survivors = [r for r in stage1 if VOL_MIN_USDC <= r['vol_7d_med'] <= 6_000_000.0]

    # Stage 1B: 3-day aggTrades microstructure metrics (parallel)
    def eval_agg(r):
        m = _fetch_agg_3d(r['symbol'], days_3)
        if not m:
            return None
        out = dict(r)
        out.update(m)
        out['score'] = round(out['maker_mk_5s_bp'] + 0.25 * out['eff_spread_bp'], 3)
        return out

    scored = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for row in ex.map(eval_agg, survivors):
            if row is not None and row['n_agg'] >= MIN_AGG_3D:
                scored.append(row)

    strict_pass = [r for r in scored if r['eff_spread_bp'] >= MIN_EFF_SPREAD_BP]
    strict_pass.sort(key=lambda x: x['score'], reverse=True)
    if len(strict_pass) >= top_k:
        picked = strict_pass[:top_k]
        relaxed = False
    else:
        seen = {r['symbol'] for r in strict_pass}
        rest = sorted([r for r in scored if r['symbol'] not in seen], key=lambda x: x['score'], reverse=True)
        picked = (strict_pass + rest)[:top_k]
        relaxed = True

    for idx, r in enumerate(picked, 1):
        r['rank'] = idx
        r['target_day'] = target_day
        r['relaxed'] = relaxed

    return {
        'target_day': target_day,
        'window': f'{days_7[0]}..{days_7[-1]}',
        'n_candidates': len(cands),
        'n_stage1_pass': len(survivors),
        'n_strict_pass': len(strict_pass),
        'selected': picked,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--days', required=True, help='JSON list of target first-of-month days')
    ap.add_argument('--top-k', type=int, default=5)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pairs-out', help='Optional file to write JSON list of {symbol,day,rank} pairs')
    args = ap.parse_args()

    days = json.loads(args.days)
    results = []
    pairs = []
    for d in days:
        res = screen_month(d, top_k=args.top_k)
        results.append(res)
        sel_str = ', '.join(
            f"{r['symbol'][:-4]}(sc={r['score']:+.2f},mk={r['maker_mk_5s_bp']:+.2f},spr={r['eff_spread_bp']:.1f},vol=${r['vol_7d_med']/1e6:.2f}M)"
            for r in res['selected']
        )
        print(f"SELECT {d} (from {res['window']} | s1={res['n_stage1_pass']} strict={res['n_strict_pass']}): {sel_str}", flush=True)
        for r in res['selected']:
            pairs.append({'symbol': r['symbol'], 'day': d, 'rank': r['rank']})

    Path(args.out).write_text(json.dumps({'months': results, 'pairs': pairs}, indent=2), encoding='utf-8')
    if args.pairs_out:
        Path(args.pairs_out).write_text(json.dumps(pairs), encoding='utf-8')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
