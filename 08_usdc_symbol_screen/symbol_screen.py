#!/usr/bin/env python3
'''Stage D symbol screen: Binance USDC-M perpetuals on one Tardis free day.

Per symbol, streamed from Tardis (raw .csv.gz only in --work and deleted after use):
- tick size in bp, spread in ticks, how often the mid does not move at all over 10 ms .. 5 s
  and how far it moves when it does (a predictor of no move is worthless to a maker);
- maker markout of every public trade (the passively filled side), all prints and prints at the
  pre-trade touch only: half spread captured minus adverse move, horizons <= 5 s;
- book imbalance / microprice signal measured after an action delay (0/10/50/100 ms) over
  100 ms and 1 s, fixed bins, nothing fitted.
Only a small JSON report is written.
'''
import argparse
import json
import re
import shutil
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = 'https://datasets.tardis.dev/v1'
API_URL = 'https://api.tardis.dev/v1/exchanges/'
EXCHANGE = 'binance-futures'
NS = 1_000_000_000
STEP_NS = 10_000_000
DAY_STEPS = 86_400 * NS // STEP_NS
HORIZONS = (('10ms', 1), ('100ms', 10), ('1s', 100), ('5s', 500))
MARKOUTS = (('pre', None), ('100ms', 10), ('1s', 100), ('5s', 500))
DELAYS = (('0ms', 0), ('10ms', 1), ('50ms', 5), ('100ms', 10))
PRED_H = (('100ms', 10), ('1s', 100))
I_EDGES = np.linspace(0.0, 1.0, 11)
MOVE_EPS = 0.25
CHUNK = 2_000_000
BOOK_COLS = ('bid_price', 'ask_price', 'bid_amount', 'ask_amount')
FALLBACK = ('BTCUSDC', 'ETHUSDC', 'SOLUSDC', 'XRPUSDC', 'DOGEUSDC', 'BNBUSDC', 'ADAUSDC', 'LINKUSDC',
            'SUIUSDC', '1000PEPEUSDC', 'WIFUSDC', 'AVAXUSDC', 'LTCUSDC', 'ENAUSDC')
COLS = (('symbol', 'symbol'), ('tick_bp', 'tick bp'), ('spread_ticks', 'spread ticks'),
        ('frac_1tick', '1-tick frac'), ('p_nomove_100ms', 'P(no move) 100ms'), ('p_nomove_1s', 'P(no move) 1s'),
        ('abs_move_1s_bp', 'mean abs move 1s bp'), ('notional_musdc', 'notional M USDC'),
        ('mk_pre_bp', 'touch mk pre bp'), ('mk_100ms_bp', 'touch mk 100ms bp'), ('mk_1s_bp', 'touch mk 1s bp'),
        ('mk_5s_bp', 'touch mk 5s bp'), ('mk_1s_all_bp', 'all mk 1s bp'), ('imb_hit', 'imb hit d10ms h100ms'),
        ('imb_top_bot_ticks', 'imb top-bottom ticks'))


def _iso(x):
    return datetime.fromisoformat(str(x).replace('Z', '+00:00'))


def list_symbols(day, opener=urllib.request.urlopen):
    d0 = datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    req = urllib.request.Request(API_URL + EXCHANGE, headers={'User-Agent': 'kaggle-mm-screen'})
    with opener(req, timeout=60) as resp:
        info = json.load(resp)
    out = set()
    for s in info.get('availableSymbols', []):
        sid = str(s.get('id', '')).upper()
        if s.get('type') != 'perpetual' or not sid.endswith('USDC') or '_' in sid:
            continue
        if s.get('availableSince') and _iso(s['availableSince']) > d0:
            continue
        if s.get('availableTo') and _iso(s['availableTo']) < d0 + timedelta(days=1):
            continue
        out.add(sid)
    return sorted(out)


def download(kind, day, symbol, dest, tries=4):
    y, m, d = day.split('-')
    url = f'{BASE_URL}/{EXCHANGE}/{kind}/{y}/{m}/{d}/{symbol}.csv.gz'
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=300) as resp, open(dest, 'wb') as fh:
                shutil.copyfileobj(resp, fh, 1 << 20)
            return dest.stat().st_size
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(15 * (k + 1))


def infer_tick(prices):
    u = np.unique(prices[np.isfinite(prices) & (prices > 0)])
    if len(u) < 2:
        raise ValueError('cannot infer tick size')
    d = np.diff(u)
    d = d[d > u[-1] * 1e-12]
    return float(f'{float(d.min()):.4g}')


def _ffill(a):
    ok = np.isfinite(a)
    if not ok.any():
        return a
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(a)), 0))
    out = a[idx]
    out[:int(np.argmax(ok))] = np.nan
    return out


def load_book(path, day_ns, steps=DAY_STEPS):
    # Grid point j holds the last valid bookTicker row with local time <= j * STEP_NS.
    n = steps + 1
    arr = {c: np.full(n, np.nan) for c in BOOK_COLS}
    rows = bad = kept = 0
    prev = None
    sample = []
    for ch in pd.read_csv(path, usecols=['local_timestamp', *BOOK_COLS], chunksize=CHUNK):
        ts = ch['local_timestamp'].to_numpy(np.int64) * 1000 - day_ns
        v = {c: ch[c].to_numpy(np.float64) for c in BOOK_COLS}
        rows += len(ts)
        if not len(ts):
            continue
        if (prev is not None and ts[0] < prev) or np.any(np.diff(ts) < 0):
            raise ValueError('unsorted book_ticker local_timestamp')
        prev = ts[-1]
        ok = (np.isfinite(v['bid_price']) & np.isfinite(v['ask_price']) & (v['bid_price'] > 0)
              & (v['ask_price'] > v['bid_price']) & (v['bid_amount'] > 0) & (v['ask_amount'] > 0))
        bad += int((~ok).sum())
        if kept < 4_000_000:
            sample.append(np.r_[v['bid_price'][ok], v['ask_price'][ok]])
            kept += len(sample[-1])
        j = np.maximum(-(-ts // STEP_NS), 0)
        ok &= j < n
        j = j[ok]
        if not j.size:
            continue
        last = np.r_[j[1:] != j[:-1], True]
        for c in BOOK_COLS:
            arr[c][j[last]] = v[c][ok][last]
    if not kept:
        raise ValueError('no valid book_ticker rows')
    tick = infer_tick(np.concatenate(sample))
    for c in BOOK_COLS:
        arr[c] = _ffill(arr[c])
    return arr, tick, {'rows': rows, 'bad_rows': bad}


def book_stats(b, tick):
    bid, ask = b['bid_price'], b['ask_price']
    mid = 0.5 * (bid + ask)
    ok = np.isfinite(mid)
    if not ok.any():
        raise ValueError('empty book grid')
    med = float(np.median(mid[ok]))
    with np.errstate(invalid='ignore'):
        spr = np.rint((ask - bid) / tick)
    s = spr[ok]
    tick_bp = tick / med * 1e4
    out = {'tick': tick, 'mid_median': med, 'tick_bp': tick_bp, 'grid_valid_frac': float(ok.mean()),
           'spread_ticks_mean': float(s.mean()), 'spread_ticks_p90': float(np.percentile(s, 90)),
           'frac_spread_1tick': float((s <= 1).mean()), 'frac_spread_le2': float((s <= 2).mean()),
           'spread_bp_mean': float(np.mean((ask[ok] - bid[ok]) / mid[ok]) * 1e4)}
    m_t = mid / tick
    dm = np.diff(m_t)
    fin = np.isfinite(dm)
    out['mid_changes_per_s'] = float((np.abs(dm[fin]) > MOVE_EPS).sum() / max(fin.sum() * STEP_NS / NS, 1e-9))
    moves = {}
    for label, h in HORIZONS:
        if h >= len(m_t):
            continue
        d = m_t[h:] - m_t[:-h]
        s0 = spr[:-h]
        f = np.isfinite(d) & np.isfinite(s0)
        d, s0 = d[f], s0[f]
        a = np.abs(d)
        mv = a > MOVE_EPS
        moves[label] = {'p_no_move': float(1.0 - mv.mean()), 'mean_abs_ticks': float(a.mean()),
                        'mean_abs_bp': float(a.mean() * tick_bp), 'std_ticks': float(d.std()),
                        'mean_abs_ticks_given_move': float(a[mv].mean()) if mv.any() else None,
                        'p_move_ge_half_spread': float(((a >= 0.5 * s0 - 1e-9) & mv).mean())}
    out['moves'] = moves
    return out, mid, spr


def _hit(x, y, mv, sel):
    z = sel & mv & (np.abs(x - 0.5) > 1e-9)
    return float((np.sign(y[z]) == np.sign(x[z] - 0.5)).mean()) if z.any() else None


def imbalance_stats(b, mid, spr, tick, sub=10):
    # Signal read at grid t, acted on at t + delay; target = mid move from t + delay to t + delay + h (ticks).
    bq, aq = b['bid_amount'], b['ask_amount']
    with np.errstate(invalid='ignore', divide='ignore'):
        imb = bq / (bq + aq)
    m_t = mid / tick
    n = len(mid)
    half = n // 2
    res = {}
    for dl, lag in DELAYS:
        for hl, h in PRED_H:
            key = f'd{dl}_h{hl}'
            t = np.arange(0, max(n - lag - h, 0), sub)
            x, s = imb[t], spr[t]
            y = m_t[t + lag + h] - m_t[t + lag]
            f = np.isfinite(x) & np.isfinite(y) & np.isfinite(s)
            t, x, y, s = t[f], x[f], y[f], s[f]
            if not len(t):
                res[key] = None
                continue
            mp = (x - 0.5) * s
            mv = np.abs(y) > MOVE_EPS
            k = np.clip(np.digitize(x, I_EDGES[1:-1]), 0, len(I_EDGES) - 2)
            bins = []
            for i in range(len(I_EDGES) - 1):
                m = k == i
                bins.append({'n': int(m.sum()), 'mean_ticks': float(y[m].mean()) if m.any() else None,
                             'p_up': float((y[m] > MOVE_EPS).mean()) if m.any() else None,
                             'p_down': float((y[m] < -MOVE_EPS).mean()) if m.any() else None})
            mm = float(np.dot(mp, mp))
            yy = float(np.dot(y, y))
            beta = float(np.dot(mp, y) / mm) if mm > 0 else None
            corr = float(np.corrcoef(mp, y)[0, 1]) if np.std(mp) > 0 and np.std(y) > 0 else None
            r2 = 1.0 - float(np.sum((y - beta * mp) ** 2)) / yy if beta is not None and yy > 0 else None
            top, bot = bins[-1]['mean_ticks'], bins[0]['mean_ticks']
            everything = np.ones(len(t), bool)
            res[key] = {'n': int(len(t)), 'p_move': float(mv.mean()), 'mean_abs_ticks': float(np.abs(y).mean()),
                        'hit_rate_given_move': _hit(x, y, mv, everything),
                        'hit_first_half': _hit(x, y, mv, t < half), 'hit_second_half': _hit(x, y, mv, t >= half),
                        'beta_microprice': beta, 'corr': corr, 'r2_uncentered': r2,
                        'top_minus_bottom_ticks': (top - bot) if top is not None and bot is not None else None,
                        'bins': bins}
    return res


def load_trades(path, day_ns, n):
    parts, unknown = [], 0
    hi = (n - 1) * STEP_NS
    for ch in pd.read_csv(path, usecols=['local_timestamp', 'side', 'price', 'amount'], chunksize=CHUNK,
                          dtype={'side': str}):
        ts = ch['local_timestamp'].to_numpy(np.int64) * 1000 - day_ns
        side = ch['side'].to_numpy()
        sg = np.where(side == 'buy', 1, np.where(side == 'sell', -1, 0)).astype(np.int8)
        px = ch['price'].to_numpy(np.float64)
        q = ch['amount'].to_numpy(np.float64)
        unknown += int((sg == 0).sum())
        ok = (sg != 0) & np.isfinite(px) & (px > 0) & np.isfinite(q) & (q > 0) & (ts >= 0) & (ts < hi)
        parts.append((ts[ok], sg[ok], px[ok], q[ok]))
    if not parts:
        raise ValueError('no trades')
    ts, sg, px, q = (np.concatenate([p[i] for p in parts]) for i in range(4))
    order = np.argsort(ts, kind='stable')
    return ts[order], sg[order], px[order], q[order], {'unknown_side': unknown}


def _wmean(v, w):
    return float(np.sum(v * w) / np.sum(w))


def trade_stats(ts, sg, px, q, b, mid, tick):
    # Maker markout of the passive side: maker sign = -aggressor sign; pre = mid strictly before the print.
    n = len(mid)
    notional = px * q
    jpre = np.clip((ts - 1) // STEP_NS, 0, n - 1)
    jpost = np.clip(-(-ts // STEP_NS), 0, n - 1)
    maker = -sg.astype(np.float64)
    bid, ask = b['bid_price'][jpre], b['ask_price'][jpre]
    with np.errstate(invalid='ignore'):
        touch = np.where(sg < 0, np.abs(px - bid), np.abs(px - ask)) < 0.5 * tick
    ev = int(1 + np.count_nonzero((ts[1:] != ts[:-1]) | (sg[1:] != sg[:-1]))) if len(ts) else 0
    total = float(notional.sum())
    out = {'trades': int(len(ts)), 'aggr_events': ev, 'notional_usdc': total,
           'notional_usdc_per_hour': total / 24.0, 'mean_event_notional_usdc': total / ev if ev else None,
           'touch_frac_notional': float(notional[touch].sum() / total) if total > 0 else None}
    mk = {}
    for label, h in MARKOUTS:
        idx = jpre if h is None else np.minimum(jpost + h, n - 1)
        m = mid[idx]
        row = {}
        for name, sel in (('all', np.ones(len(ts), bool)), ('touch', touch)):
            f = sel & np.isfinite(m)
            if not f.any():
                row[name] = None
                continue
            v = maker[f] * (m[f] - px[f])
            row[name] = {'n': int(f.sum()), 'bp': _wmean(v / px[f] * 1e4, notional[f]),
                         'ticks': _wmean(v / tick, notional[f])}
        mk[label] = row
    out['maker_markout'] = mk
    m1 = mid[np.minimum(jpost + 100, n - 1)]
    blk = np.clip(ts // (6 * 3600 * NS), 0, 3)
    by6 = []
    for i in range(4):
        f = (blk == i) & touch & np.isfinite(m1)
        by6.append(_wmean(maker[f] * (m1[f] - px[f]) / px[f] * 1e4, notional[f]) if f.any() else None)
    out['touch_1s_bp_by_6h'] = by6
    return out


def screen_symbol(symbol, day, work):
    rep = {'status': 'started', 'symbol': symbol, 'day': day, 'exchange': EXCHANGE, 'step_ns': STEP_NS,
           'delays': [d for d, _ in DELAYS],
           'note': 'as-of grid on Tardis local_timestamp; markout is for the passive side of public trades'}
    t0 = time.time()
    work.mkdir(parents=True, exist_ok=True)
    bpath = work / f'{symbol}_book_ticker.csv.gz'
    tpath = work / f'{symbol}_trades.csv.gz'
    try:
        if not re.fullmatch('[A-Z0-9]+', symbol or ''):
            raise ValueError('bad symbol')
        d0 = datetime.strptime(day, '%Y-%m-%d').replace(tzinfo=timezone.utc)
        if d0.day != 1:
            raise ValueError('Tardis free day must be the first of a month')
        day_ns = int(d0.timestamp()) * NS
        rep['bytes'] = {'book_ticker': download('book_ticker', day, symbol, bpath)}
        b, tick, meta = load_book(bpath, day_ns)
        bpath.unlink()
        rep['book_rows'] = meta
        rep['book'], mid, spr = book_stats(b, tick)
        rep['imbalance'] = imbalance_stats(b, mid, spr, tick)
        rep['bytes']['trades'] = download('trades', day, symbol, tpath)
        ts, sg, px, q, tmeta = load_trades(tpath, day_ns, len(mid))
        tpath.unlink()
        rep['trades'] = trade_stats(ts, sg, px, q, b, mid, tick)
        rep['trades'].update(tmeta)
        rep['status'] = 'complete'
    except Exception as exc:
        rep['status'] = 'error'
        rep['error'] = f'{type(exc).__name__}: {exc}'
        rep['traceback'] = traceback.format_exc()[-3000:]
    finally:
        for p in (bpath, tpath):
            p.unlink(missing_ok=True)
        rep['elapsed_s'] = round(time.time() - t0, 1)
    return rep


def summary_row(r):
    if r.get('status') != 'complete':
        return {'symbol': r.get('symbol'), 'status': r.get('status'), 'error': r.get('error')}
    bk, tr, im = r['book'], r['trades'], r['imbalance']
    mk = tr['maker_markout']

    def m(label, kind='touch'):
        x = (mk.get(label) or {}).get(kind)
        return None if x is None else x['bp']

    sig = im.get('d10ms_h100ms') or {}
    mv = bk['moves']
    return {'symbol': r['symbol'], 'status': 'complete', 'tick_bp': bk['tick_bp'],
            'spread_ticks': bk['spread_ticks_mean'], 'frac_1tick': bk['frac_spread_1tick'],
            'p_nomove_100ms': mv['100ms']['p_no_move'], 'p_nomove_1s': mv['1s']['p_no_move'],
            'abs_move_1s_bp': mv['1s']['mean_abs_bp'], 'notional_musdc': tr['notional_usdc'] / 1e6,
            'mk_pre_bp': m('pre'), 'mk_100ms_bp': m('100ms'), 'mk_1s_bp': m('1s'), 'mk_5s_bp': m('5s'),
            'mk_1s_all_bp': m('1s', 'all'), 'imb_hit': sig.get('hit_rate_given_move'),
            'imb_top_bot_ticks': sig.get('top_minus_bottom_ticks')}


def aggregate(paths):
    rows = [summary_row(json.loads(Path(p).read_text())) for p in paths]
    good = [x for x in rows if x['status'] == 'complete']
    good.sort(key=lambda x: 1e9 if x['mk_1s_bp'] is None else -x['mk_1s_bp'])
    return good + [x for x in rows if x['status'] != 'complete']


def markdown(rows):
    lines = ['| ' + ' | '.join(h for _, h in COLS) + ' | status |', '|' + '---|' * (len(COLS) + 1)]
    for r in rows:
        cells = []
        for k, _ in COLS:
            v = r.get(k)
            cells.append('' if v is None else (f'{v:.3g}' if isinstance(v, float) else str(v)))
        st = str(r.get('status'))
        if st != 'complete':
            st += ' ' + str(r.get('error'))[:80].replace('|', '/')
        cells.append(st)
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', default='2026-11-01')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--symbol')
    ap.add_argument('--work', type=Path, default=Path('/tmp/kmm_screen'))
    ap.add_argument('--out', type=Path)
    ap.add_argument('--aggregate', type=Path)
    args = ap.parse_args()
    if args.list:
        src = 'tardis_api'
        try:
            syms = list_symbols(args.day)
        except Exception as exc:
            print('LIST_ERROR', type(exc).__name__, exc, file=sys.stderr)
            syms = []
        if not syms:
            syms, src = list(FALLBACK), 'fallback'
        print(f'source={src}')
        print(f'count={len(syms)}')
        print('symbols=' + json.dumps(syms))
        return 0
    if args.aggregate:
        rows = aggregate(sorted(args.aggregate.rglob('*.json')))
        args.out.write_text(json.dumps(rows, indent=2))
        print(markdown(rows))
        return 0
    rep = screen_symbol(args.symbol, args.day, args.work)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep.get(k) for k in ('symbol', 'status', 'error', 'elapsed_s')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
