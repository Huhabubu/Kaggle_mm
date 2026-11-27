#!/usr/bin/env python3
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import symbol_screen as ss

BOOK = ['exchange', 'symbol', 'timestamp', 'local_timestamp', 'ask_amount', 'ask_price', 'bid_price', 'bid_amount']


def _book(tmp):
    rows = [('x', 'S', 0, 0, 1.0, 100.1, 100.0, 3.0),
            ('x', 'S', 0, 15_000, 1.0, 100.2, 100.1, 1.0),
            ('x', 'S', 0, 15_500, 1.0, 100.0, 100.5, 1.0),
            ('x', 'S', 0, 45_000, 2.0, 100.3, 100.1, 2.0)]
    p = Path(tmp) / 'b.csv'
    pd.DataFrame(rows, columns=BOOK).to_csv(p, index=False)
    return ss.load_book(p, 0, steps=6)


def test_book_asof_grid():
    with tempfile.TemporaryDirectory() as tmp:
        b, tick, meta = _book(tmp)
    assert abs(tick - 0.1) < 1e-12, tick
    assert meta == {'rows': 4, 'bad_rows': 1}, meta
    np.testing.assert_allclose(b['bid_price'], [100.0, 100.0, 100.1, 100.1, 100.1, 100.1, 100.1])
    np.testing.assert_allclose(b['ask_price'], [100.1, 100.1, 100.2, 100.2, 100.2, 100.3, 100.3])
    st, mid, spr = ss.book_stats(b, tick)
    np.testing.assert_allclose(spr, [1, 1, 1, 1, 1, 2, 2])
    assert abs(st['moves']['10ms']['p_no_move'] - 4 / 6) < 1e-12, st['moves']
    assert abs(st['frac_spread_1tick'] - 5 / 7) < 1e-12


def test_trade_markout_touch():
    with tempfile.TemporaryDirectory() as tmp:
        b, tick, _ = _book(tmp)
        st, mid, spr = ss.book_stats(b, tick)
        p = Path(tmp) / 't.csv'
        pd.DataFrame([(25_000, 'sell', 100.1, 1.0), (25_000, 'buy', 100.3, 2.0)],
                     columns=['local_timestamp', 'side', 'price', 'amount']).to_csv(p, index=False)
        ts, sg, px, q, meta = ss.load_trades(p, 0, len(mid))
    out = ss.trade_stats(ts, sg, px, q, b, mid, tick)
    assert out['trades'] == 2 and out['aggr_events'] == 2
    assert abs(out['touch_frac_notional'] - 100.1 / 300.7) < 1e-9
    mk = out['maker_markout']
    assert abs(mk['pre']['touch']['ticks'] - 0.5) < 1e-6, mk['pre']
    assert abs(mk['100ms']['touch']['ticks'] - 1.0) < 1e-6, mk['100ms']
    allpre = (0.5 * 100.1 + 1.5 * 200.6) / 300.7
    assert abs(mk['pre']['all']['ticks'] - allpre) < 1e-6, mk['pre']


def test_imbalance_delay_kills_one_step_signal():
    rng = np.random.default_rng(0)
    n = 20_001
    bq = rng.uniform(0.1, 1.0, n)
    aq = rng.uniform(0.1, 1.0, n)
    imb = bq / (bq + aq)
    step = np.where(rng.uniform(size=n) < 0.3, np.sign(imb - 0.5), 0.0)
    tick = 0.1
    mid = (1000 + np.concatenate([[0.0], np.cumsum(step[:-1])])) * tick
    b = {'bid_amount': bq, 'ask_amount': aq}
    res = ss.imbalance_stats(b, mid, np.ones(n), tick, sub=1)
    d0, d10 = res['d0ms_h100ms'], res['d10ms_h100ms']
    assert d0['hit_rate_given_move'] > 0.54, d0['hit_rate_given_move']
    assert abs(d10['hit_rate_given_move'] - 0.5) < 0.03, d10['hit_rate_given_move']
    assert d0['beta_microprice'] > 0


def test_summary_and_markdown():
    r = ss.summary_row({'symbol': 'A', 'status': 'error', 'error': 'HTTPError: 404'})
    assert r['status'] == 'error'
    assert 'HTTPError' in ss.markdown([r])


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('OK', name)