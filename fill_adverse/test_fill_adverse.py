"""Unit tests for fill_features: visibility cut-offs, target definition and the drop-filter evaluation."""
import numpy as np

import fill_features as ff

MS = ff.MS
SEC = ff.SEC
LAT = MS
TICK = 0.01


def book(ts, bid, ask, bq, aq):
    bid = np.asarray(bid, np.float64)
    ask = np.asarray(ask, np.float64)
    return {'ts': np.asarray(ts, np.int64), 'bid': bid, 'ask': ask, 'bq': np.asarray(bq, np.float64),
            'aq': np.asarray(aq, np.float64), 'mid': 0.5 * (bid + ask), 'cum_ofi': np.zeros(len(bid))}


def trades(loc, sg, px, qty):
    return {'loc': np.asarray(loc, np.int64), 'sg': np.asarray(sg, np.int64),
            'cum_notional': np.r_[0.0, np.cumsum(np.asarray(px, np.float64) * np.asarray(qty, np.float64))]}


def feats(f, b, t):
    with np.errstate(all='ignore'):
        X, names, _, tv = ff.build_features(f, np.zeros(0), 0, 100 * MS, LAT, TICK, 0.03, {'c': b}, {'c': t})
    return dict(zip(names, X.T)), tv


def test_targets_match_markout():
    steps = 1000
    mid = 100.0 + 0.01 * np.arange(steps)
    f = np.array([[150 * MS, 1.0, 100.0, 0.03],
                  [1000 * MS, -1.0, 100.2, 0.03],
                  [99_000 * MS, 1.0, 109.0, 0.03]])
    y = ff.fill_targets(f, mid, steps, 0, 100 * MS)
    assert np.isclose(y['1s'][0], (mid[11] - 100.0) / 100.0 * 1e4)
    assert np.isclose(y['100ms'][1], -(mid[10] - 100.2) / 100.2 * 1e4)
    assert np.isnan(y['60s'][2]) and np.isfinite(y['100ms'][2])


def test_book_and_trade_visibility():
    te = 10 * SEC
    tv = te - LAT - 1
    b = book([0, tv, tv + 1], [99.99] * 3, [100.01] * 3, [1.0, 3.0, 1.0], [1.0, 1.0, 9.0])
    t = trades([0, tv, tv + 1], [1, 1, -1], [100.0] * 3, [1.0, 1.0, 50.0])
    for side in (1.0, -1.0):
        x, got = feats(np.array([[te, side, 100.0, 0.03]]), b, t)
        assert got[0] == tv
        assert np.isclose(x['c_qi1'][0], side * 0.5), x['c_qi1']
        assert np.isclose(x['c_timb_100ms'][0], side * 1.0), x['c_timb_100ms']


def test_own_fill_visibility():
    t1 = 10 * SEC
    f = np.array([[t1, 1.0, 100.0, 0.03],
                  [t1 + 2 * LAT, 1.0, 100.0, 0.03],
                  [t1 + 2 * LAT + 1, -1.0, 100.0, 0.03]])
    x, _ = feats(f, book([0], [99.99], [100.01], [1.0], [1.0]), trades([0], [1], [100.0], [1.0]))
    cap = np.log1p(ff.GAP_CAP_MS)
    assert np.isclose(x['own_gap_ms'][0], cap) and np.isclose(x['own_gap_ms'][1], cap)
    assert np.isclose(x['own_gap_ms'][2], 0.0)
    assert x['own_prev_same'][2] == 0.0
    assert np.isclose(x['own_flow_1s'][2], -1.0)


def synthetic(signal, seed=1, n=6000):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = signal * X[:, 0] + rng.normal(size=n) - 0.5
    ys = {'100ms': y + 0.3 * rng.normal(size=n), '1s': y, '5s': y + rng.normal(size=n),
          '60s': y + 2.0 * rng.normal(size=n)}
    tr = np.arange(n) < n // 2
    return ff.evaluate(X, ['x%d' % j for j in range(5)], ['book'] * 3 + ['alpha'] * 2, ys, np.ones(n), tr, ~tr,
                       gbm=False)


def test_evaluate_detects_signal():
    out = synthetic(1.5)
    assert out['verdict']['pass'], out['verdict']
    assert out['models']['ridge']['book']['1s']['drops']['0.1']['1s']['improve_bp'] > 0.1


def test_evaluate_null():
    out = synthetic(0.0)
    assert not out['verdict']['checks']['improve_1s_ge_min'], out['verdict']
    assert not out['verdict']['pass']


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print('ok', name)