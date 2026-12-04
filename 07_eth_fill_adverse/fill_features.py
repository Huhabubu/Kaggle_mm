"""Stage A: per-fill adverse-selection features, targets and an offline drop-filter evaluation.

Visibility (a cancel sent at local time t reaches the exchange at t + latency):
- market data with local time <= tv = fill exch time - latency - 1ns;
- own earlier fills once their reply has arrived: exch time + latency <= tv;
- inventory from the last 100ms replay sample taken at or before tv;
- the 10ms alpha grid at or before tv; the 5s-clock basis moments one clock earlier (tv - 5s).
Directional features are multiplied by the fill side (+1 buy, -1 sell): positive means in our favour.
Target: side * (mid(t+h) - price) / price * 1e4 (bp), identical to mm kaggle_task.markout_table.
The drop filter is evaluated offline on the baseline fills; removing fills would change later inventory
and quotes, which only a replay (stage B) can measure.
"""
import time

import numpy as np

MS = 1_000_000
SEC = 1_000_000_000
HORIZONS = (('100ms', 1), ('1s', 10), ('5s', 50), ('60s', 600))
TARGETS = ('100ms', '1s', '5s')
SETS = ('book', 'book_alpha')
DROPS = (0.05, 0.10, 0.20, 0.30)
PRIMARY = {'model': 'ridge', 'set': 'book_alpha', 'target': '1s', 'drop': 0.10,
           'min_improve_bp': 0.1, 'check_horizon': '60s'}
N_PLACEBO = 20
LAM = 10.0
CLIP = 10.0
Y_CLIP_Q = (0.005, 0.995)
MIN_TRAIN = 200
MIN_TEST = 200
BURST_NS = 50 * MS
GAP_CAP_MS = 6e4
GBM_PARAMS = {'max_depth': 3, 'max_iter': 200, 'learning_rate': 0.05, 'min_samples_leaf': 50,
              'l2_regularization': 1.0, 'early_stopping': False}


def asof(ts, v, t):
    i = np.searchsorted(ts, t, side='right') - 1
    out = np.full(len(t), np.nan)
    ok = i >= 0
    out[ok] = v[i[ok]]
    return out


def count_in(ts, t, w):
    return (np.searchsorted(ts, t, side='right') - np.searchsorted(ts, t - w, side='right')).astype(np.float64)


def fill_targets(f, mid, steps, t0, step_ns):
    first = np.maximum(np.ceil((f[:, 0] - t0) / step_ns).astype(np.int64) - 1, 0)
    out = {}
    for lab, h in HORIZONS:
        idx = first + h
        ok = idx < steps
        y = np.full(len(f), np.nan)
        px = f[ok, 2]
        y[ok] = f[ok, 1] * (mid[idx[ok]] - px) / px * 1e4
        out[lab] = y
    return out


def book_feats(book, tv, tick, pre, s, put):
    ts = book['ts']
    i = np.searchsorted(ts, tv, side='right') - 1
    seen = i >= 0
    j = np.maximum(i, 0)
    bid, ask, bq, aq = book['bid'][j], book['ask'][j], book['bq'][j], book['aq'][j]
    mid = np.where(seen, 0.5 * (bid + ask), np.nan)
    put(f'{pre}_qi1', s * (bq - aq) / (bq + aq))
    put(f'{pre}_micro_dev', s * ((ask * bq + bid * aq) / (bq + aq) - 0.5 * (bid + ask)) / tick)
    put(f'{pre}_spread', (ask - bid) / tick)
    cum = book['cum_ofi']
    for lab, w in (('100ms', 100 * MS), ('1s', SEC)):
        k = np.searchsorted(ts, tv - w, side='right') - 1
        put(f'{pre}_ofi_{lab}', s * (cum[j] - np.where(k >= 0, cum[np.maximum(k, 0)], 0.0)))
    for lab, w in (('100ms', 100 * MS), ('1s', SEC), ('5s', 5 * SEC)):
        put(f'{pre}_ret_{lab}', s * (mid - asof(ts, book['mid'], tv - w)) / tick)
    chg = ts[1:][np.diff(book['mid']) != 0]
    for lab, w in (('1s', SEC), ('5s', 5 * SEC)):
        put(f'{pre}_nchg_{lab}', np.log1p(count_in(chg, tv, w)))
    put(f'{pre}_age_ms', np.log1p(np.where(seen, (tv - ts[j]) / MS, GAP_CAP_MS)))
    return mid


def trade_feats(tr, tv, pre, s, put):
    order = np.argsort(tr['loc'], kind='stable')
    ts = tr['loc'][order]
    notional = np.diff(tr['cum_notional'])[order]
    sg = tr['sg'][order]
    cb = np.r_[0.0, np.cumsum(notional * (sg > 0))]
    cs = np.r_[0.0, np.cumsum(notional * (sg < 0))]
    i = np.searchsorted(ts, tv, side='right')
    for lab, w in (('100ms', 100 * MS), ('1s', SEC), ('5s', 5 * SEC)):
        j = np.searchsorted(ts, tv - w, side='right')
        b = cb[i] - cb[j]
        q = cs[i] - cs[j]
        put(f'{pre}_timb_{lab}', s * np.where(b + q > 0, (b - q) / np.maximum(b + q, 1e-12), 0.0))
        put(f'{pre}_tvol_{lab}', np.log1p(b + q))


def own_feats(te, s, tv, latency_ns, put):
    vt = te + latency_ns
    k = np.searchsorted(vt, tv, side='right') - 1
    seen = k >= 0
    kk = np.maximum(k, 0)
    put('own_gap_ms', np.log1p(np.where(seen, np.minimum((tv - vt[kk]) / MS, GAP_CAP_MS), GAP_CAP_MS)))
    put('own_prev_same', np.where(seen, (s[kk] == s).astype(np.float64), 0.0))
    cum = np.r_[0.0, np.cumsum(s)]
    for lab, w in (('1s', SEC), ('10s', 10 * SEC)):
        j = np.searchsorted(vt, tv - w, side='right')
        put(f'own_n_{lab}', np.log1p(k + 1 - j))
        put(f'own_flow_{lab}', s * (cum[k + 1] - cum[j]))


def build_features(f, pos, t0, step_ns, latency_ns, tick, order_qty, books, trades, alpha=None, basis=None):
    """f must be sorted by exch time. Returns (X, names, groups, tv)."""
    te = f[:, 0].astype(np.int64)
    s = f[:, 1].astype(np.float64)
    tv = te - latency_ns - 1
    cols, names, groups = [], [], []

    def putter(group):
        def put(name, arr):
            cols.append(np.nan_to_num(np.asarray(arr, np.float64), nan=0.0, posinf=0.0, neginf=0.0))
            names.append(name)
            groups.append(group)
        return put

    put = putter('book')
    mid_c = book_feats(books['c'], tv, tick, 'c', s, put)
    trade_feats(trades['c'], tv, 'c', s, put)
    own_feats(te, s, tv, latency_ns, put)
    if len(pos):
        k = np.floor_divide(tv - t0, step_ns) - 1
        ok = (k >= 0) & (k < len(pos))
        p = np.where(ok, pos[np.clip(k, 0, len(pos) - 1)], 0.0)
    else:
        p = np.zeros(len(te))
    put('pos_units', s * np.nan_to_num(p) / order_qty)
    put = putter('alpha')
    mid_u = book_feats(books['u'], tv, tick, 'u', s, put) if 'u' in books else None
    if 'u' in trades:
        trade_feats(trades['u'], tv, 'u', s, put)
    for lab, (a_ts, a_pred) in (alpha or {}).items():
        put(f'alpha_{lab}', s * asof(a_ts, a_pred, tv))
    if basis is not None and mid_u is not None:
        g, mu, sd = basis
        m = asof(g, mu, tv - 5 * SEC)
        q = asof(g, sd, tv - 5 * SEC)
        dev = (mid_u - mid_c) - m
        put('basis_dev', s * dev / tick)
        put('basis_z', s * np.where(q > 0, dev / q, 0.0))
    return np.column_stack(cols), names, groups, tv


def qw(y, w):
    sw = float(np.sum(w))
    return float(np.sum(y * w) / sw) if sw > 0 else None


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def r2(p, y, ref):
    ok = np.isfinite(y)
    den = float(np.sum((y[ok] - ref) ** 2))
    return 1.0 - float(np.sum((y[ok] - p[ok]) ** 2)) / den if den > 0 else None


def standardize(X, rows):
    mu = X[rows].mean(0)
    sd = X[rows].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return np.clip((X - mu) / sd, -CLIP, CLIP)


def ridge_fit(Z, y, lam=LAM):
    zm = Z.mean(0)
    ym = float(y.mean())
    Zc = Z - zm
    b = np.linalg.solve(Zc.T @ Zc + lam * np.eye(Z.shape[1]), Zc.T @ (y - ym))
    return b, ym - float(zm @ b)


def fit_predict(model, Ztr, ytr, Zte, seed=0):
    lo, hi = np.quantile(ytr, Y_CLIP_Q)
    yc = np.clip(ytr, lo, hi)
    if model == 'ridge':
        b, a = ridge_fit(Ztr, yc)
        return Ztr @ b + a, Zte @ b + a, b
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(random_state=seed, **GBM_PARAMS).fit(Ztr, yc)
    return m.predict(Ztr), m.predict(Zte), None


def drop_table(ptr, pte, ys_te, w_te, frac):
    thr = float(np.quantile(ptr, frac))
    keep = pte > thr
    out = {'threshold': thr, 'kept_frac': float(keep.mean())}
    for lab, _ in HORIZONS:
        y = ys_te[lab]
        ok = np.isfinite(y)
        a = ok & keep
        d = ok & ~keep
        base = qw(y[ok], w_te[ok])
        kept = qw(y[a], w_te[a]) if a.any() else None
        out[lab] = {'base_bp': base, 'kept_bp': kept, 'dropped_bp': qw(y[d], w_te[d]) if d.any() else None,
                    'dropped_n': int(d.sum()),
                    'improve_bp': kept - base if kept is not None and base is not None else None,
                    'base_usdc': float(np.sum(y[ok] * w_te[ok]) / 1e4),
                    'kept_usdc': float(np.sum(y[a] * w_te[a]) / 1e4)}
    return out


def decile_table(p, ys_te, w_te):
    edges = np.quantile(p, np.linspace(0.1, 0.9, 9))
    b = np.searchsorted(edges, p, side='right')
    rows = []
    for k in range(10):
        m = b == k
        row = {'decile': k + 1, 'n': int(m.sum()), 'pred_mean': float(p[m].mean()) if m.any() else None}
        for lab, _ in HORIZONS:
            ok = m & np.isfinite(ys_te[lab])
            row[lab] = qw(ys_te[lab][ok], w_te[ok]) if ok.any() else None
        rows.append(row)
    return rows


def breakdown(f, ys, w, rows):
    gap = np.r_[np.inf, np.diff(f[:, 0])]
    groups = {'all': rows, 'buy': rows & (f[:, 1] > 0), 'sell': rows & (f[:, 1] < 0),
              'burst_lt50ms': rows & (gap < BURST_NS), 'non_burst': rows & (gap >= BURST_NS)}
    out = {}
    for g, m in groups.items():
        blk = {'n': int(m.sum())}
        for lab, _ in HORIZONS:
            ok = m & np.isfinite(ys[lab])
            blk[lab] = qw(ys[lab][ok], w[ok]) if ok.any() else None
        out[g] = blk
    return out


def evaluate(X, names, groups, ys, w, tr_m, te_m, gbm=True, seed=0):
    Z = standardize(X, tr_m)
    cols = {'book': [j for j, g in enumerate(groups) if g == 'book'], 'book_alpha': list(range(len(names)))}
    ys_te = {lab: ys[lab][te_m] for lab, _ in HORIZONS}
    w_te = w[te_m]
    Zte = Z[te_m]
    out = {'univariate_corr_1s_test': {nm: corr(Zte[:, j], ys_te['1s']) for j, nm in enumerate(names)},
           'models': {}}
    prim = None
    dkey = '%g' % PRIMARY['drop']
    for model in ('ridge',) + (('gbm',) if gbm else ()):
        out['models'][model] = {}
        for sname in SETS:
            sc = cols[sname]
            if not sc:
                continue
            out['models'][model][sname] = {}
            for tg in TARGETS:
                m = tr_m & np.isfinite(ys[tg])
                try:
                    ptr, pte, coef = fit_predict(model, Z[m][:, sc], ys[tg][m], Zte[:, sc], seed)
                except Exception as exc:
                    out['models'][model][sname][tg] = {'error': f'{type(exc).__name__}: {exc}'}
                    continue
                ref = float(np.mean(ys[tg][m]))
                blk = {'n_train': int(m.sum()), 'r2_train': r2(ptr, ys[tg][m], ref),
                       'r2_test': r2(pte, ys_te[tg], ref), 'corr_test': corr(pte, ys_te[tg]),
                       'drops': {'%g' % d: drop_table(ptr, pte, ys_te, w_te, d) for d in DROPS}}
                if coef is not None:
                    blk['coef'] = {names[j]: float(b) for j, b in zip(sc, coef)}
                out['models'][model][sname][tg] = blk
                if (model, sname, tg) == (PRIMARY['model'], PRIMARY['set'], PRIMARY['target']):
                    prim = (ptr, pte, sc, m)
    if prim is None:
        out['verdict'] = {'pass': False, 'reason': 'primary model unavailable'}
        return out
    ptr, pte, sc, m = prim
    main = out['models'][PRIMARY['model']][PRIMARY['set']][PRIMARY['target']]['drops'][dkey]
    rng = np.random.default_rng(seed)
    y0 = ys[PRIMARY['target']][m]
    plc1, plc60 = [], []
    for _ in range(N_PLACEBO):
        qtr, qte, _ = fit_predict('ridge', Z[m][:, sc], rng.permutation(y0), Zte[:, sc])
        d = drop_table(qtr, qte, ys_te, w_te, PRIMARY['drop'])
        plc1.append(np.nan if d['1s']['improve_bp'] is None else d['1s']['improve_bp'])
        plc60.append(np.nan if d['60s']['improve_bp'] is None else d['60s']['improve_bp'])
    p95 = float(np.nanquantile(plc1, 0.95))
    imp1 = main['1s']['improve_bp']
    imp60 = main[PRIMARY['check_horizon']]['improve_bp']
    checks = {'improve_1s_ge_min': imp1 is not None and imp1 >= PRIMARY['min_improve_bp'],
              'beats_placebo_p95': imp1 is not None and imp1 > p95,
              'improve_60s_gt_0': imp60 is not None and imp60 > 0}
    out['placebo'] = {'n': N_PLACEBO, 'improve_1s_bp': [float(v) for v in plc1],
                      'improve_60s_bp': [float(v) for v in plc60], 'p95_1s': p95}
    out['verdict'] = {'primary': PRIMARY, 'kept_frac': main['kept_frac'], 'base_1s_bp': main['1s']['base_bp'],
                      'improve_1s_bp': imp1, 'improve_60s_bp': imp60, 'checks': checks,
                      'pass': bool(all(checks.values()))}
    out['deciles_primary'] = decile_table(pte, ys_te, w_te)
    return out


def run_stage_a(f, mid, pos, steps, t0, step_ns, latency_ns, tick, order_qty, books, trades, alpha, basis,
                train_end_ns, test_start_ns, gbm=True, seed=0):
    t_start = time.time()
    f = f[np.argsort(f[:, 0], kind='stable')]
    with np.errstate(all='ignore'):
        X, names, groups, tv = build_features(f, pos, t0, step_ns, latency_ns, tick, order_qty, books, trades,
                                              alpha, basis)
    ys = fill_targets(f, mid, steps, t0, step_ns)
    w = f[:, 2] * f[:, 3]
    tr_m = (f[:, 0] < train_end_ns) & np.isfinite(ys[PRIMARY['target']])
    te_m = f[:, 0] >= test_start_ns
    out = {'config': {'visibility': 'data local ts <= fill exch ts - latency - 1ns; own fills after reply; '
                                    'basis one 5s clock earlier', 'primary': PRIMARY, 'drops': list(DROPS),
                      'targets': list(TARGETS), 'lam': LAM, 'y_clip_q': list(Y_CLIP_Q),
                      'gbm': GBM_PARAMS if gbm else None,
                      'placebo': f'{N_PLACEBO} permutations of train labels, ridge primary set',
                      'offline_caveat': 'drop filter on baseline fills; inventory feedback needs a replay'},
           'train_end_ns': int(train_end_ns), 'test_start_ns': int(test_start_ns),
           'counts': {'fills': int(len(f)), 'train': int(tr_m.sum()), 'test': int(te_m.sum())},
           'features': {'names': names, 'groups': groups},
           'breakdown_train': breakdown(f, ys, w, tr_m), 'breakdown_test': breakdown(f, ys, w, te_m)}
    if tr_m.sum() < MIN_TRAIN or te_m.sum() < MIN_TEST:
        out['skipped'] = f'too few fills (need {MIN_TRAIN} train and {MIN_TEST} test)'
    else:
        with np.errstate(all='ignore'):
            out.update(evaluate(X, names, groups, ys, w, tr_m, te_m, gbm, seed))
    out['runtime_s'] = round(time.time() - t_start, 1)
    return out