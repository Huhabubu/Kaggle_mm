"""Slim Asymmetric-Intensity GLFT Base Strategy (Separate Buy/Sell Fitting + hftbacktest 2.4.4).

Two clean parts in one file:
1. ~90-line core: separate bid/ask arrival fitting (A_b, k_b) & (A_a, k_a) + closed-form asymmetric GLFT.
   - Market SELL (hits resting BID) -> downward penetration (prev_mid - px) -> (A_b, k_b)
   - Market BUY  (lifts resting ASK) -> upward penetration  (px - prev_mid) -> (A_a, k_a)
2. Standard @njit `hftbacktest==2.4.4` replay loop (`run_asymmetric_glft_hbt`) + `.npz` runner.
"""
import math
import numpy as np
from numba import njit

try:
    from hftbacktest import (
        BUY, BUY_EVENT, GTX, LIMIT, SELL,
        BacktestAsset, HashMapMarketDepthBacktest, Recorder,
    )
    from hftbacktest.stats import LinearAssetRecord
    from hftbacktest.stats.metrics import (
        SR, Sortino, Ret, MaxDrawdown, DailyNumberOfTrades,
        DailyTradingValue, ReturnOverMDD, ReturnOverTrade, MaxPositionValue,
    )
    HAS_HBT = True
except ImportError:  # Allows importing/testing pure math even without hftbacktest installed
    BUY, BUY_EVENT, GTX, LIMIT, SELL = 1, 1 << 29, 3, 0, -1
    HAS_HBT = False


# =============================================================================
# Part 1: Slim Closed-Form Asymmetric GLFT & Separate Buy/Sell Fitting (~90 LOC)
# =============================================================================

@njit(cache=False)
def push_depth(ring, idx, filled, counts, depth_bin):
    """Causal rolling ring buffer of cumulative depth counts[j] = #{steps: depth >= j}."""
    n = ring.shape[0]
    d = max(0, min(depth_bin, counts.shape[0] - 1))
    if filled == n:
        old = ring[idx]
        for j in range(1, old + 1):
            counts[j] -= 1
    else:
        filled += 1
    ring[idx] = d
    for j in range(1, d + 1):
        counts[j] += 1
    return (idx + 1) % n, filled


@njit(cache=False)
def push_mid_change(ring, idx, filled, s1, s2, dx):
    """Causal rolling sum & sum-of-squares of per-step mid-price changes (in ticks)."""
    n = ring.shape[0]
    if filled == n:
        old = ring[idx]
        s1 -= old
        s2 -= old * old
    else:
        filled += 1
    ring[idx] = dx
    s1 += dx
    s2 += dx * dx
    return (idx + 1) % n, filled, s1, s2


@njit(cache=False)
def compute_sigma(filled, s1, s2, step_s):
    """Rolling volatility sigma in ticks / sqrt(second)."""
    if filled < 2 or step_s <= 0.0:
        return 0.0
    m = s1 / filled
    var = s2 / filled - m * m
    return math.sqrt(var / step_s) if var > 0.0 else 0.0


@njit(cache=False)
def fit_side_intensity(counts, n_steps, step_s, grid_ticks, min_count=10, min_bins=3):
    """Fit one side's lambda(d) = A * exp(-k * d) via Poisson hazard inversion + WLS (w_j = c_j)."""
    if n_steps <= 0 or step_s <= 0.0 or grid_ticks <= 0.0:
        return 0.0, 0.0, False
    sw = sx = sy = sxx = sxy = 0.0
    m = 0
    for j in range(1, counts.shape[0]):
        c = counts[j]
        if c < min_count:
            break
        p = min(float(c) / float(n_steps), 0.9999)
        x = float(j) * grid_ticks
        y = math.log(-math.log(1.0 - p) / step_s)
        w = float(c)
        sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y
        m += 1
    den = sw * sxx - sx * sx
    if m < min_bins or den <= 0.0:
        return 0.0, 0.0, False
    slope = (sw * sxy - sx * sy) / den
    k = -slope
    if not (k > 0.0 and math.isfinite(k)):
        return 0.0, 0.0, False
    a = math.exp((sy - slope * sx) / sw)
    return (a, k, True) if (a > 0.0 and math.isfinite(a)) else (0.0, 0.0, False)


@njit(cache=False)
def _eta(a, k, gamma, delta):
    r = gamma * delta / k
    return (a * delta / k) * ((1.0 + r) ** (-(1.0 + 1.0 / r)))


@njit(cache=False)
def asymmetric_glft_coefficients(a_b, k_b, a_a, k_a, sigma, gamma, delta=1.0):
    """Closed-form asymmetric GLFT -> (half_b0, half_a0, skew_q) in ticks.

    Optimal depths: delta_b*(q) = half_b0 + skew_q * q,  delta_a*(q) = half_a0 - skew_q * q.
    Reduces identically to symmetric GLFT when A_b == A_a and k_b == k_a.
    """
    c1_b = math.log(1.0 + gamma * delta / k_b) / (gamma * delta)
    c1_a = math.log(1.0 + gamma * delta / k_a) / (gamma * delta)
    eb = _eta(a_b, k_b, gamma, delta)
    ea = _eta(a_a, k_a, gamma, delta)
    denom = eb * k_b * k_b + ea * k_a * k_a
    if denom <= 0.0:
        return c1_b, c1_a, 0.0
    alpha = sigma * math.sqrt(gamma / denom)
    beta = (eb * k_b - ea * k_a) / denom
    return c1_b + 0.5 * alpha * delta + beta, c1_a + 0.5 * alpha * delta - beta, alpha


@njit(cache=False)
def gamma_from_usdc(gamma_usdc, order_notional_usdc, tick_size, mid_px):
    """Convert cross-symbol USDC risk aversion gamma_usdc to tick-unit gamma (fixes tick-size scaling)."""
    if mid_px <= 0.0:
        return 0.01
    return gamma_usdc * (order_notional_usdc * tick_size / mid_px)


# =============================================================================
# Part 2: Standard @njit hftbacktest==2.4.4 Strategy Loop & .npz Runner
# =============================================================================

@njit(cache=False)
def run_asymmetric_glft_hbt(
    hbt,
    tick_size,
    order_qty,
    gamma=0.01,
    max_units=8.0,
    step_ns=100_000_000,       # 100ms step
    window_steps=6000,         # 600s = 10 min rolling fit window
    refit_every=50,            # refit every 5s
    grid_ticks=2.0,            # depth bin width in ticks
    max_bins=500,
    min_count=10,
    allow_inside=True,
    min_half_ticks=1.0,
    recorder=None,
    record_every=100,          # record state every 10s (100 * 100ms) when recorder is provided
):
    """Standard hftbacktest==2.4.4 @njit loop for single-asset asymmetric-intensity GLFT."""
    step_s = step_ns * 1e-9
    dx_ring = np.zeros(window_steps, np.float64)
    bid_ring = np.zeros(window_steps, np.int32)
    ask_ring = np.zeros(window_steps, np.int32)
    pool_ring = np.zeros(window_steps, np.int32)
    bid_cnt = np.zeros(max_bins + 1, np.int64)
    ask_cnt = np.zeros(max_bins + 1, np.int64)
    pool_cnt = np.zeros(max_bins + 1, np.int64)

    dx_i = dx_n = b_i = b_n = a_i = a_n = p_i = p_n = 0
    dx_s1 = dx_s2 = 0.0
    prev_mid = np.nan

    fitted = False
    half_b0 = half_a0 = skew_q = 0.0
    oid = 1
    step = 0
    n_submits = 0
    n_cancels = 0
    max_abs_pos = 0.0

    while hbt.elapse(step_ns) == 0:
        hbt.clear_inactive_orders(0)
        depth = hbt.depth(0)
        bb = depth.best_bid_tick
        ba = depth.best_ask_tick
        if bb <= 0 or ba <= bb or ba >= 1_000_000_000:
            hbt.clear_last_trades(0)
            continue

        mid = 0.5 * (bb + ba)
        max_sell_pen = 0.0
        max_buy_pen = 0.0
        if math.isfinite(prev_mid):
            dx_i, dx_n, dx_s1, dx_s2 = push_mid_change(dx_ring, dx_i, dx_n, dx_s1, dx_s2, mid - prev_mid)
            for tr in hbt.last_trades(0):
                px_t = tr.px / tick_size
                if (tr.ev & BUY_EVENT) == BUY_EVENT:
                    pen = px_t - prev_mid          # Market BUY -> hits ASK
                    if pen > max_buy_pen:
                        max_buy_pen = pen
                else:
                    pen = prev_mid - px_t          # Market SELL -> hits BID
                    if pen > max_sell_pen:
                        max_sell_pen = pen
        hbt.clear_last_trades(0)
        prev_mid = mid

        b_bin = int(math.floor(max_sell_pen / grid_ticks))
        a_bin = int(math.floor(max_buy_pen / grid_ticks))
        p_bin = b_bin if b_bin >= a_bin else a_bin
        b_i, b_n = push_depth(bid_ring, b_i, b_n, bid_cnt, b_bin)
        a_i, a_n = push_depth(ask_ring, a_i, a_n, ask_cnt, a_bin)
        p_i, p_n = push_depth(pool_ring, p_i, p_n, pool_cnt, p_bin)
        step += 1
        if recorder is not None and record_every > 0 and step % record_every == 0:
            recorder.record(hbt)

        if step < window_steps:
            continue
        if (step - window_steps) % refit_every == 0:
            sig = compute_sigma(dx_n, dx_s1, dx_s2, step_s)
            ab, kb, okb = fit_side_intensity(bid_cnt, b_n, step_s, grid_ticks, min_count, 3)
            aa, ka, oka = fit_side_intensity(ask_cnt, a_n, step_s, grid_ticks, min_count, 3)
            if not (okb and oka):
                ap, kp, okp = fit_side_intensity(pool_cnt, p_n, step_s, grid_ticks, min_count, 3)
                if okp:
                    if not okb:
                        ab, kb, okb = 0.5 * ap, kp, True
                    if not oka:
                        aa, ka, oka = 0.5 * ap, kp, True
            if okb and oka and sig > 0.0:
                half_b0, half_a0, skew_q = asymmetric_glft_coefficients(ab, kb, aa, ka, sig, gamma, 1.0)
                fitted = True
        if not fitted:
            continue

        pos = hbt.position(0)
        if abs(pos) > max_abs_pos:
            max_abs_pos = abs(pos)
        q = pos / order_qty

        allow_b = q < max_units - 1e-6
        allow_a = q > -max_units + 1e-6

        db = max(min_half_ticks, half_b0 + skew_q * q) if allow_b else 0.0
        da = max(min_half_ticks, half_a0 - skew_q * q) if allow_a else 0.0
        want_b = int(math.floor(mid - db))
        want_a = int(math.ceil(mid + da))
        if allow_inside:
            if want_b > ba - 1:
                want_b = ba - 1
            if want_a < bb + 1:
                want_a = bb + 1
        else:
            if want_b > bb:
                want_b = bb
            if want_a < ba:
                want_a = ba
        if want_b >= want_a:
            want_b = bb
            want_a = ba

        have_b = False
        have_a = False
        vals = hbt.orders(0).values()
        while vals.has_next():
            o = vals.get()
            if o.side == BUY:
                if allow_b and o.price_tick == want_b and not have_b:
                    have_b = True
                elif o.cancellable:
                    hbt.cancel(0, o.order_id, False)
                    n_cancels += 1
            elif o.side == SELL:
                if allow_a and o.price_tick == want_a and not have_a:
                    have_a = True
                elif o.cancellable:
                    hbt.cancel(0, o.order_id, False)
                    n_cancels += 1

        if allow_b and not have_b and want_b > 0:
            hbt.submit_buy_order(0, oid, want_b * tick_size, order_qty, GTX, LIMIT, False)
            oid += 1
            n_submits += 1
        if allow_a and not have_a and want_a > 0:
            hbt.submit_sell_order(0, oid, want_a * tick_size, order_qty, GTX, LIMIT, False)
            oid += 1
            n_submits += 1

    if recorder is not None:
        recorder.record(hbt)
    st = hbt.state_values(0)
    end_d = hbt.depth(0)
    end_mid = 0.5 * (end_d.best_bid_tick + end_d.best_ask_tick) * tick_size
    equity = st.balance + st.position * end_mid - st.fee
    return equity, st.position, st.trading_value, st.fee, st.num_trades, max_abs_pos, n_submits, n_cancels


def run_backtest_from_npz(
    npz_paths,
    tick_size,
    lot_size,
    order_qty,
    gamma=0.0015,
    max_units=8.0,
    grid_ticks=2.0,
    maker_fee=0.0,
    taker_fee=0.0005,
    latency_ns=1_000_000,
    allow_inside=True,
    last_trades_capacity=10_000,
    record_every=100,
    recorder_capacity=50_000,
    resample="5m",
    trading_days_per_year=365,
):
    """One-call Kaggle / offline backtest helper for converted hftbacktest `.npz` files.

    Returns a dict with scalar summary metrics plus `record` (raw Recorder array) and
    `stats` (`LinearAssetRecord` Stats object supporting `.summary()` and `.plot()`).
    """
    if not HAS_HBT:
        raise RuntimeError("hftbacktest==2.4.4 is required to run run_backtest_from_npz")
    asset = (
        BacktestAsset()
        .data(list(npz_paths) if isinstance(npz_paths, (list, tuple)) else [npz_paths])
        .linear_asset(1.0)
        .constant_order_latency(latency_ns, latency_ns)
        .risk_adverse_queue_model()
        .no_partial_fill_exchange()
        .trading_value_fee_model(maker_fee, taker_fee)
        .tick_size(tick_size)
        .lot_size(lot_size)
        .last_trades_capacity(last_trades_capacity)
    )
    hbt = HashMapMarketDepthBacktest([asset])
    recorder = Recorder(1, recorder_capacity) if record_every > 0 else None
    res = run_asymmetric_glft_hbt(
        hbt, tick_size=tick_size, order_qty=order_qty, gamma=gamma,
        max_units=max_units, grid_ticks=grid_ticks, allow_inside=allow_inside,
        recorder=recorder.recorder if recorder is not None else None,
        record_every=record_every,
    )
    hbt.close()
    keys = ("equity", "position", "trading_value", "fee", "num_trades", "max_abs_pos", "submits", "cancels")
    out = dict(zip(keys, res))
    if recorder is not None:
        rec = recorder.get(0)
        metrics = [
            SR(trading_days_per_year=trading_days_per_year),
            Sortino(trading_days_per_year=trading_days_per_year),
            Ret(),
            MaxDrawdown(),
            DailyNumberOfTrades(),
            DailyTradingValue(),
            ReturnOverMDD(),
            ReturnOverTrade(),
            MaxPositionValue(),
        ]
        lar = LinearAssetRecord(rec)
        if resample:
            lar = lar.resample(resample)
        out["record"] = rec
        out["stats"] = lar.stats(metrics)
    return out


if __name__ == "__main__":
    a, k, sig, g = 1.5, 0.25, 2.0, 0.05
    hb, ha, sk = asymmetric_glft_coefficients(a, k, a, k, sig, g, 1.0)
    c1 = math.log(1.0 + g / k) / g
    c2 = math.sqrt(g / (2.0 * a * k) * (1.0 + g / k) ** (k / g + 1.0))
    assert abs(hb - (c1 + 0.5 * sig * c2)) < 1e-12 and abs(ha - hb) < 1e-12 and abs(sk - sig * c2) < 1e-12
    hb2, ha2, _ = asymmetric_glft_coefficients(0.55, 0.0969, 0.3134, 0.0928, 27.1, 0.01, 1.0)
    assert hb2 > ha2, (hb2, ha2)
    print(f"SLIM ASYMMETRIC GLFT OK | HAS_HBT={HAS_HBT} | HYPE q=0: db={hb2:.2f}t, da={ha2:.2f}t")
