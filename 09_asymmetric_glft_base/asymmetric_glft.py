"""Slim Asymmetric-Intensity GLFT Base Strategy (Separate Buy/Sell Fitting + hftbacktest 2.4.4).

Two clean parts in one file (zero data-download or Kaggle plumbing here; see `tools/`):
1. ~90-line core: separate bid/ask arrival fitting (A_b, k_b) & (A_a, k_a) + closed-form asymmetric GLFT.
   - Market SELL (hits resting BID) -> downward penetration (prev_mid - px) -> (A_b, k_b)
   - Market BUY  (lifts resting ASK) -> upward penetration  (px - prev_mid) -> (A_a, k_a)
2. Standard @njit `hftbacktest==2.4.4` replay loop (`run_asymmetric_glft_hbt`) with real-time L2
   buy/sell quote level-rank histograms + `run_backtest_from_npz` + CLI (`--npz-dir`).
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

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
# Part 2: Standard @njit hftbacktest==2.4.4 Strategy Loop + L2 Level Rank Stats
# =============================================================================

@njit(cache=False)
def _bid_level_rank(depth, bb, price_tick, max_scan=250, max_rank=101):
    """Count populated L2 bid levels strictly above `price_tick`, plus 1 (1 = best bid or inside)."""
    if price_tick >= bb:
        return 1
    rank = 1
    stop = price_tick if (bb - price_tick) <= max_scan else (bb - max_scan)
    for t in range(bb, stop, -1):
        if depth.bid_qty_at_tick(t) > 0.0:
            rank += 1
            if rank >= max_rank:
                return max_rank
    return rank


@njit(cache=False)
def _ask_level_rank(depth, ba, price_tick, max_scan=250, max_rank=101):
    """Count populated L2 ask levels strictly below `price_tick`, plus 1 (1 = best ask or inside)."""
    if price_tick <= ba:
        return 1
    rank = 1
    stop = price_tick if (price_tick - ba) <= max_scan else (ba + max_scan)
    for t in range(ba, stop):
        if depth.ask_qty_at_tick(t) > 0.0:
            rank += 1
            if rank >= max_rank:
                return max_rank
    return rank


@njit(cache=False)
def run_asymmetric_glft_hbt(
    hbt,
    tick_size,
    order_qty,
    gamma=0.0015,
    max_units=8.0,
    step_ns=100_000_000,       # quote/cancel wakeup step (e.g. 100ms or 10ms)
    fit_step_ns=100_000_000,   # fixed 100ms bucket for rolling intensity/sigma fitting
    window_steps=6000,         # 600s = 10 min rolling fit window (in fit_step_ns units)
    refit_every=50,            # refit every 5s (50 * 100ms)
    grid_ticks=2.0,            # depth bin width in ticks
    max_bins=500,
    min_count=10,
    allow_inside=True,
    min_half_ticks=1.0,
    recorder=None,
    record_every=100,          # record state every 10s (100 * 100ms) when recorder is provided
    rank_sample_every=10,      # sample L2 buy/sell quote ranks every 1s (10 * 100ms)
    use_ref=False,             # True when asset 1 (e.g. HYPEUSDT) is loaded as fair-price anchor
    ref_tick_size=0.001,
    basis_tau_s=120.0,         # EMA time constant (seconds) for basis = mid_usdc - mid_ref
    quote_from_touch=False,    # True => anchor outside touch: fair - half_spr - db (<= bb) / fair + half_spr + da (>= ba)
    reprice_ticks=0,           # keep resting order if |order_tick - want_tick| <= reprice_ticks (> reprice_ticks triggers cancel)
):
    """Standard hftbacktest==2.4.4 @njit loop for single/dual-asset asymmetric-intensity GLFT."""
    step_s = step_ns * 1e-9
    fit_step_s = fit_step_ns * 1e-9
    sub_per_fit = max(1, int(round(fit_step_ns / step_ns)))
    dx_ring = np.zeros(window_steps, np.float64)
    bid_ring = np.zeros(window_steps, np.int32)
    ask_ring = np.zeros(window_steps, np.int32)
    pool_ring = np.zeros(window_steps, np.int32)
    bid_cnt = np.zeros(max_bins + 1, np.int64)
    ask_cnt = np.zeros(max_bins + 1, np.int64)
    pool_cnt = np.zeros(max_bins + 1, np.int64)

    # Real-time L2 level-rank histograms: index 1..100 = exact rank, 101 = >=101
    # [0]=live_bid, [1]=live_ask, [2]=q0_bid, [3]=q0_ask
    rank_hist = np.zeros((4, 102), np.int64)
    # Diff histogram for (bid_rank - ask_rank) clipped to [-50, +50] shifted by +50
    diff_hist = np.zeros((2, 101), np.int64)  # [0]=live_diff, [1]=q0_diff

    dx_i = dx_n = b_i = b_n = a_i = a_n = p_i = p_n = 0
    dx_s1 = dx_s2 = 0.0
    prev_mid = np.nan

    fitted = False
    half_b0 = half_a0 = skew_q = 0.0
    oid = 1
    sub_step = 0
    step = 0
    bucket_sell_pen = 0.0
    bucket_buy_pen = 0.0
    n_submits = 0
    n_cancels = 0
    max_abs_pos = 0.0

    # Optional cross-market EMA basis anchor: fair_usdc = mid_ref + EMA(mid_usdc - mid_ref)
    alpha_ema = 1.0 - math.exp(-step_s / basis_tau_s) if (use_ref and basis_tau_s > 0.0) else 0.0
    ema_basis = np.nan
    sum_basis_px = 0.0
    sum_abs_disloc_t = 0.0
    n_basis = 0

    # Fit & quote telemetry
    n_refits = 0
    n_fallback = 0
    sum_ab = sum_kb = sum_aa = sum_ka = sum_sig = 0.0
    sum_hb0 = sum_ha0 = sum_skew = 0.0
    sum_bid_dist_t = sum_ask_dist_t = 0.0
    n_bid_dist = n_ask_dist = 0

    while hbt.elapse(step_ns) == 0:
        hbt.clear_inactive_orders(0)
        depth = hbt.depth(0)
        bb = depth.best_bid_tick
        ba = depth.best_ask_tick
        if bb <= 0 or ba <= bb or ba >= 1_000_000_000:
            hbt.clear_last_trades(0)
            continue

        raw_mid = 0.5 * (bb + ba)
        if use_ref:
            rdepth = hbt.depth(1)
            rbb = rdepth.best_bid_tick
            rba = rdepth.best_ask_tick
            if rbb <= 0 or rba <= rbb or rba >= 1_000_000_000:
                hbt.clear_last_trades(0)
                continue
            mid_usdc_px = raw_mid * tick_size
            mid_ref_px = 0.5 * (rbb + rba) * ref_tick_size
            basis = mid_usdc_px - mid_ref_px
            if not math.isfinite(ema_basis):
                ema_basis = basis
            else:
                ema_basis = (1.0 - alpha_ema) * ema_basis + alpha_ema * basis
            mid = (mid_ref_px + ema_basis) / tick_size
            sum_basis_px += ema_basis
            sum_abs_disloc_t += abs(mid - raw_mid)
            n_basis += 1
        else:
            mid = raw_mid
        if math.isfinite(prev_mid):
            for tr in hbt.last_trades(0):
                px_t = tr.px / tick_size
                if (tr.ev & BUY_EVENT) == BUY_EVENT:
                    pen = px_t - prev_mid          # Market BUY -> hits ASK
                    if pen > bucket_buy_pen:
                        bucket_buy_pen = pen
                else:
                    pen = prev_mid - px_t          # Market SELL -> hits BID
                    if pen > bucket_sell_pen:
                        bucket_sell_pen = pen
        hbt.clear_last_trades(0)

        sub_step += 1
        is_fit_tick = (sub_step % sub_per_fit == 0)
        if is_fit_tick:
            if math.isfinite(prev_mid):
                dx_i, dx_n, dx_s1, dx_s2 = push_mid_change(dx_ring, dx_i, dx_n, dx_s1, dx_s2, mid - prev_mid)
            prev_mid = mid

            b_bin = int(math.floor(bucket_sell_pen / grid_ticks))
            a_bin = int(math.floor(bucket_buy_pen / grid_ticks))
            p_bin = b_bin if b_bin >= a_bin else a_bin
            b_i, b_n = push_depth(bid_ring, b_i, b_n, bid_cnt, b_bin)
            a_i, a_n = push_depth(ask_ring, a_i, a_n, ask_cnt, a_bin)
            p_i, p_n = push_depth(pool_ring, p_i, p_n, pool_cnt, p_bin)
            bucket_sell_pen = 0.0
            bucket_buy_pen = 0.0
            step += 1

            if recorder is not None and record_every > 0 and step % record_every == 0:
                recorder.record(hbt)

            if step >= window_steps and (step - window_steps) % refit_every == 0:
                sig = compute_sigma(dx_n, dx_s1, dx_s2, fit_step_s)
                ab, kb, okb = fit_side_intensity(bid_cnt, b_n, fit_step_s, grid_ticks, min_count, 3)
                aa, ka, oka = fit_side_intensity(ask_cnt, a_n, fit_step_s, grid_ticks, min_count, 3)
                used_fb = False
                if not (okb and oka):
                    ap, kp, okp = fit_side_intensity(pool_cnt, p_n, fit_step_s, grid_ticks, min_count, 3)
                    if okp:
                        used_fb = True
                        if not okb:
                            ab, kb, okb = 0.5 * ap, kp, True
                        if not oka:
                            aa, ka, oka = 0.5 * ap, kp, True
                if okb and oka and sig > 0.0:
                    half_b0, half_a0, skew_q = asymmetric_glft_coefficients(ab, kb, aa, ka, sig, gamma, 1.0)
                    fitted = True
                    n_refits += 1
                    if used_fb:
                        n_fallback += 1
                    sum_ab += ab; sum_kb += kb; sum_aa += aa; sum_ka += ka; sum_sig += sig
                    sum_hb0 += half_b0; sum_ha0 += half_a0; sum_skew += skew_q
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
        touch_off = 0.5 * (ba - bb) if quote_from_touch else 0.0
        want_b = int(math.floor(mid - touch_off - db))
        want_a = int(math.ceil(mid + touch_off + da))
        if quote_from_touch or not allow_inside:
            if want_b > bb:
                want_b = bb
            if want_a < ba:
                want_a = ba
        else:
            if want_b > ba - 1:
                want_b = ba - 1
            if want_a < bb + 1:
                want_a = bb + 1
        if want_b >= want_a:
            want_b = bb
            want_a = ba

        # Sample real-time L2 buy/sell level ranks
        if is_fit_tick and rank_sample_every > 0 and step % rank_sample_every == 0:
            # 1) Pure q=0 asymmetric quote level ranks
            q0_b = int(math.floor(mid - touch_off - max(min_half_ticks, half_b0)))
            q0_a = int(math.ceil(mid + touch_off + max(min_half_ticks, half_a0)))
            if quote_from_touch or not allow_inside:
                if q0_b > bb:
                    q0_b = bb
                if q0_a < ba:
                    q0_a = ba
            else:
                if q0_b > ba - 1:
                    q0_b = ba - 1
                if q0_a < bb + 1:
                    q0_a = bb + 1
            r_q0_b = _bid_level_rank(depth, bb, q0_b)
            r_q0_a = _ask_level_rank(depth, ba, q0_a)
            rank_hist[2, r_q0_b] += 1
            rank_hist[3, r_q0_a] += 1
            d_q0 = max(-50, min(50, r_q0_b - r_q0_a))
            diff_hist[1, d_q0 + 50] += 1

            # 2) Live quoted level ranks (with inventory skew q)
            r_b = 0
            r_a = 0
            if allow_b and want_b > 0:
                r_b = _bid_level_rank(depth, bb, want_b)
                rank_hist[0, r_b] += 1
                sum_bid_dist_t += float(bb - want_b)
                n_bid_dist += 1
            if allow_a and want_a > 0:
                r_a = _ask_level_rank(depth, ba, want_a)
                rank_hist[1, r_a] += 1
                sum_ask_dist_t += float(want_a - ba)
                n_ask_dist += 1
            if r_b > 0 and r_a > 0:
                d_lv = max(-50, min(50, r_b - r_a))
                diff_hist[0, d_lv + 50] += 1

        have_b = False
        have_a = False
        vals = hbt.orders(0).values()
        while vals.has_next():
            o = vals.get()
            if o.side == BUY:
                if allow_b and abs(o.price_tick - want_b) <= reprice_ticks and not have_b:
                    have_b = True
                elif o.cancellable:
                    hbt.cancel(0, o.order_id, False)
                    n_cancels += 1
            elif o.side == SELL:
                if allow_a and abs(o.price_tick - want_a) <= reprice_ticks and not have_a:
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
    fit_means = np.array([
        float(n_refits),
        float(n_fallback),
        sum_ab / n_refits if n_refits > 0 else 0.0,
        sum_kb / n_refits if n_refits > 0 else 0.0,
        sum_aa / n_refits if n_refits > 0 else 0.0,
        sum_ka / n_refits if n_refits > 0 else 0.0,
        sum_sig / n_refits if n_refits > 0 else 0.0,
        sum_hb0 / n_refits if n_refits > 0 else 0.0,
        sum_ha0 / n_refits if n_refits > 0 else 0.0,
        sum_skew / n_refits if n_refits > 0 else 0.0,
        sum_bid_dist_t / n_bid_dist if n_bid_dist > 0 else 0.0,
        sum_ask_dist_t / n_ask_dist if n_ask_dist > 0 else 0.0,
        sum_basis_px / n_basis if n_basis > 0 else 0.0,
        sum_abs_disloc_t / n_basis if n_basis > 0 else 0.0,
    ], dtype=np.float64)
    return (
        equity, st.position, st.trading_value, st.fee, st.num_trades,
        max_abs_pos, n_submits, n_cancels, rank_hist, diff_hist, fit_means,
    )


def summarize_rank_hist(hist_1d: np.ndarray) -> dict:
    """Compute exact mean, quantiles, and top-level shares from a 1..101 rank histogram."""
    ranks = np.arange(len(hist_1d), dtype=np.float64)
    tot = int(np.sum(hist_1d))
    if tot == 0:
        return {"count": 0}
    cdf = np.cumsum(hist_1d) / float(tot)
    q = lambda p: int(np.searchsorted(cdf, p))
    return {
        "count": tot,
        "mean": round(float(np.sum(ranks * hist_1d) / tot), 2),
        "p10": q(0.10),
        "p25": q(0.25),
        "p50": q(0.50),
        "p75": q(0.75),
        "p90": q(0.90),
        "rank1_pct": round(float(100.0 * hist_1d[1] / tot), 2),
        "le3_pct": round(float(100.0 * np.sum(hist_1d[1:4]) / tot), 2),
        "le5_pct": round(float(100.0 * np.sum(hist_1d[1:6]) / tot), 2),
        "le10_pct": round(float(100.0 * np.sum(hist_1d[1:11]) / tot), 2),
    }


def summarize_diff_hist(diff_1d: np.ndarray) -> dict:
    """Compute (bid_rank - ask_rank) asymmetry summary from [-50, +50] histogram."""
    vals = np.arange(-50, 51, dtype=np.float64)
    tot = int(np.sum(diff_1d))
    if tot == 0:
        return {"count": 0}
    cdf = np.cumsum(diff_1d) / float(tot)
    q = lambda p: int(np.searchsorted(cdf, p)) - 50
    return {
        "count": tot,
        "mean": round(float(np.sum(vals * diff_1d) / tot), 2),
        "mean_abs": round(float(np.sum(np.abs(vals) * diff_1d) / tot), 2),
        "p10": q(0.10),
        "p50": q(0.50),
        "p90": q(0.90),
        "bid_deeper_pct": round(float(100.0 * np.sum(diff_1d[51:]) / tot), 2),
        "equal_pct": round(float(100.0 * diff_1d[50] / tot), 2),
        "ask_deeper_pct": round(float(100.0 * np.sum(diff_1d[:50]) / tot), 2),
    }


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
    recorder_capacity=100_000,
    resample="5m",
    trading_days_per_year=365,
    ref_npz_paths=None,
    ref_tick_size=None,
    ref_lot_size=None,
    basis_tau_s=120.0,
    step_ms=100.0,
    quote_from_touch=False,
    reprice_ticks=0,
):
    """One-call Kaggle / offline backtest helper for converted hftbacktest `.npz` files."""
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
    assets = [asset]
    use_ref = bool(ref_npz_paths)
    r_tick = float(ref_tick_size) if ref_tick_size is not None else float(tick_size)
    r_lot = float(ref_lot_size) if ref_lot_size is not None else float(lot_size)
    if use_ref:
        ref_asset = (
            BacktestAsset()
            .data(list(ref_npz_paths) if isinstance(ref_npz_paths, (list, tuple)) else [ref_npz_paths])
            .linear_asset(1.0)
            .constant_order_latency(latency_ns, latency_ns)
            .risk_adverse_queue_model()
            .no_partial_fill_exchange()
            .trading_value_fee_model(maker_fee, taker_fee)
            .tick_size(r_tick)
            .lot_size(r_lot)
        )
        assets.append(ref_asset)
    hbt = HashMapMarketDepthBacktest(assets)
    recorder = Recorder(len(assets), recorder_capacity) if record_every > 0 else None
    (
        equity, position, trading_value, fee, num_trades,
        max_abs_pos, submits, cancels, rank_hist, diff_hist, fm,
    ) = run_asymmetric_glft_hbt(
        hbt, tick_size=tick_size, order_qty=order_qty, gamma=gamma,
        max_units=max_units, grid_ticks=grid_ticks, allow_inside=allow_inside,
        recorder=recorder.recorder if recorder is not None else None,
        record_every=record_every,
        step_ns=int(round(step_ms * 1_000_000)),
        use_ref=use_ref,
        ref_tick_size=r_tick,
        basis_tau_s=basis_tau_s,
        quote_from_touch=quote_from_touch,
        reprice_ticks=int(reprice_ticks),
    )
    hbt.close()

    out = {
        "equity": float(equity),
        "position": float(position),
        "trading_value": float(trading_value),
        "fee": float(fee),
        "num_trades": int(num_trades),
        "max_abs_pos": float(max_abs_pos),
        "submits": int(submits),
        "cancels": int(cancels),
        "bps_per_turnover": round(1e4 * float(equity) / float(trading_value), 4) if trading_value > 0 else 0.0,
        "fit_means": {
            "refits": int(fm[0]),
            "fallback": int(fm[1]),
            "A_b": round(float(fm[2]), 5),
            "k_b": round(float(fm[3]), 6),
            "A_a": round(float(fm[4]), 5),
            "k_a": round(float(fm[5]), 6),
            "sigma": round(float(fm[6]), 3),
            "half_b0_ticks": round(float(fm[7]), 3),
            "half_a0_ticks": round(float(fm[8]), 3),
            "skew_q_ticks": round(float(fm[9]), 3),
            "live_bid_dist_from_bb_ticks": round(float(fm[10]), 2),
            "live_ask_dist_from_ba_ticks": round(float(fm[11]), 2),
            "mean_ema_basis_px": round(float(fm[12]), 6),
            "mean_abs_anchor_disloc_ticks": round(float(fm[13]), 3),
        },
        "level_ranks": {
            "live_bid": summarize_rank_hist(rank_hist[0]),
            "live_ask": summarize_rank_hist(rank_hist[1]),
            "live_diff_bid_minus_ask": summarize_diff_hist(diff_hist[0]),
            "q0_bid": summarize_rank_hist(rank_hist[2]),
            "q0_ask": summarize_rank_hist(rank_hist[3]),
            "q0_diff_bid_minus_ask": summarize_diff_hist(diff_hist[1]),
        },
    }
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


def _stats_to_dicts(stats_obj) -> list[dict]:
    rows = []
    for row in stats_obj.summary().to_dicts():
        clean = {}
        for k, v in row.items():
            if hasattr(v, "isoformat"):
                clean[k] = v.isoformat()
            elif isinstance(v, (np.floating, float)):
                clean[k] = None if not math.isfinite(v) else round(float(v), 6)
            else:
                clean[k] = v
        rows.append(clean)
    return rows


def _downsample_1m(rec) -> dict:
    import polars as pl
    df = pl.DataFrame({
        "ts_ns": rec["timestamp"],
        "price": rec["price"],
        "position": rec["position"],
        "balance": rec["balance"],
        "fee": rec["fee"],
    }).with_columns([
        pl.from_epoch("ts_ns", time_unit="ns").alias("dt"),
        (pl.col("balance") + pl.col("position") * pl.col("price") - pl.col("fee")).alias("eq"),
        (pl.col("balance") + pl.col("position") * pl.col("price")).alias("eq_g"),
    ]).sort("dt")
    df_1m = df.group_by_dynamic("dt", every="1m").agg([
        pl.col("ts_ns").last().alias("ts_ns"),
        pl.col("price").last().alias("price"),
        pl.col("position").last().alias("position"),
        pl.col("eq").last().alias("eq"),
        pl.col("eq_g").last().alias("eq_g"),
    ])
    return {
        "t_s": [int(x // 1_000_000_000) for x in df_1m["ts_ns"].to_list()],
        "px": [round(float(x), 4) for x in df_1m["price"].to_list()],
        "pos": [round(float(x), 4) for x in df_1m["position"].to_list()],
        "eq": [round(float(x), 4) for x in df_1m["eq"].to_list()],
        "eq_g": [round(float(x), 4) for x in df_1m["eq_g"].to_list()],
    }


def _cli():
    ap = argparse.ArgumentParser(description="Run 09_asymmetric_glft_base on converted hftbacktest .npz files")
    ap.add_argument("--npz-dir", type=Path, default=None, help="Directory containing sorted *.npz files")
    ap.add_argument("--symbol", default="HYPEUSDC")
    ap.add_argument("--tick-size", type=float, default=0.001)
    ap.add_argument("--lot-size", type=float, default=0.01)
    ap.add_argument("--order-qty", type=float, default=0.16)
    ap.add_argument("--gamma", type=float, default=0.0015)
    ap.add_argument("--max-units", type=float, default=8.0)
    ap.add_argument("--grid-ticks", type=float, default=2.0)
    ap.add_argument("--maker-fee", type=float, default=0.0)
    ap.add_argument("--taker-fee", type=float, default=0.0005)
    ap.add_argument("--latency-ms", type=float, default=1.0)
    ap.add_argument("--ref-symbol", default="", help="Optional reference leader symbol (e.g. HYPEUSDT)")
    ap.add_argument("--ref-tick-size", type=float, default=None)
    ap.add_argument("--basis-tau", type=float, default=120.0, help="EMA time constant in seconds for basis")
    ap.add_argument("--step-ms", type=float, default=100.0, help="Quote/cancel wakeup cadence in ms (e.g. 100 or 10)")
    ap.add_argument("--no-inside", action="store_true", help="Disable quoting inside best_bid/best_ask")
    ap.add_argument("--quote-from-touch", action="store_true", help="Quote outside best_bid/best_ask: fair - half_spr - db / fair + half_spr + da")
    ap.add_argument("--reprice-ticks", type=int, default=0, help="Deadband in ticks: cancel/reprice only when |order - want| > reprice_ticks")
    ap.add_argument("--resample", default="5m")
    ap.add_argument("--out-json", type=Path, default=Path("report.json"))
    args = ap.parse_args()

    if args.npz_dir is None:
        # Pure-math self-test (no hftbacktest needed)
        a, k, sig, g = 1.5, 0.25, 2.0, 0.05
        hb, ha, sk = asymmetric_glft_coefficients(a, k, a, k, sig, g, 1.0)
        c1 = math.log(1.0 + g / k) / g
        c2 = math.sqrt(g / (2.0 * a * k) * (1.0 + g / k) ** (k / g + 1.0))
        assert abs(hb - (c1 + 0.5 * sig * c2)) < 1e-12 and abs(ha - hb) < 1e-12 and abs(sk - sig * c2) < 1e-12
        hb2, ha2, _ = asymmetric_glft_coefficients(0.55, 0.0969, 0.3134, 0.0928, 27.1, 0.01, 1.0)
        assert hb2 > ha2, (hb2, ha2)
        print(f"SLIM ASYMMETRIC GLFT OK | HAS_HBT={HAS_HBT} | HYPE q=0: db={hb2:.2f}t, da={ha2:.2f}t")
        return

    sym_lo = args.symbol.lower()
    npz_files = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_lo in p.name.lower())
    if not npz_files:
        npz_files = sorted(str(p) for p in args.npz_dir.rglob("*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No .npz files found under {args.npz_dir}")

    ref_npz_files = None
    if args.ref_symbol.strip():
        ref_lo = args.ref_symbol.strip().lower()
        ref_npz_files = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_lo in p.name.lower())
        if not ref_npz_files:
            raise FileNotFoundError(f"No reference .npz files matching {args.ref_symbol} under {args.npz_dir}")
        print(f"Loaded ref anchor {args.ref_symbol.upper()}: {len(ref_npz_files)} npz files | basis_tau={args.basis_tau}s", flush=True)

    print(f"Running 09_asymmetric_glft_base on {args.symbol} | {len(npz_files)} npz files | gamma={args.gamma} | ref={args.ref_symbol or 'none'}", flush=True)
    res = run_backtest_from_npz(
        npz_paths=npz_files,
        tick_size=args.tick_size,
        lot_size=args.lot_size,
        order_qty=args.order_qty,
        gamma=args.gamma,
        max_units=args.max_units,
        grid_ticks=args.grid_ticks,
        maker_fee=args.maker_fee,
        taker_fee=args.taker_fee,
        latency_ns=int(args.latency_ms * 1_000_000),
        allow_inside=not args.no_inside,
        resample=args.resample,
        ref_npz_paths=ref_npz_files,
        ref_tick_size=args.ref_tick_size,
        basis_tau_s=args.basis_tau,
        step_ms=args.step_ms,
        quote_from_touch=args.quote_from_touch,
        reprice_ticks=args.reprice_ticks,
    )
    stats_obj = res.pop("stats", None)
    rec = res.pop("record", None)

    report = {
        "status": "complete",
        "config": {
            "symbol": args.symbol.upper(),
            "ref_symbol": args.ref_symbol.upper() if args.ref_symbol.strip() else "",
            "basis_tau_s": args.basis_tau if args.ref_symbol.strip() else None,
            "allow_inside": (not args.no_inside) and (not args.quote_from_touch),
            "quote_from_touch": args.quote_from_touch,
            "reprice_ticks": args.reprice_ticks,
            "num_npz_files": len(npz_files),
            "tick_size": args.tick_size,
            "lot_size": args.lot_size,
            "order_qty": args.order_qty,
            "gamma": args.gamma,
            "max_units": args.max_units,
            "grid_ticks": args.grid_ticks,
            "maker_fee": args.maker_fee,
            "taker_fee": args.taker_fee,
            "step_ms": args.step_ms,
            "latency_ms": args.latency_ms,
            "resample": args.resample,
        },
        "summary": res,
        "hftbacktest_stats": _stats_to_dicts(stats_obj) if stats_obj is not None else [],
        "series_1m": _downsample_1m(rec) if rec is not None else {},
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SUMMARY:", json.dumps({k: v for k, v in res.items() if k != "level_ranks"}, indent=2))
    print("LEVEL_RANKS:", json.dumps(res["level_ranks"], indent=2))
    if stats_obj is not None:
        print(stats_obj.summary())
    print(f"WROTE REPORT: {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)


if __name__ == "__main__":
    _cli()
