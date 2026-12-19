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
def push_depth_z(ring, idx, filled, counts, depth_bin):
    """0-indexed rolling cumulative counts[j] = #{steps: depth >= j} for j >= 0; depth_bin == -1 means no hit."""
    n = ring.shape[0]
    d = max(-1, min(depth_bin, counts.shape[0] - 1))
    if filled == n:
        old = ring[idx]
        if old >= 0:
            for j in range(0, old + 1):
                counts[j] -= 1
    else:
        filled += 1
    ring[idx] = d
    if d >= 0:
        for j in range(0, d + 1):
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
def fit_side_intensity(counts, n_steps, step_s, grid_ticks, min_count=10, min_bins=3, equal_weight=False, include_zero=False):
    """Fit one side's lambda(d) = A * exp(-k * d) via Poisson hazard inversion (WLS w=c_j or equal-weight OLS)."""
    if n_steps <= 0 or step_s <= 0.0 or grid_ticks <= 0.0:
        return 0.0, 0.0, 0.0, False
    sw = sx = sy = sxx = sxy = 0.0
    m = 0
    max_x = 0.0
    start_j = 0 if include_zero else 1
    for j in range(start_j, counts.shape[0]):
        c = counts[j]
        if c < min_count:
            break
        p = min(float(c) / float(n_steps), 0.9999)
        x = float(j) * grid_ticks
        y = math.log(-math.log(1.0 - p) / step_s)
        w = 1.0 if equal_weight else float(c)
        sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y
        m += 1
        max_x = x
    den = sw * sxx - sx * sx
    if m < min_bins or den <= 0.0:
        return 0.0, 0.0, max_x, False
    slope = (sw * sxy - sx * sy) / den
    k = -slope
    if not (k > 1e-6 and math.isfinite(k)):
        return 0.0, 0.0, max_x, False
    a = math.exp((sy - slope * sx) / sw)
    return (a, k, max_x, True) if (a > 0.0 and math.isfinite(a)) else (0.0, 0.0, max_x, False)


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
    window_steps=6000,         # rolling fit window (in fit_step_ns units; 6000=10m, 72000=2h)
    refit_every=50,            # refit every 5s (50 * 100ms)
    grid_ticks=2.0,            # depth bin width in ticks
    max_bins=500,
    min_count=10,
    min_bins=3,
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
    equal_weight=False,        # False = original WLS (w=c_j); True = equal-weight OLS (w=1)
    warmup_steps=6000,         # start fitting once >= warmup_steps (growing window up to window_steps)
    fit_from_touch=False,      # True => measure trade penetration strictly outward from bid/ask touch anchor
    include_zero=False,        # True => include 0-tick (exact touch hit) as the first regression point (x=0)
):
    """Standard hftbacktest==2.4.4 @njit loop for single/dual-asset asymmetric-intensity GLFT."""
    step_s = step_ns * 1e-9
    fit_step_s = fit_step_ns * 1e-9
    sub_per_fit = max(1, int(round(fit_step_ns / step_ns)))
    eff_warmup = warmup_steps if warmup_steps < window_steps else window_steps
    dx_ring = np.zeros(window_steps, np.float64)
    init_val = -1 if include_zero else 0
    bid_ring = np.full(window_steps, init_val, np.int32)
    ask_ring = np.full(window_steps, init_val, np.int32)
    pool_ring = np.full(window_steps, init_val, np.int32)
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
    prev_bid_anchor = np.nan
    prev_ask_anchor = np.nan

    fitted = False
    half_b0 = half_a0 = skew_q = 0.0
    oid = 1
    sub_step = 0
    step = 0
    bucket_sell_pen = -1e18
    bucket_buy_pen = -1e18
    n_submits = 0
    n_cancels = 0
    max_abs_pos = 0.0

    # Optional cross-market EMA basis anchor: fair_usdc = mid_ref + EMA(mid_usdc - mid_ref)
    alpha_ema = 1.0 - math.exp(-step_s / basis_tau_s) if (use_ref and basis_tau_s > 0.0) else 0.0
    ema_basis = np.nan
    sum_basis_px = 0.0
    sum_abs_disloc_t = 0.0
    n_basis = 0

    # Fit & health telemetry
    n_fit_attempts = 0
    n_fit_both_ok = 0
    n_refits = 0
    n_fallback = 0
    sum_ab = sum_kb = sum_aa = sum_ka = sum_sig = 0.0
    sum_hb0 = sum_ha0 = sum_skew = 0.0
    sum_maxd_b = sum_maxd_a = 0.0
    sum_exit_q1 = sum_q_zero = 0.0
    n_q_zero = 0
    sum_bid_dist_t = sum_ask_dist_t = 0.0
    n_bid_dist = n_ask_dist = 0
    steps_active = 0
    steps_cap_long = 0
    steps_cap_short = 0
    in_pos = False
    pos_start_step = 0
    sum_hold_steps = 0
    n_hold_episodes = 0
    max_hold_steps = 0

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
            b_ref = prev_bid_anchor if fit_from_touch else prev_mid
            a_ref = prev_ask_anchor if fit_from_touch else prev_mid
            for tr in hbt.last_trades(0):
                px_t = tr.px / tick_size
                if (tr.ev & BUY_EVENT) == BUY_EVENT:
                    pen = px_t - a_ref          # Market BUY -> hits ASK
                    if pen > bucket_buy_pen:
                        bucket_buy_pen = pen
                else:
                    pen = b_ref - px_t          # Market SELL -> hits BID
                    if pen > bucket_sell_pen:
                        bucket_sell_pen = pen
        hbt.clear_last_trades(0)

        sub_step += 1
        is_fit_tick = (sub_step % sub_per_fit == 0)
        if is_fit_tick:
            if math.isfinite(prev_mid):
                dx_i, dx_n, dx_s1, dx_s2 = push_mid_change(dx_ring, dx_i, dx_n, dx_s1, dx_s2, mid - prev_mid)
            prev_mid = mid
            half_spr_t = 0.5 * (ba - bb)
            ba_cand = mid - half_spr_t
            aa_cand = mid + half_spr_t
            prev_bid_anchor = ba_cand if ba_cand < float(bb) else float(bb)
            prev_ask_anchor = aa_cand if aa_cand > float(ba) else float(ba)

            if include_zero:
                b_bin = int(math.floor((bucket_sell_pen + 1e-9) / grid_ticks)) if bucket_sell_pen >= -1e-9 else -1
                a_bin = int(math.floor((bucket_buy_pen + 1e-9) / grid_ticks)) if bucket_buy_pen >= -1e-9 else -1
                p_bin = b_bin if b_bin >= a_bin else a_bin
                b_i, b_n = push_depth_z(bid_ring, b_i, b_n, bid_cnt, b_bin)
                a_i, a_n = push_depth_z(ask_ring, a_i, a_n, ask_cnt, a_bin)
                p_i, p_n = push_depth_z(pool_ring, p_i, p_n, pool_cnt, p_bin)
            else:
                b_bin = int(math.floor(bucket_sell_pen / grid_ticks)) if bucket_sell_pen > 0.0 else 0
                a_bin = int(math.floor(bucket_buy_pen / grid_ticks)) if bucket_buy_pen > 0.0 else 0
                p_bin = b_bin if b_bin >= a_bin else a_bin
                b_i, b_n = push_depth(bid_ring, b_i, b_n, bid_cnt, b_bin)
                a_i, a_n = push_depth(ask_ring, a_i, a_n, ask_cnt, a_bin)
                p_i, p_n = push_depth(pool_ring, p_i, p_n, pool_cnt, p_bin)
            bucket_sell_pen = -1e18
            bucket_buy_pen = -1e18
            step += 1

            if recorder is not None and record_every > 0 and step % record_every == 0:
                recorder.record(hbt)

            if step >= eff_warmup and (step - eff_warmup) % refit_every == 0:
                n_fit_attempts += 1
                sig = compute_sigma(dx_n, dx_s1, dx_s2, fit_step_s)
                ab, kb, mdb, okb = fit_side_intensity(bid_cnt, b_n, fit_step_s, grid_ticks, min_count, min_bins, equal_weight, include_zero)
                aa, ka, mda, oka = fit_side_intensity(ask_cnt, a_n, fit_step_s, grid_ticks, min_count, min_bins, equal_weight, include_zero)
                sum_maxd_b += mdb
                sum_maxd_a += mda
                used_fb = False
                if okb and oka:
                    n_fit_both_ok += 1
                else:
                    ap, kp, _, okp = fit_side_intensity(pool_cnt, p_n, fit_step_s, grid_ticks, min_count, min_bins, equal_weight, include_zero)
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
                    ex1 = 0.5 * ((half_a0 - skew_q) + (half_b0 - skew_q))
                    sum_exit_q1 += ex1
                    if skew_q > 1e-12:
                        sum_q_zero += (0.5 * (half_b0 + half_a0)) / skew_q
                        n_q_zero += 1
        if not fitted:
            continue

        pos = hbt.position(0)
        if abs(pos) > max_abs_pos:
            max_abs_pos = abs(pos)
        q = pos / order_qty

        if is_fit_tick:
            steps_active += 1
            if q >= max_units - 0.5:
                steps_cap_long += 1
            elif q <= -max_units + 0.5:
                steps_cap_short += 1
            has_pos = abs(q) >= 0.5
            if has_pos and not in_pos:
                in_pos = True
                pos_start_step = step
            elif not has_pos and in_pos:
                dur = step - pos_start_step
                sum_hold_steps += dur
                n_hold_episodes += 1
                if dur > max_hold_steps:
                    max_hold_steps = dur
                in_pos = False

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

    if in_pos:
        dur = step - pos_start_step
        sum_hold_steps += dur
        n_hold_episodes += 1
        if dur > max_hold_steps:
            max_hold_steps = dur

    if recorder is not None:
        recorder.record(hbt)
    st = hbt.state_values(0)
    end_d = hbt.depth(0)
    end_mid = 0.5 * (end_d.best_bid_tick + end_d.best_ask_tick) * tick_size
    equity = st.balance + st.position * end_mid - st.fee
    cap_l_pct = 100.0 * steps_cap_long / steps_active if steps_active > 0 else 0.0
    cap_s_pct = 100.0 * steps_cap_short / steps_active if steps_active > 0 else 0.0
    mean_hold_s = (sum_hold_steps / n_hold_episodes) * fit_step_s if n_hold_episodes > 0 else 0.0
    max_hold_s = max_hold_steps * fit_step_s
    fit_ok_pct = 100.0 * n_fit_both_ok / n_fit_attempts if n_fit_attempts > 0 else 0.0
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
        fit_ok_pct,
        sum_maxd_b / n_fit_attempts if n_fit_attempts > 0 else 0.0,
        sum_maxd_a / n_fit_attempts if n_fit_attempts > 0 else 0.0,
        sum_exit_q1 / n_refits if n_refits > 0 else 0.0,
        sum_q_zero / n_q_zero if n_q_zero > 0 else 0.0,
        cap_l_pct,
        cap_s_pct,
        mean_hold_s,
        max_hold_s,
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


def infer_tick_size(npz_path: str, fallback: float) -> float:
    arr = np.load(npz_path)["data"]
    px = arr["px"]
    px = px[(px > 0.0) & np.isfinite(px)]
    if len(px) < 10:
        return fallback
    uniq = np.unique(px)
    if len(uniq) < 2:
        return fallback
    for exp in range(2, -10, -1):
        cand = 10.0 ** exp
        scaled = uniq / cand
        if np.all(np.abs(scaled - np.round(scaled)) < 1e-4):
            return cand
    return fallback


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
    window_steps=6000,
    warmup_steps=6000,
    max_bins=500,
    min_count=10,
    min_bins=3,
    equal_weight=False,
    fit_from_touch=False,
    include_zero=False,
    min_half_ticks=1.0,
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
        min_half_ticks=float(min_half_ticks),
        recorder=recorder.recorder if recorder is not None else None,
        record_every=record_every,
        step_ns=int(round(step_ms * 1_000_000)),
        use_ref=use_ref,
        ref_tick_size=r_tick,
        basis_tau_s=basis_tau_s,
        quote_from_touch=quote_from_touch,
        reprice_ticks=int(reprice_ticks),
        window_steps=int(window_steps),
        warmup_steps=int(warmup_steps),
        max_bins=int(max_bins),
        min_count=int(min_count),
        min_bins=int(min_bins),
        equal_weight=bool(equal_weight),
        fit_from_touch=bool(fit_from_touch),
        include_zero=bool(include_zero),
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
            "fit_ok_pct": round(float(fm[14]), 2),
            "max_d_b_ticks": round(float(fm[15]), 3),
            "max_d_a_ticks": round(float(fm[16]), 3),
            "exit_q1_ticks": round(float(fm[17]), 3),
            "q_zero": round(float(fm[18]), 2),
            "cap_long_pct": round(float(fm[19]), 2),
            "cap_short_pct": round(float(fm[20]), 2),
            "mean_hold_min": round(float(fm[21]) / 60.0, 2),
            "max_hold_min": round(float(fm[22]) / 60.0, 2),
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
    ap.add_argument("--window-steps", type=int, default=6000, help="Rolling fit window in 100ms steps (6000=10m, 72000=2h)")
    ap.add_argument("--warmup-steps", type=int, default=6000, help="Warmup before starting refits (100ms steps)")
    ap.add_argument("--equal-weight", action="store_true", help="Use equal-weight OLS (w=1) instead of WLS (w=c_j)")
    ap.add_argument("--fit-from-touch", action="store_true", help="Measure trade penetration strictly outward from bid/ask touch anchor")
    ap.add_argument("--include-zero", action="store_true", help="Include 0-tick touch hits as first regression point")
    ap.add_argument("--min-count", type=int, default=10, help="Min hits per depth bin to include in regression")
    ap.add_argument("--min-bins", type=int, default=3, help="Min depth bins required for valid regression")
    ap.add_argument("--sweep-fit-ab", action="store_true", help="Run pure-GLFT A/B (10m WLS vs 2h OLS across gamma_usdc) on comma-separated symbols")
    ap.add_argument("--sweep-touch-ab", action="store_true", help="Single-factor test on frozen B1 (2h OLS, g=1): C1 no-inside vs C2 quote-from-touch")
    ap.add_argument("--sweep-fit-touch", action="store_true", help="Single-factor test: add fit_from_touch on top of 2h OLS, g=1, quote_from_touch")
    ap.add_argument("--sweep-fit-touch-relaxed", action="store_true", help="Test relaxed thresholds (0-tick included, min_bins=2, min_count=3) on fit_from_touch")
    ap.add_argument("--sweep-coarse-min-half", action="store_true", help="Single-factor sweep of min_half_ticks on profitable coarse-tick baseline")
    ap.add_argument("--min-half-ticks", type=float, default=1.0, help="Lower clamp for per-side half-spread in ticks")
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

    if args.sweep_fit_ab or args.sweep_touch_ab or args.sweep_fit_touch or args.sweep_fit_touch_relaxed or args.sweep_coarse_min_half:
        import time
        LOT_SPECS = {
            "1000PEPEUSDC": 1.0, "ETHFIUSDC": 0.1, "CRVUSDC": 0.1,
            "TRXUSDC": 1.0, "WLFIUSDC": 1.0, "BIOUSDC": 1.0,
            "HYPEUSDC": 0.01, "TIAUSDC": 1.0, "PENGUUSDC": 1.0,
            "AAVEUSDC": 0.1, "ENAUSDC": 1.0, "BCHUSDC": 0.001,
            "HBARUSDC": 1.0, "ORDIUSDC": 0.1,
        }
        sym_list = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
        ref_list = [s.strip().upper() for s in args.ref_symbol.split(",") if s.strip()] if args.ref_symbol.strip() else []
        # (arm_name, window_steps, warmup_steps, equal_weight, gamma_usdc, allow_inside, quote_from_touch, fit_from_touch, min_count, min_bins, include_zero, min_half_ticks)
        if args.sweep_coarse_min_half:
            arms = [
                ("min_half_1.0",       72000, 6000, True, 1.0, False, False, False, 10, 3, False, 1.0),
                ("min_half_0.5",       72000, 6000, True, 1.0, False, False, False, 10, 3, False, 0.5),
                ("min_half_0.0",       72000, 6000, True, 1.0, False, False, False, 10, 3, False, 0.0),
                ("min_half_unbounded", 72000, 6000, True, 1.0, False, False, False, 10, 3, False, -10.0),
            ]
        elif args.sweep_fit_touch_relaxed:
            arms = [
                ("fit_touch_relaxed", 72000, 6000, True, 1.0, False, True, True, 3, 2, True, 1.0),
            ]
        elif args.sweep_fit_touch:
            arms = [
                ("fit_from_touch", 72000, 6000, True, 1.0, False, True, True, 10, 3, False, 1.0),
            ]
        elif args.sweep_touch_ab:
            arms = [
                ("C1_no_inside",       72000, 6000, True, 1.0, False, False, False, 10, 3, False, 1.0),
                ("C2_quote_from_touch", 72000, 6000, True, 1.0, False, True,  False, 10, 3, False, 1.0),
            ]
        else:
            arms = [
                ("A_10m_WLS_g10",  6000,  6000, False, 10.0, not args.no_inside, args.quote_from_touch, args.fit_from_touch, args.min_count, args.min_bins, args.include_zero, args.min_half_ticks),
                ("B1_2h_OLS_g1",  72000,  6000, True,   1.0, not args.no_inside, args.quote_from_touch, args.fit_from_touch, args.min_count, args.min_bins, args.include_zero, args.min_half_ticks),
                ("B2_2h_OLS_g5",  72000,  6000, True,   5.0, not args.no_inside, args.quote_from_touch, args.fit_from_touch, args.min_count, args.min_bins, args.include_zero, args.min_half_ticks),
                ("B3_2h_OLS_g10", 72000,  6000, True,  10.0, not args.no_inside, args.quote_from_touch, args.fit_from_touch, args.min_count, args.min_bins, args.include_zero, args.min_half_ticks),
            ]
        all_runs = []
        for idx, sym_u in enumerate(sym_list):
            ref_u = ref_list[idx] if idx < len(ref_list) else (sym_u[:-4] + "USDT" if sym_u.endswith("USDC") else "")
            f0 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_u.lower() in p.name.lower())
            f1 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_u.lower() in p.name.lower()) if ref_u else None
            if not f0:
                print(f"[SKIP] No .npz for {sym_u}", flush=True)
                continue
            t_sz = infer_tick_size(f0[0], args.tick_size)
            r_t_sz = infer_tick_size(f1[0], t_sz) if f1 else t_sz
            l_sz = LOT_SPECS.get(sym_u, args.lot_size)
            arr0 = np.load(f0[0])["data"]
            valid_px = arr0["px"][arr0["px"] > 0.0]
            first_px = float(valid_px[0]) if len(valid_px) > 0 else 1.0
            tick_bp = 1e4 * t_sz / first_px
            raw_qty = 10.0 / first_px
            o_qty = max(l_sz, round(round(raw_qty / l_sz) * l_sz, 8))
            notional = o_qty * first_px
            print(
                f"=== GLFT FIT [{sym_u}/{ref_u}] px0={first_px:.6g} tick={t_sz:g} ({tick_bp:.2f}bp) "
                f"qty={o_qty:g} (~${notional:.2f}) ===",
                flush=True,
            )
            for arm_name, w_steps, wu_steps, eq_w, g_usdc, allow_in, q_touch, f_touch, m_cnt, m_bins, inc_z, m_half in arms:
                t0 = time.time()
                grid_t = max(1.0, 0.5 / tick_bp) if f_touch else (0.5 / tick_bp)
                g_tick = float(gamma_from_usdc(g_usdc, notional, t_sz, first_px))
                res = run_backtest_from_npz(
                    npz_paths=f0, tick_size=t_sz, lot_size=l_sz, order_qty=o_qty,
                    gamma=g_tick, max_units=args.max_units,
                    grid_ticks=grid_t, max_bins=100,
                    min_count=m_cnt, min_bins=m_bins,
                    maker_fee=args.maker_fee, taker_fee=args.taker_fee,
                    latency_ns=int(args.latency_ms * 1_000_000),
                    allow_inside=allow_in,
                    min_half_ticks=m_half,
                    resample=args.resample,
                    ref_npz_paths=f1, ref_tick_size=r_t_sz, ref_lot_size=l_sz,
                    basis_tau_s=args.basis_tau, step_ms=args.step_ms,
                    quote_from_touch=q_touch, reprice_ticks=args.reprice_ticks,
                    window_steps=w_steps, warmup_steps=wu_steps, equal_weight=eq_w,
                    fit_from_touch=f_touch, include_zero=inc_z,
                )
                stats_obj = res.pop("stats", None)
                rec = res.pop("record", None)
                elapsed = round(time.time() - t0, 1)
                fm = res["fit_means"]
                row = {
                    "symbol": sym_u,
                    "ref_symbol": ref_u,
                    "arm": arm_name,
                    "window_min": round(w_steps * 0.1 / 60.0, 1),
                    "equal_weight": eq_w,
                    "gamma_usdc": g_usdc,
                    "allow_inside": allow_in,
                    "quote_from_touch": q_touch,
                    "fit_from_touch": f_touch,
                    "min_half_ticks": m_half,
                    "gamma_tick": round(g_tick, 8),
                    "tick_size": t_sz,
                    "tick_bp": round(tick_bp, 3),
                    "first_px": round(first_px, 7),
                    "order_qty": o_qty,
                    "elapsed_s": elapsed,
                    "summary": res,
                    "health_bp": {
                        "fit_ok_pct": fm["fit_ok_pct"],
                        "max_d_b_bp": round(fm["max_d_b_ticks"] * tick_bp, 2),
                        "max_d_a_bp": round(fm["max_d_a_ticks"] * tick_bp, 2),
                        "inv_kb_bp": round(tick_bp / fm["k_b"], 2) if fm["k_b"] > 0 else None,
                        "inv_ka_bp": round(tick_bp / fm["k_a"], 2) if fm["k_a"] > 0 else None,
                        "half_b0_bp": round(fm["half_b0_ticks"] * tick_bp, 2),
                        "half_a0_bp": round(fm["half_a0_ticks"] * tick_bp, 2),
                        "skew_q_bp": round(fm["skew_q_ticks"] * tick_bp, 2),
                        "exit_q1_bp": round(fm["exit_q1_ticks"] * tick_bp, 2),
                        "q_zero": fm["q_zero"],
                        "cap_long_pct": fm["cap_long_pct"],
                        "cap_short_pct": fm["cap_short_pct"],
                        "mean_hold_min": fm["mean_hold_min"],
                        "max_hold_min": fm["max_hold_min"],
                        "rank1_bid_pct": res["level_ranks"]["live_bid"].get("rank1_pct"),
                        "rank_bid_mean": res["level_ranks"]["live_bid"].get("mean"),
                    },
                    "hftbacktest_stats": _stats_to_dicts(stats_obj) if stats_obj is not None else [],
                    "series_1m": _downsample_1m(rec) if rec is not None else {},
                }
                all_runs.append(row)
                hb = row["health_bp"]
                print(
                    f"  [{sym_u} | {arm_name:14s}] eq={res['equity']:+7.2f} ({res['bps_per_turnover']:+6.2f}bp) "
                    f"trd={res['num_trades']:5d} | fitOK={hb['fit_ok_pct']:5.1f}% maxD={hb['max_d_b_bp']:4.1f}bp "
                    f"1/k={hb['inv_kb_bp']}bp hb0={hb['half_b0_bp']:4.1f}bp ex1={hb['exit_q1_bp']:+5.2f}bp "
                    f"qz={hb['q_zero']:4.1f} cap=({hb['cap_long_pct']:.1f}/{hb['cap_short_pct']:.1f}%) "
                    f"r1={hb['rank1_bid_pct']}% hold={hb['mean_hold_min']:.1f}m | {elapsed}s",
                    flush=True,
                )
        report = {
            "status": "complete",
            "mode": "sweep_fit_ab",
            "config": {
                "symbols": sym_list,
                "allow_inside": not args.no_inside,
                "quote_from_touch": args.quote_from_touch,
                "reprice_ticks": args.reprice_ticks,
                "basis_tau_s": args.basis_tau,
                "max_units": args.max_units,
            },
            "runs": all_runs,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"WROTE REPORT: {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)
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
        window_steps=args.window_steps,
        warmup_steps=args.warmup_steps,
        equal_weight=args.equal_weight,
        min_count=args.min_count,
        min_bins=args.min_bins,
        fit_from_touch=args.fit_from_touch,
        include_zero=args.include_zero,
        min_half_ticks=args.min_half_ticks,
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
