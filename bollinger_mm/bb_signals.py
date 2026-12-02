"""Strictly causal 1m/15m Bollinger, 15m Swing S/R, regime classifier & quote rules."""
import math
import numpy as np
from numba import njit

STEP_NS = 100_000_000
WARMUP = 6000
BB1_STEP_SAMPLES = 50
BB1_WIN = 240
BB15_STEP_SAMPLES = 600
BB15_WIN = 300
H15_WIN = 16
BARS_15M_MAX = 64
SR_MAX = 32
MIN_NS = 60_000_000_000
HOUR_NS = 3_600_000_000_000
MIN_LIFE_DEFAULT_NS = 15_000_000_000
STALE_HOLD_NS = 900_000_000_000
SR_BREAK_COOLDOWN_NS = 180_000_000_000
STOP_COOLDOWN_NS = 5_000_000_000
TRACK_SLOTS = 16

BB_DIAG_NAMES = (
    'decisions', 'basis_missing_skips', 'usdc_submits', 'usdc_kept_exact',
    'usdc_cancels', 'usdc_kept_hyst', 'total_trips', 'win_trips',
    'fills_outer_open', 'fills_mid_open', 'stale_scratch_steps',
    'adverse_scratch_steps', 'hard_stop_submits', 'sr_nudges',
    'reg_range_steps', 'reg_bull_steps', 'reg_bear_steps', 'reg_break_steps',
)


@njit(cache=False)
def _ring_mean_std(ring, fill):
    if fill <= 1:
        return (ring[0] if fill == 1 else np.nan), 0.0
    s = 0.0
    for i in range(fill):
        s += ring[i]
    mu = s / fill
    v = 0.0
    for i in range(fill):
        d = ring[i] - mu
        v += d * d
    var = v / fill
    return mu, (math.sqrt(var) if var > 0.0 else 0.0)


@njit(cache=False)
def _register_sr_level(px_arr, touches_arr, active_arr, lvl_px):
    if not (math.isfinite(lvl_px) and lvl_px > 0.0):
        return
    tol = lvl_px * 0.0020
    for i in range(SR_MAX):
        if active_arr[i] == 1 and abs(px_arr[i] - lvl_px) <= tol:
            t = touches_arr[i] + 1
            touches_arr[i] = t
            px_arr[i] = (px_arr[i] * (t - 1) + lvl_px) / t
            return
    for i in range(SR_MAX):
        if active_arr[i] == 0:
            px_arr[i] = lvl_px
            touches_arr[i] = 1
            active_arr[i] = 1
            return
    for i in range(SR_MAX - 1):
        px_arr[i] = px_arr[i + 1]
        touches_arr[i] = touches_arr[i + 1]
        active_arr[i] = active_arr[i + 1]
    px_arr[SR_MAX - 1] = lvl_px
    touches_arr[SR_MAX - 1] = 1
    active_arr[SR_MAX - 1] = 1


@njit(cache=False)
def _push_15m_bar_and_check_pivot(b15_hi, b15_lo, b15_cnt, hi_val, lo_val,
                                  sup_px, sup_touches, sup_active,
                                  res_px, res_touches, res_active):
    if b15_cnt < BARS_15M_MAX:
        b15_hi[b15_cnt] = hi_val
        b15_lo[b15_cnt] = lo_val
        b15_cnt += 1
    else:
        for i in range(BARS_15M_MAX - 1):
            b15_hi[i] = b15_hi[i + 1]
            b15_lo[i] = b15_lo[i + 1]
        b15_hi[BARS_15M_MAX - 1] = hi_val
        b15_lo[BARS_15M_MAX - 1] = lo_val

    if b15_cnt >= 5:
        k = b15_cnt - 3
        lk = b15_lo[k]
        if (lk <= b15_lo[k - 2] and lk <= b15_lo[k - 1]
                and lk <= b15_lo[k + 1] and lk <= b15_lo[k + 2]
                and (lk < b15_lo[k - 1] or lk < b15_lo[k + 1])):
            _register_sr_level(sup_px, sup_touches, sup_active, lk)
        hk = b15_hi[k]
        if (hk >= b15_hi[k - 2] and hk >= b15_hi[k - 1]
                and hk >= b15_hi[k + 1] and hk >= b15_hi[k + 2]
                and (hk > b15_hi[k - 1] or hk > b15_hi[k + 1])):
            _register_sr_level(res_px, res_touches, res_active, hk)
    return b15_cnt


@njit(cache=False)
def _check_sr_breaks(cur_u_px, sup_px, sup_active, res_px, res_active):
    broke_down = False
    broke_up = False
    for i in range(SR_MAX):
        if sup_active[i] == 1 and cur_u_px < sup_px[i] * (1.0 - 0.0020):
            sup_active[i] = 0
            broke_down = True
        if res_active[i] == 1 and cur_u_px > res_px[i] * (1.0 + 0.0020):
            res_active[i] = 0
            broke_up = True
    return broke_down, broke_up


@njit(cache=False)
def seed_bollinger_state(
    seed_close, seed_high, seed_low,
    bb1_ring, bb15_ring, mu15_hist, std15_hist,
    b15_hi, b15_lo, sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
):
    n = seed_close.shape[0]
    bb1_fill = bb1_idx = bb15_fill = bb15_idx = h15_fill = h15_idx = b15_cnt = 0
    if n <= 0:
        return bb1_fill, bb1_idx, bb15_fill, bb15_idx, h15_fill, h15_idx, b15_cnt

    start_1m = n - 20 if n > 20 else 0
    for i in range(start_1m, n):
        px = seed_close[i]
        if math.isfinite(px) and px > 0.0:
            for _ in range(12):
                bb1_ring[bb1_idx] = px
                bb1_idx = (bb1_idx + 1) % BB1_WIN
                if bb1_fill < BB1_WIN:
                    bb1_fill += 1

    start_15m = n - 320 if n > 320 else 0
    for i in range(start_15m, n):
        px = seed_close[i]
        if math.isfinite(px) and px > 0.0:
            bb15_ring[bb15_idx] = px
            bb15_idx = (bb15_idx + 1) % BB15_WIN
            if bb15_fill < BB15_WIN:
                bb15_fill += 1
            if bb15_fill >= 60:
                mu15, std15 = _ring_mean_std(bb15_ring, bb15_fill)
                mu15_hist[h15_idx] = mu15
                std15_hist[h15_idx] = std15
                h15_idx = (h15_idx + 1) % H15_WIN
                if h15_fill < H15_WIN:
                    h15_fill += 1

    n_groups = n // 15
    rem = n - n_groups * 15
    for g in range(n_groups):
        i0 = rem + g * 15
        hi_g = seed_high[i0]
        lo_g = seed_low[i0]
        for j in range(1, 15):
            if seed_high[i0 + j] > hi_g:
                hi_g = seed_high[i0 + j]
            if seed_low[i0 + j] < lo_g:
                lo_g = seed_low[i0 + j]
        b15_cnt = _push_15m_bar_and_check_pivot(
            b15_hi, b15_lo, b15_cnt, hi_g, lo_g,
            sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
        )
        _check_sr_breaks(seed_close[i0 + 14], sup_px, sup_active, res_px, res_active)

    return bb1_fill, bb1_idx, bb15_fill, bb15_idx, h15_fill, h15_idx, b15_cnt


@njit(cache=False)
def classify_15m_regime(z_15m, slope_15m, bw_ratio_15m):
    if z_15m > 1.95 and bw_ratio_15m > 1.08:
        return 3
    if z_15m < -1.95 and bw_ratio_15m > 1.08:
        return -3
    if slope_15m > 0.25 and 0.0 <= z_15m <= 1.95:
        return 1
    if slope_15m < -0.25 and -1.95 <= z_15m <= 0.0:
        return -1
    return 0


@njit(cache=False)
def apply_sr_nudge(is_buy, raw_tick, tick_c, cur_basis, px_per_bp,
                   sup_px, sup_touches, sup_active, res_px, res_touches, res_active):
    band_ticks = 15.0 * px_per_bp
    best_tick = raw_tick
    best_score = -1.0
    nudged = False
    if is_buy:
        for i in range(SR_MAX):
            if sup_active[i] == 1:
                st = (sup_px[i] - cur_basis) / tick_c
                dist = abs(raw_tick - st)
                if dist <= band_ticks:
                    score = float(sup_touches[i]) * 100.0 - dist
                    if score > best_score:
                        best_score = score
                        best_tick = st + 2.0
                        nudged = True
    else:
        for i in range(SR_MAX):
            if res_active[i] == 1:
                rt = (res_px[i] - cur_basis) / tick_c
                dist = abs(raw_tick - rt)
                if dist <= band_ticks:
                    score = float(res_touches[i]) * 100.0 - dist
                    if score > best_score:
                        best_score = score
                        best_tick = rt - 2.0
                        nudged = True
    return best_tick, nudged


@njit(cache=False)
def should_cancel_bb_order(
    is_buy, order_tick, want_tick, allow_side, is_opening,
    inst_fair_tick, min_open_edge_ticks, band_half_ticks,
    age_ns, eff_min_life_ns,
):
    if not allow_side:
        return True
    if order_tick == want_tick:
        return False

    emerg_tol = int(0.40 * band_half_ticks)
    if emerg_tol < 4:
        emerg_tol = 4
    if is_opening:
        if is_buy:
            if (order_tick - want_tick) > emerg_tol and order_tick > int(inst_fair_tick - min_open_edge_ticks):
                return True
        else:
            if (want_tick - order_tick) > emerg_tol and order_tick < int(inst_fair_tick + min_open_edge_ticks):
                return True

    if age_ns < eff_min_life_ns:
        return False

    tol = int(0.15 * band_half_ticks)
    if tol < 2:
        tol = 2
    return abs(order_tick - want_tick) > tol
