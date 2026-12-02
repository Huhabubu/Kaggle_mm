"""Strictly causal continuous multi-day aggTrades replay engine (strict trade-through + 1ms latency).

Bug fixes (v1.1):
  - Bug #1 fix (mode == 3 bb_b_soft_unload): Heavy inventory (u >= 3) anchors closing quotes to
    live market (min(avg_entry + offset, mid_band + offset) for u=3..4; live BBO unload lock at u>=5)
    instead of historical avg_entry_tick stranded +3000 bp above a crashing market.
  - Bug #2 fix (mode == 2 & 3 unload hysteresis lock): Once triggered at u > 4.2 (or adverse 15m
    breakout with u > 2.2), unloading_long / unloading_short locks out ALL add-on orders on that
    side until inventory drops to <= 1.0 unit (+ 10m cooldown), eliminating 5->4->5->4 sawtooth bleed.
"""
import math
import os
os.environ.setdefault('NUMBA_OPT', '1')
import numpy as np
from numba import njit

from bb_signals import (
    BARS_15M_MAX, BB15_WIN, BB1_WIN, H15_WIN, SR_MAX,
    _check_sr_breaks, _push_15m_bar_and_check_pivot, _ring_mean_std,
    classify_15m_regime, seed_bollinger_state, should_cancel_bb_order,
)

BASIS_WIN = 120          # 120 * 5s = 600s = 10 min rolling USDT-USDC basis
MIN_LIFE_MS = 15_000     # 15s min order life (bypassed immediately on fill / urgent unload)
SUB_CD_MS = 50           # 50ms per-side submit cooldown
LAT_MS = 1               # 1ms order & cancel latency
SR_CD_MS = 180_000       # 3m S/R break cooldown
UNLOAD_CD_MS = 600_000   # 10m same-side cooldown after finishing an unload lock cycle
HOUR_MS = 3_600_000
DAY_MS = 86_400_000

CONT_DIAG_NAMES = (
    'submits', 'cancels', 'total_trips', 'win_trips',
    'fills_outer_open', 'fills_mid_open',
    'stuck_hours_ge45', 'max_stuck_streak_h',
    'reg_range_m', 'reg_break_m',
)


@njit(cache=False)
def _round_lot(qty, lot):
    n = int(math.floor(qty / lot + 0.5))
    if n < 1:
        n = 1
    return n * lot


@njit(cache=False)
def update_unload_locks(mode, reg, q_units, sr_block_l, sr_block_s, ts,
                        unloading_l, unloading_s, cd_l_until, cd_s_until):
    """Stateful hysteresis unload lock: prevents 5->4->5->4 sawtooth re-buying."""
    if mode not in (2, 3):
        return False, False, cd_l_until, cd_s_until

    adverse_dn = (reg == -3) or (mode == 2 and sr_block_l)
    adverse_up = (reg == 3) or (mode == 2 and sr_block_s)

    if q_units > 4.2 or (mode == 2 and adverse_dn and q_units > 2.2):
        unloading_l = True
    elif unloading_l and q_units <= 1.05:
        unloading_l = False
        cd_l_until = ts + UNLOAD_CD_MS

    if q_units < -4.2 or (mode == 2 and adverse_up and q_units < -2.2):
        unloading_s = True
    elif unloading_s and q_units >= -1.05:
        unloading_s = False
        cd_s_until = ts + UNLOAD_CD_MS

    return unloading_l, unloading_s, cd_l_until, cd_s_until


@njit(cache=False)
def compute_cont_quotes(
    mode, reg, q_units, max_units, avg_entry_tick,
    mid_band_tick, band_half_ticks, inst_fair_tick,
    bb_c, ba_c, px_per_bp, sr_block_l, sr_block_s,
    unloading_l, unloading_s, cd_l_active, cd_s_active,
):
    """Compute (allow_b, b_tick, allow_a, a_tick, mid_open_b, mid_open_a, urgent_unload)."""
    upper_t = mid_band_tick + band_half_ticks
    lower_t = mid_band_tick - band_half_ticks
    min_open_edge = 3.5 * px_per_bp
    if min_open_edge < 2.0:
        min_open_edge = 2.0
    min_close_edge = 1.0 * px_per_bp
    if min_close_edge < 1.0:
        min_close_edge = 1.0

    is_closing_b = q_units < -0.05
    is_closing_a = q_units > 0.05
    urgent_unload = False
    mid_open_b = False
    mid_open_a = False

    if mode == 4:
        is_brk_up = (reg == 3)
        is_brk_dn = (reg == -3)
        alpha_eff = 0.0 if (is_brk_up or is_brk_dn) else 0.65
        delta_eff = 0.90 * band_half_ticks
        if delta_eff < 8.0 * px_per_bp:
            delta_eff = 8.0 * px_per_bp
        skew_eff = 0.22 * band_half_ticks
        if is_brk_up or is_brk_dn:
            skew_eff = 1.5 * skew_eff
        res_t = inst_fair_tick + alpha_eff * (mid_band_tick - inst_fair_tick) - skew_eff * q_units
        raw_b = res_t - delta_eff
        raw_a = res_t + delta_eff
        allow_b = is_closing_b or ((not is_brk_dn) and q_units < max_units - 0.05)
        allow_a = is_closing_a or ((not is_brk_up) and -q_units < max_units - 0.05)
        if allow_b and not is_closing_b and raw_b > inst_fair_tick - min_open_edge:
            raw_b = inst_fair_tick - min_open_edge
        if allow_a and not is_closing_a and raw_a < inst_fair_tick + min_open_edge:
            raw_a = inst_fair_tick + min_open_edge
    else:
        allow_open_l = True
        allow_open_s = True
        if mode in (2, 3):
            if reg == -3 or (mode == 2 and sr_block_l) or unloading_l or cd_l_active:
                allow_open_l = False
            if reg == 3 or (mode == 2 and sr_block_s) or unloading_s or cd_s_active:
                allow_open_s = False

        allow_b = is_closing_b or (allow_open_l and q_units < max_units - 0.05)
        allow_a = is_closing_a or (allow_open_s and -q_units < max_units - 0.05)
        use_up_l = (inst_fair_tick >= mid_band_tick)
        use_dn_s = (not use_up_l)

        raw_b = lower_t
        raw_a = upper_t

        # Bid side (closing short or opening long)
        if is_closing_b:
            u = -q_units
            if mode == 1:
                t_tp = avg_entry_tick - 0.85 * band_half_ticks
                raw_b = mid_band_tick if mid_band_tick < t_tp else t_tp
            elif mode == 2:
                if unloading_s:
                    raw_b = float(ba_c - 1) if (ba_c - bb_c) >= 2 else float(bb_c)
                    urgent_unload = True
                elif u > 3.2:
                    t1 = avg_entry_tick - 0.15 * band_half_ticks
                    raw_b = mid_band_tick if mid_band_tick > t1 else t1
                else:
                    t_tp = avg_entry_tick - 0.85 * band_half_ticks
                    raw_b = mid_band_tick if mid_band_tick < t_tp else t_tp
            else:
                # mode == 3 (bb_b_soft_unload): live-market anchor for heavy inventory u >= 3
                if unloading_s:
                    raw_b = float(ba_c - 1) if (ba_c - bb_c) >= 2 else float(bb_c)
                    urgent_unload = True
                elif u <= 1.2:
                    t_tp = avg_entry_tick - 0.85 * band_half_ticks
                    raw_b = mid_band_tick if mid_band_tick < t_tp else t_tp
                elif u <= 2.2:
                    raw_b = avg_entry_tick - 0.65 * band_half_ticks
                elif u <= 3.2:
                    t_e = avg_entry_tick - 0.40 * band_half_ticks
                    t_m = mid_band_tick - 0.50 * band_half_ticks
                    raw_b = t_e if t_e > t_m else t_m
                else:
                    t_e = avg_entry_tick - 0.10 * band_half_ticks
                    raw_b = t_e if t_e > mid_band_tick else mid_band_tick
        elif allow_b:
            if q_units <= 0.05:
                if use_up_l:
                    raw_b = mid_band_tick
                    mid_open_b = True
                else:
                    raw_b = lower_t
            else:
                if q_units < 1.5 and avg_entry_tick > mid_band_tick - 0.4 * band_half_ticks:
                    raw_b = lower_t
                else:
                    step_q = (q_units - 1.0) if q_units >= 1.5 else q_units
                    raw_b = lower_t - 0.75 * band_half_ticks * step_q

        # Ask side (closing long or opening short)
        if is_closing_a:
            u = q_units
            if mode == 1:
                t_tp = avg_entry_tick + 0.85 * band_half_ticks
                raw_a = mid_band_tick if mid_band_tick > t_tp else t_tp
            elif mode == 2:
                if unloading_l:
                    raw_a = float(bb_c + 1) if (ba_c - bb_c) >= 2 else float(ba_c)
                    urgent_unload = True
                elif u > 3.2:
                    t1 = avg_entry_tick + 0.15 * band_half_ticks
                    raw_a = mid_band_tick if mid_band_tick < t1 else t1
                else:
                    t_tp = avg_entry_tick + 0.85 * band_half_ticks
                    raw_a = mid_band_tick if mid_band_tick > t_tp else t_tp
            else:
                # mode == 3 (bb_b_soft_unload): live-market anchor for heavy inventory u >= 3
                if unloading_l:
                    raw_a = float(bb_c + 1) if (ba_c - bb_c) >= 2 else float(ba_c)
                    urgent_unload = True
                elif u <= 1.2:
                    t_tp = avg_entry_tick + 0.85 * band_half_ticks
                    raw_a = mid_band_tick if mid_band_tick > t_tp else t_tp
                elif u <= 2.2:
                    raw_a = avg_entry_tick + 0.65 * band_half_ticks
                elif u <= 3.2:
                    t_e = avg_entry_tick + 0.40 * band_half_ticks
                    t_m = mid_band_tick + 0.50 * band_half_ticks
                    raw_a = t_e if t_e < t_m else t_m
                else:
                    t_e = avg_entry_tick + 0.10 * band_half_ticks
                    raw_a = t_e if t_e < mid_band_tick else mid_band_tick
        elif allow_a:
            if q_units >= -0.05:
                if use_dn_s:
                    raw_a = mid_band_tick
                    mid_open_a = True
                else:
                    raw_a = upper_t
            else:
                u = -q_units
                if u < 1.5 and avg_entry_tick < mid_band_tick + 0.4 * band_half_ticks:
                    raw_a = upper_t
                else:
                    step_q = (u - 1.0) if u >= 1.5 else u
                    raw_a = upper_t + 0.75 * band_half_ticks * step_q

        if allow_b:
            if not is_closing_b:
                if raw_b > inst_fair_tick - min_open_edge:
                    raw_b = inst_fair_tick - min_open_edge
            elif not urgent_unload:
                if raw_b > inst_fair_tick - min_close_edge:
                    raw_b = inst_fair_tick - min_close_edge
        if allow_a:
            if not is_closing_a:
                if raw_a < inst_fair_tick + min_open_edge:
                    raw_a = inst_fair_tick + min_open_edge
            elif not urgent_unload:
                if raw_a < inst_fair_tick + min_close_edge:
                    raw_a = inst_fair_tick + min_close_edge

    b_tick = int(math.floor(raw_b))
    a_tick = int(math.ceil(raw_a))
    if b_tick > ba_c - 1:
        b_tick = ba_c - 1
    if a_tick < bb_c + 1:
        a_tick = bb_c + 1
    if allow_b and allow_a and b_tick >= a_tick:
        b_tick = bb_c
        a_tick = ba_c
    if b_tick < 1:
        b_tick = 1
    if a_tick < 2:
        a_tick = 2
    return allow_b, b_tick, allow_a, a_tick, mid_open_b, mid_open_a, urgent_unload


@njit(cache=False)
def run_continuous_agg_replay(
    ev_ts_ms, ev_asset, ev_px, ev_ibm,
    start_ms, n_hours, tick_c, lot_c, order_qty, max_units,
    seed_1m_close, seed_1m_high, seed_1m_low,
    mode, k_bb, min_band_bp,
    out_hour_snaps, out_hour_eq, diag,
):
    n_ev = ev_ts_ms.shape[0]
    warmup_end_ms = start_ms + 600_000
    dust = 0.5 * lot_c

    bb1_ring = np.zeros(BB1_WIN, np.float64)
    bb15_ring = np.zeros(BB15_WIN, np.float64)
    mu15_hist = np.zeros(H15_WIN, np.float64)
    std15_hist = np.zeros(H15_WIN, np.float64)
    b15_hi = np.zeros(BARS_15M_MAX, np.float64)
    b15_lo = np.zeros(BARS_15M_MAX, np.float64)
    sup_px = np.zeros(SR_MAX, np.float64)
    sup_touches = np.zeros(SR_MAX, np.int64)
    sup_active = np.zeros(SR_MAX, np.int8)
    res_px = np.zeros(SR_MAX, np.float64)
    res_touches = np.zeros(SR_MAX, np.int64)
    res_active = np.zeros(SR_MAX, np.int8)

    bb1_fill, bb1_idx, bb15_fill, bb15_idx, h15_fill, h15_idx, b15_cnt = seed_bollinger_state(
        seed_1m_close, seed_1m_high, seed_1m_low,
        bb1_ring, bb15_ring, mu15_hist, std15_hist,
        b15_hi, b15_lo, sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
    )
    mu_1m_u, std_1m_u = _ring_mean_std(bb1_ring, bb1_fill)
    mu_15m_u, std_15m_u = _ring_mean_std(bb15_ring, bb15_fill)
    slope_15m = 0.0
    bw_ratio_15m = 1.0
    if h15_fill >= H15_WIN and std_15m_u > 0.0:
        old_mu = mu15_hist[h15_idx]
        old_std = std15_hist[h15_idx]
        slope_15m = (mu_15m_u - old_mu) / std_15m_u
        bw_ratio_15m = (std_15m_u / old_std) if old_std > 0.0 else 1.0

    basis_ring = np.zeros(BASIS_WIN, np.float64)
    basis_fill = basis_idx = 0
    cur_basis = np.nan

    next_5s = start_ms + 5_000
    next_60s = start_ms + 60_000
    next_hr = 0
    cur_15m_hi = -1.0
    cur_15m_lo = 1e18
    cur_15m_mins = 0
    sr_break_dn_until = start_ms - 1
    sr_break_up_until = start_ms - 1
    unloading_l = False
    unloading_s = False
    cd_l_until = start_ms - 1
    cd_s_until = start_ms - 1

    last_u_px = np.nan
    last_c_px = np.nan
    bb_c = ba_c = -1

    b_exists = False
    b_px_tick = 0
    b_qty = 0.0
    b_sub_ms = 0
    b_act_ms = 0
    b_cxl_pending = False
    b_cxl_eff_ms = 0
    b_is_mid = False
    last_sub_b_ms = start_ms - SUB_CD_MS

    a_exists = False
    a_px_tick = 0
    a_qty = 0.0
    a_sub_ms = 0
    a_act_ms = 0
    a_cxl_pending = False
    a_cxl_eff_ms = 0
    a_is_mid = False
    last_sub_a_ms = start_ms - SUB_CD_MS

    pos_c = 0.0
    bal_c = 0.0
    turn_c = 0.0
    fills_c = 0
    avg_entry_tick = 0.0
    trip_start_eq = 0.0
    max_abs_c = 0.0
    peak_eq = 0.0
    max_dd = 0.0
    stuck_streak = 0
    max_stuck_streak = 0
    stuck_hours = 0

    for i in range(n_ev):
        ts = ev_ts_ms[i]
        asset = ev_asset[i]
        px = ev_px[i]
        ibm = ev_ibm[i]

        if b_exists and b_cxl_pending and ts >= b_cxl_eff_ms:
            b_exists = False
            b_cxl_pending = False
        if a_exists and a_cxl_pending and ts >= a_cxl_eff_ms:
            a_exists = False
            a_cxl_pending = False

        while next_5s <= ts:
            if math.isfinite(last_u_px):
                if last_u_px > cur_15m_hi:
                    cur_15m_hi = last_u_px
                if last_u_px < cur_15m_lo:
                    cur_15m_lo = last_u_px
                bb1_ring[bb1_idx] = last_u_px
                bb1_idx = (bb1_idx + 1) % BB1_WIN
                if bb1_fill < BB1_WIN:
                    bb1_fill += 1
                mu_1m_u, std_1m_u = _ring_mean_std(bb1_ring, bb1_fill)
                if math.isfinite(last_c_px):
                    basis_ring[basis_idx] = last_u_px - last_c_px
                    basis_idx = (basis_idx + 1) % BASIS_WIN
                    if basis_fill < BASIS_WIN:
                        basis_fill += 1
                    cur_basis, _ = _ring_mean_std(basis_ring, basis_fill)
            next_5s += 5_000

        while next_60s <= ts:
            if math.isfinite(last_u_px):
                bb15_ring[bb15_idx] = last_u_px
                bb15_idx = (bb15_idx + 1) % BB15_WIN
                if bb15_fill < BB15_WIN:
                    bb15_fill += 1
                if bb15_fill >= 20:
                    mu_15m_u, std_15m_u = _ring_mean_std(bb15_ring, bb15_fill)
                    mu15_hist[h15_idx] = mu_15m_u
                    std15_hist[h15_idx] = std_15m_u
                    h15_idx = (h15_idx + 1) % H15_WIN
                    if h15_fill < H15_WIN:
                        h15_fill += 1
                    if h15_fill >= H15_WIN and std_15m_u > 0.0:
                        old_mu = mu15_hist[h15_idx]
                        old_std = std15_hist[h15_idx]
                        slope_15m = (mu_15m_u - old_mu) / std_15m_u
                        bw_ratio_15m = (std_15m_u / old_std) if old_std > 0.0 else 1.0
                bd, bu_brk = _check_sr_breaks(last_u_px, sup_px, sup_active, res_px, res_active)
                if bd:
                    sr_break_dn_until = next_60s + SR_CD_MS
                if bu_brk:
                    sr_break_up_until = next_60s + SR_CD_MS
                z15 = ((last_u_px - mu_15m_u) / std_15m_u) if (math.isfinite(mu_15m_u) and std_15m_u > 0.0) else 0.0
                r_m = classify_15m_regime(z15, slope_15m, bw_ratio_15m)
                if r_m == 3 or r_m == -3:
                    diag[9] += 1
                else:
                    diag[8] += 1
                cur_15m_mins += 1
                if cur_15m_mins >= 15:
                    if cur_15m_hi > 0.0 and cur_15m_lo < 1e17:
                        b15_cnt = _push_15m_bar_and_check_pivot(
                            b15_hi, b15_lo, b15_cnt, cur_15m_hi, cur_15m_lo,
                            sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
                        )
                    cur_15m_hi = -1.0
                    cur_15m_lo = 1e18
                    cur_15m_mins = 0
            if math.isfinite(last_c_px):
                eq_now = bal_c + pos_c * last_c_px
                if eq_now > peak_eq:
                    peak_eq = eq_now
                dd_now = peak_eq - eq_now
                if dd_now > max_dd:
                    max_dd = dd_now
            next_60s += 60_000

        while next_hr <= n_hours and start_ms + next_hr * HOUR_MS <= ts:
            if math.isfinite(last_c_px):
                out_hour_snaps[next_hr, 0] = pos_c
                out_hour_snaps[next_hr, 1] = last_c_px
                out_hour_snaps[next_hr, 2] = last_u_px if math.isfinite(last_u_px) else last_c_px
                out_hour_eq[next_hr] = bal_c + pos_c * last_c_px
                if abs(pos_c) / order_qty >= 4.5:
                    stuck_hours += 1
                    stuck_streak += 1
                    if stuck_streak > max_stuck_streak:
                        max_stuck_streak = stuck_streak
                else:
                    stuck_streak = 0
            next_hr += 1

        just_filled = False
        if asset == 1:
            last_u_px = px
        else:
            last_c_px = px
            tr_tick = int(math.floor(px / tick_c + 0.5))
            if ibm == 1:
                bb_c = tr_tick
                if ba_c <= bb_c or ba_c < 0:
                    ba_c = bb_c + 1
            else:
                ba_c = tr_tick
                if bb_c >= ba_c or bb_c < 0:
                    bb_c = ba_c - 1

            if b_exists and ts >= b_act_ms and tr_tick < b_px_tick:
                fill_px = b_px_tick * tick_c
                prev_pos = pos_c
                prev_bal = bal_c
                pos_c += b_qty
                bal_c -= b_qty * fill_px
                turn_c += b_qty * fill_px
                fills_c += 1
                cur_eq = bal_c + pos_c * fill_px
                if abs(prev_pos) < dust:
                    avg_entry_tick = float(b_px_tick)
                    trip_start_eq = prev_bal
                    if b_is_mid:
                        diag[5] += 1
                    else:
                        diag[4] += 1
                elif prev_pos > 0.0:
                    avg_entry_tick = (prev_pos * avg_entry_tick + b_qty * float(b_px_tick)) / pos_c
                else:
                    if pos_c >= -dust:
                        diag[2] += 1
                        if cur_eq > trip_start_eq + 1e-12:
                            diag[3] += 1
                        if pos_c >= dust:
                            avg_entry_tick = float(b_px_tick)
                            trip_start_eq = cur_eq
                        else:
                            pos_c = 0.0
                            avg_entry_tick = 0.0
                b_exists = False
                b_cxl_pending = False
                just_filled = True

            if a_exists and ts >= a_act_ms and tr_tick > a_px_tick:
                fill_px = a_px_tick * tick_c
                prev_pos = pos_c
                prev_bal = bal_c
                pos_c -= a_qty
                bal_c += a_qty * fill_px
                turn_c += a_qty * fill_px
                fills_c += 1
                cur_eq = bal_c + pos_c * fill_px
                if abs(prev_pos) < dust:
                    avg_entry_tick = float(a_px_tick)
                    trip_start_eq = prev_bal
                    if a_is_mid:
                        diag[5] += 1
                    else:
                        diag[4] += 1
                elif prev_pos < 0.0:
                    avg_entry_tick = ((-prev_pos) * avg_entry_tick + a_qty * float(a_px_tick)) / (-pos_c)
                else:
                    if pos_c <= dust:
                        diag[2] += 1
                        if cur_eq > trip_start_eq + 1e-12:
                            diag[3] += 1
                        if pos_c <= -dust:
                            avg_entry_tick = float(a_px_tick)
                            trip_start_eq = cur_eq
                        else:
                            pos_c = 0.0
                            avg_entry_tick = 0.0
                a_exists = False
                a_cxl_pending = False
                just_filled = True

            if abs(pos_c) > max_abs_c:
                max_abs_c = abs(pos_c)

        if ts < warmup_end_ms or bb_c <= 0 or ba_c <= bb_c or not math.isfinite(cur_basis) or not math.isfinite(mu_1m_u) or not math.isfinite(last_u_px):
            continue

        mid_c = 0.5 * (bb_c + ba_c)
        inst_fair_tick = (last_u_px - cur_basis) / tick_c
        mid_band_tick = (mu_1m_u - cur_basis) / tick_c
        px_per_bp = mid_c * 1e-4

        band_half_ticks = k_bb * (std_1m_u / tick_c)
        flr_band = min_band_bp * px_per_bp
        cap_band = 150.0 * px_per_bp
        if band_half_ticks < flr_band:
            band_half_ticks = flr_band
        if band_half_ticks > cap_band:
            band_half_ticks = cap_band

        z_15m = ((last_u_px - mu_15m_u) / std_15m_u) if (math.isfinite(mu_15m_u) and std_15m_u > 0.0) else 0.0
        reg = classify_15m_regime(z_15m, slope_15m, bw_ratio_15m)
        q_units = pos_c / order_qty
        sr_l = ts < sr_break_dn_until
        sr_s = ts < sr_break_up_until

        unloading_l, unloading_s, cd_l_until, cd_s_until = update_unload_locks(
            mode, reg, q_units, sr_l, sr_s, ts, unloading_l, unloading_s, cd_l_until, cd_s_until,
        )

        allow_b, want_b, allow_a, want_a, mid_ob, mid_oa, urgent_u = compute_cont_quotes(
            mode, reg, q_units, max_units, avg_entry_tick,
            mid_band_tick, band_half_ticks, inst_fair_tick,
            bb_c, ba_c, px_per_bp, sr_l, sr_s,
            unloading_l, unloading_s, ts < cd_l_until, ts < cd_s_until,
        )

        min_open_edge = 3.5 * px_per_bp
        if min_open_edge < 2.0:
            min_open_edge = 2.0
        eff_min_life_ns = 0 if (just_filled or urgent_u) else (MIN_LIFE_MS * 1_000_000)

        if b_exists and not b_cxl_pending:
            age_ns = (ts - b_sub_ms) * 1_000_000
            if should_cancel_bb_order(
                True, b_px_tick, want_b, allow_b, pos_c >= -dust,
                inst_fair_tick, min_open_edge, band_half_ticks, age_ns, eff_min_life_ns,
            ):
                b_cxl_pending = True
                b_cxl_eff_ms = ts + LAT_MS
                diag[1] += 1
        elif (not b_exists) and allow_b and (ts - last_sub_b_ms >= SUB_CD_MS):
            raw_qb = abs(pos_c) if (pos_c < -dust and abs(pos_c) < order_qty) else order_qty
            b_qty = _round_lot(raw_qb, lot_c)
            b_px_tick = want_b
            b_sub_ms = ts
            b_act_ms = ts + LAT_MS
            b_exists = True
            b_cxl_pending = False
            b_is_mid = mid_ob
            last_sub_b_ms = ts
            diag[0] += 1

        if a_exists and not a_cxl_pending:
            age_ns = (ts - a_sub_ms) * 1_000_000
            if should_cancel_bb_order(
                False, a_px_tick, want_a, allow_a, pos_c <= dust,
                inst_fair_tick, min_open_edge, band_half_ticks, age_ns, eff_min_life_ns,
            ):
                a_cxl_pending = True
                a_cxl_eff_ms = ts + LAT_MS
                diag[1] += 1
        elif (not a_exists) and allow_a and (ts - last_sub_a_ms >= SUB_CD_MS):
            raw_qa = abs(pos_c) if (pos_c > dust and abs(pos_c) < order_qty) else order_qty
            a_qty = _round_lot(raw_qa, lot_c)
            a_px_tick = want_a
            a_sub_ms = ts
            a_act_ms = ts + LAT_MS
            a_exists = True
            a_cxl_pending = False
            a_is_mid = mid_oa
            last_sub_a_ms = ts
            diag[0] += 1

    end_px = last_c_px if math.isfinite(last_c_px) else 0.0
    end_eq = bal_c + pos_c * end_px
    if end_eq > peak_eq:
        peak_eq = end_eq
    if peak_eq - end_eq > max_dd:
        max_dd = peak_eq - end_eq
    while next_hr <= n_hours:
        out_hour_snaps[next_hr, 0] = pos_c
        out_hour_snaps[next_hr, 1] = end_px
        out_hour_snaps[next_hr, 2] = last_u_px if math.isfinite(last_u_px) else end_px
        out_hour_eq[next_hr] = end_eq
        next_hr += 1

    diag[6] = stuck_hours
    diag[7] = max_stuck_streak
    return end_eq, max_dd, turn_c, fills_c, max_abs_c, pos_c
