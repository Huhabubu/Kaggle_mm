"""Bollinger Half-Channel & Route 1 (Piecewise-Skew + 3-Stage Escape) Replay Engine."""
import math
import numpy as np
from numba import njit
from hftbacktest import BUY, GTC, GTX, LIMIT, SELL

from bb_signals import (
    BARS_15M_MAX, BB15_STEP_SAMPLES, BB15_WIN, BB1_STEP_SAMPLES, BB1_WIN,
    BB_DIAG_NAMES, H15_WIN, HOUR_NS, MIN_LIFE_DEFAULT_NS, MIN_NS,
    SR_BREAK_COOLDOWN_NS, SR_MAX, STALE_HOLD_NS, STEP_NS, STOP_COOLDOWN_NS,
    TRACK_SLOTS, WARMUP,
    _check_sr_breaks, _push_15m_bar_and_check_pivot, _ring_mean_std,
    apply_sr_nudge, classify_15m_regime, seed_bollinger_state,
    should_cancel_bb_order,
)

SUBMIT_COOLDOWN_NS = 50_000_000      # 50ms per-side cooldown prevents 1ms GTX reject storms
STOP_FREEZE_NS = 600_000_000_000     # 10m cooldown after hard breakout stop


@njit(cache=False)
def _round_lot(qty, lot):
    n = int(math.floor(qty / lot + 0.5))
    if n < 1:
        n = 1
    return n * lot


@njit(cache=False)
def piecewise_tp_mult(u):
    """Route 1 piecewise inventory skew: full TP on light size, progressive unload on heavy size."""
    if u <= 1.2:
        return 0.85
    if u <= 2.2:
        return 0.55
    if u <= 3.2:
        return 0.25
    if u <= 4.2:
        return 0.05
    return -0.15


@njit(cache=False)
def compute_bollinger_quotes(
    mode, reg, q_units, max_units, avg_entry_tick,
    mid_band_tick, band_half_ticks, inst_fair_tick,
    bb_c, ba_c, px_per_bp,
    stale_scratch, adverse_scratch, breakeven_escape,
    sr_block_long, sr_block_short, freeze_open,
    tick_c, cur_basis, sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
):
    upper_t = mid_band_tick + band_half_ticks
    lower_t = mid_band_tick - band_half_ticks
    min_open_edge = 3.5 * px_per_bp
    if min_open_edge < 2.0:
        min_open_edge = 2.0
    min_close_edge = 1.0 * px_per_bp
    if min_close_edge < 1.0:
        min_close_edge = 1.0
    min_tp_above_entry = 4.0 * px_per_bp
    if min_tp_above_entry < 2.0:
        min_tp_above_entry = 2.0

    allow_open_l = not freeze_open
    allow_open_s = not freeze_open
    use_half_grid_l = False
    use_half_grid_s = False

    if mode == 2 or mode == 5:
        if inst_fair_tick >= mid_band_tick:
            use_half_grid_l = True
        else:
            use_half_grid_s = True
        if mode == 5:
            if reg == -3 or sr_block_long:
                allow_open_l = False
            if reg == 3 or sr_block_short:
                allow_open_s = False
    elif mode == 3 or mode == 4:
        if reg == 3 or reg == -3:
            allow_open_l = False
            allow_open_s = False
        elif reg == 1:
            allow_open_l = True
            allow_open_s = False
            use_half_grid_l = True
        elif reg == -1:
            allow_open_l = False
            allow_open_s = True
            use_half_grid_s = True
        if mode == 4:
            if sr_block_long:
                allow_open_l = False
            if sr_block_short:
                allow_open_s = False

    is_closing_b = q_units < -0.05
    is_closing_a = q_units > 0.05
    allow_b = is_closing_b or (allow_open_l and q_units < max_units - 0.05)
    allow_a = is_closing_a or (allow_open_s and -q_units < max_units - 0.05)

    raw_b = lower_t
    raw_a = upper_t
    mid_open_b = False
    mid_open_a = False
    did_nudge = False

    if is_closing_b:
        u = -q_units
        if adverse_scratch:
            raw_b = float(ba_c - 1) if (ba_c - bb_c) >= 2 else float(bb_c)
        elif breakeven_escape:
            raw_b = avg_entry_tick - 3.0
        elif stale_scratch:
            raw_b = avg_entry_tick - 2.0
        elif mode == 5:
            tm = piecewise_tp_mult(u)
            t_tp = avg_entry_tick - tm * band_half_ticks
            if u <= 1.2:
                raw_b = mid_band_tick if mid_band_tick < t_tp else t_tp
            else:
                raw_b = t_tp
        elif mode == 2 or (mode in (3, 4) and reg == -1):
            t_tp = avg_entry_tick - 0.85 * band_half_ticks
            if mode in (3, 4) and reg == -1:
                raw_b = lower_t if lower_t < t_tp else t_tp
            else:
                raw_b = mid_band_tick if mid_band_tick < t_tp else t_tp
        else:
            tp_mid = mid_band_tick + 0.20 * band_half_ticks * (u - 1.0 if u > 1.0 else 0.0)
            tp_floor = avg_entry_tick - min_tp_above_entry
            raw_b = tp_mid if tp_mid < tp_floor else tp_floor
    elif allow_b:
        if q_units <= 0.05:
            if use_half_grid_l:
                raw_b = mid_band_tick
                mid_open_b = True
            else:
                raw_b = lower_t
        else:
            if (mode in (2, 5) or (mode in (3, 4) and reg == 1)) and q_units < 1.5 and avg_entry_tick > mid_band_tick - 0.4 * band_half_ticks:
                raw_b = lower_t
            else:
                step_q = (q_units - 1.0) if (mode in (2, 5) and q_units >= 1.5) else q_units
                raw_b = lower_t - 0.75 * band_half_ticks * step_q
        if mode == 4 and not mid_open_b:
            nb_px, n1 = apply_sr_nudge(
                True, raw_b, tick_c, cur_basis, px_per_bp,
                sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
            )
            if n1:
                raw_b = nb_px
                did_nudge = True

    if is_closing_a:
        u = q_units
        if adverse_scratch:
            raw_a = float(bb_c + 1) if (ba_c - bb_c) >= 2 else float(ba_c)
        elif breakeven_escape:
            raw_a = avg_entry_tick + 3.0
        elif stale_scratch:
            raw_a = avg_entry_tick + 2.0
        elif mode == 5:
            tm = piecewise_tp_mult(u)
            t_tp = avg_entry_tick + tm * band_half_ticks
            if u <= 1.2:
                raw_a = mid_band_tick if mid_band_tick > t_tp else t_tp
            else:
                raw_a = t_tp
        elif mode == 2 or (mode in (3, 4) and reg == 1):
            t_tp = avg_entry_tick + 0.85 * band_half_ticks
            if mode in (3, 4) and reg == 1:
                raw_a = upper_t if upper_t > t_tp else t_tp
            else:
                raw_a = mid_band_tick if mid_band_tick > t_tp else t_tp
        else:
            tp_mid = mid_band_tick - 0.20 * band_half_ticks * (u - 1.0 if u > 1.0 else 0.0)
            tp_floor = avg_entry_tick + min_tp_above_entry
            raw_a = tp_mid if tp_mid > tp_floor else tp_floor
    elif allow_a:
        if q_units >= -0.05:
            if use_half_grid_s:
                raw_a = mid_band_tick
                mid_open_a = True
            else:
                raw_a = upper_t
        else:
            u = -q_units
            if (mode in (2, 5) or (mode in (3, 4) and reg == -1)) and u < 1.5 and avg_entry_tick < mid_band_tick + 0.4 * band_half_ticks:
                raw_a = upper_t
            else:
                step_q = (u - 1.0) if (mode in (2, 5) and u >= 1.5) else u
                raw_a = upper_t + 0.75 * band_half_ticks * step_q
        if mode == 4 and not mid_open_a:
            na_px, n2 = apply_sr_nudge(
                False, raw_a, tick_c, cur_basis, px_per_bp,
                sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
            )
            if n2:
                raw_a = na_px
                did_nudge = True

    if allow_b:
        if not is_closing_b:
            cap_b = inst_fair_tick - min_open_edge
            if raw_b > cap_b:
                raw_b = cap_b
        elif not adverse_scratch and not (mode == 5 and -q_units > 4.2):
            cap_b = inst_fair_tick - min_close_edge
            if raw_b > cap_b:
                raw_b = cap_b

    if allow_a:
        if not is_closing_a:
            flr_a = inst_fair_tick + min_open_edge
            if raw_a < flr_a:
                raw_a = flr_a
        elif not adverse_scratch and not (mode == 5 and q_units > 4.2):
            flr_a = inst_fair_tick + min_close_edge
            if raw_a < flr_a:
                raw_a = flr_a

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

    return allow_b, b_tick, allow_a, a_tick, mid_open_b, mid_open_a, did_nudge


@njit(cache=False)
def _record_sub(oids, times, slot, oid, now):
    oids[slot] = oid
    times[slot] = now
    return (slot + 1) % TRACK_SLOTS


@njit(cache=False)
def _lookup_age(oids, times, oid, now, default_age):
    for k in range(TRACK_SLOTS):
        if oids[k] == oid:
            d = now - times[k]
            return d if d >= 0 else 0
    return default_age


@njit(cache=False)
def run_bollinger_mm(
    hbt, max_steps, day_start_ns, tick_c, tick_u, lot_c, order_qty, max_units,
    grid_ns, basis, bsigma,
    seed_1m_close, seed_1m_high, seed_1m_low,
    mode, k_bb, min_band_bp, min_life_ns,
    out_mid, out_eq_tot, out_pos_c, out_eq_utc_1m, out_hour_snaps, diag,
):
    if hbt.elapse(0) != 0:
        raise ValueError('cannot initialise bollinger dual replay')
    t0 = hbt.current_timestamp
    t_stop = t0 + max_steps * STEP_NS
    next_sample = t0 + STEP_NS
    n_sample = 0
    n_grid = grid_ns.shape[0]
    gp = -1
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

    cur_15m_hi = -1.0
    cur_15m_lo = 1e18
    cur_15m_mins = 0
    sr_break_down_until = t0 - 1
    sr_break_up_until = t0 - 1
    stop_freeze_until = t0 - 1
    prev_mid_c = np.nan
    prev_mid_u_px = np.nan
    prev_bb_c = prev_ba_c = prev_bb_u = prev_ba_u = -1
    prev_stc_pos = prev_stc_bal = avg_entry_tick = trip_start_eq = 0.0
    pos_open_ns = t0
    just_filled = last_open_was_mid_b = last_open_was_mid_a = False
    last_stop_ns = t0 - STOP_COOLDOWN_NS
    last_sub_b_ns = t0 - SUBMIT_COOLDOWN_NS
    last_sub_a_ns = t0 - SUBMIT_COOLDOWN_NS

    oid = 1
    c_oids = np.full(TRACK_SLOTS, -1, np.int64)
    c_times = np.zeros(TRACK_SLOTS, np.int64)
    c_slot = 0
    max_abs_c = 0.0
    now = t0

    while now < t_stop:
        due = next_sample if next_sample < t_stop else t_stop
        status = 0
        if due > now:
            status = hbt.wait_next_feed(True, due - now)
            if status == 1:
                break
            if status < 0:
                raise ValueError('HBT wait_next_feed returned negative status')
            now = hbt.current_timestamp
            if now > due:
                raise ValueError('HBT overshot deadline')

        sample_event = False
        if now >= next_sample:
            bc = hbt.depth(0)
            bb_c, ba_c = bc.best_bid_tick, bc.best_ask_tick
            valid_c = bb_c > 0 and ba_c > bb_c and ba_c < 1_000_000_000
            mid_c = 0.5 * (bb_c + ba_c) if valid_c else prev_mid_c
            prev_mid_c = mid_c
            hbt.clear_last_trades(0)
            hbt.clear_last_trades(1)

            bu = hbt.depth(1)
            bb_u, ba_u = bu.best_bid_tick, bu.best_ask_tick
            if bb_u > 0 and ba_u > bb_u and ba_u < 1_000_000_000:
                cur_u_px = 0.5 * (bb_u + ba_u) * tick_u
                prev_mid_u_px = cur_u_px
                if cur_u_px > cur_15m_hi:
                    cur_15m_hi = cur_u_px
                if cur_u_px < cur_15m_lo:
                    cur_15m_lo = cur_u_px
                if n_sample % BB1_STEP_SAMPLES == 0:
                    bb1_ring[bb1_idx] = cur_u_px
                    bb1_idx = (bb1_idx + 1) % BB1_WIN
                    if bb1_fill < BB1_WIN:
                        bb1_fill += 1
                    mu_1m_u, std_1m_u = _ring_mean_std(bb1_ring, bb1_fill)
                if n_sample % BB15_STEP_SAMPLES == 0:
                    bb15_ring[bb15_idx] = cur_u_px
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
                    bd, bu_brk = _check_sr_breaks(cur_u_px, sup_px, sup_active, res_px, res_active)
                    if bd:
                        sr_break_down_until = now + SR_BREAK_COOLDOWN_NS
                    if bu_brk:
                        sr_break_up_until = now + SR_BREAK_COOLDOWN_NS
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

            stc = hbt.state_values(0)
            mc_px = mid_c * tick_c if math.isfinite(mid_c) else np.nan
            ec = stc.balance + stc.position * mc_px - stc.fee if math.isfinite(mc_px) else np.nan
            out_mid[n_sample] = mc_px
            out_eq_tot[n_sample] = ec
            out_pos_c[n_sample] = stc.position
            if now >= day_start_ns and math.isfinite(ec):
                m_idx = (now - day_start_ns) // MIN_NS
                if 0 <= m_idx < out_eq_utc_1m.shape[0]:
                    out_eq_utc_1m[m_idx] = ec
            if now >= day_start_ns and math.isfinite(mc_px):
                h_idx = (now - day_start_ns) // HOUR_NS
                if 0 <= h_idx < out_hour_snaps.shape[0] and math.isnan(out_hour_snaps[h_idx, 2]):
                    out_hour_snaps[h_idx, 0] = stc.position
                    out_hour_snaps[h_idx, 1] = 0.0
                    out_hour_snaps[h_idx, 2] = mc_px
                    out_hour_snaps[h_idx, 3] = prev_mid_u_px if math.isfinite(prev_mid_u_px) else mc_px
            n_sample += 1
            next_sample += STEP_NS
            sample_event = True

        stc_now = hbt.state_values(0)
        if abs(stc_now.position - prev_stc_pos) > 1e-12:
            d_pos = stc_now.position - prev_stc_pos
            d_bal = stc_now.balance - prev_stc_bal
            fill_px = (-d_bal / d_pos) if abs(d_pos) > 1e-12 else (prev_mid_c * tick_c)
            fill_tick = fill_px / tick_c
            cur_eq_est = stc_now.balance + stc_now.position * fill_px - stc_now.fee
            if abs(prev_stc_pos) < dust:
                avg_entry_tick = fill_tick
                pos_open_ns = now
                trip_start_eq = prev_stc_bal - stc_now.fee
                if (d_pos > 0.0 and last_open_was_mid_b) or (d_pos < 0.0 and last_open_was_mid_a):
                    diag[9] += 1
                else:
                    diag[8] += 1
            elif prev_stc_pos * stc_now.position > 0.0 and abs(stc_now.position) >= dust:
                if abs(stc_now.position) > abs(prev_stc_pos):
                    avg_entry_tick = (abs(prev_stc_pos) * avg_entry_tick + abs(d_pos) * fill_tick) / abs(stc_now.position)
            else:
                diag[6] += 1
                if cur_eq_est > trip_start_eq + 1e-12:
                    diag[7] += 1
                if abs(stc_now.position) >= dust:
                    avg_entry_tick = fill_tick
                    pos_open_ns = now
                    trip_start_eq = cur_eq_est
                else:
                    avg_entry_tick = 0.0
            prev_stc_pos = stc_now.position
            prev_stc_bal = stc_now.balance
            just_filled = True

        if now >= t_stop or n_sample <= WARMUP:
            if status == 3:
                hbt.clear_inactive_orders(0)
            continue

        bc = hbt.depth(0)
        bb_c, ba_c = bc.best_bid_tick, bc.best_ask_tick
        bu = hbt.depth(1)
        bb_u, ba_u = bu.best_bid_tick, bu.best_ask_tick
        if not (bb_c > 0 and ba_c > bb_c and ba_c < 1_000_000_000 and bb_u > 0 and ba_u > bb_u and ba_u < 1_000_000_000):
            if status == 3:
                hbt.clear_inactive_orders(0)
            continue

        bbo_changed = (bb_c != prev_bb_c or ba_c != prev_ba_c or bb_u != prev_bb_u or ba_u != prev_ba_u)
        if not sample_event and not bbo_changed and not just_filled:
            if status == 3:
                hbt.clear_inactive_orders(0)
            continue
        prev_bb_c, prev_ba_c, prev_bb_u, prev_ba_u = bb_c, ba_c, bb_u, ba_u
        hbt.clear_inactive_orders(0)

        pos_c = hbt.position(0)
        if abs(pos_c) < dust:
            pos_c = 0.0
        if abs(pos_c) > max_abs_c:
            max_abs_c = abs(pos_c)

        while gp + 1 < n_grid and grid_ns[gp + 1] < now:
            gp += 1
        if gp < 0 or not math.isfinite(basis[gp]) or not math.isfinite(mu_1m_u):
            diag[1] += 1
            continue
        cur_basis = basis[gp]

        bq_u = bu.bid_qty_at_tick(bb_u)
        aq_u = bu.ask_qty_at_tick(ba_u)
        denom_u = bq_u + aq_u
        mp_dev_u = (0.5 * (ba_u - bb_u) * tick_u * (bq_u - aq_u) / denom_u) if denom_u > 0.0 else 0.0

        mid_c = 0.5 * (bb_c + ba_c)
        mid_u_px = 0.5 * (bb_u + ba_u) * tick_u
        inst_fair_tick = (mid_u_px - cur_basis + 0.5 * mp_dev_u) / tick_c
        mid_band_tick = (mu_1m_u - cur_basis) / tick_c
        px_per_bp = mid_c * 1e-4

        band_half_ticks = k_bb * (std_1m_u / tick_c)
        flr_band = min_band_bp * px_per_bp
        cap_band = 150.0 * px_per_bp
        if band_half_ticks < flr_band:
            band_half_ticks = flr_band
        if band_half_ticks > cap_band:
            band_half_ticks = cap_band

        z_15m = ((mid_u_px - mu_15m_u) / std_15m_u) if (math.isfinite(mu_15m_u) and std_15m_u > 0.0) else 0.0
        reg = classify_15m_regime(z_15m, slope_15m, bw_ratio_15m)
        if sample_event:
            if reg == 0:
                diag[14] += 1
            elif reg == 1:
                diag[15] += 1
            elif reg == -1:
                diag[16] += 1
            else:
                diag[17] += 1

        q_units = pos_c / order_qty
        sr_block_l = (now < sr_break_down_until)
        sr_block_s = (now < sr_break_up_until)
        freeze_open = (now < stop_freeze_until)
        stale_scratch = adverse_scratch = breakeven_escape = trigger_hard_stop = False

        if abs(pos_c) >= dust and avg_entry_tick > 0.0:
            unrl_bp = ((inst_fair_tick - avg_entry_tick) if pos_c > 0.0 else (avg_entry_tick - inst_fair_tick)) / px_per_bp
            adverse_cond = (pos_c > 0.0 and (reg == -3 or sr_block_l)) or (pos_c < 0.0 and (reg == 3 or sr_block_s))
            if mode == 4:
                if now - pos_open_ns > STALE_HOLD_NS:
                    stale_scratch = True
                    if sample_event:
                        diag[10] += 1
                if adverse_cond and unrl_bp <= -45.0:
                    adverse_scratch = True
                    if sample_event:
                        diag[11] += 1
                if adverse_cond and unrl_bp <= -75.0 and (now - last_stop_ns >= STOP_COOLDOWN_NS):
                    trigger_hard_stop = True
            elif mode == 5:
                if adverse_cond:
                    if unrl_bp > -50.0:
                        breakeven_escape = True
                    elif unrl_bp > -85.0:
                        adverse_scratch = True
                        if sample_event:
                            diag[11] += 1
                    elif now - last_stop_ns >= STOP_COOLDOWN_NS:
                        trigger_hard_stop = True
                if unrl_bp <= -140.0 and (now - last_stop_ns >= STOP_COOLDOWN_NS):
                    trigger_hard_stop = True

        if trigger_hard_stop:
            c_vals = hbt.orders(0).values()
            while c_vals.has_next():
                co = c_vals.get()
                if co.cancellable:
                    hbt.cancel(0, co.order_id, False)
                    diag[4] += 1
            stop_qty = _round_lot(abs(pos_c), lot_c)
            if pos_c > 0.0:
                hbt.submit_sell_order(0, oid, (bb_c - 20 if bb_c > 21 else 1) * tick_c, stop_qty, GTC, LIMIT, False)
                last_sub_a_ns = now
            else:
                hbt.submit_buy_order(0, oid, (ba_c + 20) * tick_c, stop_qty, GTC, LIMIT, False)
                last_sub_b_ns = now
            oid += 1
            last_stop_ns = now
            if mode == 5:
                stop_freeze_until = now + STOP_FREEZE_NS
            diag[12] += 1
            diag[2] += 1
            just_filled = False
            diag[0] += 1
            continue

        allow_b, want_b, allow_a, want_a, mid_open_b, mid_open_a, did_nudge = compute_bollinger_quotes(
            mode, reg, q_units, max_units, avg_entry_tick,
            mid_band_tick, band_half_ticks, inst_fair_tick,
            bb_c, ba_c, px_per_bp,
            stale_scratch, adverse_scratch, breakeven_escape,
            sr_block_l, sr_block_s, freeze_open,
            tick_c, cur_basis, sup_px, sup_touches, sup_active, res_px, res_touches, res_active,
        )
        if did_nudge and sample_event:
            diag[13] += 1
        last_open_was_mid_b = mid_open_b
        last_open_was_mid_a = mid_open_a

        min_open_edge = 3.5 * px_per_bp
        if min_open_edge < 2.0:
            min_open_edge = 2.0
        eff_min_life = 0 if (just_filled or adverse_scratch or breakeven_escape) else min_life_ns
        just_filled = False

        b_open = a_open = 0
        b_kept = a_kept = False
        is_open_b = pos_c >= -dust
        is_open_a = pos_c <= dust

        c_vals = hbt.orders(0).values()
        while c_vals.has_next():
            co = c_vals.get()
            if co.side == BUY:
                b_open += 1
                if not co.cancellable:
                    b_kept = True
                    continue
                if b_kept:
                    hbt.cancel(0, co.order_id, False)
                    diag[4] += 1
                    continue
                age = _lookup_age(c_oids, c_times, co.order_id, now, min_life_ns)
                if co.price_tick == want_b and allow_b:
                    b_kept = True
                    diag[3] += 1
                elif should_cancel_bb_order(
                    True, co.price_tick, want_b, allow_b, is_open_b,
                    inst_fair_tick, min_open_edge, band_half_ticks, age, eff_min_life,
                ):
                    hbt.cancel(0, co.order_id, False)
                    diag[4] += 1
                else:
                    b_kept = True
                    diag[5] += 1
            elif co.side == SELL:
                a_open += 1
                if not co.cancellable:
                    a_kept = True
                    continue
                if a_kept:
                    hbt.cancel(0, co.order_id, False)
                    diag[4] += 1
                    continue
                age = _lookup_age(c_oids, c_times, co.order_id, now, min_life_ns)
                if co.price_tick == want_a and allow_a:
                    a_kept = True
                    diag[3] += 1
                elif should_cancel_bb_order(
                    False, co.price_tick, want_a, allow_a, is_open_a,
                    inst_fair_tick, min_open_edge, band_half_ticks, age, eff_min_life,
                ):
                    hbt.cancel(0, co.order_id, False)
                    diag[4] += 1
                else:
                    a_kept = True
                    diag[5] += 1

        if allow_b and b_open == 0 and (now - last_sub_b_ns >= SUBMIT_COOLDOWN_NS):
            raw_qb = abs(pos_c) if (pos_c < -dust and abs(pos_c) < order_qty) else order_qty
            qty_b = _round_lot(raw_qb, lot_c)
            hbt.submit_buy_order(0, oid, want_b * tick_c, qty_b, GTX, LIMIT, False)
            c_slot = _record_sub(c_oids, c_times, c_slot, oid, now)
            last_sub_b_ns = now
            oid += 1
            diag[2] += 1

        if allow_a and a_open == 0 and (now - last_sub_a_ns >= SUBMIT_COOLDOWN_NS):
            raw_qa = abs(pos_c) if (pos_c > dust and abs(pos_c) < order_qty) else order_qty
            qty_a = _round_lot(raw_qa, lot_c)
            hbt.submit_sell_order(0, oid, want_a * tick_c, qty_a, GTX, LIMIT, False)
            c_slot = _record_sub(c_oids, c_times, c_slot, oid, now)
            last_sub_a_ns = now
            oid += 1
            diag[2] += 1

        diag[0] += 1

    stc = hbt.state_values(0)
    bc_end = hbt.depth(0)
    end_mc = (
        0.5 * (bc_end.best_bid_tick + bc_end.best_ask_tick) * tick_c
        if (bc_end.best_bid_tick > 0 and bc_end.best_ask_tick > bc_end.best_bid_tick and bc_end.best_ask_tick < 1_000_000_000)
        else (prev_mid_c * tick_c if math.isfinite(prev_mid_c) else np.nan)
    )
    end_eq_c = stc.balance + stc.position * end_mc - stc.fee if math.isfinite(end_mc) else np.nan
    if math.isfinite(end_mc) and out_hour_snaps.shape[0] > 24 and math.isnan(out_hour_snaps[24, 2]):
        out_hour_snaps[24, 0] = stc.position
        out_hour_snaps[24, 1] = 0.0
        out_hour_snaps[24, 2] = end_mc
        out_hour_snaps[24, 3] = prev_mid_u_px if math.isfinite(prev_mid_u_px) else end_mc

    return n_sample, max_abs_c, stc.trading_value, stc.fee, stc.num_trades, end_eq_c, stc.position
