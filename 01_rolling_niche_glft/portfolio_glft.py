"""Route A v6.1 (Audit-Fixed): Multi-coin 0%-fee USDC MM + Hysteresis Microstructure Asymmetric Ladder.

Audit fixes applied (v6.1):
- Fix #5: Final equity (end_eq_tot/c/u) & positions computed at exact same nanosecond snapshot
          as final state_values(0/1) trading_value/fee/num_trades (zero <100ms tail mismatch).
- Fix #6: Exact UTC hourly boundary snapshots (25 slots: 00:00..24:00 UTC) recorded for exact
          real Binance 4h/8h historical funding rate accounting.
- Fix #7: Fixed 1440-slot absolute UTC-minute equity array (eq_utc_1m) aligned strictly to
          (now - day_start_ns) // 60e9 for exact multi-coin intraday portfolio DD.
- Fix #8: 3-second hysteresis lock (enter=0.45 / exit=0.25 / hold=3.0s) on USDT 3s trade-flow
          shield to eliminate 100ms threshold chatter and slash cxl/fill.
- Fix #9: Clean q_skew (only blends q_net when abs(pos_u) > 0).
"""
import math

import numpy as np
from numba import njit
from hftbacktest import BUY, BUY_EVENT, GTC, GTX, LIMIT, SELL

from glft_core import fit_intensity_from_counts, glft_coefficients, push_change, push_depth

STEP_NS = 100_000_000
STEP_S = 0.1
WARMUP = 6000
WINDOW = 6000
STEPS_1M = 600
MIN_FIT_STEPS = 600
REFIT_EVERY = 50
GRID = 10
MAX_BINS = 1000
MIN_COUNT = 10
MAX_HALF_BP = 100.0
SPR_EMA_HALF_LIFE_S = 300.0
SIG_REF_HALF_LIFE_S = 1800.0
FLOW_WIN_STEPS = 30                      # 3.0s USDT signed trade flow at 100ms
FLOW_MIN_NOTIONAL = 500.0                # ignore tiny noise prints (< $500 / 3s)
USDT_PASSIVE_MIN_LIFE_NS = 500_000_000
USDT_SUBMIT_COOLDOWN_NS = 50_000_000
MAX_LAYERS = 4
TRACK_SLOTS = 16
MIN_NS = 60_000_000_000
HOUR_NS = 3_600_000_000_000

DIAG_NAMES = (
    'decisions',
    'basis_missing_skips',
    'usdc_submits',
    'usdc_kept_exact',
    'usdc_cancels',
    'usdc_kept_hyst',
    'usdt_maker_submits',
    'usdt_taker_submits',
    'usdt_cancels',
    'flow_shield_bid',
    'flow_shield_ask',
    'vol_cap_tight_steps',
    'spr_gate_steps',
)


@njit(cache=False)
def should_cancel_order(is_buy, order_tick, want_tick, res_tick, allow,
                        tol_threat_ticks, tol_safe_ticks, hard_min_dist_ticks,
                        age_ns, min_life_ns):
    """Deadband + min-life requote guard with anti-churn invariant."""
    if not allow:
        return True
    if order_tick == want_tick:
        return False
    if is_buy:
        if hard_min_dist_ticks > 0.0 and order_tick > res_tick - hard_min_dist_ticks and order_tick > want_tick:
            return True
        if age_ns < min_life_ns:
            return False
        if order_tick > want_tick:
            return (order_tick - want_tick) > tol_threat_ticks
        return (want_tick - order_tick) > tol_safe_ticks
    if hard_min_dist_ticks > 0.0 and order_tick < res_tick + hard_min_dist_ticks and order_tick < want_tick:
        return True
    if age_ns < min_life_ns:
        return False
    if order_tick < want_tick:
        return (want_tick - order_tick) > tol_threat_ticks
    return (order_tick - want_tick) > tol_safe_ticks


@njit(cache=False)
def compute_vol_cap(max_units, vol_cap_mode, sigma_eff, ema_sigma_ref,
                    px_per_bp, vol_ref_bp, vol_q_min, vol_zero_thr):
    """Compute (eff_max_units, vol_ratio) using volatility-standardized risk budget q * sigma."""
    if vol_cap_mode == 0 or sigma_eff <= 0.0 or px_per_bp <= 0.0:
        return max_units, 1.0
    m_rel = (sigma_eff / ema_sigma_ref) if (ema_sigma_ref > 0.0) else 1.0
    sigma_eff_bp = sigma_eff / px_per_bp
    m_abs = (sigma_eff_bp / vol_ref_bp) if (vol_ref_bp > 0.0) else 1.0
    ratio = 1.0
    if m_rel > ratio:
        ratio = m_rel
    if m_abs > ratio:
        ratio = m_abs
    if vol_zero_thr > 0.0 and ratio >= vol_zero_thr:
        return 0.0, ratio
    dyn = math.floor(max_units / ratio + 1e-9)
    if dyn < vol_q_min:
        dyn = vol_q_min
    if dyn > max_units:
        dyn = max_units
    return dyn, ratio


@njit(cache=False)
def compute_asym_ladder(fair_tick, q_skew, half_bid_ticks, half_ask_ticks, skew_ticks,
                        bb, ba, allow_inside, n_bid_layers, n_ask_layers,
                        step_bid_ticks, step_ask_ticks, out_bids, out_asks):
    """Compute strictly passive asymmetric bid/ask ladder ticks."""
    b1 = int(math.floor(fair_tick - half_bid_ticks - skew_ticks * q_skew))
    a1 = int(math.ceil(fair_tick + half_ask_ticks - skew_ticks * q_skew))
    if allow_inside:
        if b1 > ba - 1:
            b1 = ba - 1
        if a1 < bb + 1:
            a1 = bb + 1
    else:
        if b1 > bb:
            b1 = bb
        if a1 < ba:
            a1 = ba
    if b1 >= a1:
        b1 = bb
        a1 = ba

    sb = step_bid_ticks if step_bid_ticks >= 1 else 1
    sa = step_ask_ticks if step_ask_ticks >= 1 else 1
    nl_b = n_bid_layers if n_bid_layers <= MAX_LAYERS else MAX_LAYERS
    nl_a = n_ask_layers if n_ask_layers <= MAX_LAYERS else MAX_LAYERS

    nb = 0
    for i in range(nl_b):
        px = b1 - i * sb
        if px > 0:
            out_bids[nb] = px
            nb += 1
    na = 0
    for i in range(nl_a):
        px = a1 + i * sa
        if px > 0:
            out_asks[na] = px
            na += 1
    return nb, na


@njit(cache=False)
def update_flow_shields(now, flow_imb, flow_enter, flow_exit, hold_ns,
                        sh_b_on, sh_b_until, sh_a_on, sh_a_until):
    """Stateful hysteresis update for bid/ask anti-waterfall shields."""
    if flow_imb <= -flow_enter:
        sh_b_on = True
        sh_b_until = now + hold_ns
    elif sh_b_on and now >= sh_b_until and flow_imb > -flow_exit:
        sh_b_on = False

    if flow_imb >= flow_enter:
        sh_a_on = True
        sh_a_until = now + hold_ns
    elif sh_a_on and now >= sh_a_until and flow_imb < flow_exit:
        sh_a_on = False

    return sh_b_on, sh_b_until, sh_a_on, sh_a_until


@njit(cache=False)
def asym_layer_policy(n_layers, q_c, sh_b_on, sh_a_on, asym_mode, inv_cap_l2, widen_mult):
    """Determine (want_bid_layers, want_ask_layers, bid_half_mult, ask_half_mult)."""
    nl_b = n_layers
    nl_a = n_layers
    mb = 1.0
    ma = 1.0
    if asym_mode == 0:
        return nl_b, nl_a, mb, ma

    if sh_b_on:
        if nl_b > 1:
            nl_b = 1
        mb = widen_mult
    if sh_a_on:
        if nl_a > 1:
            nl_a = 1
        ma = widen_mult

    if inv_cap_l2 > 0.0:
        if q_c >= inv_cap_l2 - 1e-9 and nl_b > 1:
            nl_b = 1
        if q_c <= -inv_cap_l2 + 1e-9 and nl_a > 1:
            nl_a = 1

    return nl_b, nl_a, mb, ma


@njit(cache=False)
def match_ladder_side(is_buy, ord_px, ord_cxl, ord_age, n_ord,
                      want_px, n_want, res_tick,
                      tol_threat, tol_safe, hard_min_dist, min_life_ns,
                      out_cancel, out_submit):
    """Queue-preserving two-pass matching between resting orders and desired ladder."""
    ord_matched = np.zeros(MAX_LAYERS * 2, np.int8)
    want_matched = np.zeros(MAX_LAYERS, np.int8)
    for i in range(n_ord):
        out_cancel[i] = 0
    for j in range(n_want):
        out_submit[j] = 0

    n_exact = 0
    n_hyst = 0
    n_cxl = 0

    # Pass 1: Exact tick match (100% queue preservation)
    for i in range(n_ord):
        px = ord_px[i]
        for j in range(n_want):
            if want_matched[j] == 0 and px == want_px[j]:
                ord_matched[i] = 1
                want_matched[j] = 1
                n_exact += 1
                break

    # Pass 2: In-flight orders reserve nearest unmatched target
    for i in range(n_ord):
        if ord_matched[i] == 0 and ord_cxl[i] == 0:
            best_j = -1
            best_d = 1_000_000_000
            for j in range(n_want):
                if want_matched[j] == 0:
                    d = abs(ord_px[i] - want_px[j])
                    if d < best_d:
                        best_d = d
                        best_j = j
            if best_j >= 0:
                ord_matched[i] = 1
                want_matched[best_j] = 1

    # Pass 3: Deadband / min-life matching
    for _ in range(n_ord):
        best_i = -1
        best_j = -1
        best_d = 1_000_000_000
        for i in range(n_ord):
            if ord_matched[i] == 0 and ord_cxl[i] == 1:
                for j in range(n_want):
                    if want_matched[j] == 0:
                        d = abs(ord_px[i] - want_px[j])
                        if d < best_d:
                            best_d = d
                            best_i = i
                            best_j = j
        if best_i < 0:
            break
        do_c = should_cancel_order(
            is_buy, ord_px[best_i], want_px[best_j], res_tick, True,
            tol_threat, tol_safe, hard_min_dist, ord_age[best_i], min_life_ns,
        )
        ord_matched[best_i] = 1
        if do_c:
            out_cancel[best_i] = 1
            n_cxl += 1
        else:
            want_matched[best_j] = 1
            n_hyst += 1

    # Pass 4: Cancel excess orders
    for i in range(n_ord):
        if ord_matched[i] == 0 and ord_cxl[i] == 1:
            out_cancel[i] = 1
            n_cxl += 1

    # Pass 5: Submit missing targets within slot cap
    open_slots = n_want - n_ord
    n_sub = 0
    if open_slots > 0:
        for j in range(n_want):
            if want_matched[j] == 0 and open_slots > 0:
                dup = False
                for i in range(n_ord):
                    if ord_px[i] == want_px[j]:
                        dup = True
                        break
                if not dup:
                    out_submit[j] = 1
                    open_slots -= 1
                    n_sub += 1

    return n_exact, n_hyst, n_cxl, n_sub


@njit(cache=False)
def _record_sub_time(oids, times, slot_ptr, oid, now):
    oids[slot_ptr] = oid
    times[slot_ptr] = now
    return (slot_ptr + 1) % TRACK_SLOTS


@njit(cache=False)
def _lookup_age(oids, times, oid, now, default_age):
    for k in range(TRACK_SLOTS):
        if oids[k] == oid:
            d = now - times[k]
            return d if d >= 0 else 0
    return default_age


@njit(cache=False)
def run_portfolio_glft(
    hbt, max_steps, day_start_ns, tick_c, tick_u, common_lot, order_qty, max_units,
    grid_ns, basis, bsigma,
    use_usdt_fair, w_mp, gamma, min_half_bp, k_spr, k_bsig,
    threat_frac, safe_frac, hard_frac, min_tol_threat, min_tol_safe, min_life_ns,
    n_layers, layer_step_f, allow_inside,
    asym_mode, flow_enter, flow_exit, shield_hold_ns, inv_cap_l2, widen_mult,
    vol_cap_mode, vol_ref_bp, vol_q_min, vol_zero_thr, spr_gate_bp, spr_gate_floor_bp,
    hedge_mode, hedge_trig, hedge_stop, max_unhedged_taker,
    out_mid, out_eq_tot, out_eq_c, out_eq_u, out_pos_c, out_pos_u,
    out_eq_utc_1m, out_hour_snaps, diag,
):
    """Audit-fixed dual-asset replay with UTC-aligned portfolio buckets & funding snapshots."""
    if hbt.elapse(0) != 0:
        raise ValueError('cannot initialise dual replay')
    t0 = hbt.current_timestamp
    t_stop = t0 + max_steps * STEP_NS
    next_sample = t0 + STEP_NS
    n_sample = 0

    n_grid = grid_ns.shape[0]
    gp = -1

    alpha_spr = 1.0 - math.exp(-STEP_S * math.log(2.0) / SPR_EMA_HALF_LIFE_S)
    alpha_sref = 1.0 - math.exp(-(REFIT_EVERY * STEP_S) * math.log(2.0) / SIG_REF_HALF_LIFE_S)
    ema_half_spr = np.nan
    ema_sigma_ref = 0.0
    u_sq_ring = np.zeros(STEPS_1M, np.float64)
    u_sq_idx = 0
    u_sq_fill = 0
    u_sq_sum = 0.0
    prev_u_sample_px = np.nan
    sigma_1m_usdt = 0.0

    depth_ring = np.zeros(WINDOW, np.int64)
    counts = np.zeros(MAX_BINS + 1, np.int64)
    chg_ring = np.zeros(WINDOW, np.float64)
    d_idx = d_fill = c_idx = c_fill = 0
    s1 = s2 = 0.0
    prev_mid_c = np.nan
    prev_mid_u_px = np.nan

    fb_ring = np.zeros(FLOW_WIN_STEPS, np.float64)
    fs_ring = np.zeros(FLOW_WIN_STEPS, np.float64)
    f_idx = 0
    fb_sum = 0.0
    fs_sum = 0.0
    flow_imb = 0.0
    sh_b_on = False
    sh_b_until = t0
    sh_a_on = False
    sh_a_until = t0

    a_hat = k_hat = sigma_slow = half = skew = 0.0
    fitted = False

    oid = 1
    c_oids = np.full(TRACK_SLOTS, -1, np.int64)
    c_times = np.zeros(TRACK_SLOTS, np.int64)
    c_slot = 0

    u_oid = -1
    u_sub_ns = t0
    u_is_taker = False
    u_last_sub_ns = t0 - USDT_SUBMIT_COOLDOWN_NS
    u_hedging = False

    prev_bb_c = -1
    prev_ba_c = -1
    prev_bb_u = -1
    prev_ba_u = -1
    prev_mp_dev = 0.0

    max_abs_c = 0.0
    max_abs_net = 0.0

    want_b = np.zeros(MAX_LAYERS, np.int64)
    want_a = np.zeros(MAX_LAYERS, np.int64)
    ord_b_oid = np.zeros(MAX_LAYERS * 2, np.int64)
    ord_b_px = np.zeros(MAX_LAYERS * 2, np.int64)
    ord_b_cxl = np.zeros(MAX_LAYERS * 2, np.int8)
    ord_b_age = np.zeros(MAX_LAYERS * 2, np.int64)
    ord_a_oid = np.zeros(MAX_LAYERS * 2, np.int64)
    ord_a_px = np.zeros(MAX_LAYERS * 2, np.int64)
    ord_a_cxl = np.zeros(MAX_LAYERS * 2, np.int8)
    ord_a_age = np.zeros(MAX_LAYERS * 2, np.int64)
    out_cxl = np.zeros(MAX_LAYERS * 2, np.int8)
    out_sub = np.zeros(MAX_LAYERS, np.int8)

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
            bb_c = bc.best_bid_tick
            ba_c = bc.best_ask_tick
            valid_c = bb_c > 0 and ba_c > bb_c and ba_c < 1_000_000_000
            mid_c = prev_mid_c
            if valid_c:
                mid_c = 0.5 * (bb_c + ba_c)
                hs = 0.5 * (ba_c - bb_c)
                ema_half_spr = hs if math.isnan(ema_half_spr) else ((1.0 - alpha_spr) * ema_half_spr + alpha_spr * hs)
            if valid_c and not math.isnan(prev_mid_c):
                furthest = 0.0
                for tr in hbt.last_trades(0):
                    p = tr.px / tick_c
                    d = (p - prev_mid_c) if (tr.ev & BUY_EVENT) == BUY_EVENT else (prev_mid_c - p)
                    if d > furthest:
                        furthest = d
                dj = int(furthest * GRID)
                if dj > MAX_BINS:
                    dj = MAX_BINS
                d_idx, d_fill = push_depth(depth_ring, d_idx, d_fill, counts, dj)
                c_idx, c_fill, s1, s2 = push_change(chg_ring, c_idx, c_fill, s1, s2, mid_c - prev_mid_c)
            hbt.clear_last_trades(0)
            prev_mid_c = mid_c

            # Accumulate strictly causal 3s USDT signed trade flow
            bv_step = 0.0
            sv_step = 0.0
            for tr_u in hbt.last_trades(1):
                notional = tr_u.px * tr_u.qty
                if (tr_u.ev & BUY_EVENT) == BUY_EVENT:
                    bv_step += notional
                else:
                    sv_step += notional
            hbt.clear_last_trades(1)
            fb_sum += bv_step - fb_ring[f_idx]
            fs_sum += sv_step - fs_ring[f_idx]
            fb_ring[f_idx] = bv_step
            fs_ring[f_idx] = sv_step
            f_idx = (f_idx + 1) % FLOW_WIN_STEPS
            tot_fv = fb_sum + fs_sum
            flow_imb = ((fb_sum - fs_sum) / tot_fv) if tot_fv >= FLOW_MIN_NOTIONAL else 0.0

            if asym_mode == 1:
                sh_b_on, sh_b_until, sh_a_on, sh_a_until = update_flow_shields(
                    now, flow_imb, flow_enter, flow_exit, shield_hold_ns,
                    sh_b_on, sh_b_until, sh_a_on, sh_a_until,
                )

            bu = hbt.depth(1)
            bb_u = bu.best_bid_tick
            ba_u = bu.best_ask_tick
            if bb_u > 0 and ba_u > bb_u and ba_u < 1_000_000_000:
                cur_u_px = 0.5 * (bb_u + ba_u) * tick_u
                if math.isfinite(prev_u_sample_px):
                    du = (cur_u_px - prev_u_sample_px) / tick_c
                    sq = du * du
                    if u_sq_fill == STEPS_1M:
                        u_sq_sum -= u_sq_ring[u_sq_idx]
                    else:
                        u_sq_fill += 1
                    u_sq_ring[u_sq_idx] = sq
                    u_sq_sum += sq
                    u_sq_idx = (u_sq_idx + 1) % STEPS_1M
                    sigma_1m_usdt = math.sqrt((u_sq_sum / u_sq_fill) / STEP_S) if (u_sq_fill >= 100 and u_sq_sum > 0.0) else 0.0
                prev_u_sample_px = cur_u_px
                prev_mid_u_px = cur_u_px

            if n_sample % REFIT_EVERY == 0 and d_fill >= MIN_FIT_STEPS:
                a, k, ok = fit_intensity_from_counts(counts, d_fill * STEP_S, MIN_COUNT)
                mean = s1 / c_fill
                var = s2 / c_fill - mean * mean
                sigma_slow = math.sqrt(var / STEP_S) if var > 0.0 else 0.0
                if sigma_slow > 0.0:
                    ema_sigma_ref = sigma_slow if ema_sigma_ref <= 0.0 else ((1.0 - alpha_sref) * ema_sigma_ref + alpha_sref * sigma_slow)
                if ok:
                    a_hat = a
                    k_hat = k * GRID
                    fitted = True
                if fitted and sigma_slow > 0.0:
                    half, skew = glft_coefficients(a_hat, k_hat, sigma_slow, gamma, 1.0)

            stc = hbt.state_values(0)
            stu = hbt.state_values(1)
            mc_px = mid_c * tick_c if math.isfinite(mid_c) else np.nan
            mu_px = prev_mid_u_px if math.isfinite(prev_mid_u_px) else mc_px
            ec = stc.balance + stc.position * mc_px - stc.fee if math.isfinite(mc_px) else np.nan
            eu = stu.balance + stu.position * mu_px - stu.fee if math.isfinite(mu_px) else np.nan
            etot = (ec + eu) if (math.isfinite(ec) and math.isfinite(eu)) else np.nan

            out_mid[n_sample] = mc_px
            out_eq_c[n_sample] = ec
            out_eq_u[n_sample] = eu
            out_eq_tot[n_sample] = etot
            out_pos_c[n_sample] = stc.position
            out_pos_u[n_sample] = stu.position

            # Fix #7: write into absolute UTC-minute bucket (0..1439)
            if now >= day_start_ns and math.isfinite(etot):
                m_idx = (now - day_start_ns) // MIN_NS
                if 0 <= m_idx < out_eq_utc_1m.shape[0]:
                    out_eq_utc_1m[m_idx] = etot

            # Fix #6: record exact UTC hourly snapshots (0..24) for real 4h/8h funding rate settlement
            if now >= day_start_ns and math.isfinite(mc_px):
                h_idx = (now - day_start_ns) // HOUR_NS
                if 0 <= h_idx < out_hour_snaps.shape[0]:
                    # Record first observation at/after each UTC hour boundary
                    if math.isnan(out_hour_snaps[h_idx, 2]):
                        out_hour_snaps[h_idx, 0] = stc.position
                        out_hour_snaps[h_idx, 1] = stu.position
                        out_hour_snaps[h_idx, 2] = mc_px
                        out_hour_snaps[h_idx, 3] = mu_px if math.isfinite(mu_px) else mc_px

            n_sample += 1
            next_sample += STEP_NS
            sample_event = True

        if now >= t_stop or n_sample <= WARMUP:
            if status == 3:
                hbt.clear_inactive_orders(0)
                hbt.clear_inactive_orders(1)
            continue

        bc = hbt.depth(0)
        bb_c = bc.best_bid_tick
        ba_c = bc.best_ask_tick
        bu = hbt.depth(1)
        bb_u = bu.best_bid_tick
        ba_u = bu.best_ask_tick

        c_ok = bb_c > 0 and ba_c > bb_c and ba_c < 1_000_000_000
        u_ok = bb_u > 0 and ba_u > bb_u and ba_u < 1_000_000_000
        if not (c_ok and u_ok):
            if status == 3:
                hbt.clear_inactive_orders(0)
                hbt.clear_inactive_orders(1)
            continue

        # Workaround upstream hftbacktest 2.4.4 ROIVectorMarketDepth.best_bid_qty typo
        bq_u = bu.bid_qty_at_tick(bb_u)
        aq_u = bu.ask_qty_at_tick(ba_u)
        denom_u = bq_u + aq_u
        mp_dev_u = (0.5 * (ba_u - bb_u) * tick_u * (bq_u - aq_u) / denom_u) if denom_u > 0.0 else 0.0

        bbo_changed = (
            bb_c != prev_bb_c or ba_c != prev_ba_c or
            bb_u != prev_bb_u or ba_u != prev_ba_u or
            abs(mp_dev_u - prev_mp_dev) > 0.1 * tick_u
        )
        if status == 2 and not sample_event and not bbo_changed:
            continue

        prev_bb_c = bb_c
        prev_ba_c = ba_c
        prev_bb_u = bb_u
        prev_ba_u = ba_u
        prev_mp_dev = mp_dev_u

        hbt.clear_inactive_orders(0)
        hbt.clear_inactive_orders(1)

        pos_c = hbt.position(0)
        pos_u = hbt.position(1)
        net_pos = pos_c + pos_u
        if abs(pos_c) > max_abs_c:
            max_abs_c = abs(pos_c)
        if abs(net_pos) > max_abs_net:
            max_abs_net = abs(net_pos)

        while gp + 1 < n_grid and grid_ns[gp + 1] < now:
            gp += 1
        cur_basis = np.nan
        cur_bsig = 0.0
        if gp >= 0 and math.isfinite(basis[gp]):
            cur_basis = basis[gp]
            if math.isfinite(bsigma[gp]) and bsigma[gp] > 0.0:
                cur_bsig = bsigma[gp]

        # PART 1: Asset 1 (USDT) Dynamic / Tail-Only Hedger
        if hedge_mode > 0:
            net_abs = abs(net_pos)
            net_units = net_abs / order_qty
            target_keep = hedge_stop * order_qty
            excess_abs = net_abs - target_keep if (hedge_mode == 1 and hedge_stop > 0.0) else net_abs
            if excess_abs < 0.0:
                excess_abs = 0.0
            need_lots = int(math.floor(excess_abs / common_lot + 1e-6))
            need_qty = need_lots * common_lot
            want_u_side = SELL if net_pos > 0.0 else BUY

            stop_thr = (hedge_stop + 0.5) if hedge_stop > 0.0 else 0.5
            if net_units >= hedge_trig - 1e-6:
                u_hedging = True
            elif net_units < stop_thr - 1e-6 or need_lots == 0:
                u_hedging = False

            u_open = 0
            u_vals = hbt.orders(1).values()
            while u_vals.has_next():
                uo = u_vals.get()
                u_open += 1
                if not uo.cancellable:
                    continue
                do_cxl_u = False
                if not u_hedging or uo.side != want_u_side:
                    do_cxl_u = True
                elif hedge_mode == 1 and net_units >= max_unhedged_taker - 1e-6 and not u_is_taker:
                    do_cxl_u = True
                elif uo.leaves_qty > need_qty + 0.5 * common_lot:
                    do_cxl_u = True
                elif u_is_taker:
                    do_cxl_u = True
                else:
                    u_age = (now - u_sub_ns) if uo.order_id == u_oid else USDT_PASSIVE_MIN_LIFE_NS
                    if u_age >= USDT_PASSIVE_MIN_LIFE_NS:
                        if uo.side == SELL and uo.price_tick > ba_u:
                            do_cxl_u = True
                        elif uo.side == BUY and uo.price_tick < bb_u:
                            do_cxl_u = True
                if do_cxl_u:
                    hbt.cancel(1, uo.order_id, False)
                    diag[8] += 1

            if u_hedging and u_open == 0 and need_qty >= common_lot - 1e-12:
                use_taker = (hedge_mode == 2) or (hedge_mode == 1 and net_units >= max_unhedged_taker - 1e-6)
                if use_taker:
                    if want_u_side == SELL:
                        px_t = (bb_u - 50 if bb_u > 51 else 1) * tick_u
                        hbt.submit_sell_order(1, oid, px_t, need_qty, GTC, LIMIT, False)
                    else:
                        px_t = (ba_u + 50) * tick_u
                        hbt.submit_buy_order(1, oid, px_t, need_qty, GTC, LIMIT, False)
                    u_oid = oid
                    u_sub_ns = now
                    u_last_sub_ns = now
                    u_is_taker = True
                    oid += 1
                    diag[7] += 1
                elif now - u_last_sub_ns >= USDT_SUBMIT_COOLDOWN_NS:
                    if want_u_side == SELL:
                        px_m = (ba_u - 1 if (ba_u - bb_u) >= 2 else ba_u) * tick_u
                        hbt.submit_sell_order(1, oid, px_m, need_qty, GTX, LIMIT, False)
                    else:
                        px_m = (bb_u + 1 if (ba_u - bb_u) >= 2 else bb_u) * tick_u
                        hbt.submit_buy_order(1, oid, px_m, need_qty, GTX, LIMIT, False)
                    u_oid = oid
                    u_sub_ns = now
                    u_last_sub_ns = now
                    u_is_taker = False
                    oid += 1
                    diag[6] += 1

        # PART 2: Asset 0 (USDC) Asymmetric Microstructure Ladder MM
        mid_c = 0.5 * (bb_c + ba_c)
        mid_u_px = 0.5 * (bb_u + ba_u) * tick_u
        if use_usdt_fair:
            if not math.isfinite(cur_basis):
                diag[1] += 1
                continue
            fair_tick = (mid_u_px - cur_basis + w_mp * mp_dev_u) / tick_c
        else:
            fair_tick = mid_c

        px_per_bp = mid_c * 1e-4
        max_half_ticks = MAX_HALF_BP * px_per_bp
        sigma_eff = sigma_1m_usdt if sigma_1m_usdt > sigma_slow else sigma_slow
        eff_max_units, vol_ratio = compute_vol_cap(
            max_units, vol_cap_mode, sigma_eff, ema_sigma_ref,
            px_per_bp, vol_ref_bp, vol_q_min, vol_zero_thr,
        )
        if vol_cap_mode > 0 and eff_max_units < max_units - 1e-9:
            diag[11] += 1

        eff_min_bp = min_half_bp
        if spr_gate_bp > 0.0 and math.isfinite(ema_half_spr):
            if (2.0 * ema_half_spr) / px_per_bp < spr_gate_bp:
                diag[12] += 1
                if spr_gate_floor_bp > eff_min_bp:
                    eff_min_bp = spr_gate_floor_bp
                if eff_max_units > 4.0:
                    eff_max_units = 4.0

        floor_ticks = eff_min_bp * px_per_bp
        if k_spr > 0.0 and math.isfinite(ema_half_spr):
            spr_fl = k_spr * ema_half_spr
            if spr_fl > floor_ticks:
                floor_ticks = spr_fl
        if k_bsig > 0.0 and cur_bsig > 0.0:
            bsig_fl = k_bsig * (cur_bsig / tick_c)
            if bsig_fl > floor_ticks:
                floor_ticks = bsig_fl

        cur_half = half
        cur_skew = skew
        if fitted and sigma_slow > 0.0:
            if vol_cap_mode > 0 and sigma_eff > sigma_slow:
                cur_half, cur_skew = glft_coefficients(a_hat, k_hat, sigma_eff, gamma, 1.0)
        elif floor_ticks > 0.0:
            cur_half = floor_ticks
            cur_skew = 0.0
        else:
            continue

        base_half = cur_half if cur_half >= floor_ticks else floor_ticks
        if base_half > max_half_ticks:
            base_half = max_half_ticks

        q_c = pos_c / order_qty
        q_net = net_pos / order_qty
        q_skew = (q_net + 0.15 * q_c) if (hedge_mode > 0 and abs(pos_u) > 1e-12) else q_c
        if vol_cap_mode > 0 and abs(q_c) > eff_max_units + 1e-9:
            cur_skew = cur_skew * (vol_ratio if vol_ratio < 3.0 else 3.0)

        nl_b, nl_a, mult_b, mult_a = asym_layer_policy(
            n_layers, q_c, sh_b_on, sh_a_on, asym_mode, inv_cap_l2, widen_mult,
        )
        if asym_mode == 1:
            if sh_b_on:
                diag[9] += 1
            if sh_a_on:
                diag[10] += 1

        half_b = base_half * mult_b
        half_a = base_half * mult_a
        if half_b > max_half_ticks:
            half_b = max_half_ticks
        if half_a > max_half_ticks:
            half_a = max_half_ticks

        step_b = int(round(layer_step_f * base_half))
        if step_b < 1:
            step_b = 1
        step_a = step_b

        nb_all, na_all = compute_asym_ladder(
            fair_tick, q_skew, half_b, half_a, cur_skew, bb_c, ba_c,
            allow_inside, nl_b, nl_a, step_b, step_a, want_b, want_a,
        )

        rem_b = int(math.floor(eff_max_units - q_c + 1e-9))
        rem_a = int(math.floor(eff_max_units + q_c + 1e-9))
        if q_c < -1e-9 and rem_b < 1:
            rem_b = 1
        elif rem_b < 0:
            rem_b = 0
        if q_c > 1e-9 and rem_a < 1:
            rem_a = 1
        elif rem_a < 0:
            rem_a = 0
        nb = nb_all if nb_all < rem_b else rem_b
        na = na_all if na_all < rem_a else rem_a

        res_tick = fair_tick - cur_skew * q_skew
        tol_threat = max(min_tol_threat, int(math.floor(threat_frac * base_half)))
        tol_safe = max(min_tol_safe, int(math.floor(safe_frac * base_half)))
        hard_min_b = hard_frac * half_b
        hard_min_a = hard_frac * half_a

        n_ob = 0
        n_oa = 0
        c_vals = hbt.orders(0).values()
        while c_vals.has_next():
            co = c_vals.get()
            if co.side == BUY and n_ob < MAX_LAYERS * 2:
                ord_b_oid[n_ob] = co.order_id
                ord_b_px[n_ob] = co.price_tick
                ord_b_cxl[n_ob] = 1 if co.cancellable else 0
                ord_b_age[n_ob] = _lookup_age(c_oids, c_times, co.order_id, now, min_life_ns)
                n_ob += 1
            elif co.side == SELL and n_oa < MAX_LAYERS * 2:
                ord_a_oid[n_oa] = co.order_id
                ord_a_px[n_oa] = co.price_tick
                ord_a_cxl[n_oa] = 1 if co.cancellable else 0
                ord_a_age[n_oa] = _lookup_age(c_oids, c_times, co.order_id, now, min_life_ns)
                n_oa += 1

        ex_b, hy_b, _, _ = match_ladder_side(
            True, ord_b_px, ord_b_cxl, ord_b_age, n_ob,
            want_b, nb, res_tick, tol_threat, tol_safe, hard_min_b, min_life_ns,
            out_cxl, out_sub,
        )
        diag[3] += ex_b
        diag[5] += hy_b
        for i in range(n_ob):
            if out_cxl[i] == 1:
                hbt.cancel(0, ord_b_oid[i], False)
                diag[4] += 1
        for j in range(nb):
            if out_sub[j] == 1:
                hbt.submit_buy_order(0, oid, want_b[j] * tick_c, order_qty, GTX, LIMIT, False)
                c_slot = _record_sub_time(c_oids, c_times, c_slot, oid, now)
                oid += 1
                diag[2] += 1

        ex_a, hy_a, _, _ = match_ladder_side(
            False, ord_a_px, ord_a_cxl, ord_a_age, n_oa,
            want_a, na, res_tick, tol_threat, tol_safe, hard_min_a, min_life_ns,
            out_cxl, out_sub,
        )
        diag[3] += ex_a
        diag[5] += hy_a
        for i in range(n_oa):
            if out_cxl[i] == 1:
                hbt.cancel(0, ord_a_oid[i], False)
                diag[4] += 1
        for j in range(na):
            if out_sub[j] == 1:
                hbt.submit_sell_order(0, oid, want_a[j] * tick_c, order_qty, GTX, LIMIT, False)
                c_slot = _record_sub_time(c_oids, c_times, c_slot, oid, now)
                oid += 1
                diag[2] += 1

        diag[0] += 1

    # Fix #5: Exact same-nanosecond end-of-replay equity & state snapshot
    stc = hbt.state_values(0)
    stu = hbt.state_values(1)
    bc_end = hbt.depth(0)
    bu_end = hbt.depth(1)
    end_mc = (
        0.5 * (bc_end.best_bid_tick + bc_end.best_ask_tick) * tick_c
        if (bc_end.best_bid_tick > 0 and bc_end.best_ask_tick > bc_end.best_bid_tick and bc_end.best_ask_tick < 1_000_000_000)
        else (prev_mid_c * tick_c if math.isfinite(prev_mid_c) else np.nan)
    )
    end_mu = (
        0.5 * (bu_end.best_bid_tick + bu_end.best_ask_tick) * tick_u
        if (bu_end.best_bid_tick > 0 and bu_end.best_ask_tick > bu_end.best_bid_tick and bu_end.best_ask_tick < 1_000_000_000)
        else (prev_mid_u_px if math.isfinite(prev_mid_u_px) else end_mc)
    )
    end_eq_c = stc.balance + stc.position * end_mc - stc.fee if math.isfinite(end_mc) else np.nan
    end_eq_u = stu.balance + stu.position * end_mu - stu.fee if math.isfinite(end_mu) else np.nan
    end_eq_tot = (end_eq_c + end_eq_u) if (math.isfinite(end_eq_c) and math.isfinite(end_eq_u)) else np.nan

    # Record final slot 24 (24:00 UTC) funding snapshot if not yet filled
    if math.isfinite(end_mc) and out_hour_snaps.shape[0] > 24 and math.isnan(out_hour_snaps[24, 2]):
        out_hour_snaps[24, 0] = stc.position
        out_hour_snaps[24, 1] = stu.position
        out_hour_snaps[24, 2] = end_mc
        out_hour_snaps[24, 3] = end_mu if math.isfinite(end_mu) else end_mc

    return (
        n_sample, max_abs_c, max_abs_net,
        stc.trading_value, stc.fee, stc.num_trades,
        stu.trading_value, stu.fee, stu.num_trades,
        end_eq_tot, end_eq_c, end_eq_u, stc.position, stu.position,
    )
