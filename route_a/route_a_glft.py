"""Route A v3: Live-ready USDT-anchored GLFT with deadband + min-life requote throttle,
inventory holding-time urgency, and realistic IOC stop-loss.

Strictly causal replay on hftbacktest 2.4.4.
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
MIN_FIT_STEPS = 600
REFIT_EVERY = 50
GRID = 10
MAX_BINS = 1000
MIN_COUNT = 10
MAX_HALF_BP = 80.0
SPR_EMA_HALF_LIFE_S = 300.0
SL_COOLDOWN_NS = 60_000_000_000

DIAG_NAMES = (
    'decisions',
    'sig_price_updates',
    'basis_missing_skips',
    'fallback_fit_steps',
    'hyst_kept_bid',
    'hyst_kept_ask',
    'cancel_threat_bid',
    'cancel_threat_ask',
    'cancel_tighten_bid',
    'cancel_tighten_ask',
    'clamped_quotes',
    'stop_loss_triggers',
)


@njit(cache=False)
def should_cancel_v3(is_buy, order_tick, want_tick, fair_tick, allow,
                     tol_threat_ticks, tol_safe_ticks, hard_min_dist_ticks,
                     age_ns, min_life_ns):
    """Event-driven deadband + minimum order lifetime requote control.

    - Inventory limit or hard safety breach (< hard_min_dist from fair): cancel IMMEDIATELY (0ms).
    - Non-emergency threat/tighten: cancel only if deviation > tol AND order age >= min_life_ns.
    """
    if not allow:
        return True, 1
    if is_buy:
        if hard_min_dist_ticks > 0.0 and order_tick > fair_tick - hard_min_dist_ticks:
            return True, 1
        if age_ns < min_life_ns:
            return False, 0
        if order_tick > want_tick:
            if order_tick - want_tick > tol_threat_ticks:
                return True, 1
            return False, 0
        if want_tick - order_tick > tol_safe_ticks:
            return True, 2
        return False, 0
    if hard_min_dist_ticks > 0.0 and order_tick < fair_tick + hard_min_dist_ticks:
        return True, 1
    if age_ns < min_life_ns:
        return False, 0
    if order_tick < want_tick:
        if want_tick - order_tick > tol_threat_ticks:
            return True, 1
        return False, 0
    if order_tick - want_tick > tol_safe_ticks:
        return True, 2
    return False, 0


@njit(cache=False)
def compute_quotes(fair_tick, q, half_bid_ticks, half_ask_ticks, skew_ticks,
                   bb, ba, allow_inside_spread):
    """Compute strictly passive GTX bid/ask ticks."""
    bid = math.floor(fair_tick - half_bid_ticks - skew_ticks * q)
    ask = math.ceil(fair_tick + half_ask_ticks - skew_ticks * q)
    clamped = 0
    if allow_inside_spread:
        if bid > ba - 1:
            bid = ba - 1
            clamped = 1
        if ask < bb + 1:
            ask = bb + 1
            clamped = 1
    else:
        if bid > bb:
            bid = bb
            clamped = 1
        if ask < ba:
            ask = ba
            clamped = 1
    if bid >= ask:
        bid = bb
        ask = ba
        clamped = 1
    return int(bid), int(ask), clamped


@njit(cache=False)
def update_avg_entry(prev_pos, avg_px, side, qty, px):
    """Maintain signed position average entry price for stop-loss monitoring."""
    dq = side * qty
    new_pos = prev_pos + dq
    if abs(new_pos) < 1e-12:
        return 0.0, 0.0
    if prev_pos == 0.0 or (prev_pos * dq > 0.0):
        # Opening or adding
        new_avg = (abs(prev_pos) * avg_px + qty * px) / abs(new_pos)
        return new_pos, new_avg
    if prev_pos * new_pos > 0.0:
        # Partial close: entry price unchanged
        return new_pos, avg_px
    # Flipped sign
    return new_pos, px


@njit(cache=False)
def run_route_a_glft(
    hbt, max_steps, tick, lot, order_qty, max_units,
    sig_ts, sig_mid, sig_mp_dev, grid_ns, basis, bsigma,
    use_usdt_fair, w_mp, gamma, min_half_bp, k_spr, k_bsig,
    threat_frac, safe_frac, hard_frac, min_tol_threat, min_tol_safe,
    min_life_ns, hold_urgency_s, stop_loss_bp, allow_inside_spread,
    out_mid, out_eq, out_pos, fills, fits, diag,
):
    """Event-driven Route A v3 replay."""
    if hbt.elapse(0) != 0:
        raise ValueError('cannot initialise replay')
    t0 = hbt.current_timestamp
    t_stop = t0 + max_steps * STEP_NS
    next_sample = t0 + STEP_NS
    n_sample = 0
    n_sig = sig_ts.shape[0]
    sp = 0
    while sp < n_sig and sig_ts[sp] < t0:
        sp += 1

    latest_sig = np.nan
    latest_mp_dev = 0.0
    alpha_spr = 1.0 - math.exp(-STEP_S * math.log(2.0) / SPR_EMA_HALF_LIFE_S)
    ema_half_spr = np.nan

    depth_ring = np.zeros(WINDOW, np.int64)
    counts = np.zeros(MAX_BINS + 1, np.int64)
    chg_ring = np.zeros(WINDOW, np.float64)
    d_idx = d_fill = c_idx = c_fill = 0
    s1 = s2 = 0.0
    prev_mid = np.nan

    a_hat = k_hat = sigma_slow = half = skew = 0.0
    fitted = False
    n_fit = 0

    oid = 1
    bid_oid = -1
    bid_leaves = 0.0
    bid_sub_ns = t0
    ask_oid = -1
    ask_leaves = 0.0
    ask_sub_ns = t0

    tracked_pos = 0.0
    pos_avg_px = 0.0
    inv_since_ns = 0
    sl_cooldown_until = 0

    n_fill = submits = cancels = n_sig_events = n_feed = n_resp = 0
    max_pos = 0.0
    now = t0

    while now < t_stop:
        due = next_sample
        if sp < n_sig and sig_ts[sp] < due:
            due = sig_ts[sp]
        if t_stop < due:
            due = t_stop

        status = 0
        if due > now:
            status = hbt.wait_next_feed(True, due - now)
            if status == 1:
                break
            if status < 0:
                raise ValueError('HBT wait_next_feed returned negative error status')
            now = hbt.current_timestamp
            if now > due:
                raise ValueError('HBT overshot event deadline')
            if status == 2:
                n_feed += 1
            elif status == 3:
                n_resp += 1

        prior_sig = latest_sig
        sig_event = False
        while sp < n_sig and sig_ts[sp] <= now:
            latest_sig = sig_mid[sp]
            latest_mp_dev = sig_mp_dev[sp]
            sp += 1
            n_sig_events += 1
            sig_event = True
        if sig_event and math.isfinite(prior_sig) and latest_sig != prior_sig:
            diag[1] += 1

        sample_event = False
        if now >= next_sample:
            if now != next_sample:
                raise ValueError('sample clock skipped a 100ms boundary')
            book = hbt.depth(0)
            bb = book.best_bid_tick
            ba = book.best_ask_tick
            valid = bb > 0 and ba > bb and ba < 1_000_000_000
            mid = prev_mid
            if valid:
                mid = (bb + ba) / 2.0
                hs = 0.5 * (ba - bb)
                ema_half_spr = hs if math.isnan(ema_half_spr) else ((1.0 - alpha_spr) * ema_half_spr + alpha_spr * hs)
            if valid and not math.isnan(prev_mid):
                furthest = 0.0
                for tr in hbt.last_trades(0):
                    p = tr.px / tick
                    d = (p - prev_mid) if (tr.ev & BUY_EVENT) == BUY_EVENT else (prev_mid - p)
                    if d > furthest:
                        furthest = d
                dj = int(furthest * GRID)
                if dj > MAX_BINS:
                    dj = MAX_BINS
                d_idx, d_fill = push_depth(depth_ring, d_idx, d_fill, counts, dj)
                c_idx, c_fill, s1, s2 = push_change(chg_ring, c_idx, c_fill, s1, s2, mid - prev_mid)
            hbt.clear_last_trades(0)
            prev_mid = mid

            if n_sample % REFIT_EVERY == 0 and d_fill >= MIN_FIT_STEPS:
                a, k, ok = fit_intensity_from_counts(counts, d_fill * STEP_S, MIN_COUNT)
                mean = s1 / c_fill
                var = s2 / c_fill - mean * mean
                sigma_slow = math.sqrt(var / STEP_S) if var > 0.0 else 0.0
                if ok:
                    a_hat = a
                    k_hat = k * GRID
                    fitted = True
                if fitted and sigma_slow > 0.0:
                    half, skew = glft_coefficients(a_hat, k_hat, sigma_slow, gamma, 1.0)
                if fitted and n_fit < fits.shape[0]:
                    fits[n_fit, 0] = a_hat
                    fits[n_fit, 1] = k_hat
                    fits[n_fit, 2] = sigma_slow
                    fits[n_fit, 3] = half
                    fits[n_fit, 4] = skew
                    n_fit += 1

            st = hbt.state_values(0)
            out_mid[n_sample] = mid * tick
            out_eq[n_sample] = st.balance + st.position * mid * tick - st.fee
            out_pos[n_sample] = st.position
            n_sample += 1
            next_sample += STEP_NS
            sample_event = True

        if not (status == 2 or status == 3 or sig_event or sample_event):
            continue

        pos = hbt.position(0)
        if abs(pos) > max_pos:
            max_pos = abs(pos)

        book = hbt.depth(0)
        bb = book.best_bid_tick
        ba = book.best_ask_tick
        book_ok = bb > 0 and ba > bb and ba < 1_000_000_000
        mid_px = 0.5 * (bb + ba) * tick if book_ok else np.nan

        cur_basis = np.nan
        cur_bsig = 0.0
        if grid_ns.shape[0] > 0:
            gi = np.searchsorted(grid_ns, now, side='left') - 1
            if gi >= 0 and math.isfinite(basis[gi]):
                cur_basis = basis[gi]
                if math.isfinite(bsigma[gi]) and bsigma[gi] > 0.0:
                    cur_bsig = bsigma[gi]
        usdt_fair_px = (latest_sig - cur_basis + w_mp * latest_mp_dev) if (
            math.isfinite(latest_sig) and math.isfinite(cur_basis)
        ) else np.nan

        values = hbt.orders(0).values()
        while values.has_next():
            o = values.get()
            if o.side == BUY:
                prev_l = bid_leaves if o.order_id == bid_oid else o.qty
                filled_now = prev_l - o.leaves_qty
                if filled_now > 1e-12:
                    if n_fill < fills.shape[0]:
                        fills[n_fill, 0] = o.exch_timestamp
                        fills[n_fill, 1] = 1.0
                        fills[n_fill, 2] = o.exec_price
                        fills[n_fill, 3] = filled_now
                        fills[n_fill, 4] = mid_px
                        fills[n_fill, 5] = usdt_fair_px
                        n_fill += 1
                    tracked_pos, pos_avg_px = update_avg_entry(tracked_pos, pos_avg_px, 1.0, filled_now, o.exec_price)
                if o.order_id == bid_oid:
                    bid_leaves = o.leaves_qty
            elif o.side == SELL:
                prev_l = ask_leaves if o.order_id == ask_oid else o.qty
                filled_now = prev_l - o.leaves_qty
                if filled_now > 1e-12:
                    if n_fill < fills.shape[0]:
                        fills[n_fill, 0] = o.exch_timestamp
                        fills[n_fill, 1] = -1.0
                        fills[n_fill, 2] = o.exec_price
                        fills[n_fill, 3] = filled_now
                        fills[n_fill, 4] = mid_px
                        fills[n_fill, 5] = usdt_fair_px
                        n_fill += 1
                    tracked_pos, pos_avg_px = update_avg_entry(tracked_pos, pos_avg_px, -1.0, filled_now, o.exec_price)
                if o.order_id == ask_oid:
                    ask_leaves = o.leaves_qty
        hbt.clear_inactive_orders(0)

        # Sync holding timer with actual hbt position
        if abs(pos) < 0.5 * lot:
            inv_since_ns = 0
            tracked_pos = 0.0
            pos_avg_px = 0.0
        elif inv_since_ns == 0:
            inv_since_ns = now

        if now >= t_stop or n_sample <= WARMUP or not book_ok:
            continue

        # Hard stop-loss check (realistic IOC flatten + 60s cooldown)
        if stop_loss_bp > 0.0 and abs(pos) >= 0.5 * order_qty and pos_avg_px > 0.0 and now >= sl_cooldown_until:
            ref_px = usdt_fair_px if (use_usdt_fair and math.isfinite(usdt_fair_px)) else mid_px
            if math.isfinite(ref_px):
                sgn = 1.0 if pos > 0.0 else -1.0
                unreal_bp = sgn * (ref_px - pos_avg_px) / pos_avg_px * 1e4
                if unreal_bp <= -stop_loss_bp:
                    values = hbt.orders(0).values()
                    while values.has_next():
                        o = values.get()
                        if o.cancellable:
                            hbt.cancel(0, o.order_id, False)
                            cancels += 1
                    close_qty = round(abs(pos) / lot) * lot
                    if close_qty >= lot:
                        if pos > 0.0:
                            px_t = max(bb - 10, 1)
                            hbt.submit_sell_order(0, oid, px_t * tick, close_qty, GTC, LIMIT, False)
                            ask_oid = oid
                            ask_leaves = close_qty
                            ask_sub_ns = now
                        else:
                            px_t = ba + 10
                            hbt.submit_buy_order(0, oid, px_t * tick, close_qty, GTC, LIMIT, False)
                            bid_oid = oid
                            bid_leaves = close_qty
                            bid_sub_ns = now
                        oid += 1
                        submits += 1
                        diag[11] += 1
                        sl_cooldown_until = now + SL_COOLDOWN_NS
                    continue

        if now < sl_cooldown_until:
            values = hbt.orders(0).values()
            while values.has_next():
                o = values.get()
                if o.cancellable:
                    hbt.cancel(0, o.order_id, False)
                    cancels += 1
            continue

        mid = (bb + ba) / 2.0
        px_per_bp = mid * 1e-4
        max_half_ticks = MAX_HALF_BP * px_per_bp

        floor_ticks = min_half_bp * px_per_bp
        if k_spr > 0.0 and math.isfinite(ema_half_spr):
            spr_fl = k_spr * ema_half_spr
            if spr_fl > floor_ticks:
                floor_ticks = spr_fl
        if k_bsig > 0.0 and cur_bsig > 0.0:
            bsig_fl = k_bsig * (cur_bsig / tick)
            if bsig_fl > floor_ticks:
                floor_ticks = bsig_fl

        cur_half = half
        cur_skew = skew
        if fitted and sigma_slow > 0.0:
            pass
        elif floor_ticks > 0.0:
            cur_half = floor_ticks
            cur_skew = max(0.25 * floor_ticks, 0.5)
            diag[3] += 1
        else:
            continue

        if not (math.isfinite(cur_half) and math.isfinite(cur_skew) and cur_half < 1e5 and cur_skew < 1e5):
            continue

        if use_usdt_fair:
            if not math.isfinite(usdt_fair_px):
                diag[2] += 1
                continue
            fair_tick = usdt_fair_px / tick
        else:
            fair_tick = mid

        base_half = cur_half
        if floor_ticks > base_half:
            base_half = floor_ticks
        if base_half > max_half_ticks:
            base_half = max_half_ticks

        # Holding-time urgency ramps unwind skew smoothly when inventory sits too long
        eff_skew = cur_skew
        if hold_urgency_s > 0.0 and inv_since_ns > 0 and now > inv_since_ns:
            held_s = (now - inv_since_ns) * 1e-9
            mult = 1.0 + held_s / hold_urgency_s
            if mult > 3.0:
                mult = 3.0
            eff_skew = cur_skew * mult

        q = pos / order_qty
        want_bid, want_ask, clamped = compute_quotes(
            fair_tick, q, base_half, base_half, eff_skew, bb, ba, allow_inside_spread
        )
        diag[10] += clamped

        tol_threat = max(min_tol_threat, int(math.floor(threat_frac * base_half)))
        tol_safe = max(min_tol_safe, int(math.floor(safe_frac * base_half)))
        hard_min = hard_frac * base_half

        allow_bid = q < max_units - 1e-9 and want_bid > 0
        allow_ask = q > -max_units + 1e-9
        has_bid = False
        has_ask = False

        values = hbt.orders(0).values()
        while values.has_next():
            o = values.get()
            if o.side == BUY:
                has_bid = True
                if o.cancellable:
                    age = now - bid_sub_ns if o.order_id == bid_oid else min_life_ns
                    do_c, reason = should_cancel_v3(
                        True, o.price_tick, want_bid, fair_tick, allow_bid,
                        tol_threat, tol_safe, hard_min, age, min_life_ns
                    )
                    if do_c:
                        hbt.cancel(0, o.order_id, False)
                        cancels += 1
                        diag[6 if reason == 1 else 8] += 1
                    elif o.price_tick != want_bid:
                        diag[4] += 1
            elif o.side == SELL:
                has_ask = True
                if o.cancellable:
                    age = now - ask_sub_ns if o.order_id == ask_oid else min_life_ns
                    do_c, reason = should_cancel_v3(
                        False, o.price_tick, want_ask, fair_tick, allow_ask,
                        tol_threat, tol_safe, hard_min, age, min_life_ns
                    )
                    if do_c:
                        hbt.cancel(0, o.order_id, False)
                        cancels += 1
                        diag[7 if reason == 1 else 9] += 1
                    elif o.price_tick != want_ask:
                        diag[5] += 1

        if allow_bid and not has_bid:
            hbt.submit_buy_order(0, oid, want_bid * tick, order_qty, GTX, LIMIT, False)
            bid_oid = oid
            bid_leaves = order_qty
            bid_sub_ns = now
            oid += 1
            submits += 1
        if allow_ask and not has_ask:
            hbt.submit_sell_order(0, oid, want_ask * tick, order_qty, GTX, LIMIT, False)
            ask_oid = oid
            ask_leaves = order_qty
            ask_sub_ns = now
            oid += 1
            submits += 1
        diag[0] += 1

    values = hbt.orders(0).values()
    while values.has_next():
        o = values.get()
        if o.side == BUY:
            prev_l = bid_leaves if o.order_id == bid_oid else o.qty
            filled_now = prev_l - o.leaves_qty
            if filled_now > 1e-12 and n_fill < fills.shape[0]:
                fills[n_fill, 0] = o.exch_timestamp
                fills[n_fill, 1] = 1.0
                fills[n_fill, 2] = o.exec_price
                fills[n_fill, 3] = filled_now
                fills[n_fill, 4] = np.nan
                fills[n_fill, 5] = np.nan
                n_fill += 1
        elif o.side == SELL:
            prev_l = ask_leaves if o.order_id == ask_oid else o.qty
            filled_now = prev_l - o.leaves_qty
            if filled_now > 1e-12 and n_fill < fills.shape[0]:
                fills[n_fill, 0] = o.exch_timestamp
                fills[n_fill, 1] = -1.0
                fills[n_fill, 2] = o.exec_price
                fills[n_fill, 3] = filled_now
                fills[n_fill, 4] = np.nan
                fills[n_fill, 5] = np.nan
                n_fill += 1

    st = hbt.state_values(0)
    return (n_sample, n_fill, n_fit, submits, cancels, max_pos, n_sig_events,
            n_feed, n_resp, st.trading_value, st.fee, st.num_trades, t0)
