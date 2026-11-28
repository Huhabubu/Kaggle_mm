"""Route A: USDT-anchored wide-spread GLFT with queue-protection hysteresis, fast vol, and toxic-flow widening.

Strictly causal replay on hftbacktest 2.4.4:
- USDT BBO is visible at local_timestamp + 1ns (ordering only).
- Rolling 600s time-weighted basis (USDT_mid - USDC_mid) is queried strictly before `now` (grid_ns[gi] < now).
- Own fills are observed only after order reply latency (`now >= fill_exch_ts + latency_ns`).
- All quotes are strictly GTX post-only (`want_bid <= best_ask_tick - 1`, `want_ask >= best_bid_tick + 1`).
"""
import math

import numpy as np
from numba import njit
from hftbacktest import BUY, BUY_EVENT, FILLED, GTX, LIMIT, SELL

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
MAX_HALF_BP = 50.0
TOX_HALF_LIFE_S = 5.0
FAST_VOL_HALF_LIFE_S = 5.0
TOX_CAP = 6.0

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
)


@njit(cache=False)
def should_cancel(is_buy, order_tick, want_tick, allow, hyst_ticks):
    """Asymmetric queue-protection hysteresis.

    - Threatened side (order closer to fair than want): cancel immediately (0 tolerance).
    - Safe side (order further from fair than want): only cancel to tighten if gap > hyst_ticks.
    """
    if not allow:
        return True, 1
    if is_buy:
        if order_tick > want_tick:
            return True, 1
        if want_tick - order_tick > hyst_ticks:
            return True, 2
        return False, 0
    if order_tick < want_tick:
        return True, 1
    if order_tick - want_tick > hyst_ticks:
        return True, 2
    return False, 0


@njit(cache=False)
def compute_quotes(fair_tick, q, half_bid_ticks, half_ask_ticks, skew_ticks,
                   bb, ba, allow_inside_spread):
    """Compute strictly passive GTX bid/ask ticks."""
    raw_bid = math.floor(fair_tick - half_bid_ticks - skew_ticks * q)
    raw_ask = math.ceil(fair_tick + half_ask_ticks - skew_ticks * q)
    bid = raw_bid
    ask = raw_ask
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
def run_route_a_glft(
    hbt, max_steps, tick, order_qty, max_units,
    sig_ts, sig_mid, sig_mp_dev, grid_ns, basis,
    use_usdt_fair, w_mp, gamma, min_half_bp, hyst_ticks,
    use_fast_vol, tox_step_bp, allow_inside_spread,
    out_mid, out_eq, out_pos, fills, fits, diag,
):
    """Event-driven Route A GLFT replay.

    fills columns: [exch_ts, side(+1/-1), exec_price, exec_qty, usdc_mid_at_reply, usdt_fair_at_reply]
    """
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
    prev_sig_sample = np.nan
    ewma_var = 0.0
    alpha_vol = 1.0 - math.exp(-STEP_S * math.log(2.0) / FAST_VOL_HALF_LIFE_S)
    tox_lambda = math.log(2.0) / TOX_HALF_LIFE_S

    depth_ring = np.zeros(WINDOW, np.int64)
    counts = np.zeros(MAX_BINS + 1, np.int64)
    chg_ring = np.zeros(WINDOW, np.float64)
    d_idx = d_fill = c_idx = c_fill = 0
    s1 = s2 = 0.0
    prev_mid = np.nan

    a_hat = k_hat = sigma_slow = sigma_fast = half = skew = 0.0
    fitted = False
    n_fit = 0

    tox_buy = tox_sell = 0.0
    last_tox_ns = t0

    oid = 1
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
            now = hbt.current_timestamp
            if now > due:
                raise ValueError('HBT overshot event deadline')
            if status == 2:
                n_feed += 1
            elif status == 3:
                n_resp += 1
            elif status != 0:
                raise ValueError('unexpected HBT wait status')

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

            if math.isfinite(latest_sig):
                if math.isfinite(prev_sig_sample):
                    ds = (latest_sig - prev_sig_sample) / tick
                    ewma_var = (1.0 - alpha_vol) * ewma_var + alpha_vol * ds * ds
                    sigma_fast = math.sqrt(ewma_var / STEP_S) if ewma_var > 0.0 else 0.0
                prev_sig_sample = latest_sig

            if n_sample % REFIT_EVERY == 0 and d_fill >= MIN_FIT_STEPS:
                a, k, ok = fit_intensity_from_counts(counts, d_fill * STEP_S, MIN_COUNT)
                mean = s1 / c_fill
                var = s2 / c_fill - mean * mean
                sigma_slow = math.sqrt(var / STEP_S) if var > 0.0 else 0.0
                if ok:
                    a_hat = a
                    k_hat = k * GRID
                    fitted = True
                eff_sigma = sigma_slow
                if use_fast_vol and sigma_fast > eff_sigma:
                    eff_sigma = sigma_fast
                if fitted and eff_sigma > 0.0:
                    half, skew = glft_coefficients(a_hat, k_hat, eff_sigma, gamma, 1.0)
                if fitted and n_fit < fits.shape[0]:
                    fits[n_fit, 0] = a_hat
                    fits[n_fit, 1] = k_hat
                    fits[n_fit, 2] = eff_sigma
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

        if tox_step_bp > 0.0 and now > last_tox_ns:
            dt_s = (now - last_tox_ns) * 1e-9
            dec = math.exp(-dt_s * tox_lambda)
            tox_buy *= dec
            tox_sell *= dec
            last_tox_ns = now

        pos = hbt.position(0)
        if abs(pos) > max_pos:
            max_pos = abs(pos)

        book = hbt.depth(0)
        bb = book.best_bid_tick
        ba = book.best_ask_tick
        book_ok = bb > 0 and ba > bb and ba < 1_000_000_000
        mid_px = 0.5 * (bb + ba) * tick if book_ok else np.nan

        cur_basis = np.nan
        if grid_ns.shape[0] > 0:
            gi = np.searchsorted(grid_ns, now, side='left') - 1
            if gi >= 0 and math.isfinite(basis[gi]):
                cur_basis = basis[gi]
        usdt_fair_px = (latest_sig - cur_basis + w_mp * latest_mp_dev) if (
            math.isfinite(latest_sig) and math.isfinite(cur_basis)
        ) else np.nan

        values = hbt.orders(0).values()
        while values.has_next():
            o = values.get()
            if o.status == FILLED:
                if n_fill >= fills.shape[0]:
                    raise ValueError('fill trace capacity exceeded')
                fills[n_fill, 0] = o.exch_timestamp
                fills[n_fill, 1] = 1.0 if o.side == BUY else -1.0
                fills[n_fill, 2] = o.exec_price
                fills[n_fill, 3] = o.exec_qty
                fills[n_fill, 4] = mid_px
                fills[n_fill, 5] = usdt_fair_px
                n_fill += 1
                if tox_step_bp > 0.0:
                    if o.side == BUY:
                        tox_buy = min(tox_buy + 1.0, TOX_CAP)
                    else:
                        tox_sell = min(tox_sell + 1.0, TOX_CAP)
        hbt.clear_inactive_orders(0)

        if now >= t_stop or n_sample <= WARMUP or not book_ok:
            continue

        mid = (bb + ba) / 2.0
        px_per_bp = mid * 1e-4
        floor_ticks = min_half_bp * px_per_bp
        max_half_ticks = MAX_HALF_BP * px_per_bp

        eff_sigma = sigma_slow
        if use_fast_vol and sigma_fast > eff_sigma:
            eff_sigma = sigma_fast

        cur_half = half
        cur_skew = skew
        if fitted and eff_sigma > 0.0:
            if use_fast_vol:
                cur_half, cur_skew = glft_coefficients(a_hat, k_hat, eff_sigma, gamma, 1.0)
        elif min_half_bp > 0.0:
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

        tox_ticks_step = tox_step_bp * px_per_bp
        half_bid = min(base_half + tox_ticks_step * tox_buy, max_half_ticks)
        half_ask = min(base_half + tox_ticks_step * tox_sell, max_half_ticks)

        q = pos / order_qty
        want_bid, want_ask, clamped = compute_quotes(
            fair_tick, q, half_bid, half_ask, cur_skew, bb, ba, allow_inside_spread
        )
        diag[10] += clamped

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
                    do_c, reason = should_cancel(True, o.price_tick, want_bid, allow_bid, hyst_ticks)
                    if do_c:
                        hbt.cancel(0, o.order_id, False)
                        cancels += 1
                        diag[6 if reason == 1 else 8] += 1
                    elif o.price_tick != want_bid:
                        diag[4] += 1
            elif o.side == SELL:
                has_ask = True
                if o.cancellable:
                    do_c, reason = should_cancel(False, o.price_tick, want_ask, allow_ask, hyst_ticks)
                    if do_c:
                        hbt.cancel(0, o.order_id, False)
                        cancels += 1
                        diag[7 if reason == 1 else 9] += 1
                    elif o.price_tick != want_ask:
                        diag[5] += 1

        if allow_bid and not has_bid:
            hbt.submit_buy_order(0, oid, want_bid * tick, order_qty, GTX, LIMIT, False)
            oid += 1
            submits += 1
        if allow_ask and not has_ask:
            hbt.submit_sell_order(0, oid, want_ask * tick, order_qty, GTX, LIMIT, False)
            oid += 1
            submits += 1
        diag[0] += 1

    values = hbt.orders(0).values()
    while values.has_next():
        o = values.get()
        if o.status == FILLED:
            if n_fill >= fills.shape[0]:
                raise ValueError('fill trace capacity exceeded')
            fills[n_fill, 0] = o.exch_timestamp
            fills[n_fill, 1] = 1.0 if o.side == BUY else -1.0
            fills[n_fill, 2] = o.exec_price
            fills[n_fill, 3] = o.exec_qty
            fills[n_fill, 4] = np.nan
            fills[n_fill, 5] = np.nan
            n_fill += 1

    st = hbt.state_values(0)
    return (n_sample, n_fill, n_fit, submits, cancels, max_pos, n_sig_events,
            n_feed, n_resp, st.trading_value, st.fee, st.num_trades, t0)
