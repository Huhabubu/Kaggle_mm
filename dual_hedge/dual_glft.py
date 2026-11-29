"""Dual-asset USDC market-making + USDT dynamic Delta hedging engine.

Native hftbacktest==2.4.4 multi-asset ROIVectorMarketDepthBacktest([asset_usdc, asset_usdt]):
- Asset 0: Binance USDC-M perpetual (0.0 bp maker / 5.0 bp taker at VIP0)
- Asset 1: Binance USDT-M perpetual (2.0 bp maker / 5.0 bp taker at VIP0)

Key features:
1. User's 2-order pre-positioned queue-preserving ladder (buy1/buy2, sell1/sell2):
   Pass 1 exact-tick match preserves resting queue priority when fair shifts
   (e.g. [100, 98] -> [98, 96] keeps 98 at front of queue without cancel-rejoin).
2. Strict anti-self-cancel invariant (order_tick == want_tick never cancels) +
   deadband & min-life cancel throttle.
3. Dynamic USDT Delta hedger on Asset 1:
   - hedge_mode=0: single-contract baseline (no Asset 1 trading)
   - hedge_mode=1: passive BBO GTX maker hedge with threshold trigger + emergency taker cap
   - hedge_mode=2: immediate crossing-limit taker hedge (deep sweep-arb mode)
4. Strictly enforces max single-side USDC inventory cap (e.g. 10 units = $100).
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
USDT_PASSIVE_MIN_LIFE_NS = 500_000_000   # 500ms min life before chasing USDT BBO
USDT_SUBMIT_COOLDOWN_NS = 50_000_000     # 50ms cooldown after GTX reject/cancel
MAX_LAYERS = 4
TRACK_SLOTS = 16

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
def compute_ladder_ticks(fair_tick, q_skew, half_ticks, skew_ticks,
                         bb, ba, allow_inside, n_layers, step_ticks,
                         out_bids, out_asks):
    """Fill out_bids[:nb], out_asks[:na] with strictly passive distinct ticks."""
    b1 = int(math.floor(fair_tick - half_ticks - skew_ticks * q_skew))
    a1 = int(math.ceil(fair_tick + half_ticks - skew_ticks * q_skew))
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

    step = step_ticks if step_ticks >= 1 else 1
    nl = n_layers
    if nl > MAX_LAYERS:
        nl = MAX_LAYERS
    if nl < 0:
        nl = 0

    nb = 0
    for i in range(nl):
        px = b1 - i * step
        if px > 0:
            out_bids[nb] = px
            nb += 1
    na = 0
    for i in range(nl):
        px = a1 + i * step
        if px > 0:
            out_asks[na] = px
            na += 1
    return nb, na


@njit(cache=False)
def match_ladder_side(is_buy, ord_px, ord_cxl, ord_age, n_ord,
                      want_px, n_want, res_tick,
                      tol_threat, tol_safe, hard_min_dist, min_life_ns,
                      out_cancel, out_submit):
    """Queue-preserving two-pass matching between resting orders and desired ladder.

    Returns (n_exact_kept, n_hyst_kept, n_to_cancel, n_to_submit).
    out_cancel[i] == 1 means cancel existing order i.
    out_submit[j] == 1 means submit new order at want_px[j].
    """
    ord_matched = np.zeros(MAX_LAYERS * 2, np.int8)
    want_matched = np.zeros(MAX_LAYERS, np.int8)
    for i in range(n_ord):
        out_cancel[i] = 0
    for j in range(n_want):
        out_submit[j] = 0

    n_exact = 0
    n_hyst = 0
    n_cxl = 0

    # Pass 1: Exact tick match (100% queue preservation; never cancels!)
    for i in range(n_ord):
        px = ord_px[i]
        for j in range(n_want):
            if want_matched[j] == 0 and px == want_px[j]:
                ord_matched[i] = 1
                want_matched[j] = 1
                n_exact += 1
                break

    # Pass 2: Non-cancellable (in-flight) orders reserve their nearest unmatched target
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

    # Pass 3: Match remaining cancellable orders to closest unmatched targets with deadband/min-life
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

    # Pass 4: Any leftover unmatched cancellable orders exceed n_want -> cancel
    for i in range(n_ord):
        if ord_matched[i] == 0 and ord_cxl[i] == 1:
            out_cancel[i] = 1
            n_cxl += 1

    # Pass 5: Submit unmatched targets only up to free slot budget (open orders <= n_want)
    # Count all currently active orders (including cancelling ones until exchange ACKs)
    # so we never exceed n_want concurrent resting orders or overshoot max_units.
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
def run_dual_glft(
    hbt, max_steps, tick_c, tick_u, common_lot, order_qty, max_units,
    grid_ns, basis, bsigma,
    use_usdt_fair, w_mp, gamma, min_half_bp, k_spr, k_bsig,
    threat_frac, safe_frac, hard_frac, min_tol_threat, min_tol_safe, min_life_ns,
    n_layers, layer_step_f, allow_inside, hedge_mode, hedge_trig, max_unhedged_taker,
    out_mid, out_eq_tot, out_eq_c, out_eq_u, out_pos_c, out_pos_u, diag,
):
    """Unified dual-asset L2 backtest: Asset 0 = USDC MM, Asset 1 = USDT Delta hedger."""
    if hbt.elapse(0) != 0:
        raise ValueError('cannot initialise dual replay')
    t0 = hbt.current_timestamp
    t_stop = t0 + max_steps * STEP_NS
    next_sample = t0 + STEP_NS
    n_sample = 0

    n_grid = grid_ns.shape[0]
    gp = -1

    alpha_spr = 1.0 - math.exp(-STEP_S * math.log(2.0) / SPR_EMA_HALF_LIFE_S)
    ema_half_spr = np.nan

    depth_ring = np.zeros(WINDOW, np.int64)
    counts = np.zeros(MAX_BINS + 1, np.int64)
    chg_ring = np.zeros(WINDOW, np.float64)
    d_idx = d_fill = c_idx = c_fill = 0
    s1 = s2 = 0.0
    prev_mid_c = np.nan
    prev_mid_u_px = np.nan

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

    # Reusable scratch buffers (zero heap alloc inside loop)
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
            hbt.clear_last_trades(1)
            prev_mid_c = mid_c

            bu = hbt.depth(1)
            bb_u = bu.best_bid_tick
            ba_u = bu.best_ask_tick
            if bb_u > 0 and ba_u > bb_u and ba_u < 1_000_000_000:
                prev_mid_u_px = 0.5 * (bb_u + ba_u) * tick_u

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

            stc = hbt.state_values(0)
            stu = hbt.state_values(1)
            mc_px = mid_c * tick_c if math.isfinite(mid_c) else np.nan
            mu_px = prev_mid_u_px if math.isfinite(prev_mid_u_px) else mc_px
            ec = stc.balance + stc.position * mc_px - stc.fee if math.isfinite(mc_px) else np.nan
            eu = stu.balance + stu.position * mu_px - stu.fee if math.isfinite(mu_px) else np.nan
            out_mid[n_sample] = mc_px
            out_eq_c[n_sample] = ec
            out_eq_u[n_sample] = eu
            out_eq_tot[n_sample] = (ec + eu) if (math.isfinite(ec) and math.isfinite(eu)) else np.nan
            out_pos_c[n_sample] = stc.position
            out_pos_u[n_sample] = stu.position
            n_sample += 1
            next_sample += STEP_NS
            sample_event = True

        if now >= t_stop or n_sample <= WARMUP:
            if status == 3:
                hbt.clear_inactive_orders(0)
                hbt.clear_inactive_orders(1)
            continue

        # Fast BBO-change gate on raw market feed events (skip non-BBO L2 updates)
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

        bq_u = bu.best_bid_qty
        aq_u = bu.best_ask_qty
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

        # Monotonic O(1) strictly-causal basis lookup (grid_ns[gp] < now)
        while gp + 1 < n_grid and grid_ns[gp + 1] < now:
            gp += 1
        cur_basis = np.nan
        cur_bsig = 0.0
        if gp >= 0 and math.isfinite(basis[gp]):
            cur_basis = basis[gp]
            if math.isfinite(bsigma[gp]) and bsigma[gp] > 0.0:
                cur_bsig = bsigma[gp]

        # ------------------------------------------------------------------
        # PART 1: Asset 1 (USDT) Dynamic Delta Hedger
        # ------------------------------------------------------------------
        if hedge_mode > 0:
            net_abs = abs(net_pos)
            net_units = net_abs / order_qty
            need_lots = int(math.floor(net_abs / common_lot + 1e-6))
            need_qty = need_lots * common_lot
            want_u_side = SELL if net_pos > 0.0 else BUY

            if net_units >= hedge_trig - 1e-6:
                u_hedging = True
            elif net_units < 0.5 - 1e-6 or need_lots == 0:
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
                    # Upgrade passive hedge to emergency taker
                    do_cxl_u = True
                elif uo.leaves_qty > need_qty + 0.5 * common_lot:
                    # Resting hedge would over-hedge -> cancel and resize
                    do_cxl_u = True
                elif u_is_taker:
                    # Unfilled residual from crossing limit -> cancel to re-cross
                    do_cxl_u = True
                else:
                    # Passive GTX maker hedge: chase USDT BBO after 500ms min-life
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

        # ------------------------------------------------------------------
        # PART 2: Asset 0 (USDC) 2-Order Queue-Preserving Ladder Market Maker
        # ------------------------------------------------------------------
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
        floor_ticks = min_half_bp * px_per_bp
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
            pass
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
        # When dual-hedged, skew responds primarily to unhedged net Delta + gentle USDC unwind pull
        q_skew = (q_net + 0.15 * q_c) if hedge_mode > 0 else q_c

        step_ticks = int(round(layer_step_f * base_half))
        if step_ticks < 1:
            step_ticks = 1

        nb_all, na_all = compute_ladder_ticks(
            fair_tick, q_skew, base_half, cur_skew, bb_c, ba_c,
            allow_inside, n_layers, step_ticks, want_b, want_a,
        )

        # Strictly cap open USDC layers so single-side USDC inventory never exceeds max_units
        rem_b = int(math.floor(max_units - q_c + 1e-9))
        rem_a = int(math.floor(max_units + q_c + 1e-9))
        if rem_b < 0:
            rem_b = 0
        if rem_a < 0:
            rem_a = 0
        nb = nb_all if nb_all < rem_b else rem_b
        na = na_all if na_all < rem_a else rem_a

        res_tick = fair_tick - cur_skew * q_skew
        tol_threat = max(min_tol_threat, int(math.floor(threat_frac * base_half)))
        tol_safe = max(min_tol_safe, int(math.floor(safe_frac * base_half)))
        hard_min = hard_frac * base_half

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

        # Match & update BUY ladder
        ex_b, hy_b, _, _ = match_ladder_side(
            True, ord_b_px, ord_b_cxl, ord_b_age, n_ob,
            want_b, nb, res_tick, tol_threat, tol_safe, hard_min, min_life_ns,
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

        # Match & update SELL ladder
        ex_a, hy_a, _, _ = match_ladder_side(
            False, ord_a_px, ord_a_cxl, ord_a_age, n_oa,
            want_a, na, res_tick, tol_threat, tol_safe, hard_min, min_life_ns,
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

    stc = hbt.state_values(0)
    stu = hbt.state_values(1)
    return (
        n_sample, max_abs_c, max_abs_net,
        stc.trading_value, stc.fee, stc.num_trades,
        stu.trading_value, stu.fee, stu.num_trades,
    )
