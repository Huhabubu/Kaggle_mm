"""10_wide_quote_mm: Minimalist Wide-Quote Market Making anchored on USDT Fair Price.

Zero complex fitting:
  1. Fair price anchor: fair = mid_USDT + EMA_tau(mid_USDC - mid_USDT)
  2. Quote distances (in bps from fair, strictly clamped <= best_bid / >= best_ask):
       - Pure zero-skew mode (skew_bp == 0): db_bp = da_bp = base_bp
       - Safe-floor skew mode (skew_bp > 0):
           db_bp = max(floor_bp, base_bp + skew_bp * q)
           da_bp = max(floor_bp, base_bp - skew_bp * q)
     so exit side never crosses inside safe floor_bp while adding side retreats linearly.
  3. Hard single-side cap (+/- max_units), GTX Post-Only (0% Maker), reprice deadband.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

try:
    from hftbacktest import (
        BUY, GTX, LIMIT, SELL,
        BacktestAsset, HashMapMarketDepthBacktest, Recorder,
    )
    from hftbacktest.types import BUY_EVENT
    from hftbacktest.stats import LinearAssetRecord
    from hftbacktest.stats.metrics import (
        SR, Sortino, Ret, MaxDrawdown, DailyNumberOfTrades,
        DailyTradingValue, ReturnOverMDD, ReturnOverTrade, MaxPositionValue,
    )
    HAS_HBT = True
except ImportError:
    BUY, GTX, LIMIT, SELL = 1, 3, 0, -1
    BUY_EVENT = 1 << 29
    HAS_HBT = False


@njit(cache=False)
def _bid_level_rank(depth, bb, price_tick, max_scan=400, max_rank=101):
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
def _ask_level_rank(depth, ba, price_tick, max_scan=400, max_rank=101):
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
def run_wide_quote_hbt(
    hbt,
    tick_size,
    order_qty,
    base_bp=12.0,
    skew_bp=0.0,
    floor_bp=6.0,
    max_units=8.0,
    step_ns=100_000_000,
    warmup_steps=600,          # 60s EMA warmup
    reprice_ticks=3,
    recorder=None,
    record_every=100,          # every 10s
    rank_sample_every=10,      # every 1s
    use_ref=True,
    ref_tick_size=0.001,
    basis_tau_s=120.0,
    min_profit_bp=-1.0,        # >=0 enables separate long/short avg_cost protection floor
    vol_k=0.0,                 # >0 enables online EWMA sigma_1m adaptive base_bp = clip(vol_k*sigma_1m, min_bp, max_bp)
    min_bp=10.0,
    max_bp=20.0,
    floor_ratio=0.0,           # >0 sets eff_floor_bp = eff_base_bp * floor_ratio (else fixed floor_bp)
    vol_tau_s=1800.0,          # 30m EWMA volatility window
    lock_decay_start_s=0.0,    # >0 starts decaying min_profit_bp toward 0 after this hold duration
    lock_max_hold_s=0.0,       # >0 releases cost lock after this hold duration (prevents 49h traps)
    lock_mae_bp=0.0,           # >0 releases cost lock if adverse excursion >= lock_mae_bp
    radar_on=False,            # True enables causal Online Virtual-Table-2 dynamic toxic-zone radar
    radar_horizon_s=60.0,      # Markout settlement horizon (seconds, strictly causal)
    radar_win=20,              # Rolling window size (settled virtual fills per grid level)
    radar_min_n=5,             # Minimum settled fills before trusting a level
    radar_thresh_bp=2.0,       # Minimum rolling Net Markout (bps) to classify level as safe
    radar_eval_every=600,      # Re-evaluate chosen boundary every 60s (600 * 100ms)
    scale_mode=0,              # 0=legacy/fixed, 1=Layer1(half_spr+mult*max(fast,slow)), 2=Layer1+Layer2(4h dynamic Table2/1)
    base_mult=1.0,             # Initial / fixed multiplier for scale_mode 1 & 2
    vol_fast_tau_s=60.0,       # Fast volatility EWMA time constant (seconds)
    dyn_window_min=240,        # Rolling window in minutes for Layer 2 Table 2/1 (max 240)
    dyn_min_fills=4,           # Min settled virtual fills in window to trust a multiplier level
    dyn_pad_bp=2.0,            # Required safety cushion (bp) on min(MO_10s, MO_60s)
):
    step_s = step_ns * 1e-9
    alpha_ema = 1.0 - math.exp(-step_s / basis_tau_s) if (use_ref and basis_tau_s > 0.0) else 0.0
    ema_basis = np.nan

    rank_hist = np.zeros((2, 102), np.int64)  # [0]=live_bid, [1]=live_ask
    oid = 1
    step = 0
    n_submits = 0
    n_cancels = 0
    max_abs_pos = 0.0
    steps_active = 0
    steps_cap_long = 0
    steps_cap_short = 0
    sum_bid_dist_t = 0.0
    sum_ask_dist_t = 0.0
    n_bid_dist = 0
    n_ask_dist = 0
    prev_pos = 0.0
    prev_bal = 0.0
    avg_cost = 0.0
    pos_open_step = -1
    cost_lock_steps = 0
    valve_unlock_steps = 0
    vol_sample_every = 100  # 10s
    vol_dt_s = vol_sample_every * step_s
    alpha_vol = 1.0 - math.exp(-vol_dt_s / vol_tau_s) if vol_tau_s > 0.0 else 0.0
    alpha_fast = 1.0 - math.exp(-vol_dt_s / vol_fast_tau_s) if vol_fast_tau_s > 0.0 else 1.0
    alpha_spr = 1.0 - math.exp(-step_s / 60.0)
    prev_vol_px = np.nan
    init_sig = (base_bp / vol_k) if vol_k > 0.0 else 15.0
    ewma_var_1m = init_sig * init_sig
    ewma_var_fast = 0.25
    ewma_var_slow = 0.25
    wu_var_sum = 0.0
    wu_var_n = 0
    ema_half_spr_bp = np.nan
    sum_eff_base_bp = 0.0
    sum_sigma_1m = 0.0
    sum_half_spr_bp = 0.0
    sum_sig_eff = 0.0
    sum_mult = 0.0
    # Causal Online Virtual-Table-2 Radar state (7 fixed candidate distances in bps)
    K_RADAR = 7
    probe_grid = np.array([8.0, 10.0, 12.0, 14.0, 16.0, 20.0, 24.0], dtype=np.float64)
    v_bid_px = np.zeros(K_RADAR, dtype=np.float64)
    v_ask_px = np.zeros(K_RADAR, dtype=np.float64)
    v_have = False
    PEND_CAP = 2048  # power of 2
    PEND_MASK = PEND_CAP - 1
    p_settle = np.zeros((K_RADAR, PEND_CAP), dtype=np.int64)
    p_side = np.zeros((K_RADAR, PEND_CAP), dtype=np.int8)
    p_fill_px = np.zeros((K_RADAR, PEND_CAP), dtype=np.float64)
    p_fair_px = np.zeros((K_RADAR, PEND_CAP), dtype=np.float64)
    p_head = np.zeros(K_RADAR, dtype=np.int64)
    p_tail = np.zeros(K_RADAR, dtype=np.int64)
    WIN_CAP = 64
    r_win = radar_win if radar_win <= WIN_CAP else WIN_CAP
    mo_buf = np.zeros((K_RADAR, WIN_CAP), dtype=np.float64)
    mo_cnt = np.zeros(K_RADAR, dtype=np.int64)
    mo_idx = np.zeros(K_RADAR, dtype=np.int64)
    horizon_steps = int(round(radar_horizon_s / step_s)) if radar_horizon_s > 0.0 else 600
    radar_chosen_bp = base_bp
    radar_chosen_k = 4  # default index for 16.0bp
    radar_dist_steps = np.zeros(K_RADAR, dtype=np.int64)
    # 1-minute eff_base_bp trajectory (max 20000 mins ~ 13.8 days)
    EFF_CAP = 20000
    eff_1m_buf = np.zeros(EFF_CAP, dtype=np.float64)
    eff_1m_n = 0

    # Layer 2 Scale-Free Dynamic Table 2 + Table 1 state
    K_MULT = 6
    mult_grid = np.array([0.6, 0.8, 1.0, 1.25, 1.6, 2.0], dtype=np.float64)
    m_smooth = base_mult
    chosen_m_k = 2  # index of 1.0
    mult_dist_steps = np.zeros(K_MULT, dtype=np.int64)
    mult_settled_n = np.zeros(K_MULT, dtype=np.int64)
    mv_bid_t = np.zeros(K_MULT, dtype=np.int64)
    mv_ask_t = np.zeros(K_MULT, dtype=np.int64)
    mv_hb = np.zeros(K_MULT, dtype=np.int8)
    mv_ha = np.zeros(K_MULT, dtype=np.int8)
    mv_last_b = np.full(K_MULT, -1000, dtype=np.int64)
    mv_last_a = np.full(K_MULT, -1000, dtype=np.int64)
    M_CAP = 2048
    M_MASK = M_CAP - 1
    mf_step = np.zeros((K_MULT, M_CAP), dtype=np.int64)
    mf_side = np.zeros((K_MULT, M_CAP), dtype=np.int8)
    mf_px = np.zeros((K_MULT, M_CAP), dtype=np.float64)
    mf_mo10 = np.zeros((K_MULT, M_CAP), dtype=np.float64)
    mf_head = np.zeros(K_MULT, dtype=np.int64)
    mf_mid = np.zeros(K_MULT, dtype=np.int64)
    mf_tail = np.zeros(K_MULT, dtype=np.int64)
    eff_bkt = dyn_window_min if dyn_window_min <= 240 else 240
    if eff_bkt < 10:
        eff_bkt = 10
    b_fills = np.zeros((240, K_MULT), dtype=np.int64)
    b_mo10 = np.zeros((240, K_MULT), dtype=np.float64)
    b_mo60 = np.zeros((240, K_MULT), dtype=np.float64)
    b_t1_hit = np.zeros((240, K_MULT), dtype=np.int64)
    b_t1_tot = np.zeros(240, dtype=np.int64)
    b_secs = np.zeros(240, dtype=np.float64)
    b_idx = 0

    while hbt.elapse(step_ns) == 0:
        hbt.clear_inactive_orders(0)
        depth = hbt.depth(0)
        bb = depth.best_bid_tick
        ba = depth.best_ask_tick
        if bb <= 0 or ba <= bb or ba >= 1_000_000_000:
            if radar_on or scale_mode == 2:
                hbt.clear_last_trades(0)
            continue

        raw_mid_px = 0.5 * (bb + ba) * tick_size
        if use_ref:
            rdepth = hbt.depth(1)
            rbb = rdepth.best_bid_tick
            rba = rdepth.best_ask_tick
            if rbb <= 0 or rba <= rbb or rba >= 1_000_000_000:
                if radar_on or scale_mode == 2:
                    hbt.clear_last_trades(0)
                continue
            ref_mid_px = 0.5 * (rbb + rba) * ref_tick_size
            basis = raw_mid_px - ref_mid_px
            if not math.isfinite(ema_basis):
                ema_basis = basis
            else:
                ema_basis = (1.0 - alpha_ema) * ema_basis + alpha_ema * basis
            fair_px = ref_mid_px + ema_basis
        else:
            fair_px = raw_mid_px

        step += 1
        if scale_mode > 0:
            inst_half_spr_bp = 0.5 * (ba - bb) * tick_size / raw_mid_px * 1e4
            if not math.isfinite(ema_half_spr_bp):
                ema_half_spr_bp = inst_half_spr_bp
                prov_v = (2.0 * ema_half_spr_bp) * (2.0 * ema_half_spr_bp)
                if prov_v < 0.25:
                    prov_v = 0.25
                ewma_var_fast = prov_v
                ewma_var_slow = prov_v
            else:
                ema_half_spr_bp = (1.0 - alpha_spr) * ema_half_spr_bp + alpha_spr * inst_half_spr_bp

        if step % vol_sample_every == 0:
            if math.isfinite(prev_vol_px) and prev_vol_px > 0.0 and fair_px > 0.0:
                r_bp = math.log(fair_px / prev_vol_px) * 1e4
                var_1m_sample = (60.0 / vol_dt_s) * r_bp * r_bp
                if scale_mode == 0:
                    ewma_var_1m = (1.0 - alpha_vol) * ewma_var_1m + alpha_vol * var_1m_sample
                else:
                    if step <= warmup_steps:
                        wu_var_sum += var_1m_sample
                        wu_var_n += 1
                        v_init = wu_var_sum / wu_var_n
                        if v_init < 0.25:
                            v_init = 0.25
                        ewma_var_fast = v_init
                        ewma_var_slow = v_init
                    else:
                        ewma_var_fast = (1.0 - alpha_fast) * ewma_var_fast + alpha_fast * var_1m_sample
                        ewma_var_slow = (1.0 - alpha_vol) * ewma_var_slow + alpha_vol * var_1m_sample
            prev_vol_px = fair_px

        sig_fast = math.sqrt(ewma_var_fast) if ewma_var_fast > 0.0 else 0.5
        sig_slow = math.sqrt(ewma_var_slow) if ewma_var_slow > 0.0 else 0.5
        sig_eff = sig_fast if sig_fast > sig_slow else sig_slow

        if scale_mode == 2:
            # 1. Scan trades in elapsed 100ms & update Table 1 penetration stats
            max_buy_px = -1.0
            min_sell_px = 1e30
            trds = hbt.last_trades(0)
            for ti in range(len(trds)):
                tr = trds[ti]
                is_buy = (tr.ev & BUY_EVENT) == BUY_EVENT
                if is_buy:
                    if tr.px > max_buy_px:
                        max_buy_px = tr.px
                else:
                    if tr.px < min_sell_px:
                        min_sell_px = tr.px
                if step >= warmup_steps and fair_px > 0.0 and math.isfinite(ema_half_spr_bp):
                    pen_bp = ((tr.px - fair_px) if is_buy else (fair_px - tr.px)) / fair_px * 1e4
                    if pen_bp > 0.0:
                        b_t1_tot[b_idx] += 1
                        for k in range(K_MULT):
                            if pen_bp >= ema_half_spr_bp + mult_grid[k] * sig_eff:
                                b_t1_hit[b_idx, k] += 1
            hbt.clear_last_trades(0)

            # 2. Detect deadband-respecting virtual fills (strict trade-through + 1s cooldown)
            if min_sell_px < 1e29 or max_buy_px > 0.0:
                for k in range(K_MULT):
                    if mv_hb[k] == 1 and min_sell_px < mv_bid_t[k] * tick_size - 1e-12 and (step - mv_last_b[k]) >= 10:
                        if mf_tail[k] - mf_head[k] < M_CAP:
                            sl = mf_tail[k] & M_MASK
                            mf_step[k, sl] = step
                            mf_side[k, sl] = 1
                            mf_px[k, sl] = mv_bid_t[k] * tick_size
                            mf_mo10[k, sl] = 0.0
                            mf_tail[k] += 1
                        mv_last_b[k] = step
                        mv_hb[k] = 0
                    if mv_ha[k] == 1 and max_buy_px > mv_ask_t[k] * tick_size + 1e-12 and (step - mv_last_a[k]) >= 10:
                        if mf_tail[k] - mf_head[k] < M_CAP:
                            sl = mf_tail[k] & M_MASK
                            mf_step[k, sl] = step
                            mf_side[k, sl] = -1
                            mf_px[k, sl] = mv_ask_t[k] * tick_size
                            mf_mo10[k, sl] = 0.0
                            mf_tail[k] += 1
                        mv_last_a[k] = step
                        mv_ha[k] = 0

            # 3. Advance +10s checkpoint pointer and +60s settlement pointer (100% causal)
            for k in range(K_MULT):
                while mf_mid[k] < mf_tail[k]:
                    sl = mf_mid[k] & M_MASK
                    if mf_step[k, sl] + 100 > step:
                        break
                    fp = mf_px[k, sl]
                    if fp > 0.0:
                        mf_mo10[k, sl] = ((fair_px - fp) if mf_side[k, sl] == 1 else (fp - fair_px)) / fp * 1e4
                    mf_mid[k] += 1
                while mf_head[k] < mf_mid[k]:
                    sl = mf_head[k] & M_MASK
                    if mf_step[k, sl] + 600 > step:
                        break
                    fp = mf_px[k, sl]
                    if fp > 0.0 and step >= warmup_steps:
                        mo60 = ((fair_px - fp) if mf_side[k, sl] == 1 else (fp - fair_px)) / fp * 1e4
                        b_fills[b_idx, k] += 1
                        b_mo10[b_idx, k] += mf_mo10[k, sl]
                        b_mo60[b_idx, k] += mo60
                        mult_settled_n[k] += 1
                    mf_head[k] += 1

            # 4. Refresh deadband-respecting virtual quotes
            if math.isfinite(ema_half_spr_bp) and fair_px > 0.0:
                for k in range(K_MULT):
                    dk_bp = ema_half_spr_bp + mult_grid[k] * sig_eff
                    w_vb = int(math.floor((fair_px * (1.0 - dk_bp * 1e-4)) / tick_size))
                    w_va = int(math.ceil((fair_px * (1.0 + dk_bp * 1e-4)) / tick_size))
                    if w_vb > bb:
                        w_vb = bb
                    if w_va < ba:
                        w_va = ba
                    if mv_hb[k] == 0 or abs(mv_bid_t[k] - w_vb) > reprice_ticks:
                        mv_bid_t[k] = w_vb
                        mv_hb[k] = 1
                    if mv_ha[k] == 0 or abs(mv_ask_t[k] - w_va) > reprice_ticks:
                        mv_ask_t[k] = w_va
                        mv_ha[k] = 1

            # 5. Accumulate active bucket time & re-evaluate every 60s
            if step >= warmup_steps:
                b_secs[b_idx] += step_s
            if step > warmup_steps and (step - warmup_steps) % 600 == 0:
                tot_secs = 0.0
                tot_t1 = 0
                for bi in range(eff_bkt):
                    tot_secs += b_secs[bi]
                    tot_t1 += b_t1_tot[bi]
                any_mature = False
                max_tox_k = -1
                best_k = -1
                best_score = -1.0
                for k in range(K_MULT):
                    tf = 0
                    tm10 = 0.0
                    tm60 = 0.0
                    for bi in range(eff_bkt):
                        tf += b_fills[bi, k]
                        tm10 += b_mo10[bi, k]
                        tm60 += b_mo60[bi, k]
                    if tf >= dyn_min_fills:
                        any_mature = True
                        m10 = tm10 / tf
                        m60 = tm60 / tf
                        mo_net = m10 if m10 < m60 else m60
                        if mo_net > dyn_pad_bp:
                            denom_s = tot_secs if tot_secs > 1.0 else 1.0
                            sc = (tf / denom_s) * (mo_net - dyn_pad_bp)
                            if sc > best_score:
                                best_score = sc
                                best_k = k
                        else:
                            max_tox_k = k
                if best_k >= 0:
                    chosen_m_k = best_k
                elif any_mature:
                    nxt = max_tox_k + 1
                    chosen_m_k = nxt if nxt < K_MULT else (K_MULT - 1)
                elif tot_t1 >= 50:
                    picked_t1 = K_MULT - 1
                    for k in range(1, K_MULT):
                        th = 0
                        for bi in range(eff_bkt):
                            th += b_t1_hit[bi, k]
                        if (th / float(tot_t1)) <= 0.05:
                            picked_t1 = k
                            break
                    chosen_m_k = picked_t1
                else:
                    chosen_m_k = 2
                m_smooth = 0.8 * m_smooth + 0.2 * mult_grid[chosen_m_k]
                b_idx = (b_idx + 1) % eff_bkt
                for k in range(K_MULT):
                    b_fills[b_idx, k] = 0
                    b_mo10[b_idx, k] = 0.0
                    b_mo60[b_idx, k] = 0.0
                    b_t1_hit[b_idx, k] = 0
                b_t1_tot[b_idx] = 0
                b_secs[b_idx] = 0.0

        elif radar_on:
            # A. Detect virtual fills from trades in the elapsed 100ms against PREVIOUS step's virtual quotes
            if v_have:
                max_buy_px = -1.0
                min_sell_px = 1e30
                trds = hbt.last_trades(0)
                for ti in range(len(trds)):
                    tr = trds[ti]
                    if (tr.ev & BUY_EVENT) == BUY_EVENT:
                        if tr.px > max_buy_px:
                            max_buy_px = tr.px
                    else:
                        if tr.px < min_sell_px:
                            min_sell_px = tr.px
                if min_sell_px < 1e29 or max_buy_px > 0.0:
                    for k in range(K_RADAR):
                        if min_sell_px < v_bid_px[k] and v_bid_px[k] > 0.0:
                            if p_tail[k] - p_head[k] < PEND_CAP:
                                slot = p_tail[k] & PEND_MASK
                                p_settle[k, slot] = step + horizon_steps
                                p_side[k, slot] = 1
                                p_fill_px[k, slot] = v_bid_px[k]
                                p_fair_px[k, slot] = fair_px
                                p_tail[k] += 1
                        if max_buy_px > v_ask_px[k] and v_ask_px[k] > 0.0:
                            if p_tail[k] - p_head[k] < PEND_CAP:
                                slot = p_tail[k] & PEND_MASK
                                p_settle[k, slot] = step + horizon_steps
                                p_side[k, slot] = -1
                                p_fill_px[k, slot] = v_ask_px[k]
                                p_fair_px[k, slot] = fair_px
                                p_tail[k] += 1
            hbt.clear_last_trades(0)

            # B. Settle any virtual fills whose 60s horizon has now elapsed (100% causal)
            for k in range(K_RADAR):
                while p_head[k] < p_tail[k]:
                    slot = p_head[k] & PEND_MASK
                    if p_settle[k, slot] > step:
                        break
                    ep = p_fair_px[k, slot]
                    fp = p_fill_px[k, slot]
                    if ep > 0.0:
                        if p_side[k, slot] == 1:
                            mo_bp = (fair_px - fp) / ep * 1e4
                        else:
                            mo_bp = (fp - fair_px) / ep * 1e4
                        wslot = mo_idx[k]
                        mo_buf[k, wslot] = mo_bp
                        mo_idx[k] = (wslot + 1) % r_win
                        mo_cnt[k] += 1
                    p_head[k] += 1

            # C. Refresh virtual quotes for next 100ms step
            for k in range(K_RADAR):
                d_bp = probe_grid[k]
                vb_t = int(math.floor((fair_px * (1.0 - d_bp * 1e-4)) / tick_size))
                va_t = int(math.ceil((fair_px * (1.0 + d_bp * 1e-4)) / tick_size))
                if vb_t > bb:
                    vb_t = bb
                if va_t < ba:
                    va_t = ba
                v_bid_px[k] = vb_t * tick_size
                v_ask_px[k] = va_t * tick_size
            v_have = True

            # D. Periodically update chosen dynamic toxic boundary (every 60s)
            if radar_eval_every > 0 and step % radar_eval_every == 0:
                picked_k = -1
                # First pass: pick tightest level that has proven rolling Markout >= threshold
                for k in range(K_RADAR):
                    n_k = mo_cnt[k] if mo_cnt[k] < r_win else r_win
                    if n_k >= radar_min_n:
                        s_mo = 0.0
                        for j in range(n_k):
                            s_mo += mo_buf[k, j]
                        if (s_mo / n_k) >= radar_thresh_bp:
                            picked_k = k
                            break
                if picked_k < 0:
                    # No level proven safe yet: stay at default (>= base_bp) that is not proven toxic, else widest
                    picked_k = K_RADAR - 1
                    for k in range(K_RADAR):
                        if probe_grid[k] < base_bp - 1e-9:
                            continue
                        n_k = mo_cnt[k] if mo_cnt[k] < r_win else r_win
                        if n_k < radar_min_n:
                            picked_k = k
                            break
                        s_mo = 0.0
                        for j in range(n_k):
                            s_mo += mo_buf[k, j]
                        if (s_mo / n_k) >= radar_thresh_bp:
                            picked_k = k
                            break
                radar_chosen_k = picked_k
                radar_chosen_bp = probe_grid[picked_k]

        if recorder is not None and record_every > 0 and step % record_every == 0:
            recorder.record(hbt)
        if step < warmup_steps:
            continue

        st_now = hbt.state_values(0)
        pos = st_now.position
        bal = st_now.balance
        dq = pos - prev_pos
        if abs(dq) > 1e-12:
            fill_px = -(bal - prev_bal) / dq
            if fill_px > 0.0 and math.isfinite(fill_px):
                if abs(prev_pos) <= 1e-12:
                    avg_cost = fill_px
                    pos_open_step = step
                elif prev_pos * dq > 0.0:
                    avg_cost = (abs(prev_pos) * avg_cost + abs(dq) * fill_px) / abs(pos)
                else:
                    if abs(pos) <= 1e-12:
                        avg_cost = 0.0
                        pos_open_step = -1
                    elif prev_pos * pos < 0.0:
                        avg_cost = fill_px
                        pos_open_step = step
        prev_pos = pos
        prev_bal = bal
        if abs(pos) > max_abs_pos:
            max_abs_pos = abs(pos)
        q = pos / order_qty
        steps_active += 1
        if q >= max_units - 0.5:
            steps_cap_long += 1
        elif q <= -max_units + 0.5:
            steps_cap_short += 1

        allow_b = q < max_units - 1e-6
        allow_a = q > -max_units + 1e-6

        if scale_mode == 1:
            eff_base_bp = ema_half_spr_bp + base_mult * sig_eff
            sum_mult += base_mult
            sum_half_spr_bp += ema_half_spr_bp
            sum_sig_eff += sig_eff
            sigma_1m = sig_slow
        elif scale_mode == 2:
            eff_base_bp = ema_half_spr_bp + m_smooth * sig_eff
            mult_dist_steps[chosen_m_k] += 1
            sum_mult += m_smooth
            sum_half_spr_bp += ema_half_spr_bp
            sum_sig_eff += sig_eff
            sigma_1m = sig_slow
        else:
            sigma_1m = math.sqrt(ewma_var_1m) if ewma_var_1m > 0.0 else 0.0
            if radar_on:
                eff_base_bp = radar_chosen_bp
                radar_dist_steps[radar_chosen_k] += 1
            elif vol_k > 0.0:
                eff_base_bp = vol_k * sigma_1m
                if eff_base_bp < min_bp:
                    eff_base_bp = min_bp
                elif eff_base_bp > max_bp:
                    eff_base_bp = max_bp
            else:
                eff_base_bp = base_bp
        eff_floor_bp = (eff_base_bp * floor_ratio) if floor_ratio > 0.0 else floor_bp
        sum_eff_base_bp += eff_base_bp
        sum_sigma_1m += sigma_1m
        if step % 600 == 0 and eff_1m_n < EFF_CAP:
            eff_1m_buf[eff_1m_n] = eff_base_bp
            eff_1m_n += 1

        if skew_bp > 0.0:
            db_bp = eff_base_bp + skew_bp * q
            da_bp = eff_base_bp - skew_bp * q
            if db_bp < eff_floor_bp:
                db_bp = eff_floor_bp
            if da_bp < eff_floor_bp:
                da_bp = eff_floor_bp
        else:
            db_bp = eff_base_bp
            da_bp = eff_base_bp

        want_b = int(math.floor((fair_px * (1.0 - db_bp * 1e-4)) / tick_size))
        want_a = int(math.ceil((fair_px * (1.0 + da_bp * 1e-4)) / tick_size))
        # Optional separate long/short avg_cost floor + safety valve (time-decay / MAE unlock)
        if min_profit_bp >= 0.0 and avg_cost > 0.0 and abs(pos) > 1e-9:
            hold_s = (step - pos_open_step) * step_s if pos_open_step >= 0 else 0.0
            adv_bp = ((avg_cost - fair_px) / avg_cost * 1e4) if pos > 0.0 else ((fair_px - avg_cost) / avg_cost * 1e4)
            valve_release = False
            if lock_mae_bp > 0.0 and adv_bp >= lock_mae_bp:
                valve_release = True
            if lock_max_hold_s > 0.0 and hold_s >= lock_max_hold_s:
                valve_release = True
            if valve_release:
                valve_unlock_steps += 1
            else:
                eff_mp_bp = min_profit_bp
                if lock_decay_start_s > 0.0 and lock_max_hold_s > lock_decay_start_s and hold_s > lock_decay_start_s:
                    frac = (hold_s - lock_decay_start_s) / (lock_max_hold_s - lock_decay_start_s)
                    if frac > 1.0:
                        frac = 1.0
                    eff_mp_bp = min_profit_bp * (1.0 - frac)
                if pos > 1e-9:
                    min_a_t = int(math.ceil((avg_cost * (1.0 + eff_mp_bp * 1e-4)) / tick_size))
                    if want_a < min_a_t:
                        want_a = min_a_t
                        cost_lock_steps += 1
                elif pos < -1e-9:
                    max_b_t = int(math.floor((avg_cost * (1.0 - eff_mp_bp * 1e-4)) / tick_size))
                    if want_b > max_b_t:
                        want_b = max_b_t
                        cost_lock_steps += 1
        # Strictly outside best_bid / best_ask (never jump inside spread)
        if want_b > bb:
            want_b = bb
        if want_a < ba:
            want_a = ba
        if want_b >= want_a:
            want_b = bb
            want_a = ba

        if rank_sample_every > 0 and step % rank_sample_every == 0:
            if allow_b and want_b > 0:
                rank_hist[0, _bid_level_rank(depth, bb, want_b)] += 1
                sum_bid_dist_t += float(bb - want_b)
                n_bid_dist += 1
            if allow_a and want_a > 0:
                rank_hist[1, _ask_level_rank(depth, ba, want_a)] += 1
                sum_ask_dist_t += float(want_a - ba)
                n_ask_dist += 1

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
    cap_long_pct = 100.0 * steps_cap_long / steps_active if steps_active > 0 else 0.0
    cap_short_pct = 100.0 * steps_cap_short / steps_active if steps_active > 0 else 0.0
    mean_b_dist = sum_bid_dist_t / n_bid_dist if n_bid_dist > 0 else 0.0
    mean_a_dist = sum_ask_dist_t / n_ask_dist if n_ask_dist > 0 else 0.0
    cost_lock_pct = 100.0 * cost_lock_steps / steps_active if steps_active > 0 else 0.0
    valve_unlock_pct = 100.0 * valve_unlock_steps / steps_active if steps_active > 0 else 0.0
    mean_eff_base = sum_eff_base_bp / steps_active if steps_active > 0 else base_bp
    mean_sig_1m = sum_sigma_1m / steps_active if steps_active > 0 else 0.0
    mean_half_spr = sum_half_spr_bp / steps_active if (scale_mode > 0 and steps_active > 0) else 0.0
    mean_sig_eff = sum_sig_eff / steps_active if (scale_mode > 0 and steps_active > 0) else 0.0
    mean_mult = sum_mult / steps_active if (scale_mode > 0 and steps_active > 0) else 0.0
    radar_final_mo = np.zeros(K_RADAR, dtype=np.float64)
    for k in range(K_RADAR):
        n_k = mo_cnt[k] if mo_cnt[k] < r_win else r_win
        if n_k > 0:
            s_mo = 0.0
            for j in range(n_k):
                s_mo += mo_buf[k, j]
            radar_final_mo[k] = s_mo / n_k
    mult_final_mo = np.zeros(K_MULT, dtype=np.float64)
    if scale_mode == 2:
        for k in range(K_MULT):
            tf = 0
            tm10 = 0.0
            tm60 = 0.0
            for bi in range(eff_bkt):
                tf += b_fills[bi, k]
                tm10 += b_mo10[bi, k]
                tm60 += b_mo60[bi, k]
            if tf > 0:
                m10 = tm10 / tf
                m60 = tm60 / tf
                mult_final_mo[k] = m10 if m10 < m60 else m60
    return (
        equity, st.position, st.trading_value, st.fee, st.num_trades,
        max_abs_pos, n_submits, n_cancels, cap_long_pct, cap_short_pct,
        mean_b_dist, mean_a_dist, cost_lock_pct, valve_unlock_pct,
        mean_eff_base, mean_sig_1m, rank_hist,
        probe_grid, radar_dist_steps, mo_cnt, radar_final_mo, eff_1m_buf[:eff_1m_n],
        mean_half_spr, mean_sig_eff, mean_mult,
        mult_grid, mult_dist_steps, mult_settled_n, mult_final_mo,
    )


def summarize_rank_hist(hist_1d: np.ndarray) -> dict:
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
        "p50": q(0.50),
        "p90": q(0.90),
        "rank1_pct": round(float(100.0 * hist_1d[1] / tot), 2),
    }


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
    ]).sort("dt")
    df_1m = df.group_by_dynamic("dt", every="1m").agg([
        pl.col("ts_ns").last().alias("ts_ns"),
        pl.col("price").last().alias("price"),
        pl.col("position").last().alias("position"),
        pl.col("eq").last().alias("eq"),
    ])
    return {
        "t_s": [int(x // 1_000_000_000) for x in df_1m["ts_ns"].to_list()],
        "px": [round(float(x), 4) for x in df_1m["price"].to_list()],
        "pos": [round(float(x), 4) for x in df_1m["position"].to_list()],
        "eq": [round(float(x), 4) for x in df_1m["eq"].to_list()],
    }


def infer_tick_size(npz_path: str, fallback: float) -> float:
    """Verify/infer historical power-of-10 tick_size directly from NPZ order-book prices."""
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


def run_one(
    f0, f1, tick_size, lot_size, order_qty,
    base_bp, skew_bp, floor_bp, max_units,
    reprice_ticks=3, basis_tau_s=120.0, latency_ns=1_000_000,
    min_profit_bp=-1.0,
    vol_k=0.0, min_bp=10.0, max_bp=20.0, floor_ratio=0.0,
    lock_decay_start_s=0.0, lock_max_hold_s=0.0, lock_mae_bp=0.0,
    radar_on=False, radar_horizon_s=60.0, radar_win=20, radar_min_n=5, radar_thresh_bp=2.0,
    custom_label="",
    ref_tick_size=None,
    scale_mode=0, base_mult=1.0, vol_fast_tau_s=60.0,
    dyn_window_min=240, dyn_min_fills=4, dyn_pad_bp=2.0,
):
    t0 = time.time()
    r_tick = float(ref_tick_size) if ref_tick_size is not None else float(tick_size)
    a0 = (
        BacktestAsset().data(f0).linear_asset(1.0)
        .constant_order_latency(latency_ns, latency_ns)
        .risk_adverse_queue_model().no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0005)
        .tick_size(tick_size).lot_size(lot_size)
        .last_trades_capacity(10_000)
    )
    assets = [a0]
    use_ref = bool(f1)
    if use_ref:
        a1 = (
            BacktestAsset().data(f1).linear_asset(1.0)
            .constant_order_latency(latency_ns, latency_ns)
            .risk_adverse_queue_model().no_partial_fill_exchange()
            .trading_value_fee_model(0.0, 0.0005)
            .tick_size(r_tick).lot_size(lot_size)
        )
        assets.append(a1)
    hbt = HashMapMarketDepthBacktest(assets)
    recorder = Recorder(len(assets), 100_000)
    (
        equity, pos, trd_val, fee, num_trades, max_abs_pos,
        submits, cancels, cap_long_pct, cap_short_pct,
        mean_b_dist, mean_a_dist, cost_lock_pct, valve_unlock_pct,
        mean_eff_base, mean_sig_1m, rank_hist,
        probe_grid, radar_dist_steps, mo_cnt, radar_final_mo, eff_1m_arr,
        mean_half_spr, mean_sig_eff, mean_mult,
        mult_grid, mult_dist_steps, mult_settled_n, mult_final_mo,
    ) = run_wide_quote_hbt(
        hbt, tick_size=tick_size, order_qty=order_qty,
        base_bp=base_bp, skew_bp=skew_bp, floor_bp=floor_bp,
        max_units=max_units, reprice_ticks=reprice_ticks,
        recorder=recorder.recorder, record_every=100, rank_sample_every=10,
        use_ref=use_ref, ref_tick_size=r_tick, basis_tau_s=basis_tau_s,
        min_profit_bp=min_profit_bp,
        vol_k=vol_k, min_bp=min_bp, max_bp=max_bp, floor_ratio=floor_ratio,
        lock_decay_start_s=lock_decay_start_s, lock_max_hold_s=lock_max_hold_s,
        lock_mae_bp=lock_mae_bp,
        radar_on=radar_on, radar_horizon_s=radar_horizon_s, radar_win=radar_win,
        radar_min_n=radar_min_n, radar_thresh_bp=radar_thresh_bp,
        scale_mode=int(scale_mode), base_mult=float(base_mult),
        vol_fast_tau_s=float(vol_fast_tau_s),
        dyn_window_min=int(dyn_window_min), dyn_min_fills=int(dyn_min_fills),
        dyn_pad_bp=float(dyn_pad_bp),
    )
    hbt.close()
    rec = recorder.get(0)
    metrics = [
        SR(trading_days_per_year=365),
        Sortino(trading_days_per_year=365),
        Ret(),
        MaxDrawdown(),
        DailyNumberOfTrades(),
        DailyTradingValue(),
        ReturnOverMDD(),
        ReturnOverTrade(),
        MaxPositionValue(),
    ]
    stats_obj = LinearAssetRecord(rec).resample("5m").stats(metrics)
    elapsed = round(time.time() - t0, 1)
    cf_tag = f"_cf={min_profit_bp:g}" if min_profit_bp >= 0.0 else ""
    label = custom_label if custom_label else f"d={int(base_bp)}bp_skew={skew_bp:g}_fl={floor_bp:g}{cf_tag}"
    res = {
        "label": label,
        "base_bp": base_bp,
        "skew_bp": skew_bp,
        "floor_bp": floor_bp,
        "min_profit_bp": min_profit_bp,
        "vol_k": vol_k,
        "min_bp": min_bp,
        "max_bp": max_bp,
        "floor_ratio": floor_ratio,
        "lock_max_hold_s": lock_max_hold_s,
        "lock_mae_bp": lock_mae_bp,
        "cost_lock_pct": round(float(cost_lock_pct), 2),
        "valve_unlock_pct": round(float(valve_unlock_pct), 2),
        "mean_eff_base_bp": round(float(mean_eff_base), 2),
        "mean_sigma_1m_bp": round(float(mean_sig_1m), 2),
        "scale_mode": int(scale_mode),
        "mean_half_spr_bp": round(float(mean_half_spr), 2),
        "mean_sig_eff_bp": round(float(mean_sig_eff), 2),
        "mean_mult": round(float(mean_mult), 3),
        "mult_dist_pct": {
            f"{mult_grid[k]:g}x": round(100.0 * float(mult_dist_steps[k]) / max(1.0, float(np.sum(mult_dist_steps))), 2)
            for k in range(len(mult_grid))
        } if scale_mode == 2 else {},
        "mult_level_stats": {
            f"{mult_grid[k]:g}x": {"settled_n": int(mult_settled_n[k]), "final_mo_bp": round(float(mult_final_mo[k]), 2)}
            for k in range(len(mult_grid))
        } if scale_mode == 2 else {},
        "radar_on": bool(radar_on),
        "radar_thresh_bp": radar_thresh_bp,
        "radar_dist_pct": {
            f"{int(probe_grid[k])}bp": round(100.0 * float(radar_dist_steps[k]) / max(1.0, float(np.sum(radar_dist_steps))), 2)
            for k in range(len(probe_grid))
        } if radar_on else {},
        "radar_level_stats": {
            f"{int(probe_grid[k])}bp": {"settled_n": int(mo_cnt[k]), "final_mo_bp": round(float(radar_final_mo[k]), 2)}
            for k in range(len(probe_grid))
        } if radar_on else {},
        "eff_d_1m": [round(float(x), 1) for x in eff_1m_arr.tolist()] if (radar_on or scale_mode > 0) else [],
        "elapsed_s": elapsed,
        "equity": round(float(equity), 4),
        "position": round(float(pos), 4),
        "trading_value": round(float(trd_val), 2),
        "fee": round(float(fee), 4),
        "num_trades": int(num_trades),
        "max_abs_pos": round(float(max_abs_pos), 4),
        "submits": int(submits),
        "cancels": int(cancels),
        "bps_per_turnover": round(1e4 * float(equity) / float(trd_val), 4) if trd_val > 0 else 0.0,
        "cap_long_pct": round(float(cap_long_pct), 2),
        "cap_short_pct": round(float(cap_short_pct), 2),
        "mean_bid_dist_from_bb_ticks": round(float(mean_b_dist), 2),
        "mean_ask_dist_from_ba_ticks": round(float(mean_a_dist), 2),
        "level_ranks": {
            "live_bid": summarize_rank_hist(rank_hist[0]),
            "live_ask": summarize_rank_hist(rank_hist[1]),
        },
        "hftbacktest_stats": _stats_to_dicts(stats_obj),
        "series_1m": _downsample_1m(rec),
    }
    print(
        f"[{label}] eq={res['equity']:+.2f} USDC ({res['bps_per_turnover']:+.2f} bps) | "
        f"eff_d={res['mean_eff_base_bp']:.1f}bp (m={res['mean_mult']:.2f}) | "
        f"trades={res['num_trades']} | cap=({res['cap_long_pct']:.1f}%/{res['cap_short_pct']:.1f}%) | "
        f"rank=({res['level_ranks']['live_bid']['mean']}/{res['level_ranks']['live_ask']['mean']}) | {elapsed}s",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", type=Path, default=None)
    ap.add_argument("--symbol", default="HYPEUSDC")
    ap.add_argument("--ref-symbol", default="HYPEUSDT")
    ap.add_argument("--tick-size", type=float, default=0.001)
    ap.add_argument("--lot-size", type=float, default=0.01)
    ap.add_argument("--order-qty", type=float, default=0.16)
    ap.add_argument("--max-units", type=float, default=8.0)
    ap.add_argument("--base-bp", type=float, default=12.0)
    ap.add_argument("--skew-bp", type=float, default=0.0)
    ap.add_argument("--floor-bp", type=float, default=6.0)
    ap.add_argument("--reprice-ticks", type=int, default=3)
    ap.add_argument("--basis-tau", type=float, default=120.0)
    ap.add_argument("--min-profit-bp", type=float, default=-1.0, help=">=0 enables separate long/short avg_cost floor")
    ap.add_argument("--sweep", action="store_true", help="Run 5 standard wide-quote scenarios in one pass")
    ap.add_argument("--sweep-ab", action="store_true", help="Run 6 A (one-sided skew) vs B (cost-basis floor) scenarios")
    ap.add_argument("--sweep-oos", action="store_true", help="Run 4 OOS scenarios: 16bp zero-skew, A2, A3, B3")
    ap.add_argument("--sweep-v2", action="store_true", help="Run 6 Upgrade-2 scenarios: adaptive vol + cost-lock safety valve")
    ap.add_argument("--sweep-radar", action="store_true", help="Run 6 causal Online Virtual-Table-2 dynamic toxic-zone radar scenarios")
    ap.add_argument("--sweep-r6-multi", action="store_true", help="Run exact R6 across comma-separated USDC/USDT pairs normalized to $10/order")
    ap.add_argument("--sweep-adaptive-ab", action="store_true", help="Run 3-arm scale-free adaptive A/B (fix_16bp vs Layer1 vs Layer1+2) across comma-separated pairs")
    ap.add_argument("--latency-ms", type=float, default=1.0, help="One-way order entry/response latency in ms (RTT = 2x)")
    ap.add_argument("--latency-list", type=str, default="", help="Comma-separated one-way latencies in ms for --sweep-r6-multi (e.g. '1,5,20,50')")
    ap.add_argument("--out-json", type=Path, default=Path("report.json"))
    args = ap.parse_args()

    if args.npz_dir is None:
        print(f"WIDE QUOTE MM OK | HAS_HBT={HAS_HBT}")
        return

    PAIR_SPECS = {
        "ENAUSDC":      (1e-5, 1.0),
        "AAVEUSDC":     (0.01, 0.1),
        "BCHUSDC":      (0.01, 0.001),
        "TIAUSDC":      (1e-4, 1.0),
        "HBARUSDC":     (1e-5, 1.0),
        "ORDIUSDC":     (0.001, 0.1),
        "PENGUUSDC":    (1e-6, 1.0),
        "1000PEPEUSDC": (1e-7, 1.0),
        "HYPEUSDC":     (0.001, 0.01),
        "CRVUSDC":      (1e-4, 0.1),
        "ETHFIUSDC":    (1e-4, 0.1),
        "TRXUSDC":      (1e-5, 1.0),
        "WLFIUSDC":     (1e-5, 1.0),   # 1e-5 during 2026-12-06..12-12 (changed to 1e-6 on 2026-12-16)
        "BIOUSDC":      (1e-5, 1.0),
    }

    if args.sweep_adaptive_ab:
        sym_list = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
        ref_list = [s.strip().upper() for s in args.ref_symbol.split(",") if s.strip()] if args.ref_symbol.strip() else []
        lat_ns = int(round(float(args.latency_ms) * 1_000_000))
        arms = [
            ("fix_16bp",          0, 1.0),
            ("layer1_vol_spr",    1, 1.0),
            ("layer12_dyn_table", 2, 1.0),
        ]
        runs = []
        for idx, sym_u in enumerate(sym_list):
            ref_u = ref_list[idx] if idx < len(ref_list) else (sym_u[:-4] + "USDT" if sym_u.endswith("USDC") else "")
            f0_s = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_u.lower() in p.name.lower())
            f1_s = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_u.lower() in p.name.lower()) if ref_u else None
            if not f0_s:
                raise FileNotFoundError(f"No .npz for {sym_u} under {args.npz_dir}")
            spec_t_sz, l_sz = PAIR_SPECS.get(sym_u, (args.tick_size, args.lot_size))
            t_sz = infer_tick_size(f0_s[0], spec_t_sz)
            if abs(t_sz - spec_t_sz) > 1e-12:
                print(f"[TICK_AUTOFIX] {sym_u}: spec={spec_t_sz:g} -> npz={t_sz:g}", flush=True)
            ref_t_sz = infer_tick_size(f1_s[0], t_sz) if f1_s else t_sz
            arr0 = np.load(f0_s[0])["data"]
            valid_px = arr0["px"][arr0["px"] > 0.0]
            first_px = float(valid_px[0]) if len(valid_px) > 0 else 1.0
            tick_bp = round(1e4 * t_sz / first_px, 3)
            raw_qty = 10.0 / first_px
            o_qty = max(l_sz, round(round(raw_qty / l_sz) * l_sz, 8))
            rp_t = max(1, int(round(0.5e-4 * first_px / t_sz)))
            print(
                f"=== ADAPTIVE A/B [{sym_u} / {ref_u}] files={len(f0_s)}/{len(f1_s) if f1_s else 0} "
                f"px0={first_px:.6g} tick={t_sz:g} ({tick_bp:.2f}bp) qty={o_qty:g} (~${o_qty*first_px:.2f}) rp={rp_t}t ===",
                flush=True,
            )
            for arm_name, s_mode, b_mult in arms:
                r_one = run_one(
                    f0_s, f1_s, t_sz, l_sz, o_qty,
                    base_bp=16.0, skew_bp=0.5, floor_bp=16.0,
                    max_units=args.max_units, reprice_ticks=rp_t,
                    basis_tau_s=args.basis_tau, latency_ns=lat_ns,
                    min_profit_bp=2.0,
                    floor_ratio=1.0,
                    lock_decay_start_s=1800.0, lock_max_hold_s=14400.0, lock_mae_bp=200.0,
                    radar_on=False,
                    custom_label=f"{arm_name}_{sym_u}",
                    ref_tick_size=ref_t_sz,
                    scale_mode=s_mode,
                    base_mult=b_mult,
                )
                r_one["arm"] = arm_name
                r_one["symbol"] = sym_u
                r_one["ref_symbol"] = ref_u
                r_one["tick_size"] = t_sz
                r_one["ref_tick_size"] = ref_t_sz
                r_one["tick_bp"] = tick_bp
                r_one["lot_size"] = l_sz
                r_one["order_qty"] = o_qty
                r_one["first_px"] = round(first_px, 6)
                r_one["reprice_ticks"] = rp_t
                r_one["num_npz_files"] = len(f0_s)
                runs.append(r_one)
        report = {
            "status": "complete",
            "mode": "sweep_adaptive_ab",
            "config": {
                "symbols": sym_list,
                "ref_symbols": ref_list,
                "max_units": args.max_units,
                "basis_tau_s": args.basis_tau,
                "one_way_latency_ms": float(args.latency_ms),
                "arms": [{"arm": a, "scale_mode": m, "base_mult": bm} for a, m, bm in arms],
            },
            "runs": runs,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"WROTE {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)
        return

    if args.sweep_r6_multi:
        sym_list = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
        ref_list = [s.strip().upper() for s in args.ref_symbol.split(",") if s.strip()] if args.ref_symbol.strip() else []
        lat_list = [float(x.strip()) for x in args.latency_list.split(",") if x.strip()] if args.latency_list.strip() else [float(args.latency_ms)]
        runs = []
        for idx, sym_u in enumerate(sym_list):
            ref_u = ref_list[idx] if idx < len(ref_list) else (sym_u[:-4] + "USDT" if sym_u.endswith("USDC") else "")
            f0_s = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_u.lower() in p.name.lower())
            f1_s = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_u.lower() in p.name.lower()) if ref_u else None
            if not f0_s:
                raise FileNotFoundError(f"No .npz for {sym_u} under {args.npz_dir}")
            spec_t_sz, l_sz = PAIR_SPECS.get(sym_u, (args.tick_size, args.lot_size))
            t_sz = infer_tick_size(f0_s[0], spec_t_sz)
            if abs(t_sz - spec_t_sz) > 1e-12:
                print(f"[TICK_AUTOFIX] {sym_u}: spec={spec_t_sz:g} -> npz={t_sz:g}", flush=True)
            ref_t_sz = infer_tick_size(f1_s[0], t_sz) if f1_s else t_sz
            if f1_s and abs(ref_t_sz - t_sz) > 1e-12:
                print(f"[REF_TICK_DIFF] {ref_u}: target={t_sz:g} ref={ref_t_sz:g}", flush=True)
            arr0 = np.load(f0_s[0])["data"]
            valid_px = arr0["px"][arr0["px"] > 0.0]
            first_px = float(valid_px[0]) if len(valid_px) > 0 else 1.0
            raw_qty = 10.0 / first_px
            o_qty = max(l_sz, round(round(raw_qty / l_sz) * l_sz, 8))
            rp_t = max(1, int(round(0.5e-4 * first_px / t_sz)))
            print(
                f"=== R6 MULTI [{sym_u} / {ref_u}] files={len(f0_s)}/{len(f1_s) if f1_s else 0} "
                f"px0={first_px:.6g} tick={t_sz:g} (ref={ref_t_sz:g}) lot={l_sz:g} qty={o_qty:g} (~${o_qty*first_px:.2f}) rp={rp_t}t lats={lat_list} ===",
                flush=True,
            )
            for lat_ms in lat_list:
                lat_ns = int(round(lat_ms * 1_000_000))
                lbl = f"R6_{sym_u}_lat{lat_ms:g}ms" if len(lat_list) > 1 else f"R6_{sym_u}"
                r_one = run_one(
                    f0_s, f1_s, t_sz, l_sz, o_qty,
                    base_bp=16.0, skew_bp=0.5, floor_bp=16.0,
                    max_units=args.max_units, reprice_ticks=rp_t,
                    basis_tau_s=args.basis_tau, latency_ns=lat_ns,
                    min_profit_bp=2.0,
                    floor_ratio=1.0,
                    lock_decay_start_s=1800.0, lock_max_hold_s=14400.0, lock_mae_bp=200.0,
                    radar_on=False,
                    custom_label=lbl,
                    ref_tick_size=ref_t_sz,
                )
                r_one["symbol"] = sym_u
                r_one["ref_symbol"] = ref_u
                r_one["tick_size"] = t_sz
                r_one["ref_tick_size"] = ref_t_sz
                r_one["lot_size"] = l_sz
                r_one["order_qty"] = o_qty
                r_one["first_px"] = round(first_px, 6)
                r_one["reprice_ticks"] = rp_t
                r_one["num_npz_files"] = len(f0_s)
                r_one["one_way_latency_ms"] = lat_ms
                r_one["rtt_latency_ms"] = round(2.0 * lat_ms, 3)
                runs.append(r_one)
        report = {
            "status": "complete",
            "mode": "sweep_r6_multi",
            "config": {
                "symbols": sym_list,
                "ref_symbols": ref_list,
                "max_units": args.max_units,
                "basis_tau_s": args.basis_tau,
                "latency_ms_list": lat_list,
                "r6_params": {"base_bp": 16.0, "floor_bp": 16.0, "skew_bp": 0.5, "min_profit_bp": 2.0, "decay_s": 1800.0, "max_hold_s": 14400.0, "mae_bp": 200.0},
            },
            "runs": runs,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"WROTE {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)
        return

    sym_lo = args.symbol.lower()
    f0 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_lo in p.name.lower())
    f1 = None
    if args.ref_symbol.strip():
        ref_lo = args.ref_symbol.strip().lower()
        f1 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_lo in p.name.lower())
    if not f0:
        raise FileNotFoundError(f"No .npz for {args.symbol} under {args.npz_dir}")

    if args.sweep_radar:
        # 6 strictly causal Online Virtual-Table-2 dynamic toxic-zone radar scenarios (zero peeking!)
        radar_specs = [
            # (label, base_bp, skew_bp, floor_bp, mp_bp, fl_ratio, dec_s, mh_s, mae, r_on, r_thr)
            ("R1_radar_zerosk_t2",  16.0, 0.0,  0.0, -1.0, 0.00,    0.0,     0.0,   0.0, True,  2.0),
            ("R2_radar_zerosk_t4",  16.0, 0.0,  0.0, -1.0, 0.00,    0.0,     0.0,   0.0, True,  4.0),
            ("R3_radar_A2g_sk05",   16.0, 0.5, 10.0, -1.0, 1.00,    0.0,     0.0,   0.0, True,  2.0),
            ("R4_radar_B3_valve",   16.0, 1.5, 10.0,  2.0, 0.75, 1800.0, 14400.0, 150.0, True,  2.0),
            ("R5_radar_B2g_valve",  16.0, 0.5, 10.0,  2.0, 1.00, 1800.0, 14400.0, 200.0, True,  4.0),
            ("R6_fix16_B2g_valve",  16.0, 0.5, 16.0,  2.0, 1.00, 1800.0, 14400.0, 200.0, False, 0.0),
        ]
        runs = []
        for lbl, b_bp, sk_bp, fl_bp, mp_bp, flr, dec_s, mh_s, mae, r_on, r_thr in radar_specs:
            runs.append(run_one(
                f0, f1, args.tick_size, args.lot_size, args.order_qty,
                base_bp=b_bp, skew_bp=sk_bp, floor_bp=fl_bp,
                max_units=args.max_units, reprice_ticks=args.reprice_ticks,
                basis_tau_s=args.basis_tau, min_profit_bp=mp_bp,
                floor_ratio=flr,
                lock_decay_start_s=dec_s, lock_max_hold_s=mh_s, lock_mae_bp=mae,
                radar_on=r_on, radar_horizon_s=60.0, radar_win=20, radar_min_n=5, radar_thresh_bp=r_thr,
                custom_label=lbl,
            ))
        scenarios = None
    elif args.sweep_v2:
        # 6 controlled Upgrade-2 scenarios on 133.2h pure depth@0ms dataset
        v2_specs = [
            # (label, base_bp, skew_bp, floor_bp, mp_bp, vol_k, min_bp, max_bp, floor_ratio, decay_s, max_hold_s, mae_bp)
            ("V2_1_adapt_zerosk",   16.0, 0.0,  0.0, -1.0, 0.75, 10.0, 20.0, 0.00,    0.0,     0.0,   0.0),
            ("V2_2_adapt_A2_sk1",   16.0, 1.0, 10.0, -1.0, 0.75, 10.0, 20.0, 1.00,    0.0,     0.0,   0.0),
            ("V2_3_adapt_A3_sk15",  16.0, 1.5, 10.0, -1.0, 0.75, 10.0, 20.0, 0.75,    0.0,     0.0,   0.0),
            ("V2_4_B3_valve_only",  16.0, 3.0, 12.0,  2.0, 0.00, 10.0, 20.0, 0.00, 1800.0, 14400.0, 150.0),
            ("V2_5_adapt_B3_valve", 16.0, 1.5, 10.0,  2.0, 0.75, 10.0, 20.0, 0.75, 1800.0, 14400.0, 150.0),
            ("V2_6_adapt_B2_valve", 16.0, 1.0, 10.0,  2.0, 0.75, 10.0, 20.0, 1.00, 1800.0, 14400.0, 200.0),
        ]
        runs = []
        for lbl, b_bp, sk_bp, fl_bp, mp_bp, vk, mnb, mxb, flr, dec_s, mh_s, mae in v2_specs:
            runs.append(run_one(
                f0, f1, args.tick_size, args.lot_size, args.order_qty,
                base_bp=b_bp, skew_bp=sk_bp, floor_bp=fl_bp,
                max_units=args.max_units, reprice_ticks=args.reprice_ticks,
                basis_tau_s=args.basis_tau, min_profit_bp=mp_bp,
                vol_k=vk, min_bp=mnb, max_bp=mxb, floor_ratio=flr,
                lock_decay_start_s=dec_s, lock_max_hold_s=mh_s, lock_mae_bp=mae,
                custom_label=lbl,
            ))
        scenarios = None
    elif args.sweep_oos:
        # Strict OOS validation (zero parameter retuning): 16bp zero-skew, A2, A3, B3
        scenarios = [
            (16.0, 0.0,  0.0, -1.0),  # Baseline: d=16bp zero-skew
            (16.0, 3.0, 16.0, -1.0),  # A2: d=16bp pure one-sided skew (no lock)
            (16.0, 3.0, 12.0, -1.0),  # A3: d=16bp mild skew fl=12 (no lock)
            (16.0, 3.0, 12.0,  2.0),  # B3: A3 + long/short avg_cost +2bp lock
        ]
    elif args.sweep_ab:
        # (base_bp, skew_bp, floor_bp, min_profit_bp)
        scenarios = [
            (12.0, 3.0, 12.0, -1.0),  # A1: d=12bp one-sided skew (never lower exit below 12bp)
            (16.0, 3.0, 16.0, -1.0),  # A2: d=16bp one-sided skew (never lower exit below 16bp)
            (16.0, 3.0, 12.0, -1.0),  # A3: d=16bp mild skew (exit floor 12bp)
            (12.0, 2.0,  6.0,  2.0),  # B1: d=12bp fl=6 sk=2 + long/short avg_cost +2bp floor
            (16.0, 2.0,  6.0,  2.0),  # B2: d=16bp fl=6 sk=2 + long/short avg_cost +2bp floor
            (16.0, 3.0, 12.0,  2.0),  # B3: A3 + long/short avg_cost +2bp floor
        ]
    elif args.sweep:
        scenarios = [
            (10.0, 0.0, 0.0, -1.0),
            (12.0, 0.0, 0.0, -1.0),
            (16.0, 0.0, 0.0, -1.0),
            (12.0, 2.0, 6.0, -1.0),
            (16.0, 2.0, 6.0, -1.0),
        ]
    else:
        scenarios = [(args.base_bp, args.skew_bp, args.floor_bp, args.min_profit_bp)]

    if scenarios is not None:
        runs = []
        for base_bp, skew_bp, floor_bp, mp_bp in scenarios:
            runs.append(run_one(
                f0, f1, args.tick_size, args.lot_size, args.order_qty,
                base_bp=base_bp, skew_bp=skew_bp, floor_bp=floor_bp,
                max_units=args.max_units, reprice_ticks=args.reprice_ticks,
                basis_tau_s=args.basis_tau, min_profit_bp=mp_bp,
            ))

    report = {
        "status": "complete",
        "config": {
            "symbol": args.symbol.upper(),
            "ref_symbol": args.ref_symbol.upper() if args.ref_symbol.strip() else "",
            "num_npz_files": len(f0),
            "tick_size": args.tick_size,
            "lot_size": args.lot_size,
            "order_qty": args.order_qty,
            "max_units": args.max_units,
            "reprice_ticks": args.reprice_ticks,
            "basis_tau_s": args.basis_tau,
        },
        "runs": runs,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)


if __name__ == "__main__":
    main()
