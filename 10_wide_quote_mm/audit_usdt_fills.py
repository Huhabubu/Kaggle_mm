"""Fill audit for the 100 ms locked experiment at f43e43e.

Keep the replay kernel isolated from the production strategy. The only new
actions are the optional gap-only arms. Each audit row is a simulated fill.
Exchange, submission and receipt timestamps are ns relative to t0. Signed
gaps are positive for adverse movement. Peaks consider observations in
[fill-101 ms, fill-1 ms), from placement or after the 2 ms round trip.
Future USDC mids are outcome labels and never enter a decision.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from numba import njit
from hftbacktest import BUY, SELL, GTX, LIMIT, BacktestAsset, HashMapMarketDepthBacktest, Recorder
from wide_quote_mm import _bid_level_rank, _ask_level_rank

@njit(cache=False)
def run_wide_quote_shield_hbt(
    audit, mode, hbt,
    tick_size,
    order_qty,
    base_bp=16.0,
    skew_bp=0.5,
    floor_bp=16.0,
    max_units=8.0,
    step_ns=100_000_000,
    warmup_s=600.0,
    reprice_ticks=3,
    recorder=None,
    record_every_s=10.0,
    rank_sample_every_s=1.0,
    ref_tick_size=0.001,
    basis_tau_s=120.0,
    min_profit_bp=2.0,
    lock_decay_start_s=1800.0,
    lock_max_hold_s=14400.0,
    lock_mae_bp=200.0,
    anchor_mode=1,           # 0=local mid_USDC (thesis Ch3.4.3), 1=USDT fair_px (R6 + thesis shield)
    shield_on=True,          # True enables thesis Ch3.3-3.4 event-driven risk-side pause
    z_thresh=1.645,          # Outer signal threshold (thesis default 1.645 * s_D)
    refresh_z=1.0,           # Inner normal-anchor refresh band (thesis default 1.0 * s_D)
    stale_ms=250.0,          # External quote staleness cutoff in ms (thesis default 250ms)
    basis_win_s=600.0,       # Rolling time-weighted normal basis window (thesis default 600s)
    basis_step_s=5.0,        # Rolling basis update cadence (thesis default 5s)
    timer_only_reconcile=False,  # True locks quote/refill cadence strictly to 100ms timer (exact R6 parity); only shield cancels run sub-ms
):
    """Event-driven Wide-Quote MM with Thesis Ch3.3-3.4 Cross-Market Lead-Lag Risk-Side Pause.

    Implements:
      - Exact time-weighted rolling normal basis mean mu_D(t_g) & std s_D(t_g) over 600s (5s buckets).
      - Normal reference anchor (a_B, a_M) updated inside |G(t)| <= refresh_z * s_D, locked outside.
      - Lead-market source filter: |G(t)| > z_thresh * s_D, G(t)*dB > 0, |dB| > |dM|,
        initial trigger on USDT mid change event, 250ms staleness guard.
      - Channel 3 (Risk-side Pause): immediately cancels and pauses threatened side on trigger,
        leaving opposite side quote and queue priority untouched; strict cancel-before-replace.
    """
    oid = 1
    n_submits = 0
    n_cancels = 0
    shield_triggers = 0
    shield_cancels = 0
    max_abs_pos = 0.0
    rank_hist = np.zeros((2, 102), dtype=np.int64)
    sum_bid_dist_t = 0.0
    sum_ask_dist_t = 0.0
    n_bid_dist = 0
    n_ask_dist = 0

    prev_pos = 0.0
    prev_bal = 0.0
    avg_cost = 0.0
    pos_open_ts = -1

    # Time-weighted active stats (in seconds)
    active_s = 0.0
    cap_long_s = 0.0
    cap_short_s = 0.0
    cost_lock_s = 0.0
    valve_unlock_s = 0.0
    shield_active_s = 0.0
    stat_ready_s = 0.0

    # Rolling time-weighted basis ring buffer (120 x 5s = 600s)
    N_BKT = int(round(basis_win_s / basis_step_s))
    if N_BKT < 4:
        N_BKT = 4
    BKT_NS = int(round(basis_step_s * 1e9))
    bkt_dt = np.zeros(N_BKT, dtype=np.float64)
    bkt_sx = np.zeros(N_BKT, dtype=np.float64)
    bkt_sx2 = np.zeros(N_BKT, dtype=np.float64)
    cur_bkt = 0
    cur_dt = 0.0
    cur_sx = 0.0
    cur_sx2 = 0.0
    filled_bkts = 0
    tot_dt = 0.0
    tot_sx = 0.0
    tot_sx2 = 0.0
    d_offset = np.nan
    mu_D = 0.0
    sigma_D = 0.0
    stat_ready = False
    min_valid_dt = 0.99 * basis_win_s

    # Anchor & signal state
    has_anchor = False
    anchor_B = 0.0
    anchor_M = 0.0
    sig_dir = 0              # +1: USDT high -> Ask threatened; -1: USDT low -> Bid threatened
    stale_ns = int(round(stale_ms * 1e6))
    last_ref_bbo_ts = -1

    # EMA basis for anchor_mode == 1 (exact continuous-time decay)
    ema_basis = np.nan

    # Initial feed wait to anchor simulation clock
    res0 = hbt.wait_next_feed(True, step_ns)
    if res0 == 1 or res0 < 0:
        return (
            0.0, 0.0, 0.0, 0.0, 0, 0.0, 0, 0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0, 0, rank_hist,
        )
    now_ts = hbt.current_timestamp
    t0_ns = now_ts
    audit[-1,0]=t0_ns//1000000
    audit[-1,1]=t0_ns%1000000
    warmup_end_ns = t0_ns + int(round(warmup_s * 1e9))
    rec_step_ns = int(round(record_every_s * 1e9))
    rank_step_ns = int(round(rank_sample_every_s * 1e9))
    next_timer_ns = now_ts + step_ns
    next_rec_ns = now_ts + rec_step_ns
    next_rank_ns = now_ts + rank_step_ns
    bucket_end_ns = now_ts + BKT_NS

    prev_bb = -1
    prev_ba = -1
    prev_rbb = -1
    prev_rba = -1
    prev_valid = False
    prev_raw_mid = 0.0
    prev_ref_mid = 0.0
    prev_D = 0.0
    prev_stat_ts = now_ts
    prev_active_ts = now_ts
    prev_q = 0.0
    prev_cost_locked = False
    prev_valve_unlocked = False
    sig165=0
    sig300=0
    prev_sig_dir = 0
    nfill = 0
    # A 100ms trailing window, no earlier than order placement.
    # Timestamps stored relative to t0 in ns, so float64 preserves integers.
    hist=np.zeros((16384,7))
    placed=np.zeros((65536,4))
    nobs=0
    pending=np.zeros(3,dtype=np.int64)
    horizon=np.array([1e9,10e9,60e9])
    while True:
        if hbt.state_values(0).num_trades > nfill:
            it=hbt.orders(0).values()
            while it.has_next():
                o=it.get()
                if o.status!=3:
                    continue
                if nfill >= len(audit)-1:
                    raise ValueError("fill audit capacity exceeded")
                a=audit[nfill]
                ix=int(o.order_id%65536)
                if placed[ix,0]!=o.order_id:
                    raise ValueError("order ID ring overflow")
                side=1 if o.side==BUY else -1
                ex=o.exch_timestamp-t0_ns
                cutoff=ex-1000000
                start=max(placed[ix,1],cutoff-100000000)
                a[0]=ex
                a[1]=now_ts-t0_ns
                a[2]=side
                a[3]=o.exec_price
                a[4]=o.exec_qty
                a[5]=placed[ix,1]
                a[6]=-side*placed[ix,2]
                a[7]=-side*placed[ix,3]
                a[8]=0.0
                a[9]=0.0
                a[10]=0.0
                a[11]=0.0
                a[12]=0.0
                a[13]=0.0
                a[14]=0.0
                a[15]=0.0
                a[22]=o.order_id
                a[23]=0.0
                a[24]=np.nan
                for jj in range(nobs-1,max(-1,nobs-16385),-1):
                    h=hist[jj%16384]
                    if h[0]<start:
                        break
                    if h[0]>=cutoff:
                        continue
                    if h[0]!=placed[ix,1] and h[0]<placed[ix,1]+2000000:
                        continue
                    if math.isnan(a[16]):
                        a[16]=-side*h[1]
                        a[17]=-side*h[2]
                        a[18]=(ex-h[0])/1e6
                    adv=-side*h[1]
                    if adv>1.645 and -side*h[2]>=base_bp*0.5:
                        a[23]=1.0
                    if adv>a[8]:
                        a[24]=(ex-h[0])/1e6
                        a[8]=adv
                        a[9]=-side*h[2]
                    a[10]=max(a[10],-side*h[2])
                    if -side*h[3]>0:
                        a[11]=max(a[11],adv)
                        a[12]=max(a[12],-side*h[2])
                        a[13]=(ex-h[0])/1e6
                    if -side*h[4]>0:
                        a[14]=max(a[14],adv)
                    if -side*h[5]>0:
                        a[15]=max(a[15],adv)
                nfill+=1
        hbt.clear_inactive_orders(0)
        depth = hbt.depth(0)
        rdepth = hbt.depth(1)
        bb = depth.best_bid_tick
        ba = depth.best_ask_tick
        rbb = rdepth.best_bid_tick
        rba = rdepth.best_ask_tick

        valid_m = (bb > 0 and ba > bb and ba < 1_000_000_000)
        valid_r = (rbb > 0 and rba > rbb and rba < 1_000_000_000)
        valid_both = valid_m and valid_r

        # 1. Integrate previous piecewise-constant D(t) over [prev_stat_ts, now_ts]
        if now_ts > prev_stat_ts:
            dt_s = (now_ts - prev_stat_ts) * 1e-9
            if prev_valid and dt_s > 0.0:
                if not math.isfinite(d_offset):
                    d_offset = prev_D
                x_val = prev_D - d_offset
                cur_dt += dt_s
                cur_sx += x_val * dt_s
                cur_sx2 += x_val * x_val * dt_s
            prev_stat_ts = now_ts

        # Roll 5s basis buckets if crossed
        while now_ts >= bucket_end_ns:
            tot_dt += cur_dt - bkt_dt[cur_bkt]
            tot_sx += cur_sx - bkt_sx[cur_bkt]
            tot_sx2 += cur_sx2 - bkt_sx2[cur_bkt]
            bkt_dt[cur_bkt] = cur_dt
            bkt_sx[cur_bkt] = cur_sx
            bkt_sx2[cur_bkt] = cur_sx2
            cur_dt = 0.0
            cur_sx = 0.0
            cur_sx2 = 0.0
            cur_bkt += 1
            if cur_bkt >= N_BKT:
                cur_bkt = 0
            if filled_bkts < N_BKT:
                filled_bkts += 1
            bucket_end_ns += BKT_NS

            if filled_bkts >= N_BKT and tot_dt >= min_valid_dt and math.isfinite(d_offset):
                mx = tot_sx / tot_dt
                varx = (tot_sx2 / tot_dt) - mx * mx
                if varx > 0.0:
                    mu_D = d_offset + mx
                    sigma_D = math.sqrt(varx)
                    stat_ready = (sigma_D > 1e-12)
                else:
                    stat_ready = False
            else:
                stat_ready = False

        # Recorder at fixed 10s cadence (aligned with original R6 stats)
        if recorder is not None and now_ts >= next_rec_ns:
            recorder.record(hbt)
            while next_rec_ns <= now_ts:
                next_rec_ns += rec_step_ns

        # Track BBO transitions
        m_bbo_changed = (bb != prev_bb) or (ba != prev_ba)
        r_bbo_changed = (rbb != prev_rbb) or (rba != prev_rba)
        is_timer = (now_ts >= next_timer_ns)
        if is_timer:
            while next_timer_ns <= now_ts:
                next_timer_ns += step_ns

        ref_mid_changed = False
        if valid_both:
            raw_mid_px = 0.5 * (bb + ba) * tick_size
            ref_mid_px = 0.5 * (rbb + rba) * ref_tick_size
            if r_bbo_changed:
                last_ref_bbo_ts = now_ts
                if prev_valid and abs(ref_mid_px - prev_ref_mid) > 1e-12:
                    ref_mid_changed = True
            # Continuous-time EMA basis update (for anchor_mode == 1)
            basis_now = raw_mid_px - ref_mid_px
            if not math.isfinite(ema_basis):
                ema_basis = basis_now
            elif prev_valid:
                dt_ema = (now_ts - prev_active_ts) * 1e-9
                if dt_ema > 0.0 and basis_tau_s > 0.0:
                    a_ema = 1.0 - math.exp(-dt_ema / basis_tau_s)
                    ema_basis = (1.0 - a_ema) * ema_basis + a_ema * basis_now
            prev_raw_mid = raw_mid_px
            prev_ref_mid = ref_mid_px
            prev_D = ref_mid_px - raw_mid_px
            prev_valid = True
        else:
            prev_valid = False

        prev_bb = bb
        prev_ba = ba
        prev_rbb = rbb
        prev_rba = rba

        # 2. Update Thesis Ch3.3.3 cross-market signal & anchor on every relevant update
        prev_sig_before = sig_dir
        if valid_both and stat_ready:
            G_now = (ref_mid_px - raw_mid_px) - mu_D
            if abs(G_now) <= refresh_z * sigma_D:
                anchor_B = ref_mid_px
                anchor_M = raw_mid_px
                has_anchor = True
                sig_dir = 0
            elif has_anchor:
                dB = ref_mid_px - anchor_B
                dM = raw_mid_px - anchor_M
                stale = (last_ref_bbo_ts < 0) or ((now_ts - last_ref_bbo_ts) > stale_ns)
                if (not stale) and (abs(G_now) > z_thresh * sigma_D) and ((G_now * dB) > 0.0) and (abs(dB) > abs(dM)):
                    cand_dir = 1 if G_now > 0.0 else -1
                else:
                    cand_dir = 0
                if sig_dir == 0:
                    if cand_dir != 0 and ref_mid_changed:
                        sig_dir = cand_dir
                        if now_ts >= warmup_end_ns:
                            shield_triggers += 1
                else:
                    if cand_dir == sig_dir:
                        pass
                    elif cand_dir != 0 and ref_mid_changed:
                        sig_dir = cand_dir
                        if now_ts >= warmup_end_ns:
                            shield_triggers += 1
                    else:
                        sig_dir = 0
        else:
            sig_dir = 0

        z=0.0
        gbp=0.0
        leader=0
        if valid_both and stat_ready:
            z=G_now/sigma_D
            gbp=G_now/raw_mid_px*1e4
            if has_anchor and abs(z)>1.0 and now_ts-last_ref_bbo_ts<=stale_ns:
                if G_now*(ref_mid_px-anchor_B)>0 and abs(ref_mid_px-anchor_B)>abs(raw_mid_px-anchor_M):
                    leader=1 if G_now>0 else -1
        if abs(z)>1.645 and (sig165==leader or ref_mid_changed):
            sig165=leader
        else:
            sig165=0
        if abs(z)>3 and (sig300==leader or ref_mid_changed):
            sig300=leader
        else:
            sig300=0
        h=hist[nobs%16384]
        h[0]=now_ts-t0_ns
        h[1]=z
        h[2]=gbp
        h[3]=sig165
        h[4]=sig300
        h[5]=leader if ref_mid_changed else 0
        nobs+=1
        if valid_m:
            for kk in range(3):
                while pending[kk]<nfill and now_ts-t0_ns>=audit[pending[kk],0]+horizon[kk]:
                    audit[pending[kk],19+kk]=0.5*(bb+ba)*tick_size
                    pending[kk]+=1
        eff_sig = sig_dir if shield_on else 0
        if mode>0 and shield_on:
            eff_sig=(1 if z>0 else -1) if abs(z)>z_thresh and abs(gbp)>=mode-1 else 0
            prev_sig_before=prev_sig_dir
        sig_changed = (eff_sig != (prev_sig_before if shield_on else 0))

        # Accumulate active-period duration metrics
        if now_ts >= warmup_end_ns and now_ts > prev_active_ts:
            dt_act = (now_ts - prev_active_ts) * 1e-9
            if dt_act > 0.0:
                active_s += dt_act
                if prev_q >= max_units - 0.5:
                    cap_long_s += dt_act
                elif prev_q <= -max_units + 0.5:
                    cap_short_s += dt_act
                if prev_cost_locked:
                    cost_lock_s += dt_act
                if prev_valve_unlocked:
                    valve_unlock_s += dt_act
                if prev_sig_dir != 0:
                    shield_active_s += dt_act
                if stat_ready:
                    stat_ready_s += dt_act
        prev_active_ts = now_ts
        prev_sig_dir = eff_sig

        # 3. Trading logic after warmup
        if valid_both and now_ts >= warmup_end_ns:
            st_now = hbt.state_values(0)
            pos = st_now.position
            bal = st_now.balance
            dq = pos - prev_pos
            pos_changed = abs(dq) > 1e-12
            if pos_changed:
                fill_px = -(bal - prev_bal) / dq
                if fill_px > 0.0 and math.isfinite(fill_px):
                    if abs(prev_pos) <= 1e-12:
                        avg_cost = fill_px
                        pos_open_ts = now_ts
                    elif prev_pos * dq > 0.0:
                        avg_cost = (abs(prev_pos) * avg_cost + abs(dq) * fill_px) / abs(pos)
                    else:
                        if abs(pos) <= 1e-12:
                            avg_cost = 0.0
                            pos_open_ts = -1
                        elif prev_pos * pos < 0.0:
                            avg_cost = fill_px
                            pos_open_ts = now_ts
            prev_pos = pos
            prev_bal = bal
            if abs(pos) > max_abs_pos:
                max_abs_pos = abs(pos)
            q = pos / order_qty
            prev_q = q

            # Fast-path immediate threat-side cancel on signal trigger (sub-ms event-driven!)
            if shield_on and eff_sig != 0 and sig_changed:
                vals_f = hbt.orders(0).values()
                while vals_f.has_next():
                    o = vals_f.get()
                    if eff_sig > 0 and o.side == SELL and o.cancellable:
                        hbt.cancel(0, o.order_id, False)
                        n_cancels += 1
                        shield_cancels += 1
                    elif eff_sig < 0 and o.side == BUY and o.cancellable:
                        hbt.cancel(0, o.order_id, False)
                        n_cancels += 1
                        shield_cancels += 1

            # Full quote / order reconciliation:
            # - timer_only_reconcile=True: strictly every 100ms (exact R6 parity; only shield cancels are sub-ms)
            # - timer_only_reconcile=False: also reconcile on signal/pos/order events
            do_reconcile = is_timer if timer_only_reconcile else (is_timer or sig_changed or pos_changed or (res0 == 3))
            if do_reconcile:
                allow_b = (q < max_units - 1e-6) and (eff_sig >= 0)
                allow_a = (q > -max_units + 1e-6) and (eff_sig <= 0)

                if anchor_mode == 1 and math.isfinite(ema_basis):
                    fair_px = ref_mid_px + ema_basis
                else:
                    fair_px = raw_mid_px

                if skew_bp > 0.0:
                    db_bp = base_bp + skew_bp * q
                    da_bp = base_bp - skew_bp * q
                    if db_bp < floor_bp:
                        db_bp = floor_bp
                    if da_bp < floor_bp:
                        da_bp = floor_bp
                else:
                    db_bp = base_bp
                    da_bp = base_bp

                want_b = int(math.floor((fair_px * (1.0 - db_bp * 1e-4)) / tick_size))
                want_a = int(math.ceil((fair_px * (1.0 + da_bp * 1e-4)) / tick_size))

                cost_locked_now = False
                valve_unlocked_now = False
                if min_profit_bp >= 0.0 and avg_cost > 0.0 and abs(pos) > 1e-9:
                    hold_s = (now_ts - pos_open_ts) * 1e-9 if pos_open_ts >= 0 else 0.0
                    adv_bp = ((avg_cost - fair_px) / avg_cost * 1e4) if pos > 0.0 else ((fair_px - avg_cost) / avg_cost * 1e4)
                    valve_release = False
                    if lock_mae_bp > 0.0 and adv_bp >= lock_mae_bp:
                        valve_release = True
                    if lock_max_hold_s > 0.0 and hold_s >= lock_max_hold_s:
                        valve_release = True
                    if valve_release:
                        valve_unlocked_now = True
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
                                cost_locked_now = True
                        elif pos < -1e-9:
                            max_b_t = int(math.floor((avg_cost * (1.0 - eff_mp_bp * 1e-4)) / tick_size))
                            if want_b > max_b_t:
                                want_b = max_b_t
                                cost_locked_now = True
                prev_cost_locked = cost_locked_now
                prev_valve_unlocked = valve_unlocked_now

                # Strictly outside best_bid / best_ask
                if want_b > bb:
                    want_b = bb
                if want_a < ba:
                    want_a = ba
                if want_b >= want_a:
                    want_b = bb
                    want_a = ba

                if now_ts >= next_rank_ns:
                    if allow_b and want_b > 0:
                        rank_hist[0, _bid_level_rank(depth, bb, want_b)] += 1
                        sum_bid_dist_t += float(bb - want_b)
                        n_bid_dist += 1
                    if allow_a and want_a > 0:
                        rank_hist[1, _ask_level_rank(depth, ba, want_a)] += 1
                        sum_ask_dist_t += float(want_a - ba)
                        n_ask_dist += 1
                    while next_rank_ns <= now_ts:
                        next_rank_ns += rank_step_ns

                # Order reconciliation: exact R6 parity when timer_only_reconcile=True, strict cancel-before-replace otherwise
                have_b = False
                have_a = False
                vals = hbt.orders(0).values()
                while vals.has_next():
                    o = vals.get()
                    if o.side == BUY:
                        if not timer_only_reconcile:
                            have_b = True
                        if allow_b and abs(o.price_tick - want_b) <= reprice_ticks and not have_b:
                            have_b = True
                        elif not (allow_b and abs(o.price_tick - want_b) <= reprice_ticks):
                            if o.cancellable:
                                hbt.cancel(0, o.order_id, False)
                                n_cancels += 1
                                if eff_sig < 0:
                                    shield_cancels += 1
                    elif o.side == SELL:
                        if not timer_only_reconcile:
                            have_a = True
                        if allow_a and abs(o.price_tick - want_a) <= reprice_ticks and not have_a:
                            have_a = True
                        elif not (allow_a and abs(o.price_tick - want_a) <= reprice_ticks):
                            if o.cancellable:
                                hbt.cancel(0, o.order_id, False)
                                n_cancels += 1
                                if eff_sig > 0:
                                    shield_cancels += 1

                if allow_b and (not have_b) and want_b > 0:
                    ii=oid%65536
                    placed[ii,0]=oid
                    placed[ii,1]=now_ts-t0_ns
                    placed[ii,2]=z
                    placed[ii,3]=gbp
                    hbt.submit_buy_order(0, oid, want_b * tick_size, order_qty, GTX, LIMIT, False)
                    oid += 1
                    n_submits += 1
                if allow_a and (not have_a) and want_a > 0:
                    ii=oid%65536
                    placed[ii,0]=oid
                    placed[ii,1]=now_ts-t0_ns
                    placed[ii,2]=z
                    placed[ii,3]=gbp
                    hbt.submit_sell_order(0, oid, want_a * tick_size, order_qty, GTX, LIMIT, False)
                    oid += 1
                    n_submits += 1

        # 4. Wait for next market feed / order response or 100ms timer, skipping non-BBO depth noise quickly
        while True:
            to_ns = next_timer_ns - now_ts
            if to_ns < 1_000_000:
                to_ns = 1_000_000
            res0 = hbt.wait_next_feed(True, to_ns)
            if res0 == 1 or res0 < 0:
                break
            now_ts = hbt.current_timestamp
            if res0 == 0 or res0 == 3 or now_ts >= next_timer_ns:
                break
            d_chk = hbt.depth(0)
            rd_chk = hbt.depth(1)
            if (
                d_chk.best_bid_tick != prev_bb
                or d_chk.best_ask_tick != prev_ba
                or rd_chk.best_bid_tick != prev_rbb
                or rd_chk.best_ask_tick != prev_rba
            ):
                break
        if res0 == 1 or res0 < 0:
            break

    if recorder is not None:
        recorder.record(hbt)
    st = hbt.state_values(0)
    end_d = hbt.depth(0)
    end_mid = 0.5 * (end_d.best_bid_tick + end_d.best_ask_tick) * tick_size
    audit[-1,2]=end_mid
    audit[-1,3]=nfill
    equity = st.balance + st.position * end_mid - st.fee
    cap_long_pct = 100.0 * cap_long_s / active_s if active_s > 0.0 else 0.0
    cap_short_pct = 100.0 * cap_short_s / active_s if active_s > 0.0 else 0.0
    cost_lock_pct = 100.0 * cost_lock_s / active_s if active_s > 0.0 else 0.0
    valve_unlock_pct = 100.0 * valve_unlock_s / active_s if active_s > 0.0 else 0.0
    shield_active_pct = 100.0 * shield_active_s / active_s if active_s > 0.0 else 0.0
    stat_ready_pct = 100.0 * stat_ready_s / active_s if active_s > 0.0 else 0.0
    mean_b_dist = sum_bid_dist_t / n_bid_dist if n_bid_dist > 0 else 0.0
    mean_a_dist = sum_ask_dist_t / n_ask_dist if n_ask_dist > 0 else 0.0
    return (
        equity, st.position, st.trading_value, st.fee, st.num_trades, max_abs_pos,
        n_submits, n_cancels, cap_long_pct, cap_short_pct,
        mean_b_dist, mean_a_dist, cost_lock_pct, valve_unlock_pct,
        shield_active_pct, stat_ready_pct, shield_triggers, shield_cancels, rank_hist,
    )


def run_one_shield(
    audit,mode,
    f0, f1, tick_size, lot_size, order_qty,
    base_bp, skew_bp, floor_bp, max_units,
    reprice_ticks=3, basis_tau_s=120.0, latency_ns=1_000_000,
    min_profit_bp=2.0,
    lock_decay_start_s=1800.0, lock_max_hold_s=14400.0, lock_mae_bp=200.0,
    anchor_mode=1, shield_on=True, z_thresh=1.645, refresh_z=1.0, stale_ms=250.0,
    warmup_s=600.0, custom_label="", ref_tick_size=None, timer_only_reconcile=False,
):
    t0 = time.time()
    r_tick = float(ref_tick_size) if ref_tick_size is not None else float(tick_size)
    a0 = (
        BacktestAsset().data(f0).linear_asset(1.0)
        .constant_order_latency(latency_ns, latency_ns)
        .risk_adverse_queue_model().no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0005)
        .tick_size(tick_size).lot_size(lot_size)
    )
    a1 = (
        BacktestAsset().data(f1).linear_asset(1.0)
        .constant_order_latency(latency_ns, latency_ns)
        .risk_adverse_queue_model().no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0005)
        .tick_size(r_tick).lot_size(lot_size)
    )
    hbt = HashMapMarketDepthBacktest([a0, a1])
    recorder = Recorder(2, 100_000)
    (
        equity, pos, trd_val, fee, num_trades, max_abs_pos,
        submits, cancels, cap_long_pct, cap_short_pct,
        mean_b_dist, mean_a_dist, cost_lock_pct, valve_unlock_pct,
        shield_active_pct, stat_ready_pct, shield_triggers, shield_cancels, rank_hist,
    ) = run_wide_quote_shield_hbt(
        audit,mode,
        hbt, tick_size=tick_size, order_qty=order_qty,
        base_bp=base_bp, skew_bp=skew_bp, floor_bp=floor_bp,
        max_units=max_units, reprice_ticks=reprice_ticks,
        recorder=recorder.recorder, ref_tick_size=r_tick,
        basis_tau_s=basis_tau_s, min_profit_bp=min_profit_bp,
        lock_decay_start_s=lock_decay_start_s, lock_max_hold_s=lock_max_hold_s,
        lock_mae_bp=lock_mae_bp, anchor_mode=anchor_mode, shield_on=shield_on,
        z_thresh=z_thresh, refresh_z=refresh_z, stale_ms=stale_ms, warmup_s=warmup_s,
        timer_only_reconcile=timer_only_reconcile,
    )
    hbt.close()
    assert num_trades==int(audit[-1,3]),(num_trades,audit[-1,3])
    return [equity,pos,trd_val,fee,num_trades,shield_triggers,shield_cancels]

# Original order sizes, reference ticks and reprice bands from runs 31 and 34.
PARAMS = {"1000PEPEUSDC": [1e-07, 1e-07, 1.0, 2883.0, 2], "WLFIUSDC": [1e-05, 1e-05, 1.0, 1314.0, 1], "ETHFIUSDC": [0.0001, 0.0001, 0.1, 25.8, 1], "CRVUSDC": [0.0001, 0.0001, 0.1, 76.0, 1], "BIOUSDC": [1e-05, 1e-05, 1.0, 851.0, 1], "TRXUSDC": [1e-05, 1e-05, 1.0, 38.0, 1]}
# Distance, pause enabled, threshold, mode (0 original, positive = 1 + min gap in bp).
ARMS = {
    "C0": (16, False, 1.645, 0), "C3": (10, False, 1.645, 0),
    "C4": (10, True, 1.645, 0),
    "P1": (10, True, 1.645, 1), "P3": (10, True, 3., 1), "P5": (10, True, 1.645, 6),
    "Q1": (16, True, 1.645, 1), "Q3": (16, True, 3., 1), "Q8": (16, True, 1.645, 9),
}
COLS = ("ex ack side price qty submit entry_z entry_bp zpeak bp_at_zpeak bppeak "
        "src165 src165_bp lead_ms src300 srcchg last_z last_bp lagms mid1 mid10 "
        "mid60 oid half_gate peak_lead_ms").split()

def audit_one(job):
    sym, arm, f0, f1 = job
    tick, rtick, lot, qty, rp = PARAMS[sym]
    bp, shield, z, mode = ARMS[arm]
    audit = np.full((40000, len(COLS)), np.nan)
    r = run_one_shield(audit, mode, f0, f1, tick, lot, qty, float(bp), 0.5,
                       float(bp), 8., reprice_ticks=rp, ref_tick_size=rtick,
                       timer_only_reconcile=True, shield_on=shield, z_thresh=z)
    n = int(r[4])
    a = audit[:n]
    assert abs(np.sum(a[:,3]*a[:,4])-r[2]) < 1e-5
    assert abs(np.sum(a[:,2]*a[:,4]*(audit[-1,2]-a[:,3]))-r[0]) < 1e-5
    return dict(symbol=sym, arm=arm, stats=r, meta=audit[-1,:4].tolist(),
                fills=np.where(np.isfinite(a),a,None).tolist())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--ref-symbol", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hours", type=int, default=134)
    ap.add_argument("--arms", default=",".join(ARMS))
    args=ap.parse_args()
    jobs=[]
    for sym in args.symbol.split(","):
        ref=sym[:-4]+"USDT"
        def files(t):
            return sorted(str(p) for p in args.npz_dir.rglob("*.npz") if t.lower() in p.name.lower())
        f0,f1=files(sym),files(ref)
        if len(f0)!=args.hours or len(f1)!=args.hours:
            raise ValueError((sym,len(f0),len(f1),args.hours))
        for arm in args.arms.split(","):
            if sym in ("WLFIUSDC","CRVUSDC") and arm not in ("C0","C3","C4"):
                continue
            jobs.append((sym,arm,f0,f1))
    report=dict(columns=COLS, stats_columns="equity position turnover fee n triggers cancels".split(),
                meta_columns="t0_ms ns_remainder end_mid n".split(), arms=ARMS, hours=args.hours, runs=[])
    with ProcessPoolExecutor(args.workers,mp_context=get_context("spawn")) as pool:
        futs=[pool.submit(audit_one,job) for job in jobs]
        for f in as_completed(futs):
            r=f.result()
            print(r["symbol"],r["arm"],r["stats"],flush=True)
            report["runs"].append(r)
            args.out_json.write_text(json.dumps(report,allow_nan=False,separators=(",",":")))
if __name__=="__main__":
    main()
