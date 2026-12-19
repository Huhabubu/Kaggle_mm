#!/usr/bin/env python3
"""Real-Queue Fill Probability & Markout Diagnostic (hftbacktest==2.4.4).

Answers three concrete questions across all 6 cached USDC pairs (133h L2 data)
without modifying any strategy code:
  1. True queue-simulated fill probability P_fill(d, H) and post-fill Markout
     (100ms, 1s, 5s, 30s, 60s vs both USDT-fair and USDC-mid) at real tick offsets
     d in [-1 (inside spread), 0 (touch), 1, 2, 3, 5, ...] outward from best bid/ask,
     for both raw BBO anchor and USDT-fair-aligned anchor.
  2. Order lifetime / queue-priority impact across H in [100ms, 500ms, 1s, 5s, 10s]
     (quantifies the cost of 100ms cancel/re-submit vs resting in the queue).
  3. Queue discount ratio lambda_fill(d, H) / lambda_reach(d): directly compares
     real queued fill intensity against market penetration intensity, under both
     conservative (`risk_adverse_queue_model`) and probabilistic (`power_prob_queue_model(2.0)`)
     queue models.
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
        BUY, BUY_EVENT, GTX, LIMIT, SELL,
        BacktestAsset, HashMapMarketDepthBacktest,
    )
    HAS_HBT = True
except ImportError:
    BUY, BUY_EVENT, GTX, LIMIT, SELL = 1, 1 << 29, 3, 0, -1
    HAS_HBT = False


MO_HORIZONS_STEPS = np.array([1, 10, 50, 300, 600], dtype=np.int64)  # * 100ms
MO_HORIZONS_LABELS = ["100ms", "1s", "5s", "30s", "60s"]

LOT_SPECS = {
    "1000PEPEUSDC": 1.0, "ETHFIUSDC": 0.1, "CRVUSDC": 0.1,
    "TRXUSDC": 1.0, "WLFIUSDC": 1.0, "BIOUSDC": 1.0,
    "HYPEUSDC": 0.01, "SOLUSDC": 0.01, "SUIUSDC": 0.1,
    "DOGEUSDC": 1.0, "LINKUSDC": 0.01, "AVAXUSDC": 0.01,
    "XRPUSDC": 0.1, "ADAUSDC": 1.0,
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


def round_qty(notional: float, px: float, lot: float) -> float:
    raw = notional / max(px, 1e-12)
    q = math.floor(raw / lot + 1e-9) * lot
    return round(max(q, lot), 8)


def offsets_for_tick_bp(tick_bp: float) -> np.ndarray:
    if tick_bp < 1.0:
        return np.array([-1, 0, 1, 2, 3, 5, 10, 20, 40, 60], dtype=np.int64)
    if tick_bp < 4.0:
        return np.array([-1, 0, 1, 2, 3, 5, 10], dtype=np.int64)
    return np.array([-1, 0, 1, 2, 3, 5], dtype=np.int64)


@njit(cache=False)
def _run_queue_probe(
    hbt,
    tick_size,
    ref_tick_size,
    order_qty,
    use_ref,
    offsets,           # int64[n_d], ticks outward from touch (-1 = 1 tick inside spread)
    cfg_anchor,        # int32[n_cfg]: 0 = BBO touch, 1 = USDT-fair aligned touch
    cfg_h_steps,       # int64[n_cfg]: lifetime in 100ms steps
    cfg_period,        # int64[n_cfg]: wave period in 100ms steps (> h_steps + 2)
    measure_reach=True,
    basis_tau_s=120.0,
    step_ns=100_000_000,
    warmup_steps=600,
    max_steps=5_500_000,
    max_fills=4_000_000,
):
    """Single-pass real-queue probe across all (config, offset, side) slots."""
    step_s = step_ns * 1e-9
    alpha_ema = 1.0 - math.exp(-step_s / basis_tau_s) if (use_ref and basis_tau_s > 0.0) else 0.0
    ema_basis = np.nan

    n_d = offsets.shape[0]
    n_cfg = cfg_anchor.shape[0]
    n_slots = n_cfg * n_d * 2  # slot = (cfg * n_d + d_idx) * 2 + side_bit (0=BUY, 1=SELL)

    slot_oid = np.zeros(n_slots, np.uint64)
    slot_expire = np.zeros(n_slots, np.int64)
    slot_state = np.zeros(n_slots, np.int8)  # 0=idle, 1=live, 2=canceling
    slot_sub_fair = np.zeros(n_slots, np.float64)

    n_submitted = np.zeros(n_slots, np.int64)
    n_gtx_rej = np.zeros(n_slots, np.int64)
    n_canceled = np.zeros(n_slots, np.int64)
    n_filled = np.zeros(n_slots, np.int64)

    # Market penetration reach counts (aligned with offsets >= 0)
    reach_bid_cnt = np.zeros(n_d, np.int64)
    reach_ask_cnt = np.zeros(n_d, np.int64)
    reach_steps = 0

    mid_series = np.full(max_steps, np.nan, np.float64)
    fair_series = np.full(max_steps, np.nan, np.float64)

    fill_step = np.empty(max_fills, np.int32)
    fill_slot = np.empty(max_fills, np.int16)
    fill_side = np.empty(max_fills, np.int8)
    fill_px = np.empty(max_fills, np.float64)
    fill_sub_fair = np.empty(max_fills, np.float64)
    n_f = 0

    prev_bb = -1
    prev_ba = -1
    step = 0
    seq = np.uint64(1)
    sum_spr_bp = 0.0
    n_spr = 0
    sum_bbo_qty_usdc = 0.0

    while hbt.elapse(step_ns) == 0:
        d0 = hbt.depth(0)
        bb = d0.best_bid_tick
        ba = d0.best_ask_tick
        book_ok = (bb > 0 and ba > bb and ba < 1_000_000_000)

        # 1. Compute current mid & USDT-fair before order bookkeeping
        mid_px = np.nan
        fair_px = np.nan
        if book_ok:
            mid_px = 0.5 * (bb + ba) * tick_size
            if use_ref:
                d1 = hbt.depth(1)
                rbb = d1.best_bid_tick
                rba = d1.best_ask_tick
                if rbb > 0 and rba > rbb and rba < 1_000_000_000:
                    mid_ref = 0.5 * (rbb + rba) * ref_tick_size
                    basis = mid_px - mid_ref
                    if not math.isfinite(ema_basis):
                        ema_basis = basis
                    else:
                        ema_basis = (1.0 - alpha_ema) * ema_basis + alpha_ema * basis
                    fair_px = mid_ref + ema_basis
                else:
                    book_ok = False
            else:
                fair_px = mid_px

        if step < max_steps:
            mid_series[step] = mid_px
            fair_series[step] = fair_px

        # 2. Measure market reach penetration from prev_bb / prev_ba on 100ms buckets
        if measure_reach:
            if prev_bb > 0 and prev_ba > prev_bb and step >= warmup_steps:
                max_sell_pen = -1e18
                max_buy_pen = -1e18
                for tr in hbt.last_trades(0):
                    px_t = tr.px / tick_size
                    if (tr.ev & BUY_EVENT) == BUY_EVENT:
                        pen = px_t - float(prev_ba)
                        if pen > max_buy_pen:
                            max_buy_pen = pen
                    else:
                        pen = float(prev_bb) - px_t
                        if pen > max_sell_pen:
                            max_sell_pen = pen
                reach_steps += 1
                for di in range(n_d):
                    d_off = offsets[di]
                    if d_off >= 0:
                        thr = float(d_off) - 1e-9
                        if max_sell_pen >= thr:
                            reach_bid_cnt[di] += 1
                        if max_buy_pen >= thr:
                            reach_ask_cnt[di] += 1
            hbt.clear_last_trades(0)
        else:
            hbt.clear_last_trades(0)

        # 3. Inspect all orders BEFORE clear_inactive_orders(0)
        vals = hbt.orders(0).values()
        while vals.has_next():
            o = vals.get()
            oid = o.order_id
            slot = int(oid & np.uint64(0x3FF))
            if slot < n_slots and slot_oid[slot] == oid:
                if o.leaves_qty < o.qty - 1e-12:
                    n_filled[slot] += 1
                    if n_f < max_fills:
                        fill_step[n_f] = step
                        fill_slot[n_f] = slot
                        fill_side[n_f] = 1 if o.side == BUY else -1
                        fill_px[n_f] = o.exec_price
                        fill_sub_fair[n_f] = slot_sub_fair[slot]
                        n_f += 1
                    slot_oid[slot] = np.uint64(0)
                    slot_state[slot] = 0
                elif not o.cancellable:
                    if slot_state[slot] == 1:
                        n_gtx_rej[slot] += 1
                    else:
                        n_canceled[slot] += 1
                    slot_oid[slot] = np.uint64(0)
                    slot_state[slot] = 0
                else:
                    if slot_state[slot] == 1 and step >= slot_expire[slot]:
                        hbt.cancel(0, oid, False)
                        slot_state[slot] = 2
            elif o.cancellable:
                hbt.cancel(0, oid, False)
        hbt.clear_inactive_orders(0)

        if not book_ok:
            step += 1
            continue

        if step >= warmup_steps:
            sum_spr_bp += (ba - bb) * tick_size / mid_px * 1e4
            bq = d0.bid_qty_at_tick(bb)
            aq = d0.ask_qty_at_tick(ba)
            sum_bbo_qty_usdc += 0.5 * (bq + aq) * mid_px
            n_spr += 1

        # 4. Launch periodic non-overlapping probe waves
        if step >= warmup_steps and step + 650 < max_steps:
            fair_t = fair_px / tick_size
            half_spr_t = 0.5 * (ba - bb)
            b_fair_anc = int(math.floor(fair_t - half_spr_t))
            if b_fair_anc > bb:
                b_fair_anc = bb
            a_fair_anc = int(math.ceil(fair_t + half_spr_t))
            if a_fair_anc < ba:
                a_fair_anc = ba

            rel = step - warmup_steps
            for ci in range(n_cfg):
                if rel % cfg_period[ci] != 0:
                    continue
                anc = cfg_anchor[ci]
                h_st = cfg_h_steps[ci]
                for di in range(n_d):
                    d_off = offsets[di]
                    if anc == 1 and d_off < 0:
                        continue
                    if d_off < 0 and (ba - bb) < 2:
                        continue

                    if anc == 0:
                        bid_t = bb - d_off
                        ask_t = ba + d_off
                    else:
                        bid_t = b_fair_anc - d_off
                        ask_t = a_fair_anc + d_off

                    # Bid probe
                    sb = (ci * n_d + di) * 2
                    if slot_oid[sb] == np.uint64(0) and bid_t > 0 and bid_t < ba:
                        oid = (seq << np.uint64(10)) | np.uint64(sb)
                        seq += np.uint64(1)
                        hbt.submit_buy_order(0, oid, bid_t * tick_size, order_qty, GTX, LIMIT, False)
                        slot_oid[sb] = oid
                        slot_expire[sb] = step + h_st
                        slot_state[sb] = 1
                        slot_sub_fair[sb] = fair_px
                        n_submitted[sb] += 1

                    # Ask probe
                    sa = sb + 1
                    if slot_oid[sa] == np.uint64(0) and ask_t > bb:
                        oid = (seq << np.uint64(10)) | np.uint64(sa)
                        seq += np.uint64(1)
                        hbt.submit_sell_order(0, oid, ask_t * tick_size, order_qty, GTX, LIMIT, False)
                        slot_oid[sa] = oid
                        slot_expire[sa] = step + h_st
                        slot_state[sa] = 1
                        slot_sub_fair[sa] = fair_px
                        n_submitted[sa] += 1

        prev_bb = bb
        prev_ba = ba
        step += 1

    mean_spr_bp = sum_spr_bp / n_spr if n_spr > 0 else 0.0
    mean_bbo_usdc = sum_bbo_qty_usdc / n_spr if n_spr > 0 else 0.0
    return (
        step, mean_spr_bp, mean_bbo_usdc,
        n_submitted, n_gtx_rej, n_canceled, n_filled,
        reach_steps, reach_bid_cnt, reach_ask_cnt,
        mid_series[:step], fair_series[:step],
        fill_step[:n_f], fill_slot[:n_f], fill_side[:n_f], fill_px[:n_f], fill_sub_fair[:n_f],
    )


def summarize_probe(
    offsets, cfg_specs,
    n_sub, n_rej, n_can, n_fil,
    reach_steps, reach_bid, reach_ask,
    mid_s, fair_s, f_step, f_slot, f_side, f_px, f_sub_fair,
    tick_bp: float,
):
    n_d = len(offsets)
    n_steps = len(mid_s)

    # Precompute markouts for every fill across all horizons in vectorized NumPy
    n_f = len(f_step)
    mo_fair = np.full((len(MO_HORIZONS_STEPS), n_f), np.nan, dtype=np.float64)
    mo_mid = np.full((len(MO_HORIZONS_STEPS), n_f), np.nan, dtype=np.float64)
    # Decomposition: entry_edge (at submit) + stale_drift (submit -> fill) = sc_fair (at fill)
    sc_fair = np.full(n_f, np.nan, dtype=np.float64)
    sc_mid = np.full(n_f, np.nan, dtype=np.float64)
    entry_edge = np.full(n_f, np.nan, dtype=np.float64)
    stale_drift = np.full(n_f, np.nan, dtype=np.float64)
    if n_f > 0:
        s_idx = f_step.astype(np.int64)
        valid0 = (s_idx >= 0) & (s_idx < n_steps) & (f_px > 0)
        if np.any(valid0):
            f_now = fair_s[s_idx[valid0]]
            sc_fair[valid0] = f_side[valid0] * (f_now - f_px[valid0]) / f_px[valid0] * 1e4
            sc_mid[valid0] = f_side[valid0] * (mid_s[s_idx[valid0]] - f_px[valid0]) / f_px[valid0] * 1e4
            entry_edge[valid0] = f_side[valid0] * (f_sub_fair[valid0] - f_px[valid0]) / f_px[valid0] * 1e4
            stale_drift[valid0] = f_side[valid0] * (f_now - f_sub_fair[valid0]) / f_px[valid0] * 1e4
        for hi, h_st in enumerate(MO_HORIZONS_STEPS):
            t_idx = s_idx + int(h_st)
            ok = (t_idx < n_steps) & (f_px > 0)
            if np.any(ok):
                mf = fair_s[t_idx[ok]]
                mm = mid_s[t_idx[ok]]
                mo_fair[hi, ok] = f_side[ok] * (mf - f_px[ok]) / f_px[ok] * 1e4
                mo_mid[hi, ok] = f_side[ok] * (mm - f_px[ok]) / f_px[ok] * 1e4

    # Market reach intensity per offset
    reach_table = {}
    if reach_steps > 0:
        for di, d_off in enumerate(offsets):
            if d_off < 0:
                continue
            cb = int(reach_bid[di])
            ca = int(reach_ask[di])
            pb = min(cb / reach_steps, 0.999999)
            pa = min(ca / reach_steps, 0.999999)
            lb = -math.log(1.0 - pb) / 0.1 if cb > 0 else 0.0
            la = -math.log(1.0 - pa) / 0.1 if ca > 0 else 0.0
            reach_table[str(int(d_off))] = {
                "d_ticks": int(d_off),
                "d_bp": round(float(d_off) * tick_bp, 3),
                "bid_hits": cb,
                "ask_hits": ca,
                "lam_reach_bid": round(lb, 6),
                "lam_reach_ask": round(la, 6),
                "lam_reach_avg": round(0.5 * (lb + la), 6),
            }

    out_cfgs = {}
    for ci, (cname, anchor_name, h_ms, period_ms) in enumerate(cfg_specs):
        h_s = h_ms / 1000.0
        rows = []
        for di, d_off in enumerate(offsets):
            if anchor_name == "usdt_fair" and d_off < 0:
                continue
            sb = (ci * n_d + di) * 2
            sa = sb + 1
            sub_b, sub_a = int(n_sub[sb]), int(n_sub[sa])
            rej_b, rej_a = int(n_rej[sb]), int(n_rej[sa])
            fil_b, fil_a = int(n_fil[sb]), int(n_fil[sa])
            sub_tot = sub_b + sub_a
            rej_tot = rej_b + rej_a
            fil_tot = fil_b + fil_a
            acc_tot = max(0, sub_tot - rej_tot)
            p_fill_all = fil_tot / sub_tot if sub_tot > 0 else 0.0
            p_fill_acc = fil_tot / acc_tot if acc_tot > 0 else 0.0
            lam_fill = -math.log(1.0 - min(p_fill_all, 0.999999)) / h_s if (sub_tot > 0 and fil_tot > 0) else 0.0
            lam_reach = reach_table.get(str(int(d_off)), {}).get("lam_reach_avg", None)
            q_ratio = (lam_fill / lam_reach) if (lam_reach is not None and lam_reach > 0) else None

            mask = (f_slot == sb) | (f_slot == sa)
            mo_f_dict = {}
            mo_m_dict = {}
            sc_f_mean = sc_m_mean = ee_mean = sd_mean = None
            if np.any(mask):
                for arr_in, name_tag in [(sc_fair, "scf"), (sc_mid, "scm"), (entry_edge, "ee"), (stale_drift, "sd")]:
                    v = arr_in[mask]
                    v = v[np.isfinite(v)]
                    val = round(float(np.mean(v)), 3) if len(v) > 0 else None
                    if name_tag == "scf":
                        sc_f_mean = val
                    elif name_tag == "scm":
                        sc_m_mean = val
                    elif name_tag == "ee":
                        ee_mean = val
                    else:
                        sd_mean = val
                for hi, h_lbl in enumerate(MO_HORIZONS_LABELS):
                    vf = mo_fair[hi, mask]
                    vf = vf[np.isfinite(vf)]
                    vm = mo_mid[hi, mask]
                    vm = vm[np.isfinite(vm)]
                    mo_f_dict[h_lbl] = round(float(np.mean(vf)), 3) if len(vf) > 0 else None
                    mo_m_dict[h_lbl] = round(float(np.mean(vm)), 3) if len(vm) > 0 else None
            else:
                for h_lbl in MO_HORIZONS_LABELS:
                    mo_f_dict[h_lbl] = None
                    mo_m_dict[h_lbl] = None

            mo30 = mo_f_dict.get("30s")
            ev_per_quote_bp = round(p_fill_all * mo30, 5) if mo30 is not None else None
            fills_per_day_2side = round(lam_fill * 86400.0 * 2.0, 2)
            ev_per_day_bp = round(fills_per_day_2side * mo30, 2) if mo30 is not None else None

            rows.append({
                "d_ticks": int(d_off),
                "d_bp": round(float(d_off) * tick_bp, 3),
                "submitted": sub_tot,
                "gtx_rejected": rej_tot,
                "filled": fil_tot,
                "filled_bid": fil_b,
                "filled_ask": fil_a,
                "p_fill_pct": round(100.0 * p_fill_all, 4),
                "p_fill_acc_pct": round(100.0 * p_fill_acc, 4),
                "lam_fill": round(lam_fill, 6),
                "lam_reach": lam_reach,
                "queue_discount": round(q_ratio, 4) if q_ratio is not None else None,
                "fills_per_day_2side": fills_per_day_2side,
                "entry_edge_bp": ee_mean,
                "stale_drift_bp": sd_mean,
                "spread_cap_fair_bp": sc_f_mean,
                "spread_cap_mid_bp": sc_m_mean,
                "markout_fair_bp": mo_f_dict,
                "markout_mid_bp": mo_m_dict,
                "ev_per_quote_30s_bp": ev_per_quote_bp,
                "ev_per_day_30s_bp": ev_per_day_bp,
            })
        out_cfgs[cname] = {
            "anchor": anchor_name,
            "horizon_ms": h_ms,
            "period_ms": period_ms,
            "rows": rows,
        }
    return reach_table, out_cfgs


def _build_hbt(f0, f1, t_sz, l_sz, ref_t_sz, queue_model: str, latency_ns: int = 1_000_000):
    a0 = (
        BacktestAsset()
        .data(f0)
        .linear_asset(1.0)
        .constant_order_latency(latency_ns, latency_ns)
        .no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0005)
        .tick_size(t_sz)
        .lot_size(l_sz)
        .last_trades_capacity(10_000)
    )
    if queue_model == "risk_adverse":
        a0 = a0.risk_adverse_queue_model()
    elif queue_model == "power_prob_2":
        a0 = a0.power_prob_queue_model(2.0)
    else:
        raise ValueError(f"Unknown queue_model: {queue_model}")

    assets = [a0]
    if f1:
        a1 = (
            BacktestAsset()
            .data(f1)
            .linear_asset(1.0)
            .constant_order_latency(latency_ns, latency_ns)
            .risk_adverse_queue_model()
            .no_partial_fill_exchange()
            .trading_value_fee_model(0.0, 0.0005)
            .tick_size(ref_t_sz)
            .lot_size(1.0)
        )
        assets.append(a1)
    return HashMapMarketDepthBacktest(assets)


def main():
    ap = argparse.ArgumentParser(description="Real-queue fill probability & markout diagnostic")
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--symbol", type=str, required=True, help="Comma-separated USDC symbols")
    ap.add_argument("--ref-symbol", type=str, default="", help="Comma-separated USDT ref symbols")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--basis-tau", type=float, default=120.0)
    ap.add_argument("--notional", type=float, default=10.0)
    ap.add_argument("--latency-ms", type=float, default=1.0)
    # Unused standard workflow flags accepted gracefully
    ap.add_argument("--tick-size", type=float, default=0.001)
    ap.add_argument("--lot-size", type=float, default=0.01)
    ap.add_argument("--order-qty", type=float, default=0.25)
    ap.add_argument("--ref-tick-size", type=float, default=0.001)
    ap.add_argument("--resample", type=str, default="1m")
    args, _ = ap.parse_known_args()

    if not HAS_HBT:
        raise RuntimeError("hftbacktest>=2.4.4 is required")

    sym_list = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
    ref_list = [s.strip().upper() for s in args.ref_symbol.split(",") if s.strip()] if args.ref_symbol.strip() else []
    latency_ns = int(args.latency_ms * 1_000_000)

    # Configs for Replay 1 (risk_adverse): 5 BBO lifetimes + 2 USDT-fair lifetimes
    # (name, anchor_name, horizon_ms, period_ms)
    cfgs_ra = [
        ("bbo_100ms",       "bbo",       100,   10000),
        ("bbo_500ms",       "bbo",       500,   10000),
        ("bbo_1s",          "bbo",       1000,  10000),
        ("bbo_5s",          "bbo",       5000,  10000),
        ("bbo_10s",         "bbo",       10000, 20000),
        ("usdt_fair_1s",    "usdt_fair", 1000,  10000),
        ("usdt_fair_5s",    "usdt_fair", 5000,  10000),
    ]
    # Configs for Replay 2 (power_prob_2): 2 key BBO lifetimes for queue-model comparison
    cfgs_pp = [
        ("bbo_1s",          "bbo",       1000,  10000),
        ("bbo_5s",          "bbo",       5000,  10000),
    ]

    def _pack_cfgs(cfgs):
        anc = np.array([0 if c[1] == "bbo" else 1 for c in cfgs], dtype=np.int32)
        hs = np.array([c[2] // 100 for c in cfgs], dtype=np.int64)
        per = np.array([c[3] // 100 for c in cfgs], dtype=np.int64)
        return anc, hs, per

    ra_anc, ra_hs, ra_per = _pack_cfgs(cfgs_ra)
    pp_anc, pp_hs, pp_per = _pack_cfgs(cfgs_pp)

    results = []
    for idx, sym_u in enumerate(sym_list):
        t0 = time.time()
        ref_u = ref_list[idx] if idx < len(ref_list) else sym_u.replace("USDC", "USDT")
        f0 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_u.lower() in p.name.lower())
        f1 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_u.lower() in p.name.lower())
        if not f0:
            raise FileNotFoundError(f"No .npz for {sym_u} under {args.npz_dir}")

        t_sz = infer_tick_size(f0[0], 1e-4)
        ref_t_sz = infer_tick_size(f1[0], t_sz) if f1 else t_sz
        l_sz = LOT_SPECS.get(sym_u, 0.1)
        arr0 = np.load(f0[0])["data"]
        px0 = arr0["px"]
        first_px = float(px0[px0 > 0][0])
        tick_bp = t_sz / first_px * 1e4
        o_qty = round_qty(args.notional, first_px, l_sz)
        offsets = offsets_for_tick_bp(tick_bp)
        use_ref = bool(f1)

        # Replay 1: risk_adverse_queue_model
        hbt1 = _build_hbt(f0, f1, t_sz, l_sz, ref_t_sz, "risk_adverse", latency_ns)
        res1 = _run_queue_probe(
            hbt1, t_sz, ref_t_sz, o_qty, use_ref,
            offsets, ra_anc, ra_hs, ra_per,
            measure_reach=True, basis_tau_s=args.basis_tau,
        )
        hbt1.close()
        (
            steps1, mean_spr_bp, mean_bbo_usdc,
            sub1, rej1, can1, fil1,
            r_steps, r_bid, r_ask,
            mid_s1, fair_s1, fs1, fsl1, fsd1, fpx1, fsf1,
        ) = res1
        reach_tbl, ra_cfgs = summarize_probe(
            offsets, cfgs_ra, sub1, rej1, can1, fil1,
            r_steps, r_bid, r_ask, mid_s1, fair_s1, fs1, fsl1, fsd1, fpx1, fsf1, tick_bp,
        )

        # Replay 2: power_prob_queue_model(2.0)
        hbt2 = _build_hbt(f0, f1, t_sz, l_sz, ref_t_sz, "power_prob_2", latency_ns)
        res2 = _run_queue_probe(
            hbt2, t_sz, ref_t_sz, o_qty, use_ref,
            offsets, pp_anc, pp_hs, pp_per,
            measure_reach=False, basis_tau_s=args.basis_tau,
        )
        hbt2.close()
        (
            _steps2, _spr2, _bbo2,
            sub2, rej2, can2, fil2,
            _rs2, _rb2, _ra2,
            mid_s2, fair_s2, fs2, fsl2, fsd2, fpx2, fsf2,
        ) = res2
        _, pp_cfgs = summarize_probe(
            offsets, cfgs_pp, sub2, rej2, can2, fil2,
            0, np.zeros(len(offsets), np.int64), np.zeros(len(offsets), np.int64),
            mid_s2, fair_s2, fs2, fsl2, fsd2, fpx2, fsf2, tick_bp,
        )
        # Attach queue_discount to power_prob_2 using Replay 1's reach_tbl
        for cname, cobj in pp_cfgs.items():
            for row in cobj["rows"]:
                lr = reach_tbl.get(str(row["d_ticks"]), {}).get("lam_reach_avg", None)
                row["lam_reach"] = lr
                row["queue_discount"] = round(row["lam_fill"] / lr, 4) if (lr is not None and lr > 0) else None

        elapsed = round(time.time() - t0, 1)
        sym_row = {
            "symbol": sym_u,
            "ref_symbol": ref_u if use_ref else "",
            "first_px": round(first_px, 7),
            "tick_size": t_sz,
            "ref_tick_size": ref_t_sz,
            "tick_bp": round(tick_bp, 3),
            "order_qty": o_qty,
            "order_notional_usdc": round(o_qty * first_px, 2),
            "mean_spread_bp": round(float(mean_spr_bp), 3),
            "mean_bbo_depth_usdc": round(float(mean_bbo_usdc), 1),
            "hours": round(steps1 * 0.1 / 3600.0, 2),
            "offsets_ticks": [int(x) for x in offsets],
            "market_reach": reach_tbl,
            "risk_adverse": ra_cfgs,
            "power_prob_2": pp_cfgs,
            "elapsed_s": elapsed,
        }
        results.append(sym_row)

        # Compact console summary for bbo_5s
        b5 = ra_cfgs["bbo_5s"]["rows"]
        parts = []
        for rw in b5:
            if rw["d_ticks"] in (0, 1, 2, 5, 10, 40):
                m30 = rw["markout_fair_bp"]["30s"]
                m_str = f"{m30:+.1f}" if m30 is not None else "—"
                qd = f"{rw['queue_discount']:.2f}" if rw["queue_discount"] is not None else "—"
                parts.append(f"d={rw['d_ticks']}t:p={rw['p_fill_pct']:.2f}%,mo30={m_str}bp,q={qd}")
        print(
            f"[{sym_u}] 1t={tick_bp:.2f}bp spr={mean_spr_bp:.2f}bp bbo=${mean_bbo_usdc:.0f} | "
            + " | ".join(parts) + f" ({elapsed}s)",
            flush=True,
        )

    report = {
        "status": "complete",
        "mode": "diag_real_queue_fill",
        "latency_ms": args.latency_ms,
        "notional_usdc": args.notional,
        "symbols": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)


if __name__ == "__main__":
    main()
