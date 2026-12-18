#!/usr/bin/env python3
"""Objective GLFT Intensity-Fitting Diagnostic: Empirical log(lambda(d)) vs Fitted A*exp(-k*d).

Answers one sharp statistical question without judging by PnL:
  Is `fit_side_intensity` (WLS with w_j = c_j on 10m windows) actually skewed relative to the
  true empirical arrival rate lambda_emp(d), OR is lambda_emp(d) genuinely steep & linear in log-space?

For each symbol (reusing the exact USDT-anchored fair price and 100ms max-penetration buckets
from `09_asymmetric_glft_base/asymmetric_glft.py`), computes:
  1. Full-sample empirical arrival curve lambda_emp(d) on 0.5bp grid (0.5..35bp) for Bid & Ask;
  2. Full-sample fits:
       - WLS (w = c_j, exact current code weighting)
       - OLS (w = 1, equal weight across depth bins)
       - Piecewise local slopes in [1..5bp], [5..12bp], [12..24bp] (detects convexity / heavy tail)
  3. Rolling 10-minute window fits (exact live `asymmetric_glft.py` cadence: 6000x100ms, refit 5s,
     min_count=10): mean/median of WLS k vs OLS k, max bin reaching c>=10, and sigma_bp;
  4. Goodness-of-fit prediction ratio lambda_hat(d) / lambda_emp(d) at d = 2, 5, 10, 16, 20 bp;
  5. Exact 60s virtual-fill Net Markout at d = 2, 4, 6, 8, 10, 12, 16, 20, 24 bp for context.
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
    from hftbacktest import BUY_EVENT, BacktestAsset, HashMapMarketDepthBacktest
    HAS_HBT = True
except ImportError:
    BUY_EVENT = 1 << 29
    HAS_HBT = False


GRID_BP_STEP = 0.5
N_BP_BINS = 70  # 0.5, 1.0, ..., 35.0 bp
MO_GRID_BP = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0], dtype=np.float64)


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


@njit(cache=False)
def _push_depth(ring, idx, filled, counts, depth_bin):
    n = ring.shape[0]
    d = max(0, min(depth_bin, counts.shape[0] - 1))
    if filled == n:
        old = ring[idx]
        for j in range(1, old + 1):
            counts[j] -= 1
    else:
        filled += 1
    ring[idx] = d
    for j in range(1, d + 1):
        counts[j] += 1
    return (idx + 1) % n, filled


@njit(cache=False)
def _fit_curve_bp(counts, n_steps, step_s, bin_step_bp, weighted, min_count=10, min_bins=3):
    """Fit lambda(d_bp) = A * exp(-k_bp * d_bp); returns (A, k_bp, max_d_bp, ok)."""
    if n_steps <= 0 or step_s <= 0.0:
        return 0.0, 0.0, 0.0, False
    sw = sx = sy = sxx = sxy = 0.0
    m = 0
    max_d = 0.0
    for j in range(1, counts.shape[0]):
        c = counts[j]
        if c < min_count:
            break
        p = min(float(c) / float(n_steps), 0.9999)
        x = float(j) * bin_step_bp
        y = math.log(-math.log(1.0 - p) / step_s)
        w = float(c) if weighted else 1.0
        sw += w; sx += w * x; sy += w * y; sxx += w * x * x; sxy += w * x * y
        m += 1
        max_d = x
    den = sw * sxx - sx * sx
    if m < min_bins or den <= 0.0:
        return 0.0, 0.0, max_d, False
    slope = (sw * sxy - sx * sy) / den
    k = -slope
    if not (k > 0.0 and math.isfinite(k)):
        return 0.0, 0.0, max_d, False
    a = math.exp((sy - slope * sx) / sw)
    if not (a > 0.0 and math.isfinite(a)):
        return 0.0, 0.0, max_d, False
    return a, k, max_d, True


@njit(cache=False)
def _collect_symbol_diag(
    hbt,
    tick_size,
    ref_tick_size,
    use_ref=True,
    basis_tau_s=120.0,
    step_ns=100_000_000,
    warmup_steps=600,
    window_steps=6000,
    refit_every=50,
):
    step_s = step_ns * 1e-9
    alpha_ema = 1.0 - math.exp(-step_s / basis_tau_s) if (use_ref and basis_tau_s > 0.0) else 0.0
    ema_basis = np.nan
    prev_fair = np.nan

    # Full-sample cumulative counts on 0.5bp grid (index 1..N_BP_BINS => 0.5..35.0 bp)
    full_bid_cnt = np.zeros(N_BP_BINS + 1, np.int64)
    full_ask_cnt = np.zeros(N_BP_BINS + 1, np.int64)
    full_steps = 0

    # Rolling 10-min ring buffers (exact live asymmetric_glft.py behavior on same 0.5bp grid)
    bid_ring = np.zeros(window_steps, np.int32)
    ask_ring = np.zeros(window_steps, np.int32)
    win_bid_cnt = np.zeros(N_BP_BINS + 1, np.int64)
    win_ask_cnt = np.zeros(N_BP_BINS + 1, np.int64)
    b_i = b_n = a_i = a_n = 0

    # Rolling 10-min sigma (in bp / sqrt(s))
    dx_ring = np.zeros(window_steps, np.float64)
    dx_i = dx_n = 0
    dx_s1 = dx_s2 = 0.0

    # Store rolling 10m fit telemetry (up to 120k refits)
    CAP = 120_000
    roll_kb_wls = np.zeros(CAP, np.float64)
    roll_ka_wls = np.zeros(CAP, np.float64)
    roll_ab_wls = np.zeros(CAP, np.float64)
    roll_aa_wls = np.zeros(CAP, np.float64)
    roll_kb_ols = np.zeros(CAP, np.float64)
    roll_ka_ols = np.zeros(CAP, np.float64)
    roll_maxd_b = np.zeros(CAP, np.float64)
    roll_maxd_a = np.zeros(CAP, np.float64)
    roll_sig_bp = np.zeros(CAP, np.float64)
    n_roll = 0

    # 60s Virtual Maker Markout ring (exact 600 steps = 60s)
    K_MO = MO_GRID_BP.shape[0]
    HORIZ = 600
    Q_CAP = 500_000
    q_step = np.zeros((K_MO, Q_CAP), np.int64)
    q_side = np.zeros((K_MO, Q_CAP), np.int8)
    q_px = np.zeros((K_MO, Q_CAP), np.float64)
    q_head = np.zeros(K_MO, np.int64)
    q_tail = np.zeros(K_MO, np.int64)
    mo_n = np.zeros(K_MO, np.int64)
    mo_sum = np.zeros(K_MO, np.float64)
    mo_sum_b = np.zeros(K_MO, np.float64)
    mo_n_b = np.zeros(K_MO, np.int64)
    mo_sum_a = np.zeros(K_MO, np.float64)
    mo_n_a = np.zeros(K_MO, np.int64)
    v_bid = np.zeros(K_MO, np.float64)
    v_ask = np.zeros(K_MO, np.float64)
    v_have = False

    sum_spr_bp = 0.0
    n_spr = 0
    step = 0

    while hbt.elapse(step_ns) == 0:
        depth = hbt.depth(0)
        bb = depth.best_bid_tick
        ba = depth.best_ask_tick
        if bb <= 0 or ba <= bb or ba >= 1_000_000_000:
            hbt.clear_last_trades(0)
            continue

        mid_usdc = 0.5 * (bb + ba) * tick_size
        if use_ref:
            rdepth = hbt.depth(1)
            rbb = rdepth.best_bid_tick
            rba = rdepth.best_ask_tick
            if rbb <= 0 or rba <= rbb or rba >= 1_000_000_000:
                hbt.clear_last_trades(0)
                continue
            mid_ref = 0.5 * (rbb + rba) * ref_tick_size
            basis = mid_usdc - mid_ref
            if not math.isfinite(ema_basis):
                ema_basis = basis
            else:
                ema_basis = (1.0 - alpha_ema) * ema_basis + alpha_ema * basis
            fair = mid_ref + ema_basis
        else:
            fair = mid_usdc

        if fair <= 0.0 or not math.isfinite(fair):
            hbt.clear_last_trades(0)
            continue

        sell_pen_bp = 0.0
        buy_pen_bp = 0.0
        min_sell_px = 1e30
        max_buy_px = -1.0
        if math.isfinite(prev_fair):
            for tr in hbt.last_trades(0):
                px = tr.px
                if (tr.ev & BUY_EVENT) == BUY_EVENT:
                    pen = (px - prev_fair) / prev_fair * 1e4
                    if pen > buy_pen_bp:
                        buy_pen_bp = pen
                    if px > max_buy_px:
                        max_buy_px = px
                else:
                    pen = (prev_fair - px) / prev_fair * 1e4
                    if pen > sell_pen_bp:
                        sell_pen_bp = pen
                    if px < min_sell_px:
                        min_sell_px = px
        hbt.clear_last_trades(0)

        # Settle 60s virtual markouts
        for k in range(K_MO):
            hd = q_head[k]
            tl = q_tail[k]
            while hd < tl and (step - q_step[k, hd % Q_CAP]) >= HORIZ:
                slot = hd % Q_CAP
                s_k = q_side[k, slot]
                p_k = q_px[k, slot]
                mo_bp = float(s_k) * (fair - p_k) / p_k * 1e4
                mo_n[k] += 1
                mo_sum[k] += mo_bp
                if s_k > 0:
                    mo_n_b[k] += 1
                    mo_sum_b[k] += mo_bp
                else:
                    mo_n_a[k] += 1
                    mo_sum_a[k] += mo_bp
                hd += 1
            q_head[k] = hd

        # Check virtual fills against previous step quotes
        if v_have and step >= warmup_steps:
            for k in range(K_MO):
                if min_sell_px <= v_bid[k] and v_bid[k] > 0.0:
                    tl = q_tail[k]
                    if (tl - q_head[k]) < Q_CAP - 1:
                        slot = tl % Q_CAP
                        q_step[k, slot] = step
                        q_side[k, slot] = 1
                        q_px[k, slot] = v_bid[k]
                        q_tail[k] = tl + 1
                if max_buy_px >= v_ask[k] and v_ask[k] > 0.0:
                    tl = q_tail[k]
                    if (tl - q_head[k]) < Q_CAP - 1:
                        slot = tl % Q_CAP
                        q_step[k, slot] = step
                        q_side[k, slot] = -1
                        q_px[k, slot] = v_ask[k]
                        q_tail[k] = tl + 1

        # Refresh virtual quotes strictly clamped outside touch
        for k in range(K_MO):
            d_bp = MO_GRID_BP[k]
            vb_t = int(math.floor((fair * (1.0 - d_bp * 1e-4)) / tick_size))
            va_t = int(math.ceil((fair * (1.0 + d_bp * 1e-4)) / tick_size))
            if vb_t > bb:
                vb_t = bb
            if va_t < ba:
                va_t = ba
            v_bid[k] = vb_t * tick_size
            v_ask[k] = va_t * tick_size
        v_have = True

        # Update penetration counts & rolling sigma after warmup
        if math.isfinite(prev_fair):
            dx_bp = (fair - prev_fair) / prev_fair * 1e4
            if dx_n == window_steps:
                old = dx_ring[dx_i]
                dx_s1 -= old
                dx_s2 -= old * old
            else:
                dx_n += 1
            dx_ring[dx_i] = dx_bp
            dx_s1 += dx_bp
            dx_s2 += dx_bp * dx_bp
            dx_i = (dx_i + 1) % window_steps

            b_bin = int(math.floor(sell_pen_bp / GRID_BP_STEP))
            a_bin = int(math.floor(buy_pen_bp / GRID_BP_STEP))
            if b_bin > N_BP_BINS:
                b_bin = N_BP_BINS
            if a_bin > N_BP_BINS:
                a_bin = N_BP_BINS
            if b_bin < 0:
                b_bin = 0
            if a_bin < 0:
                a_bin = 0

            b_i, b_n = _push_depth(bid_ring, b_i, b_n, win_bid_cnt, b_bin)
            a_i, a_n = _push_depth(ask_ring, a_i, a_n, win_ask_cnt, a_bin)

            if step >= warmup_steps:
                full_steps += 1
                for j in range(1, b_bin + 1):
                    full_bid_cnt[j] += 1
                for j in range(1, a_bin + 1):
                    full_ask_cnt[j] += 1
                sum_spr_bp += (ba - bb) * tick_size / mid_usdc * 1e4
                n_spr += 1

            if step >= warmup_steps + window_steps and (step - warmup_steps - window_steps) % refit_every == 0:
                if n_roll < CAP:
                    ab_w, kb_w, mdb, okb_w = _fit_curve_bp(win_bid_cnt, b_n, step_s, GRID_BP_STEP, True, 10, 3)
                    aa_w, ka_w, mda, oka_w = _fit_curve_bp(win_ask_cnt, a_n, step_s, GRID_BP_STEP, True, 10, 3)
                    _, kb_o, _, okb_o = _fit_curve_bp(win_bid_cnt, b_n, step_s, GRID_BP_STEP, False, 10, 3)
                    _, ka_o, _, oka_o = _fit_curve_bp(win_ask_cnt, a_n, step_s, GRID_BP_STEP, False, 10, 3)
                    m_dx = dx_s1 / dx_n
                    v_dx = dx_s2 / dx_n - m_dx * m_dx
                    sig_bp = math.sqrt(v_dx / step_s) if v_dx > 0.0 else 0.0
                    roll_ab_wls[n_roll] = ab_w if okb_w else np.nan
                    roll_kb_wls[n_roll] = kb_w if okb_w else np.nan
                    roll_aa_wls[n_roll] = aa_w if oka_w else np.nan
                    roll_ka_wls[n_roll] = ka_w if oka_w else np.nan
                    roll_kb_ols[n_roll] = kb_o if okb_o else np.nan
                    roll_ka_ols[n_roll] = ka_o if oka_o else np.nan
                    roll_maxd_b[n_roll] = mdb
                    roll_maxd_a[n_roll] = mda
                    roll_sig_bp[n_roll] = sig_bp
                    n_roll += 1

        prev_fair = fair
        step += 1

    mean_spr_bp = sum_spr_bp / n_spr if n_spr > 0 else 0.0
    return (
        full_steps, full_bid_cnt, full_ask_cnt, mean_spr_bp,
        n_roll,
        roll_ab_wls[:n_roll], roll_kb_wls[:n_roll],
        roll_aa_wls[:n_roll], roll_ka_wls[:n_roll],
        roll_kb_ols[:n_roll], roll_ka_ols[:n_roll],
        roll_maxd_b[:n_roll], roll_maxd_a[:n_roll],
        roll_sig_bp[:n_roll],
        mo_n, mo_sum, mo_n_b, mo_sum_b, mo_n_a, mo_sum_a,
    )


def fit_range_ols(d_bp: np.ndarray, lam: np.ndarray, cnt: np.ndarray, d_lo: float, d_hi: float, weighted: bool, min_cnt: int = 10):
    mask = (d_bp >= d_lo - 1e-9) & (d_bp <= d_hi + 1e-9) & (cnt >= min_cnt) & (lam > 0.0)
    if np.sum(mask) < 3:
        return None
    x = d_bp[mask]
    y = np.log(lam[mask])
    w = cnt[mask].astype(np.float64) if weighted else np.ones_like(x)
    sw = np.sum(w)
    sx = np.sum(w * x)
    sy = np.sum(w * y)
    sxx = np.sum(w * x * x)
    sxy = np.sum(w * x * y)
    den = sw * sxx - sx * sx
    if den <= 0.0:
        return None
    slope = (sw * sxy - sx * sy) / den
    k = float(-slope)
    if k <= 0.0 or not math.isfinite(k):
        return None
    a = float(math.exp((sy - slope * sx) / sw))
    # R^2 on log(lambda)
    y_hat = math.log(a) - k * x
    ss_res = float(np.sum(w * (y - y_hat) ** 2))
    y_bar = sy / sw
    ss_tot = float(np.sum(w * (y - y_bar) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "A": round(a, 6),
        "k_bp": round(k, 5),
        "inv_k_bp": round(1.0 / k, 3),
        "r2_log": round(r2, 4),
        "n_bins": int(np.sum(mask)),
        "d_min": float(x[0]),
        "d_max": float(x[-1]),
    }


def analyze_side(counts: np.ndarray, full_steps: int, step_s: float = 0.1) -> dict:
    d_bp = np.arange(1, N_BP_BINS + 1, dtype=np.float64) * GRID_BP_STEP
    cnt = counts[1:].astype(np.int64)
    p = np.minimum(cnt.astype(np.float64) / max(1.0, float(full_steps)), 0.9999)
    lam = np.where(cnt > 0, -np.log(1.0 - p) / step_s, 0.0)

    wls_all = fit_range_ols(d_bp, lam, cnt, 0.5, 35.0, weighted=True, min_cnt=10)
    ols_all = fit_range_ols(d_bp, lam, cnt, 0.5, 35.0, weighted=False, min_cnt=10)
    near = fit_range_ols(d_bp, lam, cnt, 1.0, 5.0, weighted=False, min_cnt=10)
    mid = fit_range_ols(d_bp, lam, cnt, 5.0, 12.0, weighted=False, min_cnt=10)
    deep = fit_range_ols(d_bp, lam, cnt, 12.0, 24.0, weighted=False, min_cnt=10)
    tail = fit_range_ols(d_bp, lam, cnt, 6.0, 25.0, weighted=False, min_cnt=10)

    # Goodness-of-fit ratios at key depths: lambda_hat / lambda_emp
    probe_ds = [2.0, 5.0, 10.0, 16.0, 20.0]
    gof = {}
    for pd in probe_ds:
        idx = int(round(pd / GRID_BP_STEP)) - 1
        emp = float(lam[idx]) if idx < len(lam) else 0.0
        c_val = int(cnt[idx]) if idx < len(cnt) else 0
        row = {"count": c_val, "lam_emp": round(emp, 7), "hits_per_day": round(c_val / (full_steps * step_s / 86400.0), 1)}
        if wls_all and emp > 0:
            pred_wls = wls_all["A"] * math.exp(-wls_all["k_bp"] * pd)
            row["lam_wls"] = round(pred_wls, 7)
            row["wls_over_emp"] = round(pred_wls / emp, 5)
        if ols_all and emp > 0:
            pred_ols = ols_all["A"] * math.exp(-ols_all["k_bp"] * pd)
            row["lam_ols"] = round(pred_ols, 7)
            row["ols_over_emp"] = round(pred_ols / emp, 5)
        gof[f"{int(pd)}bp"] = row

    return {
        "d_bp": [round(float(x), 2) for x in d_bp],
        "counts": [int(x) for x in cnt],
        "lam_emp": [round(float(x), 8) for x in lam],
        "fits": {
            "wls_all": wls_all,
            "ols_all": ols_all,
            "near_1_5bp": near,
            "mid_5_12bp": mid,
            "deep_12_24bp": deep,
            "tail_6_25bp": tail,
        },
        "gof": gof,
    }


def _finite_stats(arr: np.ndarray) -> dict:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": int(len(v)),
        "mean": round(float(np.mean(v)), 4),
        "p50": round(float(np.median(v)), 4),
        "p10": round(float(np.percentile(v, 10)), 4),
        "p90": round(float(np.percentile(v, 90)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="GLFT Empirical vs Fitted lambda(d) Diagnostic")
    ap.add_argument("--npz-dir", type=Path, default=None)
    ap.add_argument("--symbol", default="1000PEPEUSDC,ETHFIUSDC,CRVUSDC,TRXUSDC,WLFIUSDC,BIOUSDC")
    ap.add_argument("--ref-symbol", default="")
    ap.add_argument("--basis-tau", type=float, default=120.0)
    ap.add_argument("--out-json", type=Path, default=Path("report.json"))
    args = ap.parse_args()

    if args.npz_dir is None:
        print(f"DIAG_GLFT_INTENSITY OK | HAS_HBT={HAS_HBT}")
        return

    sym_list = [s.strip().upper() for s in args.symbol.split(",") if s.strip()]
    ref_list = [s.strip().upper() for s in args.ref_symbol.split(",") if s.strip()] if args.ref_symbol.strip() else []

    results = []
    for idx, sym_u in enumerate(sym_list):
        t0 = time.time()
        ref_u = ref_list[idx] if idx < len(ref_list) else (sym_u[:-4] + "USDT" if sym_u.endswith("USDC") else "")
        f0 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_u.lower() in p.name.lower())
        f1 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_u.lower() in p.name.lower()) if ref_u else None
        if not f0:
            print(f"[SKIP] No .npz for {sym_u}", flush=True)
            continue
        t_sz = infer_tick_size(f0[0], 1e-4)
        ref_t_sz = infer_tick_size(f1[0], t_sz) if f1 else t_sz
        arr0 = np.load(f0[0])["data"]
        valid_px = arr0["px"][arr0["px"] > 0.0]
        first_px = float(valid_px[0]) if len(valid_px) > 0 else 1.0
        tick_bp = 1e4 * t_sz / first_px

        a0 = (
            BacktestAsset().data(f0).linear_asset(1.0)
            .constant_order_latency(1_000_000, 1_000_000)
            .risk_adverse_queue_model().no_partial_fill_exchange()
            .trading_value_fee_model(0.0, 0.0005)
            .tick_size(t_sz).lot_size(1.0)
            .last_trades_capacity(10_000)
        )
        assets = [a0]
        use_ref = bool(f1)
        if use_ref:
            a1 = (
                BacktestAsset().data(f1).linear_asset(1.0)
                .constant_order_latency(1_000_000, 1_000_000)
                .risk_adverse_queue_model().no_partial_fill_exchange()
                .trading_value_fee_model(0.0, 0.0005)
                .tick_size(ref_t_sz).lot_size(1.0)
            )
            assets.append(a1)

        hbt = HashMapMarketDepthBacktest(assets)
        (
            full_steps, full_bid_cnt, full_ask_cnt, mean_spr_bp,
            n_roll,
            r_ab_w, r_kb_w, r_aa_w, r_ka_w, r_kb_o, r_ka_o, r_mdb, r_mda, r_sig,
            mo_n, mo_sum, mo_nb, mo_sb, mo_na, mo_sa,
        ) = _collect_symbol_diag(
            hbt, tick_size=t_sz, ref_tick_size=ref_t_sz,
            use_ref=use_ref, basis_tau_s=args.basis_tau,
        )
        hbt.close()

        bid_res = analyze_side(full_bid_cnt, full_steps)
        ask_res = analyze_side(full_ask_cnt, full_steps)

        # Rolling 10m summary (including 1/k in bp)
        inv_kb_w = np.where(np.isfinite(r_kb_w) & (r_kb_w > 0), 1.0 / r_kb_w, np.nan)
        inv_ka_w = np.where(np.isfinite(r_ka_w) & (r_ka_w > 0), 1.0 / r_ka_w, np.nan)
        inv_kb_o = np.where(np.isfinite(r_kb_o) & (r_kb_o > 0), 1.0 / r_kb_o, np.nan)
        inv_ka_o = np.where(np.isfinite(r_ka_o) & (r_ka_o > 0), 1.0 / r_ka_o, np.nan)

        markout_60s = {}
        for k_idx, d_bp in enumerate(MO_GRID_BP):
            n_k = int(mo_n[k_idx])
            nb_k = int(mo_nb[k_idx])
            na_k = int(mo_na[k_idx])
            markout_60s[f"{int(d_bp)}bp"] = {
                "n": n_k,
                "mean_bp": round(float(mo_sum[k_idx] / n_k), 3) if n_k > 0 else None,
                "bid_bp": round(float(mo_sb[k_idx] / nb_k), 3) if nb_k > 0 else None,
                "ask_bp": round(float(mo_sa[k_idx] / na_k), 3) if na_k > 0 else None,
            }

        elapsed = round(time.time() - t0, 1)
        row = {
            "symbol": sym_u,
            "ref_symbol": ref_u,
            "first_px": round(first_px, 7),
            "tick_size": t_sz,
            "ref_tick_size": ref_t_sz,
            "tick_bp": round(tick_bp, 3),
            "mean_spread_bp": round(float(mean_spr_bp), 3),
            "full_steps": int(full_steps),
            "hours": round(full_steps * 0.1 / 3600.0, 2),
            "bid": bid_res,
            "ask": ask_res,
            "rolling_10m": {
                "total_refits": int(n_roll),
                "A_b_wls": _finite_stats(r_ab_w),
                "k_b_wls": _finite_stats(r_kb_w),
                "inv_kb_wls_bp": _finite_stats(inv_kb_w),
                "A_a_wls": _finite_stats(r_aa_w),
                "k_a_wls": _finite_stats(r_ka_w),
                "inv_ka_wls_bp": _finite_stats(inv_ka_w),
                "k_b_ols": _finite_stats(r_kb_o),
                "inv_kb_ols_bp": _finite_stats(inv_kb_o),
                "k_a_ols": _finite_stats(r_ka_o),
                "inv_ka_ols_bp": _finite_stats(inv_ka_o),
                "max_d_b_bp": _finite_stats(r_mdb),
                "max_d_a_bp": _finite_stats(r_mda),
                "sigma_bp_per_sqrt_s": _finite_stats(r_sig),
            },
            "markout_60s": markout_60s,
            "elapsed_s": elapsed,
        }
        results.append(row)

        bw = bid_res["fits"]["wls_all"]
        bo = bid_res["fits"]["ols_all"]
        bn = bid_res["fits"]["near_1_5bp"]
        bd = bid_res["fits"]["deep_12_24bp"]
        gof16 = bid_res["gof"].get("16bp", {})
        print(
            f"[{sym_u}] 1t={tick_bp:.2f}bp spr={mean_spr_bp:.2f}bp | "
            f"BID 1/k: WLS={bw['inv_k_bp'] if bw else None}bp, OLS={bo['inv_k_bp'] if bo else None}bp, "
            f"near(1-5)={bn['inv_k_bp'] if bn else None}bp, deep(12-24)={bd['inv_k_bp'] if bd else None}bp | "
            f"@16bp: wls/emp={gof16.get('wls_over_emp')} ({gof16.get('hits_per_day')} hits/d) | "
            f"10m_roll_maxd_p50={row['rolling_10m']['max_d_b_bp'].get('p50')}bp | {elapsed}s",
            flush=True,
        )

    report = {"status": "complete", "mode": "diag_glft_intensity", "symbols": results}
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)


if __name__ == "__main__":
    main()
