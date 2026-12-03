#!/usr/bin/env python3
"""Multi-coin causal micro-price + L2 depth-shape & level-notional-volatility prediction study."""
import argparse, json, math, shutil, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit
from sklearn.ensemble import HistGradientBoostingRegressor

BASE_URL = "https://datasets.tardis.dev/v1/binance-futures"
STEP_US = 500_000          # 500ms grid (172,800 rows / 24h)
LAT_US = 1_000             # 1ms strict visibility buffer
DAY_US = 86_400_000_000
N_LEVELS = 25
HORIZONS = (("1s", 2), ("5s", 10), ("30s", 60), ("60s", 120), ("300s", 600))
VOL_HORIZONS = (("30s", 60), ("60s", 120))
WARMUP_STEPS = 1800        # 15 min
TRAIN_END_STEP = 86_400    # 12:00 UTC
TEST_START_STEP = 87_000   # 12:05 UTC (5 min embargo)
TEST_END_STEP = 172_200    # 23:55 UTC
N_PLACEBO = 20


def download_file(url: str, dst: Path, tries: int = 3) -> Path:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "kaggle-mm-lob-alpha/1.0"})
            with urllib.request.urlopen(req, timeout=180) as r, dst.open("wb") as f:
                shutil.copyfileobj(r, f, length=1024 * 1024)
            return dst
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))
    return dst


@njit(cache=False)
def sample_asof_chunk(ts, vals, grid_vis_ts, g_ptr, cur_row, has_cur, out_grid, valid_mask):
    n = len(ts)
    ng = len(grid_vis_ts)
    ncols = vals.shape[1]
    prev_t = -1
    for i in range(n):
        t = ts[i]
        if t < prev_t:
            continue
        prev_t = t
        while g_ptr < ng and grid_vis_ts[g_ptr] < t:
            if has_cur:
                for c in range(ncols):
                    out_grid[g_ptr, c] = cur_row[c]
                valid_mask[g_ptr] = 1
            g_ptr += 1
        for c in range(ncols):
            cur_row[c] = vals[i, c]
        has_cur = True
    return g_ptr, has_cur


@njit(cache=False)
def flush_asof_tail(grid_vis_ts, g_ptr, cur_row, has_cur, out_grid, valid_mask):
    ng = len(grid_vis_ts)
    ncols = len(cur_row)
    if has_cur:
        while g_ptr < ng:
            for c in range(ncols):
                out_grid[g_ptr, c] = cur_row[c]
            valid_mask[g_ptr] = 1
            g_ptr += 1


def load_book25_grid(gz_path: Path, grid_vis_ts: np.ndarray):
    cols = ["local_timestamp"]
    for i in range(N_LEVELS):
        cols.extend([f"asks[{i}].price", f"asks[{i}].amount"])
    for i in range(N_LEVELS):
        cols.extend([f"bids[{i}].price", f"bids[{i}].amount"])
    val_cols = cols[1:]
    ng = len(grid_vis_ts)
    ncols = len(val_cols)
    out = np.full((ng, ncols), np.nan, dtype=np.float64)
    valid = np.zeros(ng, dtype=np.int8)
    cur_row = np.full(ncols, np.nan, dtype=np.float64)
    g_ptr = 0
    has_cur = False
    total_rows = 0
    for chunk in pd.read_csv(gz_path, usecols=cols, chunksize=150_000):
        ts = chunk["local_timestamp"].to_numpy(dtype=np.int64, copy=False)
        vals = chunk[val_cols].to_numpy(dtype=np.float64, copy=False)
        total_rows += len(ts)
        g_ptr, has_cur = sample_asof_chunk(ts, vals, grid_vis_ts, g_ptr, cur_row, has_cur, out, valid)
    flush_asof_tail(grid_vis_ts, g_ptr, cur_row, has_cur, out, valid)
    return out, valid, total_rows


def load_trades_grid(gz_path: Path, grid_vis_ts: np.ndarray):
    ng = len(grid_vis_ts)
    buy_v = np.zeros(ng, dtype=np.float64)
    sell_v = np.zeros(ng, dtype=np.float64)
    t0 = grid_vis_ts[0]
    total_rows = 0
    for chunk in pd.read_csv(gz_path, usecols=["local_timestamp", "side", "price", "amount"], chunksize=300_000):
        ts = chunk["local_timestamp"].to_numpy(dtype=np.int64, copy=False)
        px = chunk["price"].to_numpy(dtype=np.float64, copy=False)
        amt = chunk["amount"].to_numpy(dtype=np.float64, copy=False)
        is_buy = (chunk["side"].to_numpy() == "buy")
        total_rows += len(ts)
        idx = (ts - t0 + STEP_US - 1) // STEP_US
        ok = (idx >= 0) & (idx < ng) & np.isfinite(px) & np.isfinite(amt) & (px > 0) & (amt > 0)
        idx = idx[ok]
        notional = px[ok] * amt[ok]
        bmask = is_buy[ok]
        np.add.at(buy_v, idx[bmask], notional[bmask])
        np.add.at(sell_v, idx[~bmask], notional[~bmask])
    return buy_v, sell_v, total_rows


@njit(cache=False)
def rolling_sum(x, win):
    n = len(x)
    out = np.zeros(n, dtype=np.float64)
    s = 0.0
    for i in range(n):
        s += x[i]
        if i >= win:
            s -= x[i - win]
        out[i] = s
    return out


@njit(cache=False)
def rolling_mean_std(x, win):
    n = len(x)
    mu = np.full(n, np.nan, dtype=np.float64)
    sd = np.full(n, np.nan, dtype=np.float64)
    s1 = 0.0; s2 = 0.0; cnt = 0
    for i in range(n):
        v = x[i]
        if math.isfinite(v):
            s1 += v; s2 += v * v; cnt += 1
        if i >= win:
            old = x[i - win]
            if math.isfinite(old):
                s1 -= old; s2 -= old * old; cnt -= 1
        if cnt >= 2:
            m = s1 / cnt
            var = s2 / cnt - m * m
            mu[i] = m
            sd[i] = math.sqrt(var) if var > 0.0 else 0.0
    return mu, sd


@njit(cache=False)
def extract_book_features(book_grid):
    n = book_grid.shape[0]
    mid = np.full(n, np.nan); spread_bp = np.full(n, np.nan)
    qi1 = np.full(n, np.nan); micro_dev_bp = np.full(n, np.nan)
    qi_l3 = np.full(n, np.nan); qi_l10 = np.full(n, np.nan)
    qi_l25 = np.full(n, np.nan); log_tot25 = np.full(n, np.nan)
    bid_slope = np.full(n, np.nan); ask_slope = np.full(n, np.nan)
    bid_curv = np.full(n, np.nan); ask_curv = np.full(n, np.nan)
    bid_com_bp = np.full(n, np.nan); ask_com_bp = np.full(n, np.nan)
    bid_wall_ratio = np.full(n, np.nan); ask_wall_ratio = np.full(n, np.nan)
    bid_wall_dist = np.full(n, np.nan); ask_wall_dist = np.full(n, np.nan)
    bid_vac = np.full(n, np.nan); ask_vac = np.full(n, np.nan)
    nb_in = np.full(n, np.nan); na_in = np.full(n, np.nan)
    nb_mid = np.full(n, np.nan); na_mid = np.full(n, np.nan)
    nb_deep = np.full(n, np.nan); na_deep = np.full(n, np.nan)

    p1 = np.empty(N_LEVELS); p2 = np.empty(N_LEVELS)
    p1_n2 = 0.0; p2_n2 = 0.0
    for l in range(N_LEVELS):
        u = -1.0 + 2.0 * (l + 0.5) / N_LEVELS
        p1[l] = u
        p2[l] = 0.5 * (3.0 * u * u - 1.0)
        p1_n2 += p1[l] * p1[l]
        p2_n2 += p2[l] * p2[l]
    b_not = np.empty(N_LEVELS); a_not = np.empty(N_LEVELS)

    for i in range(n):
        a0 = book_grid[i, 0]; aq0 = book_grid[i, 1]
        b0 = book_grid[i, 50]; bq0 = book_grid[i, 51]
        if not (math.isfinite(a0) and math.isfinite(b0) and a0 > b0 and b0 > 0.0 and aq0 > 0.0 and bq0 > 0.0):
            continue
        m = 0.5 * (a0 + b0)
        mid[i] = m
        spread_bp[i] = (a0 - b0) / m * 1e4
        denom1 = bq0 + aq0
        qi1[i] = (bq0 - aq0) / denom1
        micro_dev_bp[i] = ((a0 * bq0 + b0 * aq0) / denom1 - m) / m * 1e4

        sb_in = 0.0; sa_in = 0.0; sb_mid = 0.0; sa_mid = 0.0
        sb_deep = 0.0; sa_deep = 0.0; sb_l5 = 0.0; sa_l5 = 0.0
        sb_tot = 0.0; sa_tot = 0.0; b_com_num = 0.0; a_com_num = 0.0
        b_max = 0.0; b_max_d = 0.0; a_max = 0.0; a_max_d = 0.0

        for l in range(N_LEVELS):
            ap = book_grid[i, 2 * l]; aq = book_grid[i, 2 * l + 1]
            bp = book_grid[i, 50 + 2 * l]; bq = book_grid[i, 50 + 2 * l + 1]
            an = ap * aq if (math.isfinite(ap) and math.isfinite(aq) and ap > 0.0 and aq > 0.0) else 0.0
            bn = bp * bq if (math.isfinite(bp) and math.isfinite(bq) and bp > 0.0 and bq > 0.0) else 0.0
            a_not[l] = an; b_not[l] = bn
            sa_tot += an; sb_tot += bn
            ad = (ap - m) / m * 1e4 if an > 0.0 else 0.0
            bd = (m - bp) / m * 1e4 if bn > 0.0 else 0.0
            a_com_num += an * ad; b_com_num += bn * bd
            if an > a_max: a_max = an; a_max_d = ad
            if bn > b_max: b_max = bn; b_max_d = bd
            if l < 3: sb_in += bn; sa_in += an
            elif l < 10: sb_mid += bn; sa_mid += an
            else: sb_deep += bn; sa_deep += an
            if l < 5: sb_l5 += bn; sa_l5 += an

        nb_in[i] = sb_in; na_in[i] = sa_in
        nb_mid[i] = sb_mid; na_mid[i] = sa_mid
        nb_deep[i] = sb_deep; na_deep[i] = sa_deep
        if sb_in + sa_in > 0.0: qi_l3[i] = (sb_in - sa_in) / (sb_in + sa_in)
        sb10 = sb_in + sb_mid; sa10 = sa_in + sa_mid
        if sb10 + sa10 > 0.0: qi_l10[i] = (sb10 - sa10) / (sb10 + sa10)
        if sb_tot + sa_tot > 0.0:
            qi_l25[i] = (sb_tot - sa_tot) / (sb_tot + sa_tot)
            log_tot25[i] = math.log1p(sb_tot + sa_tot)

        if sb_tot > 0.0 and sa_tot > 0.0:
            bid_com_bp[i] = b_com_num / sb_tot
            ask_com_bp[i] = a_com_num / sa_tot
            bid_wall_ratio[i] = b_max / (sb_tot / N_LEVELS)
            ask_wall_ratio[i] = a_max / (sa_tot / N_LEVELS)
            bid_wall_dist[i] = b_max_d
            ask_wall_dist[i] = a_max_d
            bid_vac[i] = math.log((sb_tot - sb_l5 + 1.0) / (sb_l5 + 1.0))
            ask_vac[i] = math.log((sa_tot - sa_l5 + 1.0) / (sa_l5 + 1.0))
            bs1 = 0.0; bs2 = 0.0; as1 = 0.0; as2 = 0.0
            for l in range(N_LEVELS):
                wb = b_not[l] / sb_tot; wa = a_not[l] / sa_tot
                bs1 += wb * p1[l]; bs2 += wb * p2[l]
                as1 += wa * p1[l]; as2 += wa * p2[l]
            bid_slope[i] = bs1 / p1_n2; bid_curv[i] = bs2 / p2_n2
            ask_slope[i] = as1 / p1_n2; ask_curv[i] = as2 / p2_n2

    return (
        mid, spread_bp, qi1, micro_dev_bp,
        qi_l3, qi_l10, qi_l25, log_tot25,
        bid_slope, ask_slope, bid_curv, ask_curv,
        bid_com_bp, ask_com_bp, bid_wall_ratio, ask_wall_ratio,
        bid_wall_dist, ask_wall_dist, bid_vac, ask_vac,
        nb_in, na_in, nb_mid, na_mid, nb_deep, na_deep,
    )


def build_side_features(prefix, book_grid, buy_v, sell_v):
    (
        mid, spread_bp, qi1, micro_dev_bp,
        qi_l3, qi_l10, qi_l25, log_tot25,
        bid_slope, ask_slope, bid_curv, ask_curv,
        bid_com_bp, ask_com_bp, bid_wall_ratio, ask_wall_ratio,
        bid_wall_dist, ask_wall_dist, bid_vac, ask_vac,
        nb_in, na_in, nb_mid, na_mid, nb_deep, na_deep,
    ) = extract_book_features(book_grid)
    n = len(mid)
    bbo = {}; l2 = {}

    def lag_ret_bp(steps):
        out = np.full(n, np.nan)
        p0 = mid[:-steps]; p1 = mid[steps:]
        ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        out[steps:][ok] = (p1[ok] - p0[ok]) / p0[ok] * 1e4
        return out

    bbo[f"{prefix}_qi1"] = qi1
    bbo[f"{prefix}_micro_dev_bp"] = micro_dev_bp
    bbo[f"{prefix}_spread_bp"] = spread_bp
    for lab, st in (("500ms", 1), ("1s", 2), ("5s", 10), ("30s", 60)):
        bbo[f"{prefix}_ret_{lab}"] = lag_ret_bp(st)
    for lab, st in (("1s", 2), ("5s", 10), ("30s", 60)):
        bs = rolling_sum(buy_v, st); ss = rolling_sum(sell_v, st); tot = bs + ss
        bbo[f"{prefix}_timb_{lab}"] = np.where(tot > 0.0, (bs - ss) / tot, 0.0)
        if lab == "5s":
            bbo[f"{prefix}_log_tvol_5s"] = np.log1p(tot)

    l2[f"{prefix}_qi_l3"] = qi_l3
    l2[f"{prefix}_qi_l10"] = qi_l10
    l2[f"{prefix}_qi_l25"] = qi_l25
    l2[f"{prefix}_log_tot25"] = log_tot25
    l2[f"{prefix}_diff_slope"] = bid_slope - ask_slope
    l2[f"{prefix}_sum_slope"] = bid_slope + ask_slope
    l2[f"{prefix}_diff_curv"] = bid_curv - ask_curv
    l2[f"{prefix}_sum_curv"] = bid_curv + ask_curv
    l2[f"{prefix}_diff_com_bp"] = ask_com_bp - bid_com_bp
    l2[f"{prefix}_diff_wall_ratio"] = bid_wall_ratio - ask_wall_ratio
    l2[f"{prefix}_diff_wall_dist"] = ask_wall_dist - bid_wall_dist
    l2[f"{prefix}_diff_vac"] = bid_vac - ask_vac
    l2[f"{prefix}_sum_vac"] = bid_vac + ask_vac

    eps = 1e-6
    mu_bi5, sd_bi5 = rolling_mean_std(nb_in, 10)
    mu_ai5, sd_ai5 = rolling_mean_std(na_in, 10)
    cv_bi5 = sd_bi5 / (mu_bi5 + eps); cv_ai5 = sd_ai5 / (mu_ai5 + eps)
    mu_bi30, sd_bi30 = rolling_mean_std(nb_in, 60)
    mu_ai30, sd_ai30 = rolling_mean_std(na_in, 60)
    cv_bi30 = sd_bi30 / (mu_bi30 + eps); cv_ai30 = sd_ai30 / (mu_ai30 + eps)
    mu_bm30, sd_bm30 = rolling_mean_std(nb_mid, 60)
    mu_am30, sd_am30 = rolling_mean_std(na_mid, 60)
    cv_bm30 = sd_bm30 / (mu_bm30 + eps); cv_am30 = sd_am30 / (mu_am30 + eps)
    mu_bd30, sd_bd30 = rolling_mean_std(nb_deep, 60)
    mu_ad30, sd_ad30 = rolling_mean_std(na_deep, 60)
    cv_bd30 = sd_bd30 / (mu_bd30 + eps); cv_ad30 = sd_ad30 / (mu_ad30 + eps)

    l2[f"{prefix}_cv_in_diff_5s"] = cv_ai5 - cv_bi5
    l2[f"{prefix}_cv_in_sum_5s"] = cv_bi5 + cv_ai5
    l2[f"{prefix}_cv_mid_diff_30s"] = cv_am30 - cv_bm30
    l2[f"{prefix}_cv_mid_sum_30s"] = cv_bm30 + cv_am30
    l2[f"{prefix}_cv_deep_diff_30s"] = cv_ad30 - cv_bd30
    l2[f"{prefix}_cv_deep_sum_30s"] = cv_bd30 + cv_ad30

    wb_stab = nb_in / (1.0 + np.clip(cv_bi30, 0.0, 10.0)) + nb_mid / (1.0 + np.clip(cv_bm30, 0.0, 10.0))
    wa_stab = na_in / (1.0 + np.clip(cv_ai30, 0.0, 10.0)) + na_mid / (1.0 + np.clip(cv_am30, 0.0, 10.0))
    l2[f"{prefix}_stab_qi_l10"] = np.where((wb_stab + wa_stab) > 0.0, (wb_stab - wa_stab) / (wb_stab + wa_stab), 0.0)

    nb10 = nb_in + nb_mid; na10 = na_in + na_mid
    chg_b = np.full(n, np.nan); chg_a = np.full(n, np.nan)
    chg_b[10:] = np.log((nb10[10:] + 1.0) / (nb10[:-10] + 1.0))
    chg_a[10:] = np.log((na10[10:] + 1.0) / (na10[:-10] + 1.0))
    l2[f"{prefix}_liq_chg_diff_5s"] = chg_b - chg_a
    l2[f"{prefix}_liq_chg_sum_5s"] = chg_b + chg_a
    return mid, spread_bp, bbo, l2


def fit_ridge(X_tr, y_tr, X_te, lam=200.0, clip_x=8.0):
    mu = np.nanmean(X_tr, axis=0)
    sd = np.nanstd(X_tr, axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z_tr = np.clip(np.where(np.isfinite(X_tr), (X_tr - mu) / sd, 0.0), -clip_x, clip_x)
    Z_te = np.clip(np.where(np.isfinite(X_te), (X_te - mu) / sd, 0.0), -clip_x, clip_x)
    lo, hi = np.quantile(y_tr, [0.002, 0.998])
    y_fit = np.clip(y_tr, lo, hi)
    ym = float(np.mean(y_fit))
    yc = y_fit - ym
    w = np.linalg.solve(Z_tr.T @ Z_tr + lam * np.eye(Z_tr.shape[1]), Z_tr.T @ yc)
    return Z_tr @ w + ym, Z_te @ w + ym, w


def fit_gbm(X_tr, y_tr, X_te, seed=42):
    step = max(1, len(X_tr) // 40_000)
    Xs = X_tr[::step]; ys = y_tr[::step]
    lo, hi = np.quantile(ys, [0.002, 0.998])
    ys = np.clip(ys, lo, hi)
    m = HistGradientBoostingRegressor(
        max_depth=4, max_iter=150, learning_rate=0.05,
        min_samples_leaf=80, l2_regularization=5.0, early_stopping=False, random_state=seed,
    )
    m.fit(Xs, ys)
    return m.predict(X_tr), m.predict(X_te)


def eval_signed(pred_tr, pred_te, y_te):
    ok = np.isfinite(pred_te) & np.isfinite(y_te)
    p = pred_te[ok]; y = y_te[ok]; n = len(y)
    if n < 100:
        return {"n": n}
    sse = float(np.sum((y - p) ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2_pct = (1.0 - sse / sst) * 100.0 if sst > 1e-12 else 0.0
    ic = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 1e-12 and np.std(y) > 1e-12) else 0.0
    moved = np.abs(y) > 1e-9
    dir_acc = float(np.mean(np.sign(p[moved]) == np.sign(y[moved]))) if np.any(moved) else 0.5
    out = {
        "n": n, "r2_pct": round(r2_pct, 3), "ic": round(ic, 4),
        "moved_frac": round(float(np.mean(moved)), 4),
        "target_std_bp": round(float(np.std(y)), 3),
        "dir_acc_moved": round(dir_acc, 4),
    }
    ap_tr = np.abs(pred_tr[np.isfinite(pred_tr)])
    for label, q in (("top5", 0.95), ("top1", 0.99)):
        thr = float(np.quantile(ap_tr, q)) if len(ap_tr) > 100 else 0.0
        sel = np.abs(p) >= thr
        if np.sum(sel) >= 20:
            smove = np.sign(p[sel]) * y[sel]
            sm_m = np.abs(y[sel]) > 1e-9
            hit = float(np.mean(smove[sm_m] > 0.0)) if np.any(sm_m) else 0.5
            out[label] = {
                "n": int(np.sum(sel)), "frac": round(float(np.mean(sel)), 4),
                "hit_moved": round(hit, 4), "mean_bp": round(float(np.mean(smove)), 4),
                "med_bp": round(float(np.median(smove)), 4),
            }
        else:
            out[label] = {"n": int(np.sum(sel)), "mean_bp": 0.0, "hit_moved": 0.5}
    return out


def eval_vol(pred_tr, pred_te, abs_y_te):
    ok = np.isfinite(pred_te) & np.isfinite(abs_y_te)
    p = pred_te[ok]; y = abs_y_te[ok]
    sse = float(np.sum((y - p) ** 2)); sst = float(np.sum((y - np.mean(y)) ** 2))
    r2_pct = (1.0 - sse / sst) * 100.0 if sst > 1e-12 else 0.0
    ic = float(np.corrcoef(p, y)[0, 1]) if (np.std(p) > 1e-12 and np.std(y) > 1e-12) else 0.0
    thr90 = float(np.quantile(pred_tr[np.isfinite(pred_tr)], 0.90))
    thr10 = float(np.quantile(pred_tr[np.isfinite(pred_tr)], 0.10))
    hi = y[p >= thr90]; lo = y[p <= thr10]
    return {
        "r2_pct": round(r2_pct, 3), "ic": round(ic, 4),
        "mean_all_bp": round(float(np.mean(y)), 3),
        "top10_mean_bp": round(float(np.mean(hi)), 3) if len(hi) > 10 else 0.0,
        "bot10_mean_bp": round(float(np.mean(lo)), 3) if len(lo) > 10 else 0.0,
        "ratio_top_bot": round(float(np.mean(hi) / max(np.mean(lo), 1e-9)), 3) if len(hi) > 10 and len(lo) > 10 else 1.0,
    }


def run_symbol(base: str, day: str, workdir: Path, run_gbm: bool = True):
    t_start = time.time()
    sym_c = f"{base}USDC"; sym_u = f"{base}USDT"
    yyyy, mm, dd = day.split("-")
    d0_us = int(datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1_000_000)
    ng = DAY_US // STEP_US
    grid_ts = d0_us + np.arange(ng, dtype=np.int64) * STEP_US
    grid_vis_ts = grid_ts - LAT_US

    workdir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for sym in (sym_c, sym_u):
        for kind in ("book_snapshot_25", "trades"):
            fn = workdir / f"{sym}_{kind}.csv.gz"
            download_file(f"{BASE_URL}/{kind}/{yyyy}/{mm}/{dd}/{sym}.csv.gz", fn)
            paths[(sym, kind)] = fn
    dl_s = round(time.time() - t_start, 1)

    bc_grid, bc_val, bc_rows = load_book25_grid(paths[(sym_c, "book_snapshot_25")], grid_vis_ts)
    bu_grid, bu_val, bu_rows = load_book25_grid(paths[(sym_u, "book_snapshot_25")], grid_vis_ts)
    bc_buy, bc_sell, tc_rows = load_trades_grid(paths[(sym_c, "trades")], grid_vis_ts)
    bu_buy, bu_sell, tu_rows = load_trades_grid(paths[(sym_u, "trades")], grid_vis_ts)
    for p in paths.values():
        p.unlink(missing_ok=True)

    mid_c, spr_c, bbo_c, l2_c = build_side_features("c", bc_grid, bc_buy, bc_sell)
    mid_u, spr_u, bbo_u, l2_u = build_side_features("u", bu_grid, bu_buy, bu_sell)

    raw_basis_bp = np.where(np.isfinite(mid_c) & np.isfinite(mid_u) & (mid_c > 0), (mid_u - mid_c) / mid_c * 1e4, np.nan)
    b_mu, b_sd = rolling_mean_std(raw_basis_bp, 1200)
    bbo_cross = {"basis_dev_bp": raw_basis_bp - b_mu, "basis_z": np.where(b_sd > 1e-6, (raw_basis_bp - b_mu) / b_sd, 0.0)}

    feat_bbo = {**bbo_c, **bbo_u, **bbo_cross}
    feat_l2 = {**l2_c, **l2_u}
    feat_all = {**feat_bbo, **feat_l2}
    sets = {
        k: (list(d.keys()), np.column_stack([d[c] for c in d]))
        for k, d in (("BBO_FLOW", feat_bbo), ("L2_SHAPE_VOL", feat_l2), ("COMBINED", feat_all))
    }

    valid_both = (bc_val == 1) & (bu_val == 1) & np.isfinite(mid_c) & np.isfinite(mid_u)
    tr_idx = np.arange(WARMUP_STEPS, TRAIN_END_STEP)
    te_idx = np.arange(TEST_START_STEP, TEST_END_STEP)
    tr_idx = tr_idx[valid_both[tr_idx]]
    te_idx = te_idx[valid_both[te_idx]]

    px_u = np.unique(bc_grid[TEST_START_STEP:TEST_END_STEP, 0])
    px_u = px_u[np.isfinite(px_u) & (px_u > 0)]
    diffs = np.diff(px_u)
    diffs = diffs[diffs > px_u[-1] * 1e-10] if len(px_u) > 1 else np.array([np.nan])
    tick_est = float(diffs.min()) if len(diffs) else float("nan")
    med_px = float(np.nanmedian(mid_c[TEST_START_STEP:TEST_END_STEP]))
    tick_bp = (tick_est / med_px * 1e4) if (math.isfinite(tick_est) and med_px > 0) else float("nan")

    report = {
        "symbol": sym_c, "signal": sym_u, "day": day, "download_s": dl_s,
        "raw_rows": {"usdc_book25": bc_rows, "usdt_book25": bu_rows, "usdc_trades": tc_rows, "usdt_trades": tu_rows},
        "market_stats": {
            "med_price": round(med_px, 6), "tick_bp": round(tick_bp, 4),
            "med_spread_bp": round(float(np.nanmedian(spr_c[TEST_START_STEP:TEST_END_STEP])), 3),
            "mean_spread_bp": round(float(np.nanmean(spr_c[TEST_START_STEP:TEST_END_STEP])), 3),
            "usdc_notional_24h": round(float(np.sum(bc_buy + bc_sell)), 1),
            "usdt_notional_24h": round(float(np.sum(bu_buy + bu_sell)), 1),
            "n_train": int(len(tr_idx)), "n_test": int(len(te_idx)),
        },
        "signed_results": {}, "vol_results": {}, "top_univariate_ic": {}, "placebo_combined_5s_60s": {},
    }
    rng = np.random.default_rng(2026)

    for h_lab, h_steps in HORIZONS:
        y_all = np.full(ng, np.nan)
        p0 = mid_c[:-h_steps]; p1 = mid_c[h_steps:]
        ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        y_all[:-h_steps][ok] = (p1[ok] - p0[ok]) / p0[ok] * 1e4
        y_tr = y_all[tr_idx]; y_te = y_all[te_idx]
        ok_tr = np.isfinite(y_tr); ok_te = np.isfinite(y_te)
        ti = tr_idx[ok_tr]; ei = te_idx[ok_te]
        y_tr = y_tr[ok_tr]; y_te = y_te[ok_te]

        report["signed_results"][h_lab] = {}
        for sname, (fnames, X) in sets.items():
            Xtr = X[ti]; Xte = X[ei]
            p_tr, p_te, _ = fit_ridge(Xtr, y_tr, Xte, lam=200.0)
            res = {"ridge": eval_signed(p_tr, p_te, y_te)}
            if run_gbm and h_lab in ("5s", "30s", "60s"):
                g_tr, g_te = fit_gbm(Xtr, y_tr, Xte)
                res["gbm"] = eval_signed(g_tr, g_te, y_te)
            report["signed_results"][h_lab][sname] = res

            if sname == "COMBINED" and h_lab in ("5s", "60s"):
                ics = []
                for j, fn in enumerate(fnames):
                    col = Xte[:, j]; m = np.isfinite(col) & np.isfinite(y_te)
                    if np.sum(m) > 500 and np.std(col[m]) > 1e-12:
                        c = float(np.corrcoef(col[m], y_te[m])[0, 1])
                        ics.append((abs(c), round(c, 4), fn))
                ics.sort(reverse=True)
                report["top_univariate_ic"][h_lab] = [(fn, ic) for _, ic, fn in ics[:12]]

                p_bp = []
                for _ in range(N_PLACEBO):
                    shift = int(rng.integers(2000, len(y_tr) - 2000))
                    pt_p, pe_p, _ = fit_ridge(Xtr, np.roll(y_tr, shift), Xte, lam=200.0)
                    p_bp.append(eval_signed(pt_p, pe_p, y_te).get("top5", {}).get("mean_bp", 0.0))
                report["placebo_combined_5s_60s"][h_lab] = {
                    "p95_top5_bp": round(float(np.quantile(p_bp, 0.95)), 4),
                    "max_top5_bp": round(float(np.max(p_bp)), 4),
                }

    for h_lab, h_steps in VOL_HORIZONS:
        y_all = np.full(ng, np.nan)
        p0 = mid_c[:-h_steps]; p1 = mid_c[h_steps:]
        ok = np.isfinite(p0) & np.isfinite(p1) & (p0 > 0)
        y_all[:-h_steps][ok] = np.abs((p1[ok] - p0[ok]) / p0[ok] * 1e4)
        y_tr = y_all[tr_idx]; y_te = y_all[te_idx]
        ok_tr = np.isfinite(y_tr); ok_te = np.isfinite(y_te)
        ti = tr_idx[ok_tr]; ei = te_idx[ok_te]
        y_tr = y_tr[ok_tr]; y_te = y_te[ok_te]
        report["vol_results"][h_lab] = {}
        for sname, (_, X) in sets.items():
            p_tr, p_te, _ = fit_ridge(X[ti], y_tr, X[ei], lam=200.0)
            report["vol_results"][h_lab][sname] = eval_vol(p_tr, p_te, y_te)

    report["elapsed_s"] = round(time.time() - t_start, 1)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--day", default="2026-11-01")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/tmp/lob_alpha_work")
    ap.add_argument("--no-gbm", action="store_true")
    args = ap.parse_args()
    rep = run_symbol(args.base.upper(), args.day, Path(args.work) / args.base.upper(), run_gbm=not args.no_gbm)
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"DONE {rep['symbol']} ({rep['elapsed_s']}s) | spread={rep['market_stats']['med_spread_bp']}bp tick={rep['market_stats']['tick_bp']}bp")
    for h in ("1s", "5s", "30s", "60s"):
        b = rep["signed_results"][h]["BBO_FLOW"]["ridge"]
        l = rep["signed_results"][h]["L2_SHAPE_VOL"]["ridge"]
        c = rep["signed_results"][h]["COMBINED"]["ridge"]
        print(f"  h={h:4s} | BBO: r2={b['r2_pct']:5.2f}% top5={b['top5']['mean_bp']:+.3f}bp | L2: r2={l['r2_pct']:5.2f}% top5={l['top5']['mean_bp']:+.3f}bp | ALL: r2={c['r2_pct']:5.2f}% top5={c['top5']['mean_bp']:+.3f}bp top1={c['top1']['mean_bp']:+.3f}bp")


if __name__ == "__main__":
    main()
