#!/usr/bin/env python3
"""Distance-Bucketed Markout Diagnostic (Spread Capture vs Adverse Selection).

Diagnoses whether passive MM loss on HYPEUSDC is due to:
  (1) Quoting too close (net markout turns positive beyond some distance d*), OR
  (2) Pure toxic selection across all depths (AS grows >= spread at every d).

Computes two clean, independent views over synchronized HYPEUSDC + HYPEUSDT L2 replay:
  Table 1 (Market Floor): All real HYPEUSDC aggTrades bucketed by distance from causal
          HYPEUSDT-anchored fair price `fair(t-100ms)`.
  Table 2 (100ms Virtual Maker): Independent single virtual maker quote at fixed
          distances d in [2, 4, 6, 8, 10, 12, 16, 20, 25] bps (clamped <= bb / >= ba,
          at most 1 fill per 100ms window when strictly traded through, zero multi-print
          double-counting).

Horizons: 100ms, 500ms, 1s, 5s, 15s, 60s, 300s (measured on HYPEUSDT fair price).
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
from numba import njit
from hftbacktest import (
    BUY_EVENT, BacktestAsset, HashMapMarketDepthBacktest,
)

VIRTUAL_BPS = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 25.0], dtype=np.float64)
HORIZON_STEPS = np.array([1, 5, 10, 50, 150, 600, 3000], dtype=np.int64)  # * 100ms
HORIZON_LABELS = ["100ms", "500ms", "1s", "5s", "15s", "60s", "300s"]


@njit(cache=False)
def _replay_collect(
    hbt,
    tick_size,
    ref_tick_size,
    basis_tau_s=120.0,
    step_ns=100_000_000,
    warmup_steps=600,          # 60s warmup for EMA basis
    max_steps=3_000_000,
    max_trades=1_000_000,
    max_vfills=1_000_000,
):
    step_s = step_ns * 1e-9
    alpha_ema = 1.0 - math.exp(-step_s / basis_tau_s)
    ema_basis = np.nan

    fair_arr = np.empty(max_steps, np.float64)
    t_idx = 0

    # Table 1: all real HYPEUSDC aggTrades
    tr_step = np.empty(max_trades, np.int64)
    tr_side = np.empty(max_trades, np.int8)      # +1 maker bought (SELL agg), -1 maker sold (BUY agg)
    tr_px = np.empty(max_trades, np.float64)
    tr_fair0 = np.empty(max_trades, np.float64)
    n_tr = 0

    # Table 2: independent virtual maker fills (strictly crossed, <=1 fill per 100ms per d)
    n_d = VIRTUAL_BPS.shape[0]
    vf_d_idx = np.empty(max_vfills, np.int8)
    vf_step = np.empty(max_vfills, np.int64)
    vf_side = np.empty(max_vfills, np.int8)
    vf_px = np.empty(max_vfills, np.float64)
    vf_fair0 = np.empty(max_vfills, np.float64)
    n_vf = 0

    prev_fair = np.nan
    prev_bb_px = np.nan
    prev_ba_px = np.nan

    while hbt.elapse(step_ns) == 0:
        d0 = hbt.depth(0)
        d1 = hbt.depth(1)
        bb0 = d0.best_bid_tick
        ba0 = d0.best_ask_tick
        bb1 = d1.best_bid_tick
        ba1 = d1.best_ask_tick
        if bb0 <= 0 or ba0 <= bb0 or ba0 >= 1_000_000_000 or bb1 <= 0 or ba1 <= bb1 or ba1 >= 1_000_000_000:
            hbt.clear_last_trades(0)
            continue

        mid0 = 0.5 * (bb0 + ba0) * tick_size
        mid1 = 0.5 * (bb1 + ba1) * ref_tick_size
        basis = mid0 - mid1
        if not math.isfinite(ema_basis):
            ema_basis = basis
        else:
            ema_basis = (1.0 - alpha_ema) * ema_basis + alpha_ema * basis
        fair = mid1 + ema_basis

        if t_idx < max_steps:
            fair_arr[t_idx] = fair

        # Process trades that occurred during (t_idx - 1, t_idx] against strictly causal prev_fair
        if t_idx >= warmup_steps and math.isfinite(prev_fair):
            min_sell_px = 1e18
            max_buy_px = -1.0
            for tr in hbt.last_trades(0):
                px = tr.px
                if (tr.ev & BUY_EVENT) == BUY_EVENT:
                    # Aggressor BUY -> maker SOLD (s = -1)
                    if px > max_buy_px:
                        max_buy_px = px
                    if n_tr < max_trades:
                        tr_step[n_tr] = t_idx
                        tr_side[n_tr] = -1
                        tr_px[n_tr] = px
                        tr_fair0[n_tr] = prev_fair
                        n_tr += 1
                else:
                    # Aggressor SELL -> maker BOUGHT (s = +1)
                    if px < min_sell_px:
                        min_sell_px = px
                    if n_tr < max_trades:
                        tr_step[n_tr] = t_idx
                        tr_side[n_tr] = 1
                        tr_px[n_tr] = px
                        tr_fair0[n_tr] = prev_fair
                        n_tr += 1

            # Check each fixed distance d independently (strictly crossed: conservative queue fill)
            for di in range(n_d):
                d_bp = VIRTUAL_BPS[di]
                # Bid quote clamped <= prev_bb_px (never inside spread)
                qb = math.floor((prev_fair * (1.0 - d_bp * 1e-4)) / tick_size) * tick_size
                if qb > prev_bb_px:
                    qb = prev_bb_px
                if min_sell_px < qb - 1e-12 and n_vf < max_vfills:
                    vf_d_idx[n_vf] = di
                    vf_step[n_vf] = t_idx
                    vf_side[n_vf] = 1
                    vf_px[n_vf] = qb
                    vf_fair0[n_vf] = prev_fair
                    n_vf += 1

                # Ask quote clamped >= prev_ba_px (never inside spread)
                qa = math.ceil((prev_fair * (1.0 + d_bp * 1e-4)) / tick_size) * tick_size
                if qa < prev_ba_px:
                    qa = prev_ba_px
                if max_buy_px > qa + 1e-12 and n_vf < max_vfills:
                    vf_d_idx[n_vf] = di
                    vf_step[n_vf] = t_idx
                    vf_side[n_vf] = -1
                    vf_px[n_vf] = qa
                    vf_fair0[n_vf] = prev_fair
                    n_vf += 1

        hbt.clear_last_trades(0)
        prev_fair = fair
        prev_bb_px = bb0 * tick_size
        prev_ba_px = ba0 * tick_size
        t_idx += 1

    return (
        fair_arr[:t_idx],
        tr_step[:n_tr], tr_side[:n_tr], tr_px[:n_tr], tr_fair0[:n_tr],
        vf_d_idx[:n_vf], vf_step[:n_vf], vf_side[:n_vf], vf_px[:n_vf], vf_fair0[:n_vf],
    )


def _compute_markout_row(steps, sides, pxs, fair0s, fair_arr) -> dict:
    n_tot = len(steps)
    if n_tot == 0:
        return {"count": 0}
    max_h = int(HORIZON_STEPS[-1])
    valid = (steps + max_h) < len(fair_arr)
    steps = steps[valid]
    sides = sides[valid].astype(np.float64)
    pxs = pxs[valid]
    fair0s = fair0s[valid]
    if len(steps) == 0:
        return {"count": 0}

    spread_bp = sides * (fair0s - pxs) / fair0s * 1e4
    row = {
        "count": int(len(steps)),
        "spread_capture_bp": round(float(np.mean(spread_bp)), 3),
        "horizons": {},
    }
    for h_step, h_lbl in zip(HORIZON_STEPS, HORIZON_LABELS):
        fut = fair_arr[steps + int(h_step)]
        as_bp = sides * (fair0s - fut) / fair0s * 1e4
        net_bp = sides * (fut - pxs) / fair0s * 1e4
        row["horizons"][h_lbl] = {
            "as_bp": round(float(np.mean(as_bp)), 3),
            "net_bp": round(float(np.mean(net_bp)), 3),
            "win_pct": round(float(100.0 * np.mean(net_bp > 0.0)), 2),
        }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--symbol", default="HYPEUSDC")
    ap.add_argument("--ref-symbol", default="HYPEUSDT")
    ap.add_argument("--tick-size", type=float, default=0.001)
    ap.add_argument("--ref-tick-size", type=float, default=0.001)
    ap.add_argument("--basis-tau", type=float, default=120.0)
    ap.add_argument("--out-json", type=Path, default=Path("report.json"))
    args = ap.parse_args()

    t0 = time.time()
    sym_lo = args.symbol.lower()
    ref_lo = args.ref_symbol.lower()
    f0 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if sym_lo in p.name.lower())
    f1 = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if ref_lo in p.name.lower())
    if not f0 or not f1:
        raise FileNotFoundError(f"Missing npz files: {args.symbol}={len(f0)}, {args.ref_symbol}={len(f1)}")

    print(f"Markout diagnostic: {args.symbol} ({len(f0)} files) anchored by {args.ref_symbol} ({len(f1)} files)", flush=True)
    a0 = (
        BacktestAsset().data(f0).linear_asset(1.0)
        .constant_order_latency(1_000_000, 1_000_000)
        .risk_adverse_queue_model().no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0005)
        .tick_size(args.tick_size).lot_size(0.01)
        .last_trades_capacity(10_000)
    )
    a1 = (
        BacktestAsset().data(f1).linear_asset(1.0)
        .constant_order_latency(1_000_000, 1_000_000)
        .risk_adverse_queue_model().no_partial_fill_exchange()
        .trading_value_fee_model(0.0, 0.0005)
        .tick_size(args.ref_tick_size).lot_size(0.01)
    )
    hbt = HashMapMarketDepthBacktest([a0, a1])
    (
        fair_arr,
        tr_step, tr_side, tr_px, tr_fair0,
        vf_d_idx, vf_step, vf_side, vf_px, vf_fair0,
    ) = _replay_collect(hbt, args.tick_size, args.ref_tick_size, basis_tau_s=args.basis_tau)
    hbt.close()

    # Table 1: bucket all real HYPEUSDC aggTrades by spread_capture_bp
    tr_spread = tr_side.astype(np.float64) * (tr_fair0 - tr_px) / tr_fair0 * 1e4
    buckets = [
        ("<0 bp (stale)", -1e9, 0.0),
        ("0..2 bp", 0.0, 2.0),
        ("2..4 bp", 2.0, 4.0),
        ("4..6 bp", 4.0, 6.0),
        ("6..8 bp", 6.0, 8.0),
        ("8..12 bp", 8.0, 12.0),
        ("12..20 bp", 12.0, 20.0),
        ("20+ bp", 20.0, 1e9),
    ]
    table1 = []
    for name, lo, hi in buckets:
        m = (tr_spread >= lo) & (tr_spread < hi)
        r = _compute_markout_row(tr_step[m], tr_side[m], tr_px[m], tr_fair0[m], fair_arr)
        r["bucket"] = name
        table1.append(r)

    # Table 2: independent 100ms virtual maker orders by fixed distance d
    table2 = []
    for di, d_bp in enumerate(VIRTUAL_BPS):
        m = (vf_d_idx == di)
        r = _compute_markout_row(vf_step[m], vf_side[m], vf_px[m], vf_fair0[m], fair_arr)
        r["distance_bp"] = float(d_bp)
        table2.append(r)

    out = {
        "status": "complete",
        "elapsed_s": round(time.time() - t0, 1),
        "symbol": args.symbol.upper(),
        "ref_symbol": args.ref_symbol.upper(),
        "basis_tau_s": args.basis_tau,
        "num_steps_100ms": int(len(fair_arr)),
        "span_hours": round(len(fair_arr) / 36000.0, 2),
        "total_agg_trades": int(len(tr_step)),
        "horizons": HORIZON_LABELS,
        "table1_market_aggtrades": table1,
        "table2_virtual_100ms_maker": table2,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"DONE in {out['elapsed_s']}s | wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
