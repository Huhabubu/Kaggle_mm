#!/usr/bin/env python3
"""Same-millisecond monotone same-side Taker sweep statistics on hftbacktest `.npz` files.

Binance Futures `aggTrade` exchange timestamp `T` (`exch_ts`) has 1 ms resolution.
This tool filters exact unique exchange trades (`EXCH_EVENT | TRADE_EVENT`), groups
trades within the same exchange millisecond (`exch_ts // 1_000_000`), identifies
same-direction non-strictly monotone sweeps:
  - BUY  aggressor: p_0 <= p_1 <= ... <= p_{k-1}
  - SELL aggressor: p_0 >= p_1 >= ... >= p_{k-1}
and reports amplitude (ticks, bps, quote px) and notional (USDT/USDC) quantiles
including P90 and P95.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from numba import njit
from hftbacktest.types import EXCH_EVENT, TRADE_EVENT, BUY_EVENT, SELL_EVENT


@njit(cache=False)
def _extract_ms_runs(ms_arr, is_buy_arr, px_arr, qty_arr, tick_size):
    """Extract two definitions simultaneously over sorted exchange trades:
    1) Whole-ms groups where ALL trades in that ms share one direction AND monotone price.
    2) Maximal contiguous runs within each ms sharing one direction AND monotone price.
    Returns (run_n, run_side, run_amp_t, run_amp_bp, run_notional, whole_ms_ok, total_ms_groups).
    """
    n = ms_arr.shape[0]
    if n == 0:
        empty_i = np.zeros(0, np.int64)
        empty_b = np.zeros(0, np.int8)
        empty_f = np.zeros(0, np.float64)
        return empty_i, empty_b, empty_f, empty_f, empty_f, empty_b, 0

    run_n = np.empty(n, np.int64)
    run_side = np.empty(n, np.int8)      # 1=BUY, -1=SELL
    run_amp_t = np.empty(n, np.float64)
    run_amp_bp = np.empty(n, np.float64)
    run_notional = np.empty(n, np.float64)
    run_whole_ms = np.empty(n, np.int8)  # 1 if this run covers the ENTIRE ms group

    out_k = 0
    total_ms_groups = 0
    i = 0
    while i < n:
        cur_ms = ms_arr[i]
        j = i + 1
        while j < n and ms_arr[j] == cur_ms:
            j += 1
        total_ms_groups += 1

        # Split [i, j) into maximal contiguous same-side non-strictly monotone runs
        r_start = i
        while r_start < j:
            side_b = is_buy_arr[r_start]
            p0 = px_arr[r_start]
            prev_p = p0
            notional = p0 * qty_arr[r_start]
            r_end = r_start + 1
            while r_end < j:
                if is_buy_arr[r_end] != side_b:
                    break
                p = px_arr[r_end]
                if side_b == 1:
                    if p < prev_p - 1e-12:
                        break
                else:
                    if p > prev_p + 1e-12:
                        break
                notional += p * qty_arr[r_end]
                prev_p = p
                r_end += 1

            amp_px = abs(prev_p - p0)
            run_n[out_k] = r_end - r_start
            run_side[out_k] = 1 if side_b == 1 else -1
            run_amp_t[out_k] = amp_px / tick_size
            run_amp_bp[out_k] = (amp_px / p0 * 1e4) if p0 > 0.0 else 0.0
            run_notional[out_k] = notional
            run_whole_ms[out_k] = 1 if (r_start == i and r_end == j) else 0
            out_k += 1
            r_start = r_end

        i = j

    return (
        run_n[:out_k],
        run_side[:out_k],
        run_amp_t[:out_k],
        run_amp_bp[:out_k],
        run_notional[:out_k],
        run_whole_ms[:out_k],
        total_ms_groups,
    )


def _quantiles(arr: np.ndarray) -> dict:
    if arr.size == 0:
        return {"count": 0}
    qs = np.quantile(arr, [0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(qs[0]), 4),
        "p75": round(float(qs[1]), 4),
        "p90": round(float(qs[2]), 4),
        "p95": round(float(qs[3]), 4),
        "p99": round(float(qs[4]), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _summarize_subset(mask, amp_t, amp_bp, notional, run_n) -> dict:
    return {
        "count": int(np.sum(mask)),
        "mean_trades_per_event": round(float(np.mean(run_n[mask])), 3) if np.any(mask) else 0.0,
        "amp_ticks": _quantiles(amp_t[mask]),
        "amp_bps": _quantiles(amp_bp[mask]),
        "notional": _quantiles(notional[mask]),
    }


def analyze_symbol(npz_files: list[str], symbol: str, tick_size: float) -> dict:
    ms_list = []
    buy_list = []
    px_list = []
    qty_list = []
    non_ms_rem = 0

    for fp in npz_files:
        arr = np.load(fp)["data"]
        # Select EXACT unique exchange trade prints (avoid EXCH_EVENT + LOCAL_EVENT double-counting)
        m = ((arr["ev"] & TRADE_EVENT) == TRADE_EVENT) & ((arr["ev"] & EXCH_EVENT) == EXCH_EVENT)
        if not np.any(m):
            continue
        sub = arr[m]
        ex_ts = sub["exch_ts"]
        non_ms_rem += int(np.sum((ex_ts % 1_000_000) != 0))
        ms_list.append(ex_ts // 1_000_000)
        buy_list.append(((sub["ev"] & BUY_EVENT) == BUY_EVENT).astype(np.int8))
        px_list.append(sub["px"].astype(np.float64))
        qty_list.append(sub["qty"].astype(np.float64))

    ms_all = np.concatenate(ms_list)
    buy_all = np.concatenate(buy_list)
    px_all = np.concatenate(px_list)
    qty_all = np.concatenate(qty_list)
    total_trades = int(ms_all.size)
    span_h = float(ms_all[-1] - ms_all[0]) / 3.6e6 if total_trades > 1 else 0.0

    run_n, run_side, amp_t, amp_bp, notional, whole_ms, total_ms_groups = _extract_ms_runs(
        ms_all, buy_all, px_all, qty_all, tick_size
    )

    # Check whole-ms strict match (entire ms is single direction & non-strictly monotone)
    m_whole = (whole_ms == 1)
    m_all = np.ones(run_n.shape[0], dtype=np.bool_)
    m_buy = (run_side == 1)
    m_sell = (run_side == -1)
    m_n2 = (run_n >= 2)
    m_amp_pos = (amp_t > 1e-9)

    res = {
        "symbol": symbol,
        "num_npz_files": len(npz_files),
        "span_hours": round(span_h, 3),
        "total_agg_trades": total_trades,
        "non_millisecond_exch_ts_count": non_ms_rem,
        "total_distinct_trade_ms": int(total_ms_groups),
        "whole_ms_monotone_same_side_count": int(np.sum(m_whole)),
        "whole_ms_monotone_same_side_pct": round(100.0 * float(np.sum(m_whole)) / max(1, total_ms_groups), 3),
        "contiguous_monotone_runs_total": int(run_n.shape[0]),
        # Primary cuts (whole-ms strict: entire millisecond satisfies same-dir + non-strict monotone)
        "whole_ms_n_ge_1_all": _summarize_subset(m_whole, amp_t, amp_bp, notional, run_n),
        "whole_ms_n_ge_2_all": _summarize_subset(m_whole & m_n2, amp_t, amp_bp, notional, run_n),
        "whole_ms_n_ge_2_buy": _summarize_subset(m_whole & m_n2 & m_buy, amp_t, amp_bp, notional, run_n),
        "whole_ms_n_ge_2_sell": _summarize_subset(m_whole & m_n2 & m_sell, amp_t, amp_bp, notional, run_n),
        "whole_ms_amp_gt_0_all": _summarize_subset(m_whole & m_amp_pos, amp_t, amp_bp, notional, run_n),
        "whole_ms_amp_gt_0_buy": _summarize_subset(m_whole & m_amp_pos & m_buy, amp_t, amp_bp, notional, run_n),
        "whole_ms_amp_gt_0_sell": _summarize_subset(m_whole & m_amp_pos & m_sell, amp_t, amp_bp, notional, run_n),
        # Also contiguous runs inside same ms (in case two opposite-side sweeps share 1 ms)
        "contig_runs_n_ge_2_all": _summarize_subset(m_all & m_n2, amp_t, amp_bp, notional, run_n),
        "contig_runs_amp_gt_0_all": _summarize_subset(m_all & m_amp_pos, amp_t, amp_bp, notional, run_n),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", type=Path, required=True)
    ap.add_argument("--symbol", default="HYPEUSDT")
    ap.add_argument("--ref-symbol", default="")
    ap.add_argument("--tick-size", type=float, default=0.001)
    ap.add_argument("--out-json", type=Path, default=Path("report.json"))
    args = ap.parse_args()

    syms = [args.symbol.upper()]
    if args.ref_symbol.strip():
        syms.append(args.ref_symbol.strip().upper())

    out = {"status": "complete", "results": {}}
    for sym in syms:
        lo = sym.lower()
        files = sorted(str(p) for p in args.npz_dir.rglob("*.npz") if lo in p.name.lower())
        if not files:
            raise FileNotFoundError(f"No .npz matching {sym} under {args.npz_dir}")
        print(f"Analyzing {sym}: {len(files)} npz files...", flush=True)
        out["results"][sym] = analyze_symbol(files, sym, args.tick_size)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"WROTE {args.out_json} ({os.path.getsize(args.out_json)} bytes)", flush=True)


if __name__ == "__main__":
    main()
