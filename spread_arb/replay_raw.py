#!/usr/bin/env python3
"""Deterministic offline replayer for Gate 0 raw_stream.jsonl.gz tapes (supports both 6-coin and Golden-8)."""
from __future__ import annotations

import argparse
import gzip
import json as _json
import zlib
from collections import defaultdict
from pathlib import Path

try:
    import orjson

    def json_loads(b):
        return orjson.loads(b)

    def json_dumps(obj):
        return orjson.dumps(obj).decode("utf-8")
except ImportError:
    def json_loads(b):
        return _json.loads(b)

    def json_dumps(obj):
        return _json.dumps(obj, separators=(",", ":"))

from shadow_engine import (
    BTC_TOX_BP, BTC_TOX_CD_MS, FALLBACK_TICKS, PIT_CONFIGS,
    USDT_TOX_BP, USDT_TOX_CD_MS, PairMarket, ReturnWindow, ShadowAccount,
    pct, tick_decimals,
)

ALL_KNOWN_BASES = tuple(FALLBACK_TICKS.keys())


def _summarize_cycles(cycles: list[dict], elapsed_h: float, template: dict) -> dict:
    n = len(cycles)
    if not n:
        return {
            "cycles": 0, "net_pnl_usdc": 0.0, "net_pnl_bp_mean": 0.0,
            "stage12_passive_pct": 0.0, "stage3a_escape_pct": 0.0, "stage3b_taker_pct": 0.0,
            "fill_to_mid_3s_mean_bp": 0.0, "mid0_to_mid_3s_mean_bp": 0.0,
            "stale_exits": 0, "concurrent_collisions": template["ops"]["concurrent_collisions"],
        }
    pnls = [c["net_pnl_bp"] for c in cycles]
    usds = [c["net_pnl_usdc"] for c in cycles]
    wins = sum(1 for p in pnls if p > 0.0)
    s1 = sum(1 for c in cycles if c["exit_stage"] == "STAGE1_GTX")
    s2 = sum(1 for c in cycles if c["exit_stage"] == "STAGE2_GTX")
    s3a = sum(1 for c in cycles if c["exit_stage"] == "STAGE3A_GTX")
    s3b = sum(1 for c in cycles if c["exit_stage"].startswith("STAGE3B"))
    fm3 = [c["fill_to_mid_3s_bp"] for c in cycles if c.get("fill_to_mid_3s_bp") is not None]
    mm3 = [c["mid0_to_mid_3s_bp"] for c in cycles if c.get("mid0_to_mid_3s_bp") is not None]
    stale_n = sum(1 for c in cycles if c.get("stale_quote_at_exit"))
    return {
        "cycles": n,
        "cycles_per_hour": round(n / max(1e-4, elapsed_h), 1),
        "win_rate_pct": round(wins / n * 100, 1),
        "net_pnl_usdc": round(sum(usds), 5),
        "net_pnl_bp_mean": round(sum(pnls) / n, 2),
        "net_pnl_bp_p50": pct(pnls, 0.5),
        "hold_ms_p50": pct([c["hold_ms"] for c in cycles], 0.5),
        "stage12_passive_pct": round((s1 + s2) / n * 100, 1),
        "stage3a_escape_pct": round(s3a / n * 100, 1),
        "stage3b_taker_pct": round(s3b / n * 100, 1),
        "fill_to_mid_3s_mean_bp": round(sum(fm3) / len(fm3), 2) if fm3 else 0.0,
        "mid0_to_mid_3s_mean_bp": round(sum(mm3) / len(mm3), 2) if mm3 else 0.0,
        "stale_exits": stale_n,
        "concurrent_collisions": template["ops"]["concurrent_collisions"],
    }


def replay_stream(lines, warmup_seconds: float = 60.0) -> tuple[dict, list[dict]]:
    markets = {b: PairMarket(b, FALLBACK_TICKS[b], tick_decimals(FALLBACK_TICKS[b])) for b in ALL_KNOWN_BASES}
    sym_map = {}
    for b in ALL_KNOWN_BASES:
        sym_map[f"{b}USDC"] = (b, True)
        sym_map[f"{b}USDT"] = (b, False)

    btc_win = ReturnWindow(2000.0)
    btc_ret_2s = btc_ban_buy = btc_ban_sell = 0.0
    cycles_all: list[dict] = []
    cycles_by_acc: dict[str, list[dict]] = defaultdict(list)

    def _on_cycle(rec: dict) -> None:
        cycles_all.append(rec)
        cycles_by_acc[rec["account"]].append(rec)

    accounts = [
        ShadowAccount(name, pit, safe, markets, _on_cycle, enable_s3a, enable_vac)
        for name, pit, safe, enable_s3a, enable_vac in PIT_CONFIGS
    ]

    warmup_ms = warmup_seconds * 1000.0
    first_mono = last_mono = prev_raw_mono = prev_wall = mono_offset = 0.0
    next_timer = 0.0
    n_msgs = n_trades = n_bad = 0

    try:
        for line in lines:
            if not line:
                continue
            try:
                ev = json_loads(line)
            except ValueError:
                n_bad += 1
                continue
            raw_mono, wall_ms, kind, sym = float(ev[0]), float(ev[1]), ev[2], ev[3]
            if prev_raw_mono > 0.0 and raw_mono + mono_offset < last_mono - 10.0:
                mono_offset = (last_mono + max(1.0, wall_ms - prev_wall)) - raw_mono
            mono_ms = raw_mono + mono_offset
            prev_raw_mono, prev_wall, last_mono = raw_mono, wall_ms, mono_ms
            if first_mono == 0.0:
                first_mono = mono_ms
                next_timer = mono_ms + 10.0

            while next_timer <= mono_ms:
                for acc in accounts:
                    acc.on_timer(next_timer)
                next_timer += 10.0

            if kind == "T":
                exch_T = float(ev[5])
                px = float(ev[6])
                is_bm = bool(ev[8])
                n_trades += 1
                meta = sym_map.get(sym)
                if meta and meta[1]:
                    base = meta[0]
                    pm = markets[base]
                    if exch_T > pm.t_T:
                        pm.t_T = exch_T
                    for acc in accounts:
                        acc.on_trade(base, px, is_bm, exch_T, mono_ms, btc_ret_2s)
                continue

            if kind != "B":
                continue
            n_msgs += 1
            exch_T = float(ev[5])
            bid, bqty, ask, aqty = float(ev[6]), float(ev[7]), float(ev[8]), float(ev[9])

            if sym == "BTCUSDT":
                btc_ret_2s = btc_win.push(mono_ms, 0.5 * (bid + ask))
                if btc_ret_2s <= -BTC_TOX_BP:
                    btc_ban_buy = max(btc_ban_buy, mono_ms + BTC_TOX_CD_MS)
                    for acc in accounts:
                        acc.on_btc_toxic(mono_ms, btc_ret_2s)
                elif btc_ret_2s >= BTC_TOX_BP:
                    btc_ban_sell = max(btc_ban_sell, mono_ms + BTC_TOX_CD_MS)
                    for acc in accounts:
                        acc.on_btc_toxic(mono_ms, btc_ret_2s)
                continue

            meta = sym_map.get(sym)
            if not meta:
                continue
            base, is_usdc = meta
            for acc in accounts:
                acc.advance_time(mono_ms, base)

            pm = markets[base]
            if is_usdc:
                pm.c_bid, pm.c_bqty, pm.c_ask, pm.c_aqty, pm.c_mono, pm.c_T = bid, bqty, ask, aqty, mono_ms, exch_T
            else:
                pm.u_bid, pm.u_bqty, pm.u_ask, pm.u_aqty, pm.u_mono, pm.u_T = bid, bqty, ask, aqty, mono_ms, exch_T
                pm.u_ret_2s = pm.u_ret_win.push(mono_ms, 0.5 * (bid + ask))
                if pm.u_ret_2s <= -USDT_TOX_BP:
                    pm.ban_buy_until = max(pm.ban_buy_until, mono_ms + USDT_TOX_CD_MS)
                elif pm.u_ret_2s >= USDT_TOX_BP:
                    pm.ban_sell_until = max(pm.ban_sell_until, mono_ms + USDT_TOX_CD_MS)
            pm.update_basis(mono_ms)

            for acc in accounts:
                acc.on_tick(base, is_usdc, mono_ms, warmup_ms, btc_ret_2s, btc_ban_buy, btc_ban_sell)
    except (EOFError, OSError, zlib.error):
        pass

    if last_mono > 0.0:
        for acc in accounts:
            acc.flush_markouts(last_mono)

    elapsed_h = max(1e-6, (last_mono - first_mono) / 3_600_000.0) if last_mono > first_mono else 0.0
    rep_accounts = {}
    for acc in accounts:
        base_sum = acc.summary_dict(elapsed_h)
        all_c = cycles_by_acc.get(acc.name, [])
        clean_c = [c for c in all_c if not c.get("stale_quote_at_exit")]
        base_sum["clean_only"] = _summarize_cycles(clean_c, elapsed_h, base_sum)
        rep_accounts[acc.name] = base_sum

    summary = {
        "replay_elapsed_hours": round(elapsed_h, 4),
        "book_msgs": n_msgs,
        "trade_msgs": n_trades,
        "bad_lines_skipped": n_bad,
        "accounts": rep_accounts,
    }
    return summary, cycles_all


def main() -> int:
    ap = argparse.ArgumentParser(description="Offline deterministic replayer for raw_stream.jsonl.gz")
    ap.add_argument("--raw", default="/opt/spread_probe/data/shadow_gate0_golden8_20261201/raw_stream.jsonl.gz")
    ap.add_argument("--warmup-seconds", type=float, default=60.0)
    ap.add_argument("--out-summary", default="")
    ap.add_argument("--out-cycles", default="")
    args = ap.parse_args()

    raw_path = Path(args.raw)
    if str(raw_path).endswith(".gz"):
        with gzip.open(raw_path, "rt", encoding="utf-8", errors="replace") as fp:
            summary, cycles = replay_stream(fp, args.warmup_seconds)
    else:
        with open(raw_path, "rt", encoding="utf-8", errors="replace") as fp:
            summary, cycles = replay_stream(fp, args.warmup_seconds)

    if args.out_summary:
        Path(args.out_summary).write_text(_json.dumps(summary, indent=2), encoding="utf-8")
    if args.out_cycles:
        with open(args.out_cycles, "w", encoding="utf-8") as fp:
            for c in cycles:
                fp.write(json_dumps(c) + "\n")
    print(_json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
