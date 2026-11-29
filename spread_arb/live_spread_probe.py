#!/usr/bin/env python3
"""Overnight 40-pair USDC-M vs USDT-M perpetual real-time spread dislocation probe.

Read-only public Binance Futures bookTicker monitor (zero API keys, zero orders).
Measures:
  1. Time-decayed rolling basis (60s/300s winsorized EMA) to isolate true transient dislocations.
  2. VIP0-executable taker/maker/cross-leg edges (accounting for full BBO spreads).
  3. Real-time PVP window duration & delayed-entry survival (+2ms / +5ms / +10ms).
  4. Forward USDC exit markout (+50ms / +200ms / +1s / +3s / +10s) and USDT drift vs USDC catch-up.
  5. Probe own processing latency (proc_us), stream lag (local_ts - T), disk & memory health.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import heapq
import math
import os
import resource
import shutil
import signal
import sys
import time
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

try:
    import orjson

    def json_loads(b):
        return orjson.loads(b)

    def json_dumps(obj):
        return orjson.dumps(obj).decode("utf-8")
except ImportError:
    import json as _json

    def json_loads(b):
        return _json.loads(b)

    def json_dumps(obj):
        return _json.dumps(obj, separators=(",", ":"))

import websockets

FALLBACK_BASES = [
    "1000BONK", "1000PEPE", "1000SHIB", "AAVE", "ADA", "ARB", "AVAX", "BCH",
    "BIO", "BNB", "BOME", "BTC", "CRV", "DATAIP", "DOGE", "ENA", "ETH", "ETHFI",
    "FIL", "HBAR", "HYPE", "KAITO", "LINK", "LTC", "NEAR", "NEO", "ORDI",
    "PENGU", "PNUT", "SOL", "SUI", "TIA", "TRUMP", "TRX", "UNI", "WIF", "WLD",
    "WLFI", "XRP", "ZEC",
]

HORIZONS_MS = (2, 5, 10, 50, 200, 1000, 3000, 10000)


def utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def pct(vals, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return round(float(s[idx]), 2)


def fetch_paired_bases() -> tuple[list[str], dict[str, float]]:
    """Fetch live active TRADING perpetuals that have BOTH *USDC and *USDT contracts."""
    url = "https://fapi.binance.com/fapi/v1/exchangeInfo"
    try:
        raw = urllib.request.urlopen(url, timeout=10).read()
        info = json_loads(raw)
        usdc = {}
        usdt = set()
        for sym in info.get("symbols", []):
            if sym.get("contractType") != "PERPETUAL" or sym.get("status") != "TRADING":
                continue
            name = sym["symbol"]
            if name.endswith("USDC"):
                tick = 0.0
                for flt in sym.get("filters", []):
                    if flt.get("filterType") == "PRICE_FILTER":
                        tick = float(flt.get("tickSize", 0.0))
                        break
                usdc[name[:-4]] = tick
            elif name.endswith("USDT"):
                usdt.add(name[:-4])
        paired = sorted(set(usdc.keys()) & usdt)
        if paired:
            return paired, {b: usdc[b] for b in paired}
    except Exception as exc:
        print(f"[warn] exchangeInfo fetch failed ({exc}); using fallback 40 pairs", file=sys.stderr, flush=True)
    return list(FALLBACK_BASES), {}


class PairState:
    __slots__ = (
        "base", "tick",
        "c_bid", "c_bqty", "c_ask", "c_aqty", "c_T", "c_mono",
        "u_bid", "u_bqty", "u_ask", "u_aqty", "u_T", "u_mono",
        "basis60", "basis300", "last_basis_mono", "first_pair_mono", "pair_updates",
        "active_ep", "last_trig_mono",
    )

    def __init__(self, base: str, tick: float):
        self.base = base
        self.tick = tick
        self.c_bid = self.c_bqty = self.c_ask = self.c_aqty = 0.0
        self.c_T = self.c_mono = 0.0
        self.u_bid = self.u_bqty = self.u_ask = self.u_aqty = 0.0
        self.u_T = self.u_mono = 0.0
        self.basis60 = 0.0
        self.basis300 = 0.0
        self.last_basis_mono = 0.0
        self.first_pair_mono = 0.0
        self.pair_updates = 0
        self.active_ep = {"BUY_USDC": None, "SELL_USDC": None}
        self.last_trig_mono = {"BUY_USDC": 0.0, "SELL_USDC": 0.0}

    def ready(self, mono_ms: float, warmup_ms: float) -> bool:
        if self.c_bid <= 0.0 or self.u_bid <= 0.0:
            return False
        if abs(self.c_mono - self.u_mono) > 60000.0:
            return False
        return self.pair_updates >= 10 and (mono_ms - self.first_pair_mono) >= warmup_ms

    def update_basis(self, mono_ms: float) -> None:
        if self.c_bid <= 0.0 or self.u_bid <= 0.0:
            return
        c_mid = 0.5 * (self.c_bid + self.c_ask)
        u_mid = 0.5 * (self.u_bid + self.u_ask)
        raw_bp = (c_mid / u_mid - 1.0) * 1e4
        self.pair_updates += 1
        if self.first_pair_mono == 0.0:
            self.first_pair_mono = mono_ms
            self.last_basis_mono = mono_ms
            self.basis60 = raw_bp
            self.basis300 = raw_bp
            return
        dt_s = max(0.0, (mono_ms - self.last_basis_mono) * 1e-3)
        self.last_basis_mono = mono_ms
        if dt_s <= 0.0:
            return
        # Winsorized innovation prevents transient dislocation spikes from polluting baseline
        diff60 = max(-10.0, min(10.0, raw_bp - self.basis60))
        self.basis60 += (1.0 - math.exp(-dt_s / 60.0)) * diff60
        diff300 = max(-10.0, min(10.0, raw_bp - self.basis300))
        self.basis300 += (1.0 - math.exp(-dt_s / 300.0)) * diff300

    def edges(self) -> tuple[float, float, float, float, float, float, float, float]:
        adj = 1.0 + self.basis60 * 1e-4
        u_fb = self.u_bid * adj
        u_fa = self.u_ask * adj
        tb = (u_fb - self.c_ask) / self.c_ask * 1e4
        mb = (u_fb - self.c_bid) / self.c_bid * 1e4
        mt_b = (self.u_bid - self.c_bid) / self.c_bid * 1e4
        tt_b = (self.u_bid - self.c_ask) / self.c_ask * 1e4
        ts = (self.c_bid - u_fa) / self.c_bid * 1e4
        ms = (self.c_ask - u_fa) / self.c_ask * 1e4
        mt_s = (self.c_ask - self.u_ask) / self.c_ask * 1e4
        tt_s = (self.c_bid - self.u_ask) / self.c_bid * 1e4
        return tb, mb, mt_b, tt_b, ts, ms, mt_s, tt_s


class EventRecord:
    __slots__ = (
        "eid", "ts_utc", "t0_mono", "base", "side", "kind", "trigger_leg",
        "basis60_bp", "basis300_bp", "taker_bp", "maker_bp", "raw_mt_bp", "raw_tt_bp",
        "c_bid0", "c_ask0", "c_mid0", "u_bid0", "u_ask0", "u_mid0",
        "c_spread_bp", "u_spread_bp", "c_top_usd", "u_top_usd",
        "lag_c_ms", "lag_u_ms", "proc_us",
        "peak_taker_bp", "peak_maker_bp", "closed_mono",
        "maker_filled_500ms", "maker_filled_2000ms", "maker_fill_ms",
        "snaps",
    )

    def __init__(self, eid: int, t0_mono: float, p: PairState, side: str, kind: str,
                 trigger_leg: str, taker_bp: float, maker_bp: float, raw_mt_bp: float,
                 raw_tt_bp: float, lag_c_ms: float, lag_u_ms: float, proc_us: float):
        self.eid = eid
        self.ts_utc = utc_iso()
        self.t0_mono = t0_mono
        self.base = p.base
        self.side = side
        self.kind = kind
        self.trigger_leg = trigger_leg
        self.basis60_bp = round(p.basis60, 3)
        self.basis300_bp = round(p.basis300, 3)
        self.taker_bp = round(taker_bp, 3)
        self.maker_bp = round(maker_bp, 3)
        self.raw_mt_bp = round(raw_mt_bp, 3)
        self.raw_tt_bp = round(raw_tt_bp, 3)
        self.c_bid0 = p.c_bid
        self.c_ask0 = p.c_ask
        self.c_mid0 = 0.5 * (p.c_bid + p.c_ask)
        self.u_bid0 = p.u_bid
        self.u_ask0 = p.u_ask
        self.u_mid0 = 0.5 * (p.u_bid + p.u_ask)
        self.c_spread_bp = round((p.c_ask - p.c_bid) / self.c_mid0 * 1e4, 3)
        self.u_spread_bp = round((p.u_ask - p.u_bid) / self.u_mid0 * 1e4, 3)
        if side == "BUY_USDC":
            self.c_top_usd = round(p.c_ask * p.c_aqty, 2)
            self.u_top_usd = round(p.u_bid * p.u_bqty, 2)
        else:
            self.c_top_usd = round(p.c_bid * p.c_bqty, 2)
            self.u_top_usd = round(p.u_ask * p.u_aqty, 2)
        self.lag_c_ms = round(lag_c_ms, 3)
        self.lag_u_ms = round(lag_u_ms, 3)
        self.proc_us = round(proc_us, 1)
        self.peak_taker_bp = taker_bp
        self.peak_maker_bp = maker_bp
        self.closed_mono = 0.0
        self.maker_filled_500ms = False
        self.maker_filled_2000ms = False
        self.maker_fill_ms = None
        self.snaps = {}

    def on_usdc_tick(self, mono_ms: float, c_bid: float, c_ask: float) -> None:
        if self.maker_fill_ms is not None:
            return
        dt = mono_ms - self.t0_mono
        if dt > 2000.0:
            return
        filled = (c_ask <= self.c_bid0 or c_bid < self.c_bid0) if self.side == "BUY_USDC" else (c_bid >= self.c_ask0 or c_ask > self.c_ask0)
        if filled:
            self.maker_fill_ms = round(dt, 2)
            if dt <= 500.0:
                self.maker_filled_500ms = True
            self.maker_filled_2000ms = True

    def to_dict(self) -> dict:
        s = 1.0 if self.side == "BUY_USDC" else -1.0
        dur_ms = round((self.closed_mono - self.t0_mono), 2) if self.closed_mono > 0.0 else 10000.0

        def entry_stats(lat_ms: int) -> dict:
            sn = self.snaps.get(lat_ms)
            if not sn:
                return {}
            ep = sn["c_ask"] if s > 0 else sn["c_bid"]
            ref0 = self.c_ask0 if s > 0 else self.c_bid0
            adv_slip = round(s * (ep - ref0) / ref0 * 1e4, 3)
            out = {
                "edge_bp": sn["taker_bp"],
                "maker_edge_bp": sn["maker_bp"],
                "adv_slip_bp": adv_slip,
                "entry_px": ep,
            }
            for h in (200, 1000, 3000, 10000):
                sh = self.snaps.get(h)
                if not sh or ep <= 0.0:
                    continue
                if s > 0:
                    tm = (sh["c_ask"] - ep) / ep * 1e4 - 5.0
                    tt = (sh["c_bid"] - ep) / ep * 1e4 - 10.0
                else:
                    tm = (ep - sh["c_bid"]) / ep * 1e4 - 5.0
                    tt = (ep - sh["c_ask"]) / ep * 1e4 - 10.0
                tmid = s * (sh["c_mid"] - ep) / ep * 1e4 - 5.0
                out[f"tm_{h}ms_bp"] = round(tm, 3)
                out[f"tmid_{h}ms_bp"] = round(tmid, 3)
                out[f"tt_{h}ms_bp"] = round(tt, 3)
            return out

        s3 = self.snaps.get(3000)
        usdc_catchup_3s = round(s * (s3["c_mid"] - self.c_mid0) / self.c_mid0 * 1e4, 3) if s3 else None
        usdt_drift_3s = round(s * (s3["u_mid"] - self.u_mid0) / self.u_mid0 * 1e4, 3) if s3 else None

        # Conservative maker-in (0bp) + maker-out (0bp) / taker-out (-5bp) at 3s
        mm_3s = mt_3s = None
        if self.maker_filled_2000ms and s3:
            if s > 0:
                mm_3s = round((s3["c_ask"] - self.c_bid0) / self.c_bid0 * 1e4, 3)
                mt_3s = round((s3["c_bid"] - self.c_bid0) / self.c_bid0 * 1e4 - 5.0, 3)
            else:
                mm_3s = round((self.c_ask0 - s3["c_bid"]) / self.c_ask0 * 1e4, 3)
                mt_3s = round((self.c_ask0 - s3["c_ask"]) / self.c_ask0 * 1e4 - 5.0, 3)

        return {
            "eid": self.eid,
            "ts_utc": self.ts_utc,
            "base": self.base,
            "side": self.side,
            "kind": self.kind,
            "trigger_leg": self.trigger_leg,
            "basis60_bp": self.basis60_bp,
            "basis300_bp": self.basis300_bp,
            "taker_bp": self.taker_bp,
            "maker_bp": self.maker_bp,
            "raw_mt_bp": self.raw_mt_bp,
            "raw_tt_bp": self.raw_tt_bp,
            "peak_taker_bp": round(self.peak_taker_bp, 3),
            "peak_maker_bp": round(self.peak_maker_bp, 3),
            "duration_ms": dur_ms,
            "c_spread_bp": self.c_spread_bp,
            "u_spread_bp": self.u_spread_bp,
            "c_top_usd": self.c_top_usd,
            "u_top_usd": self.u_top_usd,
            "lag_c_ms": self.lag_c_ms,
            "lag_u_ms": self.lag_u_ms,
            "proc_us": self.proc_us,
            "maker_fill_ms": self.maker_fill_ms,
            "maker_filled_500ms": self.maker_filled_500ms,
            "maker_filled_2000ms": self.maker_filled_2000ms,
            "mm_3s_bp": mm_3s,
            "mt_3s_bp": mt_3s,
            "usdc_catchup_3s_bp": usdc_catchup_3s,
            "usdt_drift_3s_bp": usdt_drift_3s,
            "lat2": entry_stats(2),
            "lat5": entry_stats(5),
            "lat10": entry_stats(10),
        }


class ProbeRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.bases, ticks = fetch_paired_bases()
        self.pairs = {b: PairState(b, ticks.get(b, 0.0)) for b in self.bases}
        self.sym_map = {}
        for b in self.bases:
            self.sym_map[f"{b}USDC"] = (b, True)
            self.sym_map[f"{b}USDT"] = (b, False)

        self.start_utc = utc_iso()
        self.start_mono = time.monotonic() * 1000.0
        self.stop_event = asyncio.Event()
        self.heap: list[tuple[float, int, int, EventRecord]] = []
        self.open_events: dict[str, list[EventRecord]] = defaultdict(list)
        self.next_eid = 1
        self.reconnects = 0
        self.total_msgs = 0
        self.win_msgs = 0
        self.win_lags = deque(maxlen=20000)
        self.win_procs = deque(maxlen=20000)
        self.completed_total = 0
        self.disk_paused = False

        # In-memory rolling aggregator for fast summary_latest.json
        self.by_sym_counts = defaultdict(lambda: {"total": 0, "t5": 0, "t8": 0, "t12": 0, "m8": 0, "raw_mt6": 0})
        self.taker_buckets = {thr: [] for thr in (4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0)}
        self.maker_buckets = {thr: [] for thr in (6.0, 8.0, 10.0, 12.0)}
        self.raw_cross_6_cnt = 0
        self.raw_tt_10_cnt = 0
        self.trig_leg_counts = defaultdict(int)

        self.events_fp = open(self.out_dir / "events.jsonl", "a", encoding="utf-8", buffering=1)
        self.health_fp = open(self.out_dir / "health.jsonl", "a", encoding="utf-8", buffering=1)

    def _disk_free_mb(self) -> float:
        return shutil.disk_usage(self.out_dir).free / (1024 * 1024)

    def _rss_mb(self) -> float:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    def _finalize_event(self, ev: EventRecord) -> None:
        d = ev.to_dict()
        self.completed_total += 1
        self.trig_leg_counts[f"{ev.kind}:{ev.trigger_leg}"] += 1

        sc = self.by_sym_counts[ev.base]
        sc["total"] += 1
        if ev.taker_bp >= 5.0:
            sc["t5"] += 1
        if ev.taker_bp >= 8.0:
            sc["t8"] += 1
        if ev.taker_bp >= 12.0:
            sc["t12"] += 1
        if ev.maker_bp >= 8.0:
            sc["m8"] += 1
        if ev.raw_mt_bp >= 6.0:
            sc["raw_mt6"] += 1
            self.raw_cross_6_cnt += 1
        if ev.raw_tt_bp >= 10.0:
            self.raw_tt_10_cnt += 1

        l2 = d["lat2"]
        l5 = d["lat5"]
        compact = (
            d["duration_ms"],
            l2.get("edge_bp", -99.0),
            l5.get("edge_bp", -99.0),
            l2.get("tm_3000ms_bp", 0.0),
            l2.get("tmid_3000ms_bp", 0.0),
            l2.get("tt_3000ms_bp", 0.0),
            l5.get("tm_3000ms_bp", 0.0),
            d["usdc_catchup_3s_bp"] or 0.0,
            d["usdt_drift_3s_bp"] or 0.0,
            1 if d["c_top_usd"] >= 10.0 else 0,
            1 if ev.trigger_leg == "USDT" else 0,
        )
        for thr, arr in self.taker_buckets.items():
            if ev.taker_bp >= thr and len(arr) < 100000:
                arr.append(compact)

        mcompact = (
            d["duration_ms"],
            1 if d["maker_filled_500ms"] else 0,
            1 if d["maker_filled_2000ms"] else 0,
            d["mm_3s_bp"] if d["mm_3s_bp"] is not None else float("nan"),
            d["mt_3s_bp"] if d["mt_3s_bp"] is not None else float("nan"),
        )
        for thr, arr in self.maker_buckets.items():
            if ev.maker_bp >= thr and len(arr) < 100000:
                arr.append(mcompact)

        if not self.disk_paused:
            if self.completed_total % 200 == 0 and self._disk_free_mb() < 1024.0:
                self.disk_paused = True
                print("[warn] free disk < 1024MB, pausing events.jsonl writes", file=sys.stderr, flush=True)
            else:
                self.events_fp.write(json_dumps(d) + "\n")

        # Cleanup open_events list
        lst = self.open_events[ev.base]
        try:
            lst.remove(ev)
        except ValueError:
            pass
        p = self.pairs[ev.base]
        if p.active_ep.get(ev.side) is ev:
            p.active_ep[ev.side] = None

    def _build_summary(self) -> dict:
        elapsed_h = max(1e-6, (time.monotonic() * 1000.0 - self.start_mono) / 3_600_000.0)
        taker_stats = {}
        for thr, arr in self.taker_buckets.items():
            n = len(arr)
            if n == 0:
                taker_stats[f">={thr:.0f}bp"] = {"n": 0}
                continue
            durs = [x[0] for x in arr]
            s2 = sum(1 for x in arr if x[1] >= 4.0) / n
            s5 = sum(1 for x in arr if x[2] >= 4.0) / n
            tm3_2 = [x[3] for x in arr]
            tmid3_2 = [x[4] for x in arr]
            tt3_2 = [x[5] for x in arr]
            tm3_5 = [x[6] for x in arr]
            catch = [x[7] for x in arr]
            udrift = [x[8] for x in arr]
            fit10 = sum(x[9] for x in arr) / n
            usdt_lead = sum(x[10] for x in arr) / n
            taker_stats[f">={thr:.0f}bp"] = {
                "n": n,
                "per_hour": round(n / elapsed_h, 1),
                "usdt_led_pct": round(usdt_lead * 100, 1),
                "top_ge_10usd_pct": round(fit10 * 100, 1),
                "dur_p50_ms": pct(durs, 0.5),
                "dur_p90_ms": pct(durs, 0.9),
                "survive_2ms_ge4bp_pct": round(s2 * 100, 1),
                "survive_5ms_ge4bp_pct": round(s5 * 100, 1),
                "lat2_tm3s_mean_bp": round(sum(tm3_2) / n, 2),
                "lat2_tm3s_p50_bp": pct(tm3_2, 0.5),
                "lat2_tmid3s_mean_bp": round(sum(tmid3_2) / n, 2),
                "lat2_tt3s_mean_bp": round(sum(tt3_2) / n, 2),
                "lat5_tm3s_mean_bp": round(sum(tm3_5) / n, 2),
                "usdc_catchup3s_mean_bp": round(sum(catch) / n, 2),
                "usdt_drift3s_mean_bp": round(sum(udrift) / n, 2),
            }

        maker_stats = {}
        for thr, arr in self.maker_buckets.items():
            n = len(arr)
            if n == 0:
                maker_stats[f">={thr:.0f}bp"] = {"n": 0}
                continue
            f500 = sum(x[1] for x in arr) / n
            f2000 = sum(x[2] for x in arr) / n
            mm = [x[3] for x in arr if not math.isnan(x[3])]
            mt = [x[4] for x in arr if not math.isnan(x[4])]
            maker_stats[f">={thr:.0f}bp"] = {
                "n": n,
                "per_hour": round(n / elapsed_h, 1),
                "fill_500ms_pct": round(f500 * 100, 1),
                "fill_2000ms_pct": round(f2000 * 100, 1),
                "filled_n": len(mm),
                "filled_mm3s_mean_bp": round(sum(mm) / len(mm), 2) if mm else None,
                "filled_mt3s_mean_bp": round(sum(mt) / len(mt), 2) if mt else None,
            }

        top_syms = sorted(
            ((b, v) for b, v in self.by_sym_counts.items()),
            key=lambda kv: (kv[1]["t8"], kv[1]["t5"], kv[1]["total"]),
            reverse=True,
        )[:20]

        active_pairs = sum(1 for p in self.pairs.values() if p.c_bid > 0 and p.u_bid > 0)
        return {
            "updated_utc": utc_iso(),
            "start_utc": self.start_utc,
            "elapsed_hours": round(elapsed_h, 3),
            "configured_pairs": len(self.bases),
            "active_pairs": active_pairs,
            "total_msgs": self.total_msgs,
            "reconnects": self.reconnects,
            "completed_events": self.completed_total,
            "trigger_legs": dict(self.trig_leg_counts),
            "raw_cross_mt_ge6bp": self.raw_cross_6_cnt,
            "raw_cross_tt_ge10bp": self.raw_tt_10_cnt,
            "disk_free_mb": round(self._disk_free_mb(), 1),
            "rss_mb": round(self._rss_mb(), 1),
            "taker_signal_stats": taker_stats,
            "maker_signal_stats": maker_stats,
            "top_symbols": {b: v for b, v in top_syms},
        }

    def write_summary(self) -> None:
        tmp = self.out_dir / "summary_latest.json.tmp"
        dst = self.out_dir / "summary_latest.json"
        tmp.write_text(json_dumps(self._build_summary()), encoding="utf-8")
        os.replace(tmp, dst)

    async def timer_loop(self) -> None:
        while not self.stop_event.is_set():
            now = time.monotonic() * 1000.0
            while self.heap and self.heap[0][0] <= now:
                _, _, h_ms, ev = heapq.heappop(self.heap)
                p = self.pairs[ev.base]
                tb, mb, _, _, ts, ms, _, _ = p.edges()
                is_buy = ev.side == "BUY_USDC"
                ev.snaps[h_ms] = {
                    "c_bid": p.c_bid,
                    "c_ask": p.c_ask,
                    "c_mid": 0.5 * (p.c_bid + p.c_ask),
                    "u_mid": 0.5 * (p.u_bid + p.u_ask),
                    "taker_bp": round(tb if is_buy else ts, 3),
                    "maker_bp": round(mb if is_buy else ms, 3),
                }
                if h_ms == HORIZONS_MS[-1]:
                    self._finalize_event(ev)
            if self.heap:
                wait_s = max(0.001, min(0.05, (self.heap[0][0] - time.monotonic() * 1000.0) * 1e-3))
            else:
                wait_s = 0.05
            await asyncio.sleep(wait_s)

    async def health_loop(self) -> None:
        last_gc = time.monotonic()
        last_health = time.monotonic()
        while not self.stop_event.is_set():
            await asyncio.sleep(5.0)
            now_s = time.monotonic()
            if now_s - last_gc >= 5.0:
                gc.collect(0)
                last_gc = now_s
            if now_s - last_health >= 60.0:
                dt = now_s - last_health
                last_health = now_s
                lags = list(self.win_lags)
                procs = list(self.win_procs)
                self.win_lags.clear()
                self.win_procs.clear()
                mps = round(self.win_msgs / max(1.0, dt), 1)
                self.win_msgs = 0
                row = {
                    "ts_utc": utc_iso(),
                    "mps": mps,
                    "active_pairs": sum(1 for p in self.pairs.values() if p.c_bid > 0 and p.u_bid > 0),
                    "events_done": self.completed_total,
                    "open_events": sum(len(v) for v in self.open_events.values()),
                    "lag_ms_p50": pct(lags, 0.5),
                    "lag_ms_p95": pct(lags, 0.95),
                    "lag_ms_p99": pct(lags, 0.99),
                    "proc_us_p50": pct(procs, 0.5),
                    "proc_us_p99": pct(procs, 0.99),
                    "reconnects": self.reconnects,
                    "disk_free_mb": round(self._disk_free_mb(), 1),
                    "rss_mb": round(self._rss_mb(), 1),
                }
                self.health_fp.write(json_dumps(row) + "\n")
                self.write_summary()
                if self.args.duration_hours > 0 and (now_s * 1000.0 - self.start_mono) >= self.args.duration_hours * 3_600_000.0:
                    self.stop_event.set()

    def handle_msg(self, raw) -> None:
        t_enter = time.perf_counter_ns()
        obj = json_loads(raw)
        d = obj.get("data")
        if not d:
            return
        sym = d.get("s")
        meta = self.sym_map.get(sym)
        if not meta:
            return
        base, is_usdc = meta
        p = self.pairs[base]
        bid = float(d["b"])
        bqty = float(d["B"])
        ask = float(d["a"])
        aqty = float(d["A"])
        exch_T = float(d.get("T") or d.get("E") or 0.0)
        now_wall_ms = time.time() * 1000.0
        mono_ms = time.monotonic() * 1000.0

        self.total_msgs += 1
        self.win_msgs += 1
        lag_ms = now_wall_ms - exch_T if exch_T > 0.0 else 0.0
        if -50.0 < lag_ms < 10000.0:
            self.win_lags.append(lag_ms)

        if is_usdc:
            p.c_bid, p.c_bqty, p.c_ask, p.c_aqty, p.c_T, p.c_mono = bid, bqty, ask, aqty, exch_T, mono_ms
            for ev in self.open_events[base]:
                ev.on_usdc_tick(mono_ms, bid, ask)
        else:
            p.u_bid, p.u_bqty, p.u_ask, p.u_aqty, p.u_T, p.u_mono = bid, bqty, ask, aqty, exch_T, mono_ms

        p.update_basis(mono_ms)
        if not p.ready(mono_ms, self.args.warmup_seconds * 1000.0):
            return

        tb, mb, mt_b, tt_b, ts, ms, mt_s, tt_s = p.edges()
        trig_leg = "USDC" if is_usdc else "USDT"
        proc_us = (time.perf_counter_ns() - t_enter) * 1e-3
        self.win_procs.append(proc_us)

        for side, t_bp, m_bp, r_mt, r_tt in (
            ("BUY_USDC", tb, mb, mt_b, tt_b),
            ("SELL_USDC", ts, ms, mt_s, tt_s),
        ):
            ep = p.active_ep[side]
            if ep is not None:
                if t_bp > ep.peak_taker_bp:
                    ep.peak_taker_bp = t_bp
                if m_bp > ep.peak_maker_bp:
                    ep.peak_maker_bp = m_bp
                metric = t_bp if ep.kind == "TAKER" else m_bp
                if ep.closed_mono == 0.0 and metric < 2.0:
                    ep.closed_mono = mono_ms
                if ep.closed_mono > 0.0 and metric < 1.5 and (mono_ms - ep.t0_mono) >= 2000.0:
                    p.active_ep[side] = None
                continue

            if (mono_ms - p.last_trig_mono[side]) < 2000.0:
                continue

            kind = None
            if t_bp >= self.args.taker_min_bp:
                kind = "TAKER"
            elif m_bp >= self.args.maker_min_bp:
                kind = "MAKER"
            if kind is None:
                continue

            eid = self.next_eid
            self.next_eid += 1
            ev = EventRecord(
                eid, mono_ms, p, side, kind, trig_leg,
                t_bp, m_bp, r_mt, r_tt,
                now_wall_ms - p.c_T, now_wall_ms - p.u_T, proc_us,
            )
            p.active_ep[side] = ev
            p.last_trig_mono[side] = mono_ms
            self.open_events[base].append(ev)
            for h_ms in HORIZONS_MS:
                heapq.heappush(self.heap, (mono_ms + h_ms, eid, h_ms, ev))

    async def ws_loop(self) -> None:
        streams = []
        for b in self.bases:
            streams.append(f"{b.lower()}usdc@bookTicker")
            streams.append(f"{b.lower()}usdt@bookTicker")
        url = "wss://fstream.binance.com/stream?streams=" + "/".join(streams)
        backoff = 1.0
        while not self.stop_event.is_set():
            try:
                async with websockets.connect(
                    url, ping_interval=20, ping_timeout=20, max_queue=4096, close_timeout=5
                ) as ws:
                    backoff = 1.0
                    print(f"[info] {utc_iso()} connected to {len(streams)} streams ({len(self.bases)} pairs)", flush=True)
                    while not self.stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except asyncio.TimeoutError:
                            continue
                        self.handle_msg(raw)
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                self.reconnects += 1
                print(f"[warn] {utc_iso()} ws error ({exc}); reconnecting in {backoff:.1f}s", file=sys.stderr, flush=True)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)

    async def run(self) -> None:
        gc.disable()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:
                pass
        tasks = [
            asyncio.create_task(self.ws_loop()),
            asyncio.create_task(self.timer_loop()),
            asyncio.create_task(self.health_loop()),
        ]
        await self.stop_event.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.write_summary()
        self.events_fp.close()
        self.health_fp.close()
        print(f"[info] {utc_iso()} clean shutdown; completed_events={self.completed_total}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="40-pair USDC vs USDT perpetual spread dislocation probe")
    ap.add_argument("--out-dir", default="/opt/spread_probe/data/latest")
    ap.add_argument("--warmup-seconds", type=float, default=60.0)
    ap.add_argument("--taker-min-bp", type=float, default=4.0)
    ap.add_argument("--maker-min-bp", type=float, default=6.0)
    ap.add_argument("--duration-hours", type=float, default=24.0, help="0 = run indefinitely")
    args = ap.parse_args()
    asyncio.run(ProbeRunner(args).run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
