#!/usr/bin/env python3
"""Gate 0 v2.2 Closed-Loop Shadow Simulator runner (0 API keys, 0 real orders).

Subscribes to 25 Binance Futures /public/stream feeds over 2 dual-track WS connections
(17 bookTicker + 8 *usdc@trade for the 8-coin Golden Basket + BTCUSDT) and records
compressed raw_stream.jsonl.gz for deterministic offline replay.
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import gzip
import os
import resource
import shutil
import signal
import socket
import sys
import time
import urllib.request
from collections import deque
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

from shadow_engine import (
    BTC_TOX_BP, BTC_TOX_CD_MS, FALLBACK_TICKS, PIT_CONFIGS, TARGET_BASES,
    USDT_TOX_BP, USDT_TOX_CD_MS, PairMarket, ReturnWindow, ShadowAccount,
    pct, tick_decimals, utc_iso,
)


def fetch_ticks(bases: tuple[str, ...]) -> dict[str, tuple[float, int]]:
    ticks = {b: FALLBACK_TICKS[b] for b in bases}
    try:
        raw = urllib.request.urlopen("https://fapi.binance.com/fapi/v1/exchangeInfo", timeout=10).read()
        info = json_loads(raw)
        wanted = {f"{b}USDC": b for b in bases}
        for sym in info.get("symbols", []):
            base = wanted.get(sym.get("symbol"))
            if not base:
                continue
            for flt in sym.get("filters", []):
                if flt.get("filterType") == "PRICE_FILTER":
                    ticks[base] = float(flt["tickSize"])
                    break
    except Exception as exc:
        print(f"[warn] exchangeInfo failed ({exc}); using fallback ticks", file=sys.stderr, flush=True)
    return {b: (ticks[b], tick_decimals(ticks[b])) for b in bases}


class Gate0Runner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out_dir = Path(args.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ticks = fetch_ticks(TARGET_BASES)
        self.markets = {b: PairMarket(b, ticks[b][0], ticks[b][1]) for b in TARGET_BASES}
        self.sym_map = {}
        for b in TARGET_BASES:
            self.sym_map[f"{b}USDC"] = (b, True)
            self.sym_map[f"{b}USDT"] = (b, False)

        self.btc_win = ReturnWindow(2000.0)
        self.btc_ret_2s = 0.0
        self.btc_ban_buy = 0.0
        self.btc_ban_sell = 0.0

        self.last_u: dict[str, int] = {}
        self.last_trade_id: dict[str, int] = {}
        self.seen_streams: set[str] = set()
        self.seen_trade_streams: set[str] = set()
        self.win_seen_streams: set[str] = set()
        self.win_seen_trade_streams: set[str] = set()
        self.win_track_wins = [0, 0]
        self.last_win_streams: int | None = None
        self.track_wins = [0, 0]
        self.dedup_dropped = 0
        self.reconnects = [0, 0]
        self.total_msgs = 0
        self.usdc_trades = 0
        self.raw_written = 0
        self.win_msgs = 0
        self.win_lags = deque(maxlen=20000)
        self.win_procs = deque(maxlen=20000)

        self.start_utc = utc_iso()
        self.start_mono = time.monotonic() * 1000.0
        self.stop_event = asyncio.Event()
        self.disk_paused = False
        self.written_cycles = 0

        self.raw_gz_path = self.out_dir / "raw_stream.jsonl.gz"
        self.raw_gz = gzip.open(self.raw_gz_path, "at", encoding="utf-8", compresslevel=6)
        self.cycles_fp = open(self.out_dir / "cycles.jsonl", "a", encoding="utf-8", buffering=1)
        self.health_fp = open(self.out_dir / "health.jsonl", "a", encoding="utf-8", buffering=1)
        self.accounts = [
            ShadowAccount(name, pit, safe, self.markets, self._write_cycle, enable_s3a, enable_vac)
            for name, pit, safe, enable_s3a, enable_vac in PIT_CONFIGS
        ]

    def _disk_free_mb(self) -> float:
        return shutil.disk_usage(self.out_dir).free / (1024 * 1024)

    def _rss_mb(self) -> float:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    def _raw_gz_mb(self) -> float:
        try:
            return round(self.raw_gz_path.stat().st_size / (1024 * 1024), 2)
        except OSError:
            return 0.0

    def _record_raw(self, arr: list) -> None:
        if self.disk_paused:
            return
        self.raw_written += 1
        if self.raw_written % 5000 == 0 and self._disk_free_mb() < 1024.0:
            self.disk_paused = True
            print("[warn] free disk < 1024MB, pausing raw & cycles writes", file=sys.stderr, flush=True)
            return
        self.raw_gz.write(json_dumps(arr) + "\n")

    def _write_cycle(self, rec: dict) -> None:
        self.written_cycles += 1
        if not self.disk_paused:
            if self.written_cycles % 100 == 0 and self._disk_free_mb() < 1024.0:
                self.disk_paused = True
                print("[warn] free disk < 1024MB, pausing writes", file=sys.stderr, flush=True)
            else:
                self.cycles_fp.write(json_dumps(rec) + "\n")

    def write_summary(self) -> None:
        elapsed_h = max(1e-6, (time.monotonic() * 1000.0 - self.start_mono) / 3_600_000.0)
        obj = {
            "updated_utc": utc_iso(),
            "start_utc": self.start_utc,
            "elapsed_hours": round(elapsed_h, 3),
            "active_streams": self.last_win_streams if self.last_win_streams is not None else len(self.seen_streams),
            "ever_seen_streams": len(self.seen_streams),
            "expected_streams": len(TARGET_BASES) * 2 + 1,
            "active_trade_streams": len(self.seen_trade_streams),
            "total_unique_msgs": self.total_msgs,
            "usdc_trades": self.usdc_trades,
            "dedup_dropped": self.dedup_dropped,
            "track_wins": {"track0": self.track_wins[0], "track1": self.track_wins[1]},
            "reconnects": {"track0": self.reconnects[0], "track1": self.reconnects[1]},
            "raw_gz_mb": self._raw_gz_mb(),
            "disk_free_mb": round(self._disk_free_mb(), 1),
            "rss_mb": round(self._rss_mb(), 1),
            "accounts": {acc.name: acc.summary_dict(elapsed_h) for acc in self.accounts},
        }
        tmp = self.out_dir / "summary_latest.json.tmp"
        dst = self.out_dir / "summary_latest.json"
        tmp.write_text(json_dumps(obj), encoding="utf-8")
        os.replace(tmp, dst)

    def handle_msg(self, track_id: int, raw) -> None:
        t_enter = time.perf_counter_ns()
        obj = json_loads(raw)
        d = obj.get("data")
        if not d:
            return
        sym = d.get("s")
        if not sym:
            return

        now_wall_ms = time.time() * 1000.0
        mono_ms = time.monotonic() * 1000.0
        exch_T = float(d.get("T") or d.get("E") or 0.0)

        if d.get("e") == "trade":
            tid = int(d.get("t", 0))
            if tid <= self.last_trade_id.get(sym, 0):
                self.dedup_dropped += 1
                return
            self.last_trade_id[sym] = tid
            self.seen_trade_streams.add(sym)
            self.win_seen_trade_streams.add(sym)
            self.track_wins[track_id] += 1
            self.win_track_wins[track_id] += 1
            self.usdc_trades += 1
            self.win_msgs += 1
            if exch_T > 0.0:
                lag = now_wall_ms - exch_T
                if -50.0 < lag < 10000.0:
                    self.win_lags.append(lag)

            is_bm = bool(d["m"])
            self._record_raw([round(mono_ms, 3), round(now_wall_ms, 3), "T", sym, tid, int(exch_T), d["p"], d["q"], 1 if is_bm else 0])
            meta = self.sym_map.get(sym)
            if meta and meta[1]:
                base = meta[0]
                pm = self.markets[base]
                if exch_T > pm.t_T:
                    pm.t_T = exch_T
                px = float(d["p"])
                for acc in self.accounts:
                    acc.on_trade(base, px, is_bm, exch_T, mono_ms, self.btc_ret_2s)
            self.win_procs.append((time.perf_counter_ns() - t_enter) * 1e-3)
            return

        if "b" not in d:
            return
        u = int(d.get("u", 0))
        if u <= self.last_u.get(sym, 0):
            self.dedup_dropped += 1
            return
        self.last_u[sym] = u
        self.seen_streams.add(sym)
        self.win_seen_streams.add(sym)
        self.track_wins[track_id] += 1
        self.win_track_wins[track_id] += 1
        self.total_msgs += 1
        self.win_msgs += 1
        if exch_T > 0.0:
            lag = now_wall_ms - exch_T
            if -50.0 < lag < 10000.0:
                self.win_lags.append(lag)

        self._record_raw([round(mono_ms, 3), round(now_wall_ms, 3), "B", sym, u, int(exch_T), d["b"], d["B"], d["a"], d["A"]])
        bid, bqty, ask, aqty = float(d["b"]), float(d["B"]), float(d["a"]), float(d["A"])

        if sym == "BTCUSDT":
            self.btc_ret_2s = self.btc_win.push(mono_ms, 0.5 * (bid + ask))
            if self.btc_ret_2s <= -BTC_TOX_BP:
                self.btc_ban_buy = max(self.btc_ban_buy, mono_ms + BTC_TOX_CD_MS)
                for acc in self.accounts:
                    acc.on_btc_toxic(mono_ms, self.btc_ret_2s)
            elif self.btc_ret_2s >= BTC_TOX_BP:
                self.btc_ban_sell = max(self.btc_ban_sell, mono_ms + BTC_TOX_CD_MS)
                for acc in self.accounts:
                    acc.on_btc_toxic(mono_ms, self.btc_ret_2s)
            self.win_procs.append((time.perf_counter_ns() - t_enter) * 1e-3)
            return

        meta = self.sym_map.get(sym)
        if not meta:
            return
        base, is_usdc = meta
        for acc in self.accounts:
            acc.advance_time(mono_ms, base)

        pm = self.markets[base]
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

        warmup_ms = self.args.warmup_seconds * 1000.0
        for acc in self.accounts:
            acc.on_tick(base, is_usdc, mono_ms, warmup_ms, self.btc_ret_2s, self.btc_ban_buy, self.btc_ban_sell)
        self.win_procs.append((time.perf_counter_ns() - t_enter) * 1e-3)

    def _resolve_ips(self) -> list[str]:
        try:
            infos = socket.getaddrinfo("fstream.binance.com", 443, socket.AF_INET, socket.SOCK_STREAM)
            return list(dict.fromkeys(x[4][0] for x in infos))
        except Exception:
            return []

    async def ws_track(self, track_id: int, url: str) -> None:
        backoff = 1.0
        while not self.stop_event.is_set():
            ips = self._resolve_ips()
            target_ip = ips[track_id % len(ips)] if ips else None
            kwargs = {"ping_interval": 20, "ping_timeout": 20, "max_queue": 4096, "close_timeout": 5}
            if target_ip:
                kwargs["host"] = target_ip
                kwargs["server_hostname"] = "fstream.binance.com"
            try:
                async with websockets.connect(url, **kwargs) as ws:
                    backoff = 1.0
                    print(f"[info] {utc_iso()} track{track_id} connected (ip={target_ip or 'dns'})", flush=True)
                    while not self.stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except asyncio.TimeoutError:
                            continue
                        self.handle_msg(track_id, raw)
            except TypeError:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20, max_queue=4096, close_timeout=5) as ws:
                    backoff = 1.0
                    print(f"[info] {utc_iso()} track{track_id} connected (dns fallback)", flush=True)
                    while not self.stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
                        except asyncio.TimeoutError:
                            continue
                        self.handle_msg(track_id, raw)
            except Exception as exc:
                if self.stop_event.is_set():
                    break
                self.reconnects[track_id] += 1
                print(f"[warn] {utc_iso()} track{track_id} err ({exc}); retry {backoff:.1f}s", file=sys.stderr, flush=True)
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 2.0)

    async def timer_and_health_loop(self) -> None:
        last_gc = time.monotonic()
        last_health = time.monotonic()
        while not self.stop_event.is_set():
            await asyncio.sleep(0.01)
            mono_ms = time.monotonic() * 1000.0
            for acc in self.accounts:
                acc.on_timer(mono_ms)

            now_s = time.monotonic()
            if now_s - last_gc >= 5.0:
                gc.collect(0)
                last_gc = now_s
            if now_s - last_health >= 60.0:
                dt = now_s - last_health
                last_health = now_s
                self.raw_gz.flush()
                lags = list(self.win_lags)
                procs = list(self.win_procs)
                self.win_lags.clear()
                self.win_procs.clear()
                mps = round(self.win_msgs / max(1.0, dt), 1)
                self.win_msgs = 0
                w_streams = len(self.win_seen_streams)
                w_trades = len(self.win_seen_trade_streams)
                self.last_win_streams = w_streams
                self.win_seen_streams.clear()
                self.win_seen_trade_streams.clear()
                wt0, wt1 = self.win_track_wins
                self.win_track_wins = [0, 0]
                row = {
                    "ts_utc": utc_iso(), "mps": mps,
                    "active_streams": w_streams,
                    "ever_seen_streams": len(self.seen_streams),
                    "active_trade_streams": w_trades,
                    "dedup_dropped": self.dedup_dropped,
                    "win_track0_wins": wt0, "win_track1_wins": wt1,
                    "track0_wins": self.track_wins[0], "track1_wins": self.track_wins[1],
                    "usdc_trades": self.usdc_trades,
                    "lag_ms_p50": pct(lags, 0.5), "lag_ms_p95": pct(lags, 0.95), "lag_ms_p99": pct(lags, 0.99),
                    "proc_us_p50": pct(procs, 0.5), "proc_us_p99": pct(procs, 0.99),
                    "reconnects": sum(self.reconnects),
                    "cycles_by_acc": {a.name: a.cycles_total for a in self.accounts},
                    "raw_gz_mb": self._raw_gz_mb(),
                    "disk_free_mb": round(self._disk_free_mb(), 1),
                    "rss_mb": round(self._rss_mb(), 1),
                }
                self.health_fp.write(json_dumps(row) + "\n")
                self.write_summary()
                if self.args.duration_hours > 0 and (mono_ms - self.start_mono) >= self.args.duration_hours * 3_600_000.0:
                    self.stop_event.set()

    async def run(self) -> None:
        gc.disable()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, self.stop_event.set)
            except NotImplementedError:
                pass
        streams = ["btcusdt@bookTicker"] + [
            s for b in TARGET_BASES
            for s in (f"{b.lower()}usdc@bookTicker", f"{b.lower()}usdt@bookTicker", f"{b.lower()}usdc@trade")
        ]
        url = "wss://fstream.binance.com/public/stream?streams=" + "/".join(streams)
        print(f"[info] {utc_iso()} starting Gate0 v2.2 Golden-8 Shadow Sim ({len(streams)} streams x 2 dual-tracks, {len(self.accounts)} accounts, vacuum guard + raw tape enabled)", flush=True)
        tasks = [
            asyncio.create_task(self.ws_track(0, url)),
            asyncio.create_task(self.ws_track(1, url)),
            asyncio.create_task(self.timer_and_health_loop()),
        ]
        await self.stop_event.wait()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.raw_gz.flush()
        self.write_summary()
        self.raw_gz.close()
        self.cycles_fp.close()
        self.health_fp.close()
        print(f"[info] {utc_iso()} clean shutdown", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Gate 0 v2.2 Golden-8 Closed-Loop Shadow Simulator")
    ap.add_argument("--out-dir", default="/opt/spread_probe/data/shadow_gate0_golden8_20261201")
    ap.add_argument("--warmup-seconds", type=float, default=60.0)
    ap.add_argument("--duration-hours", type=float, default=0.0, help="0 = run indefinitely")
    args = ap.parse_args()
    asyncio.run(Gate0Runner(args).run())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
