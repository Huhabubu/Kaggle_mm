"""Gate 0 v2.2 Shadow Simulator core pricing, toxicity + vacuum guard, single-slot FSM, and 3-stage ExitManager.

Upgrades from v2.1:
- 8-Coin Golden Universe (ETHFI, TIA, HBAR, NEAR, HYPE, ENA, ARB, LTC) while preserving legacy ticks for replay.
- Order-Book Vacuum Guard (c_spread > 20bp, u_spread > max(1.8*tick_bp, 4.5bp), or |basis_dev| > 9bp) + 300ms S3B debounce.
- 6th control group pit_8bp_raw_ctrl (enable_vac_guard=False) to A/B test the Vacuum Guard live.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from datetime import datetime, timezone

TARGET_BASES = ("ETHFI", "TIA", "HBAR", "NEAR", "HYPE", "ENA", "ARB", "LTC")
FALLBACK_TICKS = {
    "ETHFI": 1e-4, "TIA": 1e-4, "HBAR": 1e-5, "NEAR": 1e-3,
    "HYPE": 1e-3, "ENA": 1e-5, "ARB": 1e-5, "LTC": 1e-2,
    "PNUT": 1e-5, "KAITO": 1e-4, "BOME": 1e-7, "BIO": 1e-5,
}
PIT_CONFIGS = (
    ("pit_6bp", 6.0, 3.5, True, True),
    ("pit_8bp", 8.0, 5.5, True, True),
    ("pit_10bp", 10.0, 7.5, True, True),
    ("pit_12bp", 12.0, 9.5, True, True),
    ("pit_8bp_calm_exit", 8.0, 5.5, False, True),
    ("pit_8bp_raw_ctrl", 8.0, 5.5, True, False),
)

WIRE_LAT_MS = 0.5
NOTIONAL_USD = 6.0
INIT_CAPITAL_USD = 11.3
MIN_USDC_SPREAD_BP = 6.0
MAX_USDC_SPREAD_BP = 20.0
MAX_USDT_SPREAD_BP_FLOOR = 4.5
MAX_USDT_SPREAD_TICK_MULT = 1.8
MAX_BASIS_DEV_BP = 9.0
S3B_MIN_HOLD_MS = 300.0
REPRICE_DRIFT_BP = 4.0
MIN_REQUOTE_MS = 1000.0
USDT_TOX_BP = 5.0
USDT_TOX_CD_MS = 5000.0
BTC_TOX_BP = 12.0
BTC_TOX_CD_MS = 10000.0
STAGE1_SEC = 10.0
STAGE1_MIN_PROFIT_BP = 3.0
STAGE2_SEC = 30.0
STAGE3A_LOSS_BP = -12.0
STAGE3A_REPRICE_MS = 1500.0
STAGE3B_LOSS_BP = -25.0
STAGE3B_TIMEOUT_SEC = 60.0
SYM_LOSS_CD_MS = 900_000.0
TAKER_FEE_BP = 5.0


def utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def pct(vals, q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return round(float(s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))]), 2)


def tick_decimals(tick: float) -> int:
    s = f"{tick:.12f}".rstrip("0")
    return len(s.split(".")[1]) if "." in s else 0


def floor_tick(px: float, tick: float, dec: int) -> float:
    return round(math.floor(px / tick + 1e-9) * tick, dec)


def ceil_tick(px: float, tick: float, dec: int) -> float:
    return round(math.ceil(px / tick - 1e-9) * tick, dec)


class ReturnWindow:
    __slots__ = ("dq", "win_ms")

    def __init__(self, win_ms: float = 2000.0):
        self.dq: deque[tuple[float, float]] = deque()
        self.win_ms = win_ms

    def push(self, mono_ms: float, mid: float) -> float:
        self.dq.append((mono_ms, mid))
        cutoff = mono_ms - self.win_ms
        while len(self.dq) > 1 and self.dq[1][0] <= cutoff:
            self.dq.popleft()
        old_ts, old_mid = self.dq[0]
        if old_mid <= 0.0 or (mono_ms - old_ts) < 200.0:
            return 0.0
        return (mid / old_mid - 1.0) * 1e4


class PairMarket:
    __slots__ = (
        "base", "tick", "dec",
        "c_bid", "c_bqty", "c_ask", "c_aqty", "c_mono", "c_T",
        "u_bid", "u_bqty", "u_ask", "u_aqty", "u_mono", "u_T", "t_T",
        "basis60", "last_basis_mono", "first_pair_mono", "pair_updates",
        "u_ret_win", "u_ret_2s", "ban_buy_until", "ban_sell_until",
    )

    def __init__(self, base: str, tick: float, dec: int):
        self.base, self.tick, self.dec = base, tick, dec
        self.c_bid = self.c_bqty = self.c_ask = self.c_aqty = self.c_mono = self.c_T = 0.0
        self.u_bid = self.u_bqty = self.u_ask = self.u_aqty = self.u_mono = self.u_T = self.t_T = 0.0
        self.basis60 = self.last_basis_mono = self.first_pair_mono = 0.0
        self.pair_updates = 0
        self.u_ret_win = ReturnWindow(2000.0)
        self.u_ret_2s = self.ban_buy_until = self.ban_sell_until = 0.0

    def latest_exch_T(self) -> float:
        return max(self.c_T, self.u_T, self.t_T)

    def update_basis(self, mono_ms: float) -> None:
        if self.c_bid <= 0.0 or self.u_bid <= 0.0:
            return
        c_mid = 0.5 * (self.c_bid + self.c_ask)
        u_mid = 0.5 * (self.u_bid + self.u_ask)
        raw_bp = (c_mid / u_mid - 1.0) * 1e4
        self.pair_updates += 1
        if self.first_pair_mono == 0.0:
            self.first_pair_mono = self.last_basis_mono = mono_ms
            self.basis60 = raw_bp
            return
        dt_s = max(0.0, (mono_ms - self.last_basis_mono) * 1e-3)
        self.last_basis_mono = mono_ms
        if dt_s > 0.0:
            diff = max(-10.0, min(10.0, raw_bp - self.basis60))
            self.basis60 += (1.0 - math.exp(-dt_s / 60.0)) * diff

    def ready(self, mono_ms: float, warmup_ms: float) -> bool:
        if self.c_bid <= 0.0 or self.u_bid <= 0.0:
            return False
        if (mono_ms - self.c_mono) > 5000.0 or (mono_ms - self.u_mono) > 5000.0:
            return False
        return self.pair_updates >= 20 and (mono_ms - self.first_pair_mono) >= warmup_ms

    def fair(self) -> tuple[float, float, float]:
        adj = 1.0 + self.basis60 * 1e-4
        return self.u_bid * adj, self.u_ask * adj, 0.5 * (self.u_bid + self.u_ask) * adj

    def c_spread_bp(self) -> float:
        mid = 0.5 * (self.c_bid + self.c_ask)
        return (self.c_ask - self.c_bid) / mid * 1e4 if mid > 0.0 else 0.0

    def u_spread_bp(self) -> float:
        mid = 0.5 * (self.u_bid + self.u_ask)
        return (self.u_ask - self.u_bid) / mid * 1e4 if mid > 0.0 else 0.0

    def basis_dev_bp(self) -> float:
        c_mid = 0.5 * (self.c_bid + self.c_ask)
        u_mid = 0.5 * (self.u_bid + self.u_ask)
        if c_mid <= 0.0 or u_mid <= 0.0:
            return 0.0
        return abs((c_mid / u_mid - 1.0) * 1e4 - self.basis60)

    def is_vacuum(self) -> bool:
        c_spr = self.c_spread_bp()
        u_mid = 0.5 * (self.u_bid + self.u_ask)
        u_tick_bp = (self.tick / u_mid * 1e4) if u_mid > 0.0 else 0.0
        u_spr = self.u_spread_bp()
        return (
            c_spr > MAX_USDC_SPREAD_BP
            or u_spr > max(MAX_USDT_SPREAD_TICK_MULT * u_tick_bp, MAX_USDT_SPREAD_BP_FLOOR)
            or self.basis_dev_bp() > MAX_BASIS_DEV_BP
        )


class SimOrder:
    __slots__ = ("base", "side", "px", "placed_mono", "active_at", "cancel_at",
                 "activated", "ref_bid", "ref_ask", "stage", "min_exch_T")

    def __init__(self, base: str, side: str, px: float, mono_ms: float,
                 stage: str = "PREMINE", min_exch_T: float = 0.0):
        self.base, self.side, self.px = base, side, px
        self.placed_mono = mono_ms
        self.active_at = mono_ms + WIRE_LAT_MS
        self.cancel_at = 0.0
        self.activated = False
        self.ref_bid = self.ref_ask = 0.0
        self.stage = stage
        self.min_exch_T = min_exch_T


class Position:
    __slots__ = (
        "cycle_id", "base", "side", "entry_px", "entry_mono", "entry_ts_utc",
        "qty", "notional_usd", "pit_at_fill_bp", "c_spread_at_fill_bp",
        "usdt_2s_at_fill", "btc_2s_at_fill", "entry_mid0",
        "stage", "exit_order", "last_exit_quote_mono",
        "concurrent_second_fill", "fill_to_mid_3s_bp", "mid0_to_mid_3s_bp",
    )

    def __init__(self, cycle_id: int, base: str, side: str, entry_px: float, mono_ms: float,
                 pit_bp: float, c_spr_bp: float, u_ret: float, btc_ret: float, entry_mid0: float):
        self.cycle_id, self.base, self.side = cycle_id, base, side
        self.entry_px, self.entry_mono, self.entry_ts_utc = entry_px, mono_ms, utc_iso()
        self.qty, self.notional_usd = NOTIONAL_USD / entry_px, NOTIONAL_USD
        self.pit_at_fill_bp = round(pit_bp, 3)
        self.c_spread_at_fill_bp = round(c_spr_bp, 3)
        self.usdt_2s_at_fill = round(u_ret, 3)
        self.btc_2s_at_fill = round(btc_ret, 3)
        self.entry_mid0 = entry_mid0
        self.stage = "STAGE1"
        self.exit_order: SimOrder | None = None
        self.last_exit_quote_mono = 0.0
        self.concurrent_second_fill = 0
        self.fill_to_mid_3s_bp: float | None = None
        self.mid0_to_mid_3s_bp: float | None = None


class ShadowAccount:
    def __init__(self, name: str, pit_bp: float, min_safe_bp: float,
                 markets: dict[str, PairMarket], on_cycle,
                 enable_s3a_loss: bool = True, enable_vac_guard: bool = True):
        self.name, self.pit_bp, self.min_safe_bp = name, pit_bp, min_safe_bp
        self.markets, self.on_cycle = markets, on_cycle
        self.enable_s3a_loss = enable_s3a_loss
        self.enable_vac_guard = enable_vac_guard
        self.state = "WARMUP"
        self.premines: dict[tuple[str, str], SimOrder] = {}
        self.pos: Position | None = None
        self.next_cycle_id = 1
        self.sym_consec_s3: dict[str, int] = defaultdict(int)
        self.sym_cd_until: dict[str, float] = defaultdict(float)

        self.equity = self.peak_equity = INIT_CAPITAL_USD
        self.max_dd = 0.0
        self.consec_hard_stops = 0
        self.would_halt_daily_loss = self.would_halt_3_hard_stops = 0
        self.gtx_rejects = self.tox_cancels = self.vac_cancels = self.safety_cancels = self.requotes = 0
        self.concurrent_collisions = self.cycles_total = self.wins = self.stale_exits = 0
        self.pnl_bps: list[float] = []
        self.hold_ms_list: list[float] = []
        self.fill_m3_list: list[float] = []
        self.mid0_m3_list: list[float] = []
        self.stage_stats: dict[str, list[float]] = defaultdict(list)
        self.sym_stats: dict[str, list[float]] = defaultdict(list)
        self.pending_markouts: deque[tuple[float, dict, str, float, float, float]] = deque()

    def _advance_single_order(self, order: SimOrder, pm: PairMarket, mono_ms: float) -> str:
        if order.cancel_at > 0.0 and mono_ms >= order.cancel_at:
            return "CANCELED"
        if not order.activated:
            if mono_ms < order.active_at:
                return "PENDING"
            c_fresh = (
                pm.c_bid > 0.0 and pm.c_ask > 0.0
                and (pm.c_T <= 0.0 or order.min_exch_T <= 0.0 or pm.c_T >= order.min_exch_T)
            )
            if c_fresh and ((order.side == "BUY" and order.px >= pm.c_ask) or (order.side == "SELL" and order.px <= pm.c_bid)):
                self.gtx_rejects += 1
                return "REJECTED"
            order.activated = True
            if c_fresh:
                order.ref_bid = min(order.px, pm.c_bid) if order.side == "BUY" else pm.c_bid
                order.ref_ask = max(order.px, pm.c_ask) if order.side == "SELL" else pm.c_ask
                order.min_exch_T = max(order.min_exch_T, pm.c_T)
            else:
                order.ref_bid = order.px
                order.ref_ask = order.px
        return "ACTIVE"

    def _book_fills_order(self, order: SimOrder, pm: PairMarket, mono_ms: float) -> bool:
        if not order.activated or (order.cancel_at > 0.0 and mono_ms >= order.cancel_at):
            return False
        if pm.c_T > 0.0 and order.min_exch_T > 0.0 and pm.c_T < order.min_exch_T:
            return False
        if order.side == "BUY":
            return pm.c_ask > 0.0 and pm.c_ask <= order.px
        return pm.c_bid > 0.0 and pm.c_bid >= order.px

    def _advance_orders_for_base(self, base: str, mono_ms: float) -> None:
        pm = self.markets[base]
        for side in ("BUY", "SELL"):
            key = (base, side)
            order = self.premines.get(key)
            if order is not None and self._advance_single_order(order, pm, mono_ms) in ("CANCELED", "REJECTED"):
                del self.premines[key]
        if self.pos is not None and self.pos.base == base and self.pos.exit_order is not None:
            if self._advance_single_order(self.pos.exit_order, pm, mono_ms) in ("CANCELED", "REJECTED"):
                self.pos.exit_order = None

    def advance_time(self, mono_ms: float, base: str | None = None) -> None:
        if base is not None:
            self._advance_orders_for_base(base, mono_ms)
            return
        bases = {k[0] for k in self.premines}
        if self.pos is not None:
            bases.add(self.pos.base)
        for b in bases:
            self._advance_orders_for_base(b, mono_ms)

    def _cancel_order(self, order: SimOrder, mono_ms: float) -> None:
        if order.cancel_at == 0.0:
            order.cancel_at = mono_ms + WIRE_LAT_MS

    def _cancel_all_premines(self, mono_ms: float, side_filter: str | None = None,
                             base_filter: str | None = None, reason: str = "") -> int:
        cnt = 0
        for (b, s), o in list(self.premines.items()):
            if (side_filter and s != side_filter) or (base_filter and b != base_filter):
                continue
            if o.cancel_at == 0.0:
                self._cancel_order(o, mono_ms)
                cnt += 1
        if cnt and reason == "tox":
            self.tox_cancels += cnt
        return cnt

    def _compute_exit_target(self, pos: Position, pm: PairMarket, stage: str) -> float:
        _, _, fair_mid = pm.fair()
        if pos.side == "LONG":
            if stage == "STAGE1":
                raw = max(fair_mid, pos.entry_px) * (1.0 + STAGE1_MIN_PROFIT_BP * 1e-4)
                return max(pm.c_ask, ceil_tick(raw, pm.tick, pm.dec))
            if stage == "STAGE2":
                return max(round(pm.c_bid + pm.tick, pm.dec), ceil_tick(min(pm.c_ask, fair_mid), pm.tick, pm.dec))
            return round(pm.c_bid + pm.tick, pm.dec)
        if stage == "STAGE1":
            raw = min(fair_mid, pos.entry_px) * (1.0 - STAGE1_MIN_PROFIT_BP * 1e-4)
            return min(pm.c_bid, floor_tick(raw, pm.tick, pm.dec))
        if stage == "STAGE2":
            return min(round(pm.c_ask - pm.tick, pm.dec), floor_tick(max(pm.c_bid, fair_mid), pm.tick, pm.dec))
        return round(pm.c_ask - pm.tick, pm.dec)

    def _trade_fills_order(self, order: SimOrder, trade_px: float, is_buyer_maker: bool,
                           trade_T: float, mono_ms: float) -> bool:
        if not order.activated or (order.cancel_at > 0.0 and mono_ms >= order.cancel_at):
            return False
        if trade_T > 0.0 and order.min_exch_T > 0.0 and trade_T < order.min_exch_T:
            return False
        if order.side == "BUY":
            if not is_buyer_maker:
                return False
            return trade_px < order.px or (order.px > order.ref_bid and trade_px <= order.px)
        if is_buyer_maker:
            return False
        return trade_px > order.px or (order.px < order.ref_ask and trade_px >= order.px)

    def _handle_entry_fill(self, base: str, side: str, order: SimOrder, pm: PairMarket,
                           mono_ms: float, btc_ret_2s: float, fill_exch_T: float = 0.0) -> None:
        if self.pos is None:
            fb, fa, _ = pm.fair()
            pit_fill = ((fb - order.px) / fb * 1e4) if side == "BUY" else ((order.px - fa) / fa * 1e4)
            cid = self.next_cycle_id
            self.next_cycle_id += 1
            self.pos = Position(
                cid, base, "LONG" if side == "BUY" else "SHORT", order.px, mono_ms,
                pit_fill, pm.c_spread_bp(), pm.u_ret_2s, btc_ret_2s, 0.5 * (pm.c_bid + pm.c_ask),
            )
            self.state = "EXIT_STAGE1"
            self._cancel_all_premines(mono_ms)
            exit_side = "SELL" if self.pos.side == "LONG" else "BUY"
            self.pos.exit_order = SimOrder(
                base, exit_side, self._compute_exit_target(self.pos, pm, "STAGE1"),
                mono_ms, "STAGE1", max(pm.latest_exch_T(), fill_exch_T),
            )
            self.pos.last_exit_quote_mono = mono_ms
        else:
            self.concurrent_collisions += 1
            self.pos.concurrent_second_fill += 1

    def on_trade(self, base: str, trade_px: float, is_buyer_maker: bool, trade_T: float,
                 mono_ms: float, btc_ret_2s: float) -> None:
        pm = self.markets[base]
        if trade_T > pm.t_T:
            pm.t_T = trade_T
        self._advance_orders_for_base(base, mono_ms)
        if self.pos is not None and self.pos.base == base and self.pos.exit_order is not None:
            eo = self.pos.exit_order
            if self._trade_fills_order(eo, trade_px, is_buyer_maker, trade_T, mono_ms):
                self._close_position(self.pos, eo.px, f"{eo.stage}_GTX", 0.0, mono_ms)
                return
        for side in ("BUY", "SELL"):
            key = (base, side)
            order = self.premines.get(key)
            if order is not None and self._trade_fills_order(order, trade_px, is_buyer_maker, trade_T, mono_ms):
                del self.premines[key]
                self._handle_entry_fill(base, side, order, pm, mono_ms, btc_ret_2s, fill_exch_T=trade_T)

    def _close_position(self, pos: Position, exit_px: float, exit_stage: str, fee_bp: float, mono_ms: float) -> None:
        pm = self.markets[pos.base]
        c_age_ms = round(mono_ms - pm.c_mono, 1) if pm.c_mono > 0.0 else -1.0
        u_age_ms = round(mono_ms - pm.u_mono, 1) if pm.u_mono > 0.0 else -1.0
        stale_quote = (c_age_ms > 5000.0 or u_age_ms > 5000.0 or c_age_ms < 0.0 or u_age_ms < 0.0)
        if stale_quote:
            self.stale_exits += 1

        s = 1.0 if pos.side == "LONG" else -1.0
        gross_bp = s * (exit_px - pos.entry_px) / pos.entry_px * 1e4
        net_bp = gross_bp - fee_bp
        net_usd = pos.notional_usd * net_bp * 1e-4
        hold_ms = round(mono_ms - pos.entry_mono, 2)

        self.equity += net_usd
        if self.equity > self.peak_equity:
            self.peak_equity = self.equity
        self.max_dd = max(self.max_dd, self.peak_equity - self.equity)
        if (self.equity - INIT_CAPITAL_USD) <= -0.50:
            self.would_halt_daily_loss += 1

        if exit_stage.startswith("STAGE3"):
            self.sym_consec_s3[pos.base] += 1
            if self.sym_consec_s3[pos.base] >= 2:
                self.sym_cd_until[pos.base] = mono_ms + SYM_LOSS_CD_MS
                self.sym_consec_s3[pos.base] = 0
        else:
            self.sym_consec_s3[pos.base] = 0

        if exit_stage.startswith("STAGE3B"):
            self.consec_hard_stops += 1
            if self.consec_hard_stops >= 3:
                self.would_halt_3_hard_stops += 1
        else:
            self.consec_hard_stops = 0

        self.cycles_total += 1
        if net_bp > 0.0:
            self.wins += 1
        self.pnl_bps.append(net_bp)
        self.hold_ms_list.append(hold_ms)
        self.stage_stats[exit_stage].append(net_bp)
        self.sym_stats[pos.base].append(net_bp)

        rec = {
            "account": self.name, "pit_bp": self.pit_bp, "cycle_id": pos.cycle_id,
            "symbol": f"{pos.base}USDC", "side": pos.side,
            "entry_ts_utc": pos.entry_ts_utc, "exit_ts_utc": utc_iso(), "hold_ms": hold_ms,
            "entry_px": pos.entry_px, "exit_px": exit_px, "qty": round(pos.qty, 4),
            "notional_usd": pos.notional_usd, "entry_fee_usdc": 0.0,
            "exit_fee_usdc": round(pos.notional_usd * fee_bp * 1e-4, 6),
            "pit_offset_at_fill_bp": pos.pit_at_fill_bp,
            "c_spread_at_fill_bp": pos.c_spread_at_fill_bp,
            "usdt_2s_ret_bp": pos.usdt_2s_at_fill, "btc_2s_ret_bp": pos.btc_2s_at_fill,
            "exit_stage": exit_stage, "concurrent_second_fill": pos.concurrent_second_fill,
            "c_quote_age_ms": c_age_ms, "u_quote_age_ms": u_age_ms, "stale_quote_at_exit": stale_quote,
            "fill_to_mid_3s_bp": pos.fill_to_mid_3s_bp,
            "mid0_to_mid_3s_bp": pos.mid0_to_mid_3s_bp,
            "gross_pnl_bp": round(gross_bp, 3), "net_pnl_bp": round(net_bp, 3),
            "net_pnl_usdc": round(net_usd, 6),
        }
        if (pos.fill_to_mid_3s_bp is None or pos.mid0_to_mid_3s_bp is None) and (mono_ms - pos.entry_mono) < 3000.0:
            self.pending_markouts.append((pos.entry_mono + 3000.0, rec, pos.base, s, pos.entry_px, pos.entry_mid0))
        else:
            if pos.fill_to_mid_3s_bp is not None:
                self.fill_m3_list.append(pos.fill_to_mid_3s_bp)
            if pos.mid0_to_mid_3s_bp is not None:
                self.mid0_m3_list.append(pos.mid0_to_mid_3s_bp)
            self.on_cycle(rec)
        self.pos = None
        self.state = "ARMED_PREMINE"

    def flush_markouts(self, mono_ms: float) -> None:
        while self.pending_markouts and self.pending_markouts[0][0] <= mono_ms:
            _, rec, base, s, epx, mid0 = self.pending_markouts.popleft()
            pm = self.markets[base]
            cmid = 0.5 * (pm.c_bid + pm.c_ask)
            fm3 = round(s * (cmid - epx) / epx * 1e4, 3) if epx > 0 else 0.0
            mm3 = round(s * (cmid - mid0) / mid0 * 1e4, 3) if mid0 > 0 else 0.0
            rec["fill_to_mid_3s_bp"] = fm3
            rec["mid0_to_mid_3s_bp"] = mm3
            self.fill_m3_list.append(fm3)
            self.mid0_m3_list.append(mm3)
            self.on_cycle(rec)

    def on_btc_toxic(self, mono_ms: float, btc_ret_2s: float) -> None:
        if btc_ret_2s <= -BTC_TOX_BP:
            self._cancel_all_premines(mono_ms, side_filter="BUY", reason="tox")
        elif btc_ret_2s >= BTC_TOX_BP:
            self._cancel_all_premines(mono_ms, side_filter="SELL", reason="tox")

    def on_tick(self, base: str, is_usdc: bool, mono_ms: float, warmup_ms: float,
                btc_ret_2s: float, btc_ban_buy: float, btc_ban_sell: float) -> None:
        pm = self.markets[base]
        self._advance_orders_for_base(base, mono_ms)
        if is_usdc:
            for side in ("BUY", "SELL"):
                key = (base, side)
                order = self.premines.get(key)
                if order is not None and self._book_fills_order(order, pm, mono_ms):
                    del self.premines[key]
                    self._handle_entry_fill(base, side, order, pm, mono_ms, btc_ret_2s, fill_exch_T=pm.c_T)

        if self.pos is not None:
            if self.pos.base == base:
                self._manage_position(self.pos, pm, is_usdc, mono_ms)
            return

        if not pm.ready(mono_ms, warmup_ms):
            self._cancel_all_premines(mono_ms, base_filter=base)
            return
        if self.state == "WARMUP":
            self.state = "ARMED_PREMINE"

        fb, fa, _ = pm.fair()
        spr = pm.c_spread_bp()
        in_sym_cd = mono_ms < self.sym_cd_until[base]
        vac = self.enable_vac_guard and pm.is_vacuum()
        for side in ("BUY", "SELL"):
            key = (base, side)
            order = self.premines.get(key)
            banned = (
                in_sym_cd or spr < MIN_USDC_SPREAD_BP
                or (side == "BUY" and (mono_ms < pm.ban_buy_until or mono_ms < btc_ban_buy))
                or (side == "SELL" and (mono_ms < pm.ban_sell_until or mono_ms < btc_ban_sell))
            )
            if banned:
                if order is not None and order.cancel_at == 0.0:
                    self._cancel_order(order, mono_ms)
                    self.tox_cancels += 1
                continue
            if vac:
                if order is not None and order.cancel_at == 0.0:
                    self._cancel_order(order, mono_ms)
                    self.vac_cancels += 1
                continue

            target = (min(pm.c_bid, floor_tick(fb * (1.0 - self.pit_bp * 1e-4), pm.tick, pm.dec))
                      if side == "BUY"
                      else max(pm.c_ask, ceil_tick(fa * (1.0 + self.pit_bp * 1e-4), pm.tick, pm.dec)))

            if order is None:
                self.premines[key] = SimOrder(base, side, target, mono_ms, "PREMINE", pm.latest_exch_T())
                continue
            if order.cancel_at > 0.0:
                continue

            cushion = ((fb - order.px) / fb * 1e4) if side == "BUY" else ((order.px - fa) / fa * 1e4)
            crossed = (side == "BUY" and order.px >= pm.c_ask) or (side == "SELL" and order.px <= pm.c_bid)
            if cushion < self.min_safe_bp or crossed:
                self._cancel_order(order, mono_ms)
                self.safety_cancels += 1
            elif abs(target - order.px) / order.px * 1e4 >= REPRICE_DRIFT_BP and (mono_ms - order.placed_mono) >= MIN_REQUOTE_MS:
                self._cancel_order(order, mono_ms)
                self.requotes += 1

    def _manage_position(self, pos: Position, pm: PairMarket, is_usdc: bool, mono_ms: float) -> None:
        hold_ms = mono_ms - pos.entry_mono
        hold_s = hold_ms * 1e-3
        s = 1.0 if pos.side == "LONG" else -1.0
        if pos.fill_to_mid_3s_bp is None and hold_s >= 3.0:
            cmid = 0.5 * (pm.c_bid + pm.c_ask)
            pos.fill_to_mid_3s_bp = round(s * (cmid - pos.entry_px) / pos.entry_px * 1e4, 3)
            pos.mid0_to_mid_3s_bp = round(s * (cmid - pos.entry_mid0) / pos.entry_mid0 * 1e4, 3)

        if pos.exit_order is not None:
            if self._advance_single_order(pos.exit_order, pm, mono_ms) in ("CANCELED", "REJECTED"):
                pos.exit_order = None
            elif is_usdc and self._book_fills_order(pos.exit_order, pm, mono_ms):
                self._close_position(pos, pos.exit_order.px, f"{pos.exit_order.stage}_GTX", 0.0, mono_ms)
                return

        _, _, fair_mid = pm.fair()
        unrl_bp = s * (fair_mid - pos.entry_px) / pos.entry_px * 1e4
        tick_bp = pm.tick / pos.entry_px * 1e4
        s3b_thr = min(STAGE3B_LOSS_BP, -5.5 * tick_bp)
        s3a_thr = min(STAGE3A_LOSS_BP, -3.5 * tick_bp)

        can_s3b_loss = (not self.enable_vac_guard) or (hold_ms >= S3B_MIN_HOLD_MS)
        if (can_s3b_loss and unrl_bp <= s3b_thr) or hold_s >= STAGE3B_TIMEOUT_SEC:
            exit_px = pm.c_bid if pos.side == "LONG" else pm.c_ask
            self._close_position(pos, exit_px, "STAGE3B_HARD_STOP" if (can_s3b_loss and unrl_bp <= s3b_thr) else "STAGE3B_TIMEOUT", TAKER_FEE_BP, mono_ms)
            return

        new_stage = pos.stage
        if pos.stage != "STAGE3A":
            if (self.enable_s3a_loss and unrl_bp <= s3a_thr) or hold_s >= STAGE2_SEC:
                new_stage = "STAGE3A"
            elif hold_s >= STAGE1_SEC:
                new_stage = "STAGE2"
        stage_changed = new_stage != pos.stage
        pos.stage = new_stage
        self.state = f"EXIT_{pos.stage}"

        exit_side = "SELL" if pos.side == "LONG" else "BUY"
        target = self._compute_exit_target(pos, pm, pos.stage)
        if pos.exit_order is None:
            pos.exit_order = SimOrder(pos.base, exit_side, target, mono_ms, pos.stage, pm.latest_exch_T())
            pos.last_exit_quote_mono = mono_ms
            return
        if pos.exit_order.cancel_at > 0.0:
            return

        min_iv = STAGE3A_REPRICE_MS if pos.stage == "STAGE3A" else MIN_REQUOTE_MS
        if stage_changed or ((mono_ms - pos.last_exit_quote_mono) >= min_iv and abs(target - pos.exit_order.px) / pos.exit_order.px * 1e4 >= 1.5):
            self._cancel_order(pos.exit_order, mono_ms)

    def on_timer(self, mono_ms: float) -> None:
        self.flush_markouts(mono_ms)
        self.advance_time(mono_ms)
        if self.pos is not None:
            self._manage_position(self.pos, self.markets[self.pos.base], False, mono_ms)

    def summary_dict(self, elapsed_h: float) -> dict:
        n = self.cycles_total
        def st_info(k):
            v = self.stage_stats.get(k, [])
            return {"n": len(v), "pct": round(len(v) / n * 100, 1) if n else 0.0,
                    "mean_bp": round(sum(v) / len(v), 2) if v else 0.0}
        s1 = len(self.stage_stats.get("STAGE1_GTX", []))
        s2 = len(self.stage_stats.get("STAGE2_GTX", []))
        s3a = len(self.stage_stats.get("STAGE3A_GTX", []))
        s3b = len(self.stage_stats.get("STAGE3B_HARD_STOP", [])) + len(self.stage_stats.get("STAGE3B_TIMEOUT", []))
        fm3_mean = round(sum(self.fill_m3_list) / len(self.fill_m3_list), 2) if self.fill_m3_list else 0.0
        mm3_mean = round(sum(self.mid0_m3_list) / len(self.mid0_m3_list), 2) if self.mid0_m3_list else 0.0
        return {
            "pit_bp": self.pit_bp, "min_safe_bp": self.min_safe_bp,
            "enable_s3a_loss": self.enable_s3a_loss,
            "enable_vac_guard": self.enable_vac_guard,
            "state": self.state, "active_premines": len(self.premines),
            "open_pos": f"{self.pos.base}:{self.pos.side}({self.pos.stage})" if self.pos else None,
            "cycles": n, "cycles_per_hour": round(n / max(1e-4, elapsed_h), 1),
            "win_rate_pct": round(self.wins / n * 100, 1) if n else 0.0,
            "net_pnl_usdc": round(self.equity - INIT_CAPITAL_USD, 5),
            "equity_usdc": round(self.equity, 5), "max_dd_usdc": round(self.max_dd, 5),
            "net_pnl_bp_mean": round(sum(self.pnl_bps) / n, 2) if n else 0.0,
            "net_pnl_bp_p50": pct(self.pnl_bps, 0.5),
            "fill_to_mid_3s_mean_bp": fm3_mean,
            "mid0_to_mid_3s_mean_bp": mm3_mean,
            "hold_ms_p50": pct(self.hold_ms_list, 0.5), "hold_ms_p90": pct(self.hold_ms_list, 0.9),
            "stage12_passive_pct": round((s1 + s2) / n * 100, 1) if n else 0.0,
            "stage3a_escape_pct": round(s3a / n * 100, 1) if n else 0.0,
            "stage3b_taker_pct": round(s3b / n * 100, 1) if n else 0.0,
            "stages": {k: st_info(k) for k in ("STAGE1_GTX", "STAGE2_GTX", "STAGE3A_GTX", "STAGE3B_HARD_STOP", "STAGE3B_TIMEOUT")},
            "ops": {
                "gtx_rejects": self.gtx_rejects, "tox_cancels": self.tox_cancels,
                "vac_cancels": self.vac_cancels, "safety_cancels": self.safety_cancels,
                "requotes": self.requotes, "concurrent_collisions": self.concurrent_collisions,
                "stale_exits": self.stale_exits,
                "would_halt_daily_loss": self.would_halt_daily_loss,
                "would_halt_3_hard_stops": self.would_halt_3_hard_stops,
            },
            "by_symbol": {
                b: {"n": len(v), "mean_bp": round(sum(v) / len(v), 2), "sum_usdc": round(sum(v) * NOTIONAL_USD * 1e-4, 4)}
                for b in sorted(self.sym_stats) if (v := self.sym_stats.get(b))
            },
        }
