# Stage 1: Same-Day Accuracy Calibration (`aggTrades` Strict Trade-Through vs 20-Level L2 `strict_partial`)

Arm: `bb_b_raw` (`$10/order`, `max_units=5`, `0%` Maker).

| Symbol | Day | L2 `strict_partial` Net ($) | `aggTrades` Strict-Through Net ($) | Diff ($) | `agg` Fills | `agg` MaxDD ($) |
|---|---|---:|---:|---:|---:|---:|
| ETHFIUSDC | 2026-02-01 | +1.66 | +2.59 | +0.93 | 105 | 0.87 |
| ETHFIUSDC | 2026-08-01 | -1.74 | -1.55 | +0.19 | 8 | 2.19 |
| ETHFIUSDC | 2026-09-01 | +2.89 | +2.30 | -0.59 | 122 | 1.26 |
| ENAUSDC | 2026-01-01 | -3.67 | -3.03 | +0.64 | 21 | 3.32 |
| ENAUSDC | 2026-02-01 | +3.39 | +3.10 | -0.29 | 175 | 0.80 |
| ENAUSDC | 2026-09-01 | -0.98 | -1.05 | -0.07 | 64 | 4.16 |
| **6-Day Sum** | — | **+1.55** | **+2.35** | **+0.80** | — | — |

---

# Stage 2: Continuous 30-Day Uninterrupted Multi-Coin Backtest (2026-11-01 to 2026-11-30, 5 Coins, ZERO Overnight Inventory Reset)

- Specs: `$10/order`, `max_units=5` (`$50`/coin, `$250` total 5-coin cap), `0%` USDC Maker fee, `1ms` latency, strict trade-through fills, real Binance funding rates included.

| Arm | Trade PnL | Funding | **30d Net PnL ($)** | Net bp | Coin Win | Trip Win | Fills | Max Coin DD | **5-Coin Cont. Port DD** | Max Stuck >=4.5u | cxl/fill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bb_b_raw` | -29.75 | -0.917 | **-30.66** | -17.18 | 1/5 | 446/446 (100%) | 1871 | 22.76 | **60.38** | 611h (2940h tot) | 35.3 |
| `bb_b_passive_unload` | -26.66 | -0.012 | **-26.67** | -2.14 | 0/5 | 2800/3394 (82%) | 16284 | 8.94 | **30.10** | 0h (0h tot) | 10.5 |
| `bb_b_soft_unload` | -27.62 | -0.064 | **-27.69** | -2.33 | 1/5 | 2831/3213 (88%) | 15637 | 10.34 | **32.19** | 0h (0h tot) | 11.3 |
| `r2_ou_glft` | -28.82 | +0.061 | **-28.76** | -1.45 | 0/5 | 3881/5609 (69%) | 25961 | 10.01 | **34.79** | 1h (44h tot) | 11.8 |

## Per-Coin 30-Day Continuous Breakdown (Net PnL $ / Continuous MaxDD $ / Max Stuck Hours)

| Symbol | 30d Ret% | 30d Amp% | `bb_b_raw` | `bb_b_passive_unload` | `bb_b_soft_unload` | `r2_ou_glft` |
|---|---:|---:|---:|---:|---:|---:|
| **ENAUSDC** | -44.9% | 53.6% | -13.07 (dd 22.76, 600h) | -3.94 (dd 5.82, 0h) | +2.69 (dd 3.84, 0h) | -2.41 (dd 6.76, 1h) |
| **ETHFIUSDC** | -31.0% | 40.0% | -1.27 (dd 14.18, 396h) | -4.98 (dd 8.43, 0h) | -7.92 (dd 10.34, 0h) | -5.87 (dd 7.87, 1h) |
| **HBARUSDC** | -27.7% | 36.5% | -11.75 (dd 15.36, 608h) | -5.82 (dd 7.17, 0h) | -6.95 (dd 8.19, 0h) | -6.91 (dd 7.77, 1h) |
| **NEARUSDC** | -29.1% | 44.0% | -7.12 (dd 14.99, 611h) | -8.10 (dd 8.94, 0h) | -8.52 (dd 9.31, 0h) | -8.56 (dd 10.01, 1h) |
| **TIAUSDC** | -30.0% | 38.9% | +2.55 (dd 10.46, 409h) | -3.84 (dd 6.46, 0h) | -6.99 (dd 8.68, 0h) | -5.01 (dd 7.62, 1h) |
