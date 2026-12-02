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

- GitHub Actions Run: https://github.com/Huhabubu/Kaggle_mm/actions/runs/46843151838 (`d3d80359`)
- Specs: `$10/order`, `max_units=5` (`$50`/coin, `$250` total 5-coin cap), `0%` USDC Maker fee, `1ms` latency, strict trade-through fills, real Binance funding rates included (`data.binance.vision` monthly archive).

| Arm | Trade PnL | Funding | **30d Net PnL ($)** | Net bp | Coin Win | Trip Win | Fills | Max Coin DD | **5-Coin Cont. Port DD** | Max Stuck >=4.5u | cxl/fill |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bb_b_raw` | -29.75 | -0.917 | **-30.66** | -17.18 | 1/5 | 446/446 (100%) | 1871 | 22.76 | **60.38** | 611h (2940h tot) | 35.3 |
| `bb_b_passive_unload` | -17.85 | -0.081 | **-17.93** | -1.87 | 0/5 | 2292/2619 (88%) | 12602 | 8.34 | **24.51** | 0h (0h tot) | 13.5 |
| `bb_b_soft_unload` | -39.86 | -0.927 | **-40.79** | -26.78 | 1/5 | 375/375 (100%) | 1605 | 22.50 | **65.56** | 600h (2838h tot) | 22.9 |
| `r2_ou_glft` | -28.82 | +0.061 | **-28.76** | -1.45 | 0/5 | 3881/5609 (69%) | 25961 | 10.01 | **34.79** | 1h (44h tot) | 11.8 |

## Per-Coin 30-Day Continuous Breakdown (Net PnL $ / Continuous MaxDD $ / Max Stuck Hours / Win Days)

| Symbol | 30d Ret% | 30d Amp% | Fund Pts | `bb_b_raw` | `bb_b_passive_unload` | `bb_b_soft_unload` | `r2_ou_glft` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ENAUSDC** | -44.9% | 53.6% | 180 | -13.07 (dd 22.76, 600h, 11/30d) | -1.68 (dd 4.38, 0h, 15/30d) | -15.67 (dd 22.50, 600h, 11/30d) | -2.41 (dd 6.76, 1h, 16/30d) |
| **ETHFIUSDC** | -31.0% | 40.0% | 180 | -1.27 (dd 14.18, 396h, 15/30d) | -2.32 (dd 8.34, 0h, 18/30d) | -7.37 (dd 13.87, 396h, 14/30d) | -5.87 (dd 7.87, 1h, 13/30d) |
| **HBARUSDC** | -27.7% | 36.5% | 180 | -11.75 (dd 15.36, 608h, 9/30d) | -4.18 (dd 5.30, 0h, 14/30d) | -11.90 (dd 15.36, 586h, 9/30d) | -6.91 (dd 7.77, 1h, 12/30d) |
| **NEARUSDC** | -29.1% | 44.0% | 90 | -7.12 (dd 14.99, 611h, 13/30d) | -7.38 (dd 7.85, 0h, 13/30d) | -7.02 (dd 14.37, 600h, 13/30d) | -8.56 (dd 10.01, 1h, 16/30d) |
| **TIAUSDC** | -30.0% | 38.9% | 180 | +2.55 (dd 10.46, 409h, 17/30d) | -2.36 (dd 6.65, 0h, 18/30d) | +1.16 (dd 9.97, 405h, 16/30d) | -5.01 (dd 7.62, 1h, 16/30d) |
