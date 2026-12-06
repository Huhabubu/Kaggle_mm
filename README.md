# Kaggle_mm 策略总览（干净归档分支 `clean/strategies`）

本分支从 `Huhabubu/Kaggle_mm`（`main` + `feat/perp-spread-arb`）中精简整理而成：**一个文件夹只保留一个策略的核心源码**，剔除了所有 CI 工作流、历史单测、临时脚本与中间结果，方便快速阅读与复用。

> **说明：本仓库与 `Huhabubu/mm` 的分工**
> - `Huhabubu/mm` 是更早期的主研究仓库（T1 跨所 BTC/OKX、T2 `tokyo-l2-glft` 跨所 L2 回测、T3 Rust 东京 L2 采集器、T4 `ETHUSDC` 初始基线）；
> - `Huhabubu/Kaggle_mm` 从 T4 独立分叉出来，专注探索 **Binance VIP0（`USDC` 永续 0% Maker / `USDT` 2bp Maker / 5bp Taker）** 约束下真正能盈利的策略，不修改 `Huhabubu/mm`。

---

## 策略目录与实测结论一览

| 文件夹 | 核心代码 | 策略类型与一句话逻辑 | 当前验证状态与核心结论 |
| :--- | :--- | :--- | :--- |
| **`01_rolling_niche_glft/`** | [`portfolio_glft.py`](01_rolling_niche_glft/portfolio_glft.py)<br>[`rolling_select.py`](01_rolling_niche_glft/rolling_select.py) | **冷门币每日滚动选币 + `USDT` 跨市场微价格 GLFT 做市**<br>每天 `00:05 UTC` 严格因果筛选 `15万~350万 USDC` 冷门宽价差池（Top-3），拿 `USDT` 领涨微价格给 `0%` 费率 `USDC` 盘口定价，配 12s 防抖死区与 3 秒毒流护盾。 | ✅ **当前唯一 10 个月 L2 稳定正收益主线**<br>10 个采样日（每月 1 号，含真实资金费）：`a1` **9/10 胜**（`+3.65 bp`，净利 `+11.68 U`，DD `1.99 U`）；`a3_strict` **8/10 胜**（`+4.84 bp`，DD `1.21 U`）。<br>*待办：用东京新采连续多日 15 对 L2 补连续跨日库存压测。* |
| **`02_spread_premine_arb/`** | [`shadow_engine.py`](02_spread_premine_arb/shadow_engine.py) | **跨市场双向预埋地雷 + 3 阶段被动离场 + 盘口真空保护**<br>不跟高频拼 1ms 追单，提前在宽价差 `USDC` 盘口外侧挂 `6~12 bp` 0% 费率埋伏单，成交后分 3 阶段被动止盈/平仓，并过滤盘口真空陷阱。 | 🟡 **50h 实盘影子盘 `6bp / 8bp` 整体翻正**<br>49.9h（0 断线，464 笔）：`pit_6bp` `+0.22 bp`、`pit_8bp` `+0.25 bp`（真空保护较无保护净增 `+1.68 bp`）；剔除 `ENA / ARB` 后其余 6 币（`HYPE / ETHFI / TIA / HBAR / NEAR / LTC`）`8bp` 达 **`+2.92 bp`**、`6bp` 达 **`+1.39 bp`**。 |
| **`03_lob_shape_alpha/`** | [`lob_predict.py`](03_lob_shape_alpha/lob_predict.py) | **25 档 L2 归一化深度曲线拟合 + 分层名义金额波动率因子**<br>把 25 档挂单名义金额归一化后做正交多项式拟合（斜率/曲率/重心/内外真空比），并计算内/中/深三层名义金额的 5s/30s 相对波动率（识别假墙闪烁与撤墙）。 | 🟢 **中盘币方向幅度放大 3~5 倍；60s 波动预警碾压纯 BBO**<br>8 币样本外测试：`TIA / ETHFI` 5s Top1 达 `+1.52 ~ +2.00 bp`（命中 `84~89%`）；预测未来 60s 波动爆发在 **7/8 个币种全面优于 BBO**（`ETHFI` IC 翻 5 倍、`TIA` 高危/安全波动差 `2.0×`），最适合作为做市商**事前波动率守卫**。 |
| **`04_bollinger_ou_mm/`** | [`bollinger_glft.py`](04_bollinger_ou_mm/bollinger_glft.py)<br>[`ou_glft.py`](04_bollinger_ou_mm/ou_glft.py) | **15m/1m 布林带区间做市 & OU 均值回归 GLFT**<br>尝试用布林带支撑/压力位和 Ornstein-Uhlenbeck 回归偏移指导做市挂单与库存卸载。 | ❌ **单日盈利，连续 30 天大熊市全线血崩**<br>2026-11-01~11-30（固定 5 币跌 `-28%~-45%`，0 隔夜清仓）4 组方案全亏 **`-26.7 ~ -30.7 USDC`**；证明单日切片容易掩盖跨日扛单与反复割肉磨血风险。 |
| **`05_usdt_anchored_glft/`** | [`route_a_glft.py`](05_usdt_anchored_glft/route_a_glft.py) | **早期 `USDT` 锚定宽价差 GLFT 原型（`01` 的前身）**<br>最早验证 `USDT` 领涨公允价 + 自适应宽价差 + 最短存活死区的单币实验引擎。 | 🟡 **已演进升级为 `01_rolling_niche_glft/`**<br>静态写死币种在跨季度流动性体制切换时极不稳定，因此后续升级加入了每日滚动选币与组合管理。 |
| **`06_dual_leg_hedge_mm/`** | [`dual_glft.py`](06_dual_leg_hedge_mm/dual_glft.py) | **`USDC` 做市 + `USDT` 永续实时 Delta 对冲**<br>在 `USDC` 端吃单后，同步到流动的 `USDT` 盘口挂 Maker/Taker 对冲掉库存风险。 | ❌ **VIP0 费率下已证伪**<br>VIP0 下 `USDT` 单边 `2 bp` Maker（双边 `4 bp`）/ `5 bp` Taker 手续费墙必然吃干 `+1.0~1.6 bp` 做市毛利；仅适用于 VIP5+/负返佣机构账户。 |
| **`07_eth_fill_adverse/`** | [`fill_features.py`](07_eth_fill_adverse/fill_features.py) | **`ETHUSDC` 逐笔成交逆向选择（毒单）预测过滤**<br>在 Kaggle 上用 46 个严格因果微观特征预测每笔成交的 1s/60s Markout，尝试提前撤掉最毒 10% 挂单。 | ❌ **主流大币 `ETH` 上已证伪（未通过验收）**<br>`ETH` 100ms~5s 方向预测虽准到 `85~89%`，但真实移动幅度仅 `0.06~0.32 bp`；剔除最毒 10% 仅改善 `+0.033 bp`（未跑赢安慰剂），基线仍整体为负。 |
| **`08_usdc_symbol_screen/`** | [`symbol_screen.py`](08_usdc_symbol_screen/symbol_screen.py) | **全市场 `USDC-M` 永续微观结构初筛脚本**<br>扫描所有 `USDC` 永续的 tick 大小、100ms/1s 静止概率、被动成交 100ms~5s Markout 与盘口不平衡响应。 | 🔎 **基础选池工具（已完成使命）**<br>用数据证明了主流大币的“负 Markout + 队尾诅咒”，直接确立了转向冷门/中盘宽价差 `USDC` 池的研究方向。 |
| **`09_asymmetric_glft_base/`** | [`asymmetric_glft.py`](09_asymmetric_glft_base/asymmetric_glft.py) | **极简买卖分离成交强度 GLFT + 标准 `hftbacktest` 回测循环**<br>~90 行极简闭式买卖分离拟合（买侧 $(A_b,k_b)$ / 卖侧 $(A_a,k_a)$，泊松无偏修正 + 逆方差 WLS + 跨币美元量纲 `gamma_from_usdc`），直连 `@njit` `hftbacktest==2.4.4` 策略回放与 `.npz` 一键回测封装。 | 🧩 **极简即插即用底座（自测全过）**<br>Kaggle 把谷歌云盘 `.tsv.zst` 转成 `.npz` 后可直接调用 `run_backtest_from_npz(...)` 开跑。 |

---

## 完整实验历史与运行环境去哪找？
- **完整可运行代码、单元测试与 GitHub Actions 流水线**：留在 `main` 分支与 `feat/perp-spread-arb` 分支，本分支只保留精简核心源码供查阅与独立二次开发。
- **实时东京 15 对（30 合约）`USDT+USDC` L2 原始数据**：当前正由冠军机 `tokyo-arb-az4` 持续采集落盘（`~4.8 GB/天`），供后续对 `01 / 02 / 03` 开展连续多日真实 L2 回测。

---

## 公共数据与 Kaggle 回测基础设施（唯一一份，所有策略共用）

为保持**一个文件夹一个策略**的整洁结构，所有策略共用根目录下的 `tools/` 和 `.github/workflows/l2-backtest.yml`，**各策略文件夹内不重复拷贝下载/发包代码**：

- `tools/gdrive_l2_loader.py`：使用 GitHub Secret `RCLONE_CONF_B64` 从 Google Drive (`gdrive_main:tokyo_l2_usdc_usdt/raw/binance_futures/`) 按时段拉取封口 `.tsv.zst`，流式转换为 `hftbacktest` 校验通过的 `.npz`（自动修复跨小时时间戳并立即删除临时 `.tsv.zst`）。
- `tools/kaggle_launcher.py`：通用私有 Kaggle Notebook 打包器，仅打包 `tools/` + 指定的单个策略文件夹，挂载私有 Kaggle Dataset（`/kaggle/input/tokyo-l2-usdc-npz/`），**零 Google Drive 凭证进入 Kaggle**。
- `.github/workflows/l2-backtest.yml`：统一手动触发工作流，支持一键选择 `strategy_dir`、`symbol`、`last_hours`、`strategy_args` 与执行引擎：
  - `engine: kaggle`：Google Drive → Private Kaggle Dataset → Private Kaggle Notebook（复用 `KAGGLE_API_TOKEN`）→ 取回 `report.json` 与日志；
  - `engine: github`：GitHub Actions runner 直接拉取并回测（快速免排队）。
