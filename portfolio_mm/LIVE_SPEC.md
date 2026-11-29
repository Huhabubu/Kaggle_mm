# Binance VIP0 零返佣 USDC-M 永续滚动做市系统 — 实盘部署规格书

> 对应代码版本：`Huhabubu/Kaggle_mm` (`main` @ `60ab9039`)  
> 核心验证运行：10 个月全样本外 Walk-Forward L2 回测（Run [`46264539055`](https://github.com/Huhabubu/Kaggle_mm/actions/runs/46264539055)，48/50 币日，已扣除币安真实历史资金费率，通过 `risk_adverse + partial_fill` 严审）

---

## 一、系统定位与账户硬边界

| 项目 | 实盘设定 | 验证依据（Run `46264539055`） |
| --- | --- | --- |
| **部署节点** | AWS Tokyo `ap-northeast-1a`（WebSocket 下单） | 实测 Binance Futures ACK RTT P50 = `0.981 ms` |
| **交易腿与费率** | 仅在 `USDC-M` 永续下 `LIMIT + GTX`（Post-Only） | VIP0 `USDC` Maker = `0.0 bp`；**严禁 Taker 吃单，严禁 USDT 下单对冲** |
| **信号腿** | 同步订阅同标的 `USDT-M` 永续行情（只读不下单） | 跨市场价格发现 + 真实微价 + 3 秒主动订单流 |
| **组合规模** | **推荐 Top-3 组合**（总上限 `300 USDC`）或 Top-5（`500 USDC`） | Top-3：`a1` 9/10 月胜（`+$11.68`、DD `$1.99`）；`a3_strict` 8/10 月胜（`+$11.01`、DD `$1.21`） |
| **单笔与单币上限** | 每单 `10 USDC`；单币单边上限 `10` 份（`100 USDC`） | 试跑期建议单币上限减半至 `5` 份（`50 USDC`） |
| **账户保证金** | 全仓放入 `300 ~ 500 USDC` | 极端同向满仓也仅 `1 ~ 1.5×` 杠杆，无强平风险 |
| **资金容量边界** | 适合 `$300 ~ $2,000` 灵巧小资金 | 冷门中小型币种深度有限，正是负返佣大机构不愿卷、留给 VIP0 的甜区 |

### 已验证的 10 个月纯样本外 Walk-Forward 表现（`2026-02-01` 至 `2026-11-01`）

| 组合档位 | 策略臂 | 10 个月净收益（含真实资金费） | 净单边 bp | 单币胜率 | 月度组合胜率 | UTC 组合最大回撤 | 收益/回撤比 | `cxl/fill` |
| --- | --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **Top-3（上限 `$300`）** | `a1_single_12s` | **`+$11.68`** | `+3.65` | `20/28` (71%) | **`9/10`** | `$1.99` | `5.87×` | **`23.3`** |
| **Top-3（上限 `$300`）** | `a3_asym_12s` | **`+$9.97`** | `+4.36` | `17/28` | **`8/10`** | **`$1.36`** | `7.33×` | `81.8` |
| **Top-3（上限 `$300`）** | `a3_12s_strict`（最严审计） | **`+$11.01`** | **`+4.84`** | `19/28` (68%) | **`8/10`** | **`$1.21`** | **`9.10×`** | `85.0` |
| **Top-5（上限 `$500`）** | `a1_single_12s` | `+$9.98` | `+1.16` | `29/48` | `7/10` | `$3.75` | `2.66×` | `19.8` |
| **Top-5（上限 `$500`）** | `a3_asym_12s` | **`+$13.40`** | **`+2.18`** | `30/48` | **`7/10`** | **`$3.51`** | **`3.82×`** | `62.2` |
| **Top-5（上限 `$500`）** | `a3_12s_strict`（最严审计） | **`+$9.05`** | `+1.41` | `31/48` | `6/10` | `$3.66` | `2.47×` | `62.6` |

---

## 二、模块 1：每日 `00:05 UTC` 严格因果滚动选币器

对应源码：[`portfolio_mm/rolling_select.py`](rolling_select.py)（实盘与回测 100% 同一套代码，**零 L2 数据需求**）。

### 1. 数据输入（全免鉴权公开数据，严格截止 `D-1 23:59:59 UTC`）
1. `GET /fapi/v1/exchangeInfo`：获取全部 `status=TRADING`、且同时存在对应 `USDT` 永续的 `USDC-M` 永续合约，读取 `tickSize`、`stepSize`、`onboardDate`。
2. 过去 **7 天** `[D-7, D-1]` 的 `1m` K 线（`data.binance.vision` 或 `GET /fapi/v1/klines`）。
3. 过去 **3 天** `[D-3, D-1]` 的归集成交 `aggTrades`（`data.binance.vision` 或 `GET /fapi/v1/aggTrades`）。

### 2. 冻结准入过滤条件（全部满足才进入排序）
* **排除头部与次新币**：排除 `BTCUSDC / ETHUSDC / SOLUSDC / XRPUSDC / BNBUSDC`，且上架时间 `onboardDate <= D - 14 天`。
* **冷门甜区成交额**：7 日中位日成交额满足 `150,000 <= vol_7d_med <= 3,500,000 USDC`（自动剔除高频机构毒池和死盘币）。
* **防刚启动放量妖币**：昨日放量倍数 `vol_surge = vol(D-1) / median(vol(D-7..D-2)) <= 2.5`。
* **防单边暴走火箭币**：近 3 日最大单日振幅 `max((H - L) / O) <= 12.0%`。
* **活跃度与有效价差下限**：近 3 日 `aggTrades` 总笔数 `>= 300`，且真实有效价差 `eff_spread_bp >= 4.0 bp`（定义：相邻 `<= 10 秒` 内一笔主动买单与一笔主动卖单成交价差 `ask - bid` 的正值中位数）。

### 3. 打分排序与名单输出
* 计算近 3 日成交额加权 **5 秒被动方 Markout**（`maker_mk_5s_bp`）：
  * `is_buyer_maker == True`（做市商被动买入）记 `sign = +1`，反之 `sign = -1`；
  * 用 5 秒后最新成交价 `p(t+5s)` 计算 `clip(sign * (p(t+5s) - p(t)) / p(t) * 1e4, -100, +100)`，按成交额加权平均。
* **综合打分公式**：
  ```text
  score = maker_mk_5s_bp + 0.25 * eff_spread_bp
  ```
* 按 `score` 从高到低取 **Top-3**（保守高胜率首选）或 **Top-5** 作为当日白名单。

---

## 三、模块 2：日切 `00:05 UTC` 换币平滑交接状态机

每晚滚动选出新名单后，各币种按状态机平滑交接，**绝不市价割肉**：

| 状态 | 触发条件 | 执行动作 |
| --- | --- | --- |
| **`NEW_WARMUP`** | 新入选当日白名单 | 订阅 `USDC + USDT` WS 行情流；**静默预热 600 秒（10 分钟）** 攒满基差与 GLFT 窗口，期间不下任何单；按预热前 60 秒中价定 `order_qty`（对齐 `stepSize` 且 `>= $6`）；满 600 秒后切入 `ACTIVE`。 |
| **`ACTIVE`** | 持续在白名单内 | 正常双边做市；若当前空仓，按最新价微调 `order_qty` 对齐 `10 USDC`。 |
| **`DRAIN_REDUCE_ONLY`** | 掉出当日白名单 | • 若 `pos_c == 0`：立即撤单、退订 WS、销毁实例。<br>• 若 `pos_c != 0`：立即撤掉加仓侧挂单，**仅在减仓侧保留 `GTX` 被动单**（0 费率出清）；若 2 小时后仍剩零头（通常 `<= 1` 份），贴盘口内 1 tick 被动出清后下线。 |

---

## 四、模块 3：实时行情输入与因果信号计算（每币独立实例）

对应源码：[`portfolio_mm/portfolio_glft.py`](portfolio_glft.py)。

### 1. 订阅 4 条公开行情流 + 1 条账户权威流
1. `{sym}usdc@bookTicker`：USDC 实时 BBO（`bb_c, ba_c`）
2. `{sym}usdc@aggTrade`：USDC 逐笔成交（每 100ms 记录偏离中价的最远成交深度，用于 GLFT `(A, k)` 拟合）
3. `{sym}usdt@bookTicker`：USDT 实时 BBO 价与量（`bb_u, ba_u, bq_u, aq_u`）
4. `{sym}usdt@aggTrade`：USDT 逐笔成交（维护 3 秒主动买卖成交额）
5. `User Data Stream`：唯一权威的订单状态、成交回报与持仓更新

### 2. 核心因果状态计算
* **USDT 实时微价偏离**（注意在 `hftbacktest 2.4.4` 中须用 `bid_qty_at_tick / ask_qty_at_tick` 绕开上游 `best_bid_qty` 绑定 Bug）：
  ```text
  mp_dev_u = 0.5 * (ask_u - bid_u) * (bq_u - aq_u) / (bq_u + aq_u)
  ```
* **600 秒滚动基差**：每 5 秒用过去 600 秒的 `mid_u - mid_c` 更新基差均值 `basis` 与标准差 `bsigma`（严格滞后 `grid_ns < now`）。
* **跨市场公允价**：
  ```text
  fair_px = mid_u - basis + 0.5 * mp_dev_u
  ```
* **GLFT 滚动拟合**：每 5 秒用过去 600 秒（6,000 个 100ms 步）USDC 成交深度分布与中价变化拟合 `(A, k, sigma)`，套 GLFT 闭式解（`gamma = 0.01`）得到 `(delta_glft, skew)`。
* **三层自适应半价差地板**：
  ```text
  base_half = min(100 bp, max(delta_glft, 3.0 bp, 2.5 * EMA_5m(half_spread_c), 3.5 * bsigma))
  ```
* **3 秒 USDT 主动订单流不平衡（仅 `a3_asym_12s`）**：
  ```text
  flow_3s = (V_buy_3s - V_sell_3s) / (V_buy_3s + V_sell_3s)  if (V_buy_3s + V_sell_3s) >= 500 USDT else 0.0
  ```

---

## 五、模块 4：报价与挂单管理参数表（两套实盘可选预设）

| 参数名 | `a1_single_12s`（极简首发推荐） | `a3_asym_12s`（进阶主力版） | 说明 |
| --- | :---: | :---: | --- |
| `order_usdc` | `10.0` | `10.0` | 每单名义价值（对齐 `lot` 且 `>= $6`） |
| `max_units` | `10`（试跑期 `5`） | `10`（试跑期 `5`） | 单币单边硬仓位上限 |
| `w_mp` | `0.5` | `0.5` | USDT 微价权重 |
| `gamma` | `0.01` | `0.01` | GLFT 风险厌恶系数 |
| `min_half_bp` | `3.0` | `3.0` | 最小半价差地板（bp） |
| `k_spr` / `k_bsig` | `2.5` / `3.5` | `2.5` / `3.5` | 盘口价差 EMA 与基差波动放大倍数 |
| `n_layers` | **`1`** | **`2`**（买1/买2、卖1/卖2） | 每侧挂单层数 |
| `layer_step_f` | — | **`1.50`** | 第 2 单相对第 1 单退后 `1.5 * base_half` |
| `asym_mode` | `0`（关闭） | **`1`**（开启） | 微观流 + 库存非对称防瀑布护盾 |
| `flow_enter / exit / hold` | — | **`0.45 / 0.25 / 3.0s`** | 3 秒迟滞锁定，防阈值抖动撤单 |
| `inv_cap_l2` / `widen_mult` | — | **`2.0` 份 / `1.40×`** | 持仓 >= 2 份或护盾开启时重仓侧缩为 1 层并放宽 1.4× |
| `vol_cap_mode` | `0`（关闭） | `0`（关闭） | 明确关闭（已证负贡献） |
| `threat_frac` / `min_tol_t` | `0.30` / `2 ticks` | `0.30` / `2 ticks` | 逆向威胁偏离死区 |
| `safe_frac` / `min_tol_s` | `0.55` / `3 ticks` | `0.55` / `3 ticks` | 顺向安全偏离死区 |
| `hard_frac` | `0.50` | `0.50` | 0ms 急撤红线（买单进入 `res_tick - 0.5*half_b` 立即撤） |
| `min_life_s` | **`12.0s`** | **`12.0s`** | 非紧急撤单最短存活时间 |
| `allow_inside_spread` | `True` | `True` | 允许贴盘口内，严格限幅 `bid <= ba_c - 1`, `ask >= bb_c + 1` |

### 订单管理 4 条工程铁律（`match_ladder_side`）
1. **Pass 1 精确价位零撤单**：现有挂单价格等于新目标数组中任意一档（如 `[100, 95] -> [95, 90]` 中的 `95`），**原地保留、0 撤单、保住队列优先级**。
2. **铁律防自撤**：只要 `order_tick == want_tick` 且该侧允许挂单，**绝不撤单**。
3. **在途单严格占位**：尚未收到 ACK 的新建/撤单在途指令计入槽位，保证任意时刻并发挂单数 `<= n_layers` 且绝不突破 `max_units`。
4. **`GTX` 拒单防死循环**：因 1ms 延迟跨盘口被 `GTX` 拒单后，等待下次行情变化或至少 `50ms` 冷却再重算，严禁同毫秒死循环重发。

---

## 六、模块 5：实盘独立风控与熔断清单

1. **单币亏损熔断**：单币当日（已实现 + 浮动）回撤 `>= $5.0`（试跑期 `$3.0`）→ 该币立刻切 `DRAIN_REDUCE_ONLY` 停止新开仓并发送 Telegram 告警。
2. **组合全局熔断**：全组合当日回撤 `>= $10.0`（约 10 个月历史最大回撤的 `3×`）→ 全部币切 `DRAIN_REDUCE_ONLY` 并暂停次日自动开仓直到人工复核。
3. **行情断流/陈旧熔断**：`USDC` 或 `USDT` 任一 `bookTicker` 超过 `3 秒` 无更新或 WS 重连 → 立即 `cancelAll` 撤光所有挂单，数据恢复稳定 `5 秒` 后再恢复报价。
4. **权威对账**：以 `User Data Stream` 为唯一成交权威，每 `30 秒` 调一次 REST `positionRisk` 与 `openOrders` 核对本地状态；出现未知孤儿单或仓位漂移立即撤单并进入对账恢复。
5. **动态 UFR / 撤单率保护**：单币每 10 秒下单+撤单硬上限 `20` 次；若某币连续 1 小时 `cxl/fill > 120`，自动将该币 `min_life_s` 从 `12s` 临时上调至 `20s`。

---

## 七、分阶段上线节奏

1. **Phase 1（Shadow 纸面同步，2–3 天）**：在 AWS Tokyo 每日 `00:05 UTC` 自动跑 `rolling_select.py` 输出 Top-3，接入真实 WS 行情跑策略决策（不发真单），核对延迟、断线恢复与估测撤单频率。
2. **Phase 2（极小资金真单验排队，5–7 天）**：开启 **Top-3**，每单 **`10 USDC`**、单币上限压半至 **`50 USDC`（5 份）**，优先用极简 **`a1_single_12s`**（`cxl/fill ≈ 23`、10 个月 `9/10` 胜），重点实测实盘 `1s / 5s` Markout 与单位成交净 bp 是否落在 `+1.5 ~ +4.0 bp`。
3. **Phase 3（正式小资金运行）**：Phase 2 口径吻合后，单币上限放开至 `100 USDC`，并对比切到 **`a3_asym_12s`** 跑 Top-3（`$300` 上限）或 Top-5（`$500` 上限）。

---

## 八、已证伪雷区备忘（切勿回退踩坑）

经过 7 代全因果回测与交叉代码审计，以下做法已证实为**负期望或代码隐患**，实盘及后续迭代严禁回退：
1. **VIP0 下频繁去 `USDT` 合约对冲**（`dual_hedge/` 实测）：USDT `2 bp` Maker（双边 `4 bp`）/ `5 bp` Taker 手续费墙必然吃干 `+1~1.6 bp` 毛利；该引擎仅适用于 VIP5+/MM 负返佣账户。
2. **窄间距 2 单预挂（`0.7× half`）**：大单砸盘时会同时双杀 `买1 + 买2`，使毒库存翻倍；必须保持 `1.5× ~ 1.8×` 宽间距 + 护盾/库存限层。
3. **静态写死选币全天候挂机**：山寨币流动性体制跨季度切换剧烈（如 `ORDI / PNUT` 上半年活跃亏钱、下半年冷门暴赚），必须每日/每周滚动选币。
4. **滞后性事后风控滤波器**（`-50 bp` Taker 止损、5m/15m 趋势停机、1m 波动率强拉偏斜）：在均值回归型做市上都会制造严重 whipsaw 反向割肉，边际贡献为负。
5. **数据转换与模拟器陷阱**：`order_qty` 严禁用未来中价；`hftbacktest` 盘口转换必须按原始行序 `clear-before-set` 并经官方 `correct_event_order + validate_event_order` 强校验；`hftbacktest 2.4.4` 的 `ROIVectorMarketDepth.best_bid_qty` 存在上游返回价格的 Bug，必须改用 `bid_qty_at_tick(bb)`。

---

## 九、仓库代码索引

* 每日滚动选币器：[`portfolio_mm/rolling_select.py`](rolling_select.py)
* 做市策略引擎：[`portfolio_mm/portfolio_glft.py`](portfolio_glft.py)
* 回测驱动与参数：[`portfolio_mm/portfolio_task.py`](portfolio_task.py)
* 回归与端到端单测：[`portfolio_mm/test_portfolio_mm.py`](test_portfolio_mm.py)
* Walk-Forward CI 流水线：[`.github/workflows/walkforward-mm.yml`](../.github/workflows/walkforward-mm.yml)
