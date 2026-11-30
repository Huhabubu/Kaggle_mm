# Binance USDC-M 永续合约：宽点差 0% Maker 预埋接针与过冲回归策略 — 开发规格书

> **仓库与分支**：`Huhabubu/Kaggle_mm` @ `feat/perp-spread-arb`  
> **版本**：`v1.0-dev-spec`（2026-11-30）  
> **定位**：VIP0 零返佣账户（`USDC` 永续 Maker `0.0 bp` / Taker `5.0 bp`）、小资金起步（**`11.3 USDC`**）、AWS Tokyo `apne1-az4` 实盘开发的单一权威开发文档。  
> **状态**：**待完成 Gate 0（被动退出闭环 Shadow 影子模拟）验证后进入实盘编码与 `SAFE_LIVE` 试跑。**

---

## 1. 策略本质与实盘实证基线

### 1.1 为什么做这个策略（基于 10.61 小时真实盘口数据）

2026-11-29 23:06 至 2026-11-30 09:41（UTC+8），我们在 42 选 1 抽出的 AWS 东京 `apne1-az4` 实盘机 `tokyo-arb-az4`（`i-0ab843c5eb6652f27`，`c7i-flex.large`，`ws-fapi` 最优 P50 `785.6 µs`、4-IP 均速 `879.9 µs`）上，通过 [`live_spread_probe.py`](live_spread_probe.py) 连续采集了 **40 对双永续合约（80 条 `bookTicker` 流）、117,810,781 条实时行情、46,980 笔错位事件**，得到 4 条铁证：

1. **证伪方向 A（绝对不做）：公网 `USDT → USDC` Taker 延迟套利**
   - 联动真实存在（3 秒后 `USDC` 追涨 `+12 ~ +34 bp`），但窗口中位寿命仅 **`1.0 ~ 2.2 ms`**。
   - 币安 U 本位合约 `fstream` 无公开 SBE，JSON 行情传输耗时 `1.5 ~ 3.0 ms` + 发单 `0.6 ~ 0.8 ms` = `2.2 ~ 3.8 ms`。第 1 波 Colo 机器在 `0.6 ~ 1.4 ms` 内已扫光 90% 真突破；留给 `+2ms` 限价 IOC 的 10% 全是 `USDT` 假突破反杀毒单（`UDrft3 = -18.50 bp`，净亏 **`-11.23 bp`**）。
2. **证伪方向 B（绝对不做）：跨腿直接吃 `USDC-USDT` 原始价差**
   - 山寨 `USDC` 永续整晚稳定低于 `USDT` 永续 `10 ~ 27 bp`（资金费/汇率静态基差），10.6h 内不归零，且 VIP0 `USDT` 腿需付 `2~5 bp` 费率。
3. **证伪方向 C（绝对不做）：窄点差币（`c_spread <= 3 bp`）挂 Maker**
   - `ZEC`（点差 `1.71 bp`）、`1000PEPE`（`4.32 bp`）在最保守队尾成交口径下，3 秒中间价 Markout 为 **`-0.68 ~ -1.13 bp`**（纯毒流 PVP 战场）。
4. **实证正期望核心（本策略来源）：宽点差山寨 `USDC` 的 0% Maker 预埋接针 + 双向过冲回归**
   - **正向套利过冲现象实锤**（与 `Huhabubu/reverse_tri_arb` 同源，且永续可**多空双吃**）：当 `USDT` 急跌/急涨时，套利机器人在薄盘口 `USDC` 上于 `0.6 ~ 1.4 ms` 内把价格**砸过头 / 扫过头 `8 ~ 14 bp` 越过 `USDT` 公允价**（实测 `TRUMP -14.0/+13.5 bp`、`KAITO +12.3 bp`、`ENA +11.1 bp`、`WLFI -10.7 bp`、`BCH -10.1 bp`）。
   - **宽点差 0% Maker 保守队尾成交 3 秒中间价 Markout 全线大幅为正**：

| 币种 | 10.6h 穿价成交数 | 平均点差 | 3s 中间价 Markout（0% 费） | 中位数 | 被动对面一档 `mm3s` | Taker 强平 `mt3s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PNUTUSDC`** | 411 | `16.09 bp` | **`+5.25 bp`** | `+5.67 bp` | `+12.45 bp` | `-6.95 bp` |
| **`KAITOUSDC`** | 521 | `16.74 bp` | **`+4.77 bp`** | `+6.70 bp` | `+10.94 bp` | `-6.41 bp` |
| **`BOMEUSDC`** | 400 | `11.56 bp` | **`+3.86 bp`** | `+3.38 bp` | `+8.82 bp` | `-6.09 bp` |
| **`ETHFIUSDC`** | 350 | `11.52 bp` | **`+2.73 bp`** | `+2.43 bp` | `+7.02 bp` | `-6.55 bp` |
| **`BIOUSDC`** | 174 | `15.76 bp` | **`+2.72 bp`** | `+3.46 bp` | `+9.63 bp` | `-9.19 bp` |
| **`HYPEUSDC`** | 154 | `6.13 bp` | **`+2.63 bp`** | `+2.88 bp` | `+4.03 bp` | `-3.77 bp` |
| **`TIAUSDC`** | 128 | `10.13 bp` | **`+1.88 bp`** | `+1.53 bp` | `+5.13 bp` | `-6.37 bp` |

### 1.2 核心设计哲学（3 条不可违背的铁律）

1. **以“提前预埋”换取 `0 ms` 埋伏延迟**：不跟 Colo 拼 `2ms` 事后发单，提前在 4–6 个宽点差山寨 `USDC` 上双向预埋 `GTX` 0% Maker 地雷，把第 1 波 `0.6 ms` 套利砸过头和散户穿盘全接进兜里；同时靠 **`USDT` 锚定 + 急变毫秒撤单** 防范趋势毒流。
2. **以“单槽位一雷触发全盘秒撤”护住 `11.3 USDC`**：利用币安单向持仓模式同币双向挂单只冻结单边保证金的规则，低保证金铺 4–6 个币，**只要任意 1 个币刚成交，1ms 内全撤其余币预埋单**，全账户真实持仓硬锁在最多 1 笔 `$6`（真实有效杠杆 `0.53×`）。
3. **只靠 `GTX` 0% 被动分阶段出货，绝不轻易 Taker 砸宽点差**：宽点差币 Taker 强平一次吞掉 `5bp 费 + 6~8bp 半点差 ≈ 12bp` 成本。成交后绝不急着贱卖送 Taker 出场，先挂宽点差外侧吃回弹，逐级收敛，只在毒流破位或硬超时才启动逃生强平。

---

## 2. 技术选型与工程架构（C++20 vs Rust）

### 2.1 语言选型结论：**实盘引擎优先 C++20，前置 Shadow 验证用 Python**

| 维度 | **C++20（推荐 ✅）** | Rust |
| :--- | :--- | :--- |
| **资产复用率** | **~70% 直接复用 `Huhabubu/reverse_tri_arb`**：已实盘踩坑验证的 Binance WS 持久下单网关、Ed25519 签名、`-2011` 撤单对账、`UserData/RESULT` 权威状态机、`strict-FLAT` 启动恢复、`LatencyHistogram`、JSONL 审计日志 | 全部从零重写与重新实盘踩坑（工期多 1–2 周） |
| **当前宿主机适配** | `tokyo-arb-az4` 已预装 `gcc-c++ / cmake / openssl-devel`，8GB 盘无压力，编译只需数秒 | `rustup + cargo + target/` 占用 1.5–2.5 GB（8GB 盘较紧张），2 vCPU 编译慢，需 CI 交叉构建 |
| **热路径延迟** | `10–30 µs`（`simdjson` 零拷贝解析 + 预分配对象池，零 GC） | 同级别 `10–30 µs`（零 GC，编译期内存安全更优） |

> 若个人希望借新项目专项练手 Rust，亦完全可行（建议用 `tokio-tungstenite + rustls + simd-json` 并在 GitHub Actions 编译 release 二进制后同步到 `tokyo-arb-az4`），但本文档的模块接口与协议规范**语言无关**，C++20 / Rust 均可 1:1 落地。

### 2.2 建议模块划分（单进程事件驱动，无锁/单线程热路径）

```text
spread_arb_engine/
├── config/          # YAML 配置加载与硬上限校验（启动 fail-closed）
├── exchange/
│   ├── exchange_info.hpp   # 启动拉取 tickSize / stepSize / minNotional（整数定点数化）
│   ├── md_stream.hpp       # fstream 组合流（仅 9–15 条 bookTicker，双连接热备可选）
│   ├── user_stream.hpp     # listenKey 管理 + 30m keepalive + ORDER_TRADE_UPDATE 解析
│   └── ws_order_gw.hpp     # ws-fapi 持久 TLS/WS 连接 + Ed25519 签名 + 连接池保活
├── pricing/
│   ├── basis_tracker.hpp   # 60s / 300s 时间衰减截断 EMA 基差与 fair_px
│   ├── toxic_guard.hpp     # USDT 短时急变 + BTCUSDT 系统性急跌熔断器
│   └── mine_pricer.hpp     # 浅埋宽点差档 / 深坑过冲档价格计算（整数 tick 对齐）
├── core/
│   ├── slot_fsm.hpp        # 全局单槽位状态机 + One-Triggers-Cancel-All
│   ├── exit_manager.hpp    # 3 阶段被动 GTX 退出 + 毒流逃生 + 硬止损/硬超时
│   ├── risk_guard.hpp      # 仓位/杠杆/日亏 Kill Switch/连亏冷静期/行情健康检查
│   └── reconciler.hpp      # -2011 撤单对账 + 启动/断线 strict-FLAT 恢复
└── telemetry/
    ├── audit_logger.hpp    # 异步环形缓冲 JSONL 审计落盘（不阻塞热路径）
    └── latency_hist.hpp    # wire->ACK、fill->cancel_others、local-T 实时直方图
```

---

### 2.3 高频基建与低延迟工程规范（V1 必做 vs V2 扩容）

结合行业高频做市基建基准与我们在 `tokyo-arb-az4`（`i-0ab843c5eb6652f27`）上的实测校准，以下工程铁律纳入本策略开发标准：

#### A. 延迟基准对齐（`tokyo-arb-az4` 实测 vs 行业标准）
* **行业东京 `apne1-az4` 合约基线**：`Futures P50 (local_ts - T) = 1.3 ~ 1.8 ms`。
* **当前实盘机 `tokyo-arb-az4` 实测**：
  * 单流 C++ `btcusdt@bookTicker`：`local_ts - T` P50 = **`1.329 ms`**（`min 0.52 ms`，TCP `291 µs`）——**已达标并处于基线最下沿**；
  * `ws-fapi` 下单口：最优 P50 = **`0.786 ms`**，4-IP 均速 **`0.880 ms`**（全 IP `< 0.97 ms`）；
  * 昨晚 80 条流合并单连接 Python 探针 P50 升至 `2.41 ms`，原因是单连接塞入 80 流；实盘精简至 **9–13 条流 + C++20 零拷贝 + 双轨订阅** 后目标稳控在 **`1.3 ~ 1.6 ms`**。

#### B. V1 阶段必做的 5 条低延迟铁律
1. **零堆分配热路径（Zero-Allocation Hot Path）**：系统启动时一次性预分配订单对象池、定长环形缓冲（RingBuffer）、JSON 解析缓冲与 WS 发送缓冲；**盘中交易热路径严禁任何临时 `new` / `malloc` / 容器动态扩容**（彻底消除内存碎片与分配器锁抖动）。
2. **零拷贝 JSON 解析（Zero-Copy Codec）**：行情与私有回报采用 `simdjson`（On-Demand 原地扫描）或定制零拷贝字段解析器，仅提取 `s / b / B / a / A / T / u / X / l / L` 必要字段，不构建 DOM 树，单条解析压至 `< 10 µs`。
3. **双轨行情订阅（Dual-Feed Redundancy）**：对同一组 9–13 条 `bookTicker` 建立 **2 条独立 TLS/WS 连接**（优先绑定不同的低延迟 `fstream` 入口 IP），按 symbol 维护最新 `updateId (u)` 去重——**哪条先到用哪条，后到直接丢弃**；单线抖动、丢包或 24h 主动轮换重连时实现零中断无缝接管，显著削平 P95/P99 尾延迟。
4. **单进程无锁 SPSC RingBuffer + CPU 绑核**：V1 仅跑单策略 4–6 币，采用单进程多线程架构（`IO 行情线程` → 无锁 SPSC `RingBuffer` → `策略核心线程` → 无锁 `RingBuffer` → `异步审计落盘线程`），比跨进程 IPC 更轻更快，且将 IO 与策略线程分别绑定不同物理/逻辑核（`pthread_setaffinity_np`），避免上下文切换与缓存失效。
5. **下单连接池预热保活**：`ws-fapi` 主/备两条长连接在启动时完成 TLS 握手与心跳保活（定时 ping 防 NAT 断流），指令生成后直接写入预分配帧缓冲裸发，禁止发单瞬间临时建连。

#### C. 行情通道选型：`@bookTicker` vs `@depth@0ms`
* **V1（纯 L1 BBO 足够）**：主行情统一用 `<sym>@bookTicker`（币安合约原生事件驱动无节流推送，包体最小、极端波动下 BBO 通常比 L2 更快）。
* **V2（需要 L2 多档深度 / `TD_NEXT_BOOK_LEVEL` / 队列深度估计）**：可叠加非公开档位 `<sym>@depth@0ms`（事件驱动增量 L2），但**必须严格实现 `U / u / pu` 序列号连续性校验**（任何 `pu != prev_u` 断号立刻作废本地簿并重建快照），并知悉极端插针行情下币安服务端仍可能动态合包。

#### D. V2 资金扩容后再上的 2 项基础设施升级（V1 预留接口，不过度工程化）
1. **网卡与公网 IP 物理分离（ENI + EIP Separation）**：配置文件预留 `md_bind_ip` 与 `order_bind_ip` 绑定参数。V1 单机仅 9–13 条流（`< 1 MB/s` vs `12.5 Gbps` 网卡），无拥堵风险；V2 扩至多策略/大资金时，为行情与发单分别绑定独立 ENI/EIP，防止极端行情收包洪水拖垮发单队列。
2. **宿主机升配（`c7i-flex.large` → `c7i.xlarge` / `c8i.xlarge`）**：当前免费抵扣金与 `$11.3` 起步阶段用 `c7i-flex.large`（2 vCPU / 4 GB）完全够用；盈利加仓后迁至非 `-flex` 独占 CPU 的 `c7i.xlarge` / `c8i.xlarge`（4 vCPU / 8 GB，更大 L3 缓存、消除共享核长尾抖动），仍在 `apne1-az4` 按同口径 Hunting 选机。

---

## 3. 核心数学模型与定价规则

### 3.1 订阅清单（极简低延迟）

仅订阅 **4–6 个目标币的 `USDC` + `USDT` `bookTicker`** + **`btcusdt@bookTicker`** = **共 9–13 条流**（相比昨晚 80 条流减少 85% 负载，预期 `fstream` 中位滞后压回 `~1.3–1.6 ms`）。

### 3.2 滚动基差与公允价（剥离静态 `-10 ~ -27 bp` 基差）

对每个目标币 `i`，同时维护 `USDC` 与 `USDT` 最新 BBO：
$$m^C_t = \frac{b^C_t + a^C_t}{2}, \qquad m^U_t = \frac{b^U_t + a^U_t}{2}, \qquad \text{raw\_basis}_t = \left(\frac{m^C_t}{m^U_t} - 1\right) \times 10^4$$

使用**时间衰减 + 创新截断（Winsorized）EMA**，避免单次大错位污染基差基线：
$$\Delta_t = \text{clip}\big(\text{raw\_basis}_t - \hat{B}_{t-},\; -10\text{ bp},\; +10\text{ bp}\big)$$
$$\hat{B}_t = \hat{B}_{t-} + \big(1 - e^{-\Delta t / \tau}\big)\Delta_t, \qquad \tau = 60\text{ s}$$

校准后的 `USDC` 公允价：
$$\text{fair\_mid}_t = m^U_t \cdot (1 + \hat{B}_t \times 10^{-4}), \quad \text{fair\_bid}_t = b^U_t \cdot (1 + \hat{B}_t \times 10^{-4}), \quad \text{fair\_ask}_t = a^U_t \cdot (1 + \hat{B}_t \times 10^{-4})$$

> **预热约束**：单币必须满足成对更新 `>= 20` 次且预热满 `>= 60 s` 后，才允许进入预埋挂单状态。

### 3.3 毒性速度滤网（防逆势接飞刀 + 防系统性瀑布）

对每个币的 `USDT` 中间价及全局 `BTCUSDT` 中间价，维护滑动环形窗口（`2 s` 与 `5 s` 收益率）：
$$r^U_{2s} = \left(\frac{m^U_t}{m^U_{t-2s}} - 1\right)\times 10^4, \qquad r^{\text{BTC}}_{2s} = \left(\frac{m^{\text{BTC}}_t}{m^{\text{BTC}}_{t-2s}} - 1\right)\times 10^4$$

* **单币方向封禁（毒性撤单）**：
  * 若 $r^U_{2s} \le -\theta_{\text{tox}}$（默认 `-5.0 bp`）：**立刻撤销该币 `BUY` 预埋单并封禁买侧 `cooldown_tox_ms = 5000 ms`**（`USDT` 正在急跌，绝不接飞刀）；
  * 若 $r^U_{2s} \ge +\theta_{\text{tox}}$（默认 `+5.0 bp`）：**立刻撤销该币 `SELL` 预埋单并封禁卖侧 `5000 ms`**。
* **全局 `BTC` 联动熔断**：
  * 若 $r^{\text{BTC}}_{2s} \le -12\text{ bp}$：立即撤掉**全盘所有山寨 `BUY` 预埋单**，冷静 `10 s`；
  * 若 $r^{\text{BTC}}_{2s} \ge +12\text{ bp}$：立即撤掉**全盘所有山寨 `SELL` 预埋单**，冷静 `10 s`。

### 3.4 预埋地雷定价（支持浅埋 / 深坑双档可配置）

只允许在当前 `USDC` 点差 $s^C_t = \frac{a^C_t - b^C_t}{m^C_t}\times 10^4 \ge s_{\min}$（默认 **`6.0 bp`**）时预埋。挂单价格严格按 `PRICE_FILTER.tickSize` 定点向下（买）/ 向上（卖）取整，且**硬约束绝不挂进盘口内侧做 PVP**：

* **买单地雷价 $P_{\text{buy}}$（做多接超跌）**：
  $$P_{\text{buy}} = \min\!\Big(\; b^C_t,\;\; \big\lfloor \text{fair\_bid}_t \cdot (1 - \delta_{\text{pit}} \times 10^{-4}) \big\rfloor_{\text{tick}} \;\Big)$$
* **卖单地雷价 $P_{\text{sell}}$（做空接超涨）**：
  $$P_{\text{sell}} = \max\!\Big(\; a^C_t,\;\; \big\lceil \text{fair\_ask}_t \cdot (1 + \delta_{\text{pit}} \times 10^{-4}) \big\rceil_{\text{tick}} \;\Big)$$

| 预设档位 | 坑深 $\delta_{\text{pit}}$ | 定位与预期节奏（4–6 币合计） |
| :--- | :---: | :--- |
| **A 档：宽点差浅埋** | `6 ~ 8 bp` | 贴近宽点差一档外侧，预期 **`15 ~ 40 笔/小时`**，吃流动性溢价 + 局部超跌 |
| **B 档：过冲深坑（`reverse_tri_arb` 风格）** | `10 ~ 15 bp` | 挂在买一/卖一更深处，预期 **`2 ~ 8 笔/小时`**，专吃 `0.6ms` 套利砸过头肥单 |

### 3.5 防刷频改单滞回带（Requote Hysteresis）

严禁每条 `bookTicker` 都撤单重挂（防触发币安 API 限频和失去队头位置）：
* 仅当以下任一条件成立时才撤单/改单：
  1. **防被反杀（立即撤）**：现有挂单距离 `fair_bid / fair_ask` 的安全垫收窄到 `< delta_min_safe`（如 `delta_pit - 2.5 bp`）→ **立刻撤单**；
  2. **跟丢太远（惰性移位）**：现有挂单偏离目标价超过 `delta_reprice_far`（如 `>= 4.0 bp`）且距上次改单已满 `min_requote_ms = 1000 ms` → 撤旧挂新；
  3. **毒性/熔断触发** → 立即撤单。

---

## 4. 全局单槽位状态机（Single-Slot FSM）

```mermaid
stateDiagram-v2
    [*] --> BOOT_RECOVERY
    BOOT_RECOVERY --> WARMUP: 确认0挂单0持仓(strict-FLAT)
    WARMUP --> ARMED_PREMINE: 60s基差预热完成且行情健康
    ARMED_PREMINE --> TRIGGERED_CANCEL_OTHERS: 任意1币收到成交(PARTIALLY_FILLED/FILLED)
    ARMED_PREMINE --> HALTED: 日亏KillSwitch / 连续异常
    TRIGGERED_CANCEL_OTHERS --> EXIT_STAGE_1: 并发撤掉所有其他预埋单并挂出首张GTX平仓单
    EXIT_STAGE_1 --> EXIT_STAGE_2: 超过T1(10s)未平完
    EXIT_STAGE_1 --> EXIT_EMERGENCY: USDT破位毒流止损(-12bp)
    EXIT_STAGE_2 --> EXIT_EMERGENCY: 超过T2(30s)或破位止损
    EXIT_STAGE_1 --> COOLDOWN: 持仓归零(pos=0)
    EXIT_STAGE_2 --> COOLDOWN: 持仓归零(pos=0)
    EXIT_EMERGENCY --> COOLDOWN: 逃生GTX或Taker强平归零(pos=0)
    EXIT_EMERGENCY --> HALTED: 强平后对账异常(fail-closed)
    COOLDOWN --> ARMED_PREMINE: 冷却结束且风控通过
    COOLDOWN --> HALTED: 触及日亏损或连亏上限
```

### 关键并发语义（防双边同时成交）
* 在 `ARMED_PREMINE` 状态下，4–6 个币各自挂着买/卖地雷；
* 收到 User Data Stream 的 `ORDER_TRADE_UPDATE`（`X == PARTIALLY_FILLED` 或 `FILLED`）时：
  1. **1ms 内**立刻切换状态为 `TRIGGERED_CANCEL_OTHERS`，向所有其余在途预埋单并发下发 `order.cancel`（包括成交币的另一侧挂单！）；
  2. 若万一在撤单在途的 `1ms` 极小窗口内，出现**第 2 个币也同时成交**：状态机支持将所有非零持仓纳入 `ExitManager` 依次/并行按同一套被动退出规则清零，在**全账户所有币持仓全部归零之前，严禁回到 `ARMED_PREMINE`**；
  3. 撤单返回 `-2011 Unknown order sent` 时，沿用 `reverse_tri_arb` 的权威对账规则：立即 `order.status` 查询终态，绝不盲目假定已撤单。

---

### 4.2 单笔订单严格生命周期状态机（零灰色地带）

除全局槽位状态机外，**每一张挂单**都必须维护独立且不可跳步的严格状态机：

```text
IDLE → PENDING_NEW → NEW → PARTIALLY_FILLED → FILLED (终态)
                  ↘        ↘                 ↘
               REJECTED   PENDING_CANCEL ──→ CANCELED / EXPIRED (终态)
                                 ↘
                           UNKNOWN_RECONCILING (触发 fail-closed 权威对账)
```

* **严禁灰色地带**：`PENDING_NEW` 或 `PENDING_CANCEL` 期间绝不允许假设订单已生效或已撤销；在撤单回报确认前，`PARTIALLY_FILLED / FILLED` 仍可能到达，状态机必须优先认领成交。
* **断网 / 超时 / `-2011` 兜底**：任何单子超过 `order_ack_timeout_ms`（如 `2000 ms`）未收到 ACK/终态，或撤单返回 `-2011`，立即转入 `UNKNOWN_RECONCILING` → 暂停一切新开仓 → 调用 `order.status` + `positionRisk` 收敛到交易所权威终态，无法调和则直接触发 `HALTED`（宁停机不裸奔）。

---

## 5. 三阶段被动出货引擎（ExitManager）

设持仓方向 $s \in \{+1\text{ 多}, -1\text{ 空}\}$，真实成交均价 $P_{\text{entry}}$，当前实时 `USDT` 校准公允价 $\text{fair\_mid}_t$。**所有平仓单强制 `reduceOnly = true`**。

| 阶段 | 触发时机 | 订单类型 | 目标挂单价（以做多平仓 `SELL` 为例；做空对称） | 设计目的 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1：收割期** | `0 ~ 10 s` | `LIMIT GTX`（0% 费） | $\max\!\big(a^C_t,\; \lceil \max(\text{fair\_mid}_t, P_{\text{entry}}) \cdot (1 + 3\text{ bp}) \rceil_{\text{tick}}\big)$ | **绝不贱卖给对手盘送温暖**，吃足宽点差回归（目标 `+5 ~ +12 bp`） |
| **Stage 2：收敛期** | `10 ~ 30 s` | `LIMIT GTX`（0% 费） | 逐步下移至 $\max\!\big(b^C_t + 1\text{ tick},\; \lceil \min(a^C_t,\; \text{fair\_mid}_t) \rceil_{\text{tick}}\big)$（优先保本微利 `+1 ~ +2 bp`） | 加速平仓回收单槽位，提高资金周转率 |
| **Stage 3A：毒流逃生** | `USDT` 破位浮亏超 `-12 bp` 或超时 `30 ~ 50 s` | `LIMIT GTX`（0% 费） | 抢挂盘口最前 `b^C_t + 1 tick`（不穿盘），每 `1.5 s` 紧跟盘口试逃 `5 ~ 15 s` | 宁可小亏 2–4 bp 逃生，尽量省下 12 bp Taker 宽点差惩罚 |
| **Stage 3B：硬止损/硬超时** | 浮亏触及 **`-25 bp`** 或持仓达 **`60 s`** 硬上限 | `MARKET` / 穿盘 `IOC`（`reduceOnly=true`） | 直接吃对手盘清仓 | 兜底防爆雷，单笔 `$6` 极端最大亏损约 **`$0.015`** |

---

## 6. 资金分配与 6 道风控铁闸（`11.3 USDC` 起步配置）

### 6.1 已实盘核验的币安合约规则（`2026-11-30 exchangeInfo`）
* 候选池全部 11 币（`PNUT/KAITO/BOME/ETHFI/BIO/HYPE/TIA/WLFI/TRUMP/WIF/ORDI` 的 `*USDC` 永续）：**`MIN_NOTIONAL = 5 USDC`**，`maintMarginPercent = 2.5%`。
* **单向持仓模式（One-Way Mode）**：同币挂 1 买 + 1 卖，仅冻结单边初始保证金 `max(buy_notional, sell_notional) / leverage`。

### 6.2 `11.3 USDC` 资金配置表

| 参数 | 起步阶段（1–2 周验证） | 扩展阶段（验证正收益后） |
| :--- | :--- | :--- |
| 资金总额 | `11.3 USDC` | `11.3 USDC`（盈利复利后可增至 `$50+`） |
| 活跃标的数 | **4 币**（`PNUT / KAITO / BOME / ETHFI`） | **6 币**（加 `BIO / HYPE`） |
| 单笔名义金额 | **`$6.0 USDC`**（确保 `qty * px >= $5.2`） | **`$6.0 USDC`** |
| 杠杆设置（仅省挂单冻结） | **`5×`**（每币冻结 `$1.20`，4 币总冻 `$4.80`，余 `$6.50` 缓冲） | **`8×`**（每币冻结 `$0.75`，6 币总冻 `$4.50`，余 `$6.80` 缓冲） |
| 全局最大同时持仓 | **硬锁 `1 笔`（`$6`，真实有效杠杆 `0.53×`）** | **硬锁 `1 笔`（`$6`，真实有效杠杆 `0.53×`）** |

### 6.3 6 道硬风控铁闸（全部写死在 `RiskGuard`，策略层不可绕过）

1. **强制 `GTX` + `reduceOnly`**：所有开仓单 `timeInForce = GTX`（遇 `-5022 Post Only rejected` 视为正常忽略，绝不降级成普通 `GTC/IOC`）；所有平仓单 `reduceOnly = true`。
2. **单槽位全局互斥**：全账户 `open_position_count > 0` 时禁止任何新开仓。
3. **日亏损 Kill Switch**：当日已实现 + 未实现净亏损 `<= -$0.50 USDC`（本金 `4.4%`）→ 立刻全撤 + 清仓 + 进入 `HALTED` 停机并告警。
4. **连亏与单币拉黑**：单币连续 2 笔触发 Stage 3 止损 → 该币拉黑冷静 **15 分钟**；全账户连续 3 笔触发 Stage 3B 强平 → 全局 `HALTED`。
5. **行情与连接自检**：`fstream` 断连、任意目标币 quote age `> 5000 ms`、1 分钟 `local_ts - T` P50 `> 50 ms`、或 User Data Stream 断线 → 立即全撤挂单，退回 `WARMUP`。
6. **API 限频与撤单风暴保护**：本地令牌桶限制下单/撤单速率 `<= 10 req/s`（远低于币安合约限制），防止异常行情死循环刷单被封 IP。

---

## 7. 币安合约接口与关键异常处理

| 接口 | 地址 / 方法 | 关键参数与注意事项 |
| :--- | :--- | :--- |
| 公开行情 | `wss://fstream.binance.com/stream?streams=...` | 仅订 9–13 条 `<sym>@bookTicker`；每 24h 前主动平滑重连 |
| WS 下单网关 | `wss://ws-fapi.binance.com/ws-fapi/v1` | **Ed25519 API Key**（比 HMAC 签名快 10×）；方法 `order.place` / `order.cancel` / `order.status`；开仓 `newOrderRespType=ACK`，平仓/查询 `RESULT` |
| 账户私有流 | `POST /fapi/v1/listenKey` + `wss://fstream.binance.com/ws/<listenKey>` | 每 30 分钟 `PUT /fapi/v1/listenKey` 续期；以 `ORDER_TRADE_UPDATE` 为成交与持仓更新主权威 |
| `-5022` 拒单 | `GTX` 触发 Post-Only 拒绝 | 正常微结构现象：记录计数，不重试吃单，等下一轮定价 |
| `-2011` 未知订单 | 撤单时订单已成交或已撤 | 必须立刻调用 `order.status` 或等待 `ORDER_TRADE_UPDATE` 确认终态，绝不盲猜 |
| 启动/断线恢复 | `GET /fapi/v3/positionRisk` + `GET /fapi/v1/openOrders` | 启动时若存在非零仓位或遗留挂单，先执行 `strict-FLAT` 清理再允许进入 `WARMUP` |

---

## 8. 参考配置 Schema 与审计日志字段

### 8.1 默认配置模板（`config/micro_live.yaml`）

```yaml
mode: SHADOW # SHADOW | MICRO_LIVE
account:
  quote_asset: USDC
  one_way_mode: true
  leverage: 5
  order_notional_usd: 6.0
  max_active_positions: 1
  daily_loss_limit_usd: 0.50
  max_consecutive_hard_stops: 3

universe:
  anchor_btc: BTCUSDT
  symbols: [PNUT, KAITO, BOME, ETHFI] # 扩展可加 BIO, HYPE, TIA
  min_usdc_spread_bp: 6.0

pricing:
  basis_ema_tau_sec: 60.0
  basis_clip_bp: 10.0
  warmup_sec: 60
  pit_offset_bp: 8.0          # A档浅埋 6~8bp；B档深坑 10~15bp
  min_safe_offset_bp: 5.5     # 低于此安全垫立刻撤单
  reprice_drift_bp: 4.0       # 偏离超过此值且满1s才改单
  min_requote_ms: 1000

toxicity:
  usdt_2s_halt_bp: 5.0
  usdt_halt_cooldown_ms: 5000
  btc_2s_halt_bp: 12.0
  btc_halt_cooldown_ms: 10000

exit:
  stage1_sec: 10
  stage1_min_profit_bp: 3.0
  stage2_sec: 30
  toxic_escape_loss_bp: -12.0
  hard_stop_loss_bp: -25.0
  hard_timeout_sec: 60
  symbol_loss_cooldown_sec: 900
```

### 8.2 必备 JSONL 审计事件（`audit.jsonl`）

每笔完整 Cycle（开仓成交 → 归零平仓）必须落盘一条闭环记录，用于每日复盘与策略迭代：
* `cycle_id`, `symbol`, `side`, `entry_ts_utc`, `exit_ts_utc`, `hold_ms`
* `entry_px`, `exit_px`, `qty`, `notional_usd`, `entry_fee_usdc`, `exit_fee_usdc`
* `pit_offset_at_fill_bp`, `c_spread_at_fill_bp`, `usdt_2s_ret_bp`, `btc_2s_ret_bp`
* `exit_stage`（`STAGE1_GTX / STAGE2_GTX / STAGE3A_ESCAPE_GTX / STAGE3B_HARD_STOP / STAGE3B_TIMEOUT`）
* `cancel_others_latency_us`, `entry_mid_3s_markout_bp`, `net_pnl_bp`, `net_pnl_usdc`

---

## 9. 四阶段开发与上线验收门禁（不可跳步）

| 阶段 | 交付物 | 通过门禁（Pass Criteria） |
| :--- | :--- | :--- |
| **Gate 0：被动退出闭环 Shadow 模拟** | 在 `tokyo-arb-az4` 上运行 0 密钥只读影子模拟器（按本规格完整模拟预埋 + 毒流撤单 + 3 阶段被动 `GTX` 退出 + 强平止损，连续跑 12–24h） | ① 浅埋/深坑档位全闭环净 PnL > 0；② Stage 1+2 被动退出占比 `>= 80%`；③ Stage 3B 强平占比 `< 10%`；④ 确定最终最优 `pit_offset_bp`（`6 / 8 / 10 / 12 bp`） |
| **Gate 1：C++20 核心与确定性测试** | 完成 `slot_fsm` / `mine_pricer` / `exit_manager` / `reconciler` 与单元测试 + ASan/UBSan 零报错 | 100% 覆盖双币并发成交、`-5022` 拒单、`-2011` 撤单对账、断线恢复、Kill Switch 熔断 |
| **Gate 2：`SAFE_LIVE` 小额首跑（`11.3 USDC`）** | 仅开启 2 个币（`PNUT + KAITO`），跑 2–4 小时人工盯盘 + 全量 `audit.jsonl` 核对 | 0 次非预期 Taker 开仓、0 次残余仓位、实盘成交价/退出率与 Shadow 偏差可控 |
| **Gate 3：4–6 币无人值守运行** | 扩至 4–6 币（仍硬锁单槽位 `$6`），接入每日选币体检（复查点差与 Markout） | 连续 7 天净值稳定正增长后再考虑加仓或放宽至双槽位 |
