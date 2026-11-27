# Kaggle_mm

微观价格预测 → 做市盈利的研究仓库。代码只在 GitHub 上编写，运行在 GitHub Actions 与私有 Kaggle notebook。

- 任务线：T4 延伸（USDC 永续 GLFT），独立于 `Huhabubu/mm` 的 T1 正式研究，不修改 mm。
- 基线：`Huhabubu/mm@1bc0e4f33ddb30357f2e57ebff8cc7e439945755` 的 `research/usdc_perp_glft_min` 与 `scripts/`，工作流内固定 checkout、原样复用。
- 数据：Tardis 免费日 binance-futures 2026-11-01；ETHUSDC 做市，ETHUSDT 作信号。原始 CSV / NPZ 只留在 runner 或 Kaggle 的 /tmp。
- 凭据：仅 GitHub secret `KAGGLE_API_TOKEN`。仓库只存代码与小型汇总。

## 阶段 A：每笔成交的逆向选择能否事先预测

目标 y = side * (mid(t+h) - price) / price * 1e4（bp；h = 100ms / 1s / 5s / 60s），即零挂单费下每笔成交的净边际，与 mm 的 markout_table 定义一致。

特征只用撤单仍来得及的信息：本地时间 <= 成交交易所时间 - 1ms - 1ns 的行情；自己的历史成交在 2 倍延迟后可见；持仓取上一个 100ms 采样。方向类特征乘以成交方向。

前半天（alpha_study 训练段）拟合，后半天检验。

预先登记的主设定：ridge、book+alpha 特征、目标 1s、剔除训练段预测分位最差 10% 的成交。验收：

1. 检验段按成交额加权的 1s markout 改善 >= 0.1bp（基线约 -0.52bp）；
2. 改善大于训练标签随机打乱 20 次的 95% 分位；
3. 60s markout 同时改善（> 0）。

少成交本身不算改善：比较的是每单位成交额的净边际。其余模型、特征组与分位只作诊断。

通过则进入阶段 B（报价模式 4：预测逆向选择超过半价差时单侧加宽或撤单，在回放内验证）；不通过则停下汇报。

## 运行

推送到 main（`fill_adverse/`、`tools/`、工作流）自动运行：runner 上单测与 15 分钟冒烟，然后私有 Kaggle notebook `kaggle-mm-fill-adverse` 跑全天，取回 `report.json` / `run.log` / `job_status.json`。