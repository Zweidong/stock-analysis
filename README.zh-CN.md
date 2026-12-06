# Stock Analysis（智能多市场股票分析与预测市场决策引擎）

[English](README.md) | **简体中文**

一个本地优先的智能多市场股票分析引擎，融合 **多源容灾行情与基本面**、**100 分趋势交易评分**、**14 组机构级量化多因子**、**RACPE 1日/5日/20日价格上下限预测**、**20 套交易策略**、**质量门控 Polymarket 预测市场动态融合** 以及 **按需触发的 Reddit / TikTok 跨平台舆情**，同时支持命令行独立运行、定时自动化与 AI 对话零 API Key 调用。

> 核心交易纪律与决策仪表盘架构灵感源自 [ZhuLinsen/daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis)（MIT License），按需社交舆情桥接自 [mvanhorn/last30days-skill](https://github.com/mvanhorn/last30days-skill)。

---

## 核心特性

1. **7 大市场识别与多源容灾数据流**（`src/market_context.py`、`src/data_fetcher.py`）
   - 支持 **A 股**（沪/深/北/ETF）、**港股**、**美股**、**日股**（`.T`）、**韩股**（`.KS`/`.KQ`）、**台股**（`.TW`/`.TWO`）、**澳股**（`.AX`）。
   - 自动多源降级：`Tencent 直连 -> AkShare -> Baostock -> YFinance`。
   - 自动补充实时估值（PE/PB/总市值/换手率/量比）、财报与分红、A 股 CYQ 筹码分布及主力资金流向。
2. **趋势交易 100 分技术评分体系**（`src/stock_analyzer.py`、`src/rsi.py`）
   - 均线排列（`MA5/MA10/MA20/MA60`，30 分）、严进不追高乖离率（20 分）、量能形态（15 分）、均线支撑（10 分）、`MACD(12,26,9)`（15 分）、TA-Lib 口径 Wilder `RSI(6/12/24)`（10 分）。
3. **14 组机构级量化多因子引擎**（`src/quant_factors.py`）
   - 布林带 `(20,2)` 与 Squeeze、无前视偏差唐奇安通道、`ATR(14)` 吊灯 `2xATR` 追踪止损与 `2R` 止盈、`HV20`、`VCP` 波动收缩、`KDJ(9,3,3)`、Wilder `ADX(14)/+DI/-DI`、`OBV` 量价背离、`VWAP20`、`MFI(14)`、多周期 `ROC`、60 日最大回撤与年化夏普比率。
4. **RACPE 多周期价格上下限预测与 Walk-Forward 回测**（`src/price_bounds.py`、`src/pm_quant.py`、`src/storage.py`）
   - 基于分周期因果 `Yang-Zhang (20/60/120日)` + `RiskMetrics EWMA (λ=0.94)` 混合波动率（含 Squeeze 收敛重加权）、市场状态自适应有界漂移与均值回归锚点，以及无前视偏差滚动加权共形分位数校准，输出 **1日 / 5日 / 20日** 核心区间（80%）与极端风控边界（95%）。
   - 结合关键均线/布林/唐奇安/筹码等结构位共振软吸附，并自动执行涨跌停硬截断（A 股 ±10%/±20%/±30%/ST ±5%、台股 ±10%、韩股 ±30%）。
   - 内置 SQLite `price_bound_predictions` 双轨对照表（纯量化 vs. PM 融合），到期自动核验命中率与对数 Winkler 区间评分，并提供 `main.py backtest` 与 `BOLL(20,2)`、`2xATR(14)` 基线对比。
5. **质量门控 Polymarket 动态融合与产业链代理映射（默认开启，0 费用）**（`src/intel_fetcher.py`、`src/pm_quant.py`、`config/pm_proxies.yaml`）
   - 直连 Polymarket Gamma 公开 API（`gamma-api.polymarket.com`），**不消耗任何付费 API 额度**。
   - 内置常见标的→实体/高管/产品别名映射与严格词边界过滤（防止 `MU` 误匹配曼联等噪音），支持价格阶梯定向召回，优先排序企业/财务/价格盘口并自动过滤八卦盘口。
   - 聚焦 **% 赔率** 与 **1日 / 1周 / 1月变动（pct）**，自动触发高风险预警（负面盘口 ≥ 50% 或周涨幅 ≥ +15 pct）；并通过价差（剔除 `spread > 0.25`）、流动性与到期匹配质量门控，按 `Tier 1/2/3` 及宏观兜底计算动态融合权重、赔率动量漂移偏置与事件熵跳跃方差。
   - 严格区分三种作用域（`stock` / `supply_chain_proxy` / `macro_fallback`）：针对 A 股/港股/全球产业链标的（如 AI 光模块/服务器、半导体、黄金、新能源、油气及加密概念股），通过 `config/pm_proxies.yaml` 与 60 日滞后滚动相关性动态 β 校准引入海外代理盘口，并与个股策略路由严格隔离；无匹配代理时自动回退宏观风向标。
6. **按需叠加 Reddit / TikTok 社区舆情**（`src/intel_fetcher.py`）
   - 仅在显式传入 `--social reddit,tiktok` 时才调用本机 `last30days` 引擎，日常分析 **0 社交额度消耗**；支持 `default`（完整深度）与 `quick`（快速省额度）两档。
7. **20 套交易策略自动匹配 + 双层仪表盘（完整归档 + AI 手机总结）+ 企业微信单条直达**（`src/strategy_router.py`、`src/decision_engine.py`、`src/storage.py`、`src/notifier.py`）
   - 自动识别市场状态并从 20 套内置 YAML 策略中匹配最优策略（`--strategy auto`，支持 `main.py match` 查看 Top 候选排名）。
   - 自动附带对应市场核心基准指数与异动必查提醒，配合 Canonical 5 档动作口径、市场阶段护栏与 `1日/5日/20日` 价格上下限区间及历史双轨核验表现。
   - 保持 Layer 1 完整决策仪表盘原样式归档不变，同时新增 Layer 2 **AI 手机总结版**（一段话速览、一句话利好/风险、Top 3 Polymarket、关键压力位、预测区间、观察条件与可执行策略方案），并内置企业微信 Emoji 清洗器避免客户端方块乱码、单只标的单条直达。

---

## 系统架构

```mermaid
flowchart LR
    U["CLI / AI 对话 / 定时任务"] --> M["market_context.py\n7大市场识别与交易阶段判定"]
    M --> D["data_fetcher.py\n多源容灾行情 + 估值/财报/筹码"]
    PX["config/pm_proxies.yaml\n产业链与资产代理映射"] --> P
    U --> P["intel_fetcher.py (Layer A)\nPolymarket Gamma 直连 (默认开启 | 0额度)"]
    U -. "仅在 --social 指定时触发" .-> S["intel_fetcher.py (Layer B)\n桥接 last30days (Reddit / TikTok)"]
    D --> T["stock_analyzer.py + quant_factors.py\n100分趋势评分 + 14组量化多因子"]
    D --> PB["price_bounds.py + pm_quant.py\nRACPE 1/5/20日上下限 & 质量门控PM融合"]
    P --> PB
    ST["strategies/*.yaml\n20套交易策略"] --> E["decision_engine.py\n上下文融合 + 护栏校验 + 仪表盘渲染"]
    T --> E
    PB --> E
    P --> E
    S --> E
    E --> DB["storage.py\nSQLite 历史评分、赔率快照 & 双轨上下限核验"]
    E --> N["notifier.py\n企业微信 Webhook 自动分段推送"]
```

---

## 快速开始

### 1. 克隆项目与安装依赖

```bash
git clone https://github.com/Zweidong/stock-analysis.git
cd stock-analysis
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. 配置环境变量（按需）

如需开启企业微信推送或指定自定义 `last30days` 路径，复制模板生成本地 `.env`：

```bash
cp .env.example .env
```

在 `.env` 中填入你自己的配置（**`.env` 已被 `.gitignore` 严格忽略，切勿提交到 Git**）：

```ini
WECHAT_WEBHOOK_URL=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR_KEY_HERE
STOCK_LIST=600519,hk00700,NVDA,AAPL
```

---

## v1.4 本地网页版

解压 v1.4.0 发行 ZIP 或检出 `v1.4.0` 标签，在项目根目录使用 Python 3.10 或更新版本安装依赖。在已激活的虚拟环境中运行 `python local_web.py`，打开 `http://127.0.0.1:8765/`。

网页支持批量量化分析、桌面与手机布局、按需查询 Polymarket、Reddit、TikTok 与新闻、市场复盘、区间回测和本地 Markdown 报告。可用 `--history-db` 以只读模式访问现有 SQLite 历史库。

可选 AI 研判从服务进程环境读取 `STOCK_WEB_AI_URL`（完整的 OpenAI 兼容 Chat Completions 地址）、`STOCK_WEB_AI_MODEL` 以及供应商要求时的 `STOCK_WEB_AI_API_KEY`。企业微信使用 `WECHAT_WEBHOOK_URL`，在网页确认后发送。安装、数据源和报告命令见[本地网页指南](LOCAL_WEB.md)。

## v1.3 瘦身版命令行流程

把结构化行情保存到本地，将精简 Markdown 交给 AI 助手，并让它把逐只股票的研判和对应 `code` 写入 `verdict.json`。渲染时从本地上下文补齐缺失的量化字段，并执行决策护栏校验。渲染器可根据仪表盘自动提炼手机摘要。

```bash
python main.py context NVDA --compact --save-context data/context_cache/nvda.json
python main.py render verdict.json --merge-context data/context_cache/nvda.json --out reports/NVDA_report.md --mobile-out reports/NVDA_mobile.md --print-mobile
```

命令行无需 AI API 密钥，可由自己的助手提供定性研判。企业微信推送可选，使用本地 `.env` 中的 `WECHAT_WEBHOOK_URL`。

## 常用命令

```bash
# 1. 日常个股分析（默认融合行情 + 14组多因子 + 财报 + Polymarket 赔率，0 付费额度）
python main.py context NVDA
python main.py context 600519 hk00700 AAPL --strategy vcp_breakout

# 2. 按需叠加 Reddit / TikTok 社区舆情（需本机安装 last30days）
python main.py context NVDA --social reddit,tiktok
python main.py context NVDA --social reddit,tiktok --social-depth quick --pm-keywords "Jensen Huang,Vera Rubin"

# 3. 纯量化模式（关闭 Polymarket）
python main.py context 600519 --no-polymarket

# 4. 大盘复盘（自动附带宏观 Polymarket 赔率，支持 cn / hk / us）
python main.py market-review --region us

# 5. 查看全部 20 套内置策略 / 自动匹配个股最优策略排名
python main.py strategies
python main.py match NVDA 300308 --top 5

# 6. 护栏校验、写入历史库并同时渲染「完整归档版 + AI 手机总结版」
python main.py render dashboard.json --save --out reports/NVDA_report.md --mobile-out reports/NVDA_mobile.md

# 7. 查询历史分析评分、Polymarket 赔率快照与价格上下限双轨核验记录
python main.py history NVDA

# 8. Walk-Forward 回测 RACPE 价格上下限（对比 BOLL(20,2) 与 2xATR(14) 基线）
python main.py backtest NVDA 300308 --days 400 --horizons 1,5,20

# 9. 将渲染好的报告（推荐手机总结版）推送至企业微信（自动读取 .env 中的 WECHAT_WEBHOOK_URL）
python main.py notify --file reports/NVDA_mobile.md
```

---

## 目录结构

```text
stock-analysis/
├── main.py                  # 统一命令行入口
├── requirements.txt         # Python 依赖清单
├── run_windows.bat          # Windows 一键启动脚本
├── .env.example             # 环境变量模板（无任何密钥）
├── config/
│   └── pm_proxies.yaml      # A/港股产业链与大宗/加密资产 Polymarket 代理映射
├── src/
│   ├── market_context.py    # 7大市场代码规范化、交易阶段判定与涨跌停规则
│   ├── data_fetcher.py      # 多源降级行情、估值、财报、筹码与资金流
│   ├── rsi.py               # 纯 NumPy TA-Lib 兼容 Wilder RSI
│   ├── stock_analyzer.py    # 100分技术趋势评分与5档口径
│   ├── quant_factors.py     # 14组机构级量化多因子
│   ├── pm_quant.py          # 质量门控 Polymarket 解析、PAV 隐含波动率与代理相关性 β
│   ├── price_bounds.py      # RACPE 1/5/20日上下限预测与 Walk-Forward 回测器
│   ├── intel_fetcher.py     # Polymarket Gamma + 代理映射解析 + 按需 last30days 桥接
│   ├── strategy_loader.py   # 20套 YAML 策略加载器（支持中英文别名）
│   ├── strategy_router.py   # 市场状态识别与 20 套策略自动适配打分
│   ├── decision_engine.py   # 上下文打包、护栏校验、完整版与手机版双层渲染
│   ├── storage.py           # SQLite 历史评分、赔率快照与双轨上下限预测存储
│   └── notifier.py          # 企业微信 Webhook 分段推送与 Emoji 清洗器
├── strategies/              # 20套自然语言交易策略 YAML
├── tests/
│   └── test_core.py         # 确定性单元测试
├── data/                    # 本地 SQLite 数据库与 proxy_cache/ 缓存目录（已 gitignore）
└── reports/                 # 本地生成的报告目录（已 gitignore）
```

---

## 单元测试与安全说明

运行离线确定性单元测试：

```bash
PYTHONPATH=. python tests/test_core.py
```

**隐私与安全保障**：
- `.env`、`data/*.db`、`data/proxy_cache/`、`reports/*.md` 与 `.venv/` 均已被 `.gitignore` 隔离，个人企业微信 Webhook URL、代理缓存、历史记录与本地报告不会被提交到仓库。
- 所有密钥均通过本地 `.env` 或系统环境变量注入，源码中零硬编码凭据。

---

## 免责声明

本项目仅供量化研究与学习交流使用，**不构成任何投资建议**。股市有风险，决策需谨慎。

## 开源协议

[MIT License](LICENSE)
