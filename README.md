# Stock Analysis

**English** | [简体中文](README.zh-CN.md)

An intelligent, local-first multi-market stock analysis engine combining **multi-source market data**, **100-point technical trend scoring**, **14 institutional quantitative factor groups**, **RACPE 1d/5d/20d price upper/lower bounds**, **20 natural-language trading strategies**, **quality-gated Polymarket prediction-market odds & dynamic fusion**, and **on-demand Reddit / TikTok social intelligence** — built for both standalone CLI execution and zero-API-key AI agent workflows.

> Inspired by [ZhuLinsen/daily_stock_analysis](https://github.com/ZhuLinsen/daily_stock_analysis) (MIT License) and integrated with [mvanhorn/last30days-skill](https://github.com/mvanhorn/last30days-skill) for optional cross-platform social research.

---

## Key Features

- **7-Market Symbol Normalization & Resilient Data Pipeline** (`src/market_context.py`, `src/data_fetcher.py`)
  - Supports **China A-shares** (SSE/SZSE/BSE/ETF), **Hong Kong**, **US**, **Japan** (`.T`), **South Korea** (`.KS`/`.KQ`), **Taiwan** (`.TW`/`.TWO`), and **Australia** (`.AX`).
  - Automatic fallback chain: `Tencent Direct -> AkShare -> Baostock -> YFinance`.
  - Enriches OHLCV bars with valuation ratios (PE/PB/Market Cap/Turnover), financial statements & dividends, plus A-share CYQ chip distribution and main capital flow.
- **100-Point Technical Trend Scoring** (`src/stock_analyzer.py`, `src/rsi.py`)
  - Moving-average alignment (`MA5/MA10/MA20/MA60`, 30 pts), anti-chasing `MA5` bias discipline (20 pts), volume structure (15 pts), MA support (10 pts), `MACD(12,26,9)` (15 pts), and TA-Lib-compatible Wilder `RSI(6/12/24)` (10 pts).
- **14 Institutional Quantitative Factor Groups** (`src/quant_factors.py`)
  - Bollinger Bands `(20,2)` + Squeeze, lookahead-free Donchian channels, `ATR(14)` + Chandelier `2xATR` trailing stop / `2R` target, `HV20`, `VCP` volatility contraction, `KDJ(9,3,3)`, Wilder `ADX(14)/+DI/-DI`, `OBV` divergence, `VWAP20`, `MFI(14)`, multi-horizon `ROC`, 60-day max drawdown, and annualized Sharpe ratio.
- **RACPE Multi-Horizon Price Upper/Lower Bounds & Walk-Forward Backtest** (`src/price_bounds.py`, `src/pm_quant.py`, `src/storage.py`)
  - Predicts `1d / 5d / 20d` running extremum intervals (`80%` core interval + `95%` extreme risk boundary) via horizon-matched causal `Yang-Zhang (20d/60d/120d)` + `RiskMetrics EWMA (λ=0.94)` volatility (with Squeeze reweighting), regime-adaptive bounded drift, and no-lookahead rolling weighted conformal quantile calibration.
  - Refines bounds with structural support/resistance soft-snapping and daily price-limit clamping (`CN ±10%/±20%/±30%/ST ±5%`, `TW ±10%`, `KR ±30%`).
  - Persists both pure-quant and PM-fused intervals in SQLite `price_bound_predictions`, auto-evaluates matured bars for hit rates and log-return Winkler Interval Scores, and includes `main.py backtest` vs. `BOLL(20,2)` and `2xATR(14)` baselines.
- **Quality-Gated Polymarket Prediction Market Fusion & Proxy Mapping (Default ON, Free)** (`src/intel_fetcher.py`, `src/pm_quant.py`, `config/pm_proxies.yaml`)
  - Direct read-only lookup via Polymarket Gamma API (`gamma-api.polymarket.com`) — **zero paid API credits**.
  - Built-in ticker-to-entity/executive alias mapping with whole-word boundary filtering (prevents short-ticker collisions such as `MU` vs. Manchester United), targeted price-ladder recall, and corporate/financial market prioritization (with gossip filtering).
  - Extracts percentage odds (`%`) and `1d / 1w / 1m` shifts (`pct`), automatically flagging high-risk markets (`>= 50%` downside risk or `>= +15 pct` weekly surge), and applies spread/liquidity/horizon quality gates (`spread > 0.25` dropped) to compute tiered dynamic fusion weights (`Tier 1/2/3` & macro fallback), odds-momentum drift tilt, and event-entropy jump variance.
  - Supports **three strict scopes** (`stock` / `supply_chain_proxy` / `macro_fallback`): CN/HK/global stocks without direct Polymarket events (e.g., AI optical/server chain, semiconductor, gold, EV, oil) map to overseas equity/commodity/crypto proxies via `config/pm_proxies.yaml` with 60-day lagged rolling correlation beta calibration, while keeping `supply_chain_proxy` strictly isolated from strategy routing.
- **On-Demand Reddit & TikTok Social Intelligence** (`src/intel_fetcher.py`)
  - Triggered **only** when explicitly requested via `--social reddit,tiktok`, bridging to the local `last30days` engine (`--emit=json`) so daily runs consume zero social-scraping credits.
- **Auto Optimal Strategy Router & 20 Built-in Trading Strategies** (`src/strategy_router.py`, `strategies/*.yaml`)
  - Automatically detects market regime and ranks all 20 YAML strategies (`--strategy auto` default, or inspect rankings via `main.py match <CODES>`).
- **Two-Layer Guardrailed Decision Dashboard & WeCom Push** (`src/decision_engine.py`, `src/storage.py`, `src/notifier.py`)
  - Canonical 5-band scoring, market-phase guardrails, benchmark index & anomaly alerts, `1d/5d/20d` RACPE + PM price bounds & dual-track accuracy, SQLite history tracking (with Polymarket odds snapshots and `price_bound_predictions`), **Layer-1 full archival dashboard + Layer-2 AI mobile summary** (single-message WeCom delivery with actionable strategy execution plan & WeCom-safe emoji sanitization).

---

## Architecture

```mermaid
flowchart LR
    U["CLI / AI Agent / Scheduler"] --> M["market_context.py\n7-Market Detection & Phase"]
    M --> D["data_fetcher.py\nResilient OHLCV + Fundamentals + Chip"]
    PX["config/pm_proxies.yaml\nSupply-Chain & Asset Proxies"] --> P
    U --> P["intel_fetcher.py (Layer A)\nPolymarket Gamma API (Default, Free)"]
    U -. "On-demand (--social)" .-> S["intel_fetcher.py (Layer B)\nlast30days Bridge (Reddit / TikTok)"]
    D --> T["stock_analyzer.py + quant_factors.py\n100-pt Trend + 14 Quant Factors"]
    D --> PB["price_bounds.py + pm_quant.py\nRACPE 1d/5d/20d Bounds & Quality-Gated PM Fusion"]
    P --> PB
    ST["strategies/*.yaml\n20 Trading Strategies"] --> E["decision_engine.py\nContext + Guardrails + Dashboard Renderer"]
    T --> E
    PB --> E
    P --> E
    S --> E
    E --> DB["storage.py\nSQLite History, Odds & Dual-Track Bounds"]
    E --> N["notifier.py\nWeCom Webhook (Auto UTF-8 Chunking)"]
```

---

## Quick Start

### 1. Clone & Install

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

### 2. Configure Environment (Optional)

Copy `.env.example` to `.env` if you want WeCom notifications or custom `last30days` paths:

```bash
cp .env.example .env
```

Edit `.env` locally (**never commit `.env` to Git**):

```ini
WECHAT_WEBHOOK_URL=https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=YOUR_KEY_HERE
STOCK_LIST=600519,hk00700,NVDA,AAPL
```

---

## v1.4 local web app

Extract the v1.4.0 release ZIP or check out the `v1.4.0` tag, then install the dependencies from the project root using Python 3.10 or newer. Run `python local_web.py` in the activated environment and open `http://127.0.0.1:8765/`.

The app runs batch stock analysis with desktop and mobile layouts, optional Polymarket, Reddit, TikTok, and news results, market review and backtesting, and local Markdown reports. `--history-db` attaches an existing SQLite history database for read-only access.

Optional AI analysis reads `STOCK_WEB_AI_URL` (the full OpenAI-compatible Chat Completions endpoint), `STOCK_WEB_AI_MODEL`, and, if required, `STOCK_WEB_AI_API_KEY` from the server process environment. WeCom uses `WECHAT_WEBHOOK_URL` and sends only after you confirm in the app. See [the local web guide](LOCAL_WEB.md) for setup, data sources, and report commands.

## v1.3 compact CLI workflow

Save structured market data locally and send the compact Markdown to your AI assistant. Ask it to write a `verdict.json` with one decision per ticker and the corresponding `code`. The renderer fills missing quantitative fields from the saved context and applies its decision guardrails. The mobile summary can be distilled automatically from the resulting dashboard.

```bash
python main.py context NVDA --compact --save-context data/context_cache/nvda.json
python main.py render verdict.json --merge-context data/context_cache/nvda.json --out reports/NVDA_report.md --mobile-out reports/NVDA_mobile.md --print-mobile
```

The CLI works without an AI API key. AI interpretation can be supplied by your own assistant. WeCom delivery is optional and uses `WECHAT_WEBHOOK_URL` in your local `.env`.

## CLI Usage

```bash
# 1. Default stock analysis context (Technical + 14 Quant Factors + Fundamentals + Polymarket odds, 0 paid credits)
python main.py context NVDA
python main.py context 600519 hk00700 AAPL --strategy vcp_breakout

# 2. Add on-demand Reddit & TikTok social intelligence (requires local last30days setup)
python main.py context NVDA --social reddit,tiktok
python main.py context NVDA --social reddit,tiktok --social-depth quick --pm-keywords "Jensen Huang,Vera Rubin"

# 3. Pure technical/quant mode (disable Polymarket)
python main.py context 600519 --no-polymarket

# 4. Market review with macro Polymarket benchmarks (cn / hk / us)
python main.py market-review --region us

# 5. List all 20 built-in trading strategies / rank optimal strategy match
python main.py strategies
python main.py match NVDA 300308 --top 5

# 6. Validate guardrails, save to SQLite, and render BOTH full archive & AI mobile summary
python main.py render dashboard.json --save --out reports/NVDA_report.md --mobile-out reports/NVDA_mobile.md

# 7. Query historical analysis scores, Polymarket odds snapshots & dual-track price bound accuracy
python main.py history NVDA

# 8. Walk-forward backtest RACPE price bounds vs BOLL(20,2) and 2xATR(14)
python main.py backtest NVDA 300308 --days 400 --horizons 1,5,20

# 9. Push a rendered Markdown report (mobile summary recommended) to WeCom (reads WECHAT_WEBHOOK_URL from .env)
python main.py notify --file reports/NVDA_mobile.md
```

---

## Project Structure

```text
stock-analysis/
├── main.py                  # Unified CLI entry point
├── requirements.txt         # Python dependencies
├── run_windows.bat          # Windows quick launcher
├── .env.example             # Safe configuration template (no secrets)
├── config/
│   └── pm_proxies.yaml      # Supply-chain, commodity & crypto Polymarket proxy mappings
├── src/
│   ├── market_context.py    # 7-market ticker normalization, trading-phase & price-limit rules
│   ├── data_fetcher.py      # Multi-source fallback market data & fundamentals
│   ├── rsi.py               # Pure NumPy TA-Lib-compatible Wilder RSI
│   ├── stock_analyzer.py    # 100-point trend scoring & 5-band decision rules
│   ├── quant_factors.py     # 14 institutional quantitative factor groups
│   ├── pm_quant.py          # Quality-gated Polymarket parser, PAV ladder IV & proxy beta
│   ├── price_bounds.py      # RACPE 1d/5d/20d price bounds predictor & walk-forward backtester
│   ├── intel_fetcher.py     # Polymarket Gamma + proxy resolver + on-demand last30days bridge
│   ├── strategy_loader.py   # YAML strategy loader with EN/ZH alias matching
│   ├── strategy_router.py   # Automatic regime detection & 20-strategy fit ranking
│   ├── decision_engine.py   # Context builder, guardrails, full + mobile renderers
│   ├── storage.py           # SQLite history, odds snapshots & price_bound_predictions store
│   └── notifier.py          # WeCom webhook sender (UTF-8 chunking + emoji sanitizer)
├── strategies/              # 20 natural-language YAML trading strategies
├── tests/
│   └── test_core.py         # Deterministic unit tests
├── data/                    # Local SQLite database & proxy_cache/ (gitignored)
└── reports/                 # Generated Markdown reports (gitignored)
```

---

## Testing & Security

Run deterministic unit tests (no network calls required):

```bash
PYTHONPATH=. python tests/test_core.py
```

**Privacy & Security Notes:**
- `.env`, `data/*.db`, `data/proxy_cache/`, `reports/*.md`, and `.venv/` are excluded via `.gitignore` so personal webhook URLs, watchlists, proxy caches, and local analysis databases are never committed.
- Never hardcode webhook URLs or API keys in source files.

---

## Disclaimer

This project is provided strictly for educational and research purposes and does **not** constitute investment advice. Financial markets carry risk; make decisions independently.

## License

[MIT License](LICENSE)
