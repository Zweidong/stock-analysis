# Stock Analysis

**English** | [简体中文](README.zh-CN.md)

An intelligent, local-first multi-market stock analysis engine combining **multi-source market data**, **100-point technical trend scoring**, **14 institutional quantitative factor groups**, **20 natural-language trading strategies**, **real-time Polymarket prediction-market odds**, and **on-demand Reddit / TikTok social intelligence** — built for both standalone CLI execution and zero-API-key AI agent workflows.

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
- **Real-Time Polymarket Prediction Market Integration (Default ON, Free)** (`src/intel_fetcher.py`)
  - Direct read-only lookup via Polymarket Gamma API (`gamma-api.polymarket.com`) — **zero paid API credits**.
  - Built-in ticker-to-entity/executive alias mapping with whole-word boundary filtering (prevents short-ticker collisions such as `MU` vs. Manchester United) and corporate/financial market prioritization.
  - Extracts percentage odds (`%`) and `1d / 1w / 1m` shifts (`pct`), automatically flagging high-risk markets (`>= 50%` downside risk or `>= +15 pct` weekly surge).
  - Automatic **macro benchmark fallback** (Fed rate decision, recession odds, macro/geopolitical events) when a stock (e.g., China A-shares) has no direct company-specific Polymarket market.
- **On-Demand Reddit & TikTok Social Intelligence** (`src/intel_fetcher.py`)
  - Triggered **only** when explicitly requested via `--social reddit,tiktok`, bridging to the local `last30days` engine (`--emit=json`) so daily runs consume zero social-scraping credits.
- **Auto Optimal Strategy Router & 20 Built-in Trading Strategies** (`src/strategy_router.py`, `strategies/*.yaml`)
  - Automatically detects market regime and ranks all 20 YAML strategies (`--strategy auto` default, or inspect rankings via `main.py match <CODES>`).
- **Two-Layer Guardrailed Decision Dashboard & WeCom Push** (`src/decision_engine.py`, `src/storage.py`, `src/notifier.py`)
  - Canonical 5-band scoring, market-phase guardrails, benchmark index & anomaly alerts, SQLite history tracking (with Polymarket odds snapshots), **Layer-1 full archival dashboard + Layer-2 AI mobile summary** (single-message WeCom delivery with actionable strategy execution plan & WeCom-safe emoji sanitization).

---

## Architecture

```mermaid
flowchart LR
    U["CLI / AI Agent / Scheduler"] --> M["market_context.py\n7-Market Detection & Phase"]
    M --> D["data_fetcher.py\nResilient OHLCV + Fundamentals + Chip"]
    U --> P["intel_fetcher.py (Layer A)\nPolymarket Gamma API (Default, Free)"]
    U -. "On-demand (--social)" .-> S["intel_fetcher.py (Layer B)\nlast30days Bridge (Reddit / TikTok)"]
    D --> T["stock_analyzer.py + quant_factors.py\n100-pt Trend + 14 Quant Factors"]
    ST["strategies/*.yaml\n20 Trading Strategies"] --> E["decision_engine.py\nContext + Guardrails + Dashboard Renderer"]
    T --> E
    P --> E
    S --> E
    E --> DB["storage.py\nSQLite History & Odds Snapshots"]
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

# 7. Query historical analysis scores & Polymarket odds snapshots
python main.py history NVDA

# 8. Push a rendered Markdown report (mobile summary recommended) to WeCom (reads WECHAT_WEBHOOK_URL from .env)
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
├── src/
│   ├── market_context.py    # 7-market ticker normalization & trading-phase detection
│   ├── data_fetcher.py      # Multi-source fallback market data & fundamentals
│   ├── rsi.py               # Pure NumPy TA-Lib-compatible Wilder RSI
│   ├── stock_analyzer.py    # 100-point trend scoring & 5-band decision rules
│   ├── quant_factors.py     # 14 institutional quantitative factor groups
│   ├── intel_fetcher.py     # Polymarket Gamma fetcher + on-demand last30days bridge
│   ├── strategy_loader.py   # YAML strategy loader with EN/ZH alias matching
│   ├── strategy_router.py   # Automatic regime detection & 20-strategy fit ranking
│   ├── decision_engine.py   # Context builder, guardrails, full + mobile renderers
│   ├── storage.py           # SQLite history & Polymarket odds snapshot store
│   └── notifier.py          # WeCom webhook sender (UTF-8 chunking + emoji sanitizer)
├── strategies/              # 20 natural-language YAML trading strategies
├── tests/
│   └── test_core.py         # Deterministic unit tests
├── data/                    # Local SQLite database (gitignored)
└── reports/                 # Generated Markdown reports (gitignored)
```

---

## Testing & Security

Run deterministic unit tests (no network calls required):

```bash
PYTHONPATH=. python tests/test_core.py
```

**Privacy & Security Notes:**
- `.env`, `data/*.db`, and `reports/*.md` are excluded via `.gitignore` so personal webhook URLs, watchlists, and local analysis databases are never committed.
- Never hardcode webhook URLs or API keys in source files.

---

## Disclaimer

This project is provided strictly for educational and research purposes and does **not** constitute investment advice. Financial markets carry risk; make decisions independently.

## License

[MIT License](LICENSE)
