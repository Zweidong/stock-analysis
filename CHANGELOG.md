# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.4.0] - 2026-12-06

- Added a loopback-only web app for batch quantitative analysis with desktop and mobile layouts and optional Polymarket, social, and news sources.
- Added on-demand market review, backtesting, read-only history, AI interpretation, Markdown preview/download and archive, and confirmed WeCom delivery.
- Shared the quantitative details contract across the web app and CLI reports through `quant-prompt` and `render --quant-template`.

## [1.3.0] - 2026-12-06

- Added compact context Markdown and optional structured context export with `context --compact --save-context`.
- Added `render --merge-context` to fill missing quantitative fields by ticker and pass market-phase information into decision guardrails.
- Expanded automatic mobile report distillation and added `render --print-mobile` to print the mobile report while saving files.

## [1.2.0] - 2026-12-06

### Added
- **RACPE Multi-Horizon Price Bounds (`src/price_bounds.py`, `src/market_context.py`)**:
  - Added `predict_price_bounds` generating `1d / 5d / 20d` running extremum bounds (`80%` core interval and `95%` extreme risk boundary) using horizon-matched causal `Yang-Zhang (20d/60d/120d)` + `RiskMetrics EWMA (λ=0.94)` volatility with Squeeze reweighting, regime-adaptive bounded drift + mean-reversion anchors (`MA20 / VWAP20 / CYQ avg_cost`), no-lookahead rolling weighted conformal quantile calibration, structural support/resistance clustering & soft-snapping, and daily price-limit clamping (`get_daily_price_limit_pct` for CN ±10%/±20%/±30%/ST ±5%, TW ±10%, KR ±30%).
  - Upgraded default K-line lookback from `120` to `300` bars (`main.py`, `src/data_fetcher.py`, `src/decision_engine.py`) and added `analyst_target_high` / `analyst_target_low` fields in yfinance details.
- **Quality-Gated Polymarket Dynamic Fusion (`src/pm_quant.py`, `src/intel_fetcher.py`)**:
  - Preserved top-3 display `outcomes` alongside up to 40 un-truncated `all_outcomes` and market quality metadata (`event_liquidity`, `event_volume_24h`, `spread`, `best_bid`, `best_ask`, `is_gossip`), with targeted price-ladder recall (`"<entity> hit"`) and gossip filtering.
  - Added multi-format parser (`parse_pm_markets`) supporting hit ladders (PAV isotonic survival curve + Brownian one-touch quantiles), close-above/below ladders (weighted least squares), barrier-date markets, and market-cap threshold conversion.
  - Applied spread/liquidity/horizon/grid quality gates (`score_spread_quality`, dropping `spread > 0.25`; `score_liquidity_quality`; `score_horizon_alignment`) with tiered dynamic weights (`tier1_ladder` 15%–65%, `tier1_anchor` 10%–38%, `tier2_event` 8%–30%, `tier3_proxy` 6%–25%, `macro_fallback` 3%–12%), odds-momentum drift tilt, and asymmetric event-entropy jump variance.
- **CN/HK/Global Supply-Chain & Asset Proxy Mapping (`config/pm_proxies.yaml`, `src/intel_fetcher.py`, `src/pm_quant.py`)**:
  - Added explicit `stock_proxies` (AI optical/server chain `300308`/`300502`/`601138`, semiconductor `688981`/`HK00981`/`2330.TW`, gold `601899`, EV `300750`/`002594`/`HK01211`/`HK01810`, oil `HK00883`, and `augment`-mode crypto proxies `COIN`/`MSTR`) plus `industry_rules` keyword fallback.
  - Added 60-day rolling correlation dynamic beta calibration (`compute_proxy_effective_beta`, combining same-day, lagged `merge_asof`, and 5-day log returns) with 12-hour local cache in `data/proxy_cache/` (gitignored), while strictly isolating `supply_chain_proxy` from `stock` strategy routing and `risk_flags`.
- **SQLite Dual-Track Prediction Tracking & Dashboard Integration (`src/storage.py`, `src/decision_engine.py`, `main.py`)**:
  - Added `price_bound_predictions` table storing both pure-quant and PM-fused `80%/95%` bounds with same-day deduplication, automatic maturity evaluation (`evaluate_matured_predictions`) recording actual high/low/close, hit rates, and log-return Winkler Interval Scores (`compute_log_winkler_score`), surfaced in `main.py history`, context Markdown (`## 3.5`), Layer-1 full dashboard, and Layer-2 AI mobile summary.
- **Walk-Forward Backtest CLI (`main.py backtest`, `src/price_bounds.py`)**:
  - Added `main.py backtest <CODES...> [--days 400] [--horizons 1,5,20] [--json]` running no-lookahead walk-forward evaluation of RACPE bounds against static `BOLL(20,2)` and `2xATR(14)` baselines.
- **Unit Tests & Hygiene (`tests/test_core.py`, `.gitignore`)**:
  - Added deterministic offline tests for PM multi-format parsing & quality gating, supply-chain proxy resolution & strategy-router isolation, RACPE bounds/limit clamping/walk-forward backtest, and SQLite dual-track evaluation & full/mobile rendering; added `data/proxy_cache/` to `.gitignore`.

## [1.1.0] - 2026-11-29

### Added
- **Auto Optimal Strategy Router (`src/strategy_router.py`)**: Automatically detects market regime (`trending_up` / `trending_down` / `sideways`) and ranks all 20 built-in YAML strategies (`--strategy auto` default), plus a new `main.py match <CODES>` CLI subcommand.
- **Layer-2 AI Mobile Summary (`render_mobile_summary_markdown`)**: Keeps the full Layer-1 Decision Dashboard (`render_dashboard_markdown`) 100% unchanged for archival while adding a deduplicated, table-free mobile digest layer designed for single-message WeCom delivery (`<= 3,900B` per stock):
  - Single-paragraph **重要信息速览** + one-sentence **利好催化** & **风险警报**
  - Top 3 **Polymarket 赔率信号**
  - Compact **数据透视** explicitly highlighting **关键支撑位 / 关键压力位 / 风控点位**
  - Dedicated **观察条件** & actionable **策略执行方案** (`logic` / `scenario_strong` / `scenario_trigger` / `invalidation`)
  - Compact historical score delta chain (`56 → 58`)
- **CLI Dual-Output Rendering**: Added `--mobile-out / -m` and `--mode full|mobile|both` to `main.py render` so full archive and mobile summary reports can be generated in one command.
- **Benchmark Index Snapshot & Anomaly Alerts (`fetch_market_benchmark_snapshot`)**: Automatically attaches home-market benchmark indices (CN/HK/US) to stock context and flags significant single-day stock/index/volume anomalies to trigger domestic policy & catalyst attribution.
- **WeCom Emoji Sanitizer (`WECOM_UNSAFE_EMOJI_MAP`)**: Automatically replaces newer Unicode 7.0–12.0 emojis prone to rendering as tofu boxes (`[][]`) on WeCom clients with WeCom-native Unicode 6.0 icons.
- **Unit Tests (`tests/test_core.py`)**: Added deterministic tests for auto strategy routing, Layer-2 mobile summary & fallback distillation, benchmark anomaly prompts, and WeCom emoji sanitization.

## [1.0.0] - 2026-11-29

### Added
- Initial release of the multi-market stock analysis engine (CN/HK/US/JP/KR/TW/AU), 100-point trend scoring, 14 quantitative factor groups, 20 YAML strategies, real-time Polymarket prediction-market odds (with macro fallback), on-demand Reddit/TikTok social bridge, SQLite history storage, and WeCom webhook push.
