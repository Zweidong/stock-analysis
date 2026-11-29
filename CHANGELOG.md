# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
