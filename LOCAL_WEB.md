# 本地股票量化网页

解压发行 ZIP 或检出 `v1.4.0`，在项目根目录使用 Python 3.10 或更新版本创建环境并安装依赖。以下命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py local_web.py
```

macOS 或 Linux 可用 `python3 -m venv .venv` 创建环境，使用 `.venv/bin/python -m pip install -r requirements.txt` 安装依赖，再运行 `.venv/bin/python local_web.py`。

打开 `http://127.0.0.1:8765/`。按 Ctrl+C 停止服务。端口冲突时可传入 `--port 8766` 并打开相应地址。已有命令行历史库的用户可使用 `--history-db data/stock_analysis.db` 启用只读查询。

## 输入与结果

支持逗号（含中文逗号）、空白和换行分隔，例如 `600519，00700.HK AAPL`。每批最多 12 个不同代码，等价代码会合并。每股最多运行 60 秒，最多三只并行，后续标的在有空位时开始。结果按输入顺序展示，个别失败不影响同批其他股票。

最近报价与最近日线收盘分别显示。行情日期对应日线，原报价来源可能延迟且未提供时间戳。分数和信号来自项目的 100 分技术趋势模型，价格区间来自项目的 RACPE 模型，区间周期按交易日计算。

每张已取得量化上下文的卡片都可展开「量化分析详情」。章节依次为技术面与关键价位、量能与因子、策略匹配与风险、数据来源与时间。可用数据逐项显示，缺失项在各节内汇总。日线不足时仍可查看已取得的报价和数据来源，趋势分数和相关策略指标暂缺。「更多原始量化指标」保留估值、基本面、分红、因子明细、区间校准和策略候选等可用信息。切换手机版和网页版会保留已展开的详情。

## 数据与范围

网页沿用 CLI 的量化引擎和行情来源。默认请求 300 根日线，MA5 乖离阈值为 5%，策略自动匹配。「高级参数」可指定内置策略或关闭策略，也可调整日线长度、阈值、Polymarket 公开关键词及社媒结果深度。

Polymarket 默认开启，Reddit、TikTok 和新闻默认关闭。页面记住来源选择，每次提交显式传送开关。旧版仅提交股票代码的请求仍然只运行量化。每只股票先返回量化结果，再独立更新已选来源。

- Polymarket 使用免费、公开的 Gamma 搜索，沿用原有股票、产业链和宏观匹配，以及盘口解析中的闲聊和价差过滤。卡片标明盘口的隐含概率、时间和匹配范围。网页价格区间始终使用原有纯量化结果。[Gamma API 文档](https://docs.polymarket.com/api-reference/search/search-markets-events-and-profiles)
- Reddit 使用 Arctic Shift 公开档案，按公司搜索相关板块的近期帖。查询失败时尝试 PullPush 的公开档案，保留原始发帖时间及直达 Reddit 的帖子链接。索引有覆盖和时效限制。[Arctic Shift API](https://github.com/ArthurHeitmann/arctic_shift/blob/master/api/README.md) · [PullPush API](https://pullpush.io/#docs)
- TikTok 使用 Bing 视频公开索引，只保留匹配公司的 TikTok 视频链接，使用索引提供的标题和发布时间。索引没有时间时页面会标明。TikTok 官方视频研究搜索需要获批的 Research API 权限。[TikTok Research API](https://developers.tiktok.com/docs/en/research-api-faq)
- 新闻与催化使用 Google 新闻 RSS。市场与政策关注所属市场近两天，个股异动围绕最近交易日，公司财务与风险覆盖近 30 天。展示原媒体及 RSS 的发布时间，文章链接经新闻索引打开。

## 可选任务与本地数据

- 大盘复盘、区间回测、历史、AI、报告及企业微信均在打开对应功能后点击按钮执行。复盘的宏观赔率遵循 Polymarket 开关。
- 历史窗口读取网页归档和启动时用 `--history-db` 指定的 SQLite 库，指定库以只读模式打开。网页归档写入用户数据目录下的 `DailyStockAnalysis/local-web/archive`，每次保存两版 Markdown 和一份区间及评分快照。未点击归档时，当前批次仅保留在页面及服务内存中。
- AI 研判使用现有四节模板和定性解读校验。从服务进程环境读取 `STOCK_WEB_AI_URL`（完整的 OpenAI 兼容 Chat Completions 地址）与 `STOCK_WEB_AI_MODEL`（已获准使用的模型）。授权端点如需凭据，可在进程环境设置 `STOCK_WEB_AI_API_KEY`。支持本机 HTTP 服务和已配置的 HTTPS 端点。模型仅在点击「生成研判」后收到选定标的的量化摘要和该结果已取得的公开来源。
- 企业微信读取本地 `.env` 或服务进程环境中的 `WECHAT_WEBHOOK_URL`。勾选确认并点击发送后，服务推送当前标的的手机版报告。
- 服务仅监听 `127.0.0.1`，提交接口校验本页来源。量化与复盘、回测的行情缓存放在隔离的临时目录。公开搜索请求仅携带公开检索词和查询参数。

## 从命令行生成带 AI 解读的 Markdown

本流程适用于需要与网页使用同一量化详情模板的本地报告。从项目根目录运行以下命令，`$py` 指向前面创建的虚拟环境解释器。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& $py main.py context AAPL --no-polymarket --compact --save-context data/context_cache/aapl.json
& $py main.py quant-prompt
```

让 Agent 阅读命令生成的提示和保存的 context JSON，按提示将 JSON 对象或数组写入本地 `data/context_cache/verdict.json`。可选的 `quant_commentary` 只接受提示所列章节键，每项是最多 180 字的单行定性文字或 `null`，缺证据时可以省略。需要验证纯程序输出时，写入 `{"code":"AAPL"}` 即可。

```powershell
& $py main.py render data/context_cache/verdict.json --merge-context data/context_cache/aapl.json --quant-template --out reports/aapl_quant.md --mobile-out reports/aapl_quant_mobile.md
```

两种 Markdown 和网页使用 `src/quant_detail.py` 的同一套章节定义和字段映射。命令按代码查找本次 context，识别常用代码别名，拒绝未知字段、错误类型和无法匹配的代码。量化值和区间由 context 决定。缺失解读显示「暂无解读」。移动版汇总缺失状态，全版显示逐项缺失。校验覆盖输入结构，定性文字仍须由 Agent 根据 context 核对。

现有 v1.3 `render` 调用及其 `--merge-context`、`--save` 和 `--print-mobile` 行为继续可用。新模板模式用于本地报告，`--save` 适用于原决策仪表盘。

## 运行单测

```powershell
& $py -m tests.test_core
& $py -m unittest discover -s tests -p 'test_quant_detail.py'
& $py -m unittest discover -s tests -p 'test_local_web.py'
```
