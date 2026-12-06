"use strict";

const panels = document.querySelectorAll("[data-panel]");
const records = [...document.querySelectorAll("[data-record]")];
const currentRecords = new Map();
const field = (id) => document.getElementById(id);
let strategiesLoaded = false;

function updateTaskButtons(panel) {
  for (const control of panel.querySelectorAll("[data-needs-record]")) {
    control.disabled = !panel.querySelector("[data-record]").value || panel.dataset.busy === "true"
      || (control.dataset.task === "notify" && !field("notify-confirm").checked);
  }
}

function resetRecords() {
  currentRecords.clear();
  for (const select of records) {
    select.replaceChildren(new Option("等待个股分析结果", ""));
    select.disabled = true;
    updateTaskButtons(select.closest(".task-panel"));
  }
  field("notify-confirm").checked = false;
}

function addRecord(row) {
  currentRecords.set(row.code, row.token);
  for (const select of records) {
    if (select.disabled) select.replaceChildren();
    select.disabled = false;
    select.add(new Option(row.code + " · " + row.name, row.token));
    updateTaskButtons(select.closest(".task-panel"));
  }
  for (const id of ["history-code", "backtest-code"]) {
    if (!field(id).value) field(id).value = row.code;
  }
}

async function loadStrategies() {
  if (strategiesLoaded) return;
  strategiesLoaded = true;
  const status = field("settings-status");
  try {
    const response = await fetch("/api/options");
    if (!response.ok) throw new Error();
    const data = await response.json();
    if (!data.strategies.length) throw new Error();
    const group = element("optgroup");
    group.label = "手动指定";
    for (const spec of data.strategies) group.append(new Option(spec.name, spec.id));
    field("strategy").append(group);
    status.hidden = true;
  } catch {
    strategiesLoaded = false;
    status.textContent = "暂时无法读取手动策略列表。";
    status.hidden = false;
  }
}

for (const control of panels) {
  const panel = field("panel-" + control.dataset.panel);
  control.setAttribute("aria-controls", panel.id);
  const show = () => {
    panel.hidden = !control.checked;
    if (control.dataset.panel === "settings") {
      for (const input of panel.querySelectorAll("input, select")) input.disabled = !control.checked;
      if (control.checked) loadStrategies();
    }
  };
  control.addEventListener("change", show);
  show();
}
for (const select of records) {
  select.addEventListener("change", () => {
    field("notify-confirm").checked = false;
    updateTaskButtons(field("panel-notify"));
  });
}
field("notify-confirm").addEventListener("change", () => updateTaskButtons(field("panel-notify")));
resetRecords();

function analysisSettings() {
  if (field("panel-settings").hidden) return {};
  return {
    strategy: field("strategy").value, days: field("days").valueAsNumber,
    bias_threshold: field("bias").valueAsNumber, pm_keywords: field("pm-terms").value,
    social_depth: field("social-depth").value,
  };
}

function dataTable(headers, rows, title) {
  const table = element("table", null, "data-table");
  if (title) table.append(element("caption", title));
  const head = table.createTHead().insertRow();
  for (const label of headers) {
    const heading = element("th", label);
    heading.scope = "col";
    head.append(heading);
  }
  const body = table.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    row.slice(0, headers.length).forEach((value, index) => {
      const cell = element("td", value == null ? "—" : Array.isArray(value) ? value.join(" · ") : value);
      cell.dataset.label = headers[index];
      line.append(cell);
    });
  }
  return table;
}

function supplementaryDetail(sections) {
  const detail = element("details", null, "quant-reference");
  detail.append(element("summary", "更多原始量化指标"));
  for (const { title, blocks } of sections) {
    const block = element("section", null, "quant-reference-body");
    block.append(element("h4", title));
    let list;
    for (const entry of blocks) {
      if (entry.type === "table") {
        if (entry.rows.length) block.append(dataTable(entry.headers, entry.rows));
        list = null;
      } else {
        if (!list) {
          list = element("ul");
          block.append(list);
        }
        list.append(element("li", entry.text));
      }
    }
    detail.append(block);
  }
  return detail;
}

function safeLink(source, raw) {
  const allowed = {
    polymarket: [/^(?:www\.)?polymarket\.com$/, /^\/event\/[a-z0-9-]+\/?$/],
    reddit: [/^(?:(?:www|old)\.)?reddit\.com$/, /^\/r\/[A-Za-z0-9_]+\/comments\/[a-z0-9]+(?:\/[A-Za-z0-9_-]+)?\/?$/],
    tiktok: [/^(?:www\.)?tiktok\.com$/, /^\/@[A-Za-z0-9_.]+\/video\/[0-9]{10,24}\/?$/],
    news: [/^news\.google\.com$/, /^\/(?:rss\/)?articles\/[A-Za-z0-9_-]+\/?$/],
  };
  try {
    if (typeof raw !== "string" || /[\s\\\x00-\x1f]/.test(raw)) return null;
    const [host, route] = allowed[source];
    const url = new URL(raw);
    const path = decodeURIComponent(url.pathname);
    if (url.protocol === "https:" && !url.port && !url.username && !url.password
        && host.test(url.hostname) && route.test(path) && !/[\s\\\x00-\x1f]/.test(path)) {
      return url.origin + url.pathname;
    }
  } catch {
    return null;
  }
  return null;
}

function formatTime(value) {
  if (!value) return "时间未提供";
  const parsed = Date.parse(value);
  return Number.isFinite(parsed) && /[0-9]{2}:[0-9]{2}/.test(value)
    ? new Intl.DateTimeFormat("zh-CN", { dateStyle: "medium", timeStyle: "short" }).format(parsed)
    : value;
}

function sourceItem(source, item) {
  const card = element("li", null, "source-item");
  const title = element("strong");
  const target = safeLink(source, item.url);
  if (target) {
    const link = element("a", item.title);
    link.href = target;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    title.append(link);
  } else title.textContent = item.title;
  const metadata = source === "polymarket"
    ? [marketScopes[item.scope] ?? "预测事件", item.tag, item.ends !== "N/A" ? "截止 " + item.ends : "截止时间未提供"]
    : [item.publisher, item.category, formatTime(item.time)];
  card.append(title, element("p", metadata.filter(Boolean).join(" · "), "secondary"));
  if (item.outcomes?.length) {
    const outcomes = element("ul", null, "outcomes");
    for (const outcome of item.outcomes) {
      const question = outcome.question === item.title ? "" : outcome.question + " · ";
      const label = outcome.outcome === "Yes" ? "是" : outcome.outcome;
      outcomes.append(element("li", question + label + " " + outcome.prob_pct + "%"));
    }
    card.append(outcomes);
  }
  return card;
}

function renderSource(node, source, result) {
  const status = element("p", sourceStatus[result.status], "source-status");
  status.setAttribute("role", "status");
  node.replaceChildren(element("h4", sourceNames[source]), status);
  if (result.provider) {
    const metadata = [result.provider, result.time && "查询于 " + formatTime(result.time)].filter(Boolean);
    node.append(element("p", metadata.join(" · "), "secondary"));
  }
  if (result.message) node.append(element("p", result.message, "message"));
  const items = result.items ?? [];
  if (!items.length) return;
  if (source === "polymarket") {
    node.append(element("p", "百分比为相应事件选项的盘口隐含概率。页面价格区间未使用这些盘口。", "secondary"));
  }
  const visible = element("ul", null, "source-list");
  visible.append(...items.slice(0, 3).map((item) => sourceItem(source, item)));
  node.append(visible);
  if (items.length > 3) {
    const more = element("details", null, "source-more");
    const list = element("ul", null, "source-list");
    list.append(...items.slice(3).map((item) => sourceItem(source, item)));
    more.append(element("summary", "展开其余 " + (items.length - 3) + " 条"), list);
    node.append(more);
  }
}

const pct = (value) => value == null ? "—" : priceFormat.format(value) + "%";
const numeric = (value) => value == null ? "—" : priceFormat.format(value);
const pair = (low, high) => low == null || high == null ? "—" : numeric(low) + " – " + numeric(high);

function group(output, title, node) {
  const section = element("section", null, "task-result");
  section.append(element("h4", title), node);
  output.append(section);
}

function marketView(output, data) {
  output.append(element("p", [data.date, data.region.toUpperCase(), ...(data.sources ?? [])].join(" · "), "secondary"));
  if (data.indices?.length) {
    group(output, "主要指数", dataTable(["指数", "点位", "昨收", "开盘", "最高", "最低", "涨跌", "涨跌幅"],
      data.indices.map((row) => [row.name + " · " + row.code, row.current, row.prev_close, row.open,
        row.high, row.low, row.change, pct(row.change_pct)])));
  } else group(output, "主要指数", element("p", "暂无行情数据。"));
  for (const [key, title] of [["top", "领涨板块"], ["bottom", "领跌板块"]]) {
    const rows = data.sectors?.[key];
    if (rows?.length) group(output, title, dataTable(["板块", "涨跌幅"], rows.map((row) => [row.name, pct(row.change_pct)])));
  }
  if (data.breadth && Object.keys(data.breadth).length) {
    const list = element("dl");
    const names = { up: "上涨", down: "下跌", flat: "持平", limit_up: "涨停", limit_down: "跌停" };
    for (const [key, value] of Object.entries(data.breadth)) metric(list, names[key] ?? key, value);
    group(output, "市场广度", list);
  }
  if (data.polymarket) {
    const section = element("section", null, "source-block");
    renderSource(section, "polymarket", data.polymarket);
    output.append(section);
  }
}

function backtestView(output, data) {
  const heading = data.stock_name + " · " + data.code;
  if (!data.sufficient_data) {
    group(output, heading, element("p", data.reason || "日线样本不足。", "message"));
    return;
  }
  output.append(element("p", data.bars + " 根日线 · " + data.market, "secondary"));
  const rows = Object.entries(data.horizons).map(([day, row]) => [
    day, row.n_eval, pct(row.racpe.coverage_80_pct), pct(row.racpe.coverage_95_pct),
    pct(row.racpe.avg_width_80_pct), numeric(row.racpe.winkler_80),
    pct(row.boll_baseline.coverage_pct) + " / " + numeric(row.boll_baseline.winkler_80),
    pct(row.atr_2x_baseline.coverage_pct) + " / " + numeric(row.atr_2x_baseline.winkler_80),
  ]);
  group(output, heading, dataTable(["周期（日）", "窗口数", "80% 命中", "95% 命中", "80% 均宽", "RACPE Winkler",
    "BOLL 命中 / Winkler", "2×ATR 命中 / Winkler"], rows));
}

function savedRanges(row) {
  return ["1", "5", "20"].map((day) => rangeText(row.horizons[day], 80));
}

function historyView(output, data) {
  const { reports, official, comparison } = data;
  if (data.message) output.append(element("p", data.message, "message"));
  if (reports.length) group(output, "本地归档 · 80% 区间", dataTable(["归档时间", "行情日期", "技术评分", "1 日", "5 日", "20 日"],
    reports.map((row) => [formatTime(row.captured), row.date, row.score, ...savedRanges(row)])));
  if (comparison.time) {
    const list = element("dl");
    metric(list, comparison.origin || "上次归档分析", formatTime(comparison.time));
    if (comparison.score != null) metric(list, "技术评分变化", numeric(comparison.score));
    for (const [day, ranges] of Object.entries(comparison.horizons)) {
      for (const [confidence, [low, high]] of Object.entries(ranges)) {
        metric(list, day + " 日 " + confidence + "% 下限 / 上限变化", numeric(low) + " / " + numeric(high));
      }
    }
    group(output, "较上次可比变动", list);
  }
  if (official.analyses?.length) group(output, "正式库 · 历史研判", dataTable(
    ["记录时间", "评分", "操作建议", "趋势", "策略"], official.analyses.map((r) =>
      [r.created_at, r.sentiment_score, r.operation_advice, r.trend_prediction, r.strategy_name])));
  if (official.ranges?.length) group(output, "正式库 · 历史区间", dataTable(
    ["预测日", "周期（日）", "基准", "纯量化 80% / 95%", "融合 80% / 95%", "盘口权重", "实际高低"],
    official.ranges.map((r) => [r.pred_date, r.horizon_days, r.current_price,
      pair(r.quant_lower_80, r.quant_upper_80) + " / " + pair(r.quant_lower_95, r.quant_upper_95),
      pair(r.fused_lower_80, r.fused_upper_80) + " / " + pair(r.fused_lower_95, r.fused_upper_95),
      pct(r.pm_weight * 100), pair(r.actual_low, r.actual_high)])));
  if (official.evaluation?.total_evaluated) {
    const e = official.evaluation;
    group(output, "正式库 · 到期核验", dataTable(["已到期", "纯量化命中", "融合命中", "纯量化 Winkler", "融合 Winkler"],
      [[e.total_evaluated, pct(e.quant_hit_80_pct), pct(e.fused_hit_80_pct), e.quant_avg_winkler, e.fused_avg_winkler]]));
  }
  if (official.polymarket?.length) group(output, "正式库 · 历史赔率", dataTable(
    ["查询时间", "事件", "选项", "隐含概率", "周变化（百分点）", "范围"], official.polymarket.map((r) =>
      [r.captured_at, r.event_title, r.top_outcome, pct(r.prob_pct), r.delta_1w_pts, marketScopes[r.scope] ?? r.scope])));
  if (!output.querySelector(".task-result")) output.append(element("p", "该代码暂无已保存记录。", "secondary"));
}

function previewView(output, data) {
  output.append(element("p", data.name + " · " + data.code + " · " + formatTime(data.time), "secondary"));
  output.append(quantitativeDetail({ id: data.code, detail: data.sections, reference: data.reference }, true, "preview-"));
  for (const [source, result] of Object.entries(data.sources)) {
    const node = element("section", null, "source-block");
    renderSource(node, source, result);
    output.append(node);
  }
}

function aiView(output, data) {
  output.append(element("p", data.model + " · " + formatTime(data.time), "secondary"));
  for (const section of data.sections) {
    group(output, section.title, element("p", section.commentary || "证据不足，暂无解读。"));
  }
}

function taskPayload(action, panel) {
  const token = panel.querySelector("[data-record]")?.value;
  switch (action) {
    case "market": return { action, region: field("region").value, sources: sources() };
    case "backtest": return {
      action, code: field("backtest-code").value, days: field("backtest-days").valueAsNumber,
      horizons: field("backtest-horizons").value.split(/[,，\s]+/).filter(Boolean).map(Number),
    };
    case "history": {
      const code = field("history-code").value.trim();
      return { action, code, token: currentRecords.get(code.toUpperCase()) };
    }
    case "preview":
    case "download": return { action, token, variant: field("report-variant").value };
    case "notify": return { action, token, confirm: field("notify-confirm").checked };
    default: return { action, token };
  }
}

const taskViews = {
  market: marketView, backtest: backtestView, history: historyView, ai: aiView, preview: previewView,
  archive: (output, data) => {
    output.append(element("p", "已归档 · " + formatTime(data.time)));
    const list = element("ul");
    for (const name of data.files) list.append(element("li", name));
    output.append(list, element("p", data.path, "secondary"));
  },
  notify: (output, data) => output.append(element("p", "已发送 " + data.chunks + " 段 · " + formatTime(data.time))),
};

for (const control of document.querySelectorAll("[data-task]")) {
  control.addEventListener("click", async () => {
    const panel = control.closest(".task-panel");
    if (panel.dataset.busy === "true") return;
    const action = control.dataset.task;
    const payload = taskPayload(action, panel);
    panel.dataset.busy = "true";
    const output = panel.querySelector(".task-output");
    output.replaceChildren(element("p", "任务运行中…", "secondary"));
    control.disabled = true;
    try {
      const response = await fetch("/api/task", {
        method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
      });
      if (!response.ok) throw new Error((await response.json()).message);
      output.replaceChildren();
      if (action === "download") {
        const url = URL.createObjectURL(await response.blob());
        const link = element("a");
        link.href = url;
        link.download = "stock-analysis-" + payload.variant + ".md";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        output.append(element("p", "报告已生成。"));
      } else {
        taskViews[action](output, await response.json());
      }
    } catch (error) {
      const message = element("p", error.message || "任务暂时无法完成。", "message");
      message.setAttribute("role", "alert");
      output.replaceChildren(message);
    } finally {
      delete panel.dataset.busy;
      control.disabled = false;
      if (action === "notify") field("notify-confirm").checked = false;
      updateTaskButtons(panel);
    }
  });
}
