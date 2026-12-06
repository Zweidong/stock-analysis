"use strict";

const layoutKey = "stock-analysis-layout";
const mobileViewport = window.matchMedia("(max-width: 720px), (max-aspect-ratio: 3/4)");
const layoutButtons = document.querySelectorAll(".layout-switch button");
let preferredLayout;

try {
  const savedLayout = localStorage.getItem(layoutKey);
  if (savedLayout === "mobile" || savedLayout === "web") preferredLayout = savedLayout;
} catch {
  // Storage can be unavailable in the browser. The switch still works on this page.
}

function applyLayout() {
  const layout = preferredLayout ?? (mobileViewport.matches ? "mobile" : "web");
  document.documentElement.dataset.layout = layout;
  for (const control of layoutButtons) {
    control.setAttribute("aria-pressed", String(control.dataset.mode === layout));
  }
}

for (const control of layoutButtons) {
  control.addEventListener("click", () => {
    preferredLayout = control.dataset.mode;
    applyLayout();
    try {
      localStorage.setItem(layoutKey, preferredLayout);
    } catch {
      // Keep the in-memory choice for this page.
    }
  });
}
mobileViewport.addEventListener("change", applyLayout);
applyLayout();

const form = document.querySelector("#analysis-form");
const input = document.querySelector("#codes");
const button = document.querySelector("#run");
const cards = document.querySelector("#cards");
const progress = document.querySelector("#progress");
const requestError = document.querySelector("#request-error");
const sourceControls = [...document.querySelectorAll("[data-source]")];
const sourceNames = { polymarket: "Polymarket", reddit: "Reddit", tiktok: "TikTok", news: "新闻与催化" };
const selectionKey = "stock-analysis-sources";
const marketScopes = { stock: "个股直接", supply_chain_proxy: "产业链代理", macro_fallback: "宏观代理" };
const sourceStatus = {
  loading: "查询中", results: "已取得结果", empty: "无结果", partial: "部分结果", unavailable: "暂不可用",
};
try {
  const saved = JSON.parse(localStorage.getItem(selectionKey));
  for (const control of sourceControls) {
    if (typeof saved?.[control.dataset.source] === "boolean") control.checked = saved[control.dataset.source];
  }
} catch {
  // The HTML defaults still apply when local storage is unavailable.
}
function sources() {
  return Object.fromEntries(sourceControls.map((control) => [control.dataset.source, control.checked]));
}
for (const control of sourceControls) {
  control.addEventListener("change", () => {
    try {
      localStorage.setItem(selectionKey, JSON.stringify(sources()));
    } catch {
      // The selection remains available for this page.
    }
  });
}
const labels = {
  pending: "分析中", success: "已完成", partial: "数据不足",
  invalid: "格式无效", error: "分析失败", timeout: "已超时",
};
const priceFormat = new Intl.NumberFormat("zh-CN", { maximumFractionDigits: 4 });
let activeRun = null;

function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  if (className) node.className = className;
  return node;
}

function metric(list, label, value, note) {
  const item = element("div");
  item.append(element("dt", label), element("dd", value));
  if (note) item.append(element("dd", note, "secondary"));
  list.append(item);
}

function rangeText(bounds, confidence) {
  const pair = bounds?.[confidence];
  if (!pair) return "暂无";
  const [lower, upper] = pair;
  return priceFormat.format(lower) + " – " + priceFormat.format(upper);
}

function priceTable(row) {
  const table = element("table");
  table.append(element("caption", "预测区间 · " + row.currency));
  const head = table.createTHead().insertRow();
  for (const title of ["交易日", "80% 区间", "95% 区间"]) {
    const cell = element("th", title);
    cell.scope = "col";
    head.append(cell);
  }
  const body = table.createTBody();
  for (const [day, bounds] of Object.entries(row.horizons)) {
    const line = body.insertRow();
    const title = element("th", day + " 日");
    title.scope = "row";
    line.append(title, element("td", rangeText(bounds, 80)), element("td", rangeText(bounds, 95)));
  }
  return table;
}

function quantitativeDetail(row, open, prefix = "quant-") {
  const details = element("details", null, "quant-detail");
  details.open = open;
  const summary = element("summary");
  summary.append(element("span", "量化分析详情"), element("span", null, "quant-chevron"));
  const grid = element("div", null, "quant-sections");
  for (const { key, title, rows, commentary } of row.detail) {
    const section = element("section", null, "quant-section");
    const heading = element("h4", title);
    heading.id = prefix + row.id + "-" + key;
    section.setAttribute("aria-labelledby", heading.id);
    const fields = element("dl");
    const missing = [];
    for (const { label, value, note } of rows) {
      if (value == null) missing.push(label);
      if (value != null || note) metric(fields, label, value ?? "—", note);
    }
    section.append(heading);
    if (fields.childElementCount) section.append(fields);
    if (missing.length) {
      const message = missing.length === rows.length && !fields.childElementCount
        ? "暂无可用数据" : "暂无 · " + missing.join("、");
      section.append(element("p", message, "quant-missing"));
    }
    if (commentary) section.append(element("p", commentary, "commentary-text"));
    grid.append(section);
  }
  details.append(summary, grid);
  if (row.reference) details.append(supplementaryDetail(row.reference));
  return details;
}

function updateCard(card, row) {
  const detailOpen = card.querySelector(".quant-detail")?.open ?? false;
  card.className = "stock-data status-" + row.status;
  const header = element("header", null, "card-top");
  const identity = element("div");
  identity.append(element("h3", row.name || row.code));
  if (row.name) identity.append(element("p", row.code + " · " + row.market, "secondary"));
  header.append(identity, element("span", labels[row.status], "badge"));
  card.replaceChildren(header);
  if (row.message) card.append(element("p", row.message, "message"));
  if (row.status === "success" || row.status === "partial") {
    const metrics = element("dl", null, "metrics");
    const quote = row.quote == null ? "暂无" : priceFormat.format(row.quote) + " " + row.currency;
    const close = row.close == null ? "暂无" : priceFormat.format(row.close) + " " + row.currency;
    metric(metrics, "最近报价", quote, row.quote_source);
    metric(metrics, "最新日线收盘", close, row.date);
    metric(metrics, "技术趋势评分", row.score == null ? "暂无" : row.score + " / 100",
      [row.signal, row.trend].filter(Boolean).join(" · "));
    card.append(metrics, priceTable(row));
  }
  if (row.detail) card.append(quantitativeDetail(row, detailOpen));
}

function showProgress(run, done = false) {
  const statuses = [...run.rows.values()].map(({ row }) => row.status);
  const count = (status) => statuses.filter((value) => value === status).length;
  const pending = count("pending");
  const labels = [done ? "本批结束" : "本批运行中", count("success") + " 项完成"];
  if (count("partial")) labels.push(count("partial") + " 项数据不足");
  const failed = count("invalid") + count("error") + count("timeout");
  if (failed) labels.push(failed + " 项未完成");
  if (pending) labels.push(pending + " 项处理中");
  if (run.sourcePending) labels.push(run.sourcePending + " 项来源查询中");
  if (run.duplicates) labels.push(run.duplicates + " 项重复已合并");
  progress.textContent = labels.join(" · ");
}

function receive(run, event) {
  if (activeRun !== run) return;
  if (event.rows) {
    run.duplicates = event.duplicates;
    for (const row of event.rows) {
      const card = element("article", null, "card");
      const data = element("div");
      updateCard(data, row);
      card.append(data);
      const sourceNodes = new Map();
      if (row.status === "pending" && event.sources?.length) {
        const group = element("section", null, "card-sources");
        group.append(element("h3", "补充来源"));
        for (const source of event.sources) {
          const node = element("div", null, "source-block");
          sourceNodes.set(source, node);
          renderSource(node, source, { status: "loading" });
          group.append(node);
        }
        run.sourcePending += sourceNodes.size;
        card.append(group);
      }
      run.rows.set(row.id, { row, card: data, sourceNodes });
      cards.append(card);
    }
  } else if (event.done) {
    run.done = true;
  } else if (event.source) {
    const node = run.rows.get(event.id)?.sourceNodes.get(event.source);
    if (node) {
      renderSource(node, event.source, event.result);
      node.dataset.finished = "true";
      run.sourcePending--;
    }
  } else {
    const item = run.rows.get(event.id);
    Object.assign(item.row, event);
    updateCard(item.card, item.row);
    if (item.row.token) addRecord(item.row);
  }
  showProgress(run, run.done);
}

async function readResults(response, run) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let split = buffer.indexOf("\n");
      while (split >= 0) {
        receive(run, JSON.parse(buffer.slice(0, split)));
        buffer = buffer.slice(split + 1);
        split = buffer.indexOf("\n");
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (!run.done) throw new Error("连接提前中断，可以重新提交。");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (activeRun) return;
  const run = { rows: new Map(), duplicates: 0, sourcePending: 0, done: false };
  activeRun = run;
  button.disabled = true;
  input.readOnly = true;
  for (const control of sourceControls) control.disabled = true;
  button.textContent = "正在分析…";
  progress.textContent = "正在提交分析…";
  requestError.hidden = true;
  cards.replaceChildren();
  resetRecords();
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ codes: input.value, sources: sources(), settings: analysisSettings() }),
    });
    if (!response.ok) throw new Error((await response.json()).message);
    await readResults(response, run);
  } catch (error) {
    if (activeRun !== run) return;
    requestError.textContent = error.message || "连接失败，可以重新提交。";
    requestError.hidden = false;
    for (const { row, card, sourceNodes } of run.rows.values()) {
      if (row.status === "pending") {
        Object.assign(row, { status: "error", message: "连接中断，可重新提交分析。" });
        updateCard(card, row);
      }
      for (const [source, node] of sourceNodes) {
        if (!node.dataset.finished) {
          renderSource(node, source, { status: "unavailable", message: "查询连接已中断。" });
        }
      }
    }
    progress.textContent = "本次请求未完成";
  } finally {
    if (activeRun === run) {
      activeRun = null;
      button.disabled = false;
      input.readOnly = false;
      for (const control of sourceControls) control.disabled = false;
      button.replaceChildren("运行分析 ", element("span", "→"));
      button.lastElementChild.setAttribute("aria-hidden", "true");
    }
  }
});
