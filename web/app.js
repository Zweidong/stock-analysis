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
    line.append(title);
    const endpoints = Object.values(bounds).flat();
    const lo = Math.min(...endpoints), span = Math.max(...endpoints) - lo;
    for (const confidence of [80, 95]) {
      const cell = element("td", rangeText(bounds, confidence));
      const interval = bounds[confidence];
      if (interval && span > 0) {
        const strip = element("canvas");
        strip.width = 150;
        strip.height = 9;
        const brush = strip.getContext("2d");
        brush.fillStyle = confidence === 80 ? "#26a69a" : "#2962ff";
        brush.fillRect((interval[0]-lo)*150/span, 3, (interval[1]-interval[0])*150/span, 4);
        cell.append(strip);
      }
      line.append(cell);
    }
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
  const detailOpen = card.querySelector(".quant-detail")?.open ?? true;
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
      if (!event.sources?.length) {
        card.append(element("p", "本批未选择补充来源", "card-sources"));
      }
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
  refresh();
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
  if (activeRun || !commitCodes()) return;
  if (!codes.length) {
    input.setCustomValidity("请先输入股票代码");
    input.reportValidity();
    return;
  }
  const run = { rows: new Map(), duplicates: 0, sourcePending: 0, done: false };
  activeRun = run;
  current = run;
  selected = null;
  button.disabled = true;
  input.readOnly = true;
  for (const control of sourceControls) control.disabled = true;
  button.textContent = "正在分析…";
  progress.textContent = "正在提交分析…";
  requestError.hidden = true;
  cards.replaceChildren();
  resetRecords();
  for (const output of document.querySelectorAll(".task-output")) output.replaceWith(output.cloneNode(false));
  refresh();
  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ codes: codes.join(","), sources: sources(), settings: analysisSettings() }),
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
      refresh();
      button.disabled = false;
      input.readOnly = false;
      for (const control of sourceControls) control.disabled = false;
      button.replaceChildren("运行分析 ", element("span", "→"));
      button.lastElementChild.setAttribute("aria-hidden", "true");
    }
  }
});
const codes = [];
let current, selected, stock, chartGeometry;
let view = "quant", period = 5, hoverIndex = -1;
const fmt = value => value == null ? "—" : priceFormat.format(value);

function commitCodes() {
  if (activeRun) return false;
  const next = [...new Set([...codes, ...input.value.toUpperCase().split(/[,，;；\s]+/).filter(Boolean)])];
  input.setCustomValidity(next.length > 12 ? "最多添加 12 只股票" : "");
  if (!input.reportValidity()) return false;
  codes.splice(0, codes.length, ...next);
  input.value = "";
  document.querySelector("#chips").replaceChildren(...codes.map((code, i) => {
    const chip = element("button", code + " ×");
    chip.type = "button";
    chip.onclick = () => {
      if (activeRun) return;
      codes.splice(i, 1);
      commitCodes();
    };
    return chip;
  }));
  const chips = document.querySelector("#chips");
  chips.scrollLeft = chips.scrollWidth;
  document.querySelector("#count").textContent = codes.length + "/12";
  return true;
}
input.oninput = event => {
  input.setCustomValidity("");
  if (!event.isComposing && /[,，;；\s]$/.test(input.value)) commitCodes();
};
input.onkeydown = event => {
  if (event.isComposing || activeRun) return;
  if (event.key === "Enter" && input.value) {
    event.preventDefault();
    commitCodes();
  } else if (event.key === "Backspace" && !input.value) {
    codes.pop();
    commitCodes();
  }
};
document.onkeydown = event => {
  if (event.key === "/" && !event.target.matches("input,select,textarea")) {
    event.preventDefault();
    input.focus();
  }
};
for (const sample of document.querySelectorAll("[data-code]")) {
  sample.onclick = () => {
    if (activeRun) return;
    input.value += " " + sample.dataset.code;
    commitCodes();
    input.focus();
  };
}

function detailValue(label) {
  return stock?.detail?.flatMap(section => section.rows).find(item => item.label === label)?.value;
}
function firstLevel(label) {
  return Number.parseFloat(detailValue(label)?.replaceAll(",", ""));
}

function drawGauge() {
  const canvas = field("gauge");
  const ctx = canvas.getContext("2d");
  const score = stock?.score;
  ctx.clearRect(0,0,480,220);
  ctx.lineWidth = 22;
  const colors = getComputedStyle(document.body);
  for (const [i,key] of ["down","warn","up"].entries()) {
    ctx.strokeStyle = colors.getPropertyValue("--tv-" + key);
    ctx.beginPath();
    ctx.arc(240,195,165,Math.PI*(1+i/3)+0.02, Math.PI*(1+(i+1)/3)-0.02);
    ctx.stroke();
  }
  ctx.fillStyle = colors.color;
  if (score != null) {
    const angle = Math.PI*(1+score/100);
    ctx.beginPath();
    ctx.arc(240+165*Math.cos(angle),195+165*Math.sin(angle),14,0,2*Math.PI);
    ctx.fill();
  }
  ctx.textAlign = "center";
  ctx.font = "bold 68px monospace";
  ctx.fillText(fmt(score),240,168);
  ctx.font = "24px system-ui";
  ctx.fillText(stock?.signal || "等待评分",240,210);
}

function refresh() {
  const items = [...(current?.rows.values() || [])];
  selected ??= items[0]?.row.id;
  const previous = stock;
  stock = current?.rows.get(selected)?.row;
  if (previous !== stock) hoverIndex = -1;
  field("total").textContent = items.length + " / 12";
  const watch = field("watch");
  watch.replaceChildren();
  if (!items.length) watch.textContent = "尚未添加股票";
  for (const {row,card} of items) {
    const entry = element("button");
    entry.append(element("strong",row.code),element("span",row.name || labels[row.status]),
      element("span",fmt(row.quote ?? row.close)));
    entry.setAttribute("aria-pressed",String(stock === row));
    entry.onclick = () => {
      selected = row.id;
      refresh();
    };
    watch.append(entry);
    card.parentNode.hidden = stock !== row || !["quant","range","sources"].includes(view);
    const sourcesPanel = card.parentNode.querySelector(".card-sources");
    if (sourcesPanel) sourcesPanel.hidden = view !== "sources";
    card.hidden = view === "sources" && !!sourcesPanel;
    for (const child of card.children) {
      if (child.matches("table")) child.hidden = view !== "range";
      if (child.matches(".quant-detail,.metrics")) child.hidden = view !== "quant";
    }
  }
  if (stock && (previous !== stock || stock.token !== previousToken)) {
    previousToken = stock.token;
    for (const id of ["history-code","backtest-code"]) field(id).value = stock.code;
    for (const select of records) {
      select.value = stock.token || "";
      select.dispatchEvent(new Event("change"));
      updateTaskButtons(select.closest(".task-panel"));
    }
    for (const output of document.querySelectorAll(".task-output")) {
      if (output.closest("#panel-market")) continue;
      output.replaceWith(output.cloneNode(false));
    }
  }
  field("symbol").textContent = stock ? [stock.code,stock.name].join("  ") : "日线行情";
  const price = stock?.quote ?? stock?.close;
  const baseline = stock?.quote != null ? stock.close : stock?.bars?.at(-2)?.close;
  const change = baseline && price != null ? (price/baseline-1)*100 : null;
  field("quote").textContent = stock ? fmt(price) + " " + (stock.currency || "") +
    (change == null ? "" : "  " + (change>0?"+":"") + change.toFixed(2)+"%") : "";
  field("quote").className = change > 0 ? "up" : change < 0 ? "down" : "";
  field("signal").textContent = [stock?.signal,stock?.trend].filter(Boolean).join(" · ");
  field("levels").replaceChildren(...["支撑位","压力位","匹配策略","策略适配度"].map(
    key => element("p",key+"　"+(detailValue(key) ?? "—"))));
  drawGauge();
  drawChart();
}
let previousToken;

function updateOHLCReadout(bar) {
  field("readout").textContent = [bar.date, "开 "+fmt(bar.open),"高 "+fmt(bar.high),"低 "+fmt(bar.low),
    "收 "+fmt(bar.close),"量 "+fmt(bar.volume), ...[5,10,20,60].map(d => "MA"+d+" "+fmt(bar["ma"+d]))].join("　");
}
function drawChart() {
  const canvas = document.getElementById("tv-chart");
  const wrap = document.getElementById("chart-wrap");
  if (!canvas || wrap.offsetWidth === 0) return;
  const dpr = window.devicePixelRatio || 1;
  const W = wrap.offsetWidth;
  const H = wrap.offsetHeight;
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const cs = getComputedStyle(document.getElementById("tv-app"));
  const cPanel = cs.getPropertyValue("--tv-panel").trim();
  const cGrid = cs.getPropertyValue("--tv-grid").trim();
  const cMuted = cs.getPropertyValue("--tv-muted").trim();
  const cInk = cs.getPropertyValue("--tv-ink-strong").trim();
  const cUp = cs.getPropertyValue("--tv-up").trim();
  const cDown = cs.getPropertyValue("--tv-down").trim();
  const cBlue = cs.getPropertyValue("--tv-blue").trim();
  const cMa5 = cs.getPropertyValue("--tv-ma5").trim();
  const cMa10 = cs.getPropertyValue("--tv-ma10").trim();
  const cMa20 = cs.getPropertyValue("--tv-ma20").trim();

  ctx.fillStyle = cPanel;
  ctx.fillRect(0, 0, W, H);

  const bars = stock?.bars || [];
  if (!bars.length) {
    ctx.fillStyle = cMuted;
    ctx.font = "14px system-ui";
    ctx.textAlign = "center";
    const empty = stock?.status === "pending" ? "正在分析…" : stock?.message || "暂无可用日线";
    ctx.fillText(stock ? empty : "添加股票并运行分析，查看日线与预测区间", W/2, H/2, W-24);
    field("readout").textContent = "";
    return;
  }
  const last = bars.at(-1);
  const bounds = stock.horizons?.[period];
  const fan = bounds?.[95] && bounds[80] && last.date === String(stock.date).slice(0,10);
  const hData = fan && {p95: bounds[95], p80: bounds[80]};
  const prices = bars.flatMap(b => [b.low,b.high,b.ma5,b.ma10,b.ma20,b.ma60]).filter(Number.isFinite);
  if (fan) prices.push(...bounds[95], ...bounds[80]);
  const support = firstLevel("支撑位"), resistance = firstLevel("压力位");
  for (const level of [support, resistance]) if (level) prices.push(level);

  const padL = 10, padR = 72, padT = 14, padB = 24;
  const plotW = W - padL - padR;
  const fanW = fan ? Math.max(72, Math.min(118, plotW * 0.19)) : 0;
  const candleWArea = plotW - fanW;
  const plotH = H - padT - padB;
  const volH = plotH * 0.2;

  chartGeometry = {padL, candleWArea, count: bars.length};
  let minP = Math.min(...prices), maxP = Math.max(...prices);
  const padP = (maxP - minP || maxP) * 0.08;
  minP -= padP; maxP += padP;

  const yOf = (p) => padT + (1 - (p - minP) / (maxP - minP)) * (plotH - volH);
  const step = candleWArea / bars.length;
  const xOf = (i) => padL + (i + 0.5) * step;

  // Grid lines + Y-axis labels
  ctx.strokeStyle = cGrid;
  ctx.lineWidth = 1;
  ctx.font = "10.5px monospace";
  ctx.fillStyle = cMuted;
  ctx.textAlign = "left";
  const rows = 5;
  for (let r = 0; r <= rows; r++) {
    const p = minP + (maxP - minP) * (r / rows);
    const y = Math.round(yOf(p)) + 0.5;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(fmt(p), W - padR + 6, y + 3.5, padR - 10);
  }
  // Vertical grid & X-axis dates
  for (let i = 6; i < bars.length; i += Math.max(10, Math.ceil(48 / step))) {
    const x = Math.round(xOf(i)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, padT); ctx.lineTo(x, H - padB); ctx.stroke();
    ctx.textAlign = "center";
    ctx.fillText(bars[i].date.slice(5), x, H - 7);
  }

  // Support & Resistance dashed lines
  const drawLevel = (val, label, col) => {
    const y = Math.round(yOf(val)) + 0.5;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = col;
    ctx.globalAlpha = 0.65;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.globalAlpha = 0.9;
    ctx.fillStyle = col;
    ctx.font = "600 10px sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`${label} ${fmt(val)}`, padL + 4, y - 4);
    ctx.restore();
  };
  if (resistance) drawLevel(resistance, "压力", cDown);
  if (support) drawLevel(support, "支撑", cUp);

  // Volume bars
  const maxV = Math.max(1, ...bars.map(b => b.volume ?? 0));
  const barW = Math.min(18, Math.max(1, step * 0.62));
  bars.forEach((b, i) => {
    const x = xOf(i) - barW / 2;
    if (b.volume == null) return;
    const vh = (b.volume / maxV) * volH;
    ctx.fillStyle = b.close >= b.open ? cUp : cDown;
    ctx.globalAlpha = 0.24;
    ctx.fillRect(x, H - padB - vh, barW, vh);
  });
  ctx.globalAlpha = 1;

  // Candlesticks
  bars.forEach((b, i) => {
    const x = xOf(i);
    const isUp = b.close >= b.open;
    const col = isUp ? cUp : cDown;
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, yOf(b.high));
    ctx.lineTo(x, yOf(b.low));
    ctx.stroke();
    const top = yOf(Math.max(b.open, b.close));
    const bot = yOf(Math.min(b.open, b.close));
    const h = Math.max(1.5, bot - top);
    ctx.fillRect(x - barW / 2, top, barW, h);
  });

  // Moving average lines
  const drawMA = (key, col) => {
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    bars.forEach((b, i) => {
      if (b[key] == null) return;
      const x = xOf(i), y = yOf(b[key]);
      if (!i || bars[i-1][key] == null) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  };
  drawMA("ma60", cs.getPropertyValue("--tv-ma60").trim());
  drawMA("ma20", cMa20);
  drawMA("ma10", cMa10);
  drawMA("ma5", cMa5);

  // ── RACPE Future Forecast Fan (right shaded projection) ──
  const x0 = xOf(bars.length - 1);
  const y0 = yOf(last.close);
  if (fan) {
    const x1 = W - padR - 4;
    const y95H = yOf(hData.p95[1]), y95L = yOf(hData.p95[0]);
    const y80H = yOf(hData.p80[1]), y80L = yOf(hData.p80[0]);

    // 95% outer cone
    ctx.fillStyle = "rgba(41, 98, 255, 0.13)";
    ctx.beginPath();
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y95H); ctx.lineTo(x1, y95L); ctx.closePath();
    ctx.fill();

    // 80% inner cone
    ctx.fillStyle = "rgba(38, 166, 154, 0.22)";
    ctx.beginPath();
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y80H); ctx.lineTo(x1, y80L); ctx.closePath();
    ctx.fill();

    // Cone edge lines
    ctx.strokeStyle = cBlue;
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y80H);
    ctx.moveTo(x0, y0); ctx.lineTo(x1, y80L);
    ctx.stroke();
    ctx.setLineDash([]);

    // Forecast end labels
    ctx.font = "600 9.5px monospace";
    ctx.fillStyle = cUp;
    ctx.textAlign = "right";
    ctx.fillText(`80%↑ ${fmt(hData.p80[1])}`, x1 - 2, y80H - 3);
    ctx.fillStyle = cDown;
    ctx.fillText(`80%↓ ${fmt(hData.p80[0])}`, x1 - 2, y80L + 10);

  }
  // Current Price Dotted Line + Right Axis Pill
  ctx.save();
  ctx.setLineDash([2, 2]);
  ctx.strokeStyle = cBlue;
  ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(W - padR, y0); ctx.stroke();
  ctx.restore();
  ctx.fillStyle = cBlue;
  ctx.beginPath();
  ctx.roundRect(W - padR + 2, y0 - 9, padR - 4, 18, 3);
  ctx.fill();
  ctx.fillStyle = "#fff";
  ctx.font = "600 10.5px monospace";
  ctx.textAlign = "left";
  ctx.fillText(fmt(last.close), W - padR + 6, y0 + 3.5, padR - 10);

  // Interactive Crosshair
  if (hoverIndex >= 0 && hoverIndex < bars.length) {
    const b = bars[hoverIndex];
    const cx = Math.round(xOf(hoverIndex)) + 0.5;
    const cy = Math.round(yOf(b.close)) + 0.5;
    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = cMuted;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, padT); ctx.lineTo(cx, H - padB);
    ctx.moveTo(padL, cy); ctx.lineTo(W - padR, cy);
    ctx.stroke();
    ctx.restore();

    // Highlight point
    ctx.fillStyle = cInk;
    ctx.beginPath(); ctx.arc(cx, cy, 3.2, 0, Math.PI * 2); ctx.fill();

    // Hover price tag on Y axis
    ctx.fillStyle = "#363a45";
    ctx.beginPath();
    ctx.roundRect(W - padR + 2, cy - 9, padR - 4, 18, 3);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(fmt(b.close), W - padR + 6, cy + 3.5, padR - 10);

    updateOHLCReadout(b);
  } else {
    updateOHLCReadout(bars[bars.length - 1]);
  }
}
document.addEventListener("DOMContentLoaded", () => {
  for (const control of document.querySelectorAll("[data-jump]")) {
    control.onclick = () => {
      const target = field(control.dataset.jump);
      target.scrollIntoView({block:"center"});
      target.focus();
    };
  }
  for (const key of ["theme","conv"]) {
    field(key).onclick = () => {
      const theme = key === "theme";
      const on = document.body.dataset[key] !== (theme ? "light" : "cn");
      document.body.dataset[key] = on ? (theme ? "light" : "cn") : "";
      field(key).textContent = theme ? (on ? "☀ 浅色" : "☾ 暗色") : (on ? "A股色" : "国际色");
      drawGauge();
      drawChart();
    };
  }
  for (const day of document.querySelectorAll("[data-day]")) {
    day.onclick = () => {
      period = Number(day.dataset.day);
      for (const item of day.parentNode.children) item.setAttribute("aria-pressed",String(day === item));
      drawChart();
    };
  }
  for (const tab of document.querySelectorAll("[data-view]")) {
    tab.onclick = () => {
      view = tab.dataset.view;
      for (const item of tab.parentNode.children) item.setAttribute("aria-pressed",String(tab === item));
      for (const panel of document.querySelectorAll(".task-panel")) panel.hidden = panel.id !== "panel-"+view;
      field("notify-confirm").checked = false;
      updateTaskButtons(field("panel-notify"));
      refresh();
    };
  }
  document.querySelector("[data-view=quant]").click();
  const canvas = field("tv-chart");
  canvas.onpointermove = event => {
    if (!stock?.bars?.length || !chartGeometry) return;
    const {padL,candleWArea,count} = chartGeometry;
    hoverIndex = Math.floor((event.offsetX-padL)*count/candleWArea);
    drawChart();
  };
  canvas.onpointerleave = () => {
    hoverIndex = -1;
    drawChart();
  };
  new ResizeObserver(drawChart).observe(field("chart-wrap"));
});
