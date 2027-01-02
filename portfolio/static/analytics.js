"use strict";
const id = name => document.getElementById(name);
/* Presentation-only preferences and visual counters. The unmodified final
 * values remain in the DOM and accessibility tree throughout the animation. */
window.instamartMotion = (() => {
  const key = "instamart-ui-motion";
  const preference = typeof matchMedia === "function" ? matchMedia("(prefers-reduced-motion: reduce)") : null;
  let enabled = true;
  try { enabled = localStorage.getItem(key) !== "off"; } catch {}
  const running = new Map();
  const button = id("pause");
  const active = () => enabled && !preference?.matches;
  function stopAll() { for (const stop of [...running.values()]) stop(); }
  function sync() {
    document.body.classList.toggle("still", !active());
    button?.setAttribute("aria-checked", String(active()));
    if (button) button.title = active() ? "Pause animations" : "Enable animations (respects system preference)";
    if (!active()) stopAll();
  }
  if (button) button.addEventListener("click", () => {
    enabled = !active();
    try { localStorage.setItem(key, enabled ? "on" : "off"); } catch {}
    sync();
  });
  preference?.addEventListener?.("change", sync);
  sync();
  function animate(node) {
    if (!node || !active() || !node.isConnected || typeof requestAnimationFrame !== "function") return;
    running.get(node)?.();
    const original = node.querySelector(".jade-count-final")?.textContent ?? node.textContent;
    const match = /^(₹?)(-?[\d,]+)(\.\d+)?(%?)$/.exec(original.trim());
    if (!match) return;
    const target = Number(match[2].replaceAll(",", "") + (match[3] || ""));
    if (!Number.isFinite(target) || target === 0) return;
    const decimals = match[3] ? match[3].length - 1 : 0;
    const real = document.createElement("span"), visual = document.createElement("span");
    real.className = "jade-count-final"; real.textContent = original;
    visual.className = "jade-count-visual"; visual.setAttribute("aria-hidden", "true");
    node.replaceChildren(real, visual);
    node.classList.add("jade-counting");
    const format = n => match[1] + n.toLocaleString("en-IN", {minimumFractionDigits:decimals,maximumFractionDigits:decimals}) + match[4];
    visual.textContent = format(0);
    let frame = 0, start;
    function stop() {
      cancelAnimationFrame(frame);
      node.classList.remove("jade-counting");
      node.replaceChildren(document.createTextNode(original));
      running.delete(node);
    }
    function tick(now) {
      if (!node.isConnected || !active()) { stop(); return; }
      start ??= now;
      const part = Math.min(1, (now-start)/800);
      if (part === 1) { stop(); return; }
      visual.textContent = format(target * (1-Math.pow(1-part,3)));
      frame = requestAnimationFrame(tick);
    }
    running.set(node, stop);
    frame = requestAnimationFrame(tick);
  }
  return {animate, stopAll};
})();
const count = n => n.toLocaleString("en-IN");
const money = n => "₹" + n.toLocaleString("en-IN", {minimumFractionDigits:2, maximumFractionDigits:2});
const pct = n => (100*n).toFixed(1) + "%";
const content = id("content");
const filters = id("filters");
let page = 1, query = new URLSearchParams(), version = 0, detailVersion = 0;
let current = "overview";

function el(tag, ...children) {
  const node = document.createElement(tag);
  node.append(...children);
  return node;
}
function action(label, onClick) {
  const button = el("button", label);
  button.type = "button";
  button.onclick = onClick;
  return button;
}
function metricIcon(name) {
  const paths = {
    customer: "M16 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2m6-10a4 4 0 1 0 0-8 4 4 0 0 0 0 8m7 4a4 4 0 0 1 4 4v2m-4-18a4 4 0 0 1 0 8",
    order: "M3 4h2l2 12h12l2-8H6m3 12h.01m9 0h.01",
    complete: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M7 12l3 3 7-7",
    revenue: "M5 6c0-2 3-3 7-3s7 1 7 3-3 3-7 3-7-1-7-3zm0 0v6c0 2 3 3 7 3s7-1 7-3V6m-14 6v6c0 2 3 3 7 3s7-1 7-3v-6"
  };
  const ns="http://www.w3.org/2000/svg";
  const svg=document.createElementNS(ns,"svg");
  for(const [k,v] of Object.entries({viewBox:"0 0 24 24",fill:"none",stroke:"currentColor","stroke-width":1.8,"stroke-linecap":"round","stroke-linejoin":"round"})) svg.setAttribute(k,v);
  const path=document.createElementNS(ns,"path"); path.setAttribute("d",paths[name]);svg.append(path);
  return svg;
}
function stats(pairs, icons = []) {
  const box = el("div");
  box.className = pairs.length === 6 ? "stats six" : "stats";
  for (const [index, [key, value]] of pairs.entries()) {
    const icon = el("span", ...(icons[index] ? [metricIcon(icons[index])] : []));
    icon.className = "jade-stat-icon"; icon.setAttribute("aria-hidden", "true");
    const label = el("span", key); label.className = "jade-stat-label";
    const number = el("strong", value); number.className = "jade-count-target";
    const card = el("section", ...(icons[index] ? [icon] : []), label, number);
    if (icons[index]) card.classList.add("jade-stat-with-icon");
    box.append(card);
  }
  return box;
}
function table(title, columns, rows) {
  const grid = el("table", el("caption", title));
  if (columns.length > 3) grid.className = "stack";
  const labels = el("tr");
  for (const name of columns) {
    const cell = el("th", name);
    cell.scope = "col";
    labels.append(cell);
  }
  const body = el("tbody");
  for (const [first, ...values] of rows) {
    const heading = el("th", first);
    heading.scope = "row";
    const cells = values.map((value, index) => {
      const cell = el("td", value);
      cell.dataset.field = columns[index+1];
      return cell;
    });
    body.append(el("tr", heading, ...cells));
  }
  grid.append(el("thead", labels), body);
  const region = el("div", grid);
  region.className = "scroller";
  region.tabIndex = 0;
  region.setAttribute("role", "region");
  region.setAttribute("aria-label", title);
  return region;
}
function bar(value, max, label) {
  const meter = el("meter");
  meter.max = max;
  meter.value = value;
  meter.setAttribute("aria-hidden","true");
  return el("span", meter, label);
}
async function requestReport(path) {
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), 10000);
  try {
    const response = await fetch("/api/v1/" + path, {signal:stop.signal});
    if (!response.ok) throw Error();
    return await response.json();
  } finally { clearTimeout(timer); }
}
// Brief in-memory reuse for immutable public demo aggregates. No customer
// records, authenticated dashboards, model requests or failed responses are cached.
const publicReportCache = new Map();
function api(path) {
  if (!publicDemo || !["summary", "analytics", "segments"].includes(path)) return requestReport(path);
  const entry = publicReportCache.get(path);
  if (entry && entry.expires > Date.now()) return entry.promise;
  const promise = requestReport(path).catch(error => {
    if (publicReportCache.get(path)?.promise === promise) publicReportCache.delete(path);
    throw error;
  });
  publicReportCache.set(path, {promise, expires: Date.now() + 30000});
  return promise;
}
function monthly(rows) {
  const chart = el("div");
  chart.className = "chart jade-monthly-chart";
  chart.setAttribute("aria-hidden", "true");
  const orders = action("Orders", () => render("completed"));
  const revenue = action("Revenue", () => render("revenue_inr"));
  const toggle = el("div", orders, revenue); toggle.className = "jade-chart-toggle";
  toggle.setAttribute("role", "group"); toggle.setAttribute("aria-label", "Monthly chart metric");
  const title = el("h3", "Monthly completed orders");
  const note = el("p", "April – September 2025 · Completed orders only");
  function render(metric) {
    const isRevenue = metric === "revenue_inr";
    title.textContent = isRevenue ? "Monthly revenue" : "Monthly completed orders";
    note.textContent = isRevenue ? "April – September 2025 · Revenue rounded to thousands" : "April – September 2025 · Completed orders only";
    orders.setAttribute("aria-pressed", String(!isRevenue));
    revenue.setAttribute("aria-pressed", String(isRevenue));
    const max = Math.max(1, ...rows.map(r => Number(r[metric]) || 0));
    const rough = max / 4;
    const magnitude = 10 ** Math.floor(Math.log10(rough));
    const step = [1, 2, 2.5, 5, 10].map(v => v * magnitude).find(v => v >= rough) || max;
    const ceiling = step * 4;
    const axis = el("div"); axis.className="jade-chart-axis";
    for (let tick=4; tick>=0; tick--) {
      const value=tick*step;
      axis.append(el("span", isRevenue ? "₹"+Math.round(value/1000)+"k" : count(Math.round(value))));
    }
    const bars=el("div"); bars.className="jade-chart-bars";
    bars.style.setProperty("--jade-months",String(Math.max(1, rows.length)));
    for (const row of rows) {
      const value = Math.max(0, Math.min(100,(Number(row[metric]) || 0) / ceiling * 100));
      const bar=el("div",el("b",isRevenue ? "₹" + Math.round(row.revenue_inr/1000) + "k" : count(row.completed)));
      bar.className="jade-monthly-bar";bar.style.height=value+"%";
      const track=el("div",bar);track.className="jade-monthly-track";
      const month = new Date(row.month+"-01T00:00:00").toLocaleString("en",{month:"short"});
      const column=el("div",track,el("span",month));column.className="jade-monthly-column";
      bars.append(column);
    }
    chart.replaceChildren(axis,bars);

  }
  render("completed");
  const data = table("Monthly totals", ["Month","Buyers","Completed","Revenue"],
    rows.map(r => [r.month,r.buyers,count(r.completed),money(r.revenue_inr)]));
  const heading = el("div",title,toggle); heading.className = "jade-panel-heading";
  return el("section", heading, note, chart, el("details",el("summary","Show exact monthly figures"),data));
}
function segmentDonut(data) {
  const panel = el("section",el("h3","Customer segments"));
  if (!data || !Array.isArray(data.groups) || !Number.isFinite(data.eligible) || data.eligible <= 0) {
    panel.append(el("p","Segment breakdown unavailable. Open Segments to retry."));
    return panel;
  }
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns,"svg"); svg.setAttribute("viewBox","0 0 120 120");
  svg.setAttribute("aria-hidden","true");
  const colors = ["#00695D","#39DDA2","#F0CA49","#A28BE7"];
  let offset = 0;
  for (const [index, group] of data.groups.entries()) {
    const share = Math.max(0, Math.min(100-offset,100*group.customers/data.eligible));
    if (!Number.isFinite(share) || share <= 0) continue;
    const circle = document.createElementNS(ns,"circle");
    for (const [name,value] of Object.entries({cx:60,cy:60,r:45,pathLength:100,fill:"none",stroke:colors[index%colors.length],"stroke-width":24,"stroke-dasharray":share+" "+(100-share),"stroke-dashoffset":-offset})) circle.setAttribute(name,value);
    svg.append(circle); offset += share;
  }
  const center = el("div",el("strong",count(data.eligible)),el("span","Eligible buyers")); center.className="jade-donut-center";
  center.querySelector("strong").className="jade-count-target";
  const ring = el("div",svg,center); ring.className="jade-donut";
  const legend = el("ul"); legend.className="jade-segment-legend";
  for(const [index,group] of data.groups.entries()) {
    const marker=el("span"); marker.className="jade-segment-marker jade-segment-color-"+(index%colors.length);
    marker.setAttribute("aria-hidden","true");
    legend.append(el("li",marker,el("span",group.segment),el("b",pct(group.customers/data.eligible)+" ("+count(group.customers)+")")));
  }
  const body=el("div",ring,legend); body.className="jade-donut-layout";
  panel.append(body,el("p","RFM · Completed orders through 30 September 2025"));
  return panel;
}
function overview([s,a,segmentData]) {
  const panels = el("div",monthly(a.months),segmentDonut(segmentData)); panels.className = "panels jade-overview-panels";
  const mainStats = stats([["Customers",count(s.customers)],["Orders · all statuses",count(s.orders)],["Completed orders",count(s.completed)],["Revenue",money(s.revenue_inr)]],["customer","order","complete","revenue"]);
  mainStats.classList.add("jade-primary-stats");
  const extras=stats([["Unique buyers",count(s.buyers)],["Products",s.products]]);
  const productMix=el("section",el("h3","Product mix"),
    table("Completed orders by category",["Category","Orders","Revenue"],
      a.categories.map(r=>[r.category,count(r.completed),bar(r.revenue_inr,s.revenue_inr,money(r.revenue_inr))])));
  return [mainStats,panels,extras,productMix,
    el("section",el("h3","Customers by city"), el("p","Buyers completed at least one order. Monthly buyers can appear in multiple months."),
      table("City totals",["City","Customers","Buyers","Completed","Revenue"],
        a.cities.map(r=>[r.city,r.customers,r.buyers,count(r.completed),money(r.revenue_inr)])))];
}
function segments(data) {
  return [el("p","RFM uses completed orders through 30 September. Recency counts whole days before 1 October 2025. Customers without completions are excluded."),
    el("section",el("h3",count(data.eligible) + " buyers · " + data.k + " clusters"),
    table("Share of buyers and mean values",["Segment","Buyers","Share","Days since order","Orders","Spend"],
      data.groups.map(g=>[g.segment,g.customers,bar(g.customers,data.eligible,pct(g.customers/data.eligible)),
        g.mean_recency_days,g.mean_frequency,money(g.mean_monetary_inr)])),
    el("p","Premium identifies the cluster with the highest mean spend."))];
}
function retention(data) {
  return [el("p","Illustrative September 2025 ranking. Premium membership includes September purchases, so the ranking uses information from the outcome month. These are historical scores only."),
    stats([["Premium test rows",data.premium_test_count],["Actual lapses",data.premium_test_lapses],
      ["Lapse rate",pct(data.premium_lapse_rate)],["Top 10 lapses",data.hits],
      ["Precision at 10",pct(data.precision_at_10)],["Recall at 10",pct(data.recall_at_10)]]),
    el("section",table("Highest historical probabilities among Premium test customers",
      ["Rank","Customer ID","Lapse probability","September outcome"],
      data.items.map((r,i)=>[i+1,customerLink(r.customer_id),bar(r.lapse_probability,1,pct(r.lapse_probability)),
        r.actually_lapsed?"Lapsed":"Retained"])))];
}
function evaluation(r) {
  const [negative,positive] = r.confusion_matrix;
  return [el("p",r.model + " · " + r.holdout + " test customers · September 2025. A lapse means no completed order during September."),
    stats([["F1 score",r.f1.toFixed(6)],["Precision",pct(r.precision)],["Recall",pct(r.recall)],
      ["Accuracy",pct(r.accuracy)],["ROC AUC",r.roc_auc.toFixed(4)]]),
    el("section",el("h3","Confusion matrix"),
      el("p","Rows show actual outcomes. Columns show predictions. Class 1 means lapsed and class 0 means retained."),
      table("Customer counts",["Actual","Predicted 0","Predicted 1"],
        [["Retained (0)",...negative],["Lapsed (1)",...positive]])),
    el("section",el("h3","Historical limitations"),
      el("p","Predictors aggregate orders before 1 September 2025. Cleaning used full-window medians and this test set informed model selection. Metrics describe this synthetic sample and cannot establish future performance."))];
}
function customerLink(key) {
  return action(key,()=>openDetail(key));
}
async function openDetail(key) {
  const ticket = ++detailVersion;
  const box = id("record");
  id("detail-title").textContent = "Customer " + key;
  box.textContent = "Loading profile…";
  if (!id("detail").open) id("detail").showModal();
  try {
    const r = await api("customers/" + encodeURIComponent(key));
    if (ticket !== detailVersion) return;
    const list = el("dl");
    const pairs = [["City",r.city],["Signed up",r.signup_date],["All orders",r.orders],
      ["Completed",r.completed],["Last completion",r.last_completed || "None"]];
    if (r.rfm) pairs.push(["Segment",r.rfm.segment],["Recency",r.rfm.recency_days+" days"],
      ["Frequency",r.rfm.frequency],["Spend",money(r.rfm.monetary_inr)]);
    for (const [k,v] of pairs) list.append(el("dt",k),el("dd",v));
    box.replaceChildren(el("p","Synthetic · April – September 2025 · RFM at 1 October"), list);
    if (!r.rfm) box.append(el("p","No completed orders. No RFM segment assigned."));
  } catch {
    if (ticket === detailVersion) box.replaceChildren(el("p","Profile unavailable."),action("Retry",()=>openDetail(key)));
  }
}
function customers(data) {
  if (!data.items.length) return [el("section",id("q") ? "No matching customers. Change your search or clear the filters." : "No matching customers. Clear the filters.")];
  const prev = action("Previous",()=>{ page--; load(true); });
  const next = action("Next",()=>{ page++; load(true); });
  prev.disabled = data.page === 1;
  next.disabled = data.page*data.size >= data.total;
  const pager = el("div",prev,"Page " + data.page + " of " + Math.ceil(data.total/data.size),next);
  pager.className = "pager";
  return [el("section",table(count(data.total)+" matches · Select an ID for details",
      ["Customer ID","City","RFM segment"],data.items.map(r=>[customerLink(r.customer_id),r.city,r.segment||"Unassigned"])),pager)];
}
const publicDemo = Boolean(id("intelligence"));
const returnsPanel = id("returns");
const views = publicDemo ? {overview,customers,segments} : {overview,customers,segments,retention,evaluation};
async function load(focus=false) {
  const ticket = ++version;
  const view = current;
  id("state").textContent = "Loading history…";
  content.setAttribute("aria-busy","true");
  id("retry").hidden = true;
  if (returnsPanel && content.contains(returnsPanel)) id("intelligence").append(returnsPanel);
  window.instamartMotion.stopAll();
  content.replaceChildren();
  if (focus) id("heading").focus();
  try {
    let data;
    if (view === "overview") data = await Promise.all([api("summary"),api("analytics"),api("segments").catch(()=>null)]);
    else if (view === "customers") {
      query.set("page",page);
      data = await api("customers?" + query);
    } else data = await api(view);
    if (ticket !== version) return;
    const nodes = views[view](data);
    if (view === "overview" && returnsPanel) nodes.splice(2,0,returnsPanel);
    content.replaceChildren(...nodes);
    window.instamartMotion.stopAll();
    content.querySelectorAll(".jade-count-target").forEach(window.instamartMotion.animate);
    id("state").textContent = view==="customers" ? data.total + (data.total === 1 ? " result" : " results") + " · Page " + page : "";
  } catch {
    if (ticket !== version) return;
    id("state").textContent = "Could not load this report. Please try again.";
    id("retry").hidden = false;
  } finally {
    if (ticket === version) content.setAttribute("aria-busy","false");
  }
}
function navigate(focus) {
  const hash = location.hash.slice(1);
  const selected = ["overview","compare","customers","segments","retention","evaluation","support"].includes(hash) ? hash : "overview";
  if (publicDemo) {
    const support = selected === "support";
    const analysis = Object.hasOwn(views, selected) || selected === "evaluation";
    if (returnsPanel && content.contains(returnsPanel)) id("intelligence").append(returnsPanel);
    id("intelligence").hidden = support;
    id("copilot").hidden = !support;
    id("comparison").hidden = support || analysis || selected === "retention";
    returnsPanel.hidden = support || (analysis && selected !== "overview" && selected !== "evaluation");
    id("reports").hidden = support || !analysis;
    for (const link of document.querySelectorAll("nav a")) {
      if (link.hash.slice(1) === selected) link.setAttribute("aria-current","page");
      else link.removeAttribute("aria-current");
    }
    id("detail").close();
    if (support || !analysis) {
      version++;
      content.setAttribute("aria-busy","false");
      window.instamartMotion.stopAll();
      if (!support && selected !== "retention") window.loadComparison();
      if (!support && !returnsPanel.hidden) returnsPanel.querySelectorAll(".jade-count-target").forEach(window.instamartMotion.animate);
      return;
    }
    focus = false;
  }
  current = Object.hasOwn(views,selected) ? selected : "overview";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash.slice(1)===current) {
      link.setAttribute("aria-current","page");
      id("heading").textContent = publicDemo && current==="overview" ? "Customer analytics" : (link.lastChild.textContent || link.textContent).trim();
    } else link.removeAttribute("aria-current");
  }
  filters.hidden = current!=="customers";
  id("detail").close();
  load(focus);
}
filters.onsubmit = event => {
  event.preventDefault();
  query = new URLSearchParams({city:id("city").value,sort:id("sort").value});
  if (id("q")) query.set("q", id("q").value);
  page=1;
  load(true);
};
id("clear").onclick=()=>{filters.reset(); filters.requestSubmit();};
id("retry").onclick=()=>load(true);
id("close").onclick=()=>id("detail").close();
id("detail").onclose=()=>{detailVersion++;};
window.addEventListener("hashchange",()=>navigate(true));
navigate(false);
