"use strict";
const id = name => document.getElementById(name);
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
function stats(pairs) {
  const box = el("div");
  box.className = pairs.length === 6 ? "stats six" : "stats";
  for (const [key, value] of pairs) box.append(el("section", key, el("strong", value)));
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
async function api(path) {
  const stop = new AbortController();
  const timer = setTimeout(() => stop.abort(), 10000);
  try {
    const response = await fetch("/api/v1/" + path, {signal:stop.signal});
    if (!response.ok) throw Error();
    return await response.json();
  } finally { clearTimeout(timer); }
}
function monthly(rows) {
  const chart = el("div");
  chart.className = "chart";
  chart.setAttribute("aria-hidden", "true");
  const max = Math.max(...rows.map(r => r.revenue_inr));
  const ns = "http://www.w3.org/2000/svg";
  for (const row of rows) {
    const svg = document.createElementNS(ns, "svg");
    const rect = document.createElementNS(ns, "rect");
    const value = row.revenue_inr / max * 100;
    rect.setAttribute("y", (100-value) + "%");
    rect.setAttribute("height", value + "%");
    rect.setAttribute("width", "100%");
    svg.append(rect);
    const month = new Date(row.month+"-01T00:00:00").toLocaleString("en",{month:"short"});
    chart.append(el("div", el("b", "₹" + Math.round(row.revenue_inr/1000) + "k"), svg, month));
  }
  const data = table("Monthly totals", ["Month","Buyers","Completed","Revenue"],
    rows.map(r => [r.month,r.buyers,count(r.completed),money(r.revenue_inr)]));
  return el("section", el("h3","Monthly revenue"), el("p","April – September 2025 · Rounded to thousands"),
    chart, el("details",el("summary","Show exact monthly figures"),data));
}
function overview([s,a]) {
  const panels = el("div",monthly(a.months),el("section",el("h3","Product mix"),
    table("Completed orders by category",["Category","Orders","Revenue"],
      a.categories.map(r=>[r.category,count(r.completed),bar(r.revenue_inr,s.revenue_inr,money(r.revenue_inr))]))));
  panels.className = "panels";
  return [stats([["Revenue",money(s.revenue_inr)],["All customers",count(s.customers)],
    ["Unique buyers",count(s.buyers)],["Orders · all statuses",count(s.orders)],
    ["Completed orders",count(s.completed)],["Products",s.products]]), panels,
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
const views = publicDemo ? {overview,customers,segments} : {overview,customers,segments,retention,evaluation};
async function load(focus=false) {
  const ticket = ++version;
  const view = current;
  id("state").textContent = "Loading history…";
  id("retry").hidden = true;
  content.replaceChildren();
  if (focus) id("heading").focus();
  try {
    let data;
    if (view === "overview") data = await Promise.all([api("summary"),api("analytics")]);
    else if (view === "customers") {
      query.set("page",page);
      data = await api("customers?" + query);
    } else data = await api(view);
    if (ticket !== version) return;
    content.replaceChildren(...views[view](data));
    id("state").textContent = view==="customers" ? data.total + (data.total === 1 ? " result" : " results") + " · Page " + page : "";
  } catch {
    if (ticket !== version) return;
    id("state").textContent = "Could not load this report. Please try again.";
    id("retry").hidden = false;
  }
}
function navigate(focus) {
  const hash = location.hash.slice(1);
  if (publicDemo) {
    const support = hash === "support";
    id("intelligence").hidden = support;
    id("copilot").hidden = !support;
    id("open-support").setAttribute("aria-pressed", String(support));
    id("open-intelligence").setAttribute("aria-pressed", String(!support));
    const analysis = Object.hasOwn(views, hash) || hash === "evaluation" ||
        (!hash && location.pathname === "/analytics");
    id("comparison").hidden = analysis || hash === "retention";
    id("returns").hidden = analysis;
    id("reports").hidden = !analysis;
    for (const link of document.querySelectorAll("nav a")) {
      if (link.hash === (hash === "retention" ? "#retention" : "#compare"))
        link.setAttribute("aria-current","page");
      else link.removeAttribute("aria-current");
    }
    id("detail").close();
    if (support || !analysis) {
      version++;
      if (!support) window.loadComparison();
      return;
    }
    focus = false;
  }
  current = Object.hasOwn(views,hash) ? hash : "overview";
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash.slice(1)===current) {
      link.setAttribute("aria-current","page");
      id("heading").textContent = link.textContent;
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
