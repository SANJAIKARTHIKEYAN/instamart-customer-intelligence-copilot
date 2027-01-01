"use strict";
const byId = id => document.getElementById(id);
const form = byId("profile");
const fixed = form.classList.contains("presets");
const example = fixed ? null : JSON.parse(form.dataset.example);
const groups = [
  ["Order history", {recency:"Days since last order", frequency:"Completed orders", monetary:"Total spend (INR)",
    avg_discount:"Avg. discount (%)", cancellation_rate:"Cancellation fraction", avg_delivery_minutes:"Avg. delivery (min)"}],
  ["Customer details", {age:"Age (years)", tenure_days:"Tenure (days)", city:"City",
    gender:"Gender", favourite_category:"Favourite category"}]
];
const controls = new Map();
let schema;
let retryAction;
function element(tag, text) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  return node;
}
function build(features) {
  const content = document.createDocumentFragment();
  controls.clear();
  for (const [heading, fields] of groups) {
    const section = element("fieldset");
    const grid = element("div");
    grid.className = "grid";
    section.append(element("legend", heading), grid);
    for (const [key, name] of Object.entries(fields)) {
      const spec = features[key];
      const box = element("div");
      const label = element("label", name);
      label.htmlFor = key;
      const choice = spec.type === "string";
      const input = element(choice ? "select" : "input");
      if (choice) {
        input.add(new Option("Select", ""));
        for (const option of spec.enum) input.add(new Option(option, option));
      } else {
        input.type = "number";
        input.step = spec.type === "integer" ? "1" : "any";
        input.min = spec.minimum;
        input.max = spec.maximum;
        input.placeholder = spec.minimum + " – " + spec.maximum;
      }
      input.id = key;
      input.required = true;
      const error = element("small");
      error.id = key + "-error";
      input.setAttribute("aria-describedby", error.id);
      box.append(label, input, error);
      grid.append(box);
      controls.set(key, input);
    }
    content.append(section);
  }
  if (controls.size !== Object.keys(features).length) throw Error();
  byId("fields").replaceChildren(content);
  schema = features;
}
function health(text, state) {
  byId("health").textContent = text;
  byId("health").className = state;
}
function clearResult(message) {
  byId("percent").textContent = "—";
  byId("arc").setAttribute("stroke-dasharray", "0 100");
  byId("label").textContent = "Pending";
  byId("message").textContent = message;
  byId("retry").hidden = true;
}
function busy(value) {
  form.setAttribute("aria-busy", String(value));
  for (const control of form.elements) control.disabled = value;
  byId("retry").hidden = true;
}
function showError(key, message) {
  controls.get(key).setAttribute("aria-invalid", String(Boolean(message)));
  byId(key + "-error").textContent = message;
}
function populate(values) {
  for (const [key, input] of controls) {
    input.value = values[key] ?? "";
    showError(key, "");
  }
  clearResult(values === example ? "Example loaded. Select Predict lapse to run the model." : "Enter a profile or load the example.");
  controls.get("recency").focus();
}
function collect() {
  const row = {};
  let first;
  for (const [key, input] of controls) {
    const spec = schema[key];
    const choice = spec.type === "string";
    const value = choice ? input.value : input.valueAsNumber;
    let message = "";
    if (input.validity.badInput) message = "Enter a number.";
    else if (!input.value) message = "This field is required.";
    else if (choice && !spec.enum.includes(value)) message = "Select an available option.";
    else if (!choice && (!Number.isFinite(value) || value < spec.minimum || value > spec.maximum))
      message = "Enter " + spec.minimum + " to " + spec.maximum + ".";
    else if (spec.type === "integer" && !Number.isInteger(value)) message = "Enter a whole number.";
    showError(key, message);
    if (message && !first) first = input;
    row[key] = value;
  }
  if (first) {
    clearResult("Check the highlighted fields.");
    first.focus();
    return null;
  }
  return row;
}
async function api(route, options = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 10000);
  try {
    const response = await fetch("/api/v1/" + route, {...options, signal:controller.signal});
    if (!response.ok) throw Error(String(response.status));
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}
function failed(error, action) {
  health("Unavailable", "failed");
  const text = error.message === "503" ? "The model is unavailable. Restore the model and restart the server."
    : error.message === "422" ? "The API rejected the profile. Check the values and try again."
    : error instanceof TypeError || error.name === "AbortError" ? "Cannot reach the local service. Check your connection and retry."
    : "The server could not complete this request. Please retry.";
  clearResult(text);
  retryAction = action;
  byId("retry").hidden = false;
  byId("retry").focus();
}
async function connect() {
  busy(true);
  health("Connecting", "");
  clearResult("Checking the local model…");
  try {
    if (!fixed && !schema) build((await api("schema")).features);
    if ((await api("ready")).status !== "ready") throw Error("503");
    health("Model ready", "ready");
    busy(false);
    clearResult(fixed ? "Choose a profile to see the result." : "Enter a profile or load the example to get a prediction.");
  } catch (error) { failed(error, connect); }
}
async function score(selected) {
  if (fixed) {
    for (const button of form.elements) button.setAttribute("aria-pressed", String(button === selected));
  }
  const row = fixed ? {preset:selected.value} : collect();
  if (!row) return;
  busy(true);
  clearResult("Calculating lapse probability…");
  byId("result").focus();
  try {
    const result = await api("predict", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(row)});
    const p = result.lapse_probability;
    const label = result.predicted_lapsed;
    if (!Number.isFinite(p) || p < 0 || p > 1 || ![0,1].includes(label)) throw Error();
    const percent = (100*p).toFixed(1);
    const answer = label === 1 ? "1 · Lapsed" : "0 · Retained";
    byId("percent").textContent = percent + "%";
    byId("arc").setAttribute("stroke-dasharray", percent + " 100");
    byId("label").textContent = answer;
    byId("message").textContent = fixed
      ? selected.querySelector("strong").textContent + " · September 2025"
      : "Synthetic prediction for September 2025.";

    health("Model ready", "ready");
    busy(false);
  } catch (error) {
    busy(false);
    failed(error, () => score(selected));
  }
}
form.addEventListener("submit", event => {
  event.preventDefault();
  if (fixed) {
    if (event.submitter && !event.submitter.disabled) score(event.submitter);
  } else if (!byId("submit").disabled) score();
});
form.addEventListener("input", event => {
  if (!controls.has(event.target.id)) return;
  showError(event.target.id, "");
  clearResult("Profile changed. Predict again for an updated result.");
});
if (!fixed) {
  byId("example").onclick = () => populate(example);
  byId("reset").onclick = () => populate({});
}
byId("retry").onclick = () => retryAction();
connect();

// Presentation preference, separate from prediction inputs and response state.
(() => {
  const key = "instamart-ui-motion";
  const button = byId("pause");
  const preference = matchMedia("(prefers-reduced-motion: reduce)");
  let enabled = true;
  try { enabled = localStorage.getItem(key) !== "off"; } catch {}
  function sync() {
    const active = enabled && !preference.matches;
    document.body.classList.toggle("still", !active);
    button?.setAttribute("aria-checked", String(active));
  }
  button?.addEventListener("click", () => {
    enabled = document.body.classList.contains("still");
    try { localStorage.setItem(key, enabled ? "on" : "off"); } catch {}
    sync();
  });
  preference.addEventListener?.("change", sync);
  sync();
})();
