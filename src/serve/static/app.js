// COD Risk Engine demo website: every answer comes from POST /score/simple.
"use strict";

const ACTIONS = ["A1_allow_cod", "A2_confirmation", "A3_upi_discount", "A4_partial_advance", "A5_prepaid_only"];
const SHORT = { A1_allow_cod: "Plain COD", A2_confirmation: "WhatsApp confirm", A3_upi_discount: "UPI discount",
                A4_partial_advance: "₹99 advance", A5_prepaid_only: "Prepaid only" };
const BADGE = { A1_allow_cod: "Allow COD", A2_confirmation: "WhatsApp confirmation", A3_upi_discount: "Offer UPI discount",
                A4_partial_advance: "Ask ₹99 advance", A5_prepaid_only: "Prepaid only" };
const VALUES = [499, 899, 1499, 2499, 4999, 6500];
const REPEATS = [1, 2, 3, 5];
const CUSTOMER = { old_account: "Account 2+ years old", new_account: "New account (7 days)", guest: "Guest checkout" };
const SOURCE = { direct: "Direct", google_ads: "Google ads", meta_ads: "Meta ads", instagram_organic: "Instagram",
                 influencer: "Influencer", whatsapp_broadcast: "WhatsApp broadcast" };

const PRESETS = [
  { name: "Regular customer", sub: "Delhi · 2-year account", value: 899, repeats: 1, junk: false,
    order: { category: "accessories", typed_pincode: "110001", address: "H No 12, Gali 4, near Shiv Mandir, Laxmi Nagar",
             customer: "old_account", utm_source: "google_ads", courier: "Delhivery" } },
  { name: "New account, small town", sub: "Bihar · 7-day account", value: 2499, repeats: 1, junk: false,
    order: { category: "fashion", typed_pincode: "845401", address: "Ward 7, near bus stand, Rampur road",
             customer: "new_account", utm_source: "meta_ads", courier: "Delhivery" } },
  { name: "Guest checkout", sub: "Repeat orders, 2 sizes", value: 1499, repeats: 3, junk: true,
    order: { category: "fashion", typed_pincode: "110001", address: "Plot 9, near water tank, Mayur Vihar",
             customer: "guest", utm_source: "meta_ads", courier: "Delhivery", num_items: 2, multi_size: true } },
  { name: "Expensive order", sub: "Delhi · electronics", value: 6500, repeats: 1, junk: false,
    order: { category: "electronics", typed_pincode: "110001", address: "Flat 402, Shanti Apartments, Sector 21, Dwarka",
             customer: "old_account", utm_source: "google_ads", courier: "Delhivery" } },
];

const $ = (id) => document.getElementById(id);
const rupees = (v) => (v < 0 ? "−₹" : "₹") + Math.abs(Math.round(v)).toLocaleString("en-IN");
const el = (tag, attrs = {}, text) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text != null) e.textContent = text;
  return e;
};

// ---------------------------------------------------------------- API status
async function checkHealth() {
  const box = $("status"), txt = $("status-text");
  const slow = setTimeout(() => { box.className = "status wait"; txt.textContent = "Waking up the server…"; }, 2500);
  try {
    const t = performance.now();
    const r = await fetch("/health", { cache: "no-store" });
    clearTimeout(slow);
    if (!r.ok) throw new Error(r.status);
    box.className = "status ok";
    txt.textContent = `API online · ${Math.round(performance.now() - t)} ms`;
  } catch (e) {
    clearTimeout(slow);
    box.className = "status down";
    txt.textContent = "API offline";
  }
}

// ---------------------------------------------------------------- try an order
const state = { preset: 2, value: 1499, repeats: 3, junk: true };

function pills(container, items, current, onPick, label) {
  container.replaceChildren(...items.map((v) => {
    const b = el("button", { class: "pill", type: "button", "aria-pressed": String(v === current) }, label(v));
    b.addEventListener("click", () => onPick(v));
    return b;
  }));
}

function renderControls() {
  $("presets").replaceChildren(...PRESETS.map((p, i) => {
    const b = el("button", { class: "preset", type: "button", "aria-pressed": String(i === state.preset) });
    b.append(el("span", {}, p.name), el("small", {}, p.sub));
    b.addEventListener("click", () => { Object.assign(state, { preset: i, value: p.value, repeats: p.repeats, junk: p.junk }); update(); });
    return b;
  }));
  pills($("values"), VALUES, state.value, (v) => { state.value = v; update(); }, (v) => "₹" + v.toLocaleString("en-IN"));
  pills($("repeats"), REPEATS, state.repeats, (v) => { state.repeats = v; update(); }, String);
  $("junk").setAttribute("aria-pressed", String(state.junk));
}

function exampleOrder() {
  const p = PRESETS[state.preset];
  return { ...p.order, order_value: state.value, orders_last_24h: state.repeats, address: state.junk ? "test" : p.order.address };
}

let pending = 0;
async function score(order) {
  const ticket = ++pending;
  const box = $("result"), err = $("r-err");
  box.classList.add("busy");
  err.hidden = true;
  try {
    const r = await fetch("/score/simple", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(order) });
    const body = await r.json();
    if (ticket !== pending) return;                      // a newer request is on its way
    if (!r.ok) throw new Error(typeof body.detail === "string" ? body.detail : "please check the fields");
    showResult(order, body);
  } catch (e) {
    if (ticket !== pending) return;
    err.textContent = "Couldn't score this order: " + e.message + ".";
    err.hidden = false;
  } finally {
    if (ticket === pending) box.classList.remove("busy");
  }
}

function showResult(order, d) {
  const risk = d.risk;
  const color = risk < 0.15 ? "#0E7A5F" : risk < 0.3 ? "#9A5A00" : risk < 0.45 ? "#C2410C" : "#B42318";
  const band = risk < 0.15 ? "Low" : risk < 0.3 ? "Medium" : risk < 0.45 ? "High" : "Very high";
  const pct = Math.round(risk * 100) + "%";
  $("r-risk").textContent = pct; $("r-risk").style.color = color;
  $("r-band").textContent = band; $("r-band").style.color = color;
  $("r-meter").style.width = pct; $("r-meter").style.background = color;
  const act = $("r-action");
  act.textContent = BADGE[d.action];
  act.style.background = d.action === "A1_allow_cod" ? "#0E6B58" : (d.action === "A4_partial_advance" || d.action === "A5_prepaid_only") ? "#B42318" : "#9A5A00";

  const chips = ["₹" + Math.round(order.order_value).toLocaleString("en-IN"), cap(order.category), `Tier ${d.tier} · pincode ${order.typed_pincode}`,
                 CUSTOMER[order.customer], SOURCE[order.utm_source] || order.utm_source,
                 `${order.orders_last_24h} ${order.orders_last_24h === 1 ? "order" : "orders"} in 24 h`];
  if (order.address.trim().toLowerCase() === "test") chips.push('Address: "test"');
  $("r-chips").replaceChildren(...chips.map((c) => el("span", {}, c)));

  let reason = d.explanation.split(" Why this action")[0].replace(/^[^:]*:\s*/, "");
  const low = reason.match(/^low risk \((.*)\)\.?$/);
  if (low) reason = `no action needed. Main factor: ${low[1]}.`;
  $("r-why").textContent = reason.charAt(0).toUpperCase() + reason.slice(1);

  const vals = ACTIONS.map((a) => d.action_values[a]);
  const max = Math.max(...vals.map(Math.abs)) || 1;
  $("r-bars").replaceChildren(...ACTIONS.map((a, k) => {
    const on = a === d.action, v = vals[k];
    const row = el("div", { class: "bar" + (on ? " on" : "") });
    const track = el("div", { class: "track" });
    const fill = el("div", { class: "fill" });
    fill.style.width = Math.max(2, Math.round(Math.abs(v) / max * 100)) + "%";
    fill.style.background = on ? "#0E6B58" : v < 0 ? "#E8A598" : "#C9C6BD";
    track.append(fill);
    row.append(el("span", {}, SHORT[a]), track, el("span", { class: "v" }, rupees(v)));
    return row;
  }));

  const best = ACTIONS[vals.indexOf(Math.max(...vals))];
  let note;
  if (best !== d.action) note = `${SHORT[best]} scores ${rupees(Math.max(...vals) - d.action_values[d.action])} higher, but would push away more honest customers. The walk-away limits pick ${SHORT[d.action]}.`;
  else if (d.action === "A1_allow_cod") note = "Plain COD already earns the most, so the engine adds no friction.";
  else note = `${SHORT[d.action]} is expected to earn ${rupees(d.expected_gain_vs_cod)} more than plain COD on this order.`;
  $("r-note").textContent = note + ` Answered in ${Math.round(d.latency_ms)} ms.`;
}

const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

let timer;
function update() {
  renderControls();
  clearTimeout(timer);
  timer = setTimeout(() => score(exampleOrder()), 120);
}

function setTab(build) {
  $("tab-ex").setAttribute("aria-selected", String(!build));
  $("tab-build").setAttribute("aria-selected", String(build));
  $("panel-ex").hidden = build;
  $("panel-build").hidden = !build;
}

function readForm() {
  const f = new FormData($("panel-build"));
  return {
    order_value: Number(f.get("order_value")), category: f.get("category"), typed_pincode: String(f.get("typed_pincode")).trim(),
    customer: f.get("customer"), address: String(f.get("address")), utm_source: f.get("utm_source"), courier: f.get("courier"),
    num_items: Number(f.get("num_items")) || 1, multi_size: false, orders_last_24h: Number(f.get("orders_last_24h")) || 1,
  };
}

// ---------------------------------------------------------------- 1,000 dots
function setupDots() {
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const idx = Array.from({ length: 1000 }, (_, k) => k);
  for (let k = 999; k > 0; k--) { const r = Math.floor(rnd() * (k + 1)); [idx[k], idx[r]] = [idx[r], idx[k]]; }
  const kind = new Array(1000).fill(0);
  idx.forEach((k, r) => { kind[k] = r < 181 ? 1 : r < 251 ? 2 : r < 261 ? 3 : 0; });
  const dots = kind.map(() => el("span"));
  $("dots").replaceChildren(...dots);
  let after = false;
  const paint = () => {
    dots.forEach((d, k) => {
      const t = kind[k];
      d.style.background = t === 1 ? "#D1432B" : t === 2 ? (after ? "#13976F" : "#D1432B") : t === 3 && after ? "#7B7F87" : "#D9D6CE";
    });
    const rows = after
      ? [["#D1432B", "<b>181</b> still came back"], ["#13976F", "<b>70</b> returns avoided"], ["#7B7F87", "<b>10</b> honest customers walked away"], ["#D9D6CE", "delivered and paid"]]
      : [["#D1432B", "<b>251</b> would come back under plain COD"], ["#D9D6CE", "delivered and paid"]];
    $("legend").innerHTML = rows.map(([c, t]) => `<div><i style="background:${c}"></i>${t}</div>`).join("");
    $("dots-btn").textContent = after ? "Show without the engine" : "Apply the engine";
    $("dots").setAttribute("aria-label", after
      ? "1,000 orders with the engine: 181 returned, 70 returns avoided, 10 honest customers lost"
      : "1,000 orders under plain COD: 251 would come back");
  };
  $("dots-btn").addEventListener("click", () => { after = !after; paint(); });
  paint();
}

// ---------------------------------------------------------------- static lists
const DRIVERS = [["Category", 0.34], ["Delivery area", 0.28], ["Address", 0.25], ["Account", 0.25], ["Rapid repeats", 0.15], ["Traffic source", 0.14], ["Courier", 0.11]];
const CONCEPTS = [
  ["Data and setup", ["Semi-synthetic generator", "Counterfactual outcomes", "Time split with gaps", "Label delay and censoring"]],
  ["Leakage control", ["Point-in-time features", "Post-dispatch fields banned", "Adversarial validation"]],
  ["Features", ["Hierarchical smoothing", "Safe target encoding", "Velocity features", "Address text signals"]],
  ["Modelling", ["Logistic regression + splines", "CatBoost · XGBoost · EBM", "Pre-registered selection", "Walk-forward CV", "Paired bootstrap CIs"]],
  ["Probabilities and reasons", ["Calibration (ECE)", "Platt vs isotonic", "Exact reason codes", "SHAP", "Decoy features"]],
  ["Decisions", ["Expected-value actions", "Lagrangian constraints", "Reward hacking", "Simulation", "Sensitivity analysis"]],
  ["Causal inference", ["Selection bias", "Positivity", "IPW", "Exploration and holdout", "Winner's curse"]],
  ["Fairness", ["Equalized odds", "Calibration trade-off", "Proxy variables", "Per-group limits"]],
  ["MLOps", ["Feature store parity", "FastAPI serving", "Stress tests", "Drift monitoring", "Docker", "A/B test design"]],
];

function setupLists() {
  $("drivers").replaceChildren(...DRIVERS.map(([n, v], k) => {
    const row = el("div", { class: "tbar", style: "grid-template-columns: 110px minmax(0, 1fr) 36px" });
    const b = el("div", { class: "b" });
    b.style.width = Math.round(v / 0.34 * 100) + "%";
    b.style.background = k < 2 ? "#0E6B58" : k < 4 ? "#2E8C76" : k < 6 ? "#6DB3A2" : "#9CCBBE";
    row.append(el("span", {}, n), b, el("span", { class: "v" }, v.toFixed(2)));
    return row;
  }));
  $("concepts").replaceChildren(...CONCEPTS.map(([name, items]) => {
    const g = el("div");
    const tags = el("div", { class: "tags" });
    tags.append(...items.map((t) => el("span", {}, t)));
    g.append(el("b", {}, name), tags);
    return g;
  }));
}

// ---------------------------------------------------------------- start
document.addEventListener("DOMContentLoaded", () => {
  checkHealth();
  setupDots();
  setupLists();
  $("junk").addEventListener("click", () => { state.junk = !state.junk; update(); });
  $("tab-ex").addEventListener("click", () => { setTab(false); update(); });
  $("tab-build").addEventListener("click", () => setTab(true));
  $("panel-build").addEventListener("submit", (e) => { e.preventDefault(); score(readForm()); });
  update();
});
