const $ = (id) => document.getElementById(id);
const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
const f = (x, d = 1) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(d));
const rng = (r, d = 1, u = "") => `${f(r[0], d)}–${f(r[1], d)}${u ? " " + u : ""}`;
const C = { cache: "#16a34a", small: "#4ade80", escalated: "#f59e0b", large: "#a1a1aa" };
const ROUTE_LABEL = { cache: "From cache", small: "Small model (check passed)", escalated: "Escalated to large", large: "Large (pass-through)" };
const ROUTE_BADGE = { cache: "green", small: "green", escalated: "amber", large: "zinc", deferred: "blue" };

$("base").textContent = location.origin + "/v1";
const openSheet = () => { $("drawer").classList.add("open"); $("overlay").classList.add("open"); };
const closeSheet = () => { $("drawer").classList.remove("open"); $("overlay").classList.remove("open"); };
$("openDrawer").onclick = openSheet;
$("closeDrawer").onclick = closeSheet;
$("overlay").onclick = closeSheet;
if (location.hash === "#formulas") openSheet();

async function j(u) {
  const r = await fetch(u);
  if (!r.ok) throw new Error(`${u} returned ${r.status}`);
  return r.json();
}
const esc = (t) => String(t).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
// Turn any failed response into one readable sentence (OpenAI-style error bodies, plain text, or host error pages).
async function errorText(r) {
  const raw = await r.text();
  let d = null;
  try { d = JSON.parse(raw); } catch (_) { /* not JSON */ }
  const m = d && (d.error?.message || (typeof d.error === "string" && d.error) || (typeof d.detail === "string" && d.detail));
  if (m) return m;
  if (r.status === 504) return "The request took too long and the host cut it off. Try a shorter prompt or try again.";
  if (r.status === 413) return "The prompt is too large for this gateway.";
  return `Request failed with HTTP ${r.status}.`;
}
function showError(msg, hint) {
  $("result").className = "result";
  $("result").innerHTML = `<div class="ans err">${esc(msg)}</div>${hint ? `<div class="muted small">${esc(hint)}</div>` : ""}`;
}

function kpi(label, value, sub, trend) {
  return `<div class="card kpi"><div class="l">${label}${trend ? `<span class="trend good">${trend}</span>` : ""}</div><div class="v">${value}</div><div class="s">${sub}</div></div>`;
}

function renderBench(b) {
  if (!b.measured) { $("kpis").innerHTML = `<div class="card kpi">No benchmark yet: run bench/replay.py.</div>`; return; }
  const m = b.measured, q = b.quality, mo = b.modelled, w = b.workload;
  $("wl").textContent = `Benchmark replay of ${w.requests} requests (${w.verbatim_repeats} repeats, ${w.paraphrases} paraphrases). A sends everything to ${b.models.large}; B is the same requests through PromptPrune.`;
  $("kpis").innerHTML =
    kpi("Large-model calls", `${m.large_calls_A} → ${m.large_calls_B}`, `<b>${pct(m.large_calls_avoided_pct)} avoided</b> · measured`, "−" + pct(m.large_calls_avoided_pct)) +
    kpi("Answered from cache", pct(m.cache_hit_rate), `${m.calls_avoided_cache} calls never made · ${m.cache_false_hits} false matches`) +
    kpi("Tokens on small model", pct(m.tokens_downshifted_share), `${m.tokens_small_served_B.toLocaleString()} of ${m.tokens_A.toLocaleString()} tokens`) +
    kpi("Escalation rate", pct(m.escalation_rate, 1), `${m.escalations} answers failed a check`) +
    kpi("Model compute time", `${f(m.compute_s_B, 0)} s`, `down from ${f(m.compute_s_A, 0)} s on this laptop`, "−" + pct(m.compute_saved_pct));

  const rows = [["Energy", "Wh", mo.wh_A, mo.wh_B, 1], ["Carbon", "gCO2e", mo.gco2e_A, mo.gco2e_B, 2], ["Water", "mL", mo.ml_A, mo.ml_B, 0]];
  $("impactBars").innerHTML = rows.map(([n, u, A, B, d]) => {
    const max = A[1];
    const lane = (r, top, col) => `<div class="lane" style="top:${top}px;width:${(r[1] / max) * 100}%;background:linear-gradient(90deg, ${col} ${(r[0] / r[1]) * 100}%, ${col}40 ${(r[0] / r[1]) * 100}%)"></div>`;
    const sv = [A[0] - B[0], A[1] - B[1]];
    return `<div class="ibar"><div class="name">${n}<small>${u}</small></div><div class="track">${lane(A, 2, "#a1a1aa")}${lane(B, 19, "#16a34a")}</div>` +
      `<div class="saved"><b>saved ${rng(sv, d, u)}</b>A ${rng(A, d)} · B ${rng(B, d)}</div></div>`;
  }).join("") + `<div class="legend"><span><i style="background:#a1a1aa"></i>A · large only</span><span><i style="background:#16a34a"></i>B · PromptPrune</span><span><i style="background:#16a34a40"></i>upper end of range</span></div>`;
  $("impactFoot").textContent = `Energy down ${pct(mo.wh_saved_pct[0])}–${pct(mo.wh_saved_pct[1])}. Carbon at ${f(mo.intensity_ref, 0)} gCO2/kWh, the live GB grid during run A.`;

  const rt = m.routes_B, tot = Object.values(rt).reduce((a, b) => a + b, 0);
  let a0 = -Math.PI / 2, paths = "";
  for (const k of ["cache", "small", "escalated", "large"]) {
    if (!rt[k]) continue;
    const a1 = a0 + (rt[k] / tot) * Math.PI * 2, R = 84, r = 60, cx = 110, cy = 100;
    const p = (a, rad) => `${cx + rad * Math.cos(a)},${cy + rad * Math.sin(a)}`;
    const big = a1 - a0 > Math.PI ? 1 : 0;
    paths += `<path d="M${p(a0, R)} A${R},${R} 0 ${big} 1 ${p(a1, R)} L${p(a1, r)} A${r},${r} 0 ${big} 0 ${p(a0, r)} Z" fill="${C[k]}" stroke="#fff" stroke-width="2"/>`;
    a0 = a1;
  }
  $("routes").innerHTML = `<svg viewBox="0 0 220 200" width="100%" height="230">${paths}<text x="110" y="100" text-anchor="middle" font-size="28" font-weight="700" fill="#09090b">${pct(1 - m.large_calls_B / tot)}</text><text x="110" y="120" text-anchor="middle" font-size="10" fill="#71717a">skipped the large model</text></svg>`;
  $("routeLegend").innerHTML = Object.entries(rt).map(([k, v]) => `<span><i style="background:${C[k]}"></i>${ROUTE_LABEL[k]} · <b style="color:#09090b">${v}</b></span>`).join("");

  const cats = [["fact", "Facts"], ["math", "Math"], ["json", "JSON"], ["code", "Code"], ["all", "All graded"]];
  const bar = (r, col, ink) => `<div class="bar"><span style="width:${r * 100}%;background:${col}"></span><em style="color:${ink}">${pct(r)}</em></div>`;
  $("qualityDesc").textContent = `${q.A.all.n} graded requests · code runs hidden tests`;
  $("quality").innerHTML = `<div class="qrow qhead"><span></span><span>A · large only</span><span>B · PromptPrune</span></div>` +
    cats.map(([c, l]) => `<div class="qrow"><span>${l}</span>${bar(q.A[c].rate, "#e4e4e7", "#3f3f46")}${bar(q.B[c].rate, c === "all" ? "#16a34a" : "#bbf7d0", c === "all" ? "#fff" : "#166534")}</div>`).join("") +
    `<div class="qrow"><span>Free text</span><span><span class="badge zinc">judge ${q.A.text_judge.mean.toFixed(2)} / 5</span></span><span><span class="badge green">judge ${q.B.text_judge.mean.toFixed(2)} / 5</span></span></div>`;

  const c = b.campus;
  $("campusDesc").textContent = `${c.students.toLocaleString()} students × ${c.prompts_per_day} prompts/day × ${c.days} days`;
  $("campus").innerHTML =
    `<div class="campus-it"><span>Energy saved / year</span><b>${rng(c.kwh_saved_per_year, 0, "kWh")}</b></div>` +
    `<div class="campus-it"><span>Carbon avoided / year</span><b>${rng(c.kg_co2e_per_year, 0, "kg")}</b></div>` +
    `<div class="campus-it"><span>Water saved / year</span><b>${rng(c.litres_water_per_year, 0, "L")}</b></div>` +
    `<p class="foot">Same workload mix and repeat share as the replay; grid at the reference intensity. Real campuses will differ.</p>`;

  const fa = b.factors;
  $("formulas").innerHTML =
    `<div class="f"><h4>Energy per request</h4><code>${fa.formulas.energy}</code><p>small ${fa.energy_wh_per_ref.small.join("–")} Wh · large ${fa.energy_wh_per_ref.large.join("–")} Wh per 100-in/300-out prompt</p><p>${fa.sources.energy_small}</p><p>${fa.sources.energy_large}</p></div>` +
    `<div class="f"><h4>Energy saved</h4><code>${fa.formulas.energy_saved}</code><p>Run A was measured: the same ${w.requests} requests really went to ${b.models.large}.</p></div>` +
    `<div class="f"><h4>Carbon</h4><code>${fa.formulas.carbon}</code><p>${fa.sources.carbon}</p></div>` +
    `<div class="f"><h4>Deferral</h4><code>${fa.formulas.deferral}</code><p>Shift by carbon, not price: price-only shifting can raise emissions.</p></div>` +
    `<div class="f"><h4>Water</h4><code>${fa.formulas.water}</code><p>${fa.water_ml_per_wh.map((x) => x.toFixed(2)).join("–")} mL/Wh · ${fa.sources.water}</p></div>`;
}

function renderForecast(c, b) {
  const s = c.slots.slice(0, 96);
  if (!s.length) return;
  const W = 760, H = 230, L = 40, B = 26, T = 16;
  const max = Math.ceil(Math.max(...s.map((x) => x.intensity)) / 50) * 50 + 20;
  const x = (i) => L + (i / (s.length - 1)) * (W - L - 8);
  const y = (v) => T + (1 - v / max) * (H - T - B);
  const pts = s.map((p, i) => `${x(i)},${y(p.intensity)}`).join(" ");
  const deadline = Math.min(47, s.length - 1);
  const win = s.slice(0, deadline + 1);
  const bi = win.reduce((bi, p, i) => (p.intensity < win[bi].intensity ? i : bi), 0);
  let ticks = "", grid = "";
  for (let i = 0; i < s.length; i += 8) ticks += `<text x="${x(i)}" y="${H - 6}" font-size="10.5" fill="#71717a" text-anchor="middle">${new Date(s[i].from).toUTCString().slice(17, 22)}</text>`;
  for (let v = 0; v <= max; v += 50) grid += `<line x1="${L}" x2="${W - 8}" y1="${y(v)}" y2="${y(v)}" stroke="#f4f4f5"/><text x="${L - 8}" y="${y(v) + 3}" font-size="10.5" fill="#71717a" text-anchor="end">${v}</text>`;
  $("forecast").innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="100%">
    <defs><linearGradient id="fg" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="#2563eb" stop-opacity=".22"/><stop offset="1" stop-color="#2563eb" stop-opacity="0"/></linearGradient></defs>
    ${grid}<rect x="${x(0)}" y="${T}" width="${x(deadline) - x(0)}" height="${H - T - B}" fill="#16a34a" opacity=".05"/>
    <text x="${x(deadline) - 6}" y="${T + 12}" font-size="10.5" fill="#16a34a" text-anchor="end">24 h deadline</text>
    <polygon points="${x(0)},${y(0)} ${pts} ${x(s.length - 1)},${y(0)}" fill="url(#fg)"/>
    <polyline points="${pts}" fill="none" stroke="#2563eb" stroke-width="2"/>
    <circle cx="${x(0)}" cy="${y(s[0].intensity)}" r="5" fill="#fff" stroke="#dc2626" stroke-width="2.5"/><text x="${x(0) + 10}" y="${y(s[0].intensity) - 10}" font-size="11.5" font-weight="600" fill="#dc2626">now ${s[0].intensity.toFixed(0)}</text>
    <circle cx="${x(bi)}" cy="${y(win[bi].intensity)}" r="5.5" fill="#16a34a" stroke="#fff" stroke-width="2"/><text x="${x(bi)}" y="${y(win[bi].intensity) + 22}" font-size="11.5" font-weight="600" fill="#16a34a" text-anchor="middle">cleanest ${win[bi].intensity.toFixed(0)}</text>
    ${ticks}</svg>`;
  $("fcDesc").textContent = `${c.source} · gCO2/kWh · UTC`;
  const d = b && b.deferral;
  $("deferFoot").innerHTML = d && d.jobs
    ? `In the replay, ${d.jobs} batch jobs tagged <code>x-deferrable: true</code> ran at <b>${f(d.intensity_at_run, 0)}</b> instead of <b>${f(d.intensity_at_submit, 0)}</b> gCO2/kWh (${pct(1 - d.intensity_at_run / d.intensity_at_submit)} cleaner).`
    : `Tag a request <code>x-deferrable: true</code> to queue it for the cleanest slot.`;
  $("gridNow").innerHTML = `<span class="dot"></span>${c.region} grid · ${c.now.toFixed(0)} gCO2/kWh`;
}

async function renderLive() {
  const [s, rows] = await Promise.all([j("/api/stats?run=live"), j("/api/recent?limit=8")]);
  $("liveStats").innerHTML = `<span class="badge outline">live requests ${s.requests}</span><span class="badge outline">from cache ${s.calls_avoided}</span><span class="badge outline">Wh saved ${rng(s.wh_saved, 2)}</span>`;
  $("ledgerRows").innerHTML = rows.map((r) => `<tr><td class="mono">${r.id}</td><td>${r.run}</td><td><span class="badge ${ROUTE_BADGE[r.route] || "zinc"}">${r.route}</span>${r.deferred ? ' <span class="badge blue">deferred</span>' : ""}</td><td class="mono">${r.served_model}</td><td class="r">${r.tokens_in + r.tokens_out}</td><td>${r.check_reason || (r.cache_hit ? "similarity " + r.cache_similarity.toFixed(3) : "–")}</td><td class="r mono">${r.wh_hi < 0.0005 ? "&lt;0.001" : r.wh_lo.toFixed(3) + "–" + r.wh_hi.toFixed(3)}</td><td class="r">${r.intensity_run.toFixed(0)}</td></tr>`).join("");
}

// ---------------------------------------------------------------- playground
$("deferSwitch").onclick = () => {
  const on = $("deferSwitch").getAttribute("aria-checked") !== "true";
  $("deferSwitch").setAttribute("aria-checked", String(on));
};

async function send() {
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  const deferrable = $("deferSwitch").getAttribute("aria-checked") === "true";
  $("send").disabled = true;
  $("result").className = "result";
  $("result").innerHTML = `<span class="spinner"></span><span class="muted">Routing through PromptPrune…</span>`;
  const t0 = performance.now();
  const headers = { "content-type": "application/json" };
  const key = $("gwKey").value.trim();
  if (key) { headers["authorization"] = "Bearer " + key; localStorage.setItem("ppKey", key); }
  if (deferrable) { headers["x-deferrable"] = "true"; headers["x-deadline-hours"] = "24"; }
  let r, d;
  try {
    r = await fetch("/v1/chat/completions", { method: "POST", headers, body: JSON.stringify({ model: INFO.large_model || "auto", temperature: 0, max_tokens: 300, messages: [{ role: "user", content: prompt }] }) });
    if (!r.ok) {
      const msg = await errorText(r);
      const hint = r.status === 401 ? (INFO.auth_required ? "Enter the gateway access key in the field above." : "") :
        r.status === 429 ? "The model provider is rate-limiting this gateway; wait a minute." : "";
      if (r.status === 401) { $("gwKey").hidden = false; $("gwKey").focus(); }
      showError(msg, hint);
      return;
    }
    d = await r.json();
  } catch (e) {
    showError("Could not reach the PromptPrune gateway.", navigator.onLine ? "The server may be restarting; try again in a moment." : "You appear to be offline.");
    return;
  } finally {
    $("send").disabled = false;
  }
  const ms = performance.now() - t0;
  if (d.object === "promptprune.job") {
    const at = new Date(d.run_at);
    $("result").innerHTML = `<div class="meta"><span class="badge blue">deferred · 202</span><span class="badge outline">${d.id.length > 24 ? d.id.slice(0, 20) + "…" : d.id}</span></div>
      <div class="ans">Queued for the cleanest grid slot before the deadline: <b>${at.toUTCString().slice(17, 22)} UTC</b>.</div>
      <div class="fp"><div>grid now<b>${d.intensity_now.toFixed(0)} gCO2/kWh</b></div><div>grid at run<b>${d.intensity_run.toFixed(0)} gCO2/kWh</b></div><div>cleaner<b>${d.intensity_now ? pct(1 - d.intensity_run / d.intensity_now) : "–"}</b></div></div>`;
  } else {
    const p = d.promptprune, fp = p.footprint.wh, base = p.baseline.wh;
    const extra = p.route === "cache" ? `similarity ${p.cache_similarity.toFixed(3)}` : p.check_reason || "";
    $("result").innerHTML = `<div class="meta"><span class="badge ${ROUTE_BADGE[p.route]}">${p.route}</span><span class="badge outline">${d.model}</span>${extra ? `<span class="badge outline">${extra}</span>` : ""}<span class="badge outline">${ms.toFixed(0)} ms</span></div>
      <div class="ans">${esc(d.choices?.[0]?.message?.content || "(the model returned an empty answer)")}</div>
      <div class="fp"><div>this request<b>${fp[0].toFixed(3)}–${fp[1].toFixed(3)} Wh</b></div><div>large-model baseline<b>${base[0].toFixed(3)}–${base[1].toFixed(3)} Wh</b></div><div>saved<b>${pct(base[1] ? 1 - fp[1] / base[1] : 0)}</b></div></div>`;
  }
  renderLive().catch(() => {});
}
$("send").onclick = send;
$("prompt").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) send(); });

let INFO = {};
(async () => {
  INFO = await j("/api/info").catch(() => ({}));
  if (INFO.large_model) $("modelName").textContent = INFO.large_model;
  if (INFO.auth_required) { $("gwKey").hidden = false; $("gwKey").value = localStorage.getItem("ppKey") || ""; }
  if (INFO.provider_ready === false) showError("This deployment has no model provider key yet, so the playground cannot answer.", "The operator needs to set GEMINI_API_KEY. The benchmark results below still load.");
  const b = await j("/api/bench").catch(() => ({}));
  try { renderBench(b); } catch (e) { console.warn("bench render failed", e); }
  try { renderForecast(await j("/api/carbon"), b); } catch (e) { console.warn("forecast unavailable", e); }
  const live = () => renderLive().catch((e) => console.warn("live stats unavailable", e));
  live();
  setInterval(live, 4000);
})();
