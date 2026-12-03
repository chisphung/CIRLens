"use strict";
/* CIRLens front end: a small hash-routed single-page app with no dependencies. */

const main = document.getElementById("main");
const modal = document.getElementById("modal");
const enc = encodeURIComponent;
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const num = (x, d = 2) => (x == null ? "–" : Number(x).toFixed(d));
const int = (x) => (x == null ? "–" : Number(x).toLocaleString("en-US"));

/* ---------- storage (optional; never required) ---------- */
const store = {
  get(k, d) { try { const v = localStorage.getItem("cirlens:" + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("cirlens:" + k, JSON.stringify(v)); } catch { /* ignore */ } },
};

/* ---------- theme ---------- */
(function initTheme() {
  const saved = store.get("theme", null);
  if (saved) document.documentElement.dataset.theme = saved;
  document.getElementById("theme").addEventListener("click", () => {
    const dark = document.documentElement.dataset.theme
      ? document.documentElement.dataset.theme === "dark"
      : matchMedia("(prefers-color-scheme: dark)").matches;
    document.documentElement.dataset.theme = dark ? "light" : "dark";
    store.set("theme", document.documentElement.dataset.theme);
  });
})();

/* ---------- api ---------- */
async function api(path, params) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params || {})) {
    if (v !== undefined && v !== null && v !== "") url.searchParams.set(k, v);
  }
  const r = await fetch(url);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || data.error || r.statusText);
  return data;
}
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error || data.detail || r.statusText);
  return data;
}

/* ---------- routing ---------- */
function parseHash() {
  const raw = location.hash.replace(/^#/, "") || "/";
  const [path, qs] = raw.split("?");
  const parts = path.split("/").filter(Boolean).map(decodeURIComponent);
  return { parts, params: Object.fromEntries(new URLSearchParams(qs || "")) };
}
function href(parts, params) {
  const p = "#/" + parts.map(enc).join("/");
  const q = new URLSearchParams(Object.entries(params || {}).filter(([, v]) => v !== "" && v != null)).toString();
  return q ? p + "?" + q : p;
}
function go(parts, params) { location.hash = href(parts, params); }
function setCrumbs(items) {
  document.getElementById("crumbs").innerHTML = items.map((it) =>
    it.href ? `<a href="${it.href}">${esc(it.label)}</a>` : `<span>${esc(it.label)}</span>`)
    .join('<span class="sep">/</span>');
}

let lastPath = "";
async function route() {
  const { parts, params } = parseHash();
  document.onkeydown = null;
  const path = parts.join("/");
  if (path !== lastPath) window.scrollTo(0, 0);
  lastPath = path;
  try {
    if (!parts.length) return await viewHome();
    if (parts[0] === "run" && parts[1]) {
      const rid = parts[1];
      if (!parts[2]) return await viewOverview(rid, params);
      if (parts[2] === "queries") return await viewQueries(rid, params);
      if (parts[2] === "slices") return await viewSlices(rid, params);
      if (parts[2] === "q" && parts[3]) return await viewQuery(rid, parts[3], params);
    }
    if (parts[0] === "compare" && parts[1] && parts[2]) return await viewCompare(parts[1], parts[2], params);
    main.innerHTML = `<div class="notice">Page not found. <a href="#/">All runs</a></div>`;
  } catch (err) {
    main.innerHTML = `<div class="notice">${esc(err.message)}</div><p><a href="#/">All runs</a></p>`;
  }
}
window.addEventListener("hashchange", route);

/* ---------- images ---------- */
const imgUrl = (rid, idx, s = "thumb") => `/api/run/${enc(rid)}/image/${idx}?s=${s}`;
function img(rid, idx, { size = "thumb", cls = "", title = "", zoom = true } = {}) {
  if (idx == null || idx < 0) return `<span class="muted small">no image</span>`;
  const z = zoom ? ` data-zoom="${idx}" data-rid="${esc(rid)}"` : "";
  return `<img loading="lazy" class="${cls}" src="${imgUrl(rid, idx, size)}" alt="${esc(title)}" title="${esc(title)}"${z}>`;
}
document.addEventListener("click", (e) => {
  const t = e.target.closest("[data-zoom]");
  if (!t) return;
  e.preventDefault();
  e.stopPropagation();
  const cap = t.getAttribute("title") || "";
  modal.innerHTML = `<div><img src="${imgUrl(t.dataset.rid, t.dataset.zoom, "zoom")}" alt=""><div class="cap">${esc(cap)}</div></div>`;
  modal.hidden = false;
});
modal.addEventListener("click", () => { modal.hidden = true; modal.innerHTML = ""; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !modal.hidden) modal.click(); });

/* ---------- small charts ---------- */
function histogram(h, { band = null, fmt = (x) => num(x, 2), alt = false, height = 120 } = {}) {
  if (!h || !h.counts || !h.counts.length) return `<p class="muted small">No data.</p>`;
  const W = 400, H = height, pad = 18;
  const max = Math.max(...h.counts, 1);
  const n = h.counts.length;
  const lo = h.edges[0], hi = h.edges[h.edges.length - 1];
  const x = (v) => ((v - lo) / (hi - lo)) * W;
  const bw = W / n;
  let bars = "";
  h.counts.forEach((c, i) => {
    const bh = (c / max) * (H - pad - 4);
    bars += `<rect class="bar${alt ? " alt" : ""}" x="${i * bw + 0.5}" y="${H - pad - bh}" width="${Math.max(bw - 1, 1)}" height="${bh}"><title>${fmt(h.edges[i])} to ${fmt(h.edges[i + 1])}: ${c}</title></rect>`;
  });
  let bandRect = "";
  if (band) {
    const a = Math.max(lo, band[0]), b = Math.min(hi, band[1]);
    if (b > a) bandRect = `<rect class="band" x="${x(a)}" y="0" width="${x(b) - x(a)}" height="${H - pad}"></rect>`;
  }
  const mid = (lo + hi) / 2;
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="histogram">
    ${bandRect}${bars}
    <line class="axis" x1="0" x2="${W}" y1="${H - pad}" y2="${H - pad}"></line>
    <text x="0" y="${H - 4}">${fmt(lo)}</text>
    <text x="${W / 2}" y="${H - 4}" text-anchor="middle">${fmt(mid)}</text>
    <text x="${W}" y="${H - 4}" text-anchor="end">${fmt(hi)}</text>
  </svg>`;
}
const MOD_COLORS = {
  needs_both: "var(--c2)", text_alone: "var(--c3)", image_alone: "var(--c4)",
  either_alone: "var(--c5)", miss_ablation_hits: "var(--bad)", miss: "var(--c6)",
};
function stackBar(segments, total) {
  return `<div class="stack">${segments.filter((s) => s.value > 0).map((s) =>
    `<a href="${s.href || "#"}" style="width:${(100 * s.value) / total}%;background:${s.color}" title="${esc(s.label)}: ${int(s.value)} (${pct(s.value / total)})"></a>`).join("")}</div>`;
}

/* ---------- shared pieces ---------- */
function metricCells(vals, keys) { return keys.map((k) => `<td class="num">${num(vals?.[k], 2)}</td>`).join(""); }
function metricsTable(m) {
  if (!m || !m.macro) return `<p class="muted">This split has no targets, so there are no metrics. Its queries can still be browsed.</p>`;
  const keys = Object.keys(m.macro);
  const parts = Object.entries(m.partitions || {});
  let rows = "";
  if (parts.length > 1) {
    for (const [name, v] of parts) rows += `<tr><td>${esc(name)} <span class="muted small">${int(v.n)}</span></td>${metricCells(v, keys)}</tr>`;
    rows += `<tr><td><b>average</b></td>${metricCells(m.macro, keys).replaceAll("<td", "<td style='font-weight:600'")}</tr>`;
    rows += `<tr><td class="muted">all queries</td>${metricCells(m.micro, keys)}</tr>`;
  } else {
    rows += `<tr><td>all</td>${metricCells(m.macro, keys)}</tr>`;
  }
  let subset = "";
  if (m.subset) {
    const sk = Object.keys(m.subset);
    subset = `<h3>Within the image set (Recall<sub>subset</sub>)</h3><table><thead><tr>${sk.map((k) => `<th class="num">${k}</th>`).join("")}</tr></thead>
      <tbody><tr>${sk.map((k) => `<td class="num">${num(m.subset[k], 2)}</td>`).join("")}</tr></tbody></table>`;
  }
  return `<div class="table-wrap"><table><thead><tr><th></th>${keys.map((k) => `<th class="num">${k}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>${subset}`;
}
function runHeader(info, tab) {
  const rid = info.id;
  const sib = info.siblings || [];
  const cmp = sib.length ? `<a href="${href(["compare", rid, sib[0].id])}" class="${tab === "compare" ? "on" : ""}">Compare</a>` : "";
  const sub = [esc(info.group), info.model?.name ? esc(info.model.name) : "", info.n_queries ? int(info.n_queries) + " queries" : ""].filter(Boolean).join(" · ");
  return `<div class="head"><div><h1>${esc(info.name)}</h1><div class="sub">${sub}</div></div></div>
    <nav class="tabs">
      <a href="${href(["run", rid])}" class="${tab === "overview" ? "on" : ""}">Overview</a>
      <a href="${href(["run", rid, "queries"])}" class="${tab === "queries" ? "on" : ""}">Queries</a>
      <a href="${href(["run", rid, "slices"])}" class="${tab === "slices" ? "on" : ""}">Slices</a>
      ${cmp}
    </nav>`;
}
function qlink(rid, params) { return href(["run", rid, "queries"], params); }
function rankChip(rank, k) {
  if (rank == null || rank <= 0) return `<span class="chip">no target</span>`;
  const cls = rank === 1 ? "good" : rank <= k ? "warn" : "bad";
  return `<span class="chip ${cls}" title="rank of the best target">rank ${int(rank)}</span>`;
}

/* ---------- views: home ---------- */
async function viewHome() {
  setCrumbs([]);
  const { runs, version } = await api("/api/runs");
  if (!runs.length) {
    main.innerHTML = `<h1>No runs yet</h1>
      <p>Create one with <code>cirlens run</code>, then reload this page. For example:</p>
      <pre class="card">cirlens run --dataset cirr --data-root /data/CIRR --split val \\
  --model clip_sum --model-arg arch=ViT-B-32 --out runs/cirr_clip</pre>`;
    return;
  }
  const groups = {};
  for (const r of runs) (groups[r.group] ||= []).push(r);
  let html = `<div class="head"><div><h1>Runs</h1><div class="sub">Pick a run to see where it fails, or tick two runs on the same split to compare them. CIRLens ${esc(version)}</div></div></div>`;
  for (const [group, rs] of Object.entries(groups)) {
    const keys = Object.keys(rs[0].headline || {});
    html += `<section class="card" style="margin-bottom:14px" data-group="${esc(group)}">
      <div class="head" style="margin-bottom:6px"><h2 style="margin:0">${esc(group)}</h2><span class="spacer"></span>
      <button class="small" data-compare disabled>Compare two</button></div>
      <div class="table-wrap"><table><thead><tr><th></th><th>Run</th><th>Model</th><th class="num">Queries</th>
      ${keys.map((k) => `<th class="num">${k}</th>`).join("")}<th>Probes</th></tr></thead><tbody>
      ${rs.map((r) => `<tr><td><input type="checkbox" value="${esc(r.id)}" aria-label="select ${esc(r.name)}"></td>
        <td><a href="${href(["run", r.id])}">${esc(r.name)}</a></td><td>${esc(r.model)}</td>
        <td class="num">${int(r.n_queries)}</td>${keys.map((k) => `<td class="num">${num(r.headline?.[k], 2)}</td>`).join("")}
        <td class="small muted">${r.probes.length}</td></tr>`).join("")}
      </tbody></table></div></section>`;
  }
  main.innerHTML = html;
  main.querySelectorAll("section[data-group]").forEach((sec) => {
    const btn = sec.querySelector("[data-compare]");
    const boxes = [...sec.querySelectorAll("input[type=checkbox]")];
    const sync = () => { btn.disabled = boxes.filter((b) => b.checked).length !== 2; };
    boxes.forEach((b) => b.addEventListener("change", sync));
    btn.addEventListener("click", () => {
      const [a, b] = boxes.filter((x) => x.checked).map((x) => x.value);
      go(["compare", a, b]);
    });
  });
}

/* ---------- views: overview ---------- */
async function viewOverview(rid, params) {
  const tau = params.tau || 0.01, dup = params.dup || 0.95;
  const s = await api(`/api/run/${enc(rid)}/summary`, { k: params.k, tau, dup });
  const k = s.k;
  setCrumbs([{ label: "Runs", href: "#/" }, { label: s.group }, { label: s.name }]);
  const base = { k };
  let html = runHeader(s, "overview");
  if (!s.images_found) {
    html += `<div class="notice">Images were not found under <code>${esc(s.data_root)}</code>. Start the viewer with
      <code>--data-root ${esc(s.dataset.name)}=/path/to/${esc(s.dataset.name)}</code> to see them. Numbers below do not need the images.</div>`;
  }
  html += `<div class="controls">
    <label>K <select id="k">${s.ks.map((x) => `<option ${x === k ? "selected" : ""}>${x}</option>`).join("")}</select></label>
    <label title="Margins smaller than this count as near-ties">tie threshold <input id="tau" type="number" step="0.005" min="0" value="${tau}"></label>
    <label title="Cosine similarity above which two images count as near-duplicates">duplicate threshold <input id="dup" type="number" step="0.01" min="0" max="1" value="${dup}"></label>
  </div><div class="grid">`;

  html += `<section class="card"><h2>Retrieval</h2>${metricsTable(s.metrics)}
    <p class="small muted">${int(s.n_images)} images · ${s.partitions.length > 1 ? s.partitions.length + " galleries (" + s.partitions.map((p) => esc(p.name)).join(", ") + ")" : "one gallery"}${s.dataset.exclude_reference ? " · the reference is removed from its own ranking" : ""}</p></section>`;

  if (s.modality) {
    const m = s.modality, total = m.n || 1;
    const segs = Object.entries(m.counts).map(([key, v]) => ({
      key, value: v, label: m.labels[key], color: MOD_COLORS[key], href: qlink(rid, { ...base, modality: key }) }));
    html += `<section class="card"><h2>Image or text?</h2>
      <p class="explain">Each query also runs with an empty text and with a blank gray image. A hit at K that the text alone also finds does not need the reference image, so it does not test composition.</p>
      ${stackBar(segs, total)}
      <div class="legend">${segs.map((sg) => `<i style="background:${sg.color}"></i><a href="${sg.href}">${esc(sg.label)}</a><span class="num">${int(sg.value)}</span><span class="num muted">${pct(sg.value / total)}</span>`).join("")}</div>
      <div class="kpis" style="margin-top:10px"><div class="kpi"><div class="label">R@${k}, text alone</div><div class="big">${num(m.text_alone_recall, 1)}</div></div>
      <div class="kpi"><div class="label">R@${k}, image alone</div><div class="big">${num(m.image_alone_recall, 1)}</div></div></div></section>`;
  }

  if (s.edits && s.edits.length) {
    html += `<section class="card"><h2>Does it read the text?</h2>
      <p class="explain">Each text is edited and the query is ranked again. A model that reads the words should push the target down after swapping two attribute words ("red shirt, blue collar" becomes "blue shirt, red collar") or replacing one ("red" becomes "blue").</p>
      <div class="table-wrap"><table><thead><tr><th>Edit</th><th class="num">Queries</th><th class="num" title="Hits at K that are still hits after the edit">Hits kept</th><th class="num" title="Queries whose target did not move down">Target not lowered</th><th class="num" title="Median change of log2(rank); positive means the target moved down">Rank change</th></tr></thead><tbody>
      ${s.edits.map((e) => `<tr><td><a href="${qlink(rid, { ...base, flag: e.probe + "_insensitive", sort: "edit_" + e.probe })}">${esc(e.label)}</a></td>
        <td class="num">${int(e.eligible)}</td><td class="num">${pct(e.kept_frac)}</td><td class="num">${pct(e.not_lowered_frac)}</td>
        <td class="num">${e.median_log2_rank_change == null ? "–" : "×" + num(Math.pow(2, e.median_log2_rank_change), 2)}</td></tr>`).join("")}
      </tbody></table></div>
      <p class="small muted">"Rank change" ×2 means the median target fell to twice its rank. Swaps need two different attribute words of one kind in the text, so fewer queries qualify.</p></section>`;
  }

  if (s.additivity) {
    const a = s.additivity;
    const segs = [
      { value: a.reference_mean, label: "reference image", color: "var(--c4)" },
      { value: a.text_mean, label: "text", color: "var(--c3)" },
      { value: a.interaction_mean, label: "interaction", color: "var(--c2)" },
    ];
    html += `<section class="card"><h2>Image plus text, or more?</h2>
      <p class="explain">For random pairs of queries (R₁, m₁) and (R₂, m₂), the model also embeds (R₁, m₂) and (R₂, m₁). The spread of the four queries splits into a reference part, a text part and an interaction, as in a two-way analysis of variance. A model that adds an image vector and a text vector has no interaction.</p>
      <div class="kpis"><div class="kpi"><div class="label">interaction share (mean)</div><div class="big">${pct(a.interaction_mean, 2)}</div></div>
      <div class="kpi"><div class="label">text share</div><div class="big">${pct(a.text_mean, 1)}</div></div>
      <div class="kpi"><div class="label">reference share</div><div class="big">${pct(a.reference_mean, 1)}</div></div></div>
      ${stackBar(segs, 1)}
      ${histogram(a.hist, { fmt: (x) => pct(x, 1) })}
      <a class="more" href="${qlink(rid, { ...base, sort: "interaction_desc" })}">Queries with the most interaction →</a>
      <span class="small muted"> · ${int(a.n_pairs)} pairs</span></section>`;
  }

  if (s.margins) {
    const m = s.margins;
    html += `<section class="card"><h2>Close calls</h2>
      <p class="explain">Margin is the score of the best target minus the score of the best wrong image. Near zero, a tiny change of the model or the text flips the result.</p>
      <div class="kpis"><div class="kpi"><div class="label">near-ties (|margin| &lt; ${num(m.tau, 3)})</div><div class="big">${pct(m.tie_frac)}</div></div>
      <div class="kpi"><div class="label">target ranked first</div><div class="big">${pct(m.won_frac)}</div></div></div>
      ${histogram(m.hist, { band: [-m.tau, m.tau], fmt: (x) => num(x, 2) })}
      <a class="more" href="${qlink(rid, { ...base, flag: "tie", sort: "tie" })}">Near-ties →</a></section>`;
  }

  const issues = [];
  if (s.reference) {
    const r = s.reference;
    issues.push(`<tr><td><a href="${qlink(rid, { ...base, flag: "reference_first" })}">Reference image ranked first</a>
      <div class="small muted">${r.excluded ? "The protocol removes the reference from the ranking, so this does not cost recall, but it shows how much the query stays near the reference." : "The reference stays in the gallery, so the model returns the unchanged input as its answer."}</div></td><td class="num">${pct(r.top1_frac)}</td></tr>`);
  }
  if (s.neighbors) {
    const nb = s.neighbors;
    issues.push(`<tr><td><a href="${qlink(rid, { ...base, flag: "top1_near_duplicate", sort: "dup" })}">Wrong top-1 that nearly duplicates the target</a>
      <div class="small muted">Image cosine ≥ ${num(nb.threshold, 2)}. Likely false negatives or duplicate gallery images.</div></td><td class="num">${int(nb.top1_near_duplicate)}</td></tr>`);
    issues.push(`<tr><td><a href="${qlink(rid, { ...base, flag: "target_near_duplicate" })}">Targets with a near-duplicate in the gallery</a></td><td class="num">${int(nb.target_has_near_duplicate)}</td></tr>`);
  }
  if (s.missing_images) issues.push(`<tr><td>Images missing or unreadable during the run</td><td class="num">${int(s.missing_images)}</td></tr>`);
  if (issues.length) {
    html += `<section class="card"><h2>Data issues</h2><p class="explain">Cases where the annotation, not the model, may be wrong.</p>
      <table><tbody>${issues.join("")}</tbody></table>
      ${s.neighbors ? histogram(s.neighbors.hist_top1, { band: [s.neighbors.threshold, 1], alt: true, height: 90 }) + `<p class="small muted">Similarity between the target and a wrong top-1, for ${int(s.neighbors.n_wrong_top1)} queries.</p>` : ""}</section>`;
  }

  if (s.foil_stats && s.foil_stats.length) {
    html += `<section class="card"><h2>Hard negatives</h2><p class="explain">Named foils from the dataset, scored against the same query.</p>
      <table><thead><tr><th>Foil</th><th class="num">Queries</th><th class="num">Beats the target</th><th class="num">Median gap</th></tr></thead><tbody>
      ${s.foil_stats.map((f) => `<tr><td><a href="${qlink(rid, { ...base, flag: "foil_" + f.foil + "_wins" })}">${esc(f.foil)}</a></td><td class="num">${int(f.n)}</td><td class="num">${pct(f.beats_target_frac)}</td><td class="num">${num(f.median_gap, 3)}</td></tr>`).join("")}
      </tbody></table></section>`;
  }

  if (s.weak_slices && s.weak_slices.length) {
    html += `<section class="card"><h2>Weakest slices</h2><p class="explain">Groups of queries by text features and metadata, with R@${k} relative to all queries.</p>
      <table><thead><tr><th>Slice</th><th class="num">Queries</th><th class="num">R@${k}</th><th class="num">Gap</th></tr></thead><tbody>
      ${s.weak_slices.map((w) => `<tr><td><a href="${qlink(rid, { ...base, tag: w.tag })}">${esc(w.tag)}</a></td><td class="num">${int(w.n)}</td><td class="num">${num(w["R@" + k], 1)}</td><td class="num" style="color:${w["gap@" + k] < 0 ? "var(--bad)" : "var(--good)"}">${num(w["gap@" + k], 1)}</td></tr>`).join("")}
      </tbody></table><a class="more" href="${href(["run", rid, "slices"], { k })}">All slices →</a></section>`;
  }
  html += `</div>`;
  main.innerHTML = html;
  const upd = () => go(["run", rid], { k: $("#k").value, tau: $("#tau").value, dup: $("#dup").value });
  ["#k", "#tau", "#dup"].forEach((sel) => $(sel).addEventListener("change", upd));
}
function $(sel, el = document) { return el.querySelector(sel); }

/* ---------- views: query list ---------- */
const SORTS = [
  ["", "dataset order"], ["rank_desc", "worst rank first"], ["rank_asc", "best rank first"],
  ["tie", "closest calls"], ["margin_asc", "lowest margin"], ["interaction_desc", "most interaction"],
  ["interaction_asc", "least interaction"], ["edit_swap", "least moved by swaps"],
  ["edit_replace", "least moved by replacements"], ["edit_shuffle", "least moved by shuffles"],
  ["dup", "wrong top-1 most similar to target"],
];
const FLAG_LABELS = {
  tie: "near-tie", reference_first: "reference ranked first", top1_near_duplicate: "wrong top-1 ≈ target",
  target_near_duplicate: "target has a near-duplicate", shuffle_insensitive: "not moved by shuffling",
  swap_insensitive: "not moved by swapping", replace_insensitive: "not moved by replacing",
  any_foil_wins: "a foil beats the target",
};
const LIST_KEYS = ["k", "outcome", "modality", "tag", "flag", "partition", "review", "q", "sort", "tau", "dup", "vs", "agree"];
function listParams(params) {
  const out = {};
  for (const key of LIST_KEYS) if (params[key]) out[key] = params[key];
  return out;
}

async function viewQueries(rid, params) {
  const f = await api(`/api/run/${enc(rid)}/facets`, { tau: params.tau, dup: params.dup });
  const k = Number(params.k || f.k);
  const offset = Number(params.offset || 0);
  const lp = listParams(params);
  const data = await api(`/api/run/${enc(rid)}/queries`, { ...lp, k, offset, limit: 48 });
  setCrumbs([{ label: "Runs", href: "#/" }, { label: f.group }, { label: f.name, href: href(["run", rid]) }, { label: "Queries" }]);
  const opt = (value, label, cur) => `<option value="${esc(value)}" ${String(cur || "") === String(value) ? "selected" : ""}>${esc(label)}</option>`;
  const sel = (id, label, options, cur) => `<label>${label} <select id="${id}">${options.map(([v, l]) => opt(v, l, cur)).join("")}</select></label>`;
  let html = runHeader({ ...f, model: null, n_queries: null }, "queries");
  html += `<div class="controls">
    ${sel("f-k", "K", f.ks.map((x) => [x, x]), k)}
    ${sel("f-outcome", "outcome", [["", "all"], ["hit1", "target first"], ["hitk", `hit at ${k}`], ["miss", `missed at ${k}`]], params.outcome)}
    ${f.modality ? sel("f-modality", "inputs", [["", "all"], ...Object.entries(f.modality)], params.modality) : ""}
    ${sel("f-tag", "slice", [["", "all"], ...f.tags.map(([t, n]) => [t, `${t} (${n})`])], params.tag)}
    ${sel("f-flag", "flag", [["", "none"], ...Object.entries(f.flags).map(([name, n]) => [name, `${FLAG_LABELS[name] || name.replaceAll("_", " ")} (${n})`])], params.flag)}
    ${f.partitions.length > 1 ? sel("f-partition", "gallery", [["", "all"], ...f.partitions.map((p) => [p, p])], params.partition) : ""}
    ${sel("f-review", "review", [["", "any"], ["any", "reviewed"], ["none", "not reviewed"], ["ok", "ok"], ["unsure", "unsure"], ["bad", "bad"]], params.review)}
    ${sel("f-sort", "sort", SORTS, params.sort)}
    <label><input id="f-q" type="search" placeholder="search text or id" value="${esc(params.q || "")}"></label>
  </div>`;
  if (params.agree) {
    const other = f.siblings.find((s) => s.id === params.vs);
    const what = { a_only: `hit here, missed by ${other ? other.name : "the other run"}`, b_only: `missed here, hit by ${other ? other.name : "the other run"}`,
      both: "hit by both runs", neither: "missed by both runs", all_miss: "missed by every run of this split" }[params.agree] || params.agree;
    html += `<div class="notice info">Showing queries ${esc(what)} (at K = ${k}). <a href="${qlink(rid, { ...lp, agree: "", vs: "" })}">Clear</a></div>`;
  }
  html += `<p class="muted">${int(data.total)} queries${data.total > 48 ? `, showing ${offset + 1} to ${Math.min(offset + 48, data.total)}` : ""}</p>`;
  html += `<div class="cards">${data.items.map((it) => queryCard(rid, it, k, lp)).join("")}</div>`;
  if (data.total > 48) {
    html += `<div class="pager">
      <button class="ghost" ${offset <= 0 ? "disabled" : ""} data-off="${Math.max(0, offset - 48)}">← Previous</button>
      <span class="muted">page ${Math.floor(offset / 48) + 1} of ${Math.ceil(data.total / 48)}</span>
      <button class="ghost" ${offset + 48 >= data.total ? "disabled" : ""} data-off="${offset + 48}">Next →</button></div>`;
  }
  main.innerHTML = html;
  const read = () => {
    const out = { ...lp };
    const v = (id) => { const el = document.getElementById(id); return el ? el.value : ""; };
    out.k = v("f-k"); out.outcome = v("f-outcome"); out.modality = v("f-modality"); out.tag = v("f-tag");
    out.flag = v("f-flag"); out.partition = v("f-partition"); out.review = v("f-review"); out.sort = v("f-sort"); out.q = v("f-q");
    return out;
  };
  main.querySelectorAll(".controls select").forEach((el) => el.addEventListener("change", () => go(["run", rid, "queries"], read())));
  $("#f-q").addEventListener("keydown", (e) => { if (e.key === "Enter") go(["run", rid, "queries"], read()); });
  main.querySelectorAll("[data-off]").forEach((b) => b.addEventListener("click", () => go(["run", rid, "queries"], { ...lp, offset: b.dataset.off })));
}
function queryCard(rid, it, k, lp) {
  const link = href(["run", rid, "q", it.id], lp);
  const rv = it.review ? `<span class="chip ${it.review === "ok" ? "good" : it.review === "bad" ? "bad" : "warn"}">${esc(it.review)}</span>` : "";
  return `<a class="qcard" href="${link}">
    <div class="qrow">${img(rid, it.ref, { title: "reference", zoom: false })}<div class="qtext">${esc(it.text)}</div>${img(rid, it.target, { title: "target", zoom: false })}</div>
    <div class="qmeta">${rankChip(it.rank, k)}${it.margin != null ? `<span>margin ${num(it.margin, 3)}</span>` : ""}<span class="spacer"></span>${rv}<span>${esc(it.id)}</span></div>
    <div class="minis">${it.top.map(([idx, hit], j) => `<span>${img(rid, idx, { cls: hit ? "hit" : "", title: "rank " + (j + 1), zoom: false })}</span>`).join("")}</div>
  </a>`;
}

/* ---------- views: one query ---------- */
async function viewQuery(rid, qid, params) {
  const lp = listParams(params);
  const [d, ids] = await Promise.all([
    api(`/api/run/${enc(rid)}/query`, { qid, k: params.k, dup: params.dup }),
    api(`/api/run/${enc(rid)}/queries`, { ...lp, ids_only: true }).catch(() => null),
  ]);
  const k = d.k;
  const dup = Number(params.dup || 0.95);
  const pos = ids ? ids.ids.indexOf(qid) : -1;
  const prev = pos > 0 ? ids.ids[pos - 1] : null;
  const next = ids && pos >= 0 && pos < ids.ids.length - 1 ? ids.ids[pos + 1] : null;
  setCrumbs([{ label: "Runs", href: "#/" }, { label: d.run.group }, { label: d.run.name, href: href(["run", rid]) }, { label: "Queries", href: qlink(rid, lp) }, { label: qid }]);
  const live = d.live || {};
  const liveNote = live.available ? "" : `<p class="small muted">Live features are off: ${esc(live.reason || "")}</p>`;
  const nav = `<div class="btnrow">
    ${prev ? `<a class="btn ghost" href="${href(["run", rid, "q", prev], lp)}">← Previous</a>` : `<button class="ghost" disabled>← Previous</button>`}
    ${next ? `<a class="btn ghost" href="${href(["run", rid, "q", next], lp)}">Next →</a>` : `<button class="ghost" disabled>Next →</button>`}
    ${ids && pos >= 0 ? `<span class="muted small" style="align-self:center">${pos + 1} of ${int(ids.total)} in this list</span>` : ""}</div>`;
  const modLabel = { needs_both: "needs image and text", text_alone: "text alone suffices", image_alone: "image alone suffices",
    either_alone: "either alone suffices", miss_ablation_hits: "missed; one input alone hits", miss: "missed" }[d.modality];
  const review = d.review;
  let html = `<div class="head"><div><h1>Query ${esc(d.id)}</h1>
    <div class="sub">${esc(d.partition)} · ${rankChip(d.rank, k)} ${d.margin != null ? `· margin ${num(d.margin, 3)}` : ""} ${modLabel ? `· <span class="chip">${esc(modLabel)}</span>` : ""}</div></div>
    <span class="spacer"></span>${nav}</div>`;

  // left column: reference, text, targets
  let left = `<section class="card viewer"><h2>Reference</h2>
    <div id="ref-view">${img(rid, d.reference.idx, { size: "view", title: "reference " + d.reference.id })}</div>
    <div class="btnrow"><button class="ghost small" data-explain="reference" data-method="gradcam" ${live.available ? "" : "disabled"}>Grad-CAM</button>
    <button class="ghost small" data-explain="reference" data-method="occlusion" ${live.available ? "" : "disabled"}>Occlusion</button></div>
    <p class="small muted" id="ref-note">Which parts of the reference raise the score of the best target.</p></section>`;
  left += `<section class="card"><h2>Text</h2><div class="textbox">${esc(d.text)}</div>
    <div class="btnrow"><button class="ghost small" id="words-btn" ${live.available ? "" : "disabled"}>Which words matter?</button></div>
    <div id="words" class="words"></div>
    <div class="chips" style="margin-top:8px">${d.tags.map((t) => `<a class="chip" href="${qlink(rid, { k, tag: t })}">${esc(t)}</a>`).join("")}</div>
    ${Object.keys(d.meta || {}).length ? `<details style="margin-top:8px"><summary class="small muted">metadata</summary><pre class="small">${esc(JSON.stringify(d.meta, null, 1))}</pre></details>` : ""}
  </section>`;
  left += `<section class="card"><h2>Review</h2><div class="review">
    ${["ok", "unsure", "bad"].map((l) => `<button class="ghost small ${review && review.label === l ? "on" : ""}" data-review="${l}">${l}</button>`).join("")}
    <button class="ghost small" data-review="clear">clear</button></div>
    <input id="review-note" type="text" placeholder="note (optional)" value="${esc(review ? review.note : "")}" style="width:100%;margin-top:8px">
    <p class="small muted">Marks are saved in <code>.cirlens/reviews.jsonl</code> next to the runs and shared by every run of this split.</p></section>`;
  left += liveNote;

  // right column
  let right = `<section class="card"><h2>Target${d.targets.length > 1 ? "s" : ""}</h2><div class="strip">
    ${d.targets.map((t) => `<div class="tile hit">${img(rid, t.idx, { title: "target " + t.id })}
      <div class="cap"><span>${t.rank ? "rank " + int(t.rank) : ""}</span><span>${num(t.score, 3)}</span></div>
      <div class="btnrow"><button class="ghost small" data-explain="target" data-method="gradcam" data-idx="${t.idx}" ${live.available ? "" : "disabled"}>Grad-CAM</button>
      <button class="ghost small" data-explain="target" data-method="occlusion" data-idx="${t.idx}" ${live.available ? "" : "disabled"}>Occlusion</button></div></div>`).join("") || `<p class="muted">This query has no target (hidden test split).</p>`}
    </div><div id="target-explain"></div></section>`;
  right += `<section class="card"><h2>Top ${d.top.length}</h2>
    <p class="explain">Green: a target. Orange: a wrong image whose cosine to the target is at least ${num(dup, 2)} (possible duplicate).</p>
    <div class="strip">${d.top.map((t) => {
      const near = !t.is_target && t.sim_to_target != null && t.sim_to_target >= dup;
      return `<div class="tile ${t.is_target ? "hit" : near ? "dup" : ""}">${img(rid, t.idx, { title: `rank ${t.rank} · ${t.id}` })}<span class="badge">${t.rank}</span>
        <div class="cap"><span>${num(t.score, 3)}</span>${t.sim_to_target != null && !t.is_target ? `<span title="image cosine to the target">≈ ${num(t.sim_to_target, 2)}</span>` : ""}</div></div>`;
    }).join("")}</div></section>`;

  if (d.probes.length) {
    right += `<section class="card"><h2>Probes</h2><p class="explain">The same query with one input removed or the text edited. Green means the target moved up; red means it moved down.</p>
      <div class="table-wrap"><table><thead><tr><th>Variant</th><th>Text</th><th class="num">Target rank</th><th class="num">Score</th></tr></thead><tbody>
      <tr><td><b>original</b></td><td>${esc(d.text)}</td><td class="num">${int(d.rank)}</td><td class="num">${num(d.score, 3)}</td></tr>
      ${d.probes.map((p) => {
        const delta = d.rank > 0 ? p.rank - d.rank : 0;
        const cls = delta < 0 ? "up" : delta > 0 ? "down" : "";
        let text = p.probe === "drop_text" ? `<span class="muted">(empty text)</span>` : esc(p.text);
        if (p.words) for (const w of p.words) text = text.replace(new RegExp(`\\b${w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "gi"), (m) => `<b>${m}</b>`);
        return `<tr><td>${esc(p.label)}${p.probe === "blank_image" ? ` <span class="muted small">(gray image)</span>` : ""}</td><td class="diff">${text}</td>
          <td class="num nowrap">${int(p.rank)} <span class="rankdelta ${cls}">${delta ? (delta > 0 ? "+" : "") + int(delta) : "="}</span></td><td class="num">${num(p.score, 3)}</td></tr>`;
      }).join("")}</tbody></table></div></section>`;
  }

  let extra = "";
  if (d.additivity) {
    const a = d.additivity;
    extra += `<div><h3>2×2 crossing</h3><p class="small">Paired with query <a href="${href(["run", rid, "q", a.partner], lp)}">${esc(a.partner)}</a>:
      interaction ${pct(a.share_int, 2)}, text ${pct(a.share_text, 1)}, reference ${pct(a.share_ref, 1)} of the spread.</p>
      <div class="qrow">${img(rid, a.partner_ref, { title: "partner reference" })}<div class="qtext small">${esc(a.partner_text)}</div><span></span></div></div>`;
  }
  if (d.neighbors) {
    const nb = d.neighbors;
    extra += `<div><h3>Target's nearest gallery image</h3><div class="qrow">${img(rid, nb.idx, { title: nb.id })}
      <div class="small">cosine ${num(nb.sim, 3)} ${nb.sim >= dup ? `<span class="chip warn">near-duplicate</span>` : ""}
      ${nb.top1_sim != null ? `<br>wrong top-1 vs target: ${num(nb.top1_sim, 3)}` : ""}</div><span></span></div></div>`;
  }
  const refRank = d.reference_rank > 0 ? `The reference itself would rank ${int(d.reference_rank)}${d.exclude_reference ? " (the protocol removes it)" : ""}.` : "";
  const subset = d.subset_rank > 0 ? ` Within its image set the target ranks ${int(d.subset_rank)}.` : "";
  if (refRank || subset) extra += `<div><h3>Reference and image set</h3><p class="small">${refRank}${subset}</p></div>`;
  if (d.foils.length) {
    extra += `<div><h3>Foils</h3><div class="strip">${d.foils.map((fo) => `<div class="tile ${fo.beats_target ? "dup" : ""}">${img(rid, fo.idx, { title: fo.name })}
      <div class="cap"><span>${esc(fo.name)}</span><span>${num(fo.score, 3)}</span></div></div>`).join("")}</div>
      <p class="small muted">Target score ${num(d.score, 3)}. Orange foils score higher than the target.</p></div>`;
  }
  if (d.other_runs.length > 1) {
    extra += `<div><h3>This query in other runs</h3><table><tbody>${d.other_runs.map((o) =>
      `<tr><td>${o.self ? `<b>${esc(o.name)}</b>` : `<a href="${href(["run", o.id, "q", d.id])}">${esc(o.name)}</a>`}</td><td class="num">${rankChip(o.rank, k)}</td></tr>`).join("")}</tbody></table></div>`;
  }
  if (extra) right += `<section class="card"><h2>Structure</h2>${extra}</section>`;

  right += `<section class="card"><h2>Try another text</h2>
    <p class="explain">Edit the text and rank the gallery again with the same reference image.</p>
    <textarea id="whatif-text" rows="2">${esc(d.text)}</textarea>
    <div class="btnrow"><button id="whatif-btn" ${live.available ? "" : "disabled"}>Rank</button><span id="whatif-status" class="small muted" style="align-self:center"></span></div>
    <div id="whatif-out" style="margin-top:10px"></div></section>`;

  html += `<div class="inspect"><div class="col">${left}</div><div class="col">${right}</div></div>`;
  main.innerHTML = html;

  // interactions
  main.querySelectorAll("[data-review]").forEach((b) => b.addEventListener("click", async () => {
    try {
      await post(`/api/run/${enc(rid)}/review`, { qid: d.id, label: b.dataset.review, note: $("#review-note").value });
      main.querySelectorAll("[data-review]").forEach((x) => x.classList.toggle("on", x === b && b.dataset.review !== "clear"));
    } catch (err) { alert(err.message); }
  }));
  main.querySelectorAll("[data-explain]").forEach((b) => b.addEventListener("click", async () => {
    const side = b.dataset.explain;
    const box = side === "reference" ? $("#ref-view") : $("#target-explain");
    const note = side === "reference" ? $("#ref-note") : null;
    const old = b.innerHTML;
    b.disabled = true;
    b.innerHTML = `<span class="spin"></span>`;
    try {
      const r = await post(`/api/run/${enc(rid)}/explain`, { qid: d.id, side, method: b.dataset.method, image_idx: b.dataset.idx ? Number(b.dataset.idx) : null });
      const label = r.method === "gradcam" ? "Grad-CAM" : "Occlusion";
      const view = `<div class="pair"><div><img src="${r.view}" alt="model input"><div class="small muted">model input</div></div>
        <div><img src="${r.overlay}" alt="${label}"><div class="small muted">${label}${r.note ? " · " + esc(r.note) : ""}</div></div></div>`;
      if (side === "reference") {
        box.innerHTML = view;
        note.innerHTML = `${label} of the score between this query and the best target (score ${num(r.score, 3)}). Bright areas raise the score. <a href="#" id="ref-reset">Show the image again</a>`;
        $("#ref-reset").addEventListener("click", (e) => { e.preventDefault(); box.innerHTML = img(rid, d.reference.idx, { size: "view", title: "reference" }); note.textContent = ""; });
      } else {
        box.innerHTML = `<h3>${label} on the target</h3>${view}<p class="small muted">Bright areas of the target raise its score for this query (score ${num(r.score, 3)}).</p>`;
      }
    } catch (err) { alert(err.message); }
    b.disabled = false;
    b.innerHTML = old;
  }));
  const wb = $("#words-btn");
  if (wb) wb.addEventListener("click", async () => {
    wb.disabled = true;
    wb.innerHTML = `<span class="spin"></span> computing`;
    try {
      const r = await post(`/api/run/${enc(rid)}/words`, { qid: d.id });
      const max = Math.max(1e-6, ...r.words.map((w) => Math.abs(w.delta)));
      $("#words").innerHTML = r.words.map((w) => {
        const a = Math.min(1, Math.abs(w.delta) / max);
        const color = w.delta >= 0 ? `rgba(31,157,99,${0.12 + 0.6 * a})` : `rgba(209,67,67,${0.12 + 0.6 * a})`;
        return `<span style="background:${color}" title="removing it changes the score by ${num(-w.delta, 4)}">${esc(w.word)}</span>`;
      }).join("") + `<p class="small muted" style="flex-basis:100%">Green words raise the target's score; removing a red word would raise it.</p>`;
      wb.innerHTML = "Which words matter?";
    } catch (err) { alert(err.message); wb.innerHTML = "Which words matter?"; }
    wb.disabled = false;
  });
  const btn = $("#whatif-btn");
  if (btn) btn.addEventListener("click", async () => {
    btn.disabled = true;
    $("#whatif-status").innerHTML = `<span class="spin"></span> loading the model can take a moment the first time`;
    try {
      const r = await post(`/api/run/${enc(rid)}/whatif`, { qid: d.id, text: $("#whatif-text").value, k: 20 });
      const t = r.target;
      const targets = new Set(d.targets.map((x) => x.idx));
      $("#whatif-status").innerHTML = t ? `target rank ${int(t.rank)} (was ${int(d.rank)})` : "";
      $("#whatif-out").innerHTML = `<div class="strip">${r.top.map((x, j) => `<div class="tile ${targets.has(x.idx) ? "hit" : ""}">${img(rid, x.idx, { title: "rank " + (j + 1) })}<span class="badge">${j + 1}</span><div class="cap"><span>${num(x.score, 3)}</span></div></div>`).join("")}</div>`;
    } catch (err) { $("#whatif-status").textContent = err.message; }
    btn.disabled = false;
  });
  document.onkeydown = (e) => {
    if (e.target.matches("input, textarea, select") || !modal.hidden) return;
    if (e.key === "ArrowLeft" && prev) go(["run", rid, "q", prev], lp);
    if (e.key === "ArrowRight" && next) go(["run", rid, "q", next], lp);
  };
}

/* ---------- views: slices ---------- */
async function viewSlices(rid, params) {
  const [f, s] = await Promise.all([api(`/api/run/${enc(rid)}/facets`), api(`/api/run/${enc(rid)}/slices`, { min_n: params.min_n || 10 })]);
  const k = Number(params.k || f.k);
  const sortKey = params.sort || `gap@${k}`;
  const desc = params.dir === "desc";
  setCrumbs([{ label: "Runs", href: "#/" }, { label: f.group }, { label: f.name, href: href(["run", rid]) }, { label: "Slices" }]);
  const rows = [...s.rows].sort((a, b) => {
    const x = a[sortKey], y = b[sortKey];
    if (typeof x === "string") return desc ? y.localeCompare(x) : x.localeCompare(y);
    return desc ? (y ?? -1e9) - (x ?? -1e9) : (x ?? 1e9) - (y ?? 1e9);
  });
  const cols = [["tag", "Slice"], ["n", "Queries"], ...s.ks.map((x) => [`R@${x}`, `R@${x}`]), [`gap@${k}`, `Gap at ${k}`], ["median_rank", "Median rank"]];
  let html = runHeader({ ...f, model: null }, "slices");
  html += `<div class="controls"><label>K for the gap <select id="s-k">${s.ks.map((x) => `<option ${x === k ? "selected" : ""}>${x}</option>`).join("")}</select></label>
    <label>at least <input id="s-min" type="number" min="1" value="${esc(params.min_n || 10)}"> queries</label></div>
    <p class="explain muted">Slices come from words in the text (<code>text:…</code>) and from dataset metadata. A query can be in several slices. Click a slice to browse its queries.</p>
    <section class="card"><div class="table-wrap"><table><thead><tr>${cols.map(([key, label]) =>
      `<th class="sortable ${key === "tag" ? "" : "num"}" data-sort="${key}">${label}${key === sortKey ? (desc ? " ↓" : " ↑") : ""}</th>`).join("")}</tr></thead><tbody>
    <tr><td><b>all queries</b></td><td class="num">${int(s.n)}</td>${s.ks.map((x) => `<td class="num"><b>${num(s.overall["R@" + x], 1)}</b></td>`).join("")}<td></td><td></td></tr>
    ${rows.map((r) => `<tr><td><a href="${qlink(rid, { k, tag: r.tag })}">${esc(r.tag)}</a>${s.descriptions[r.tag] ? ` <span class="small muted">${esc(s.descriptions[r.tag])}</span>` : ""}</td>
      <td class="num">${int(r.n)}</td>${s.ks.map((x) => `<td class="num">${num(r["R@" + x], 1)}</td>`).join("")}
      <td class="num" style="color:${(r["gap@" + k] ?? 0) < 0 ? "var(--bad)" : "var(--good)"}">${num(r["gap@" + k], 1)}</td><td class="num">${num(r.median_rank, 0)}</td></tr>`).join("")}
    </tbody></table></div></section>`;
  main.innerHTML = html;
  main.querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    const key = th.dataset.sort;
    go(["run", rid, "slices"], { ...params, sort: key, dir: key === sortKey && !desc ? "desc" : "asc" });
  }));
  $("#s-k").addEventListener("change", () => go(["run", rid, "slices"], { ...params, k: $("#s-k").value, sort: "" }));
  $("#s-min").addEventListener("change", () => go(["run", rid, "slices"], { ...params, min_n: $("#s-min").value }));
}

/* ---------- views: compare ---------- */
async function viewCompare(a, b, params) {
  const c = await api(`/api/compare`, { a, b, k: params.k });
  const k = c.k;
  setCrumbs([{ label: "Runs", href: "#/" }, { label: "Compare" }]);
  const A = c.a, B = c.b, ag = c.agreement;
  const keys = Object.keys(A.metrics.macro || {});
  // better: 1 if higher is better, -1 if lower is better, 0 if neither (no color)
  const row = (label, va, vb, fmt = (x) => num(x, 2), better = 1) => {
    const d = va != null && vb != null ? vb - va : null;
    const color = d == null || better === 0 || d === 0 ? "inherit" : d * better > 0 ? "var(--good)" : "var(--bad)";
    return `<tr><td>${label}</td><td class="num">${fmt(va)}</td><td class="num">${fmt(vb)}</td>
      <td class="num" style="color:${color}">${d != null ? (d >= 0 ? "+" : "") + fmt(d) : "–"}</td></tr>`;
  };
  let html = `<div class="head"><div><h1>${esc(A.name)} <span class="muted">vs</span> ${esc(B.name)}</h1><div class="sub">${int(ag.n)} shared queries</div></div>
    <span class="spacer"></span><button class="ghost" id="swap-ab">Swap A and B</button></div>
    <div class="controls"><label>K <select id="c-k">${c.ks.map((x) => `<option ${x === k ? "selected" : ""}>${x}</option>`).join("")}</select></label></div><div class="grid">`;
  html += `<section class="card"><h2>Metrics</h2><table><thead><tr><th></th><th class="num">A</th><th class="num">B</th><th class="num">B − A</th></tr></thead><tbody>
    ${keys.map((key) => row(key, A.metrics.macro[key], B.metrics.macro?.[key])).join("")}</tbody></table>
    <p class="small muted">A = <a href="${href(["run", A.id])}">${esc(A.name)}</a>, B = <a href="${href(["run", B.id])}">${esc(B.name)}</a></p></section>`;
  html += `<section class="card"><h2>Who hits what (at K = ${k})</h2>
    <table><thead><tr><th></th><th class="num">B hits</th><th class="num">B misses</th></tr></thead><tbody>
    <tr><td>A hits</td><td class="num"><a href="${qlink(A.id, { k, vs: B.id, agree: "both" })}">${int(ag.both)}</a></td><td class="num"><a href="${qlink(A.id, { k, vs: B.id, agree: "a_only" })}">${int(ag.a_only)}</a></td></tr>
    <tr><td>A misses</td><td class="num"><a href="${qlink(B.id, { k, vs: A.id, agree: "a_only" })}">${int(ag.b_only)}</a></td><td class="num"><a href="${qlink(A.id, { k, vs: B.id, agree: "neither" })}">${int(ag.neither)}</a></td></tr>
    </tbody></table>
    <p class="small muted">Cohen's κ = ${num(ag.kappa, 3)}. ${c.n_runs_in_group > 2 ? `<a href="${qlink(A.id, { k, agree: "all_miss" })}">${int(c.all_miss)} queries</a> are missed by all ${c.n_runs_in_group} runs of this split.` : `<a href="${qlink(A.id, { k, agree: "all_miss" })}">${int(c.all_miss)} queries</a> are missed by both.`} Queries that every model misses are worth checking for annotation errors.</p></section>`;
  if (A.modality && B.modality) {
    const labels = A.modality.labels;
    html += `<section class="card"><h2>Image or text?</h2><table><thead><tr><th></th><th class="num">A</th><th class="num">B</th><th class="num">B − A</th></tr></thead><tbody>
      ${Object.keys(labels).map((key) => row(esc(labels[key]), A.modality.counts[key] / A.modality.n, B.modality.counts[key] / B.modality.n, (x) => pct(x), 0)).join("")}
      ${row("R@" + k + ", text alone", A.modality.text_alone_recall, B.modality.text_alone_recall, (x) => num(x, 1), 0)}
      ${row("R@" + k + ", image alone", A.modality.image_alone_recall, B.modality.image_alone_recall, (x) => num(x, 1), 0)}</tbody></table></section>`;
  }
  if (A.edits.length && B.edits.length) {
    html += `<section class="card"><h2>Does it read the text?</h2><p class="explain">Share of hits that stay hits after each edit. Lower means the model notices the edit.</p>
      <table><thead><tr><th></th><th class="num">A</th><th class="num">B</th><th class="num">B − A</th></tr></thead><tbody>
      ${A.edits.map((e) => { const eb = B.edits.find((x) => x.probe === e.probe); return row(esc(e.label), e.kept_frac, eb?.kept_frac, (x) => pct(x), -1); }).join("")}
      ${A.additivity && B.additivity ? row("interaction share", A.additivity.interaction_mean, B.additivity.interaction_mean, (x) => pct(x, 2), 0) : ""}</tbody></table></section>`;
  }
  html += `<section class="card wide"><h2>Slices that change the most</h2><div class="table-wrap"><table><thead><tr><th>Slice</th><th class="num">Queries</th><th class="num">A R@${k}</th><th class="num">B R@${k}</th><th class="num">B − A</th></tr></thead><tbody>
    ${c.slices.map((r) => `<tr><td><a href="${qlink(A.id, { k, tag: r.tag })}">${esc(r.tag)}</a></td><td class="num">${int(r.n)}</td><td class="num">${num(r.a, 1)}</td><td class="num">${num(r.b, 1)}</td>
      <td class="num" style="color:${(r.delta ?? 0) < 0 ? "var(--bad)" : "var(--good)"}">${r.delta == null ? "–" : (r.delta >= 0 ? "+" : "") + num(r.delta, 1)}</td></tr>`).join("")}
    </tbody></table></div></section></div>`;
  main.innerHTML = html;
  $("#c-k").addEventListener("change", () => go(["compare", a, b], { k: $("#c-k").value }));
  $("#swap-ab").addEventListener("click", () => go(["compare", b, a], { k }));
}

route();
