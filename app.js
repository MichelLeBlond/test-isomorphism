"use strict";
// Static viewer for data/results.json (built by scripts/analyze.py). No dependencies.

const SVGNS = "http://www.w3.org/2000/svg";
const PX = 100; // room SVG units per metre
const RAMP_LIGHT = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"];
const RAMP_DARK = ["#1f2a38", "#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#cde2fb"];
const COLUMNS = ["scan", "english", "klingon"];
const TYPE_LABEL = { lamp: "Lamp", plant: "Plant", chair: "Chair" };

let R, N, state = { idx: 0, script: "klingon" };
const DIST = {}; // space id -> Uint8Array of the packed upper triangle
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, text) => {
  const e = tag.startsWith("svg:") ? document.createElementNS(SVGNS, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};
const dark = () => matchMedia("(prefers-color-scheme: dark)").matches;

// ---------------------------------------------------------------- data helpers
function decode(p) { return Uint8Array.from(atob(p.b64), (c) => c.charCodeAt(0)); }
function dist(sid, i, j) {
  if (i === j) return 0;
  if (i > j) [i, j] = [j, i];
  const p = sid === "truth" ? R.truth : space(sid).dist;
  const k = i * N - (i * (i + 1)) / 2 + (j - i - 1);
  return p.min + (DIST[sid][k] / 255) * (p.max - p.min);
}
const space = (id) => R.spaces.find((s) => s.id === id);
const persp = (p) => (p === "klingon" ? state.script : p);
const modelName = (id) => R.models.find((m) => m.id === id).name;
const label = (sid) => (sid === "truth" ? "Room (true difference)" : `${modelName(space(sid).model)} · ${R.perspective_label[space(sid).perspective]}`);
const structural = (a, b) => R.structural[`${a}|${b}`] || R.structural[`${b}|${a}`];
const isChance = (s) => s.rho >= s.null_lo && s.rho <= s.null_hi;
const cur = () => R.scenes[state.idx];
const SHORT = { raw: "No model", "gemma4-31b": "Gemma", "gemma4-31b-prompted": "Gemma · layout", "qwen3.8-27b": "Qwen",
                "qwen3.8-27b-prompted": "Qwen · layout" };
const shortName = (id) => SHORT[id] || modelName(id);
const plainP = (p) => R.perspective_label[p].replace(/ \((romanized|pIqaD script)\)/g, "");
const pct = (x) => `${(x * 100).toFixed(0)}%`;
function table(cls, head, rows) { // rows: arrays of cells; a cell is text or {text, cls, title}
  const t = el("table", { class: cls }), h = el("tr");
  head.forEach((x) => h.append(el("th", {}, x)));
  const thead = el("thead"); thead.append(h); t.append(thead);
  const tb = el("tbody");
  for (const r of rows) {
    const tr = el("tr", r.cls ? { class: r.cls } : {});
    for (const c of r.cells) {
      const o = typeof c === "object" && c !== null ? c : { text: c };
      const td = el("td", o.cls ? { class: o.cls } : {}, o.text ?? "");
      if (o.title) td.title = o.title;
      tr.append(td);
    }
    tb.append(tr);
  }
  t.append(tb);
  const sc = el("div", { class: "scroll" }); sc.append(t);
  return sc;
}
const key = (s) => `${s.table}|${s.type}|${s.x}|${s.y}`;
let INDEX;
function describe(i) {
  const s = R.scenes[i];
  const face = s.facing ? `, facing ${s.facing}` : "";
  return `${TYPE_LABEL[s.type]} at ${s.x.toFixed(1)} m E, ${s.y.toFixed(1)} m S${face}; table: ${s.table}`;
}

function rampColor(t) { // t in [0,1], 1 = closest
  const r = dark() ? RAMP_DARK : RAMP_LIGHT, x = Math.max(0, Math.min(1, t)) * (r.length - 1);
  const a = Math.floor(x), b = Math.min(r.length - 1, a + 1), f = x - a;
  const h = (c) => [1, 3, 5].map((o) => parseInt(c.slice(o, o + 2), 16));
  const [ca, cb] = [h(r[a]), h(r[b])];
  return `rgb(${ca.map((v, k) => Math.round(v + (cb[k] - v) * f)).join(",")})`;
}

// ---------------------------------------------------------------- tooltip
const tip = () => $("#tip");
function showTip(ev, html) { const t = tip(); t.innerHTML = html; t.hidden = false; moveTip(ev); }
function moveTip(ev) {
  const t = tip(), pad = 14;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + t.offsetWidth > innerWidth) x = ev.clientX - t.offsetWidth - pad;
  if (y + t.offsetHeight > innerHeight) y = ev.clientY - t.offsetHeight - pad;
  t.style.left = x + "px"; t.style.top = y + "px";
}
const hideTip = () => { tip().hidden = true; };

// ---------------------------------------------------------------- scene selection
function findScene(table, type, x, y) {
  // nearest valid spot for this table and object kind
  let best = null, bd = Infinity;
  R.scenes.forEach((s, i) => {
    if (s.table !== table || s.type !== type) return;
    const d = Math.hypot(s.x - x, s.y - y);
    if (d < bd) { bd = d; best = i; }
  });
  return best;
}

// ---------------------------------------------------------------- room
let tableEl, objG;
function buildRoom() {
  const svg = $("#room"), room = R.room, S = room.size;
  const rect = (r, cls) => el("svg:rect", { class: cls, x: r[0] * PX, y: r[1] * PX, width: (r[2] - r[0]) * PX, height: (r[3] - r[1]) * PX, rx: 6 });
  svg.append(el("svg:rect", { class: "floor", x: 0, y: 0, width: S * PX, height: S * PX }));
  for (const g of room.grid) for (const h of room.grid) svg.append(el("svg:circle", { class: "snap", cx: g * PX, cy: h * PX, r: 4 }));
  const wall = (x1, y1, x2, y2) => svg.append(el("svg:line", { class: "wallseg", x1: x1 * PX, y1: y1 * PX, x2: x2 * PX, y2: y2 * PX }));
  wall(0, 0, S, 0); wall(0, 0, 0, S); wall(0, S, room.door[0], S); wall(room.door[1], S, S, S);
  wall(S, 0, S, room.window[0]); wall(S, room.window[1], S, S);
  svg.append(el("svg:line", { class: "window", x1: S * PX, y1: room.window[0] * PX, x2: S * PX, y2: room.window[1] * PX }));
  const dr = (room.door[1] - room.door[0]) * PX;
  svg.append(el("svg:path", { class: "doorswing", d: `M${room.door[0] * PX},${S * PX - dr} A${dr},${dr} 0 0 1 ${room.door[1] * PX},${S * PX}` }));
  svg.append(rect(room.bed, "bed"));
  const b = room.bed;
  svg.append(el("svg:rect", { class: "pillow", x: (b[0] + 0.15) * PX, y: (b[1] + 0.12) * PX, width: 80, height: 36, rx: 6 }));
  svg.append(el("svg:rect", { class: "pillow", x: (b[0] + 1.05) * PX, y: (b[1] + 0.12) * PX, width: 80, height: 36, rx: 6 }));
  const c = (t, x, y) => svg.append(el("svg:text", { class: "compass", x, y, "text-anchor": "middle", "dominant-baseline": "middle" }, t));
  c("N", 300, -22); c("S", 300, 622); c("W", -22, 300); c("E", 622, 300);
  tableEl = el("svg:rect", { class: "table", rx: 6, tabindex: 0, "aria-label": "Table. Drag to move." });
  objG = el("svg:g", { class: "obj", tabindex: 0, "aria-label": "Small object. Drag to move." });
  svg.append(tableEl, objG);

  const toRoom = (ev) => {
    const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
    const p = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [p.x / PX, p.y / PX];
  };
  let drag = null;
  svg.addEventListener("pointerdown", (ev) => {
    const [x, y] = toRoom(ev), t = room.tables[cur().table];
    drag = x >= t[0] && x <= t[2] && y >= t[1] && y <= t[3] ? "table" : "obj";
    svg.setPointerCapture(ev.pointerId); move(x, y);
  });
  svg.addEventListener("pointermove", (ev) => { if (drag) move(...toRoom(ev)); });
  svg.addEventListener("pointerup", () => { drag = null; });
  function move(x, y) {
    const s = cur();
    if (drag === "table") {
      let best = s.table, bd = Infinity;
      for (const [name, r] of Object.entries(room.tables)) {
        const d = Math.hypot((r[0] + r[2]) / 2 - x, (r[1] + r[3]) / 2 - y);
        if (d < bd) { bd = d; best = name; }
      }
      if (best !== s.table) select(findScene(best, s.type, s.x, s.y));
    } else select(findScene(s.table, s.type, x, y));
  }
}
function drawRoom() {
  const s = cur(), t = R.room.tables[s.table];
  Object.entries({ x: t[0] * PX, y: t[1] * PX, width: (t[2] - t[0]) * PX, height: (t[3] - t[1]) * PX }).forEach(([k, v]) => tableEl.setAttribute(k, v));
  objG.innerHTML = "";
  objG.setAttribute("transform", `translate(${s.x * PX},${s.y * PX})`);
  if (s.type === "lamp") {
    objG.append(el("svg:circle", { class: "glow", r: 46 }), el("svg:circle", { class: "lampshade", r: 28 }), el("svg:circle", { class: "lampstem", r: 5 }));
  } else if (s.type === "plant") {
    for (let k = 0; k < 7; k++) {
      const a = (k * 2 * Math.PI) / 7;
      objG.append(el("svg:circle", { class: "leaf", cx: Math.cos(a) * 25, cy: Math.sin(a) * 25, r: 12 }));
    }
    objG.append(el("svg:circle", { class: "pot", r: 14 }));
  } else {
    const rot = { north: 0, east: 90, south: 180, west: 270 }[s.facing];
    const g = el("svg:g", { transform: `rotate(${rot})` });
    g.append(el("svg:rect", { class: "seat", x: -25, y: -25, width: 50, height: 50, rx: 5 }), el("svg:rect", { class: "back", x: -25, y: 19, width: 50, height: 10 }));
    objG.append(g);
  }
  document.querySelectorAll("#types button").forEach((b) => b.classList.toggle("on", b.dataset.type === s.type));
}

// ---------------------------------------------------------------- inputs
function drawInputs() {
  const i = state.idx;
  $("#scan-img").src = `data/scans/${String(i).padStart(3, "0")}.png`;
  $("#en-text").textContent = R.texts.english[i];
  $("#kl-text").textContent = R.texts[state.script][i];
  $("#kl-note").textContent = state.script === "klingon"
    ? "Klingon in Latin letters. Grammar is a best effort and unverified."
    : "Klingon script, encoded in Unicode's private-use area. Without a pIqaD font your browser shows boxes. Text models face a similar gap: these characters were rare or absent in their training data.";
}

// ---------------------------------------------------------------- maps
const mapEls = {}; // space id -> {cells, sel, caption, wrap}
function buildMaps() {
  const box = $("#maps"); box.innerHTML = "";
  for (const k in mapEls) delete mapEls[k];
  box.append(el("div"));
  for (const c of COLUMNS) box.append(el("div", { class: "map-colhead" }, R.perspective_label[persp(c)].replace(" (romanized)", "")));
  const rows = [{ id: "truth", name: "The room itself", trained: "How different the arrangements really are: what perfect agreement looks like." }, ...R.models];
  for (const m of rows) {
    const head = el("div", { class: "map-rowhead" });
    head.append(el("b", {}, m.name), el("span", {}, m.trained));
    box.append(head);
    COLUMNS.forEach((c, ci) => {
      const sid = m.id === "truth" ? (ci === 0 ? "truth" : null) : `${m.id}/${persp(c)}`;
      box.append(sid ? buildMap(sid) : el("div"));
    });
  }
}
function buildMap(sid) {
  const wrap = el("div", { class: "map", "data-space": sid });
  const svg = el("svg:svg", { viewBox: "0 0 5 5", role: "img", "aria-label": label(sid) });
  const cells = [];
  R.room.grid.forEach((y, r) => R.room.grid.forEach((x, c) => {
    const rect = el("svg:rect", { class: "cell", x: c, y: r, width: 1, height: 1 });
    rect.addEventListener("pointerenter", (ev) => cellTip(ev, sid, rect.__scene));
    rect.addEventListener("pointermove", moveTip);
    rect.addEventListener("pointerleave", hideTip);
    svg.append(rect); cells.push({ rect, x, y });
  }));
  const sel = el("svg:rect", { class: "sel", width: 0.8, height: 0.8 });
  svg.append(sel);
  const caption = el("div");
  wrap.append(svg, caption);
  mapEls[sid] = { cells, sel, caption, wrap };
  return wrap;
}
function drawMaps() {
  const s = cur(), i = state.idx;
  for (const [sid, m] of Object.entries(mapEls)) {
    // the slice shown: same table place and same kind of object, every spot
    const slice = m.cells.map((c) => ({ ...c, j: INDEX.get(`${s.table}|${s.type}|${c.x}|${c.y}`) }));
    const vals = slice.filter((c) => c.j !== undefined && c.j !== i).map((c) => dist(sid, i, c.j));
    const lo = Math.min(...vals), hi = Math.max(...vals);
    for (const c of slice) {
      c.rect.__scene = c.j;
      if (c.j === undefined) { c.rect.setAttribute("fill", "none"); c.rect.setAttribute("class", "cell blocked"); continue; }
      c.rect.setAttribute("class", "cell");
      const v = dist(sid, i, c.j);
      c.rect.setAttribute("fill", c.j === i ? rampColor(1) : rampColor(hi === lo ? 0.5 : 1 - (v - lo) / (hi - lo)));
    }
    m.sel.setAttribute("x", R.room.grid.indexOf(s.x) + 0.1); m.sel.setAttribute("y", R.room.grid.indexOf(s.y) + 0.1);
    if (sid === "truth") { m.caption.textContent = ""; continue; }
    // scores for this arrangement: does this perspective order all other arrangements (near to far) the way the room does,
    // and, for a description, the way the same model's scan does?
    const row = rowFrom(sid, i), parts = [`vs room ${spearman(row, rowFrom("truth", i)).toFixed(2)}`];
    const sp = space(sid);
    if (sp.perspective !== "scan") parts.push(`vs scan ${spearman(row, rowFrom(`${sp.model}/scan`, i)).toFixed(2)}`);
    m.caption.textContent = parts.join(" · ");
  }
  $("#map-chance").textContent = `${(1.96 / Math.sqrt(N - 2)).toFixed(2)}`;
}
function rowFrom(sid, i) { return R.scenes.map((_, k) => k).filter((k) => k !== i).map((k) => dist(sid, i, k)); }
function ranks(v) {
  const idx = v.map((x, k) => [x, k]).sort((a, b) => a[0] - b[0]), r = new Array(v.length);
  for (let a = 0; a < idx.length;) {
    let b = a; while (b + 1 < idx.length && idx[b + 1][0] === idx[a][0]) b++;
    for (let k = a; k <= b; k++) r[idx[k][1]] = (a + b) / 2;
    a = b + 1;
  }
  return r;
}
function spearman(a, b) {
  const ra = ranks(a), rb = ranks(b), n = a.length;
  const ma = ra.reduce((x, y) => x + y) / n, mb = rb.reduce((x, y) => x + y) / n;
  let sab = 0, saa = 0, sbb = 0;
  for (let k = 0; k < n; k++) { const x = ra[k] - ma, y = rb[k] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return saa && sbb ? sab / Math.sqrt(saa * sbb) : 0;
}
function cellTip(ev, sid, j) {
  if (j === undefined) return showTip(ev, "Covered by furniture or the doorway: no scene here.");
  const i = state.idx;
  const all = R.scenes.map((_, k) => dist(sid, i, k));
  const rank = all.filter((v, k) => k !== i && v < all[j]).length + 1;
  showTip(ev, j === i ? `<b>${label(sid)}</b><br>Current arrangement`
    : `<b>${label(sid)}</b><br>${describe(j)}<br>#${rank} closest of ${N - 1} arrangements to the current one`);
}

// ---------------------------------------------------------------- structural table
function visibleSpaces() {
  return R.spaces.filter((s) => s.perspective !== (state.script === "klingon" ? "klingon_piqad" : "klingon")).map((s) => s.id);
}
function rhoColor(s) {
  if (isChance(s)) return null;
  if (s.rho < 0) return { bg: dark() ? "#7a2a1e" : "#f4c7bd", fg: "inherit" };
  const t = Math.min(1, s.rho);
  return { bg: rampColor(t), fg: (dark() ? t < 0.55 : t > 0.45) ? "#fff" : "#0b0b0b" };
}
const halfChance = (s) => Math.max(Math.abs(s.null_lo), Math.abs(s.null_hi));
function rhoCell(s, onEnter, showChance = false) {
  const col = rhoColor(s);
  const td = el("td", { class: "rho" + (col ? "" : " chance") }, s.rho.toFixed(2));
  if (showChance) td.append(el("span", { class: "chance-note" }, `chance ±${halfChance(s).toFixed(2)}`));
  if (col) { td.style.background = col.bg; td.style.color = col.fg; }
  td.addEventListener("pointerenter", (ev) => { onEnter?.(); showTip(ev, td.__tip); });
  td.addEventListener("pointermove", moveTip);
  td.addEventListener("pointerleave", () => { hideTip(); document.querySelectorAll(".map.hl").forEach((m) => m.classList.remove("hl")); });
  td.__tip = `ρ = ${s.rho.toFixed(3)} over ${s.pairs.toLocaleString()} pairs<br>chance range ${s.null_lo.toFixed(3)} to ${s.null_hi.toFixed(3)}<br>` +
    (isChance(s) ? "inside the chance range: no detectable shared structure" : `outside the chance range (p ≈ ${s.p})`);
  return td;
}
function drawStructural() {
  const ids = ["truth", ...visibleSpaces()];
  const t = el("table"), head = el("tr");
  head.append(el("th"));
  ids.slice(0, -1).forEach((id) => { const th = el("th", { class: "rot" }); th.append(el("div", {}, label(id))); head.append(th); });
  t.append(head);
  ids.forEach((a, r) => {
    if (r === 0) return;
    const tr = el("tr"); tr.append(el("th", {}, label(a)));
    ids.forEach((b, c) => {
      if (c >= r) return;
      const td = rhoCell(structural(a, b), () => [a, b].forEach((id) => mapEls[id]?.wrap.classList.add("hl")));
      td.__tip = `<b>${label(a)}</b><br>vs <b>${label(b)}</b><br>` + td.__tip;
      tr.append(td);
    });
    t.append(tr);
  });
  const box = $("#struct"); box.innerHTML = ""; const sc = el("div", { class: "scroll" }); sc.append(t); box.append(sc);
  $("#struct-chance").textContent = `±${Math.max(...Object.values(R.structural).map(halfChance)).toFixed(2)}`;
}

// ---------------------------------------------------------------- what vs where
function drawSplit() {
  const hidden = state.script === "klingon" ? "klingon_piqad" : "klingon";
  const t = el("table", { class: "split" }), h = el("tr");
  ["Model", "Comparison", "All pairs", "Where only", "What only"].forEach((x) => h.append(el("th", {}, x)));
  const thead = el("thead"); thead.append(h); t.append(thead);
  const tb = el("tbody");
  for (const [model, rows] of Object.entries(R.split)) {
    rows.filter((r) => !r.pair.includes(hidden)).forEach((r, k) => {
      const [a, b] = r.pair.split("|");
      const tr = el("tr");
      tr.append(el("td", {}, k === 0 ? modelName(model) : ""),
                el("td", {}, `${R.perspective_label[a]} vs ${R.perspective_label[b]}`.replace(/ \((romanized|pIqaD script)\)/g, "")));
      ["all", "where", "what"].forEach((sub) => tr.append(rhoCell(r[sub], null, true)));
      tb.append(tr);
    });
  }
  t.append(tb);
  const box = $("#split"); box.innerHTML = ""; const sc = el("div", { class: "scroll" }); sc.append(t); box.append(sc);
}

// ---------------------------------------------------------------- scorecard (top of page)
// Each line: what Claim B predicts (what the raw inputs share, or chance), what Claim A predicts (the best possible
// with these inputs), and the range the four model readouts scored. Gaps use the best readout, the most favourable to A.
function scorecardRows() {
  const models = R.models.map((m) => m.id).filter((m) => m !== "raw");
  const rows = [];
  const split = (m, pair, key) => R.split[m].find((r) => r.pair === pair).all[key];
  const shared = (pair) => models.map((m) => R.shared.find((d) => d.model === m && `${d.a}|${d.b}` === pair));
  const ce = R.ceiling;
  rows.push({ group: "Everyday descriptions (the main test)" });
  rows.push({ q: "Do the scan and the English description share the same structure?", unit: "agreement",
    b: split("raw", "scan|english", "rho"), a: ce.english.rho, found: models.map((m) => split(m, "scan|english", "rho")) });
  rows.push({ q: "Do they share the same nearest neighbours?", unit: "share",
    b: split("raw", "scan|english", "mknn"), a: ce.english.mknn, found: models.map((m) => split(m, "scan|english", "mknn")) });
  rows.push({ q: "Do the English and Klingon descriptions share the same structure?", unit: "agreement",
    b: split("raw", "english|klingon", "rho"), a: ce.english_klingon.rho, found: models.map((m) => split(m, "english|klingon", "rho")) });
  rows.push({ q: "Given a scan, does the model pick out its own description?", unit: "pct",
    b: 1 / N, a: ce.english.top1, found: shared("scan|english").map((d) => d.top1) });
  rows.push({ q: "…and after fitting a rotation to line them up?", unit: "pct",
    b: 1 / N, a: ce.english.top1, found: shared("scan|english").map((d) => d.rotation.top1) });
  const M = R.measured;
  if (M) {
    const mrow = (m) => M.rows.find((r) => r.model === m);
    const raw = mrow("raw");
    rows.push({ group: "Most charitable case: identical measurements in scan and text" });
    rows.push({ q: "Do the scan and the English description share the same structure?", unit: "agreement",
      b: raw.pairs["scan|english"].rho, a: M.ceiling.english.rho, found: models.map((m) => mrow(m).pairs["scan|english"].rho) });
    rows.push({ q: "Given a scan, does the model pick out its own description?", unit: "pct",
      b: 1 / M.n, a: M.ceiling.english.top1, found: models.map((m) => mrow(m).direct["scan|english"].no_map.top1) });
    rows.push({ q: "…and after fitting a rotation to line them up?", unit: "pct",
      b: 1 / M.n, a: M.ceiling.english.top1, found: models.map((m) => mrow(m).direct["scan|english"].rotation.top1) });
  }
  return rows;
}
function drawScorecard() {
  const fmt = (v, unit) => (unit === "pct" ? `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%` : v.toFixed(2));
  const gap = (v, unit) => {
    const mag = unit === "pct" ? `${Math.abs(v * 100).toFixed(0)} pts` : Math.abs(v).toFixed(2);
    return /^0(\.00)?( pts)?$/.test(mag) ? mag : (v >= 0 ? "+" : "−") + mag;
  };
  const t = el("table", { class: "scorecard" });
  const h = el("tr");
  ["Question", "Claim B predicts", "Claim A predicts", "Found (4 readouts)", "", "Gap to A", "Gap to B", "Closer to"]
    .forEach((x) => h.append(el("th", {}, x)));
  const thead = el("thead"); thead.append(h); t.append(thead);
  const tb = el("tbody");
  for (const r of scorecardRows()) {
    if (r.group) { const tr = el("tr", { class: "group-row" }); tr.append(el("td", { colspan: 8 }, r.group)); tb.append(tr); continue; }
    const lo = Math.min(...r.found), hi = Math.max(...r.found);
    const ga = hi - r.a, gb = hi - r.b;
    const verdict = Math.abs(gb) + 0.1 < Math.abs(ga) ? "Claim B" : Math.abs(ga) + 0.1 < Math.abs(gb) ? "Claim A" : "Between";
    const bar = el("div", { class: "sc-bar", role: "img",
      "aria-label": `Claim B ${fmt(r.b, r.unit)}, Claim A ${fmt(r.a, r.unit)}, found ${fmt(lo, r.unit)} to ${fmt(hi, r.unit)}` });
    const pos = (v) => `${Math.max(0, Math.min(1, v)) * 100}%`;
    const band = el("span", { class: "sc-found" });
    band.style.left = pos(lo); band.style.width = `calc(${pos(hi)} - ${pos(lo)} + 4px)`;
    const tb_ = el("span", { class: "sc-b" }); tb_.style.left = pos(r.b);
    const ta = el("span", { class: "sc-a" }); ta.style.left = pos(r.a);
    bar.append(band, tb_, ta);
    const tr = el("tr");
    const cells = [r.q, fmt(r.b, r.unit), fmt(r.a, r.unit), `${fmt(lo, r.unit)} to ${fmt(hi, r.unit)}`];
    cells.forEach((x, k) => tr.append(el("td", k === 0 ? { class: "q" } : {}, x)));
    const bc = el("td"); bc.append(bar); tr.append(bc);
    tr.append(el("td", {}, gap(ga, r.unit)), el("td", {}, gap(gb, r.unit)),
              el("td", { class: "verdict-" + verdict.replace(" ", "").toLowerCase() }, verdict));
    tb.append(tr);
  }
  t.append(tb);
  const box = $("#scorecard"); box.innerHTML = ""; const sc = el("div", { class: "scroll" }); sc.append(t); box.append(sc);
}

// ---------------------------------------------------------------- main comparison
function pairStat(model, a, b) {
  const row = (R.split[model] || []).find((r) => r.pair === `${a}|${b}`);
  return row ? row.all : null;
}
function statCells(st) {
  if (!st) return ["–", "–"];
  const sig = (p) => (p <= 0.05 ? "" : "chance");
  return [{ text: st.rho.toFixed(2), cls: sig(st.p), title: `ρ = ${st.rho.toFixed(3)}, p = ${st.p} (chance range ${st.null_lo} to ${st.null_hi})` },
          { text: st.mknn.toFixed(2), cls: sig(st.mknn_p),
            title: `mutual 10-NN = ${st.mknn.toFixed(3)}, p = ${st.mknn_p} (chance range ${st.mknn_null_lo} to ${st.mknn_null_hi})` }];
}
function mainRows(source, ceiling, n) {
  const pairs = [["scan", "english"], ["scan", state.script], ["english", state.script]];
  const knnChance = (10 / (n - 1)).toFixed(2);
  const rows = [{ cls: "chance-row", cells: ["Random pairing (chance)", ...pairs.flatMap(() => ["0.00", knnChance])] }];
  for (const model of source.models) rows.push({ cells: [shortName(model), ...pairs.flatMap(([a, b]) => statCells(source.stat(model, a, b)))] });
  rows.push({ cls: "ceiling-row", cells: ["Best possible with these inputs",
    ...statCells({ rho: ceiling.english.rho, mknn: ceiling.english.mknn, p: 0, mknn_p: 0, null_lo: "", null_hi: "", mknn_null_lo: "", mknn_null_hi: "" }),
    ...statCells({ rho: ceiling.klingon.rho, mknn: ceiling.klingon.mknn, p: 0, mknn_p: 0, null_lo: "", null_hi: "", mknn_null_lo: "", mknn_null_hi: "" }),
    "–", "–"] });
  const head = ["", ...pairs.flatMap(([a, b]) => [`${plainP(a)} ↔ ${plainP(b)}: ρ`, "10-NN"])];
  return { head, rows };
}
function drawMain() {
  const { head, rows } = mainRows({ models: R.models.map((m) => m.id), stat: pairStat }, R.ceiling, N);
  const box = $("#main"); box.innerHTML = ""; box.append(table("direct compact main", head, rows));
}

// ---------------------------------------------------------------- probe
function drawProbe() {
  const P = R.probe, ch = R.probe_chance, ce = R.ceiling;
  const head = ["", "Scan: position", "English: object", "table", "position", "Klingon: object", "table", "position"];
  const k = state.script;
  const cell = (sid, f) => (P[sid] ? (f === "position_r2" ? P[sid][f].toFixed(2) : pct(P[sid][f])) : "–");
  const rows = [{ cls: "chance-row", cells: ["Chance", "0.00", pct(ch.type_acc), pct(ch.table_acc), "0.00", pct(ch.type_acc), pct(ch.table_acc), "0.00"] }];
  for (const m of R.models) {
    rows.push({ cells: [shortName(m.id), cell(`${m.id}/scan`, "position_r2"),
      cell(`${m.id}/english`, "type_acc"), cell(`${m.id}/english`, "table_acc"), cell(`${m.id}/english`, "position_r2"),
      cell(`${m.id}/${k}`, "type_acc"), cell(`${m.id}/${k}`, "table_acc"), cell(`${m.id}/${k}`, "position_r2")] });
  }
  rows.push({ cls: "ceiling-row", cells: ["Best possible with these inputs", "1.00", "100%", "100%", ce.english.position_r2.toFixed(2),
                                          "100%", "100%", ce.klingon.position_r2.toFixed(2)] });
  const box = $("#probe"); box.innerHTML = ""; box.append(table("direct compact", head, rows));
}

// ---------------------------------------------------------------- direct table
function drawDirect() {
  const vis = new Set(visibleSpaces());
  const rows = R.shared.filter((d) => vis.has(`${d.model}/${d.a}`) && vis.has(`${d.model}/${d.b}`));
  const checks = R.shared.filter((d) => d.a === "klingon" && d.b === "klingon_piqad");
  const chanceRank = ((N + 1) / 2).toFixed(0), chanceFirst = (100 / N).toFixed(1);
  const head = ["Model", "Pair", "Found first", "Avg. place", "Found first, rotated", "Avg. place, rotated", "Here, rotated"];
  const out = [{ cls: "chance-row", cells: ["Random pick", "", `${chanceFirst}%`, chanceRank, `${chanceFirst}%`, chanceRank, ""] }];
  const add = (list, label, cls) => {
    let last = null;
    for (const d of list) {
      out.push({ cls: (d.model !== last && last !== null ? "group " : "") + (cls || ""),
        cells: [d.model === last ? "" : shortName(d.model), label ? label : `${plainP(d.a)} → ${plainP(d.b)}`,
          `${(d.top1 * 100).toFixed(1)}%`, d.mean_rank.toFixed(0), `${(d.rotation.top1 * 100).toFixed(1)}%`,
          d.rotation.mean_rank.toFixed(0), { text: String(d.rotation.ranks[state.idx]), cls: "now" }] });
      last = d.model;
    }
  };
  add(rows);
  add(checks, "Check: same Klingon text, two scripts", "check-row");
  const box = $("#direct"); box.innerHTML = ""; box.append(table("direct compact", head, out));
  document.querySelectorAll(".n-scenes").forEach((e) => (e.textContent = N));
  document.querySelectorAll(".chance-first").forEach((e) => (e.textContent = `${chanceFirst}%`));
  document.querySelectorAll(".chance-rank").forEach((e) => (e.textContent = chanceRank));
}

// ---------------------------------------------------------------- identical-data version
function drawMeasured() {
  const box = $("#measured"), M = R.measured;
  if (!M) { box.textContent = "Identical-data results are being re-run with the current methods."; return; }
  const order = R.models.map((m) => m.id);
  M.rows.sort((x, y) => order.indexOf(x.model) - order.indexOf(y.model));
  const byModel = Object.fromEntries(M.rows.map((r) => [r.model, r]));
  const { head, rows } = mainRows({ models: M.rows.map((r) => r.model), stat: (m, a, b) => byModel[m]?.pairs[`${a}|${b}`] }, M.ceiling, M.n);
  box.innerHTML = "";
  box.append(table("direct compact main", head, rows));
  const k = state.script;
  const prow = [{ cls: "chance-row", cells: ["Chance", "0.00", "0.00", "0.00", `${(100 / M.n).toFixed(1)}%`, M.chance_rank.toFixed(0)] }];
  for (const r of M.rows) {
    const rot = r.direct["scan|english"]?.rotation;
    prow.push({ cells: [shortName(r.model), r.probe.scan.position_r2.toFixed(2), r.probe.english.position_r2.toFixed(2),
      r.probe[k].position_r2.toFixed(2), rot ? `${(rot.top1 * 100).toFixed(1)}%` : "–", rot ? rot.mean_rank.toFixed(0) : "–"] });
  }
  prow.push({ cls: "ceiling-row", cells: ["Best possible with these inputs", "1.00", M.ceiling.english.position_r2.toFixed(2),
    M.ceiling.klingon.position_r2.toFixed(2), "100%", "1"] });
  box.append(el("h3", {}, "Is the position in the vectors, and can a rotation match scan to English?"));
  box.append(table("direct compact", ["", "Probe: scan position", "English position", "Klingon position",
                                      "Scan → English, rotated: found first", "Avg. place"], prow));
}

// ---------------------------------------------------------------- layer sweep (method drawer)
function drawSweep() {
  const box = $("#sweep"), sweep = R.layer_sweep || {};
  if (!Object.keys(sweep).length) { box.textContent = "No large-model data in this build."; return; }
  const cols = [["scan|truth", "Scan vs room"], ["scan|english", "Scan vs English"], ["scan|klingon", "Scan vs Klingon"],
                ["english|klingon", "English vs Klingon"], ["english|klingon_piqad", "English vs pIqaD"]];
  const t = el("table", { class: "direct" }), h = el("tr");
  ["Model", "Layer", ...cols.map((c) => c[1])].forEach((x) => h.append(el("th", {}, x)));
  const thead = el("thead"); thead.append(h); t.append(thead);
  const tb = el("tbody");
  for (const [model, rows] of Object.entries(sweep)) {
    rows.forEach((r, k) => {
      const tr = el("tr"), now = k === 1 ? { class: "now" } : {};
      tr.append(el("td", {}, k === 0 ? modelName(model) : ""), el("td", now, r.layer.slice(1) + (k === 1 ? " (used)" : "")));
      cols.forEach(([c]) => tr.append(el("td", now, r[c].toFixed(2))));
      tb.append(tr);
    });
  }
  t.append(tb); box.innerHTML = ""; box.append(t);
}

// ---------------------------------------------------------------- wiring
function select(i) {
  if (i === null || i === undefined) return;
  if (i === state.idx && objG.childNodes.length) return;
  state.idx = i; drawRoom(); drawInputs(); drawMaps(); drawDirect();
}
function setScript(s) {
  state.script = s;
  document.querySelectorAll("button[data-script]").forEach((b) => b.classList.toggle("on", b.dataset.script === s));
  buildMaps(); drawInputs(); drawMaps(); drawStructural(); drawSplit(); drawDirect(); drawMain(); drawProbe(); drawMeasured();
}

fetch("data/results.json", { cache: "no-cache" }).then((r) => r.json()).then((data) => {
  R = data; N = R.scenes.length; state.idx = R.default_index;
  INDEX = new Map(R.scenes.map((s, i) => [key(s), i]));
  DIST.truth = decode(R.truth);
  for (const s of R.spaces) DIST[s.id] = decode(s.dist);
  buildRoom(); buildMaps(); drawScorecard(); drawStructural(); drawSplit(); drawSweep(); drawMain(); drawProbe(); drawMeasured();
  drawRoom(); drawInputs(); drawMaps(); drawDirect();
  $("#reset").addEventListener("click", () => select(R.default_index));
  document.querySelectorAll("#types button").forEach((b) => b.addEventListener("click", () => {
    const s = cur(); select(findScene(s.table, b.dataset.type, s.x, s.y));
  }));
  document.querySelectorAll("button[data-script]").forEach((b) => b.addEventListener("click", () => setScript(b.dataset.script)));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { drawMaps(); drawStructural(); drawSplit(); });
}).catch((e) => { document.querySelector("main").textContent = "Could not load data/results.json: " + e; console.error(e); });
