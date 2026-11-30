"use strict";
const $ = (s) => document.querySelector(s);
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) k in e ? (e[k] = v) : e.setAttribute(k, v);
  e.append(...kids);
  return e;
};
let S, cfg, D, version = -1, saveTimer, dragging = false, volTimer, settingsVersion, savedKey, acting = false;

async function post(path, body = {}) {
  const r = await fetch(path, { method: "POST", headers: { "X-Roomfix": "1" }, body: JSON.stringify(body ?? {}) });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  if (data.state) update(data.state);
  return data;
}

// ---------- setup form ----------
const SIMPLE = ["output_device", "input_device", "backend", "positions", "max_level_db"];

function options(select, items, value) {
  select.replaceChildren(...items.map(([v, t]) => el("option", { value: v, textContent: t })));
  if (value && !items.some(([v]) => v === value)) select.append(el("option", { value, textContent: value + " (not connected)" }));
  select.value = value;
}

function renderSetup() {
  const outs = S.devices.outputs, ins = S.devices.inputs;
  options($("#output_device"), [["", "Select…"], ...outs.map((d) => [d.name, `${d.name} (${d.channels} ch)`])], cfg.output_device);
  options($("#input_device"), [["", "Select…"], ...ins.map((d) => [d.name, d.name])], cfg.input_device);
  options($("#capture_device"), [["in:", "Select…"], ...ins.map((d) => ["in:" + d.name, d.name]),
    ...outs.filter((d) => d.name !== cfg.output_device).map((d) => ["loop:" + d.name, d.name + " (loopback)"])],
    (cfg.capture_loopback ? "loop:" : "in:") + cfg.capture_device);
  for (const id of ["backend", "positions", "max_level_db"]) $("#" + id).value = cfg[id];
  $("#input_channel").value = cfg.input_channel + 1;
  $("#autostart").checked = cfg.autostart;
  $("#autostart-result").checked = cfg.autostart;
  $("#autostart-result-wrap").hidden = cfg.backend !== "camilladsp";
  $("#n_ways").value = cfg.ways.length;
  $("#cal-name").textContent = S.cfg.mic_cal_name || "none (uncalibrated)";
  $("#capture-wrap").hidden = cfg.backend !== "camilladsp";

  const nOut = (outs.find((d) => d.name === cfg.output_device) || { channels: 8 }).channels;
  const chSelect = (spk, wi) => {
    const s = el("select", { onchange: () => { spk.channels[wi] = +s.value; save(); } });
    for (let c = 0; c < nOut; c++) s.append(el("option", { value: c, textContent: "DAC ch " + (c + 1) }));
    s.value = spk.channels[wi];
    return s;
  };
  const rows = cfg.speakers.map((spk, si) => {
    const name = el("input", { value: spk.name, oninput: () => { spk.name = name.value; save(); } });
    const input = el("select", { onchange: () => { spk.input = +input.value; save(); } },
      el("option", { value: 0, textContent: "Left" }), el("option", { value: 1, textContent: "Right" }));
    input.value = spk.input;
    const del = el("button", { type: "button", textContent: "Remove", onclick: () => { cfg.speakers.splice(si, 1); save(true); } });
    return el("tr", {}, el("td", {}, name), el("td", {}, input),
      ...cfg.ways.map((_, wi) => el("td", {}, chSelect(spk, wi))), el("td", {}, cfg.speakers.length > 1 ? del : ""));
  });
  $("#speakers").replaceChildren(
    el("tr", {}, el("th", { textContent: "Name" }),
      el("th", { textContent: "Plays", "data-help": "Which side of the stereo signal this speaker plays." }),
      ...cfg.ways.map((w, wi) => el("th", { textContent: w.name, "data-help": cfg.ways.length === 1
        ? "The DAC channel (output jack) this speaker is connected to."
        : `The DAC channel that the amplifier of this ${w.name.toLowerCase()} is connected to. ` + (wi
          ? "Keep it off channels 1 and 2: if Windows ever plays directly to the DAC, ordinary stereo goes to those two channels without the crossover."
          : "Woofers belong on channels 1 and 2: they are not harmed if Windows ever plays directly to the DAC.") })),
      el("th")), ...rows);

  const sub = cfg.sub;
  $("#sub_enabled").checked = sub.enabled;
  for (const e of document.querySelectorAll(".sub-opt")) e.hidden = !sub.enabled;
  options($("#sub_device"), [["", "The same DAC"], ...outs.filter((d) => d.name !== cfg.output_device).map((d) => [d.name, d.name])], sub.device);
  const subCh = (outs.find((d) => d.name === (sub.device || cfg.output_device)) || { channels: 8 }).channels;
  options($("#sub_channel"), Array.from({ length: Math.max(subCh, sub.channel + 1) }, (_, c) => [String(c), "Channel " + (c + 1)]), String(sub.channel));
  $("#sub_crossover").value = sub.crossover;
  $("#sub_max").value = sub.max_level_db ?? "";
  $("#sub-note").hidden = !(sub.enabled && sub.device);
  const tv = cfg.tv_app;
  options($("#tv_device"), [["", "Not used"], ...ins.filter((d) => ![cfg.capture_device, cfg.input_device].includes(d.name))
    .map((d) => [d.name, d.name])], tv.device);
  const own = tv.speakers === "tv";  // the TV's own speakers: roomfix adds only the subwoofer
  for (const e of document.querySelectorAll(".tv-opt")) e.hidden = !tv.device || (e.classList.contains("tv-own") && !own);
  $("#tv-own-note").hidden = !tv.device || !own;
  $("#tv_speakers").value = tv.speakers || "roomfix";
  $("#tv_delay").value = tv.delay_ms;
  $("#tv_gain").value = tv.gain_db;
  $("#tv_invert").checked = tv.invert;

  const xo = $("#xo-setup");
  xo.replaceChildren();
  if (cfg.ways.length > 1) {
    const grid = el("div", { className: "grid" });
    cfg.crossover.freqs.forEach((f, i) => {
      const inp = el("input", { type: "number", min: 20, max: 20000, value: f,
        oninput: () => { cfg.crossover.freqs[i] = +inp.value; save(); } });
      grid.append(el("label", { "data-help": "Where one driver hands over to the next. It can be changed after measuring, without measuring again." },
        `Crossover ${cfg.ways[i].name} / ${cfg.ways[i + 1].name} (Hz)`, inp));
    });
    cfg.ways.slice(1).forEach((w) => {
      const inp = el("input", { type: "number", min: 20, max: 20000, value: w.min_freq || "",
        oninput: () => { w.min_freq = +inp.value; save(); } });
      grid.append(el("label", { "data-help": "From the data sheet of the driver. It never receives a test signal or a crossover below this frequency." },
        `${w.name}: lowest safe crossover (Hz)`, inp));
    });
    const slope = el("select", { onchange: () => { cfg.crossover.slope = slope.value; save(); } },
      ...[["LR2", "12 dB/oct"], ["LR4", "24 dB/oct"], ["LR8", "48 dB/oct"]].map(([v, t]) =>
        el("option", { value: v, textContent: `Linkwitz-Riley ${t}` })));
    slope.value = cfg.crossover.slope;
    grid.append(el("label", { "data-help": "How steeply the drivers are separated. 24 dB/oct suits most speakers; 48 dB/oct protects tweeters better when crossing low." }, "Crossover slope", slope));
    xo.append(el("h3", { textContent: "Crossover" }),
      el("p", { className: "muted", textContent: "The lowest safe crossover is a hard limit from the driver's data sheet: the driver is never tested or crossed over below it." }), grid);
  }
  addHelp();
}

// ---------- info dots ----------
function addHelp() {
  const box = $("#help");
  for (const host of document.querySelectorAll("[data-help]")) {
    if (host.querySelector(".info")) continue;
    const dot = el("button", { type: "button", className: "info", textContent: "i" });
    dot.setAttribute("aria-label", "Explanation");
    const show = () => {
      box.textContent = host.dataset.help;
      box.hidden = false;
      const r = dot.getBoundingClientRect();
      box.style.left = Math.max(8, Math.min(r.left - 12, innerWidth - box.offsetWidth - 8)) + "px";
      const below = r.bottom + 8 + box.offsetHeight < innerHeight;
      box.style.top = (below ? r.bottom + 8 : r.top - 8 - box.offsetHeight) + "px";
    };
    dot.onpointerenter = dot.onfocus = show;
    dot.onpointerleave = dot.onblur = () => { box.hidden = true; };
    // inside a label, a click would otherwise operate the control the label belongs to
    dot.onclick = (e) => { e.preventDefault(); e.stopPropagation(); dot.focus(); show(); };
    const kids = [...host.childNodes];
    const first = kids.findIndex((n) => n.nodeType === 1 && n.matches("input:not([type=checkbox]), select, textarea, .row"));
    if (first > 0) {  // keep the dot on the line of the label text, above the control
      const text = el("span", { className: "label-text" });
      host.insertBefore(text, kids[0]);
      text.append(...kids.slice(0, first), dot);
    } else host.append(dot);
  }
}

function setWays(n) {
  const defaults = { 2: [2000], 3: [400, 3000] }[n] || [];
  const mins = { 2: [0, 1500], 3: [0, 250, 2000] }[n] || [0];
  cfg.ways = S.way_names[n].map((name, i) => ({ name, min_freq: mins[i] }));
  cfg.crossover.freqs = defaults;
  if (n > 1) cfg.backend = "camilladsp";
  // all woofers first, tweeters last: Windows plays plain stereo to channels 1 and 2
  cfg.speakers.forEach((spk, si) => { spk.channels = cfg.ways.map((_, wi) => wi * cfg.speakers.length + si); });
}

function save(rerender) {
  clearTimeout(saveTimer);
  if (rerender) renderSetup();
  saveTimer = setTimeout(async () => {
    try { await post("/api/config", cfg); } catch (e) { $("#errors").replaceChildren(el("li", { textContent: e.message })); }
  }, rerender ? 0 : 350);
}

function bindSetup() {
  for (const id of SIMPLE) $("#" + id).onchange = (e) => {
    cfg[id] = e.target.type === "number" ? +e.target.value : e.target.value;
    save(id === "output_device" || id === "backend");
  };
  $("#input_channel").onchange = (e) => { cfg.input_channel = Math.max(0, e.target.value - 1); save(); };
  $("#autostart").onchange = (e) => { cfg.autostart = e.target.checked; $("#autostart-result").checked = cfg.autostart; save(); };
  $("#autostart-result").onchange = (e) => { cfg.autostart = e.target.checked; $("#autostart").checked = cfg.autostart; save(); };
  $("#capture_device").onchange = (e) => {
    const [kind, ...name] = e.target.value.split(":");
    cfg.capture_loopback = kind === "loop"; cfg.capture_device = name.join(":"); save();
  };
  $("#n_ways").onchange = (e) => { setWays(+e.target.value); save(true); };
  $("#sub_enabled").onchange = (e) => {
    cfg.sub.enabled = e.target.checked;
    if (cfg.sub.enabled) cfg.backend = "camilladsp";
    if (cfg.sub.enabled && !cfg.sub.device) cfg.sub.channel = Math.max(...cfg.speakers.flatMap((s) => s.channels)) + 1;
    save(true);
  };
  $("#sub_device").onchange = (e) => { cfg.sub.device = e.target.value; cfg.sub.channel = 0; $("#sub_enabled").onchange({ target: { checked: true } }); };
  $("#sub_channel").onchange = (e) => { cfg.sub.channel = +e.target.value; save(); };
  $("#sub_crossover").onchange = (e) => { cfg.sub.crossover = +e.target.value; save(); };
  $("#sub_max").onchange = (e) => { cfg.sub.max_level_db = e.target.value === "" ? null : +e.target.value; save(); };
  $("#tv_device").onchange = (e) => { cfg.tv_app.device = e.target.value; save(true); };
  $("#tv_speakers").onchange = (e) => { cfg.tv_app.speakers = e.target.value; save(true); };
  $("#tv_delay").onchange = (e) => { cfg.tv_app.delay_ms = +e.target.value || 0; save(); };
  $("#tv_gain").onchange = (e) => { cfg.tv_app.gain_db = +e.target.value || 0; save(); };
  $("#tv_invert").onchange = (e) => { cfg.tv_app.invert = e.target.checked; save(); };
  $("#add-speaker").onclick = () => {
    const used = cfg.speakers.flatMap((s) => s.channels), next = used.length ? Math.max(...used) + 1 : 0;
    cfg.speakers.push({ name: "Speaker " + (cfg.speakers.length + 1), input: cfg.speakers.length % 2,
      channels: cfg.ways.map((_, i) => next + i) });
    save(true);
  };
  $("#cal-btn").onclick = () => $("#cal-file").click();
  $("#cal-file").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    try { await post("/api/calibration", { name: file.name, text: await file.text() }); renderSetup(); }
    catch (err) { alert(err.message); }
  };
}

// ---------- target controls ----------
const SLIDERS = { tilt: " dB/oct", bass_boost: " dB", bass_freq: " Hz", max_boost: " dB", max_cut: " dB", n_filters: "" };

function renderTarget() {
  const t = cfg.target;
  for (const [id, unit] of Object.entries(SLIDERS)) { $("#" + id).value = t[id]; $(`#${id}-o`).textContent = t[id] + unit; }
  $("#f_min").value = t.f_min || ""; $("#f_max").value = t.f_max || "";
  $("#points").value = (t.points || []).map((p) => p.join(" ")).join("\n");
  const key = `${t.tilt},${t.bass_boost}`;
  $("#preset").value = [...$("#preset").options].some((o) => o.value === key) ? key : "";
}

function parsePoints(text) {
  return text.split("\n").map((l) => l.trim().split(/[\s,;]+/).map(Number))
    .filter((p) => p.length >= 2 && p[0] > 0 && isFinite(p[1])).map((p) => [p[0], p[1]]);
}

function bindTarget() {
  for (const id of Object.keys(SLIDERS)) $("#" + id).oninput = (e) => { cfg.target[id] = +e.target.value; renderTarget(); save(); };
  for (const id of ["f_min", "f_max"]) $("#" + id).onchange = (e) => { cfg.target[id] = +e.target.value || null; save(); };
  $("#preset").onchange = (e) => {
    if (!e.target.value) return;
    [cfg.target.tilt, cfg.target.bass_boost] = e.target.value.split(",").map(Number);
    renderTarget(); save();
  };
  $("#points").onchange = (e) => { cfg.target.points = parsePoints(e.target.value); save(); };
  $("#points-file-btn").onclick = () => $("#points-file").click();
  $("#points-file").onchange = async (e) => {
    if (!e.target.files[0]) return;
    cfg.target.points = parsePoints(await e.target.files[0].text()); renderTarget(); save();
  };
}

// ---------- charts ----------
const NS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
const fmtHz = (f) => (f >= 1000 ? +(f / 1000).toPrecision(3) + " kHz" : Math.round(f) + " Hz");

function chart(title, freq, series, range) {
  const W = 900, H = 320, L = 38, R = 10, T = 8, B = 24;
  const vals = series.flatMap((s) => s.data.filter((v, i) => v != null && freq[i] >= 30 && freq[i] <= 16000));
  const top = vals.length ? Math.min(Math.ceil((Math.max(...vals) + 2) / 5) * 5, 40) : 10;
  const bottom = vals.length ? Math.max(Math.floor((Math.min(...vals) - 2) / 5) * 5, top - 50) : -40;
  const x = (f) => L + (Math.log(f / 20) / Math.log(1000)) * (W - L - R);
  const y = (v) => T + ((top - v) / (top - bottom)) * (H - T - B);
  const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });
  if (range) for (const [a, b] of [[20, range[0]], [range[1], 20000]]) if (b > a * 1.01)
    g.append(svg("rect", { x: x(a), y: T, width: x(b) - x(a), height: H - T - B, fill: "var(--shade)" }));
  for (let v = bottom; v <= top; v += 5) {
    g.append(svg("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--grid)" }));
    const t = svg("text", { x: L - 6, y: y(v) + 4, "text-anchor": "end" }); t.textContent = v; g.append(t);
  }
  for (const f of [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]) {
    g.append(svg("line", { x1: x(f), x2: x(f), y1: T, y2: H - B, stroke: "var(--grid)" }));
    const t = svg("text", { x: x(f), y: H - 8, "text-anchor": f === 20000 ? "end" : "middle" });
    t.textContent = f >= 1000 ? f / 1000 + "k" : f; g.append(t);
  }
  const clip = "c" + Math.random().toString(36).slice(2);
  const cp = svg("clipPath", { id: clip });
  cp.append(svg("rect", { x: L, y: T, width: W - L - R, height: H - T - B }));
  g.append(cp);
  for (const s of series) {
    let d = "", pen = false;
    s.data.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? "L" : "M") + x(freq[i]).toFixed(1) + " " + y(v).toFixed(1); pen = true; });
    g.append(svg("path", { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round",
      "stroke-dasharray": s.dash ? "6 4" : "", "clip-path": `url(#${clip})` }));
  }
  const cross = svg("line", { y1: T, y2: H - B, stroke: "var(--axis)", visibility: "hidden" });
  g.append(cross);
  const tip = $("#tip");
  g.onpointermove = (e) => {
    const box = g.getBoundingClientRect(), px = ((e.clientX - box.left) / box.width) * W;
    const f = 20 * Math.pow(1000, (px - L) / (W - L - R));
    if (f < 20 || f > 20000) return (g.onpointerleave());
    let i = 0;
    while (i < freq.length - 1 && freq[i + 1] < f) i++;
    cross.setAttribute("x1", x(freq[i])); cross.setAttribute("x2", x(freq[i])); cross.setAttribute("visibility", "visible");
    tip.replaceChildren(el("b", { textContent: fmtHz(freq[i]) }), ...series.filter((s) => s.data[i] != null).map((s) =>
      el("div", {}, el("i", { style: `background:${s.color}` }), s.name, el("span", { textContent: s.data[i].toFixed(1) + " dB" }))));
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tw - 8) + "px";
    tip.style.top = e.clientY + 14 + "px";
  };
  g.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
  const legend = el("div", { className: "legend" }, ...series.filter((s) => !s.hide).map((s) =>
    el("span", {}, el("i", { className: s.dash ? "dash" : "", style: `border-color:${s.color}` }), s.name)));
  return el("div", { className: "chart" }, el("h4", { textContent: title }), legend, g);
}

const WAY_COLORS = ["var(--s1)", "var(--s3)", "var(--s2)"];

function renderResult() {
  $("#result").hidden = !D;
  if (!D) return;
  const charts = $("#charts");
  charts.replaceChildren();
  for (const c of D.curves) {
    const series = [{ name: "Before", color: "var(--s2)", data: c.measured, width: 1.5 }];
    series.push(c.verified ? { name: "After (measured)", color: "var(--s1)", data: c.verified }
      : { name: "After (predicted)", color: "var(--s1)", data: c.predicted });
    series.push({ name: "Target", color: "var(--ink)", data: D.target, dash: true, width: 1.5 });
    charts.append(chart(`${c.name}: frequency response (dB)`, D.freq, series, c.range));
  }
  if (D.curves[0].drivers.length) {
    const n = D.curves[0].drivers.length;
    for (const c of D.curves) {
      const series = [];
      c.drivers.forEach((d, i) => {
        const color = WAY_COLORS[n === 2 && i === 1 ? 2 : i];
        series.push({ name: d.name + " with crossover", color, data: d.filtered });
        series.push({ name: d.name + " alone", color, data: d.raw, dash: true, width: 1.2 });
      });
      series.push({ name: "Sum", color: "var(--ink)", data: c.measured, width: 1.5 });
      charts.append(chart(`${c.name}: crossover (dB)`, D.freq, series));
    }
  }
  for (const c of D.curves) if (c.bass) charts.append(chart(`${c.name}: subwoofer crossover (dB)`, D.freq, [
    { name: "Subwoofer", color: "var(--s1)", data: c.bass.sub },
    { name: "Speaker", color: "var(--s2)", data: c.bass.speaker },
    { name: "Sum", color: "var(--ink)", data: c.measured, width: 1.5 }]));
  $("#warnings").replaceChildren(...D.warnings.map((w) => el("li", { textContent: w })));

  const ms = (n) => ((n / D.fs) * 1000).toFixed(2) + " ms";
  const head = ["Speaker", "Driver", "DAC ch", "Level", "Delay", "Polarity"];
  const rows = D.speakers.flatMap((s) => s.ways.map((w, i) => el("tr", {},
    el("td", { textContent: i ? "" : s.name }), el("td", { textContent: w.name }),
    el("td", { className: "num", textContent: w.channel + 1 }),
    el("td", { className: "num", textContent: (s.gain + w.gain).toFixed(1) + " dB" }),
    el("td", { className: "num", textContent: `${ms(w.delay)} (${((w.delay / D.fs) * 34300).toFixed(1)} cm)` }),
    el("td", { textContent: w.invert ? "inverted" : "normal" }))));
  if (D.sub) rows.push(el("tr", {},
    el("td", { textContent: D.sub.name }), el("td", { textContent: D.sub.device || "" }),
    el("td", { className: "num", textContent: D.sub.channel + 1 }),
    el("td", { className: "num", textContent: D.sub.gains.map((g, i) => (D.speakers[i].gain + g).toFixed(1)).join(" / ") + " dB" }),
    el("td", { className: "num", textContent: ms(D.sub.delay) }),
    el("td", { textContent: D.sub.invert ? "inverted" : "normal" })));
  const eq = D.speakers.map((s) => el("details", {}, el("summary", { textContent: `${s.name}: ${s.eq.length} EQ filters` }),
    el("div", { className: "scroll" }, el("table", {}, el("tr", {}, ...["Frequency", "Gain", "Q"].map((h) => el("th", { textContent: h }))),
      ...s.eq.map((f) => el("tr", {}, el("td", { className: "num", textContent: f.freq + " Hz" }),
        el("td", { className: "num", textContent: f.gain.toFixed(1) + " dB" }), el("td", { className: "num", textContent: f.q })))))));
  $("#summary").replaceChildren(el("div", { className: "scroll" },
    el("table", {}, el("tr", {}, ...head.map((h) => el("th", { textContent: h }))), ...rows)), ...eq);
  renderAdjust(true);
}

// ---------- changes by hand ----------
// cfg.adjust: {speakers: [{gain, delay_ms, invert, ways: [{gain, delay_ms, invert}]}], sub: {...}}
function change(si, wi) {  // the entry of a speaker (wi undefined), one of its drivers, or the sub (si null)
  cfg.adjust = cfg.adjust || { speakers: [], sub: {} };
  const a = cfg.adjust;
  if (si === null) return (a.sub = a.sub || {});
  a.speakers = a.speakers || [];
  while (a.speakers.length <= si) a.speakers.push({});
  const spk = (a.speakers[si] = a.speakers[si] || {});
  if (wi === undefined) return spk;
  spk.ways = spk.ways || [];
  while (spk.ways.length <= wi) spk.ways.push({});
  return (spk.ways[wi] = spk.ways[wi] || {});
}

const changed = (c) => !!(c.gain || c.delay_ms || c.invert);

function renderAdjust(force) {
  const box = $("#adjust");
  if (!D || !D.auto) return box.replaceChildren();
  if (!force && document.activeElement.matches("#adjust input[type=number]")) return;  // (not while typing in it)
  const A = D.auto, ms = (n) => ((n / D.fs) * 1000).toFixed(2) + " ms";
  const multi = A.speakers[0].ways.length > 1;
  const row = (title, c, measured, indent) => {
    const number = (key, step, min, max) => {
      const input = el("input", { type: "number", step, min, max, value: c[key] || 0, className: c[key] ? "changed" : "",
        onchange: () => { c[key] = Math.max(min, Math.min(max, +input.value || 0)); input.value = c[key]; changedAdjust(); } });
      input.setAttribute("aria-label", `${title}: ${key === "gain" ? "level" : "delay"} change`);
      return input;
    };
    const flip = el("input", { type: "checkbox", checked: !!c.invert, onchange: () => { c.invert = flip.checked; changedAdjust(); } });
    flip.setAttribute("aria-label", `${title}: polarity flipped`);
    const reset = el("button", { type: "button", textContent: "Reset", disabled: !changed(c),
      onclick: () => { delete c.gain; delete c.delay_ms; delete c.invert; changedAdjust(true); } });
    return el("tr", { className: changed(c) ? "changed" : "" },
      el("td", { className: indent ? "sub" : "", textContent: title }),
      el("td", {}, number("gain", 0.5, -20, 10)), el("td", {}, number("delay_ms", 0.05, -20, 20)),
      el("td", {}, el("label", { className: "check" }, flip, "flip")),
      el("td", { className: "muted num", textContent: measured }), el("td", {}, reset));
  };
  const rows = [];
  A.speakers.forEach((spk, si) => {
    const w0 = spk.ways[0];
    rows.push(row(multi ? `${spk.name}, whole speaker` : spk.name, change(si),
      multi ? `${spk.gain.toFixed(1)} dB before the drivers`
        : `${(spk.gain + w0.gain).toFixed(1)} dB · ${ms(w0.delay)} · ${w0.invert ? "inverted" : "normal"}`));
    if (multi) spk.ways.forEach((w, wi) => rows.push(row(`${spk.name} ${w.name.toLowerCase()}`, change(si, wi),
      `${(spk.gain + w.gain).toFixed(1)} dB · ${ms(w.delay)} · ${w.invert ? "inverted" : "normal"}`, true)));
  });
  if (A.sub) rows.push(row(A.sub.name, change(null),
    `${A.sub.gains.map((g, i) => (A.speakers[i].gain + g).toFixed(1)).join(" / ")} dB · ${ms(A.sub.delay)} · ${A.sub.invert ? "inverted" : "normal"}`));
  box.replaceChildren(el("tr", {}, ...["", "Level (dB)", "Delay (ms)", "Polarity", "Measured", ""].map((h) => el("th", { textContent: h }))), ...rows);
  $("#adjust-reset").disabled = !rows.some((r) => r.classList.contains("changed"));
}

function changedAdjust(rerender) {
  save();
  if (rerender) renderAdjust(true);
  else for (const tr of $("#adjust").querySelectorAll("tr")) {  // mark without losing the focus
    const inputs = tr.querySelectorAll("input[type=number]");
    for (const input of inputs) input.classList.toggle("changed", +input.value !== 0);
    const on = [...inputs].some((i) => +i.value !== 0) || !!tr.querySelector("input[type=checkbox]:checked");
    if (inputs.length) {
      tr.classList.toggle("changed", on);
      tr.querySelector("button").disabled = !on;
    }
  }
}

// ---------- saved corrections ----------
function renderSaved() {
  const list = S.corrections || [];
  $("#saved").hidden = !list.length;
  $("#correction-note").hidden = !S.correction_note;
  $("#correction-note").textContent = S.correction_note || "";
  const key = JSON.stringify(list);
  const typing = document.activeElement.matches("#saved-list input");  // (not while a name is typed)
  if (key === savedKey || typing) return;
  savedKey = key;
  const when = (t) => new Date(t * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
  $("#saved-list").replaceChildren(el("tr", {}, ...["", "Name", "Applied", "What shapes it", ""].map((h) => el("th", { textContent: h }))),
    ...list.map((c) => {
      const name = el("input", { value: c.name, placeholder: "No name: history", maxLength: 60,
        onchange: act("/api/correction/rename", () => ({ id: c.id, name: name.value }), "#saved-msg"),
        onkeydown: (e) => { if (e.key === "Enter") name.blur(); } });
      name.setAttribute("aria-label", "Name of the correction applied " + when(c.created));
      const use = c.active ? el("span", { className: "chip on", textContent: "In use" })
        : el("button", { type: "button", textContent: "Use", disabled: S.job.running || acting,
          onclick: act("/api/correction/use", () => ({ id: c.id }), "#saved-msg", "Switching correction…") });
      const del = el("button", { type: "button", textContent: "Delete", disabled: c.active,
        title: c.active ? "In use: use another one first" : "",
        onclick: () => confirm(`Delete the correction ${c.name ? `"${c.name}"` : "applied " + when(c.created)}? This cannot be undone.`)
          && act("/api/correction/delete", () => ({ id: c.id }), "#saved-msg")() });
      return el("tr", { className: c.active ? "active" : "" }, el("td", {}, use), el("td", {}, name),
        el("td", { className: "muted", textContent: when(c.created) }),
        el("td", { className: "muted", textContent: c.summary + (c.editable ? "" : " (plays as saved; cannot be changed here)") }),
        el("td", {}, del));
    }));
}

// ---------- status ----------
function update(state) {
  S = state;
  const job = S.job, busy = job.running;
  if (S.version) {
    $("#version").textContent = "v" + S.version;
    $("#about-version").textContent = "roomfix v" + S.version;
  }
  $("#demo").hidden = !S.demo;
  const eng = $("#engine");
  const P = S.playback;  // the running engines: volume, and whether each has its device
  const canTurnOn = !busy && !acting && !S.demo && S.errors.length === 0 && (
    (P && !P.enabled) || (S.has_design && (S.engine === "off" || S.unapplied))
  );
  eng.textContent = { on: "Correction on", off: canTurnOn ? "Correction off · Apply" : "Correction off",
    demo: "No audio engine in demo" }[S.engine];
  eng.className = "chip" + (S.engine === "on" ? " on" : "");
  $("#playback").hidden = !P;
  if (P) {
    const down = P.engines.filter((e) => e.status === "waiting");
    const silent = P.engines.filter((e) => e.signal === false);
    if (!P.enabled) {
      eng.textContent = canTurnOn ? "Correction off · Turn on" : "Correction switched off";
      eng.className = "chip bad";
    } else if (down.length) {
      eng.textContent = "Waiting: " + down.map((e) => e.detail || e.device).join("; ");
      eng.className = "chip bad";
    } else if (silent.length) {
      eng.textContent = "TV App: " + silent[0].detail;
      eng.className = "chip bad";
    }
    const sources = Object.entries(P.sources || {}), pick = $("#source");
    pick.hidden = sources.length < 2;  // only when the TV App source is set up
    if (pick.options.length !== sources.length || sources.some(([v], i) => pick.options[i].value !== v))
      pick.replaceChildren(...sources.map(([v, t]) => el("option", { value: v, textContent: "Source: " + t })));
    if (document.activeElement !== pick) pick.value = P.source;
    $("#mute").textContent = P.mute ? "Unmute" : "Mute";
    $("#mute").className = P.mute ? "on" : "";
    if (!dragging) {
      $("#volume").value = P.volume;
      $("#volume-db").textContent = P.volume.toFixed(1) + " dB";
    }
  }
  if (S.unapplied && S.engine === "on" && (!P || P.enabled) && canTurnOn) {
    eng.textContent = "Correction on · Apply changes";
  }
  eng.disabled = !canTurnOn;
  eng.title = canTurnOn ? (P && !P.enabled && !S.unapplied ? "Click to turn correction on" : "Click to apply correction") : "";
  const isOn = !S.demo && (S.engine === "on" || (P && P.enabled));
  $("#engine-off").hidden = !isOn;
  $("#engine-off").disabled = busy || acting;
  $("#errors").replaceChildren(...S.errors.map((e) => el("li", { textContent: e })));
  $("#setup-summary").textContent = S.errors.length ? "needs attention"
    : `${S.cfg.speakers.length} × ${S.cfg.ways.length}-way on ${S.cfg.output_device}`
      + (S.cfg.sub.enabled ? ` + subwoofer${S.cfg.sub.device ? " on " + S.cfg.sub.device : ""}` : "")
      + (S.cfg.tv_app.device && (S.cfg.sub.enabled || S.cfg.tv_app.speakers !== "tv") ? `; TV App from ${S.cfg.tv_app.device}` : "");
  for (const id of ["run", "identify", "apply", "verify"]) $("#" + id).disabled = busy || acting || S.errors.length > 0;
  $("#bypass").disabled = busy || acting;
  $("#cancel").hidden = !busy;
  if (!busy) $("#cancel").disabled = false;
  $("#job").hidden = !busy;
  $("#bar").style.width = Math.round(job.progress * 100) + "%";
  $("#job-msg").textContent = job.message;
  $("#prompt").hidden = !job.prompt;
  if (job.prompt) {
    const question = job.prompt.startsWith("Did");
    $("#prompt-msg").textContent = job.prompt;
    $("#prompt-yes").textContent = question ? "Yes" : "Continue";
    $("#prompt-no").textContent = question ? "No" : "Cancel";
  }
  const done = !busy && (job.error || job.result);
  $("#job-result").hidden = !done;
  $("#job-result").textContent = job.error || job.result || "";
  $("#job-result").className = "result" + (job.error ? " bad" : "");
  // the settings changed on the PC's side: another saved correction is in use (switched from
  // the phone or the tray icon), or a new measurement started without the changes by hand
  if (settingsVersion !== undefined && S.settings_version !== settingsVersion) {
    clearTimeout(saveTimer);
    cfg = structuredClone(S.cfg);
    renderSetup(); renderTarget(); renderAdjust(true);
  }
  settingsVersion = S.settings_version;
  $("#unapplied").hidden = !S.unapplied || busy;
  renderSaved();
  if (S.design_version !== version) {
    version = S.design_version;
    fetch("/api/design").then((r) => r.json()).then((d) => { D = d; renderResult(); });
  }
}

async function poll() {
  try {
    update(await (await fetch("/api/state")).json());
    $("#closed").hidden = true;
  } catch (e) {
    $("#closed").hidden = false;  // the server has stopped (closed from the tray icon, or idle)
  }
  setTimeout(poll, S && S.job.running ? 400 : 2500);
}

function act(path, body, msgEl, pendingMsg) {
  return async () => {
    if (pendingMsg) {
      acting = true;
      savedKey = null;
      if (msgEl) $(msgEl).textContent = pendingMsg;
      if (S) update(S);
    }
    try {
      const r = await post(path, body ? body() : {});
      if (msgEl) $(msgEl).textContent = r.message || "";
    } catch (e) {
      if (msgEl) $(msgEl).textContent = e.message;
      else alert(e.message);
    } finally {
      if (pendingMsg) {
        acting = false;
        savedKey = null;
        if (S) update(S);
      }
    }
  };
}

(async function init() {
  S = await (await fetch("/api/state")).json();
  cfg = structuredClone(S.cfg);
  bindSetup(); bindTarget(); renderSetup(); renderTarget();
  $("#setup").open = S.errors.length > 0 || !S.has_design;
  $("#run").onclick = act("/api/run", () => ({ action: "measure", auto_apply: $("#auto_apply").checked }));
  $("#identify").onclick = act("/api/run", () => ({ action: "identify" }));
  $("#verify").onclick = act("/api/run", () => ({ action: "verify" }));
  $("#cancel").onclick = () => {
    $("#cancel").disabled = true;
    $("#job-msg").textContent = "Stopping…";
    act("/api/cancel")();
  };
  $("#prompt-yes").onclick = act("/api/answer", () => ({ ok: true }));
  $("#prompt-no").onclick = act("/api/answer", () => ({ ok: false }));
  $("#apply").onclick = act("/api/apply", null, "#apply-msg", "Applying correction…");
  $("#bypass").onclick = act("/api/bypass", null, "#apply-msg", "Turning correction off…");
  $("#engine-off").onclick = act("/api/bypass", null, "#apply-msg", "Turning correction off…");
  $("#engine").onclick = () => {
    if (S.playback && !S.playback.enabled && !S.unapplied) {
      act("/api/power", () => ({ on: true }), "#apply-msg", "Turning correction on…")();
    } else if (S.has_design) {
      act("/api/apply", null, "#apply-msg", "Applying correction…")();
    }
  };
  $("#mute").onclick = act("/api/mute", () => ({ mute: !S.playback.mute }));
  $("#source").onchange = act("/api/source", () => ({ name: $("#source").value }));
  $("#adjust-reset").onclick = () => { cfg.adjust = { speakers: [], sub: {} }; changedAdjust(true); };
  $("#check-update").onclick = async () => {
    const btn = $("#check-update"), out = $("#update-msg");
    btn.disabled = true;
    out.textContent = "Checking…";
    try {
      const r = await post("/api/update-check");
      if (r.update && r.url) {
        out.replaceChildren(r.message + " — ", el("a", { href: r.url, target: "_blank", rel: "noopener", textContent: "Download" }));
      } else {
        out.textContent = r.message || "";
      }
    } catch (e) {
      out.textContent = e.message;
    } finally {
      btn.disabled = false;
    }
  };
  const vol = $("#volume"), send = () => post("/api/volume", { value: Number(vol.value) }).catch(() => {});
  vol.oninput = () => {  // while dragging: show at once, send at most every 80 ms
    dragging = true;
    $("#volume-db").textContent = Number(vol.value).toFixed(1) + " dB";
    clearTimeout(volTimer);
    volTimer = setTimeout(send, 80);
  };
  vol.onchange = () => { clearTimeout(volTimer); send().finally(() => { dragging = false; }); };
  update(S);
  poll();
})();
