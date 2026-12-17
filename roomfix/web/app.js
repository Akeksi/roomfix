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
const isPipelineBackend = (b) => b === "camilladsp" || b === "rust";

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
  $("#fast_level").checked = !!cfg.fast_level;
  $("#autostart").checked = cfg.autostart;
  $("#autostart-result").checked = cfg.autostart;
  $("#autostart-result-wrap").hidden = !isPipelineBackend(cfg.backend);
  $("#n_ways").value = cfg.ways.length;
  $("#cal-name").textContent = S.cfg.mic_cal_name || "none (uncalibrated)";
  $("#capture-wrap").hidden = !isPipelineBackend(cfg.backend);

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
  $("#sub_crossover").disabled = !!sub.auto_crossover;
  $("#sub_uncertainty").value = sub.timing_uncertainty_ms ?? "";
  $("#sub_auto_crossover").checked = !!sub.auto_crossover;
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
  if (n > 1 && !isPipelineBackend(cfg.backend)) cfg.backend = "camilladsp";
  // all woofers first, tweeters last: Windows plays plain stereo to channels 1 and 2
  cfg.speakers.forEach((spk, si) => { spk.channels = cfg.ways.map((_, wi) => wi * cfg.speakers.length + si); });
}

let configSave = Promise.resolve(), unsaved = false;

function flushSettings() {
  if (unsaved) {
    clearTimeout(saveTimer);
    unsaved = false;
    const snapshot = structuredClone(cfg);
    // A newer full snapshot can replace a failed save, but must never overtake it.
    const request = configSave.catch(() => {}).then(() => post("/api/config", snapshot));
    configSave = request;
    request.catch(() => {
      if (configSave === request) unsaved = true;
    });
  }
  return configSave;
}

function save(rerender) {
  clearTimeout(saveTimer);
  unsaved = true;
  if (rerender) renderSetup();
  saveTimer = setTimeout(async () => {
    try { await flushSettings(); } catch (e) { $("#errors").replaceChildren(el("li", { textContent: e.message })); }
  }, rerender ? 0 : 350);
}

function bindSetup() {
  for (const id of SIMPLE) $("#" + id).onchange = (e) => {
    cfg[id] = e.target.type === "number" ? +e.target.value : e.target.value;
    save(id === "output_device" || id === "backend");
  };
  $("#positions").oninput = (e) => {
    const v = Number(e.target.value);
    if (Number.isInteger(v) && v >= 1 && v <= 9) { cfg.positions = v; save(); }
  };
  $("#positions").onchange = (e) => {
    const v = Math.max(1, Math.min(9, Math.round(Number(e.target.value)) || 1));
    e.target.value = v;
    cfg.positions = v;
    save();
  };
  $("#input_channel").onchange = (e) => { cfg.input_channel = Math.max(0, e.target.value - 1); save(); };
  $("#fast_level").onchange = (e) => { cfg.fast_level = e.target.checked; save(); };
  $("#autostart").onchange = (e) => { cfg.autostart = e.target.checked; $("#autostart-result").checked = cfg.autostart; save(); };
  $("#autostart-result").onchange = (e) => { cfg.autostart = e.target.checked; $("#autostart").checked = cfg.autostart; save(); };
  $("#capture_device").onchange = (e) => {
    const [kind, ...name] = e.target.value.split(":");
    cfg.capture_loopback = kind === "loop"; cfg.capture_device = name.join(":"); save();
  };
  $("#n_ways").onchange = (e) => { setWays(+e.target.value); save(true); };
  $("#sub_enabled").onchange = (e) => {
    cfg.sub.enabled = e.target.checked;
    if (cfg.sub.enabled && !isPipelineBackend(cfg.backend)) cfg.backend = "camilladsp";
    if (cfg.sub.enabled && !cfg.sub.device) cfg.sub.channel = Math.max(...cfg.speakers.flatMap((s) => s.channels)) + 1;
    save(true);
  };
  $("#sub_device").onchange = (e) => { cfg.sub.device = e.target.value; cfg.sub.channel = 0; $("#sub_enabled").onchange({ target: { checked: true } }); };
  $("#sub_channel").onchange = (e) => { cfg.sub.channel = +e.target.value; save(); };
  $("#sub_crossover").onchange = (e) => { cfg.sub.crossover = +e.target.value; save(); };
  $("#sub_uncertainty").onchange = (e) => {
    const raw = e.target.value.trim();
    cfg.sub.timing_uncertainty_ms = raw === "" ? null : Math.max(0, Math.min(5, +raw || 0));
    if (cfg.sub.timing_uncertainty_ms !== null) e.target.value = cfg.sub.timing_uncertainty_ms;
    save();
  };
  $("#sub_auto_crossover").onchange = (e) => {
    cfg.sub.auto_crossover = e.target.checked;
    $("#sub_crossover").disabled = cfg.sub.auto_crossover;
    save();
  };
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
const TARGET_PRESETS = { "0,0": "Flat", "-0.5,0": "Slight downward tilt", "-0.8,3": "Balanced", "-1,6": "Warm" };

function analyzeTarget(t) {
  const valid = (t.points || [])
    .filter((p) => Array.isArray(p) && p.length >= 2 && Number(p[0]) > 0 && Number.isFinite(Number(p[1])))
    .map((p) => [Number(p[0]), Number(p[1])])
    .sort((a, b) => a[0] - b[0]);
  const pf = [], pg = [];
  for (const [fq, g] of valid) {
    if (pf.length && Math.abs(fq - pf[pf.length - 1]) <= 1e-12) pg[pg.length - 1].push(g);
    else { pf.push(fq); pg.push([g]); }
  }
  const vals = pg.map((arr) => arr.reduce((a, b) => a + b, 0) / arr.length);
  const hasCustom = pf.length >= 2;
  const interpLog = (fq) => {
    if (!hasCustom) return 0;
    const lx = Math.log(fq);
    if (lx <= Math.log(pf[0])) return vals[0];
    if (lx >= Math.log(pf[pf.length - 1])) return vals[vals.length - 1];
    let i = 0;
    while (i < pf.length - 2 && Math.log(pf[i + 1]) < lx) i++;
    const x0 = Math.log(pf[i]), x1 = Math.log(pf[i + 1]);
    return vals[i] + ((lx - x0) / (x1 - x0)) * (vals[i + 1] - vals[i]);
  };
  let hasCustomHf = false;
  if (hasCustom) {
    const hfProbes = [600, 20000, ...pf.filter((fq) => fq > 600 && fq < 20000)];
    const hfNonZero = hfProbes.some((fq) => Math.abs(interpLog(fq)) > 1e-6);
    const ancProbes = [300, 20000, ...pf.filter((fq) => fq > 300 && fq < 20000)];
    const ancVals = ancProbes.map(interpLog);
    const ancVaries = Math.max(...ancVals) - Math.min(...ancVals) > 1e-6;
    hasCustomHf = hfNonZero && ancVaries;
  }
  const natReq = !!t.natural_hf;
  return {
    count: valid.length,
    hasCustom,
    hasCustomHf,
    natReq,
    natActive: natReq && !hasCustomHf,
    natBypassed: natReq && hasCustomHf,
  };
}

function renderTargetStatus() {
  const t = cfg.target;
  const info = analyzeTarget(t);
  const key = `${t.tilt},${t.bass_boost}`;
  const presetName = TARGET_PRESETS[key];
  const tiltStr = `${t.tilt >= 0 ? "+" : ""}${t.tilt} dB/oct`;
  const bassStr = `${t.bass_boost >= 0 ? "+" : ""}${t.bass_boost} dB` + (t.bass_boost ? ` below ${t.bass_freq} Hz` : "");
  const baseLabel = presetName ? `${presetName} (tilt ${tiltStr}, bass ${bassStr})` : `Tilt ${tiltStr}, bass ${bassStr}`;
  let text = "";
  if (info.natBypassed) {
    text = `Active target: ${baseLabel} + Custom curve (${info.count} points). Natural Treble is bypassed while custom points modify frequencies above 600 Hz — clear custom points to use Natural Treble.`;
  } else if (info.natActive && info.hasCustom) {
    text = `Active target: ${baseLabel} + Custom curve (${info.count} points, ≤600 Hz) + Bounded Natural Treble (>600 Hz, −3/+2 dB cap).`;
  } else if (info.natActive) {
    text = `Active target: ${baseLabel} + Bounded Natural Treble (>600 Hz, −3/+2 dB cap).`;
  } else if (info.hasCustom) {
    text = `Active target: ${baseLabel} + Custom curve (${info.count} points).`;
  } else if (t.tilt || t.bass_boost) {
    text = `Active target: ${baseLabel}. Tilt and bass shelf remain active with Natural Treble off and no custom curve.`;
  } else {
    text = "Active target: Flat (0 dB/oct, bass +0 dB). Natural Treble is off and no custom curve is set.";
  }
  if (info.count === 1) text += " (1 custom point entered — enter at least 2 distinct frequencies to take effect.)";
  const box = $("#target-active");
  box.textContent = text;
  box.className = "target-status" + (info.natBypassed ? " warn" : "");
  const badge = $("#points-badge");
  if (info.natBypassed) badge.textContent = `(${info.count} points active — overrides Natural Treble)`;
  else if (info.hasCustom) badge.textContent = `(${info.count} points active)`;
  else if (info.count === 1) badge.textContent = "(1 point — needs at least 2)";
  else badge.textContent = "(empty)";
  badge.className = info.natBypassed ? "bad" : "muted";
  $("#points-clear").disabled = !(t.points && t.points.length) && !$("#points").value.trim();
  $("#preset").value = !info.hasCustom && [...$("#preset").options].some((o) => o.value === key) ? key : "";
}

function renderTarget() {
  const t = cfg.target;
  for (const [id, unit] of Object.entries(SLIDERS)) { $("#" + id).value = t[id]; $(`#${id}-o`).textContent = t[id] + unit; }
  $("#f_min").value = t.f_min || ""; $("#f_max").value = t.f_max || "";
  $("#natural_hf").checked = !!t.natural_hf;
  $("#points").value = (t.points || []).map((p) => p.join(" ")).join("\n");
  renderTargetStatus();
}

function parsePoints(text) {
  return text.split("\n").map((l) => l.trim().split(/[\s,;]+/).map(Number))
    .filter((p) => p.length >= 2 && p[0] > 0 && isFinite(p[1])).map((p) => [p[0], p[1]]);
}

function bindTarget() {
  for (const id of Object.keys(SLIDERS)) $("#" + id).oninput = (e) => { cfg.target[id] = +e.target.value; renderTarget(); save(); };
  for (const id of ["f_min", "f_max"]) $("#" + id).onchange = (e) => { cfg.target[id] = +e.target.value || null; save(); };
  $("#natural_hf").onchange = (e) => { cfg.target.natural_hf = e.target.checked; renderTargetStatus(); save(); };
  $("#preset").onchange = (e) => {
    if (!e.target.value) return;
    [cfg.target.tilt, cfg.target.bass_boost] = e.target.value.split(",").map(Number);
    renderTarget(); save();
  };
  $("#points").oninput = (e) => { cfg.target.points = parsePoints(e.target.value); renderTargetStatus(); save(); };
  $("#points").onchange = (e) => { cfg.target.points = parsePoints(e.target.value); renderTarget(); save(); };
  $("#points-clear").onclick = async () => {
    cfg.target.points = [];
    renderTarget();
    unsaved = true;
    try { await flushSettings(); } catch (e) { $("#errors").replaceChildren(el("li", { textContent: e.message })); }
  };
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

function chart(title, freq, series, range, bands = []) {
  const W = 900, H = 320, L = 38, R = 10, T = 8, B = 24;
  const vals = [
    ...series.flatMap((s) => s.data.filter((v, i) => v != null && freq[i] >= 30 && freq[i] <= 16000)),
    ...bands.flatMap((b) => [...b.lo, ...b.hi].filter((v, idx) => {
      const i = idx % freq.length;
      return v != null && freq[i] >= 30 && freq[i] <= 16000;
    })),
  ];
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
  for (const b of bands) {
    let i = 0;
    while (i < freq.length) {
      while (i < freq.length && (b.lo[i] == null || b.hi[i] == null)) i++;
      if (i >= freq.length) break;
      const start = i;
      while (i < freq.length && b.lo[i] != null && b.hi[i] != null) i++;
      const end = i - 1;
      if (end > start) {
        let d = "";
        for (let k = start; k <= end; k++) d += (k === start ? "M" : "L") + x(freq[k]).toFixed(1) + " " + y(b.hi[k]).toFixed(1);
        for (let k = end; k >= start; k--) d += "L" + x(freq[k]).toFixed(1) + " " + y(b.lo[k]).toFixed(1);
        d += "Z";
        g.append(svg("path", { d, fill: b.color, "fill-opacity": "0.16", stroke: b.color,
          "stroke-opacity": "0.35", "stroke-width": "1", "clip-path": `url(#${clip})` }));
      }
    }
  }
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
    const items = [
      ...series.filter((s) => s.data[i] != null).map((s) =>
        el("div", {}, el("i", { style: `background:${s.color}` }), s.name, el("span", { textContent: s.data[i].toFixed(1) + " dB" }))),
      ...bands.filter((b) => b.lo[i] != null && b.hi[i] != null).map((b) =>
        el("div", {}, el("i", { className: "band", style: `background:${b.color}` }), b.name,
          el("span", { textContent: `${b.lo[i].toFixed(1)} to ${b.hi[i].toFixed(1)} dB` }))),
    ];
    tip.replaceChildren(el("b", { textContent: fmtHz(freq[i]) }), ...items);
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - tw - 8) + "px";
    tip.style.top = e.clientY + 14 + "px";
  };
  g.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; };
  const legend = el("div", { className: "legend" },
    ...series.filter((s) => !s.hide).map((s) =>
      el("span", {}, el("i", { className: s.dash ? "dash" : "", style: `border-color:${s.color}` }), s.name)),
    ...bands.filter((b) => !b.hide).map((b) =>
      el("span", {}, el("i", { className: "band", style: `background:${b.color};border-color:${b.color}` }), b.name)));
  return el("div", { className: "chart" }, el("h4", { textContent: title }), legend, g);
}

const WAY_COLORS = ["var(--s1)", "var(--s3)", "var(--s2)"];

function sweepDetails(title, sweeps) {
  const box = el("details", {}, el("summary", {textContent: title}));
  const first = sweeps?.[0];
  if (first?.mode === "fixed") box.append(el("p", {textContent: "Temporary engines · Fixed test level"}));
  if (first?.mode === "live") box.append(el("p", {textContent:
    `Running engines ${first.pids.join(" / ")} · Playback ${first.volume_db.toFixed(1)} dB · ${first.backend === "rust" ? "Rust" : "Python"} timing check`}));
  (sweeps || []).forEach((s, i) => {
    const name = D.curves[i]?.name || "Sweep";
    const rows = s.trace || [];
    const gaps = rows.map(r => r.buffer_difference_ms).filter(Number.isFinite);
    const span = gaps.length ? ` · Buffer difference ${Math.min(...gaps).toFixed(2)} to ${Math.max(...gaps).toFixed(2)} ms` : "";
    const level = Number.isFinite(s.sweep_peak_dbfs) ? ` · Sweep peak before correction ${s.sweep_peak_dbfs.toFixed(1)} dBFS` : "";
    box.append(el("p", {textContent: name + level + span + (Number.isFinite(s.peak_minus_anchor_ms)
      ? ` · Strongest peak minus recording reference ${s.peak_minus_anchor_ms.toFixed(2)} ms` : "")}));
    if (s.ready) box.append(el("p", {textContent:
      (Number.isFinite(s.ready.wait_s) ? `Waited ${s.ready.wait_s.toFixed(1)} s · ` : "") +
      (s.ready.reused_samples ? `${s.ready.reused_samples} recent readings reused · ` : "") +
      `Start gap ${s.ready.buffer_difference_ms.toFixed(2)} ms · Impulse signal-to-noise ratio ${s.ir_snr_db.toFixed(1)} dB`}));
    if (s.audio_io?.io_backend === "rust-wasapi") {
      const io = s.audio_io;
      const flags = [
        "Rust WASAPI",
        io.mmcss_pro_audio ? "MMCSS Pro Audio" : null,
        io.in_raw_mode && io.out_raw_mode ? "Raw mode" : null,
        `Buffers ${io.in_buf_frames}/${io.out_buf_frames} frames`,
      ].filter(Boolean).join(" · ");
      box.append(el("p", {className: "muted", textContent: flags}));
    }
    if (gaps.length && Math.max(...gaps) - Math.min(...gaps) > 2)
      box.append(el("p", {className: "bad", textContent:
        "Buffer difference varied by more than 2 ms during this recording. Check repeatability before adjusting delay."}));
    if (s.quality?.warnings?.length) {
      for (const w of s.quality.warnings) box.append(el("p", {className: "bad", textContent: w}));
    }
    if (!rows.length) return;
    const line = (tag, values) => el("tr", {}, ...values.map(textContent => el(tag, {textContent})));
    const table = el("table", {}, line("th", ["Time (s)", "Speakers (samples / ppm)", "Sub (samples / ppm)", "Gap (ms)"]));
    for (const r of rows) {
      const output = i => r.outputs ? `${r.outputs[i].samples} / ${r.outputs[i].rate_ppm.toFixed(1)}` : "Unavailable";
      table.append(line("td", [r.elapsed_s.toFixed(2), output(0), output(1), r.buffer_difference_ms?.toFixed(2) ?? "—"]));
    }
    box.append(el("div", {className: "scroll"}, table));
  });
  if (!sweeps?.length) box.append(el("p", {textContent: "No sweep timing recorded."}));
  else box.append(el("p", {className: "muted", textContent:
    "Gap is the subwoofer buffer minus the speaker buffer. The recording reference locates the impulse response. Neither measures acoustic delay between DACs."}));
  return box;
}

function verificationSummary(report, title) {
  const box = el("section", {}, el("h3", {textContent: title}));
  const line = (tag, values) => el("tr", {}, ...values.map(textContent => el(tag, {textContent})));
  const scroll = table => el("div", {className: "scroll"}, table);
  const number = x => Number.isFinite(x) ? x.toFixed(2) : "—";
  const signed = x => (x > 0 ? "+" : "") + number(x);
  const pair = x => x ? number(x.rms) + " / " + signed(x.mean) : "—";
  const table = el("table", {}, line("th", ["Channel", "Bass", "Treble", "Main Δ (dB)", "Sub Δ time", "Sub Δ level", "Fit", "Engine"]));
  const detail = el("details", {}, el("summary", {textContent: "Accuracy, fit and event details"}),
    el("p", {className: "muted", textContent:
      "Cells show RMS / signed mean in dB. Raw retains level changes. Normalized uses a single 200–5000 Hz offset per channel. Design error compares prediction with target."}));
  for (const r of report.channels) {
    const fit = r.fit, engine = r.engine;
    const reliable = fit && fit.confidence !== "low" && r.validity !== "invalid";
    const rms = b => number(r.bands[b].prediction?.normalized?.rms);
    const status = engine.events.length ? [...new Set(engine.events.map(e =>
      e.phase === "boundary" ? "near bass boundary" : e.phase + " bass"))].join(", ") : engine.status;
    table.append(line("td", [r.name, rms("40-200"), rms("1500-16000"),
      signed(r.validity === "invalid" ? null : fit ? fit.main_db : -r.normalization_db),
      reliable ? signed(fit.delay_ms) + " ms" : "—", reliable ? signed(fit.relative_db) + " dB" : "—",
      fit ? fit.confidence + " · " + fit.timing : "—", status]));
    detail.append(el("p", {textContent: `${r.name} · Sweep ${r.validity} · Normalization ${signed(r.normalization_db)} dB`}));
    const bands = el("table", {}, line("th", ["Hz", "Bins", "Raw − predicted", "Normalized − predicted",
      "Raw − target", "Normalized − target", "Design error"]));
    for (const [band, v] of Object.entries(r.bands))
      bands.append(line("td", [band, v.bins + "/" + v.total, pair(v.prediction?.raw),
        pair(v.prediction?.normalized), pair(v.target?.raw), pair(v.target?.normalized), pair(v.design_target)]));
    detail.append(scroll(bands));
    if (fit && Number.isFinite(fit.delay_ms)) {
      detail.append(el("p", {textContent:
        `Acoustic fit (${fit.confidence} confidence) · ${signed(fit.delay_ms)} ± ${number(fit.uncertainty_ms)} ms · ` +
        `${signed(fit.relative_db)} ± ${number(fit.uncertainty_db)} dB · Bass correlation ${signed(fit.correlation_ms)} ms · ` +
        `Common alignment ${signed(fit.common_ms)} ms. ${fit.reasons.join(". ")}`}));
    } else if (fit) detail.append(el("p", {textContent: fit.reasons.join(". ")}));
    if (engine.status !== "unavailable") detail.append(el("p", {textContent:
      "Estimated bass playback window " + engine.bass_window_s.map(number).join("–") +
      " s (" + engine.timebase + ")" + (engine.capture_bass_frames
        ? " · Microphone frames " + engine.capture_bass_frames.join("–") : "")}));
    for (const e of engine.events) {
      const slot = e.slot == null ? "" : e.slot ? "Sub · " : "Main · ";
      const frames = Number.isFinite(e.frames) ? " · " + signed(e.frames) + " frames" : "";
      detail.append(el("p", {textContent: slot + e.kind + frames + " · " + e.phase + " bass · " +
        e.interval_s.map(number).join("–") + " s (" + engine.timebase + ")" +
        (e.evidence ? " · " + e.evidence.replaceAll("_", " ") : "")}));
    }
    if (engine.bass_at_risk || engine.reference_at_risk || r.validity === "invalid")
      box.append(el("p", {className: "bad", textContent: r.name + " · Check sweep quality and repeat with stable playback."}));
  }
  box.append(scroll(table), el("p", {className: "muted", textContent:
    "Bass (40–200 Hz) and treble (1.5–16 kHz) show normalized RMS error vs prediction in dB. Main Δ retains level. Positive sub values mean later or louder relative to the main speaker."}));
  if (report.consistent != null) detail.append(el("p", {textContent:
    `Channel spread ${number(report.spread_ms)} ms / ${number(report.spread_db)} dB · ${report.consistent ? "consistent" : "inconsistent"}`}));
  detail.append(el("p", {className: "muted", textContent:
    "Timing estimates depend on the room and microphone position. The ± values estimate fit uncertainty. Acoustic delay alone cannot identify a device clock slip."}));
  for (const msg of report.warnings) box.append(el("p", {className: "bad", textContent: msg}));
  box.append(detail);
  return box;
}

function verificationHistory(charts, plots) {
  const menu = el("select", {}, el("option", {value: "", textContent: "Latest only"}));
  for (const stamp of D.earlier_checks)
    menu.append(el("option", {value: String(stamp), textContent: new Date(stamp / 1000).toLocaleString()}));
  const status = el("div", {className: "muted"});
  charts.append(el("label", {}, "Compare with an earlier check", menu), status);
  const current = D;
  menu.onchange = async () => {
    const stamp = menu.value;
    status.replaceChildren();
    plots();
    if (!stamp) return;
    status.textContent = "Loading earlier check…";
    try {
      const response = await fetch("/api/verification/" + stamp);
      if (!response.ok) throw new Error();
      const check = await response.json();
      if (current !== D || stamp !== menu.value) return;
      status.replaceChildren();
      plots(check);
      if (check.verification_report) status.append(verificationSummary(check.verification_report, "Earlier check"));
      D.curves.forEach((c, i) => {
        const changes = D.freq.flatMap((f, j) => f >= 40 && f <= 200 &&
          Number.isFinite(c.verified?.[j]) && Number.isFinite(check.curves[i]?.[j])
          ? [{f, delta: c.verified[j] - check.curves[i][j]}] : []);
        if (!changes.length) return;
        const peak = changes.reduce((a, b) => Math.abs(a.delta) > Math.abs(b.delta) ? a : b);
        const rms = Math.sqrt(changes.reduce((s, v) => s + v.delta ** 2, 0) / changes.length);
        status.append(el("p", {textContent: `${c.name} · 40–200 Hz difference ${rms.toFixed(2)} dB RMS · Largest change ${peak.delta > 0 ? "+" : ""}${peak.delta.toFixed(2)} dB at ${peak.f.toFixed(1)} Hz`}));
      });
      if (check.repeatability?.length) {
        for (const rep of check.repeatability) {
          const bands = (rep.bands || [])
            .filter((b) => b.lag_ms != null && b.corr >= 0.4)
            .map((b) => `${b.band}: ${b.lag_ms >= 0 ? "+" : ""}${b.lag_ms.toFixed(2)} ms (r=${b.corr.toFixed(2)})`)
            .join(" · ");
          if (rep.warning) {
            const cls = rep.classification === "uniform_shift" ? "muted" : "bad";
            status.append(el("p", {className: cls, textContent: `${rep.name} timing repeatability: ${rep.warning}`}));
          }
          if (bands) status.append(el("p", {className: "muted", textContent: `${rep.name} band lags (latest vs earlier): ${bands}`}));
        }
      }
      if (D.sub?.device) status.append(sweepDetails("Earlier sweep timing", check.verification_sweeps));
    } catch {
      if (stamp === menu.value) status.textContent = "Could not load this check. Try another recording.";
    }
  };
}

function renderSubAnalysis() {
  const box = $("#sub-analysis");
  const A = D?.sub_analysis;
  box.hidden = !A;
  if (!A) return box.replaceChildren();
  const kids = [
    el("h4", { textContent: "Subwoofer crossover & timing robustness (predicted from measured driver responses)" }),
    el("p", { textContent: A.summary }),
  ];
  if (A.per_speaker?.length) {
    const spkLine = A.per_speaker.map((s) =>
      `${s.name}: nominal min sum ${s.nominal_sum_db >= 0 ? "+" : ""}${s.nominal_sum_db.toFixed(1)} dB, ` +
      `worst-case ${s.worst_sum_db >= 0 ? "+" : ""}${s.worst_sum_db.toFixed(1)} dB` +
      (A.uncertainty_ms > 0 ? ` (spread ${s.spread_db.toFixed(2)} dB)` : "")
    ).join(" · ");
    kids.push(el("p", { className: "muted", textContent: "Evaluated per speaker: " + spkLine }));
  }
  if (A.alternative_polarity) {
    const alt = A.alternative_polarity;
    kids.push(el("p", {
      className: "muted",
      textContent: `Alternative (${alt.invert ? "inverted" : "normal"} polarity, ${alt.delay_ms.toFixed(2)} ms): ` +
        `nominal ${alt.nominal_rms_db.toFixed(2)} dB RMS, worst-case ${alt.worst_rms_db.toFixed(2)} dB RMS, ` +
        `worst sum ${alt.min_sum_db >= 0 ? "+" : ""}${alt.min_sum_db.toFixed(1)} dB.`,
    }));
  }
  if (A.candidates?.length > 1) {
    const table = el("table", {},
      el("tr", {}, ...["Crossover", "Delay", "Polarity", "Weighted RMS", "Worst RMS", "Worst dip", "Worst sum", "Spread", ""].map(
        (h) => el("th", { textContent: h }))),
      ...A.candidates.map((c) => {
        const active = Math.abs(c.crossover_hz - A.crossover_hz) < 0.5;
        const rec = Math.abs(c.crossover_hz - A.recommended_crossover_hz) < 0.5;
        const cls = [active ? "active" : "", rec ? "rec" : ""].filter(Boolean).join(" ");
        const btn = active
          ? el("span", { className: "muted", textContent: A.auto_crossover ? "Auto" : "Selected" })
          : el("button", {
              type: "button",
              textContent: "Preview",
              title: "Preview this crossover frequency without applying it yet",
              onclick: () => { cfg.sub.crossover = c.crossover_hz; cfg.sub.auto_crossover = false; save(true); },
            });
        return el("tr", { className: cls },
          el("td", { className: "num", textContent: `${c.crossover_hz} Hz` }),
          el("td", { className: "num", textContent: `${c.delay_ms.toFixed(2)} ms` }),
          el("td", { textContent: c.invert ? "inverted" : "normal" }),
          el("td", { className: "num", textContent: `${c.weighted_rms_db.toFixed(2)} dB` }),
          el("td", { className: "num", textContent: `${c.worst_rms_db.toFixed(2)} dB` }),
          el("td", { className: "num", textContent: `${c.worst_dip_db >= 0 ? "+" : ""}${c.worst_dip_db.toFixed(1)} dB` }),
          el("td", { className: "num", textContent: `${c.worst_sum_db >= 0 ? "+" : ""}${c.worst_sum_db.toFixed(1)} dB` }),
          el("td", { className: "num", textContent: `${c.fragility_db.toFixed(2)} dB` }),
          el("td", {}, btn));
      }));
    kids.push(el("details", {},
      el("summary", { textContent: `Compare candidate crossovers (${A.candidates.length} frequencies · preview only, press Apply to use)` }),
      el("div", { className: "scroll" }, table)));
  }
  box.replaceChildren(...kids);
}

function renderQuality() {
  const box = $("#quality-info");
  const Q = D?.quality;
  const show = !!(Q && Q.status !== "good" && Q.issues?.length);
  box.hidden = !show;
  if (!show) return box.replaceChildren();
  const title = Q.excluded_positions?.length
    ? `Measurement quality: excluded position(s) ${Q.excluded_positions.join(", ")} of ${Q.n_positions}`
    : "Measurement quality notes";
  box.replaceChildren(
    el("strong", { textContent: title }),
    ...Q.issues.map((msg) => el("p", { textContent: msg })),
  );
}

function renderResult() {
  $("#result").hidden = !D;
  if (!D) return;
  $("#dual-timing").hidden = !D.sub?.device;
  const sweeps = D.dual_output_timing || [];
  const arrivals = D.quality?.arrivals_ms || [];
  const arrLine = arrivals.length
    ? [el("p", {
        className: "muted",
        textContent: "Direct speaker arrivals (midband): " + arrivals.map((a) =>
          `${a.speaker} ${a.arrival_ms.toFixed(2)} ms (delay ${(a.delay_samples * 1000 / D.fs).toFixed(2)} ms)`
        ).join(" · "),
      })]
    : [];
  $("#sweep-timing").replaceChildren(
    ...(sweeps.length ? [el("strong", { textContent: "Acoustic timing measured by microphone (subwoofer calibration)" })] : []),
    ...sweeps.map((t) => el("p", {
      textContent: `Position ${t.position}` +
        (t.continuous ? ` · Running engines ${(t.pids || []).join(" / ")} (no restart)` : "") +
        ` · Measured offset ${t.raw_offset_ms.toFixed(2)} ms · After buffer compensation ${t.adjusted_offset_ms.toFixed(2)} ms · Buffer difference changed by ${t.relative_buffer_change_ms.toFixed(2)} ms`
    })),
    ...arrLine);
  renderQuality();
  const charts = $("#charts");
  charts.replaceChildren();
  const uncSpan = D.sub_analysis?.uncertainty_ms > 0
    ? (D.sub_analysis.offsets_ms?.slice(-1)[0] ?? D.sub_analysis.uncertainty_ms) : 0;
  charts.append(el("p", {className: "muted", textContent: D.verified_at
    ? `Last microphone check (measured) for these settings · ${new Date(D.verified_at * 1000).toLocaleString()}`
    : "Prediction only for these settings (no microphone check yet). Choose Measure result again to check with the microphone."}));
  const responses = el("div");
  function plots(earlier) {
    responses.replaceChildren();
    D.curves.forEach((c, i) => {
      const series = [{ name: D.sub ? "Before EQ (combined estimate)" : "Before (measured)", color: "var(--s2)", data: c.measured, width: 1.5 }];
      series.push({ name: "After (predicted)", color: "var(--s3)", data: c.predicted, dash: !!c.verified });
      if (earlier) series.push({ name: "Earlier check (measured)", color: "#a366cf", data: earlier.curves[i] });
      if (c.verified) series.push({ name: "Latest check (measured)", color: "var(--s1)", data: c.verified });
      series.push({ name: "Target", color: "var(--ink)", data: D.target, dash: true, width: 1.5 });
      const bands = c.predicted_min && c.predicted_max
        ? [{ name: `Predicted timing range (±${uncSpan} ms)`, color: "var(--s3)", lo: c.predicted_min, hi: c.predicted_max }] : [];
      responses.append(chart(`${c.name}: frequency response (dB)`, D.freq, series, c.range, bands));
    });
  }
  if (D.verification_report) charts.append(verificationSummary(D.verification_report, "Verification"));
  if (D.verified_at && D.sub?.device) charts.append(sweepDetails("Latest sweep timing", D.verification_sweeps));
  if (D.earlier_checks?.length) verificationHistory(charts, plots);
  charts.append(responses);
  plots();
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
  for (const c of D.curves) if (c.bass) {
    const bands = c.bass.sum_min && c.bass.sum_max
      ? [{ name: `Sum timing range (±${uncSpan} ms)`, color: "var(--ink)", lo: c.bass.sum_min, hi: c.bass.sum_max }] : [];
    charts.append(chart(`${c.name}: subwoofer crossover (dB)`, D.freq, [
      { name: "Subwoofer", color: "var(--s1)", data: c.bass.sub },
      { name: "Speaker", color: "var(--s2)", data: c.bass.speaker },
      { name: "Sum (predicted)", color: "var(--ink)", data: c.bass.sum || c.measured, width: 1.5 }], null, bands));
  }
  renderSubAnalysis();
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
    el("td", { textContent: D.sub.name }),
    el("td", { textContent: [D.sub.crossover ? `${D.sub.crossover} Hz` : "", D.sub.device || ""].filter(Boolean).join(" · ") }),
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
  if (!force && document.activeElement?.matches("#adjust input[type=number]")) return;  // (not while typing in it)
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
  box.replaceChildren(el("tr", {}, ...["", "Level (dB)", "Delay (ms)", "Flip polarity", "Automatic settings", ""].map((h) => el("th", { textContent: h }))), ...rows);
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
  const typing = !!document.activeElement?.matches("#saved-list input");  // (not while a name is typed)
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
  const timing = P?.timing;
  const live = $("#live-timing");
  if (timing) {
    const history = timing.history;
    const rateSaturated = timing.uptime_s >= 30 && timing.outputs.some((o) => Math.abs(o.rate_ppm) >= 2000);
    const isNativeRust = P?.engine_backend === "rust" || timing.engine_backend === "rust";
    const status = rateSaturated ? "Playback rate adjustment saturated — recovering sync"
      : timing.buffers_settled ? "Buffers ready for verification"
      : !history ? "Collecting buffer readings"
      : Math.abs(timing.buffer_difference_ms) > 0.75 ? "Waiting for the buffer gap to narrow"
      : "Checking buffer and rate stability";
    live.replaceChildren(el("strong", {className: rateSaturated ? "bad" : "", textContent: status}), ...timing.outputs.map((output, i) => {
      const fmt = P?.engines?.[i]?.format ? ` · ${P.engines[i].format}` : "";
      const saved = P?.engines?.[i]?.saved_ppm;
      const startup = isNativeRust && Number.isFinite(output.startup_seed_ppm)
        ? ` · Started with ${output.startup_seed_ppm.toFixed(2)} ppm` : "";
      const memory = isNativeRust && Number.isFinite(saved)
        ? ` · Saved for next start ${saved.toFixed(2)} ppm` : "";
      const ppm = v => Number.isFinite(v) ? (v >= 0 ? "+" : "") + v.toFixed(2) : "n/a";
      const reserve = isNativeRust && Number.isFinite(output.target_samples)
        ? ` (target ${output.target_samples}, missing frames ${output.missing_frames ?? 0})` : "";
      const hardware = output.clock_valid ? ppm(output.hw_drift_ppm) : "unavailable";
      const pll = Number.isFinite(output.hw_drift_ppm)
        ? ` (HW ${hardware} · P ${ppm(output.phase_trim_ppm)} · I ${ppm(output.integral_trim_ppm)} ppm · ${output.clock_valid ? "PLL locked" : "locking"})`
        : "";
      return el("p", {
        textContent: `${output.device}${fmt} · ${output.samples} samples${reserve} · Rate adjustment ${output.rate_ppm.toFixed(2)} ppm${pll}${startup}${memory}` +
          (history ? ` · Mean ${history.mean_rate_ppm[i].toFixed(2)} ppm over ${history.seconds} s` : "")
      });
    }), el("p", {textContent: `Live buffer difference (subwoofer minus speakers) ${timing.buffer_difference_ms.toFixed(2)} ms`}),
      el("p", {className: "muted", textContent: "Buffer readings exclude TV processing and the time sound takes to reach the microphone."}));
    if (history) live.append(el("p", {textContent:
      `Over the last ${history.seconds} s, 95% of observed buffer differences were within ${history.gap_p95_ms.toFixed(2)} ms` +
      (Number.isFinite(history.gap_rms_ms) ? ` (RMS ${history.gap_rms_ms.toFixed(2)} ms)` : "") +
      `. This history can include startup. Rate adjustments are resampler commands.`}));
    if (history?.long_term) {
      const lt = history.long_term;
      live.append(el("p", {className: "muted", textContent:
        `Long-term post-warmup telemetry (${lt.samples} samples): mean rate diff ${lt.diff_ppm >= 0 ? "+" : ""}${lt.diff_ppm.toFixed(1)} ± ${lt.diff_std_ppm.toFixed(1)} ppm · buffer gap std ${lt.gap_std_ms.toFixed(2)} ms`}));
    }
    if (timing.sync) live.append(el("p", {textContent:
      `Rust · Smoothed rate difference (subwoofer minus speakers) ${timing.sync.differential_ppm.toFixed(1)} ppm · Tracking for ${Math.round(timing.sync.seconds)} s`}));
    live.append(el("p", {className: "muted", textContent: timing.buffers_settled
      ? "Current readings meet the sweep start criteria."
      : "Current readings are outside the sweep start criteria. Playback continues."}));
  } else {
    live.textContent = "Live readings are available when both outputs are running.";
  }
  const canTurnOn = !busy && !acting && !S.demo && S.errors.length === 0 && (
    (P && !P.enabled) || (S.has_design && (S.engine === "off" || S.unapplied))
  );
  const backendTag = P?.engine_backend === "rust" ? " · Rust PLL" : "";
  eng.textContent = { on: "Correction on" + backendTag, off: canTurnOn ? "Correction off · Apply" : "Correction off",
    demo: "No audio engine in demo" }[S.engine];
  eng.className = "chip" + (S.engine === "on" ? " on" : "");
  $("#playback").hidden = !P;
  if (P) {
    const down = P.engines.filter((e) => e.status === "waiting");
    const silent = P.engines.filter((e) => e.signal === false);
    const clipped = P.engines.filter((e) => e.clipped > 0);
    if (!P.enabled) {
      eng.textContent = canTurnOn ? "Correction off · Turn on" : "Correction switched off";
      eng.className = "chip bad";
    } else if (down.length) {
      eng.textContent = "Waiting: " + down.map((e) => e.detail || e.device).join("; ");
      eng.className = "chip bad";
    } else if (silent.length) {
      eng.textContent = "TV App: " + silent[0].detail;
      eng.className = "chip bad";
    } else if (clipped.length) {
      eng.textContent = "Correction on · Clipped";
      eng.className = "chip bad";
    } else if (timing && timing.uptime_s >= 30 && timing.outputs.some((o) => Math.abs(o.rate_ppm) >= 2000)) {
      eng.textContent = "Correction on · Sync recovering";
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
  const hasClipped = P && P.engines.some((e) => e.clipped > 0);
  eng.title = canTurnOn ? (P && !P.enabled && !S.unapplied ? "Click to turn correction on" : "Click to apply correction")
    : (hasClipped ? "Playback engine reported output clipping. Lower the volume slightly." : "");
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
  $("#positions").disabled = busy || acting;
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
    unsaved = false;
    configSave = Promise.resolve();
    cfg = structuredClone(S.cfg);
    renderSetup(); renderTarget(); renderAdjust(true);
  }
  settingsVersion = S.settings_version;
  $("#unapplied").hidden = !S.unapplied || busy;
  const mode = $("#verify-mode");
  mode.hidden = !S.cfg.sub?.enabled || !S.cfg.sub.device || S.demo || !isPipelineBackend(S.cfg.backend);
  const fixed = $("#verify-fixed");
  fixed.hidden = mode.hidden || S.unapplied || !S.cfg.correction || S.cfg.capture_loopback;
  fixed.disabled = $("#verify").disabled || !P?.enabled || P.mute || P.source !== "pc" ||
    P.engines.some(e => e.status !== "running");
  const ceiling = P && Number.isFinite(P.volume) ? ` (up to ${(P.volume - 3).toFixed(1)} dBFS before correction)` : "";
  const enginesLive = P && P.enabled && !P.mute && P.source === "pc" && !S.cfg.capture_loopback &&
    P.volume >= -50 && P.engine_backend === S.cfg.backend && S.cfg.capture_device &&
    P.engines.length === 2 && P.engines.every((e) => e.status === "running") &&
    P.engines[0].device === S.cfg.output_device && P.engines[1].device === S.cfg.sub.device;
  mode.textContent = S.cfg.backend === "rust" && !S.cfg.capture_loopback && !enginesLive
    ? "Live verification is unavailable. Apply Native Rust, select PC, unmute and check the output devices and volume."
    : (S.unapplied || !S.cfg.correction)
    ? (enginesLive
        ? `Pause other audio. Measure result again tests these unapplied settings in memory on your running engines at your volume${ceiling} without restarting them.`
        : "Checking an unapplied design uses temporary engines and interrupts playback.")
    : `Pause other audio. Measure result again keeps both PC engines running at your volume${ceiling}. Lowering volume or muting stops it.` +
      (fixed.hidden ? "" : " The fixed check briefly restarts playback and can be louder. Both checks respect test limits.");
  renderSaved();
  if (S.design_version !== version) {
    version = S.design_version;
    const requested = version;
    fetch("/api/design").then((r) => r.json()).then((d) => {
      if (requested === version) { D = d; renderResult(); }
    });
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
  const starting = path === "/api/run";
  const needsFlush = starting || path === "/api/apply" || path === "/api/bypass";
  return async () => {
    if (pendingMsg || starting) {
      acting = true;
      savedKey = null;
      if (msgEl) $(msgEl).textContent = pendingMsg;
      if (S) update(S);
    }
    try {
      if (needsFlush) {
        await flushSettings();
        if (starting && S.errors.length) throw new Error(S.errors[0]);
      }
      const r = await post(path, body ? body() : {});
      if (msgEl) $(msgEl).textContent = r.message || "";
    } catch (e) {
      if (msgEl) $(msgEl).textContent = e.message;
      else alert(e.message);
    } finally {
      if (pendingMsg || starting) {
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
  $("#verify-fixed").onclick = () => {
    if (confirm("Pause all other audio and silence notifications first. Temporary engines will play at a different volume. The sweep can reach −24 dBFS before correction, subject to your test limits. Other PC sounds also pass through these engines. Use Stop to cancel. Continue?"))
      return act("/api/run", () => ({ action: "verify_fixed" }))();
  };
  $("#cancel").onclick = () => {
    $("#cancel").disabled = true;
    $("#job-msg").textContent = "Stopping…";
    act("/api/cancel")();
  };
  window.addEventListener("keydown", (e) => {
    if (!S || !S.job.running || $("#cancel").disabled) return;
    const tag = (document.activeElement || {}).tagName;
    if (e.key === "Escape" || (e.code === "Space" && !S.job.prompt && !["INPUT", "TEXTAREA", "SELECT"].includes(tag))) {
      e.preventDefault();
      $("#cancel").click();
    }
  });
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
