const byId = (id) => document.getElementById(id);
const controls = ["viewpoint", "seed", "paper", "shadow", "softness"];
const labels = {
  construction: "Construction", contour: "Contour", hatch: "Hatching", crosshatch: "Crosshatching",
  grain: "Grain", smudge: "Smudge", eraser: "Eraser",
};
const state = {
  snapshot: null, redo: [], config: null, view: "canvas", tool: "inspect", busy: false,
  region: null, protect: [], drag: null, layers: new Set(Object.keys(labels)),
};

async function api(path, body) {
  if (globalThis.graphiteTransport) return graphiteTransport.api(path, body);
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: typeof body === "string" ? body : JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error?.message ?? "The editor request failed.");
  return value;
}

function status(message, error = false) {
  byId("status").textContent = message;
  byId("status-dot").classList.toggle("error", error);
}

function canEdit() {
  return state.snapshot !== null && !state.busy;
}

function buttons() {
  byId("generate").disabled = state.busy;
  byId("reset-demo").disabled = state.busy;
  byId("import-button").disabled = state.busy;
  byId("undo").disabled = !canEdit() || !state.snapshot.parent;
  byId("redo").disabled = !canEdit() || state.redo.length === 0;
  byId("apply-redraw").disabled = !canEdit() || !state.region;
  byId("apply-stroke").disabled = !canEdit() || !byId("stroke-select").value;
  byId("delete-stroke").disabled = byId("apply-stroke").disabled;
  byId("sheet").classList.toggle("busy", state.busy);
}

async function work(label, task) {
  if (state.busy) return;
  state.busy = true;
  buttons();
  status(label);
  try {
    await task();
  } catch (error) {
    status(error.message, true);
  } finally {
    state.busy = false;
    buttons();
  }
}

function url(operation, params) {
  return `/api/snapshot/${state.snapshot.id}/${operation}?${new URLSearchParams(params)}`;
}

const imageRequests = new Map();
function image(id, params) {
  const el = byId(id);
  if (globalThis.graphiteTransport) {
    const snapshot = state.snapshot.id;
    const key = JSON.stringify([snapshot, params]);
    if (imageRequests.get(id) === key) return;
    imageRequests.set(id, key);
    graphiteTransport.asset(snapshot, "image", params).then(blob => {
      if (imageRequests.get(id) !== key) return;
      const old = el.getAttribute("src");
      el.src = URL.createObjectURL(blob);
      if (old?.startsWith("blob:")) URL.revokeObjectURL(old);
    }).catch(error => {
      if (imageRequests.get(id) === key) { imageRequests.delete(id); status(error.message, true); }
    });
    return;
  }
  const src = url("image", params);
  if (el.getAttribute("src") !== src) el.src = src;
}

function refreshImage() {
  if (!state.snapshot) return;
  const params = { w: 960, h: 768, medium: byId("medium").value };
  if (state.view === "canvas") {
    params.layers = [...state.layers].join(",");
    image("canvas-image", params);
  }
  if (state.view === "replay") {
    image("rough-image", { ...params, layers: "construction" });
    const slider = byId("frame");
    const ticks = state.snapshot.strokes.map((stroke) => stroke.frame);
    const end = Math.max(0, ...ticks);
    const index = Number(slider.value);
    if (index === Number(slider.max)) {
      image("replay-image", params);
      byId("replay-caption").textContent = "Final drawing";
    } else {
      const frame = Math.round(index * end / Number(slider.max));
      image("replay-image", { ...params, frame });
      byId("replay-caption").textContent = `Frame ${frame.toLocaleString()}`;
    }
  }
  if (state.view === "print") {
    const w = Number(byId("print-size").value);
    image("print-image", { w: 960, h: 768 });
    if (!globalThis.graphiteTransport) byId("download").href = url("export", {
      format: byId("format").value, w, h: Math.round(w * .8), dpi: byId("dpi").value,
    });
  }
}

function titleFor(scene) {
  if (scene.atmosphere === "moon") return "Moonlit study";
  const names = [...new Set(scene.subjects.map((item) => item.kind))];
  return names.length === 1 ? `${names[0][0].toUpperCase()}${names[0].slice(1)} study` : "Pencil study";
}

function selectStroke() {
  const id = byId("stroke-select").value;
  const selected = state.snapshot?.strokes.find((stroke) => stroke.id === id);
  if (selected) byId("stroke-pressure").value = selected.pressure;
  buttons();
}

function hydrate(snapshot, resetControls = false) {
  const existing = byId("stroke-select").value;
  state.snapshot = snapshot;
  if (resetControls) {
    byId("prompt").value = snapshot.scene.prompt;
    for (const name of controls) {
      const value = snapshot.scene[name === "viewpoint" ? "view" : name];
      const element = byId(name);
      if (name === "shadow" && ![...element.options].some((item) => Number(item.value) === value)) {
        element.add(new Option(`${value}°`, value));
      }
      element.value = value;
    }
    byId("softness-label").value = `${Math.round(snapshot.scene.softness * 100)}%`;
  }
  byId("drawing-title").textContent = titleFor(snapshot.scene);
  byId("mark-count").textContent = `${snapshot.strokes.length.toLocaleString()} marks`;
  byId("engine-label").textContent = snapshot.engine === "reference" ? "Reference engine" : "Learned engine";
  byId("stroke-select").replaceChildren(...snapshot.strokes.map((stroke) =>
    new Option(`${labels[stroke.layer]} · ${stroke.id}`, stroke.id)));
  if (snapshot.strokes.some((stroke) => stroke.id === existing)) byId("stroke-select").value = existing;
  selectStroke();
  try { if (!globalThis.graphiteTransport) localStorage.setItem("graphite-snapshot", snapshot.id); } catch { /* The editor also works without browser storage. */ }
  refreshImage();
}

function clear() {
  state.region = null;
  state.protect = [];
  state.drag = null;
  refreshOverlay();
}

function setTool(tool) {
  state.tool = tool;
  byId("sheet").dataset.tool = tool;
  for (const item of document.querySelectorAll("[data-tool]")) {
    if (!(item instanceof HTMLButtonElement)) continue;
    const active = item.dataset.tool === tool;
    item.classList.toggle("active", active);
    item.setAttribute("aria-pressed", active);
  }
  byId("tool-help").textContent = {
    inspect: "Select a tool to edit the drawing.",
    region: "Drag a rectangle around the area you want to redraw.",
    protect: "Drag a rectangle around an area to keep untouched.",
    eraser: "Drag across marks to lift graphite.",
  }[tool];
}

function overlay(className, x, y, width, height) {
  const node = document.createElement("div");
  node.className = className;
  node.style.left = `${x * 100}%`;
  node.style.top = `${y * 100}%`;
  if (width !== undefined) node.style.width = `${width * 100}%`;
  if (height !== undefined) node.style.height = `${height * 100}%`;
  return node;
}

function rect(start, end) {
  return [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
    Math.max(start[0], end[0]), Math.max(start[1], end[1])];
}

function refreshOverlay() {
  const nodes = [];
  function add(box, type) {
    const [x, y, right, bottom] = box;
    nodes.push(overlay(type, x, y, right - x, bottom - y));
  }
  if (state.region) add(state.region, "rectangle");
  for (const box of state.protect) add(box, "rectangle protect");
  if (state.drag && state.drag.points.length > 0) {
    const start = state.drag.points[0];
    const end = state.drag.points.at(-1);
    if (state.tool === "eraser") {
      for (const [x, y] of state.drag.points) nodes.push(overlay("erase-dot", x, y));
    } else {
      add(rect(start, end), state.tool === "protect" ? "rectangle protect" : "rectangle");
    }
  }
  byId("overlays").replaceChildren(...nodes);
  byId("mask-count").textContent = state.region ? `${state.protect.length} protected` : "No selection";
  buttons();
}

function cursor(ev) {
  const bounds = byId("sheet").getBoundingClientRect();
  const unit = (value) => Math.round(100000 * Math.max(0, Math.min(1, value))) / 100000;
  return [unit((ev.clientX - bounds.left) / bounds.width), unit((ev.clientY - bounds.top) / bounds.height)];
}

function toggleView(view) {
  state.view = view;
  for (const button of document.querySelectorAll("[data-view]")) {
    const active = button.dataset.view === view;
    byId(`${button.dataset.view}-view`).hidden = !active;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", active);
  }
  refreshImage();
}

async function edit(action, data, success) {
  if (!canEdit()) return;
  await work("Applying edit…", async () => {
    const snapshot = await api("/api/edit", { action, id: state.snapshot.id, ...data });
    state.redo = [];
    hydrate(snapshot);
    if (action === "redraw") clear();
    status(success);
  });
}

function coordinateInput(id) {
  const fields = byId(id).value.trim().split(/[\s,]+/).filter(Boolean).map(Number);
  if (fields.length !== 4 || fields.some((v) => !Number.isFinite(v) || v < 0 || v > 1)
      || fields[0] >= fields[2] || fields[1] >= fields[3]) {
    status("Enter four normalized coordinates in left, top, right, bottom order.", true);
    return null;
  }
  return fields;
}

async function generate(demo = false) {
  await work("Generating drawing…", async () => {
    const prompt = demo ? state.config.demo_prompt : byId("prompt").value.trim();
    const values = demo ? { seed: 42 } : {
      seed: Number(byId("seed").value), paper: byId("paper").value, view: byId("viewpoint").value,
      softness: Number(byId("softness").value), shadow: Number(byId("shadow").value),
    };
    hydrate(await api("/api/generate", { prompt, controls: values }), true);
    clear();
    state.redo = [];
    byId("frame").value = byId("frame").max;
    toggleView("canvas");
    status("Drawing ready");
  });
}

function undo() {
  if (!canEdit() || !state.snapshot.parent) return;
  work("Opening previous drawing…", async () => {
    const id = state.snapshot.id;
    hydrate(await api(`/api/snapshot/${state.snapshot.parent}`), true);
    state.redo.push(id);
    clear();
    status("Previous drawing restored");
  });
}

for (const [key, value] of Object.entries(labels)) {
  const label = document.createElement("label");
  const box = document.createElement("input");
  box.type = "checkbox";
  box.checked = true;
  box.addEventListener("change", () => {
    if (box.checked) state.layers.add(key);
    else state.layers.delete(key);
    refreshImage();
  });
  label.append(box, document.createTextNode(value));
  byId("layer-controls").append(label);
}

byId("generation").addEventListener("submit", (ev) => { ev.preventDefault(); generate(); });
byId("reset-demo").addEventListener("click", () => generate(true));
byId("clear-masks").addEventListener("click", clear);
byId("undo").addEventListener("click", undo);
byId("redo").addEventListener("click", () => {
  if (!canEdit() || !state.redo.length) return;
  work("Opening next drawing…", async () => {
    hydrate(await api(`/api/snapshot/${state.redo.at(-1)}`), true);
    state.redo.pop();
    clear();
    status("Edit restored");
  });
});
document.addEventListener("keydown", (event) => {
  if ((event.metaKey || event.ctrlKey) && !event.shiftKey && event.key === "z"
      && !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
    event.preventDefault();
    undo();
  }
});
for (const button of document.querySelectorAll("button[data-tool]")) {
  button.addEventListener("click", () => setTool(button.dataset.tool));
}
for (const button of document.querySelectorAll("[data-view]")) {
  button.addEventListener("click", () => toggleView(button.dataset.view));
}
for (const id of ["medium", "format", "dpi", "print-size"]) byId(id).addEventListener("change", refreshImage);
let frameTimer;
byId("frame").addEventListener("input", () => {
  clearTimeout(frameTimer);
  frameTimer = setTimeout(refreshImage, 90);
});
byId("softness").addEventListener("input", () => {
  byId("softness-label").value = `${Math.round(byId("softness").value * 100)}%`;
});
byId("set-region").addEventListener("click", () => {
  const box = coordinateInput("region-coordinates");
  if (box) state.region = box;
  refreshOverlay();
});
byId("set-protect").addEventListener("click", () => {
  if (state.protect.length >= 12) return status("Use at most 12 keep-out rectangles.", true);
  const box = coordinateInput("protect-coordinates");
  if (box) state.protect.push(box);
  refreshOverlay();
});
const sheet = byId("sheet");
sheet.addEventListener("pointerdown", (event) => {
  if (state.tool === "inspect" || !canEdit() || event.button !== 0) return;
  sheet.setPointerCapture(event.pointerId);
  state.drag = { points: [cursor(event)] };
});
sheet.addEventListener("pointermove", (event) => {
  if (!state.drag) return;
  const point = cursor(event);
  if (state.tool === "eraser") {
    if (state.drag.points.length < 127) state.drag.points.push(point);
  } else {
    state.drag.points[1] = point;
  }
  refreshOverlay();
});
sheet.addEventListener("pointercancel", () => { state.drag = null; refreshOverlay(); });
sheet.addEventListener("pointerup", (event) => {
  if (!state.drag) return;
  const points = [...state.drag.points, cursor(event)];
  state.drag = null;
  const box = rect(points[0], points.at(-1));
  if (state.tool === "eraser") edit("erase", { points }, "Eraser stroke applied");
  else if (box[2] - box[0] > .005 && box[3] - box[1] > .005) {
    if (state.tool === "region") state.region = box;
    if (state.tool === "protect" && state.protect.length < 12) state.protect.push(box);
  }
  refreshOverlay();
});
byId("apply-redraw").addEventListener("click", () => {
  if (!state.region) return;
  edit("redraw", { region: state.region, protect: state.protect, shadow: Number(byId("local-shadow").value),
    detail: Number(byId("local-detail").value) }, "Region redrawn");
});
byId("stroke-select").addEventListener("change", selectStroke);
byId("apply-stroke").addEventListener("click", () => edit("stroke", { mark: byId("stroke-select").value,
  pressure: Number(byId("stroke-pressure").value) }, "Stroke pressure updated"));
byId("delete-stroke").addEventListener("click", () => edit("stroke", { mark: byId("stroke-select").value,
  delete: true }, "Stroke removed"));
byId("import-button").addEventListener("click", () => byId("import-file").click());
byId("import-file").addEventListener("change", () => {
  const file = byId("import-file").files[0];
  if (!file) return;
  work("Opening drawing…", async () => {
    if (file.size > 12000000) throw new Error("Drawing file exceeds the size limit.");
    hydrate(await api("/api/import", await file.text()), true);
    state.redo = [];
    clear();
    toggleView("canvas");
    status("Drawing opened");
  });
  byId("import-file").value = "";
});
for (const id of ["canvas-image", "rough-image", "replay-image", "print-image"]) {
  byId(id).addEventListener("error", () => status("Preview could not be drawn. Change the view to retry.", true));
}

async function start() {
  state.busy = true;
  buttons();
  try {
    state.config = await api("/api/config");
    state.busy = false;
    buttons();
    let last;
    try { if (!globalThis.graphiteTransport) last = localStorage.getItem("graphite-snapshot"); } catch { /* Optional local pointer. */ }
    if (last && /^[a-f0-9]{64}$/.test(last)) {
      try {
        hydrate(await api(`/api/snapshot/${last}`), true);
        status("Drawing restored");
        return;
      } catch { /* The previous local store may be absent. */ }
    }
    await generate(true);
  } catch (error) {
    state.busy = false;
    buttons();
    status(error.message, true);
  }
}

if (globalThis.graphiteTransport) {
  byId("download").href = "#";
  byId("download").addEventListener("click", event => {
    event.preventDefault();
    if (!canEdit()) return;
    work("Preparing download…", async () => {
      const w = Number(byId("print-size").value);
      const format = byId("format").value;
      const blob = await graphiteTransport.asset(state.snapshot.id, "export", {
        format, w, h: Math.round(w * .8), dpi: byId("dpi").value,
      });
      const href = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = href;
      link.download = "graphite-field." + format;
      link.click();
      setTimeout(() => URL.revokeObjectURL(href), 30000);
      status("Download ready");
    });
  });
}

start();
