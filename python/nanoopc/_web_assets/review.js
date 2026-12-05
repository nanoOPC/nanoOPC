"use strict";

const byId = (id) => document.getElementById(id);
const canvas = byId("view");
const ctx = canvas.getContext("2d");
const file = byId("layout-file");
const cell = byId("cell");
const rulerButton = byId("ruler");
const snap = byId("snap");
const clearButton = byId("clear");
const status = byId("status");
const colors = ["#38bdf8", "#f59e0b", "#34d399", "#f472b6", "#a78bfa", "#f87171", "#60a5fa", "#a3e635"];
const contextColors = ["#8b9db4", "#9eb59f", "#a79bb8", "#bbab91"];
const reviewRoles = new Map([
  ["TARGET_ORIGINAL", ["Original target", "#38bdf8"]],
  ["OPC_MASK", ["Optimized mask", "#f59e0b"]],
  ["CONTOUR_BEFORE_OPC", ["Contour before OPC", "#f472b6"]],
  ["CONTOUR_AFTER_OPC", ["Contour after OPC", "#34d399"]],
  ["SEGMENTATION_POINTS", ["Segmentation points", "#a78bfa"]],
  ["MODEL_EVALUATION_POINTS", ["Model evaluation points", "#f87171"]],
]);
const measureColor = "#fbde7a";
const snapRadiusPx = 8;
const camera = { x: 0, y: 0, nmPerPx: 1 };
const ruler = { enabled: false, start: null, end: null };
let scene = null;
let layers = [];
let bounds = null;
let width = 1;
let height = 1;
let dpr = 1;
let pointer = null;
let press = null;
let shift = false;
let frame = null;

function worldAt([x, y]) {
  return [camera.x + (x - width / 2) * camera.nmPerPx, camera.y - (y - height / 2) * camera.nmPerPx];
}

function screenAt([x, y]) {
  return [width / 2 + (x - camera.x) / camera.nmPerPx, height / 2 - (y - camera.y) / camera.nmPerPx];
}

function screenPointer(event) {
  const rect = canvas.getBoundingClientRect();
  return [event.clientX - rect.left, event.clientY - rect.top];
}

function invalidate() {
  if (frame === null) frame = requestAnimationFrame(draw);
}

function fit() {
  if (bounds === null) return;
  camera.x = (bounds.minX + bounds.maxX) / 2;
  camera.y = (bounds.minY + bounds.maxY) / 2;
  camera.nmPerPx = Math.max(
    (bounds.maxX - bounds.minX) / Math.max(1, width * 0.82),
    (bounds.maxY - bounds.minY) / Math.max(1, height * 0.82),
    scene.dbu_nm / 16,
  );
  invalidate();
}

function zoom(factor, anchor = [width / 2, height / 2]) {
  const [x, y] = worldAt(anchor);
  camera.nmPerPx = Math.max(0.0001, Math.min(1e9, camera.nmPerPx * factor));
  const [newX, newY] = worldAt(anchor);
  camera.x += x - newX;
  camera.y += y - newY;
  invalidate();
}

function closestPoint(point, a, b, axis) {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
  if (axis) {
    const [coordinate, value] = axis;
    const from = a[coordinate] - value;
    const to = b[coordinate] - value;
    if ((from > 0 && to > 0) || (from < 0 && to < 0)) return null;
    if (from !== to) {
      const t = from / (from - to);
      const crossing = [a[0] + dx * t, a[1] + dy * t];
      crossing[coordinate] = value;
      return crossing;
    }
  }
  const lengthSquared = dx * dx + dy * dy;
  const fraction = lengthSquared === 0 ? 0 : ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / lengthSquared;
  const t = Math.max(0, Math.min(1, fraction));
  return [a[0] + dx * t, a[1] + dy * t];
}

function rulerTarget(cursor, constrain) {
  let axis = null;
  const point = [...cursor];
  if (constrain && ruler.start !== null && ruler.end === null) {
    const dx = cursor[0] - ruler.start[0];
    const dy = cursor[1] - ruler.start[1];
    const coordinate = Math.abs(dx) >= Math.abs(dy) ? 1 : 0;
    axis = [coordinate, ruler.start[coordinate]];
    point[coordinate] = ruler.start[coordinate];
  }
  let best = { point, snapped: false };
  if (!snap.checked) return best;
  const radius = snapRadiusPx * camera.nmPerPx;
  let distance = radius * radius;
  for (const layer of layers) {
    if (!layer.checkbox.checked || !layer.snapEligible) continue;
    for (const { points, minX, minY, maxX, maxY } of layer.polygons) {
      if (point[0] + radius < minX || point[0] - radius > maxX
          || point[1] + radius < minY || point[1] - radius > maxY) continue;
      let previous = points.at(-1);
      for (const next of points) {
        const candidate = closestPoint(point, previous, next, axis);
        if (candidate !== null) {
          const d = (candidate[0] - point[0]) ** 2 + (candidate[1] - point[1]) ** 2;
          if (d < distance || (!best.snapped && d === distance)) {
            distance = d;
            best = { point: candidate, snapped: true };
          }
        }
        previous = next;
      }
    }
  }
  return best;
}

function place(cursor, constrain) {
  const { point } = rulerTarget(cursor, constrain);
  if (ruler.start === null || ruler.end !== null) {
    ruler.start = point;
    ruler.end = null;
  } else {
    ruler.end = point;
  }
  invalidate();
}

function clearRuler() {
  ruler.start = null;
  ruler.end = null;
  invalidate();
}

function setRuler(enabled) {
  ruler.enabled = enabled;
  snap.disabled = !enabled;
  rulerButton.setAttribute("aria-pressed", String(ruler.enabled));
  canvas.dataset.ruler = String(ruler.enabled);
  byId("view-help").textContent = ruler.enabled
    ? "Place two points · Shift constrains to X or Y"
    : "Drag to pan · Scroll to zoom";
  invalidate();
}

function toggleRuler() {
  if (bounds !== null) setRuler(!ruler.enabled);
}

function drawGrid() {
  const spacing = 90 * camera.nmPerPx;
  const magnitude = 10 ** Math.floor(Math.log10(spacing));
  const step = [1, 2, 5, 10].find((base) => base * magnitude >= spacing) * magnitude;
  const [left, top] = worldAt([0, 0]);
  ctx.beginPath();
  const [firstX, firstY] = screenAt([Math.ceil(left / step) * step, Math.floor(top / step) * step]);
  const stepPx = step / camera.nmPerPx;
  for (let sx = firstX; sx < width; sx += stepPx) {
    ctx.moveTo(sx, 0);
    ctx.lineTo(sx, height);
  }
  for (let sy = firstY; sy < height; sy += stepPx) {
    ctx.moveTo(0, sy);
    ctx.lineTo(width, sy);
  }
  ctx.lineWidth = 1;
  ctx.strokeStyle = "#223041";
  ctx.stroke();
}

function dot([x, y]) {
  ctx.fillStyle = measureColor;
  ctx.beginPath();
  ctx.arc(x, y, 4, 0, 2 * Math.PI);
  ctx.fill();
}

const signed = (n) => `${n < -0.005 ? "−" : "+"}${Math.abs(n).toFixed(2)}`;

function drawRuler() {
  const output = byId("measurement");
  clearButton.disabled = ruler.start === null;
  output.dataset.active = String(ruler.enabled || ruler.end !== null);
  const target = ruler.enabled && pointer && !press?.dragged ? rulerTarget(worldAt(pointer), shift) : null;
  if (target) {
    const [x, y] = screenAt(target.point);
    ctx.strokeStyle = measureColor;
    ctx.lineWidth = target.snapped ? 1.5 : 1;
    if (target.snapped) {
      ctx.strokeRect(x - 5.5, y - 5.5, 11, 11);
    } else {
      ctx.beginPath();
      ctx.moveTo(x - 7, y);
      ctx.lineTo(x + 7, y);
      ctx.moveTo(x, y - 7);
      ctx.lineTo(x, y + 7);
      ctx.stroke();
    }
  }
  if (ruler.start === null) {
    output.textContent = ruler.enabled ? "Place first point" : "Ruler off";
    return;
  }
  const start = screenAt(ruler.start);
  const end = ruler.end ?? target?.point ?? null;
  if (end === null) {
    dot(start);
    output.textContent = "Place second point";
    return;
  }
  const finish = screenAt(end);
  ctx.beginPath();
  ctx.moveTo(...start);
  ctx.lineTo(...finish);
  ctx.strokeStyle = "#0d1117";
  ctx.lineWidth = 4;
  ctx.stroke();
  ctx.strokeStyle = measureColor;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  dot(start);
  dot(finish);
  const dx = end[0] - ruler.start[0];
  const dy = end[1] - ruler.start[1];
  output.textContent = `${Math.hypot(dx, dy).toFixed(2)} nm  ·  ΔX ${signed(dx)} nm  ·  ΔY ${signed(dy)} nm`;
}

function draw() {
  frame = null;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  if (bounds !== null) {
    drawGrid();
    ctx.save();
    ctx.translate(...screenAt([0, 0]));
    ctx.scale(1 / camera.nmPerPx, -1 / camera.nmPerPx);
    ctx.lineWidth = camera.nmPerPx * 1.5;
    for (const layer of layers) {
      if (layer.checkbox.checked) {
        ctx.strokeStyle = layer.color;
        ctx.stroke(layer.path);
      }
    }
    ctx.restore();
  }
  drawRuler();
  byId("scale").textContent = bounds === null ? "" : `${Number(camera.nmPerPx.toPrecision(3))} nm/px`;
}

function showScene(data, preserveVisibility) {
  const visibility = new Map(preserveVisibility ? layers.map(({ id, checkbox }) => [id, checkbox.checked]) : []);
  scene = data;
  bounds = null;
  const panel = byId("layers");
  panel.replaceChildren();
  cell.replaceChildren();
  byId("filename").textContent = data?.filename ?? "No layout open";
  if (data) {
    const ordered = new Set([...data.top_cells, ...data.cells]);
    for (const name of ordered) {
      cell.add(new Option(name, name, false, name === data.cell));
    }
  }
  const extent = { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity };
  const palette = data?.layers.some((layer) => reviewRoles.has(layer.name)) ? contextColors : colors;
  layers = (data?.layers ?? []).map((layer, index) => {
    const id = `${layer.layer.number}/${layer.layer.datatype}`;
    const [name, color] = reviewRoles.get(layer.name) ?? [layer.name, palette[index % palette.length]];
    const path = new Path2D();
    const polygons = [];
    for (const { points } of layer.polygons) {
      const box = { minX: Infinity, minY: Infinity, maxX: -Infinity, maxY: -Infinity };
      path.moveTo(...points[0]);
      for (const [x, y] of points) {
        box.minX = Math.min(box.minX, x);
        box.minY = Math.min(box.minY, y);
        box.maxX = Math.max(box.maxX, x);
        box.maxY = Math.max(box.maxY, y);
        path.lineTo(x, y);
      }
      path.closePath();
      extent.minX = Math.min(extent.minX, box.minX);
      extent.minY = Math.min(extent.minY, box.minY);
      extent.maxX = Math.max(extent.maxX, box.maxX);
      extent.maxY = Math.max(extent.maxY, box.maxY);
      polygons.push({ points, ...box });
    }

    const row = document.createElement("label");
    row.className = "layer-row";
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = visibility.get(id) ?? true;
    checkbox.addEventListener("change", invalidate);
    const swatch = document.createElement("span");
    swatch.className = "layer-swatch";
    swatch.style.backgroundColor = color;
    swatch.setAttribute("aria-hidden", "true");
    const label = document.createElement("span");
    label.className = "layer-name";
    const identifier = document.createElement("span");
    identifier.className = "layer-id";
    identifier.textContent = id;
    if (name) label.append(name, " ");
    label.append(identifier);
    row.append(checkbox, swatch, label);
    panel.append(row);
    const snapEligible = layer.name !== "SEGMENTATION_POINTS" && layer.name !== "MODEL_EVALUATION_POINTS";
    return { id, color, path, checkbox, polygons, snapEligible };
  });
  if (layers.length) bounds = extent;
  if (bounds === null) setRuler(false);
  for (const control of [rulerButton, byId("fit"), byId("zoom-in"), byId("zoom-out")]) {
    control.disabled = bounds === null;
  }
  const empty = byId("empty");
  empty.hidden = bounds !== null;
  empty.textContent = data ? "This cell contains no polygon geometry." : "Open an OASIS or GDSII file.";
  clearRuler();
  fit();
}

async function load(url, options, message, preserveVisibility = false) {
  status.textContent = message;
  status.hidden = false;
  status.dataset.error = "false";
  file.disabled = true;
  cell.disabled = true;
  try {
    const response = await fetch(url, options);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error ?? "Could not open layout.");
    showScene(data, preserveVisibility);
    status.hidden = true;
  } catch (error) {
    status.textContent = error.message;
    status.dataset.error = "true";
    if (scene) cell.value = scene.cell;
  } finally {
    file.disabled = false;
    cell.disabled = scene === null;
  }
}

file.addEventListener("change", () => {
  const selected = file.files[0];
  if (!selected) return;
  const query = new URLSearchParams({ filename: selected.name });
  void load(`/api/review?${query}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: selected,
  }, `Opening ${selected.name}…`);
  file.value = "";
});
cell.addEventListener("change", () => {
  void load(`/api/review?${new URLSearchParams({ cell: cell.value })}`, {}, "Loading cell…", true);
});
byId("fit").addEventListener("click", fit);
byId("zoom-in").addEventListener("click", () => zoom(0.7));
byId("zoom-out").addEventListener("click", () => zoom(1 / 0.7));
rulerButton.addEventListener("click", () => { toggleRuler(); canvas.focus(); });
snap.addEventListener("change", invalidate);
clearButton.addEventListener("click", clearRuler);

canvas.addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || bounds === null || press) return;
  canvas.setPointerCapture(event.pointerId);
  pointer = screenPointer(event);
  press = { id: event.pointerId, last: pointer, dragged: false };
});
canvas.addEventListener("pointermove", (event) => {
  if (press && press.id !== event.pointerId) return;
  pointer = screenPointer(event);
  shift = event.shiftKey;
  if (press) {
    const dx = pointer[0] - press.last[0];
    const dy = pointer[1] - press.last[1];
    if (press.dragged || Math.hypot(dx, dy) >= 4) {
      camera.x -= dx * camera.nmPerPx;
      camera.y += dy * camera.nmPerPx;
      press.last = pointer;
      press.dragged = true;
    }
  }
  invalidate();
});
canvas.addEventListener("pointerup", (event) => {
  if (press?.id !== event.pointerId) return;
  if (!press.dragged && ruler.enabled) place(worldAt(screenPointer(event)), event.shiftKey);
  press = null;
  invalidate();
});
canvas.addEventListener("lostpointercapture", () => { press = null; invalidate(); });
canvas.addEventListener("pointerleave", () => { pointer = null; invalidate(); });
canvas.addEventListener("dblclick", () => { if (!ruler.enabled) fit(); });
canvas.addEventListener("wheel", (event) => {
  if (bounds === null) return;
  event.preventDefault();
  const factor = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? 16 : 1;
  zoom(Math.exp(Math.max(-2, Math.min(2, event.deltaY * factor * 0.002))), screenPointer(event));
}, { passive: false });

const arrows = { ArrowLeft: [-8, 0], ArrowRight: [8, 0], ArrowUp: [0, -8], ArrowDown: [0, 8] };
window.addEventListener("keydown", (event) => {
  if (event.key === "Shift") { shift = true; invalidate(); }
  if (event.key === "Escape") clearRuler();
  if (event.target instanceof Element && event.target.closest("input,select,button")) return;
  if (event.key.toLowerCase() === "r" && !event.repeat && !event.ctrlKey && !event.metaKey) toggleRuler();
  if (!ruler.enabled || event.target !== canvas || bounds === null) return;
  pointer ??= [width / 2, height / 2];
  if (event.key === "Enter") place(worldAt(pointer), event.shiftKey);
  if (arrows[event.key]) {
    event.preventDefault();
    const [dx, dy] = arrows[event.key];
    pointer = [
      Math.max(0, Math.min(width, pointer[0] + dx)),
      Math.max(0, Math.min(height, pointer[1] + dy)),
    ];
    invalidate();
  }
});
window.addEventListener("keyup", (event) => {
  if (event.key === "Shift") { shift = false; invalidate(); }
});

new ResizeObserver(([entry]) => {
  width = Math.max(1, entry.contentRect.width);
  height = Math.max(1, entry.contentRect.height);
  dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  invalidate();
}).observe(canvas);

void load("/api/review", {}, "Loading layout…");
