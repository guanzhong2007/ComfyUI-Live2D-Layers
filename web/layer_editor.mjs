const element = id => document.getElementById(id);
const stage = element("stage");
const canvas = stage.querySelector("canvas");
const ctx = canvas.getContext("2d");
const picker = element("layer");
const status = element("status");
const zoom = element("zoom");
const knobs = Object.fromEntries(["dx", "dy", "scale"].map(id => [id, element(id)]));
const range = element("scale-range");
const apply = element("apply");
const reset = element("reset");
const raise = element("raise");
const lower = element("lower");
const names = { mouth: "嘴", face: "脸", neck: "脖子", "front hair": "前发", "back hair": "后发",
  eyewear: "眼镜", eyewhite: "眼白", irides: "虹膜", eyelash: "睫毛", eyebrow: "眉毛",
  ears: "耳朵", topwear: "上衣", bottomwear: "下装", handwear: "手部", headwear: "头饰" };

let layerDoc;
let baseOrder = [];
let rows = new Map();
let images = new Map();
let edits;
let zoomed = false;
let frame = 0;
let loading = 0;

const clip = (value, min, max) => Math.min(max, Math.max(min, value));
const active = () => rows.get(picker.value);
const defaults = () => ({ dx: 0, dy: 0, scale: 100 });
const current = id => ({ ...defaults(), ...edits.parts[id] });
const changed = () => Object.keys(edits.parts).length > 0 ||
  edits.order.some((id, index) => id !== baseOrder[index]);

function label(row) {
  const match = row.name.match(/^(.*)-(l|r)$/);
  const base = match ? match[1] : row.name;
  const localized = (names[base] ?? base) + (match ? (match[2] === "l" ? "（左）" : "（右）") : "");
  return [row.group, localized].filter(Boolean).join(" / ");
}

function refreshPicker(selected) {
  const items = [...edits.order].reverse().map(id => new Option(label(rows.get(id)), id));
  picker.replaceChildren(...items);
  if (rows.has(selected)) picker.value = selected;
}

function refreshControls(updateValues = true) {
  const part = active();
  if (!part) return;
  const state = current(part.id);
  if (updateValues) {
    for (const [key, input] of Object.entries(knobs)) input.value = state[key];
    range.value = state.scale;
  }
  const i = edits.order.indexOf(part.id);
  raise.disabled = rows.get(edits.order[i + 1])?.segment !== part.segment;
  lower.disabled = rows.get(edits.order[i - 1])?.segment !== part.segment;
  reset.disabled = !changed();
}

function rect(row) {
  const edit = current(row.id);
  const w = Math.max(1, Math.round(row.width * edit.scale / 100));
  const h = Math.max(1, Math.round(row.height * edit.scale / 100));
  return {
    x: row.left + edit.dx + Math.round((row.width - w) / 2),
    y: row.top + edit.dy + Math.round((row.height - h) / 2), w, h,
  };
}

function draw() {
  frame = 0;
  if (!layerDoc) return;
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  if (!width || !height) return;
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const physicalWidth = Math.round(width * dpr);
  const physicalHeight = Math.round(height * dpr);
  if (canvas.width !== physicalWidth || canvas.height !== physicalHeight) {
    canvas.width = physicalWidth;
    canvas.height = physicalHeight;
  }
  const [w, h] = layerDoc.size;
  const selected = active();
  const fit = Math.min(width / w, height / h) * .96;
  let scale = fit;
  let center = [w / 2, h / 2];
  if (zoomed && selected) {
    center = [selected.left + selected.width / 2, selected.top + selected.height / 2];
    scale = Math.max(fit, Math.min(fit * 4,
      width / (selected.width * 1.7), height / (selected.height * 1.7)));
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.save();
  ctx.translate(width / 2 - center[0] * scale, height / 2 - center[1] * scale);
  ctx.scale(scale, scale);
  ctx.beginPath();
  ctx.rect(0, 0, w, h);
  ctx.clip();
  for (const id of edits.order) {
    const row = rows.get(id);
    const image = images.get(id);
    if (!row.visible || !image?.complete || !image.naturalWidth) continue;
    const box = rect(row);
    ctx.globalAlpha = row.opacity;
    ctx.drawImage(image, box.x, box.y, box.w, box.h);
  }
  if (selected) {
    const box = rect(selected);
    ctx.globalAlpha = 1;
    ctx.lineWidth = 1 / scale;
    ctx.strokeStyle = "#78d1c6";
    ctx.setLineDash([4 / scale, 3 / scale]);
    ctx.strokeRect(box.x, box.y, box.w, box.h);
  }
  ctx.restore();
}

function paint() {
  if (!frame) frame = requestAnimationFrame(draw);
}

function commit(applyNow = false) {
  parent.postMessage({ kind: "live2d-layer-edit", source: layerDoc.source, value: edits, apply: applyNow },
    location.origin);
  status.textContent = applyNow ? "正在提交更新…" : "预览已微调";
}

function shift(delta) {
  const id = picker.value;
  const start = edits.order.indexOf(id);
  const end = start + delta;
  if (rows.get(edits.order[end])?.segment !== active().segment) return;
  edits.order.splice(start, 1);
  edits.order.splice(end, 0, id);
  refreshPicker(id);
  refreshControls();
  paint();
  commit();
}

function setValue(key, value) {
  const row = active();
  if (!row || !Number.isFinite(value)) return;
  const [width, height] = layerDoc.size;
  const [min, max] = { dx: [-width, width], dy: [-height, height], scale: [50, 150] }[key];
  const part = current(row.id);
  part[key] = clip(Math.round(value), min, max);
  if (part.dx === 0 && part.dy === 0 && part.scale === 100) delete edits.parts[row.id];
  else edits.parts[row.id] = part;
  paint();
  refreshControls(false);
}

function showDocument(data, serialized) {
  const incoming = data.source !== layerDoc?.source;
  const previous = picker.value;
  layerDoc = data;
  rows = new Map(data.layers.map(layer => [layer.id, layer]));
  baseOrder = data.layers.map(layer => layer.id);
  let saved;
  try { saved = JSON.parse(serialized); } catch { saved = null; }
  edits = saved?.source === data.source
    ? { source: data.source, order: saved.order ?? [...baseOrder], parts: saved.parts ?? {} }
    : { source: data.source, order: [...baseOrder], parts: {} };
  const mouth = data.layers.find(row => row.name === "mouth")?.id;
  refreshPicker(incoming ? (mouth ?? [...baseOrder].pop()) : previous);
  for (const target of [picker, zoom, ...Object.values(knobs), range, apply]) target.disabled = false;
  refreshControls();
  element("empty").hidden = true;
  if (incoming) {
    images = new Map();
    const token = ++loading;
    for (const row of data.layers) {
      const image = new Image();
      images.set(row.id, image);
      image.onload = () => { if (token === loading) paint(); };
      image.src = "/view?" + new URLSearchParams(row.image);
    }
  }
  status.textContent = data.stale ? "已载入新图层" : `${baseOrder.length} 个图层`;
  paint();
}

picker.onchange = () => { refreshControls(); paint(); };
raise.onclick = () => shift(1);
lower.onclick = () => shift(-1);
for (const [key, input] of Object.entries(knobs)) {
  input.oninput = () => {
    setValue(key, input.valueAsNumber);
    if (key === "scale") range.value = current(picker.value).scale;
  };
  input.onchange = () => { refreshControls(); commit(); };
}
range.oninput = () => { setValue("scale", range.valueAsNumber); knobs.scale.value = range.value; };
range.onchange = () => commit();
reset.onclick = () => {
  edits.order = [...baseOrder];
  edits.parts = {};
  refreshPicker(picker.value);
  refreshControls();
  paint();
  commit();
};
zoom.onclick = () => {
  zoomed = !zoomed;
  zoom.setAttribute("aria-pressed", String(zoomed));
  paint();
};
apply.onclick = () => { apply.disabled = true; commit(true); };
new ResizeObserver(paint).observe(stage);
window.addEventListener("message", event => {
  if (event.source !== parent || event.origin !== location.origin) return;
  const message = event.data;
  if (message?.kind === "live2d-layer-document") showDocument(message.document, message.value);
  if (message?.kind === "live2d-layer-queued") {
    apply.disabled = false;
    status.textContent = "已提交，正在更新 PSD 和模型";
  }
  if (message?.kind === "live2d-layer-error") {
    apply.disabled = false;
    status.textContent = "更新失败，请查看运行队列";
  }
});
parent.postMessage({ kind: "live2d-layer-ready" }, location.origin);
