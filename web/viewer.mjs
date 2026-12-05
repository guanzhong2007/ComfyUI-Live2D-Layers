const stage = document.getElementById("stage");
const status = document.getElementById("status");
const sliders = Object.fromEntries(["yaw", "pitch", "mouth"].map(id => [id, document.getElementById(id)]));
const controls = document.querySelectorAll("button, input");
const idleButton = document.querySelector('[data-mode="idle"]');
const gazeButton = document.getElementById("gaze");
const clip = (value, min, max) => Math.max(min, Math.min(max, value));

let renderer;
let model;
let modelURL;
let generation = 0;
let frameID = 0;
let lastRendered = 0;
let mode = "";
let started = 0;
let elapsed = 0;
let gaze = false;
let pointer = [0, 0];

function requestFrame() {
  if (model && !frameID) frameID = requestAnimationFrame(draw);
}

function draw(now) {
  frameID = 0;
  if (!model) return;
  if (document.hidden) return;
  if (mode && now - lastRendered < 27) {
    requestFrame();
    return;
  }
  elapsed = (now - started) / 1000;
  model.update(clip(now - lastRendered, 1, 50));
  renderer.render();
  lastRendered = now;
  const duration = { blink: .43, mouth: 1.58, turn: 2.25 }[mode];
  if (duration && elapsed >= duration) mode = "";
  if (mode) requestFrame();
}

function play(action) {
  mode = action;
  started = performance.now();
  idleButton.setAttribute("aria-pressed", String(mode === "idle"));
  requestFrame();
}

function poseParameters() {
  const t = Math.max(0, elapsed);
  let yaw = Number(sliders.yaw.value);
  let pitch = Number(sliders.pitch.value);
  let mouth = Number(sliders.mouth.value) / 100;
  let eyes = 1;
  let body = 0;
  if (mode === "idle") {
    yaw += 5.2 * Math.sin(t * 1.23);
    pitch += 2.1 * Math.sin(t * 1.5);
    body = 3.4 * Math.sin(t * 1.23 - .3);
    eyes -= .98 * Math.exp(-(((t % 4.7 - 2.3) / .08) ** 2));
  }
  if (mode === "blink") eyes -= .99 * Math.exp(-(((t - .17) / .083) ** 2));
  if (mode === "mouth") mouth = Math.max(mouth, .82 * Math.sin(Math.PI * clip(t / 1.55, 0, 1)) ** 2);
  if (mode === "turn") {
    const phase = clip(t / 2.2, 0, 1);
    yaw += 25 * Math.sin(2 * Math.PI * phase) * Math.sin(Math.PI * phase);
    body += 3 * Math.sin(2 * Math.PI * phase);
  }
  return {
    ParamAngleX: yaw, ParamAngleY: pitch, ParamBodyAngleX: body,
    ParamEyeLOpen: eyes, ParamEyeROpen: eyes,
    ParamMouthOpenY: mouth, ParamMouthForm: 0,
    ParamEyeBallX: gaze ? pointer[0] : 0, ParamEyeBallY: gaze ? pointer[1] : 0,
  };
}

function fit() {
  if (!model) return;
  const { width, height } = stage.getBoundingClientRect();
  renderer.renderer.resize(Math.max(1, width), Math.max(1, height));
  model.scale.set(1);
  model.scale.set(Math.max(.01, Math.min((width - 10) / model.width, (height - 8) / model.height)));
  model.position.set(width / 2, height / 2);
  requestFrame();
}

async function loadModel(url) {
  if (url === modelURL) return;
  const token = ++generation;
  modelURL = url;
  status.hidden = false;
  status.textContent = "正在载入 Live2D 模型";
  stage.dataset.ready = "false";
  controls.forEach(control => { control.disabled = true; });
  try {
    if (!window.PIXI?.live2d) throw new Error("本机 Live2D 预览组件未加载");
    if (!renderer) {
      renderer = new PIXI.Application({ width: 1, height: 1, backgroundAlpha: 0, autoStart: false,
        antialias: true, autoDensity: true, resolution: Math.min(1.5, devicePixelRatio || 1) });
      stage.append(renderer.view);
      new ResizeObserver(fit).observe(stage);
    }
    const next = await PIXI.live2d.Live2DModel.from(new URL(url, location.origin).href,
      { autoUpdate: false, autoInteract: false });
    if (token !== generation) { next.destroy({ texture: true, baseTexture: true }); return; }
    if (model) {
      renderer.stage.removeChild(model);
      model.destroy({ texture: true, baseTexture: true });
    }
    next.anchor.set(.5, .5);
    const internal = next.internalModel;
    const core = internal.coreModel;
    internal.motionManager.stopAllMotions();
    internal.motionManager.update = () => false;
    const poseIndices = Object.keys(poseParameters()).map(id => [id, core.getParameterIndex(id)])
      .filter(([, index]) => index >= 0 && index < core.getParameterCount());
    internal.on("beforeModelUpdate", () => {
      const pose = poseParameters();
      for (const [id, index] of poseIndices) {
        core.setParameterValueByIndex(index, pose[id]);
      }
    });
    model = next;
    renderer.stage.addChild(model);
    fit();
    status.hidden = true;
    stage.dataset.ready = "true";
    controls.forEach(control => { control.disabled = false; });
    play("idle");
  } catch (error) {
    if (token === generation) {
      modelURL = null;
      status.textContent = "无法播放模型 · " + error.message;
    }
  }
}

for (const btn of document.querySelectorAll("[data-mode]")) {
  btn.onclick = () => play(btn.dataset.mode === "idle" && mode === "idle" ? "" : btn.dataset.mode);
}
const refreshValues = () => {
  for (const [id, slider] of Object.entries(sliders)) {
    slider.nextElementSibling.value = slider.value + (id === "mouth" ? "%" : "°");
  }
};
for (const slider of Object.values(sliders)) slider.oninput = () => { refreshValues(); play(""); };
document.getElementById("reset").onclick = () => {
  for (const slider of Object.values(sliders)) slider.value = "0";
  refreshValues();
  play("");
};
gazeButton.onclick = () => {
  gaze = !gaze;
  gazeButton.setAttribute("aria-pressed", String(gaze));
  requestFrame();
};
stage.addEventListener("pointermove", event => {
  if (!gaze) return;
  const box = stage.getBoundingClientRect();
  pointer = [clip(2 * (event.clientX - box.left) / box.width - 1, -1, 1),
             clip(1 - 2 * (event.clientY - box.top) / box.height, -1, 1)];
  requestFrame();
});
stage.addEventListener("pointerleave", () => { pointer = [0, 0]; if (gaze) requestFrame(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) requestFrame(); });
window.addEventListener("message", event => {
  const url = event.data?.live2dModel;
  if (event.source === parent && event.origin === location.origin && typeof url === "string"
      && /^\/live2d-layers\/models\/[a-f0-9]{32}\/[^/]+\.model3\.json$/i.test(url)) loadModel(url);
});
parent.postMessage({ live2dViewerReady: true }, location.origin);
