import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const nodeClass = "Live2DLayerMotionPreview";
const frameURL = new URL("./viewer.html", import.meta.url);
const modelPath = /^\/live2d-layers\/models\/[a-f0-9]{32}\/[^/]+\.model3\.json$/i;

app.registerExtension({
  name: "Live2DLayers.MotionPreview",
  nodeCreated(node) {
    if (node.comfyClass !== nodeClass) return;
    const iframe = document.createElement("iframe");
    iframe.src = frameURL.href;
    iframe.title = "Live2D 动作预览";
    iframe.style.cssText = "width:100%;height:100%;border:0;border-radius:9px;display:block";
    const widget = node.addDOMWidget("motionPreview", "live2d_preview", iframe, { serialize: false });
    widget.computeSize = width => [width, 478];
    node.setSize([Math.max(node.size[0], 405), 545]);

    let model = null;
    const update = () => {
      const restored = app.nodeOutputs?.[node.id]?.live2d_model?.[0];
      if (!model && typeof restored === "string" && modelPath.test(restored)) model = restored;
      if (model) iframe.contentWindow?.postMessage({ live2dModel: model }, frameURL.origin);
    };
    iframe.addEventListener("load", update);
    const receive = event => {
      if (event.origin === frameURL.origin && event.source === iframe.contentWindow
          && event.data?.live2dViewerReady) update();
    };
    window.addEventListener("message", receive);
    const removed = node.onRemoved;
    node.onRemoved = function (...args) {
      window.removeEventListener("message", receive);
      return removed?.apply(this, args);
    };
    const previous = node.onExecuted;
    node.onExecuted = function (output) {
      previous?.call(this, output);
      const next = output?.live2d_model?.[0];
      if (typeof next !== "string" || !modelPath.test(next)) return;
      model = next;
      update();
    };
  },

  async setup() {
    // Open an explicitly linked completed run without disturbing saved workflow tabs.
    // Comfy can rewrite the address while restoring its last open workflow.
    const openedURL = performance.getEntriesByType("navigation")[0]?.name ?? location.href;
    const id = new URL(openedURL).searchParams.get("live2d_prompt");
    if (!id || !/^[a-f0-9-]{36}$/i.test(id)) return;
    try {
      const response = await api.fetchApi("/history/" + id);
      const entry = (await response.json())[id];
      const workflow = entry?.prompt?.[3]?.extra_pnginfo?.workflow;
      if (!workflow || entry.status?.status_str !== "success") return;
      const edit = workflow.nodes.find(node => node.type === "Live2DLayerAdjust");
      const name = edit ? "Live2D-单图拆层微调与动作预览" : "Live2D-单图拆层超分与动作预览";
      await app.loadGraphData(workflow, true, true, name);
      for (const [id, output] of Object.entries(entry.outputs)) {
        const node = app.graph.getNodeById(Number(id));
        if (!node) continue;
        app.nodeOutputs[id] = output;
        node.onExecuted?.(output);
      }
      const canvas = app.canvas;
      const width = canvas.canvas.getBoundingClientRect().width;
      const preview = edit ?? workflow.nodes.find(node => node.type === nodeClass);
      if (width < 1200 && preview && canvas.centerOnNode) {
        canvas.ds.scale = Math.min(1, Math.max(.57, (width - 110) / (preview.size[0] + 30)));
        canvas.centerOnNode(app.graph.getNodeById(preview.id));
      } else if (width >= 1200) {
        const graphWidth = Math.max(...workflow.nodes.map(node => node.pos[0] + node.size[0]));
        canvas.ds.scale = Math.min(.83, (width - 145) / graphWidth);
        canvas.ds.offset[0] = 87 / canvas.ds.scale;
        canvas.ds.offset[1] = 34 / canvas.ds.scale;
      }
      app.graph.setDirtyCanvas(true, true);
    } catch (error) {
      console.error("Live2D 无法载入运行记录", error);
    }
  },
});
