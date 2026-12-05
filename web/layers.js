import { app } from "../../scripts/app.js";

const editorURL = new URL("./layer_editor.html", import.meta.url);
const editType = "LIVE2D_LAYER_EDITS";

app.registerExtension({
  name: "Live2DLayers.LayerAdjustment",
  getCustomWidgets() {
    return {
      [editType](node, name) {
        const iframe = document.createElement("iframe");
        iframe.src = editorURL.href;
        iframe.title = "Live2D 图层微调";
        iframe.style.cssText = "width:100%;height:100%;border:0;border-radius:7px;display:block";

        let value = "{}";
        let layerDocument = null;
        let submitting = false;
        const send = message => iframe.contentWindow?.postMessage(message, editorURL.origin);
        const sync = () => {
          const restored = app.nodeOutputs?.[node.id]?.live2d_layers?.[0];
          if (!layerDocument && restored) layerDocument = JSON.parse(JSON.stringify(restored));
          if (layerDocument) send({ kind: "live2d-layer-document", document: layerDocument, value });
        };
        const widget = node.addDOMWidget(name, editType, iframe, {
          serialize: true,
          getValue: () => value,
          setValue(next) {
            value = typeof next === "string" ? next : "{}";
            sync();
          },
          getMinHeight: () => 404,
        });
        widget.computeSize = width => [width, 404];
        iframe.addEventListener("load", sync);

        const receive = async event => {
          if (event.origin !== editorURL.origin || event.source !== iframe.contentWindow) return;
          const message = event.data;
          if (message?.kind === "live2d-layer-ready") {
            sync();
            return;
          }
          if (message?.kind !== "live2d-layer-edit" || !layerDocument || message.source !== layerDocument.source) return;
          if (!message.value || message.value.source !== layerDocument.source) return;
          const next = JSON.stringify(message.value);
          if (next !== value) {
            value = next;
            node.graph?.change();
          }
          if (!message.apply || submitting) return;
          submitting = true;
          try {
            await app.queuePrompt(0, 1);
            send({ kind: "live2d-layer-queued" });
          } catch (error) {
            send({ kind: "live2d-layer-error", message: String(error.message ?? error) });
          } finally {
            submitting = false;
          }
        };
        window.addEventListener("message", receive);
        const removed = node.onRemoved;
        node.onRemoved = function (...args) {
          window.removeEventListener("message", receive);
          return removed?.apply(this, args);
        };

        const executed = node.onExecuted;
        node.onExecuted = function (...args) {
          executed?.apply(this, args);
          const next = args[0]?.live2d_layers?.[0];
          if (!next?.layers?.length) return;
          layerDocument = JSON.parse(JSON.stringify(next));
          sync();
        };
        return { widget, minWidth: 420, minHeight: 404 };
      },
    };
  },
});
