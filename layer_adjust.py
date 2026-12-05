"""Non-destructive edits to the transparent layer stack between upscale and PSD."""

import copy
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import folder_paths
from PIL import Image


EDIT_TYPE = "LIVE2D_LAYER_EDITS"
MIN_SCALE = 50
MAX_SCALE = 150


def layer_layout(manifest, tiles):
    rows = []

    def visit(layers, group_name="", visible=True, opacity=1.0):
        segment = len(rows)
        for layer in layers:
            shown = visible and layer["visible"]
            alpha = opacity * layer["opacity"] / 255
            if "children" in layer:
                visit(layer["children"], "/".join(filter(None, (group_name, layer["name"]))),
                      shown, alpha)
                segment = len(rows)
            else:
                tile = tiles[layer["file"]]
                rows.append({
                    "id": layer["file"], "name": layer["name"], "group": group_name,
                    "segment": segment, "visible": shown, "opacity": alpha,
                    "left": layer["left"], "top": layer["top"],
                    "width": tile.width, "height": tile.height,
                })

    visit(manifest["layers"])
    return rows


def document_id(manifest, tiles, layout):
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode())
    for row in layout:
        digest.update(tiles[row["id"]].tobytes())
    return digest.hexdigest()[:32]


def read_edits(raw, source, layout, size):
    try:
        edits = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("无法读取图层微调。请在节点里还原全部后再运行。") from error
    if not isinstance(edits, dict):
        raise ValueError("图层微调数据格式不正确。")
    if not edits or edits.get("source") != source:
        return None, {}, bool(edits)
    order = edits.get("order")
    changes = edits.get("parts", {})
    by_id = {row["id"]: row for row in layout}
    if order is not None:
        if (not isinstance(order, list) or any(not isinstance(key, str) for key in order)
                or sorted(order) != sorted(by_id)
                or any(by_id[key]["segment"] != slot["segment"] for key, slot in zip(order, layout))):
            raise ValueError("层序无效。请在同一图层组内移动图层。")
    if not isinstance(changes, dict):
        raise ValueError("图层参数格式不正确。")
    for key, edit in changes.items():
        if key not in by_id or not isinstance(edit, dict):
            raise ValueError("图层参数指向了不存在的图层。")
        dx, dy, scale = (edit.get(name, default) for name, default in
                         (("dx", 0), ("dy", 0), ("scale", 100)))
        if (any(type(value) is not int for value in (dx, dy, scale))
                or abs(dx) > size[0] or abs(dy) > size[1] or not MIN_SCALE <= scale <= MAX_SCALE):
            raise ValueError("图层的位置或缩放超出范围。")
    return order, changes, False


def apply_edits(manifest, tiles, order, changes):
    if order is None and not changes:
        return manifest, tiles
    patched = copy.deepcopy(manifest)
    result = tiles.copy()
    pixels = {}

    def index(rows):
        for row in rows:
            if "children" in row:
                index(row["children"])
            else:
                pixels[row["file"]] = row

    index(patched["layers"])
    for key, edit in changes.items():
        row, tile = pixels[key], tiles[key]
        scale = edit.get("scale", 100)
        width = max(1, (tile.width * scale + 50) // 100)
        height = max(1, (tile.height * scale + 50) // 100)
        # Round half pixels toward the positive side, matching the editor.
        row["left"] += edit.get("dx", 0) + (tile.width - width + 1) // 2
        row["top"] += edit.get("dy", 0) + (tile.height - height + 1) // 2
        if (width, height) != tile.size:
            result[key] = tile.resize((width, height), Image.Resampling.LANCZOS)

    if order is not None:
        sequence = iter(order)

        def reorder(rows):
            for slot, row in enumerate(rows):
                if "children" in row:
                    reorder(row["children"])
                else:
                    rows[slot] = pixels[next(sequence)]

        reorder(patched["layers"])
    return patched, result


def prepare_editor_assets(tiles, layout, source):
    subfolder = f"live2d-adjust/{source}"
    root = Path(folder_paths.get_temp_directory()) / subfolder
    root.mkdir(exist_ok=True, parents=True)
    for index, row in enumerate(layout):
        filename = f"{index}.png"
        output = root / filename
        if not output.is_file():
            image = tiles[row["id"]].copy()
            image.thumbnail((700, 700), Image.Resampling.LANCZOS)
            staging = root / f".{uuid4().hex}.png"
            try:
                image.save(staging)
                staging.replace(output)
            finally:
                staging.unlink(missing_ok=True)
        row["image"] = {"type": "temp", "filename": filename, "subfolder": subfolder}


class LayerAdjustment:
    CATEGORY = "Live2D 图层"
    RETURN_TYPES = ("LIVE2D_LAYER_STACK",)
    RETURN_NAMES = ("微调后图层",)
    FUNCTION = "adjust"
    OUTPUT_NODE = True
    DESCRIPTION = "选中图层后调整前后顺序、横纵位置与尺寸，再把改动写进分层 PSD。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"layers": ("LIVE2D_LAYER_STACK",), "edits": (EDIT_TYPE, {"default": "{}"})}}

    def adjust(self, layers, edits="{}"):
        manifest, tiles = layers
        layout = layer_layout(manifest, tiles)
        source = document_id(manifest, tiles, layout)
        order, changes, stale = read_edits(edits, source, layout, manifest["size"])
        adjusted = apply_edits(manifest, tiles, order, changes)
        prepare_editor_assets(tiles, layout, source)
        return {
            "ui": {"live2d_layers": [{"source": source, "size": manifest["size"], "layers": layout,
                                      "stale": stale}]},
            "result": (adjusted,),
        }
