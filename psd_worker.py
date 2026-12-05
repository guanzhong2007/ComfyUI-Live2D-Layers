"""Run PSD I/O and the existing See-through pipeline in the portable Python."""

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageChops
from psd_tools import PSDImage
from psd_tools.api.layers import Group, PixelLayer
from psd_tools.constants import BlendMode, ColorMode

sys.path.insert(0, str(Path(__file__).resolve().parent / "engine"))
import run_live2d as pipeline
from tune_layers import repair_occlusion


def cached_split(source, fingerprint, roots):
    """Match the decoded pixels, since ComfyUI's IMAGE omits PNG metadata."""
    exact_hash = pipeline.sha256_file(source)
    with Image.open(source) as image:
        pixels = image.convert("RGBA")
    for root in roots:
        for state in root.glob("*/job.json"):
            try:
                job = pipeline.read_json(state)
                if job.get("config_fingerprint") != fingerprint:
                    continue
                if not pipeline.stage_is_valid(state.parent, job, "psd"):
                    continue
                if job["input_sha256"] != exact_hash:
                    saved_input = pipeline.ensure_under(state.parent, Path(job["input_stored"]))
                    with Image.open(saved_input) as previous:
                        if previous.size != pixels.size:
                            continue
                        # Include every channel, even where the alpha is identical.
                        delta = ImageChops.difference(previous.convert("RGBA"), pixels)
                        if delta.getbbox(alpha_only=False):
                            continue
                psd = Path(job["see_through_save_dir"]) / "source.psd"
                return pipeline.ensure_under(state.parent, psd)
            except (KeyError, OSError, ValueError, pipeline.PipelineError):
                continue
    return None


def engine_settings():
    settings = pipeline.load_config(pipeline.CONFIG_PATH)
    root = Path(sys.executable).resolve().parent.parent.parent
    configured = os.environ.get("LIVE2D_ENGINE_HOME")
    engine_home = Path(configured).expanduser() if configured else Path.home() / "Live2D"
    exporter = os.environ.get("LIVE2D_EXPORTER_PATH") or (
        engine_home / "PSD2Live-3.6.7-windows-x64-portable" / "PSD2Live.exe"
    )
    settings["paths"].update(
        see_through_root=str(root),
        python_exe=sys.executable,
        model_cache=str(root / "models"),
        psd2live_exe=str(exporter),
    )
    return settings


def split_image(source, session, cache, legacy, seed, resolution, steps):
    settings = engine_settings()
    settings["parameters"].update(seed=seed, layerdiff_resolution=resolution, steps=steps)
    config_path = session / "split_config.json"
    pipeline.write_json(config_path, settings)
    pipeline.WORK_ROOT = cache
    fingerprint = pipeline.config_fingerprint(settings)
    cached = cached_split(source, fingerprint, (cache, legacy) if legacy else (cache,))
    if cached is not None:
        print(f"[Live2D Layers] Reusing verified split: {cached}", flush=True)
        return cached

    job_root, job = pipeline.make_job(source, pipeline.sha256_file(source), fingerprint, None)
    python = Path(sys.executable)
    with (job_root / "split.log").open("w", encoding="utf-8") as log:
        pipeline.stage_layerdiff(settings, config_path, job_root, job, python, log)
        pipeline.stage_marigold(settings, config_path, job_root, job, python, log)
        pipeline.stage_psd(config_path, job_root, job, python, log)
    return pipeline.active_psd(job)


def rig_model(source, session):
    settings = engine_settings()
    # The split canvas was doubled. Keep the mesh density close to the tested
    # 32 px spacing on a 768 px canvas.
    with source.open("rb") as stream:
        psd = PSDImage.open(stream)
        width = max(psd.size)
    settings["parameters"]["mesh_spacing"] = max(24, min(128, round(width / 24)))
    job = {"job_id": "motion-preview", "psd_override": str(source),
           "psd_override_sha256": pipeline.sha256_file(source),
           "input_sha256": pipeline.sha256_file(source),
           "config_fingerprint": pipeline.config_fingerprint(settings)}
    with (session / "rig.log").open("w", encoding="utf-8") as log:
        pipeline.stage_rig(settings, session, job, log)
    report = pipeline.validate_model(Path(job["rig_dir"]), settings["parameters"]["atlas"])
    failed = [name for name, present in report["checks"].items() if not present and name != "source_psd"]
    if failed:
        raise ValueError("Live2D 模型缺少必要资源：" + "、".join(failed))


def unpack_psd(psd, session):
    if psd.depth != 8 or psd.color_mode != ColorMode.RGB:
        raise ValueError("请使用 See-through 生成的 PSD，或 8 位 RGB 像素图层 PSD。")
    index = 0

    def pack_layers(group):
        nonlocal index
        result = []
        for layer in group:
            row = {
                "name": layer.name,
                "visible": layer.visible,
                "opacity": layer.opacity,
                "blend": layer.blend_mode.value.decode("ascii"),
            }
            if layer.clipping or layer.has_effects():
                raise ValueError(f"图层「{layer.name}」含剪贴或效果，请先在 PSD 编辑器中栅格化该层。")
            if layer.kind == "group":
                if layer.has_mask() or layer.has_vector_mask():
                    raise ValueError(f"组「{layer.name}」含组蒙版，请先将它应用到组内图层。")
                row["children"] = pack_layers(layer)
            elif layer.kind == "pixel":
                row["left"], row["top"] = layer.offset
                row["file"] = f"layer-{index:03d}.png"
                index += 1
                if layer.width < 1 or layer.height < 1:
                    tile = Image.new("RGBA", (1, 1))
                elif layer.has_mask() or layer.has_vector_mask():
                    opacity = layer.opacity
                    layer.opacity = 255
                    try:
                        tile = layer.composite(viewport=layer.bbox, layer_filter=lambda _: True,
                                               apply_icc=False)
                    finally:
                        layer.opacity = opacity
                else:
                    tile = layer.topil(apply_icc=False)
                if tile is None:
                    raise ValueError(f"读取图层「{layer.name}」的像素失败。")
                tile.convert("RGBA").save(session / row["file"])
            else:
                raise ValueError(f"图层「{layer.name}」的类型为 {layer.kind}，请先栅格化。")
            result.append(row)
        return result

    items = pack_layers(psd)
    if not index:
        raise ValueError("PSD 内没有可放大的像素图层。")
    pipeline.write_json(session / "layers.json", {"size": list(psd.size), "layers": items})


def save_psd(session):
    document = pipeline.read_json(session / "layers.json")
    psd = PSDImage.new("RGB", tuple(document["size"]))

    def add_layers(parent, rows):
        for row in rows:
            if "children" in row:
                layer = Group.new(parent)
                add_layers(layer, row["children"])
            else:
                with Image.open(session / row["file"]) as tile:
                    layer = PixelLayer.frompil(tile, parent, left=row["left"], top=row["top"])
            # The setter writes the Unicode tag and a compatible legacy name.
            layer.name = row["name"]
            layer.visible = row["visible"]
            layer.opacity = row["opacity"]
            layer.blend_mode = BlendMode(row["blend"].encode("ascii"))

    add_layers(psd, document["layers"])
    psd.save(session / "result.psd")
    preview = psd.composite(force=True)
    if preview is None:
        preview = Image.new("RGBA", tuple(document["size"]))
    preview.convert("RGBA").save(session / "preview.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("split", "load", "save", "rig"))
    parser.add_argument("session", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--legacy-cache", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    if args.action == "save":
        save_psd(args.session)
        return
    if args.action == "rig":
        rig_model(args.source, args.session)
        return
    source = args.source
    if args.action == "split":
        source = split_image(source, args.session, args.cache, args.legacy_cache,
                             args.seed, args.resolution, args.steps)
    psd = PSDImage.open(source)
    if args.action == "split":
        repair_occlusion(psd)
    unpack_psd(psd, args.session)


if __name__ == "__main__":
    main()
