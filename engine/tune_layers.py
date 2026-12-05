"""Adjust an editable PSD and export a fresh Live2D model ZIP."""

import argparse
from pathlib import Path

from PIL import ImageChops, ImageDraw
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer

import run_live2d as pipeline


def layer_key(layer):
    names = [layer.name]
    while layer.parent is not None and not isinstance(layer.parent, PSDImage):
        layer = layer.parent
        names.append(layer.name)
    return "/".join(reversed(names))


def get_layer(psd, name):
    match = [layer for layer in psd.descendants() if layer_key(layer).casefold() == name.casefold()]
    if not match and "/" not in name:
        match = [layer for layer in psd.descendants() if layer.name.casefold() == name.casefold()]
    if len(match) != 1:
        raise ValueError(f"Layer must match exactly once: {name} ({len(match)} matches)")
    return match[0]


def move_relative(layer, target, above):
    group = layer.parent
    if layer is target or group is not target.parent:
        raise ValueError("Draw-order edits must be between separate layers in the same group.")
    group.remove(layer)
    group.insert(group.index(target) + int(above), layer)


def fix_eye_order(psd):
    changes = []
    for side in ("l", "r"):
        try:
            pupil = get_layer(psd, f"irides-{side}")
            white = get_layer(psd, f"eyewhite-{side}")
        except ValueError:
            continue
        if pupil.parent is white.parent and pupil.parent.index(pupil) < white.parent.index(white):
            move_relative(pupil, white, True)
            changes.append({"layer": layer_key(pupil), "above": layer_key(white)})
    return changes


def repair_occlusion(psd):
    """Correct common layer order failures from single-image decomposition."""
    changes = fix_eye_order(psd)
    try:
        neck = get_layer(psd, "neck")
        face = get_layer(psd, "face")
    except ValueError:
        return changes
    group = neck.parent
    if group is not face.parent:
        return changes
    face_index = group.index(face)
    if group.index(neck) <= face_index:
        return changes
    anchors = [layer for layer in group if layer is face or layer.name.casefold() in {"ears-l","ears-r"}]
    anchor = min(anchors, key=group.index)
    face_height = face.bottom - face.top
    new_top = face.bottom - round(face_height * .24)
    # Sometimes the neck split contains an entire inpainted scalp. Remove the
    # hidden upper part while keeping enough overlap for the jaw to turn.
    if (isinstance(neck, PixelLayer) and neck.top < face.top + face_height*.45
            and neck.bottom > face.bottom and neck.top < new_top < neck.bottom):
        left, top, right, bottom = neck.bbox
        box = (left,new_top,right,bottom)
        cropped = neck.composite(viewport=box).convert("RGBA")
        if cropped.getchannel("A").getbbox():
            slot = group.index(neck)
            group.remove(neck)
            neck = PixelLayer.frompil(cropped,group,name="neck",left=left,top=new_top)
            group.insert(slot,neck)
            changes.append({"layer":"neck","trim_above":new_top})
    move_relative(neck,anchor,False)
    changes.append({"layer":"neck","below":layer_key(anchor)})
    return changes


def split_collar(psd, shirt_name, neck_name, box=None):
    shirt = get_layer(psd, shirt_name)
    neck = get_layer(psd, neck_name)
    group = shirt.parent
    if isinstance(shirt, PixelLayer) is False or neck.parent is not group:
        raise ValueError("The collar preset needs a pixel shirt layer and a neck layer in the same group.")
    if any(layer.name == f"{shirt.name} rear collar" for layer in group):
        raise ValueError("A rear collar layer already exists. Start from the original PSD for another collar split.")
    left, top, right, bottom = shirt.bbox
    if box is None:
        nx, ny, nx2, ny2 = neck.bbox
        cap = min(ny2 - 4, top + round((nx2-nx)*.22))
        box = [max(nx-round((nx2-nx)*.42), left), max(top, ny),
               min(nx2+round((nx2-nx)*.42), right), cap]
    if not isinstance(box, list) or len(box) != 4 or any(type(number) is not int for number in box):
        raise ValueError("Collar box must contain four integer PSD coordinates [left, top, right, bottom].")
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(x0, left), max(y0, top), min(x1, right), min(y1, bottom)
    if not (x1 > x0 and y1 > y0):
        raise ValueError("The rear collar box does not intersect the shirt. Use the layer bounds to set a box.")

    frame = shirt.composite(viewport=shirt.bbox).convert("RGBA")
    alpha = frame.getchannel("A")
    front = frame.copy()
    rear = frame.copy()
    front_alpha = alpha.copy()
    ImageDraw.Draw(front_alpha).rectangle((x0-left,y0-top,x1-left-1,y1-top-1), fill=0)
    front.putalpha(front_alpha)
    # The two-pixel overlap prevents a gap as body and neck are deformed.
    rear_alpha = alpha.copy()
    crop_box = (x0-left, y0-top, x1-left, min(y1-top+2,alpha.height))
    rear_alpha = ImageChops.subtract(rear_alpha, rear_alpha)
    rear_alpha.paste(alpha.crop(crop_box), crop_box[:2])
    rear.putalpha(rear_alpha)
    if not (front_alpha.getbbox() and rear_alpha.getbbox()):
        raise ValueError("The crop would leave an empty shirt component.")

    name = shirt.name
    shirt_index = group.index(shirt)
    group.remove(shirt)
    for picture, layer_name, index in (
            (front, name, shirt_index),
            (rear, f"{name} rear collar", None)):
        px, py, rx, ry = picture.getchannel("A").getbbox()
        piece = PixelLayer.frompil(picture.crop((px,py,rx,ry)), group, name=layer_name,
                                   left=left+px, top=top+py)
        group.insert(group.index(neck) if index is None else index, piece)
    return {"layer": shirt_name, "behind": neck_name, "split_box": [x0,y0,x1,y1]}


def apply_edits(psd, edits):
    result = []
    for edit in edits:
        layer = get_layer(psd, edit["layer"])
        if "above" in edit or "below" in edit:
            if "above" in edit and "below" in edit:
                raise ValueError("Use either above or below in a single operation.")
            above = "above" in edit
            move_relative(layer, get_layer(psd, edit["above" if above else "below"]), above)
        if "dx" in edit or "dy" in edit:
            dx, dy = edit.get("dx", 0), edit.get("dy", 0)
            if layer.is_group() or type(dx) is not int or type(dy) is not int:
                raise ValueError("Pixel shifts need an individual layer and integer coordinates.")
            layer.left += dx
            layer.top += dy
        if "name" in edit:
            if not isinstance(edit["name"], str) or not edit["name"].strip():
                raise ValueError("A new layer name must be a nonempty string.")
            layer.name = edit["name"]
        result.append(edit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--preset", choices=("auto", "collar", "none"), default="auto")
    parser.add_argument("--edits", type=Path)
    parser.add_argument("--output")
    args = parser.parse_args()
    source = args.input.resolve()
    if source.suffix.casefold() != ".psd" or not source.is_file():
        parser.error("An existing layered PSD is required.")
    config = pipeline.load_config(args.config)
    edit_spec = pipeline.read_json(args.edits) if args.edits else {}
    job_root, job = pipeline.make_job(source, pipeline.sha256_file(source), pipeline.config_fingerprint(config),
                                      args.output)
    psd = PSDImage.open(Path(job["input_stored"]))
    if psd.depth != 8 or psd.color_mode.name != "RGB":
        parser.error("Tune input needs an RGB 8-bit PSD.")
    psd.composite(force=True).save(job_root / "before.png")
    changes = repair_occlusion(psd) if args.preset != "none" else []
    if args.preset == "collar" or "collar" in edit_spec:
        collar = edit_spec.get("collar", {})
        changes.append(split_collar(psd, collar.get("shirt", "topwear"),
                                   collar.get("neck", "neck"), collar.get("box")))
    changes.extend(apply_edits(psd, edit_spec.get("edits", [])))
    tuned = job_root / "tuned.psd"
    psd.save(tuned)
    job["psd_override"] = str(tuned)
    job["psd_override_sha256"] = pipeline.sha256_file(tuned)
    pipeline.write_json(job_root / "job.json", job)
    layer_report = {
        "canvas": [psd.width, psd.height], "order": "back-to-front",
        "changes": changes, "layers": [{"path": layer_key(layer), "box": list(layer.bbox)}
                                       for layer in psd.descendants() if not layer.is_group()]
    }
    pipeline.write_json(job_root / "layers.json", layer_report)
    log_file = job_root / "pipeline.log"
    with log_file.open("w", encoding="utf-8", buffering=1) as log:
        pipeline.log(f"Tuning output for {source.name}", log)
        pipeline.stage_psd_validation(config, job_root, job, log)
        pipeline.stage_rig(config, job_root, job, log)
        pipeline.stage_export(args.config, job_root, job, log)
        pipeline.stage_validation(config, job_root, job, log)
    destination = Path(job["output_dir"])
    for filename in ("before.png", "layers.json", "pipeline.log"):
        (destination / filename).write_bytes((job_root / filename).read_bytes())
    (destination / "after.png").write_bytes((job_root / "psd_preview.png").read_bytes())
    archive = pipeline.package_model(destination, job_root)
    print(f"PSD preview, layer list and model: {destination}\nModel ZIP: {archive}", flush=True)


if __name__ == "__main__":
    main()
