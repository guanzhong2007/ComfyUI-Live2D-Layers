"""ComfyUI nodes for a single illustration, transparent layers and layered PSD."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote
from uuid import UUID, uuid4

import numpy as np
import torch
from aiohttp import web
from PIL import Image, PngImagePlugin
from scipy.ndimage import distance_transform_edt

import comfy.model_management as model_management
import comfy.utils
import folder_paths
from comfy.cli_args import args
from server import PromptServer

from .layer_adjust import LayerAdjustment

ROOT = Path(__file__).resolve().parent
LAYER_TYPE = "LIVE2D_LAYER_STACK"
CATEGORY = "Live2D 图层"
WEB_DIRECTORY = "./web"
VENDOR_SCRIPTS = {"pixi.min.js", "live2dcubismcore.min.js", "cubism4.min.js"}
RUNTIME_SUFFIXES = (".moc3", ".cmo3", ".png", ".model3.json", ".motion3.json",
                    ".physics3.json", ".exp3.json", ".pose3.json", ".cdi3.json", ".userdata3.json")


def vendor_directory():
    configured = os.environ.get("LIVE2D_VENDOR_DIR")
    root = Path(configured).expanduser() if configured else ROOT / "vendor"
    if all((root / name).is_file() for name in VENDOR_SCRIPTS):
        return root
    raise FileNotFoundError("请将 LIVE2D_VENDOR_DIR 指向存放 Live2D 网页预览组件的目录。")


def motion_outputs():
    root = Path(folder_paths.get_output_directory()).resolve()
    directory = (root / "Live2D" / "Motion").resolve()
    if not directory.is_relative_to(root):
        raise ValueError("Live2D 动作输出须位于 ComfyUI/output 下。")
    return directory


@PromptServer.instance.routes.get("/live2d-layers/vendor/{filename}")
async def live2d_vendor(request):
    name = request.match_info["filename"]
    if name not in VENDOR_SCRIPTS:
        raise web.HTTPNotFound()
    try:
        return web.FileResponse(vendor_directory() / name)
    except FileNotFoundError:
        raise web.HTTPNotFound() from None


@PromptServer.instance.routes.get("/live2d-layers/models/{model_id}/{asset:.*}")
async def live2d_asset(request):
    model_id = request.match_info["model_id"]
    try:
        if UUID(model_id).hex != model_id:
            raise ValueError()
    except ValueError:
        raise web.HTTPNotFound() from None
    root = motion_outputs()
    model_dir = (root / model_id).resolve()
    asset = (model_dir / request.match_info["asset"]).resolve()
    if (model_dir.parent != root or not asset.is_relative_to(model_dir)
            or not asset.name.lower().endswith(RUNTIME_SUFFIXES) or not asset.is_file()):
        raise web.HTTPNotFound()
    return web.FileResponse(asset)


def portable_python():
    configured = os.environ.get("LIVE2D_ENGINE_HOME")
    base = Path(configured).expanduser() if configured else Path.home() / "Live2D"
    for relative in ("see-through-portable/see-through-portable", "see-through-portable", "."):
        python = base / relative / "venv" / "Scripts" / "python.exe"
        if python.is_file() and (python.parents[2] / "app.py").is_file():
            return python.resolve()
    raise FileNotFoundError(f"找不到 See-through 便携版。当前查找目录为 {base}，可用 LIVE2D_ENGINE_HOME 指定。")


def psd_worker(action, session, *options):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1")
    command = [str(portable_python()), "-B", str(ROOT / "psd_worker.py"),
               action, str(session), *map(str, options)]
    try:
        subprocess.run(command, env=env, check=True, stderr=subprocess.PIPE,
                       encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Live2D {action} 失败。\n{error.stderr[-3500:]}") from error
    model_management.throw_exception_if_processing_interrupted()


def session_layers(session):
    manifest = json.loads((session / "layers.json").read_text(encoding="utf-8"))
    tiles = {}
    for path in session.glob("layer-*.png"):
        with Image.open(path) as tile:
            tiles[path.name] = tile.convert("RGBA")
    return manifest, tiles


def tensor_to_pil(image):
    return Image.fromarray(image.detach().cpu().float().clamp(0, 1).mul(255).round().to(torch.uint8).numpy())


class SplitImage:
    """Use the known low-VRAM LayerDiff and Marigold setup."""

    CATEGORY = CATEGORY
    RETURN_TYPES = (LAYER_TYPE,)
    RETURN_NAMES = ("透明图层",)
    FUNCTION = "split"
    DESCRIPTION = "一张角色立绘拆成头发、衣物、五官等透明图层，并修正常见的脖子遮挡。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
                "resolution": ([512, 768, 1024, 1280], {"default": 768}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 60}),
            },
            "optional": {"mask": ("MASK",)},
        }

    def split(self, image, seed, resolution, steps, mask=None):
        if image.shape[0] != 1:
            raise ValueError("AI 拆层一次处理一张图，请拆开图像批次后再运行。")
        source = tensor_to_pil(image[0])
        if source.mode == "RGB" and mask is not None and tuple(mask.shape[1:]) == (source.height, source.width):
            source.putalpha(tensor_to_pil(1 - mask[0]))
        cache = Path(folder_paths.get_user_directory()) / "live2d-layer-cache"
        legacy = os.environ.get("LIVE2D_WORKBENCH_CACHE")
        if model_management.get_torch_device().type == "cuda":
            model_management.unload_all_models()
            model_management.soft_empty_cache()
        with tempfile.TemporaryDirectory(prefix="live2d-split-") as directory:
            session = Path(directory)
            path = session / "input.png"
            source.save(path)
            options = ["--source", path, "--cache", cache, "--seed", seed,
                       "--resolution", resolution, "--steps", steps]
            if legacy:
                options.extend(("--legacy-cache", Path(legacy).expanduser()))
            psd_worker("split", session, *options)
            return (session_layers(session),)


def psd_inputs():
    root = Path(folder_paths.get_input_directory())
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*.psd")
                  if path.is_file())


def psd_path(filename):
    root = Path(folder_paths.get_input_directory()).resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".psd" or not path.is_file():
        raise FileNotFoundError("请将 PSD 放到 ComfyUI/input 下，再在下拉菜单里选取。")
    return path


class LoadPSD:
    CATEGORY = CATEGORY
    RETURN_TYPES = (LAYER_TYPE,)
    RETURN_NAMES = ("透明图层",)
    FUNCTION = "load"
    DESCRIPTION = "接上已有的分层 PSD，跳过重新拆层。支持 8 位 RGB 的像素图层和普通图层组。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"psd": (psd_inputs() or ["（将 PSD 放入 input 文件夹）"],)}}

    @classmethod
    def IS_CHANGED(cls, psd):
        with psd_path(psd).open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def load(self, psd):
        with tempfile.TemporaryDirectory(prefix="live2d-load-") as directory:
            session = Path(directory)
            psd_worker("load", session, "--source", psd_path(psd))
            return (session_layers(session),)


def upscale_rgb(tile, model, device):
    rgba = np.array(tile)
    alpha = rgba[..., 3]
    size = (tile.width * 2, tile.height * 2)
    if not alpha.any():
        return Image.new("RGBA", size)
    # Replace hidden RGB with the nearest visible color before inference.
    # This gives the model meaningful colors around fine transparent edges.
    threshold = max(1, min(192, int(alpha.max())))
    transparent = alpha < threshold
    rgb = rgba[..., :3].copy()
    if transparent.any():
        yy, xx = distance_transform_edt(transparent, return_distances=False, return_indices=True)
        rgb[transparent] = rgb[yy[transparent], xx[transparent]]
    samples = torch.from_numpy(rgb).movedim(-1, 0).unsqueeze(0).to(device, torch.float32) / 255
    tile_edge = 192
    while True:
        try:
            output = comfy.utils.tiled_scale(
                samples, lambda batch: model(batch.float()), tile_x=tile_edge,
                tile_y=tile_edge, overlap=min(24, tile_edge // 4),
                upscale_amount=model.scale, output_device="cpu",
            )
            break
        except Exception as error:
            model_management.raise_non_oom(error)
            if tile_edge <= 64:
                raise
        tile_edge = max(64, tile_edge // 2)
        model_management.soft_empty_cache()
    enlarged = tensor_to_pil(output[0].movedim(0, -1))
    if enlarged.size != size:
        enlarged = enlarged.resize(size, Image.Resampling.LANCZOS)
    enlarged.putalpha(tile.getchannel("A").resize(size, Image.Resampling.LANCZOS))
    return enlarged


class UpscaleLayers:
    CATEGORY = CATEGORY
    RETURN_TYPES = (LAYER_TYPE,)
    RETURN_NAMES = ("2× 透明图层",)
    FUNCTION = "upscale"
    DESCRIPTION = "逐层运行超分模型，统一输出 2×，保留透明边缘、图层前后关系和相对位置。"

    @torch.inference_mode()
    def upscale(self, layers, upscale_model):
        manifest, tiles = layers
        device = upscale_model.patcher.load_device
        estimate = round(192 * 192 * 3 * 4 * upscale_model.scale * 384)
        model_management.load_models_gpu([upscale_model.patcher], memory_required=estimate,
                                         force_full_load=True)
        progress = comfy.utils.ProgressBar(len(tiles))
        result = {}
        for name, tile in tiles.items():
            model_management.throw_exception_if_processing_interrupted()
            result[name] = upscale_rgb(tile, upscale_model, device)
            progress.update(1)
        enlarged = copy.deepcopy(manifest)
        enlarged["size"] = [value * 2 for value in enlarged["size"]]

        def scale_positions(rows):
            for row in rows:
                if "children" in row:
                    scale_positions(row["children"])
                else:
                    row["left"] *= 2
                    row["top"] *= 2

        scale_positions(enlarged["layers"])
        return ((enlarged, result),)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"layers": (LAYER_TYPE,), "upscale_model": ("UPSCALE_MODEL",)}}


class SavePSD:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("合成预览", "PSD 路径")
    OUTPUT_NODE = True
    FUNCTION = "save"
    DESCRIPTION = "输出可编辑分层 PSD，并保存同名透明 PNG 预览。"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"layers": (LAYER_TYPE,),
                         "filename_prefix": ("STRING", {"default": "Live2D/角色-图层2x"})},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def save(self, layers, filename_prefix, prompt=None, extra_pnginfo=None):
        manifest, tiles = layers
        with tempfile.TemporaryDirectory(prefix="live2d-save-") as directory:
            session = Path(directory)
            (session / "layers.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            for filename, tile in tiles.items():
                tile.save(session / filename)
            psd_worker("save", session)
            with Image.open(session / "preview.png") as image:
                preview = image.convert("RGBA")
            folder, base, count, subfolder, _ = folder_paths.get_save_image_path(
                filename_prefix, folder_paths.get_output_directory(), *preview.size)
            # An exclusive create keeps another server using the same output
            # directory from overwriting an earlier PSD.
            while True:
                stem = f"{base}_{count:05d}_"
                psd = Path(folder) / f"{stem}.psd"
                png = Path(folder) / f"{stem}.png"
                if not png.exists():
                    try:
                        stream = psd.open("xb")
                        break
                    except FileExistsError:
                        pass
                count += 1
            try:
                with stream, (session / "result.psd").open("rb") as generated:
                    shutil.copyfileobj(generated, stream)
                metadata = PngImagePlugin.PngInfo()
                if not args.disable_metadata:
                    if prompt is not None:
                        metadata.add_text("prompt", json.dumps(prompt))
                    for key, value in (extra_pnginfo or {}).items():
                        metadata.add_text(key, json.dumps(value))
                preview.save(png, pnginfo=metadata)
            except Exception:
                psd.unlink(missing_ok=True)
                png.unlink(missing_ok=True)
                raise
        result = torch.from_numpy(np.array(preview)).float().div(255).unsqueeze(0)
        return {"ui": {"images": [{"filename": png.name, "subfolder": subfolder, "type": "output"}]},
                "result": (result, str(psd))}


class MotionPreview:
    CATEGORY = CATEGORY
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    FUNCTION = "preview"
    DESCRIPTION = "由分层 PSD 生成 Live2D 网格和参数，在节点内试动作。"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"psd_path": ("STRING", {"forceInput": True})}}

    def preview(self, psd_path):
        psd = Path(psd_path).resolve()
        output = Path(folder_paths.get_output_directory()).resolve()
        if not psd.is_relative_to(output) or psd.suffix.lower() != ".psd" or not psd.is_file():
            raise ValueError("请把「保存分层 PSD 和预览」的 PSD 路径连接到动作预览。")
        vendor_directory()
        root = motion_outputs()
        root.mkdir(parents=True, exist_ok=True)
        model_id = uuid4().hex
        with tempfile.TemporaryDirectory(prefix="live2d-rig-") as directory:
            session = Path(directory)
            psd_worker("rig", session, "--source", psd)
            job = json.loads((session / "job.json").read_text(encoding="utf-8"))
            rig = Path(job["rig_dir"])
            models = list(rig.glob("*.model3.json"))
            if len(models) != 1:
                raise ValueError("PSD2Live 输出中缺少可播放的模型。")
            # Display a completed model only after all relative assets are present.
            with tempfile.TemporaryDirectory(prefix=".rig-", dir=root) as staging:
                files = Path(staging) / model_id
                for path in rig.rglob("*"):
                    if path.is_file() and path.name.lower().endswith(RUNTIME_SUFFIXES):
                        target = files / path.relative_to(rig)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(path, target)
                files.replace(root / model_id)
        url = f"/live2d-layers/models/{model_id}/{quote(models[0].name)}"
        return {"ui": {"live2d_model": [url]}, "result": ()}


NODE_CLASS_MAPPINGS = {
    "Live2DLayerSplitImage": SplitImage,
    "Live2DLayerLoadPSD": LoadPSD,
    "Live2DLayerUpscale2x": UpscaleLayers,
    "Live2DLayerSavePSD": SavePSD,
    "Live2DLayerMotionPreview": MotionPreview,
    "Live2DLayerAdjust": LayerAdjustment,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Live2DLayerSplitImage": "Live2D · AI 拆分透明图层",
    "Live2DLayerLoadPSD": "Live2D · 读取已有分层 PSD",
    "Live2DLayerUpscale2x": "Live2D · 逐层 AI 超分 2×",
    "Live2DLayerSavePSD": "Live2D · 保存分层 PSD 和预览",
    "Live2DLayerMotionPreview": "Live2D · 动作预览与调节",
    "Live2DLayerAdjust": "Live2D · 图层微调",
}
