"""Run one See-through stage in its own process so CUDA models are released."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path


def _ram_metrics() -> dict:
    try:
        import psutil  # type: ignore

        mem = psutil.virtual_memory()
        return {"ram_used_bytes": int(mem.used), "ram_available_bytes": int(mem.available)}
    except Exception:
        return {}


def _gpu_metrics(torch) -> dict:
    result = {"cuda_available": bool(torch.cuda.is_available())}
    if not result["cuda_available"]:
        return result
    torch.cuda.synchronize()
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    result.update(
        {
            "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda,
            "vram_total_bytes": int(total_bytes),
            "vram_free_bytes": int(free_bytes),
            "vram_used_bytes": int(total_bytes - free_bytes),
            "vram_allocated_bytes": int(torch.cuda.memory_allocated(0)),
            "vram_reserved_bytes": int(torch.cuda.memory_reserved(0)),
            "vram_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        }
    )
    result.update(_ram_metrics())
    return result


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _setup_see_through(config: dict):
    paths = config["paths"]
    root = Path(paths["see_through_root"]).resolve()
    if not (root / "app.py").is_file():
        raise FileNotFoundError(f"See-through root has no app.py: {root}")

    os.chdir(root)
    os.environ["HF_HOME"] = str(Path(paths["model_cache"]).resolve())
    os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    optional_paths = [root / "inference" / "scripts", root / "common", root]
    for item in optional_paths:
        if item.is_dir() and str(item) not in sys.path:
            sys.path.insert(0, str(item))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in the configured See-through venv")
    torch.cuda.init()
    torch.cuda.set_device(0)
    return root, torch


def _print_metrics(label: str, metrics: dict) -> None:
    print(f"LIVE2D_METRICS_JSON={json.dumps({'label': label, **metrics}, ensure_ascii=False)}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["preflight", "layerdiff", "marigold", "psd"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--save-dir", required=True)
    args = parser.parse_args()

    config = _load_config(Path(args.config))
    root, torch = _setup_see_through(config)
    params = config["parameters"]
    image_path = Path(args.input).resolve()
    save_dir = Path(args.save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "reset_peak_memory_stats"):
        torch.cuda.reset_peak_memory_stats(0)
    _print_metrics("before", _gpu_metrics(torch))
    print(f"See-through root: {root}", flush=True)
    print(f"Input: {image_path}", flush=True)
    print(f"Save directory: {save_dir}", flush=True)
    print(f"Python: {platform.python_version()}", flush=True)

    if args.stage == "preflight":
        import cv2
        import numpy
        import PIL
        import psd_tools

        from utils.inference_utils import apply_layerdiff, apply_marigold, further_extr

        versions = {
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "cuda": torch.version.cuda,
            "opencv": cv2.__version__,
            "numpy": numpy.__version__,
            "pillow": PIL.__version__,
            "psd_tools": psd_tools.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0),
            "callables": all(callable(fn) for fn in (apply_layerdiff, apply_marigold, further_extr)),
        }
        print(f"LIVE2D_PREFLIGHT_JSON={json.dumps(versions, ensure_ascii=False)}", flush=True)
        _print_metrics("after", _gpu_metrics(torch))
        return 0

    from utils.inference_utils import apply_layerdiff, apply_marigold, further_extr

    stem = image_path.stem
    result_dir = save_dir / stem
    started = time.time()
    try:
        if args.stage == "layerdiff":
            print(
                "LayerDiff parameters: "
                f"resolution={params['layerdiff_resolution']}, "
                f"steps={params['steps']}, seed={params['seed']}, "
                "cache_tag_embeds=True, group_offload=True",
                flush=True,
            )
            apply_layerdiff(
                str(image_path),
                config["models"]["layerdiff"],
                num_inference_steps=int(params["steps"]),
                seed=int(params["seed"]),
                save_dir=str(save_dir),
                resolution=int(params["layerdiff_resolution"]),
                disable_progressbar=False,
                cache_tag_embeds=True,
                group_offload=True,
            )
        elif args.stage == "marigold":
            print(
                "Marigold parameters: "
                f"resolution={params['depth_resolution']}, seed={params['seed']}, "
                "cache_tag_embeds=True, group_offload=False",
                flush=True,
            )
            apply_marigold(
                str(image_path),
                config["models"]["marigold"],
                save_dir=str(save_dir),
                seed=int(params["seed"]),
                resolution=int(params["depth_resolution"]),
                disable_progressbar=False,
                cache_tag_embeds=True,
                group_offload=False,
            )
        else:
            print("PSD parameters: rotate=False, save_to_psd=True, tblr_split=True", flush=True)
            if not result_dir.is_dir():
                raise FileNotFoundError(f"LayerDiff result folder is missing: {result_dir}")
            further_extr(
                str(result_dir),
                rotate=False,
                save_to_psd=True,
                tblr_split=True,
            )

        if args.stage in ("layerdiff", "marigold") and not (result_dir / "src_img.png").is_file():
            raise RuntimeError(f"Stage returned without the expected source snapshot: {result_dir}")
        print(f"Stage duration seconds: {time.time() - started:.2f}", flush=True)
        _print_metrics("after", _gpu_metrics(torch))
        return 0
    except Exception:
        traceback.print_exc()
        _print_metrics("failed", _gpu_metrics(torch))
        return 1
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
