"""Resumable single-image -> See-through PSD -> PSD2Live model pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
WORK_ROOT = ROOT / "work"
LOG_ROOT = ROOT / "logs"
OUTPUT_ROOT = ROOT / "output"
STAGES = ["environment", "layerdiff", "marigold", "psd", "psd_validation", "rig", "export", "validation"]


class PipelineError(RuntimeError):
    pass


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value) -> str:
    blob = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def slug(value: str) -> str:
    result = re.sub(r"[^\w.-]+", "_", value, flags=re.UNICODE).strip("._-")
    return (result or "character")[:48]


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(path: Path) -> dict:
    config = read_json(path)
    for group in ("paths", "models", "parameters", "validation"):
        if group not in config:
            raise PipelineError(f"Missing config section: {group}")
    return config


def config_fingerprint(config: dict) -> str:
    # Output directories can change during resume; model versions and stage parameters cannot.
    stable = {k: config[k] for k in ("paths", "models", "parameters", "validation")}
    return stable_hash(stable)


def ensure_under(parent: Path, path: Path) -> Path:
    parent_resolved = parent.resolve()
    path_resolved = path.resolve()
    try:
        path_resolved.relative_to(parent_resolved)
    except ValueError as exc:
        raise PipelineError(f"Refusing to use a job path outside its workspace: {path_resolved}") from exc
    return path_resolved


def log(message: str, *handles) -> None:
    line = f"[{timestamp()}] {message}"
    print(line, flush=True)
    for handle in handles:
        handle.write(line + "\n")
        handle.flush()


def append_child_output(line: str, *handles) -> None:
    print(line, end="", flush=True)
    for handle in handles:
        handle.write(line)
        handle.flush()


def run_streaming(command: list[str], cwd: Path, env: dict, *handles) -> tuple[int, str]:
    log("$ " + subprocess.list2cmdline(command), *handles)
    proc = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    collected: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        if line.lstrip().startswith("Loading weights:"):
            continue
        collected.append(line)
        append_child_output(line, *handles)
    return_code = proc.wait()
    return return_code, "".join(collected)


def run_worker(stage: str, config_path: Path, python: Path, input_path: Path, save_dir: Path, *handles) -> str:
    command = [
        str(python),
        str(ROOT / "see_through_worker.py"),
        "--stage",
        stage,
        "--config",
        str(config_path),
        "--input",
        str(input_path),
        "--save-dir",
        str(save_dir),
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8:replace"
    env["HF_HOME"] = str(Path(load_config(config_path)["paths"]["model_cache"]).resolve())
    env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

    return_code, output = run_streaming(command, Path(load_config(config_path)["paths"]["see_through_root"]), env, *handles)
    if return_code == 0:
        return output

    lowered = output.lower()
    oom_terms = ("cuda out of memory", "cuda error: out of memory", "cublas_status_alloc_failed", "outofmemoryerror")
    if stage in ("layerdiff", "marigold") and any(term in lowered for term in oom_terms):
        log("CUDA OOM detected. The worker process has exited and released its model; retrying this stage once with the same safe parameters.", *handles)
        time.sleep(3)
        return_code, retry_output = run_streaming(command, Path(load_config(config_path)["paths"]["see_through_root"]), env, *handles)
        output += "\n--- OOM retry ---\n" + retry_output
        if return_code == 0:
            return output
        lowered += retry_output.lower()

    if any(term in lowered for term in ("ssl: unexpected_eof_while_reading", "client has been closed", "connectionerror", "could not resolve host")):
        reason = "model/network download issue; it was not classified as a VRAM failure"
    elif any(term in lowered for term in oom_terms):
        reason = "CUDA OOM persisted after one safe-parameter retry"
    else:
        reason = f"See-through worker exited with code {return_code}"
    raise PipelineError(f"Stage {stage} failed ({reason})")


def expected_outputs(job_root: Path, stage: str, job: dict) -> list[Path]:
    if stage == "environment":
        return [job_root / "environment.json"]
    if stage == "layerdiff":
        save_dir = Path(job["see_through_save_dir"])
        result = save_dir / "source"
        return [result / "src_img.png", result / "face.png"]
    if stage == "marigold":
        result = Path(job["see_through_save_dir"]) / "source"
        return [result / "info.json"]
    if stage == "psd":
        save_dir = Path(job["see_through_save_dir"])
        return [save_dir / "source.psd", save_dir / "source_depth.psd", save_dir / "source.psd.json"]
    if stage == "psd_validation":
        return [job_root / "psd_preview.png", job_root / "psd_validation.json"]
    if stage == "rig":
        rig_dir = Path(job["rig_dir"])
        return [
            next(iter(rig_dir.rglob("*.model3.json")), rig_dir / "missing.model3.json"),
            next(iter(rig_dir.rglob("*.moc3")), rig_dir / "missing.moc3"),
            next(iter(rig_dir.rglob("*.cmo3")), rig_dir / "missing.cmo3"),
        ]
    if stage == "export":
        return [Path(job["output_dir"]) / "package_manifest.json"]
    if stage == "validation":
        return [Path(job["output_dir"]) / "validation.json"]
    return []


def stage_signature(job: dict, stage: str) -> str:
    return stable_hash(
        {
            "input_sha256": job["input_sha256"],
            "config_fingerprint": job["config_fingerprint"],
            "stage": stage,
            "output_dir": job.get("output_dir") if stage in ("export", "validation") else None,
            "rig_dir": job.get("rig_dir") if stage in ("rig", "export", "validation") else None,
            "see_through_save_dir": job.get("see_through_save_dir") if stage in ("layerdiff", "marigold", "psd") else None,
            "psd_override_sha256": job.get("psd_override_sha256") if stage in ("psd_validation", "rig", "export", "validation") else None,
        }
    )


def stage_is_valid(job_root: Path, job: dict, stage: str) -> bool:
    record = job.get("stages", {}).get(stage, {})
    if record.get("status") != "ok" or record.get("signature") != stage_signature(job, stage):
        return False
    outputs = record.get("outputs", {})
    if not outputs:
        return False
    for path_key, expected_hash in outputs.items():
        path = Path(path_key)
        if not path.is_file() or path.stat().st_size == 0:
            return False
        if expected_hash and sha256_file(path) != expected_hash:
            return False
    return True


def record_stage(job_root: Path, job: dict, stage: str, status: str, outputs: list[Path] | None = None, details: dict | None = None) -> None:
    hashes = {}
    for path in outputs or []:
        if path.is_file():
            hashes[str(path.resolve())] = sha256_file(path)
    job.setdefault("stages", {})[stage] = {
        "status": status,
        "updated_at": timestamp(),
        "signature": stage_signature(job, stage),
        "outputs": hashes,
        "details": details or {},
    }
    write_json(job_root / "job.json", job)


def find_job(input_hash: str, config_hash: str, requested_id: str | None) -> tuple[Path, dict] | None:
    if requested_id:
        path = ensure_under(WORK_ROOT, WORK_ROOT / requested_id)
        state = path / "job.json"
        if not state.is_file():
            raise PipelineError(f"No saved job with id {requested_id}")
        job = read_json(state)
        if job.get("input_sha256") != input_hash:
            raise PipelineError("The resume input image hash does not match the saved job")
        if job.get("config_fingerprint") != config_hash:
            raise PipelineError("Configuration changed since this job was created; start a new job to avoid mixing stage settings")
        return path, job

    candidates = []
    if WORK_ROOT.is_dir():
        for state_path in WORK_ROOT.glob("*/job.json"):
            try:
                job = read_json(state_path)
            except Exception:
                continue
            if job.get("input_sha256") == input_hash and job.get("config_fingerprint") == config_hash:
                candidates.append((state_path.parent, job))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[1].get("created_at", ""), reverse=True)
    return candidates[0]


def make_job(input_path: Path, input_hash: str, config_hash: str, output_override: str | None) -> tuple[Path, dict]:
    display_name = slug(input_path.stem)
    job_id = f"{display_name}_{datetime.now().astimezone().strftime('%Y%m%d-%H%M%S-%f')}_{input_hash[:8]}"
    job_root = WORK_ROOT / job_id
    if job_root.exists():
        raise PipelineError(f"Job directory already exists; refusing to overwrite: {job_root}")
    job_root.mkdir(parents=True)
    input_dir = job_root / "input"
    input_dir.mkdir()
    stored_input = input_dir / ("source" + (input_path.suffix.lower() or ".png"))
    shutil.copy2(input_path, stored_input)

    output_dir = Path(output_override).resolve() if output_override else OUTPUT_ROOT / job_id
    job = {
        "job_id": job_id,
        "created_at": timestamp(),
        "updated_at": timestamp(),
        "status": "running",
        "input_original": str(input_path),
        "input_stored": str(stored_input.resolve()),
        "input_sha256": input_hash,
        "config_fingerprint": config_hash,
        "output_dir": str(output_dir.resolve()),
        "stages": {},
    }
    write_json(job_root / "job.json", job)
    return job_root, job


def add_output_record(job_root: Path, job: dict, stage: str, details: dict | None = None) -> None:
    outputs = expected_outputs(job_root, stage, job)
    missing = [str(path) for path in outputs if not path.is_file() or path.stat().st_size == 0]
    if missing:
        raise PipelineError(f"Stage {stage} did not create expected outputs: {missing}")
    record_stage(job_root, job, stage, "ok", outputs, details)


def _walk_layers(psd, np):
    width, height = psd.width, psd.height
    records = []
    for layer in psd.descendants():
        try:
            if layer.is_group():
                continue
            image = layer.topil()
            if image is None:
                continue
            rgba = image.convert("RGBA")
            alpha = np.asarray(rgba.getchannel("A")) > 0
            pixels = int(alpha.sum())
            if pixels == 0:
                continue
            left = int(getattr(layer, "left", 0))
            top = int(getattr(layer, "top", 0))
            x0, y0 = max(0, left), max(0, top)
            x1, y1 = min(width, left + rgba.width), min(height, top + rgba.height)
            mask = np.zeros((height, width), dtype=np.bool_)
            if x1 > x0 and y1 > y0:
                crop = alpha[y0 - top : y1 - top, x0 - left : x1 - left]
                mask[y0:y1, x0:x1] = crop
            records.append({"name": str(layer.name), "pixels": pixels, "mask": mask})
        except Exception as exc:
            records.append({"name": str(getattr(layer, "name", "?")), "error": str(exc)})
    return records


def _eye_key(name: str) -> tuple[str, str] | None:
    raw = name.strip().lower()
    compact = re.sub(r"[^a-z0-9]", "", raw)
    category = None
    for candidate, tokens in {
        "eyewhite": ("eyewhite", "whiteeye"),
        "irides": ("irides", "iris", "pupil"),
        "eyelash": ("eyelash", "lash"),
        "eyebrow": ("eyebrow", "brow"),
    }.items():
        if any(token in compact for token in tokens):
            category = candidate
            break
    if category is None:
        return None
    if re.search(r"(?:^|[-_\s])(l|left)$", raw) or compact.endswith("left") or compact.endswith("l"):
        side = "l"
    elif re.search(r"(?:^|[-_\s])(r|right)$", raw) or compact.endswith("right") or compact.endswith("r"):
        side = "r"
    else:
        return None
    return category, side


def validate_psd(psd_path: Path, preview_path: Path, report_path: Path, config: dict) -> dict:
    try:
        import numpy as np
        from PIL import Image
        from psd_tools import PSDImage
    except Exception as exc:
        raise PipelineError(f"PSD validation dependencies are missing in the configured venv: {exc}") from exc

    psd = PSDImage.open(psd_path)
    composite = psd.composite()
    if composite is None:
        raise PipelineError("PSD parser opened the file but could not render a composite")
    composite.save(preview_path)

    layers = _walk_layers(psd, np)
    counts = {}
    masks = {}
    for layer in layers:
        key = _eye_key(layer["name"])
        if key is None or "mask" not in layer:
            continue
        counts.setdefault(key[0], {}).setdefault(key[1], 0)
        counts[key[0]][key[1]] += int(layer["pixels"])
        masks.setdefault(key, np.zeros((psd.height, psd.width), dtype=np.bool_))
        masks[key] |= layer["mask"]

    required = config["validation"].get("required_eye_categories", ["eyewhite", "irides"])
    missing = []
    for category in required:
        for side in ("l", "r"):
            if counts.get(category, {}).get(side, 0) <= 0:
                missing.append(f"{category}-{side}")

    overlap = {}
    for side in ("l", "r"):
        iris = masks.get(("irides", side))
        white = masks.get(("eyewhite", side))
        if iris is not None and white is not None:
            iris_pixels = int(iris.sum())
            inside = int(np.logical_and(iris, white).sum())
            overlap[side] = {"iris_pixels": iris_pixels, "overlap_pixels": inside, "ratio": inside / max(iris_pixels, 1)}

    minimum_overlap = float(config["validation"].get("min_iris_white_overlap", 0.10))
    low_overlap = [side for side, values in overlap.items() if values["ratio"] < minimum_overlap]
    report = {
        "status": "failed" if missing or low_overlap else "structural_pass_visual_review_pending",
        "psd_path": str(psd_path),
        "canvas": {"width": psd.width, "height": psd.height},
        "layer_count": len(layers),
        "nonempty_layers": sum(1 for item in layers if "mask" in item),
        "eye_layer_pixel_counts": counts,
        "iris_white_overlap": overlap,
        "missing_required_eye_layers": missing,
        "low_overlap_sides": low_overlap,
        "minimum_iris_white_overlap": minimum_overlap,
        "composite_preview": str(preview_path),
        "warnings": [item for item in layers if "error" in item],
        "visual_checks": {"composite_preview_reviewed": False, "rig_motion_reviewed": False},
    }
    write_json(report_path, report)
    if missing or low_overlap:
        raise PipelineError(f"PSD eye checks failed. Missing={missing}; low iris/white overlap={low_overlap}")
    return report


def _next_attempt(base: Path) -> Path:
    if not base.exists():
        return base
    index = 2
    while True:
        candidate = base.with_name(f"{base.name}_attempt{index:02d}")
        if not candidate.exists():
            return candidate
        index += 1


def stage_environment(config: dict, config_path: Path, job_root: Path, job: dict, python: Path, *handles) -> None:
    save_dir = job_root / "preflight-cache"
    output = run_worker("preflight", config_path, python, Path(job["input_stored"]), save_dir, *handles)
    marker = "LIVE2D_PREFLIGHT_JSON="
    payload = next((line[len(marker) :].strip() for line in output.splitlines() if line.startswith(marker)), None)
    if not payload:
        raise PipelineError("Preflight finished without a structured environment report")
    environment = json.loads(payload)
    if not environment.get("cuda_available") or not environment.get("callables"):
        raise PipelineError(f"Preflight failed: {environment}")
    write_json(job_root / "environment.json", environment)
    record_stage(job_root, job, "environment", "ok", [job_root / "environment.json"], environment)
    log(f"[OK] Stage 1 Environment: {environment.get('gpu')} / torch {environment.get('torch')} / CUDA {environment.get('cuda')}", *handles)


def stage_layerdiff(config: dict, config_path: Path, job_root: Path, job: dict, python: Path, *handles) -> None:
    prior = job.get("stages", {}).get("layerdiff", {})
    current = Path(job["see_through_save_dir"]) if job.get("see_through_save_dir") else None
    if current is None:
        current = job_root / "see-through" / "layerdiff_output"
    if prior.get("status") != "ok" or not stage_is_valid(job_root, job, "layerdiff"):
        save_dir = _next_attempt(current)
        save_dir.mkdir(parents=True, exist_ok=True)
        job["see_through_save_dir"] = str(save_dir.resolve())
        write_json(job_root / "job.json", job)
    save_dir = ensure_under(job_root, Path(job["see_through_save_dir"]))
    run_worker("layerdiff", config_path, python, Path(job["input_stored"]), save_dir, *handles)
    outputs = expected_outputs(job_root, "layerdiff", job)
    if not outputs[1].is_file():
        result_dir = save_dir / "source"
        layer_pngs = [p for p in result_dir.glob("*.png") if p.name not in {"src_img.png", "src_head.png"}]
        if not layer_pngs:
            raise PipelineError(f"LayerDiff produced no part PNGs in {result_dir}")
        outputs[1] = layer_pngs[0]
    record_stage(job_root, job, "layerdiff", "ok", outputs, {"save_dir": str(save_dir), "group_offload": True})
    log("[OK] Stage 2 LayerDiff", *handles)


def clean_marigold_outputs(save_dir: Path, *handles) -> None:
    result = save_dir / "source"
    if not result.is_dir():
        return
    for path in [result / "info.json", *result.glob("*_depth.png"), result / "optimized"]:
        if path.is_file():
            path.unlink()
            log(f"Removed stale job-owned Marigold output: {path}", *handles)
        elif path.is_dir() and path.name == "optimized":
            shutil.rmtree(path)
            log(f"Removed stale job-owned PSD staging directory: {path}", *handles)


def stage_marigold(config: dict, config_path: Path, job_root: Path, job: dict, python: Path, *handles) -> None:
    save_dir = ensure_under(job_root, Path(job.get("see_through_save_dir", "")))
    if not save_dir.is_dir() or not (save_dir / "source" / "src_img.png").is_file():
        raise PipelineError("Cannot run Marigold: LayerDiff checkpoint is missing")
    clean_marigold_outputs(save_dir, *handles)
    run_worker("marigold", config_path, python, Path(job["input_stored"]), save_dir, *handles)
    outputs = expected_outputs(job_root, "marigold", job)
    record_stage(job_root, job, "marigold", "ok", outputs, {"save_dir": str(save_dir), "group_offload": False})
    log("[OK] Stage 3 Marigold", *handles)


def stage_psd(config_path: Path, job_root: Path, job: dict, python: Path, *handles) -> None:
    save_dir = ensure_under(job_root, Path(job.get("see_through_save_dir", "")))
    if not (save_dir / "source" / "info.json").is_file():
        raise PipelineError("Cannot compose PSD: Marigold checkpoint is missing")
    run_worker("psd", config_path, python, Path(job["input_stored"]), save_dir, *handles)
    outputs = expected_outputs(job_root, "psd", job)
    add_output_record(job_root, job, "psd", {"tblr_split": True})
    log("[OK] Stage 4 Layered PSD", *handles)


def active_psd(job: dict) -> Path:
    override = job.get("psd_override")
    if override:
        path = Path(override)
        if path.is_file():
            return path
    return Path(job["see_through_save_dir"]) / "source.psd"


def stage_psd_validation(config: dict, job_root: Path, job: dict, *handles) -> None:
    psd_path = active_psd(job)
    if not psd_path.is_file():
        raise PipelineError(f"PSD not found: {psd_path}")
    report = validate_psd(psd_path, job_root / "psd_preview.png", job_root / "psd_validation.json", config)
    if job.get("psd_override"):
        report["psd_override"] = job["psd_override"]
        write_json(job_root / "psd_validation.json", report)
    outputs = expected_outputs(job_root, "psd_validation", job)
    record_stage(job_root, job, "psd_validation", "ok", outputs, report)
    log(
        f"[OK] Stage 5 PSD validation: {report['layer_count']} layers; eye pixels={report['eye_layer_pixel_counts']}; preview={job_root / 'psd_preview.png'}",
        *handles,
    )


def stage_rig(config: dict, job_root: Path, job: dict, *handles) -> None:
    psd_path = active_psd(job)
    if not psd_path.is_file():
        raise PipelineError(f"PSD not found: {psd_path}")
    exe = Path(config["paths"]["psd2live_exe"]).resolve()
    if not exe.is_file():
        raise PipelineError(f"PSD2Live CLI launcher not found: {exe}")
    params = config["parameters"]
    rig_dir = _next_attempt(job_root / "rig" / "psd2live")
    rig_dir.mkdir(parents=True, exist_ok=True)
    job["rig_dir"] = str(rig_dir.resolve())
    write_json(job_root / "job.json", job)
    command = [
        str(exe),
        "--input",
        str(psd_path),
        "--output",
        str(rig_dir),
        "--lang",
        "zh",
        "--atlas",
        str(params["atlas"]),
        "--mesh-spacing",
        str(params["mesh_spacing"]),
        "--head-strength",
        str(params["head_strength"]),
        "--body-strength",
        str(params["body_strength"]),
    ]
    env = os.environ.copy()
    env["JAVA_TOOL_OPTIONS"] = (env.get("JAVA_TOOL_OPTIONS", "") + " -Dfile.encoding=UTF-8").strip()
    code, output = run_streaming(command, exe.parent, env, *handles)
    if code != 0:
        raise PipelineError(f"PSD2Live CLI exited with code {code}")
    job["rig_dir"] = str(rig_dir.resolve())
    outputs = expected_outputs(job_root, "rig", job)
    add_output_record(job_root, job, "rig", {"command": command, "psd": str(psd_path)})
    log("[OK] Stage 6 PSD2Live Rig", *handles)


def collect_runtime_files(source: Path) -> list[Path]:
    allowed = {".cmo3", ".moc3", ".png", ".json"}
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in allowed)


def stage_export(config_path: Path, job_root: Path, job: dict, *handles) -> None:
    rig_dir = Path(job["rig_dir"])
    if not rig_dir.is_dir():
        raise PipelineError(f"Rig export directory is missing: {rig_dir}")
    destination = Path(job["output_dir"])
    if destination.exists():
        if stage_is_valid(job_root, job, "export"):
            log("[OK] Stage 7 Export already complete; keeping existing package", *handles)
            return
        destination = _next_attempt(destination)
        job["output_dir"] = str(destination.resolve())
        write_json(job_root / "job.json", job)
    files = collect_runtime_files(rig_dir)
    if not files:
        raise PipelineError(f"No runtime files found in {rig_dir}")
    destination.mkdir(parents=True)
    for src in files:
        rel = src.relative_to(rig_dir)
        dst = destination / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    shutil.copy2(active_psd(job), destination / "source.psd")
    shutil.copy2(config_path, destination / "config.json")
    manifest = {
        "job_id": job["job_id"],
        "input_sha256": job["input_sha256"],
        "created_at": timestamp(),
        "source_psd": "source.psd",
        "files": [str(p.relative_to(destination)) for p in sorted(destination.rglob("*")) if p.is_file()],
    }
    write_json(destination / "package_manifest.json", manifest)
    record_stage(job_root, job, "export", "ok", [destination / "package_manifest.json"], manifest)
    log(f"[OK] Stage 7 Export: {destination}", *handles)


def validate_model(output_dir: Path, expected_atlas: int) -> dict:
    files = [p for p in output_dir.rglob("*") if p.is_file()]
    models = [p for p in files if p.name.lower().endswith(".model3.json")]
    moc3 = [p for p in files if p.suffix.lower() == ".moc3"]
    cmo3 = [p for p in files if p.suffix.lower() == ".cmo3"]
    physics = [p for p in files if p.name.lower().endswith(".physics3.json")]
    motions = [p for p in files if p.name.lower().endswith(".motion3.json")]
    textures = [p for p in files if p.suffix.lower() == ".png" and p.name.lower() != "psd_preview.png"]
    checks = {
        "model3_json": bool(models),
        "moc3": bool(moc3),
        "cmo3": bool(cmo3),
        "physics3_json": bool(physics),
        "motion3_json": bool(motions),
        "texture_png": bool(textures),
        "source_psd": (output_dir / "source.psd").is_file(),
    }
    missing_refs = []
    model_payloads = []
    for model_path in models:
        try:
            payload = read_json(model_path)
            model_payloads.append({"path": str(model_path), "json": payload})
            for value in _all_strings(payload):
                if Path(value).suffix.lower() not in {".moc3", ".json", ".png"}:
                    continue
                ref = Path(value)
                resolved = ensure_under(output_dir, model_path.parent / ref)
                if ref.is_absolute():
                    raise PipelineError(f"Model contains a machine-local reference: {value}")
                if not resolved.is_file():
                    missing_refs.append({"model": str(model_path), "reference": value})
        except Exception as exc:
            missing_refs.append({"model": str(model_path), "error": str(exc)})

    texture_info = []
    try:
        from PIL import Image

        for path in textures:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                texture_info.append({"path": str(path.relative_to(output_dir)), "size": list(image.size), "mode": image.mode})
    except Exception as exc:
        missing_refs.append({"texture_error": str(exc)})

    atlas_matches = [item for item in texture_info if item["size"] == [expected_atlas, expected_atlas]]
    checks["atlas_dimensions"] = bool(atlas_matches)
    checks["model_references_exist"] = not missing_refs
    binary_info = []
    for path in moc3 + cmo3:
        with path.open("rb") as f:
            prefix = f.read(4)
        binary_info.append({"path": str(path.relative_to(output_dir)), "bytes": path.stat().st_size, "magic4": prefix.decode("ascii", errors="replace")})
    checks["valid_moc3_signature"] = bool(moc3) and all(
        item["magic4"] == "MOC3" and item["bytes"] > 4 for item in binary_info if item["path"].lower().endswith(".moc3")
    )

    report = {
        "status": "structural_pass_visual_review_pending" if all(checks.values()) else "failed",
        "output_dir": str(output_dir),
        "checks": checks,
        "missing_model_references": missing_refs,
        "texture_info": texture_info,
        "binary_info": binary_info,
        "counts": {"model3": len(models), "moc3": len(moc3), "cmo3": len(cmo3), "physics": len(physics), "motions": len(motions), "textures": len(textures)},
        "visual_review": {"model_loaded_in_viewer": False, "eye_and_blink_motion_reviewed": False, "hair_and_head_motion_reviewed": False},
    }
    return report


def _all_strings(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_strings(item)
    elif isinstance(value, str):
        yield value


def stage_validation(config: dict, job_root: Path, job: dict, *handles) -> None:
    output_dir = Path(job["output_dir"])
    report = validate_model(output_dir, int(config["parameters"]["atlas"]))
    write_json(output_dir / "validation.json", report)
    if report["status"] == "failed":
        record_stage(job_root, job, "validation", "failed", [output_dir / "validation.json"], report)
        raise PipelineError(f"Exported model failed structural validation: {report['checks']}; missing refs={report['missing_model_references']}")
    record_stage(job_root, job, "validation", "ok", [output_dir / "validation.json"], report)
    log(f"[OK] Stage 8 Model structural validation: {report['checks']}", *handles)


def package_model(destination: Path, job_root: Path) -> Path:
    """Create a model ZIP from validated files without machine-specific logs or config."""
    validation = destination / "validation.json"
    if read_json(validation).get("status") == "failed":
        raise PipelineError("A failed model cannot be packaged")
    model_files = [
        path for path in collect_runtime_files(destination)
        if path.name not in {"config.json", "validation.json", "package_manifest.json"}
    ]
    archive = destination.with_name(destination.name + "-model.zip")
    temporary = archive.with_suffix(".zip.partial")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as bundle:
            for path in model_files + [destination / "source.psd"]:
                bundle.write(path, path.relative_to(destination).as_posix())
            preview = job_root / "psd_preview.png"
            if preview.is_file() and not (destination / "after.png").is_file():
                bundle.write(preview, "layered-preview.png")
        with ZipFile(temporary) as bundle:
            bad_entry = bundle.testzip()
        if bad_entry:
            raise PipelineError(f"Model archive checksum failed: {bad_entry}")
        temporary.replace(archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-image See-through + PSD2Live pipeline")
    p.add_argument("--input", required=True, help="Source character image (PNG/JPG/WebP)")
    p.add_argument("--output", help="Final output directory; defaults to output/<name>_<job-id>")
    p.add_argument("--resume", action="store_true", help="Resume the newest saved job for this exact input and config")
    p.add_argument("--job-id", help="Resume a specific job id under work/")
    p.add_argument("--stage", choices=STAGES, help="Force rerun from this stage; successful earlier stages are reused")
    p.add_argument("--safe-vram", action="store_true", default=True, help="Use LayerDiff offload and keep Marigold offload disabled (default)")
    p.add_argument("--skip-layerdiff", action="store_true", help="Reuse the saved LayerDiff checkpoint for this job")
    p.add_argument("--skip-marigold", action="store_true", help="Reuse the saved Marigold checkpoint for this job")
    p.add_argument("--psd-override", help="Use a hand-repaired PSD for PSD validation and downstream rigging")
    p.add_argument("--config", default=str(CONFIG_PATH), help="Config JSON path")
    p.add_argument("--package", action="store_true", help="Build a movable model ZIP after validation")
    return p


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parser().parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise PipelineError(f"Input image does not exist: {input_path}")
    if input_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        raise PipelineError("Supported input extensions are PNG, JPG, JPEG, WebP and BMP")

    python = Path(config["paths"]["python_exe"]).resolve()
    psd2live = Path(config["paths"]["psd2live_exe"]).resolve()
    see_root = Path(config["paths"]["see_through_root"]).resolve()
    if not python.is_file():
        raise PipelineError(f"See-through venv Python not found: {python}")
    if not psd2live.is_file():
        raise PipelineError(f"PSD2Live launcher not found: {psd2live}")
    if not (see_root / "common" / "utils" / "inference_utils.py").is_file():
        raise PipelineError(f"See-through source module not found under {see_root}")

    input_hash = sha256_file(input_path)
    config_hash = config_fingerprint(config)
    existing = find_job(input_hash, config_hash, args.job_id) if (args.resume or args.job_id or args.stage or args.skip_layerdiff or args.skip_marigold) else None
    if existing:
        job_root, job = existing
        if args.output:
            job["output_dir"] = str(Path(args.output).expanduser().resolve())
        log(f"Resuming job {job['job_id']} from {job_root}")
    else:
        if args.resume or args.job_id or args.stage or args.skip_layerdiff or args.skip_marigold:
            raise PipelineError("No matching saved job exists for this input; run once without --resume to create it")
        job_root, job = make_job(input_path, input_hash, config_hash, args.output)
        log(f"Created job {job['job_id']} at {job_root}")

    if args.psd_override:
        override = Path(args.psd_override).expanduser().resolve()
        if not override.is_file():
            raise PipelineError(f"PSD override not found: {override}")
        job["psd_override"] = str(override)
        job["psd_override_sha256"] = sha256_file(override)
        override_dir = job_root / "overrides"
        override_dir.mkdir(exist_ok=True)
        stored = override_dir / "repaired.psd"
        if not stored.exists() or sha256_file(stored) != job["psd_override_sha256"]:
            shutil.copy2(override, stored)
        job["psd_override"] = str(stored.resolve())
        write_json(job_root / "job.json", job)

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{job['job_id']}.log"
    job_log_path = job_root / "pipeline.log"
    with log_path.open("a", encoding="utf-8", buffering=1) as global_log, job_log_path.open("a", encoding="utf-8", buffering=1) as job_log:
        handles = (global_log, job_log)
        job["status"] = "running"
        job["updated_at"] = timestamp()
        write_json(job_root / "job.json", job)
        start_index = STAGES.index(args.stage) if args.stage else 0
        if args.stage:
            for name in STAGES[start_index:]:
                if name in job.get("stages", {}):
                    job["stages"][name]["status"] = "invalidated"
            write_json(job_root / "job.json", job)

        skip_flags = {"layerdiff": args.skip_layerdiff, "marigold": args.skip_marigold}
        for index, stage in enumerate(STAGES):
            if index < start_index:
                if not stage_is_valid(job_root, job, stage):
                    raise PipelineError(f"Cannot start at {args.stage}: earlier stage {stage} is not a valid checkpoint")
                log(f"[OK] Stage {index + 1} {stage} reused", *handles)
                continue

            if skip_flags.get(stage, False):
                if not stage_is_valid(job_root, job, stage):
                    raise PipelineError(f"--skip-{stage} requires a valid saved checkpoint")
                log(f"[OK] Stage {index + 1} {stage} skipped using saved checkpoint", *handles)
                continue

            if not args.stage and stage_is_valid(job_root, job, stage):
                log(f"[OK] Stage {index + 1} {stage} reused", *handles)
                continue

            log(f"[RUN] Stage {index + 1} {stage}", *handles)
            try:
                if stage == "environment":
                    stage_environment(config, config_path, job_root, job, python, *handles)
                elif stage == "layerdiff":
                    stage_layerdiff(config, config_path, job_root, job, python, *handles)
                elif stage == "marigold":
                    stage_marigold(config, config_path, job_root, job, python, *handles)
                elif stage == "psd":
                    stage_psd(config_path, job_root, job, python, *handles)
                elif stage == "psd_validation":
                    stage_psd_validation(config, job_root, job, *handles)
                elif stage == "rig":
                    stage_rig(config, job_root, job, *handles)
                elif stage == "export":
                    stage_export(config_path, job_root, job, *handles)
                elif stage == "validation":
                    stage_validation(config, job_root, job, *handles)
            except Exception as exc:
                job["status"] = "failed"
                job["updated_at"] = timestamp()
                job["failure"] = {"stage": stage, "message": str(exc), "time": timestamp()}
                if job.get("stages", {}).get(stage, {}).get("status") != "failed":
                    job.setdefault("stages", {})[stage] = {
                        "status": "failed",
                        "updated_at": timestamp(),
                        "signature": stage_signature(job, stage),
                        "details": {"message": str(exc)},
                    }
                write_json(job_root / "job.json", job)
                log(f"[FAIL] Stage {index + 1} {stage}: {exc}", *handles)
                raise

        job["status"] = "structural_pass_visual_review_pending"
        job["updated_at"] = timestamp()
        job.pop("failure", None)
        write_json(job_root / "job.json", job)
        log(f"Pipeline files ready. Visual motion review is still required. Output: {job['output_dir']}", *handles)

    destination = Path(job["output_dir"])
    if destination.is_dir():
        shutil.copy2(job_log_path, destination / "pipeline.log")
    if args.package:
        archive = package_model(destination, job_root)
        log(f"Model ZIP: {archive}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[FATAL] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
