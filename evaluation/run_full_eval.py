#!/usr/bin/env python3
"""
Comprehensive PIE-Bench evaluation script.

Runs image editing on a fixed sample of PIE-Bench examples, evaluates results
with PIE-Bench metrics + blur metrics, and generates scale-by-scale comparison
figures.

Usage:
    # Basic run with AREdit on GPU 7
    python evaluation/run_full_eval.py --method aredit --gpus 7 \
        --output-dir test_outputs/aredit_eval

    # Multi-GPU with 50 samples
    python evaluation/run_full_eval.py --method aredit --gpus 6,7 \
        --output-dir test_outputs/aredit_eval --num-samples 50

    # Skip inference (evaluate existing results only)
    python evaluation/run_full_eval.py --method aredit --gpus 7 \
        --output-dir test_outputs/aredit_eval --skip-inference

    # AVSI Robust method
    python evaluation/run_full_eval.py --method avsi_robust --gpus 6,7 \
        --output-dir test_outputs/avsi_eval --num-samples 50

    # Override edit config parameters (e.g. gamma for AREdit)
    python evaluation/run_full_eval.py --method aredit --gpus 7 \
        --output-dir test_outputs/aredit_gamma6 \
        --edit-override gamma=6 threshold=0.3

    # Run on a single specific example by key
    python evaluation/run_full_eval.py --method aredit --gpus 7 \
        --output-dir test_outputs/aredit_eval --example-key 000000000010
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    Task,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

# At the top of main(), before any work:
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(name)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)
# ---------------------------------------------------------------------------
# Ensure project root is importable
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.artifact_score import ArtifactMetricColumns, add_artifact_score_to_rows
from evaluation.metrics import brenner_gradient, cpbd, tenengrad, variance_of_laplacian
from evaluation.metrics_calculator import (
    MetricsCalculator,
    calculate_metric,
    mask_decode,
)
from evaluation.utils import generate_html_report, save_comparison_figures

# Only used inside worker processes (deferred import to avoid CUDA init in main)
# from AREdit.utils import get_scale_schedule_from_resolution, load_image, save_image


# ---------------------------------------------------------------------------
# Progress helpers (single-worker local bar / multi-worker shared counters)
# ---------------------------------------------------------------------------


class ImageSpeedColumn(ProgressColumn):
    """Renders processing speed as 'X.XX s/img'."""

    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        if speed is None or speed == 0:
            return Text("-- s/img", style="progress.data.speed")
        return Text(f"{1.0 / speed:.2f} s/img", style="progress.data.speed")


class _ProgressTracker:
    """Thin wrapper: local rich.Progress in single-worker mode, shared counter otherwise."""

    def __init__(self, total: int, description: str, shared_counter=None):
        self._shared = shared_counter
        if shared_counter is None:
            self._progress = Progress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                ImageSpeedColumn(),
                TimeElapsedColumn(),
                TimeRemainingColumn(),
                TextColumn("{task.fields[status]}"),
            )
            self._progress.start()
            self._task = self._progress.add_task(description, total=total, status="")
        else:
            self._progress = None

    def advance(self, status: str = ""):
        if self._progress is not None:
            self._progress.update(self._task, advance=1, status=status)
        else:
            self._shared.value += 1

    def update_status(self, status: str):
        if self._progress is not None:
            self._progress.update(self._task, status=status)

    def stop(self):
        if self._progress is not None:
            self._progress.stop()


def _pending_worker_summaries(
    async_results: list,
    counters: list,
    totals: List[int],
    labels: List[str],
) -> List[str]:
    """Return concise per-worker progress strings for workers still running."""
    pending: List[str] = []
    for i, result in enumerate(async_results):
        if result.ready():
            continue
        label = labels[i] if i < len(labels) else f"Worker {i + 1}"
        total = totals[i] if i < len(totals) else 0
        completed = counters[i].value if i < len(counters) else 0
        pending.append(f"{label}={completed}/{total}")
    return pending


def _monitor_workers(
    async_results: list,
    counters: list,
    totals: List[int],
    labels: List[str],
    ready_counter=None,
    poll_interval: float = 0.5,
    timeout_seconds: Optional[float] = None,
    phase_label: str = "worker phase",
) -> list:
    """Display a unified rich Progress with one task per worker.

    If *ready_counter* is provided, wait for all workers to signal readiness
    (e.g. after model loading) before showing the progress bars so that model-
    loading messages are not obscured.

    If *timeout_seconds* is set, each waiting stage is bounded; if exceeded,
    a TimeoutError is raised with the currently pending workers.
    """

    def _check_timeout(start_time: float, stage: str) -> None:
        if timeout_seconds is None:
            return
        elapsed = time.monotonic() - start_time
        if elapsed <= timeout_seconds:
            return
        pending = _pending_worker_summaries(async_results, counters, totals, labels)
        pending_text = ", ".join(pending) if pending else "none"
        raise TimeoutError(
            f"[{phase_label}] Timeout after {elapsed:.1f}s while waiting for {stage}. Pending workers: {pending_text}"
        )

    num_workers = len(async_results)
    if ready_counter is not None:
        logger.info(f"[Progress] Waiting for {num_workers} workers to finish loading...")
        ready_start = time.monotonic()
        while ready_counter.value < num_workers:
            # Check if any worker crashed during loading
            if any(r.ready() for r in async_results):
                for r in async_results:
                    if r.ready():
                        r.get()  # raises if worker failed
            _check_timeout(ready_start, "workers to finish loading")
            time.sleep(poll_interval)
        logger.info(f"[Progress] All {num_workers} workers ready. Starting progress bars.")

    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        ImageSpeedColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    ) as progress:
        tasks = [progress.add_task(label, total=total) for label, total in zip(labels, totals)]
        progress_start = time.monotonic()
        while not all(r.ready() for r in async_results):
            for i, counter in enumerate(counters):
                progress.update(tasks[i], completed=counter.value)
            _check_timeout(progress_start, "workers to complete")
            time.sleep(poll_interval)
        # Final update
        for i, counter in enumerate(counters):
            progress.update(tasks[i], completed=counter.value)

    if timeout_seconds is None:
        return [r.get() for r in async_results]

    collect_start = time.monotonic()
    collected = []
    for i, result in enumerate(async_results):
        elapsed = time.monotonic() - collect_start
        remaining = timeout_seconds - elapsed
        if remaining <= 0:
            pending = _pending_worker_summaries(async_results, counters, totals, labels)
            pending_text = ", ".join(pending) if pending else "none"
            raise TimeoutError(
                f"[{phase_label}] Timeout while collecting worker results. Pending workers: {pending_text}"
            )
        collected.append(result.get(timeout=remaining))
    return collected


# ---------------------------------------------------------------------------
# PIE-Bench metric names
# ---------------------------------------------------------------------------
PIE_BENCH_METRICS = [
    "structure_distance",
    "psnr_unedit_part",
    "lpips_unedit_part",
    "mse_unedit_part",
    "ssim_unedit_part",
    "clip_similarity_source_image",
    "clip_similarity_target_image",
    "clip_similarity_target_image_edit_part",
]

BLUR_METRICS = [
    "vol",  # variance of Laplacian
    "tenengrad",
    "brenner",
    "cpbd",
]

# Keep bg-preservation terms in the CSV even though artifact_score excludes them.
ARTIFACT_COMPONENT_METRICS = [
    "niqe",
    "brisque",
    "lpips_bg",
    "gmsd_bg",
    "musiq",
]

ARTIFACT_METRICS = ARTIFACT_COMPONENT_METRICS + ["artifact_score"]

ALL_METRICS = PIE_BENCH_METRICS + BLUR_METRICS + ARTIFACT_METRICS


# ===================================================================
# Sampling
# ===================================================================


def sample_examples(
    annotation_file: Dict[str, Any],
    num_samples: Optional[int],
    seed: int,
    output_dir: Path,
) -> Dict[str, Any]:
    """Return a fixed set of example keys, caching them to disk.

    On the first call the sampled keys are written to
    ``output_dir/sampled_keys.json``.  Subsequent calls load them from disk
    so that the exact same examples are always used.
    """
    cache_path = output_dir / "sampled_keys.json"

    if cache_path.exists():
        with open(cache_path) as f:
            saved = json.load(f)
        cached_keys: List[str] = saved["keys"]
        # Only keep keys that still exist in the annotation file
        valid_keys = [k for k in cached_keys if k in annotation_file]
        logger.info(f"[Sampling] Loaded {len(valid_keys)} cached keys from {cache_path}")
        return {k: annotation_file[k] for k in valid_keys}

    all_keys = list(annotation_file.keys())
    if num_samples is not None and num_samples < len(all_keys):
        # Stratified sampling: pick proportionally from each category
        rng = np.random.RandomState(seed)
        by_cat: Dict[str, List[str]] = {}
        for k, v in annotation_file.items():
            cat = v["editing_type_id"]
            by_cat.setdefault(cat, []).append(k)

        sampled_keys: List[str] = []
        remaining = num_samples
        cats = sorted(by_cat.keys())
        for i, cat in enumerate(cats):
            # Distribute remaining evenly across remaining categories
            per_cat = remaining // (len(cats) - i)
            chosen = rng.choice(by_cat[cat], size=min(per_cat, len(by_cat[cat])), replace=False).tolist()
            sampled_keys.extend(chosen)
            remaining -= len(chosen)

        # Deterministic sort so order is reproducible
        sampled_keys.sort()
    else:
        sampled_keys = sorted(all_keys)

    # Save
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(
            {"seed": seed, "num_samples": num_samples, "keys": sampled_keys},
            f,
            indent=2,
        )
    logger.info(f"[Sampling] Sampled {len(sampled_keys)} keys (seed={seed}), saved to {cache_path}")

    return {k: annotation_file[k] for k in sampled_keys}


# ===================================================================
# Inference workers  (reuses patterns from run_pie_bench.py)
# ===================================================================


def _build_hydra_cfg(
    method: str,
    device: str = "cuda:0",
    edit_overrides: Optional[Dict[str, Any]] = None,
    runtime_seed: Optional[int] = None,
    edit_config: str = "default",
    model_config: str = "default",
) -> Any:
    """Build an OmegaConf config that mirrors the Hydra YAML defaults.

    Args:
        method: Editing method name.
        device: Device string (e.g. "cuda:0").
        edit_overrides: Optional dict of ``cfg.edit`` overrides.
            Values are raw strings; they are cast to match the existing
            config field type (or auto-cast for new keys).
        runtime_seed: Optional override for ``cfg.runtime.seed`` (inference seed).
        edit_config: Name (without ``.yaml``) of the preset under
            ``evaluation/conf/edit/`` to load — e.g. ``"ep_ctarcfg"`` to
            select the GeoCFG-A2 preset. Defaults to ``"default"``.
        model_config: Name (without ``.yaml``) of the preset under
            ``evaluation/conf/model/`` to load — e.g. ``"infinity_8b"`` to
            select the 8B model. Defaults to ``"default"`` (the 2B model).
    """
    from omegaconf import OmegaConf

    # Load the three default YAML files
    conf_dir = _SCRIPT_DIR / "conf"
    base = OmegaConf.load(conf_dir / "config.yaml")
    model_yaml = conf_dir / "model" / f"{model_config}.yaml"
    if not model_yaml.is_file():
        raise FileNotFoundError(
            f"Model-config preset {model_config!r} not found: {model_yaml} "
            f"does not exist. Place a YAML file there or use the default."
        )
    model_cfg = OmegaConf.load(model_yaml)
    edit_yaml = conf_dir / "edit" / f"{edit_config}.yaml"
    if not edit_yaml.is_file():
        raise FileNotFoundError(
            f"Edit-config preset {edit_config!r} not found: {edit_yaml} "
            f"does not exist. Place a YAML file there or use the default."
        )
    edit_cfg = OmegaConf.load(edit_yaml)
    logging_cfg = OmegaConf.load(conf_dir / "logging" / "default.yaml")

    cfg = OmegaConf.merge(base, {"model": model_cfg, "edit": edit_cfg, "logging": logging_cfg})
    cfg.method = method
    cfg.runtime.device = device
    if runtime_seed is not None:
        cfg.runtime.seed = int(runtime_seed)
    # Disable wandb entirely
    cfg.logging.mode = "disabled"

    # Apply CLI edit overrides with type-aware casting
    if edit_overrides:
        for key, value_str in edit_overrides.items():
            typed_value = _cast_override_value(cfg.edit, key, value_str)
            OmegaConf.update(cfg, f"edit.{key}", typed_value)

    return cfg


def worker_inference(
    gpu_id: int,
    items: List[Tuple[str, Dict]],
    method: str,
    data_path_str: str,
    output_path_str: str,
    worker_idx: int,
    total_workers: int,
    edit_overrides: Optional[Dict[str, Any]] = None,
    runtime_seed: Optional[int] = None,
    progress_counter=None,
    ready_counter=None,
    edit_config: str = "default",
    model_config: str = "default",
) -> Tuple[int, int, int, float]:
    """Run editing on a single GPU for a chunk of items."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    from omegaconf import OmegaConf

    cfg = _build_hydra_cfg(
        method,
        device="cuda:0",
        edit_overrides=edit_overrides,
        runtime_seed=runtime_seed,
        edit_config=edit_config,
        model_config=model_config,
    )

    logger.info(f"\n[Worker {worker_idx}/{total_workers}] Starting on GPU {gpu_id}")
    logger.info(f"[Worker {worker_idx}/{total_workers}] Processing {len(items)} images")

    # Lazy imports to avoid CUDA init in main process
    from AREdit.utils import get_scale_schedule_from_resolution, load_image, save_image
    from evaluation.utils import call_edit_image, create_editor, load_models

    infinity, vae, text_encoder, text_tokenizer = load_models(cfg)
    editor = create_editor(method, infinity, vae, text_encoder, text_tokenizer, cfg)
    logger.info(f"[Worker {worker_idx}/{total_workers}] Models loaded.")
    if ready_counter is not None:
        ready_counter.value += 1

    data_path = Path(data_path_str)
    output_path = Path(output_path_str)
    save_scale_images = os.environ.get("RUN_FULL_EVAL_SKIP_COMPARISONS") != "1"

    processed = 0
    skipped = 0
    failed = 0
    total_time = 0.0

    # GeoCFG-A2 (plan §4.6): reset the parser-fallback counters at the
    # start of each worker so the strict-threshold check fires on this
    # worker's slice in isolation, and only enforce it for the dcre
    # editor that actually consumes the parser output. The
    # ``last_checked_cat0_total`` sentinel keeps the periodic check
    # one-shot per cadence — without it, the modulo-20 trigger would
    # re-fire on every non-cat-0 item between cat-0 example 20 and 21
    # (each call is a no-op return but the redundancy is wasteful).
    arcfg_check_active = (
        method == "dcre"
        and getattr(editor, "arcfg_mode", "off") == "ep_ctarcfg"
        and hasattr(editor, "check_arcfg_parser_fallback_threshold")
    )
    if arcfg_check_active and hasattr(editor, "reset_arcfg_parser_fallback_stats"):
        editor.reset_arcfg_parser_fallback_stats()
    last_checked_cat0_total: int = -1

    tracker = _ProgressTracker(
        total=len(items),
        description=f"[Worker {worker_idx}]",
        shared_counter=progress_counter,
    )
    for key, item in items:
        image_path = item["image_path"]
        # Keep both bracket-preserving raw strings (used by the GeoCFG-A2
        # edit-phrase parser via arcfg_mode=ep_ctarcfg) and the
        # bracket-stripped strings (used for text-encoder conditioning,
        # where ``[`` / ``]`` are out-of-vocab garbage). Stripping the
        # raw strings before the editor sees them was the v1 bug that
        # silently disabled the parser (plan §4.6).
        original_prompt_raw = item["original_prompt"]
        editing_prompt_raw = item["editing_prompt"]
        original_prompt = original_prompt_raw.replace("[", "").replace("]", "")
        editing_prompt = editing_prompt_raw.replace("[", "").replace("]", "")
        blended_word = item.get("blended_word")
        # Normalise to a string so the cat-0 comparison in DCRE
        # (``str(editing_type_id) == "0"``) works for any JSON-source
        # type — int, str, or float (PIE-Bench may load as int). A
        # non-numeric value is logged and treated as ``None`` rather
        # than crashing the whole worker; the cat-0 comparison would
        # then fail for that item which is the safer behaviour.
        _eid_raw = item.get("editing_type_id")
        if _eid_raw is None:
            editing_type_id = None
        else:
            try:
                editing_type_id = str(int(float(_eid_raw)))
            except (TypeError, ValueError):
                logger.warning(
                    "[Worker %d] Non-numeric editing_type_id %r for item %s; "
                    "treating as None (cat-0 abort threshold will not count it).",
                    worker_idx,
                    _eid_raw,
                    key,
                )
                editing_type_id = None

        output_image_path = output_path / image_path
        output_image_path.parent.mkdir(parents=True, exist_ok=True)

        if output_image_path.exists():
            tracker.advance(status=f"skip {key}")
            skipped += 1
            continue

        tracker.update_status(f"{key}")

        try:
            src_image_path = data_path / "annotation_images" / image_path
            image = load_image(str(src_image_path), size=cfg.runtime.size, device=cfg.runtime.device)

            start_time = time.time()

            _, _, img_h, img_w = image.shape
            scale_schedule = get_scale_schedule_from_resolution(img_h, img_w, pn=cfg.runtime.pn)
            scale_schedule = [(1, h, w) for _, h, w in scale_schedule]

            # Load GT mask if mask data exists. DCREScope uses the mask for
            # overlap statistics even when it does not apply it as the edit
            # gate, so we decode it whenever the annotation provides one.
            gt_mask = None
            needs_gt_mask = (
                method == "dcre_scope"
                # BitResEdit is unconditionally mask-only — the editor
                # raises if gt_mask is None, so we always decode the
                # annotation mask regardless of the YAML use_gt_mask flag.
                or method == "bitresedit"
                or (
                    method
                    in (
                        "aredit",
                        "sfde",
                        "csas",
                        "dcre",
                        "isrr",
                        "pmc_mpt",
                    )
                    and cfg.edit.get("use_gt_mask", False)
                )
            )
            if needs_gt_mask:
                mask_rle = item.get("mask")
                if mask_rle is not None:
                    edit_mask = mask_decode(mask_rle, image_shape=(img_h, img_w))
                    gt_mask = torch.from_numpy(edit_mask).float().to(cfg.runtime.device)

            result = call_edit_image(
                editor=editor,
                method=method,
                image=image,
                source_prompt=original_prompt,
                target_prompt=editing_prompt,
                cfg=cfg,
                scale_schedule=scale_schedule,
                gt_mask=gt_mask,
                return_intermediates=True,
                # Bracket-preserving raw prompts + parser metadata for
                # GeoCFG-A2. Other methods ignore these (back-compat).
                original_prompt_raw=original_prompt_raw,
                editing_prompt_raw=editing_prompt_raw,
                blended_word=blended_word,
                editing_type_id=editing_type_id,
            )
            if isinstance(result, tuple):
                edited_image, intermediates = result
            else:
                edited_image, intermediates = result, None
            edit_time = time.time() - start_time
            total_time += edit_time

            save_image(edited_image, str(output_image_path))
            processed += 1
            tracker.advance()

            # Persist the final replacement gate and GT mask for dcre_scope so
            # downstream reports can render them as stand-alone PNGs.
            if method == "dcre_scope" and intermediates is not None:
                try:
                    scope_dir = output_path / "scope_assets" / Path(image_path).parent / Path(image_path).stem
                    scope_dir.mkdir(parents=True, exist_ok=True)

                    gates = intermediates.get("gates", [])
                    replace_masks = intermediates.get("scope_replace_masks_upsampled", [])
                    final_gate_np = None
                    # Prefer the SCOPE replace mask when available (captures the
                    # semantics of the replacement region); fall back to the
                    # composed final gate otherwise.
                    for mask_list in (replace_masks, gates):
                        for m in reversed(mask_list):
                            if m is not None:
                                arr = m.detach().float().cpu().numpy()
                                arr = np.squeeze(arr)
                                while arr.ndim > 2:
                                    arr = arr[0]
                                if arr.ndim == 1:
                                    side = int(np.sqrt(arr.size))
                                    if side * side == arr.size:
                                        arr = arr.reshape(side, side)
                                if arr.ndim == 2:
                                    final_gate_np = np.clip(arr.astype(np.float32), 0.0, 1.0)
                                    break
                        if final_gate_np is not None:
                            break

                    if final_gate_np is not None:
                        gate_pil = Image.fromarray((final_gate_np * 255).astype(np.uint8), mode="L")
                        gate_pil = gate_pil.resize((img_w, img_h), Image.BILINEAR)
                        gate_pil.save(str(scope_dir / "final_replacement_gate.png"))

                    if gt_mask is not None:
                        gt_np = gt_mask.detach().float().cpu().numpy()
                        gt_np = np.squeeze(gt_np)
                        if gt_np.ndim == 2:
                            gt_pil = Image.fromarray((np.clip(gt_np, 0, 1) * 255).astype(np.uint8), mode="L")
                            gt_pil = gt_pil.resize((img_w, img_h), Image.NEAREST)
                            gt_pil.save(str(scope_dir / "gt_mask.png"))
                except Exception as scope_err:
                    logger.warning(f"Failed to save scope assets for {key}: {scope_err}")

            # Save per-scale reconstructed images. We use ``if
            # save_scale_images:`` rather than the prior
            # ``if not save_scale_images: continue`` because that
            # ``continue`` bypassed the GeoCFG-A2 parser-fallback
            # check at the bottom of the for-loop whenever
            # ``RUN_FULL_EVAL_SKIP_COMPARISONS=1`` (skip-scale-images
            # mode), silently disabling the periodic abort.
            if save_scale_images:
                try:
                    from torchvision.utils import save_image as tv_save_image

                    # Use the image_path stem as key dir (mirror dir structure)
                    scale_dir = output_path / "scale_images" / Path(image_path).parent / Path(image_path).stem
                    scale_dir.mkdir(parents=True, exist_ok=True)

                    # Source per-scale images from cache
                    if hasattr(editor, "cache") and editor.cache is not None:
                        _, src_scale_imgs = editor.reconstruct_from_source_cache(editor.cache)
                        for si, simg in enumerate(src_scale_imgs):
                            tv_save_image(simg, str(scale_dir / f"src_scale_{si}.png"))

                    # Edited per-scale images from intermediates.
                    if intermediates is not None and "edit_images_per_scale" in intermediates:
                        edit_scale_imgs = intermediates["edit_images_per_scale"]
                        for si, eimg in enumerate(edit_scale_imgs):
                            tv_save_image(eimg, str(scale_dir / f"edit_scale_{si}.png"))
                    elif intermediates is not None and "final_indices" in intermediates:
                        edit_scale_imgs = editor.check_edited_images(intermediates, scale_schedule)
                        for si, eimg in enumerate(edit_scale_imgs):
                            tv_save_image(eimg, str(scale_dir / f"edit_scale_{si}.png"))

                    # Save change ratios as JSON
                    if intermediates is not None and "change_ratios" in intermediates:
                        ratios_path = scale_dir / "change_ratios.json"
                        with open(ratios_path, "w") as f:
                            json.dump(intermediates["change_ratios"], f)

                    # Save scale info as JSON (resolution, method-specific metadata)
                    if intermediates is not None and "scale_info" in intermediates:
                        info_path = scale_dir / "scale_info.json"
                        with open(info_path, "w") as f:
                            json.dump(intermediates["scale_info"], f)
                except Exception as scale_err:
                    logger.warning(f"Failed to save per-scale images: {scale_err}")

            # print(f"  Saved to {output_image_path} ({edit_time:.2f}s)")

        except Exception as e:
            logger.exception(f"Failed to process {key}: {e}")
            failed += 1
            tracker.advance()
            continue

        # GeoCFG-A2 (plan §4.6) periodic parser-fallback abort. Placed
        # OUTSIDE the per-item try/except so a RuntimeError actually
        # halts the worker instead of being swallowed and counted as a
        # single failed item. The cadence is keyed on cat-0 stats and
        # is one-shot per cadence (the ``last_checked_cat0_total``
        # sentinel prevents re-firing on consecutive non-cat-0 items
        # between cat-0 example 20 and 21).
        if arcfg_check_active and hasattr(editor, "get_arcfg_parser_fallback_stats"):
            stats = editor.get_arcfg_parser_fallback_stats()
            cat0_total = int(stats["cat0_total"])
            if (
                cat0_total > 0
                and cat0_total % 20 == 0
                and cat0_total != last_checked_cat0_total
            ):
                last_checked_cat0_total = cat0_total
                editor.check_arcfg_parser_fallback_threshold(min_edits=20)

    tracker.stop()

    # Final GeoCFG-A2 fallback check at end of worker (catches the
    # case where the worker chunk is < 20 cat-0 examples and the
    # in-loop check above never fires).
    if arcfg_check_active:
        try:
            editor.check_arcfg_parser_fallback_threshold(min_edits=20)
        except RuntimeError as exc:
            logger.error(
                "[Worker %d] GeoCFG-A2 parser-fallback threshold exceeded "
                "at end of worker: %s",
                worker_idx,
                exc,
            )
            raise
        if hasattr(editor, "get_arcfg_parser_fallback_stats"):
            stats = editor.get_arcfg_parser_fallback_stats()
            logger.info(
                "[Worker %d] GeoCFG-A2 parser fallback: %d/%d cat-0 "
                "(%.1f%%), %d/%d total (%.1f%%)",
                worker_idx,
                int(stats["cat0_fallback"]),
                int(stats["cat0_total"]),
                stats["cat0_rate"] * 100,
                int(stats["fallback"]),
                int(stats["total"]),
                stats["rate"] * 100,
            )

    logger.info(
        f"\n[Worker {worker_idx}] Done: {processed} processed, {skipped} skipped, "
        f"{failed} failed, {total_time:.1f}s total"
    )
    return processed, skipped, failed, total_time


def _assign_gpus_to_workers(
    gpu_ids: List[int],
    num_workers: int,
) -> List[int]:
    """Assign GPU IDs to workers, prioritizing higher-indexed GPUs.

    Workers are distributed as evenly as possible.  When the division is
    uneven, extra workers are assigned to **higher-indexed** GPUs first.

    Returns a list of length *num_workers* where each element is the GPU
    ID assigned to that worker.

    Examples:
        >>> _assign_gpus_to_workers([4, 5, 6, 7], 6)
        [4, 5, 6, 6, 7, 7]
        >>> _assign_gpus_to_workers([4, 5, 6, 7], 2)
        [6, 7]
    """
    n_gpus = len(gpu_ids)
    if num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {num_workers}")
    if n_gpus == 0:
        raise ValueError("gpu_ids must not be empty")

    if num_workers <= n_gpus:
        # Fewer workers than GPUs: pick the last (highest-indexed) GPUs
        return gpu_ids[n_gpus - num_workers :]

    # More workers than GPUs: distribute evenly, extras to higher GPUs
    base, remainder = divmod(num_workers, n_gpus)
    assignments: List[int] = []
    for i, gpu_id in enumerate(gpu_ids):
        # Higher-indexed GPUs (last `remainder` ones) get base+1 workers
        count = base + (1 if i >= n_gpus - remainder else 0)
        assignments.extend([gpu_id] * count)
    return assignments


def run_inference(
    method: str,
    gpu_ids: List[int],
    items: Dict[str, Any],
    data_path: Path,
    output_images_dir: Path,
    edit_overrides: Optional[Dict[str, Any]] = None,
    num_workers: Optional[int] = None,
    worker_timeout_s: Optional[float] = None,
    runtime_seed: Optional[int] = None,
    edit_config: str = "default",
    model_config: str = "default",
) -> None:
    """Dispatch inference across GPUs.

    When *num_workers* is given, that many worker processes are spawned
    and distributed across *gpu_ids* (higher-indexed GPUs get more
    workers when the split is uneven).  Default (None) spawns one worker
    per GPU.  If *worker_timeout_s* is set, waiting for worker readiness /
    completion is bounded and fails fast on timeout.
    """
    items_list = list(items.items())

    if num_workers is None:
        num_workers = len(gpu_ids)

    # Clamp: never more workers than items
    num_workers = min(num_workers, len(items_list))

    worker_gpu_ids = _assign_gpus_to_workers(gpu_ids, num_workers)
    actual_workers = len(worker_gpu_ids)

    # Proportional splitting: avoids empty chunks when N < original W
    N = len(items_list)
    worker_args = []
    for i, gpu_id in enumerate(worker_gpu_ids):
        start = i * N // actual_workers
        end = (i + 1) * N // actual_workers
        chunk = items_list[start:end]
        if chunk:
            # Positional tuple matches ``worker_inference`` signature:
            # (gpu_id, items, method, data_path_str, output_path_str,
            #  worker_idx, total_workers, edit_overrides, runtime_seed).
            # ``progress_counter`` and ``ready_counter`` are appended by
            # the multi-worker pool path; ``edit_config`` and
            # ``model_config`` are always passed as keywords (both paths)
            # so the tuple stays positional-only.
            worker_args.append(
                (
                    gpu_id,
                    chunk,
                    method,
                    str(data_path),
                    str(output_images_dir),
                    i + 1,
                    actual_workers,
                    edit_overrides,
                    runtime_seed,
                )
            )

    if len(worker_args) == 1:
        # Single worker: run directly (easier debugging).
        worker_inference(
            *worker_args[0],
            edit_config=edit_config,
            model_config=model_config,
        )
    else:
        # Log GPU distribution from actual launched workers
        from collections import Counter

        launched_gpus = [wa[0] for wa in worker_args]
        gpu_counts = Counter(launched_gpus)
        dist_str = ", ".join(f"GPU {g}: {gpu_counts[g]}w" for g in sorted(gpu_counts))
        logger.info(f"\n[Inference] Distributing {N} images across {len(worker_args)} workers ({dist_str})")
        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        try:
            counters = [manager.Value("i", 0) for _ in worker_args]
            ready_counter = manager.Value("i", 0)
            totals = [len(wa[1]) for wa in worker_args]
            labels = [f"Worker {wa[5]}/{wa[6]} (GPU {wa[0]})" for wa in worker_args]

            with ctx.Pool(processes=len(worker_args)) as pool:
                async_results = [
                    pool.apply_async(
                        worker_inference,
                        (*wa, counter, ready_counter),
                        {
                            "edit_config": edit_config,
                            "model_config": model_config,
                        },
                    )
                    for wa, counter in zip(worker_args, counters)
                ]
                try:
                    results = _monitor_workers(
                        async_results,
                        counters,
                        totals,
                        labels,
                        ready_counter=ready_counter,
                        timeout_seconds=worker_timeout_s,
                        phase_label="Inference",
                    )
                except TimeoutError as exc:
                    logger.error(str(exc))
                    pool.terminate()
                    raise
            total_proc = sum(r[0] for r in results)
            total_skip = sum(r[1] for r in results)
            total_fail = sum(r[2] for r in results)
            total_t = sum(r[3] for r in results)
            logger.info(
                f"\n[Inference] Summary: {total_proc} processed, {total_skip} skipped, "
                f"{total_fail} failed, {total_t:.1f}s total"
            )
        finally:
            manager.shutdown()


# ===================================================================
# Evaluation
# ===================================================================


def worker_evaluate(
    gpu_id: int,
    items_chunk: List[Tuple[str, Dict[str, Any]]],
    data_path_str: str,
    output_images_dir_str: str,
    image_size: int,
    worker_idx: int,
    total_workers: int,
    progress_counter=None,
    ready_counter=None,
) -> List[Dict[str, Any]]:
    """Evaluate a chunk of items on a single GPU.

    Returns a list of metric dicts, one per successfully evaluated image.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    data_path = Path(data_path_str)
    output_images_dir = Path(output_images_dir_str)
    src_folder = data_path / "annotation_images"

    tag = f"[Eval W{worker_idx}/{total_workers}]"
    logger.info(f"\n{tag} Starting on GPU {gpu_id}, {len(items_chunk)} images")

    metrics_calculator = MetricsCalculator(device)

    import pyiqa

    logger.info(f"{tag} Loading pyiqa models...")
    iqa_niqe = pyiqa.create_metric("niqe", device=device)
    iqa_brisque = pyiqa.create_metric("brisque", device=device)
    iqa_musiq = pyiqa.create_metric("musiq", device=device)
    iqa_gmsd = pyiqa.create_metric("gmsd", device=device)
    logger.info(f"{tag} pyiqa models loaded.")
    if ready_counter is not None:
        ready_counter.value += 1

    rows: List[Dict[str, Any]] = []

    tracker = _ProgressTracker(
        total=len(items_chunk),
        description=tag,
        shared_counter=progress_counter,
    )
    for key, item in items_chunk:
        image_path = item["image_path"]
        category = item["editing_type_id"]
        original_prompt = item["original_prompt"].replace("[", "").replace("]", "")
        editing_prompt = item["editing_prompt"].replace("[", "").replace("]", "")

        src_path = src_folder / image_path
        tgt_path = output_images_dir / image_path

        if not tgt_path.exists():
            tracker.advance(status=f"missing {key}")
            continue

        tracker.update_status(f"{key} (cat {category})")

        try:
            with Image.open(src_path) as src_img, Image.open(tgt_path) as tgt_img:
                target_size = (image_size, image_size)
                if src_img.size != target_size:
                    src_img = src_img.resize(target_size, Image.Resampling.LANCZOS)
                if tgt_img.size != target_size:
                    tgt_img = tgt_img.resize(target_size, Image.Resampling.LANCZOS)

                # Decode mask
                mask = mask_decode(item["mask"], image_shape=(image_size, image_size))
                mask_3ch = mask[:, :, np.newaxis].repeat(3, axis=2)

                row: Dict[str, Any] = {"file_id": key, "category": category}

                # --- PIE-Bench metrics ---
                for metric_name in PIE_BENCH_METRICS:
                    value = calculate_metric(
                        metrics_calculator,
                        metric_name,
                        src_img,
                        tgt_img,
                        mask_3ch,
                        mask_3ch,
                        original_prompt,
                        editing_prompt,
                    )
                    # calculate_metric may return ndarray; convert to scalar
                    if isinstance(value, np.ndarray):
                        value = float(value.item()) if value.size == 1 else float(value.mean())
                    row[metric_name] = value

                # --- Blur metrics on *edited* image ---
            tgt_cv = cv2.cvtColor(np.array(tgt_img), cv2.COLOR_RGB2BGR)
            row["vol"] = variance_of_laplacian(tgt_cv)
            row["tenengrad"] = tenengrad(tgt_cv)
            row["brenner"] = brenner_gradient(tgt_cv)
            row["cpbd"] = cpbd(tgt_cv)

            # --- Artifact score component metrics ---
            # Convert images to tensors for pyiqa [B, C, H, W] in [0, 1]
            tgt_tensor = (torch.from_numpy(np.array(tgt_img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0).to(device)
            src_tensor = (torch.from_numpy(np.array(src_img)).permute(2, 0, 1).unsqueeze(0).float() / 255.0).to(device)

            # No-reference metrics on edited image
            row["niqe"] = float(iqa_niqe(tgt_tensor).item())
            row["brisque"] = float(iqa_brisque(tgt_tensor).item())
            row["musiq"] = float(iqa_musiq(tgt_tensor).item())

            # LPIPS_bg: alias from the already-computed PIE-Bench metric
            row["lpips_bg"] = row.get("lpips_unedit_part", float("nan"))

            # GMSD_bg: GMSD on background (unedited) region
            # Mask background pixels in both images (set edited region to match)
            mask_tensor = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float().to(device)
            # Expand mask to 3 channels
            mask_3ch_tensor = mask_tensor.expand_as(src_tensor)
            # Replace edited region with source pixels so GMSD only measures bg
            src_bg = src_tensor
            tgt_bg = tgt_tensor * (1 - mask_3ch_tensor) + src_tensor * mask_3ch_tensor
            row["gmsd_bg"] = float(iqa_gmsd(tgt_bg, src_bg).item())

            rows.append(row)
            tracker.advance()

        except Exception as e:
            logger.exception(f"{tag} failed on {key}: {e}")
            tracker.advance()
            continue

    tracker.stop()
    logger.info(f"\n{tag} Computed metrics for {len(rows)}/{len(items_chunk)} images")
    return rows


def evaluate_all(
    items: Dict[str, Any],
    data_path: Path,
    output_images_dir: Path,
    gpu_ids: List[int],
    image_size: int = 512,
    num_workers: Optional[int] = None,
    worker_timeout_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Compute PIE-Bench + blur + artifact metrics for every image.

    Dispatches evaluation across *gpu_ids* in parallel.  When *num_workers*
    is given, that many worker processes are spawned and distributed across
    *gpu_ids* (higher-indexed GPUs get more workers when the split is
    uneven).  Default (None) spawns one worker per GPU.  If
    *worker_timeout_s* is set, waiting for worker readiness / completion is
    bounded and fails fast on timeout.
    """
    logger.info("\n" + "=" * 70)
    logger.info("Evaluating edited images...")
    logger.info("=" * 70)

    if not gpu_ids:
        raise ValueError("gpu_ids must contain at least one GPU ID")

    if not items:
        logger.info("[Evaluation] No items to evaluate.")
        return []

    items_list = list(items.items())

    if num_workers is None:
        num_workers = len(gpu_ids)

    # Clamp: never more workers than twice the number of items
    num_workers = min(num_workers * 2, len(items_list))

    worker_gpu_ids = _assign_gpus_to_workers(gpu_ids, num_workers)
    actual_workers = len(worker_gpu_ids)

    # Proportional splitting
    N = len(items_list)
    worker_args = []
    for i, gpu_id in enumerate(worker_gpu_ids):
        start = i * N // actual_workers
        end = (i + 1) * N // actual_workers
        chunk = items_list[start:end]
        if chunk:
            worker_args.append(
                (
                    gpu_id,
                    chunk,
                    str(data_path),
                    str(output_images_dir),
                    image_size,
                    i + 1,
                    actual_workers,
                )
            )

    if len(worker_args) == 1:
        # Single worker: run directly (easier debugging)
        rows = worker_evaluate(*worker_args[0])
    else:
        from collections import Counter

        launched_gpus = [wa[0] for wa in worker_args]
        gpu_counts = Counter(launched_gpus)
        dist_str = ", ".join(f"GPU {g}: {gpu_counts[g]}w" for g in sorted(gpu_counts))
        logger.info(f"\n[Evaluation] Distributing {N} images across {len(worker_args)} workers ({dist_str})")
        ctx = mp.get_context("spawn")
        manager = ctx.Manager()
        try:
            counters = [manager.Value("i", 0) for _ in worker_args]
            ready_counter = manager.Value("i", 0)
            totals = [len(wa[1]) for wa in worker_args]
            labels = [f"Eval {wa[5]}/{wa[6]} (GPU {wa[0]})" for wa in worker_args]

            with ctx.Pool(processes=len(worker_args)) as pool:
                async_results = [
                    pool.apply_async(worker_evaluate, (*wa, counter, ready_counter))
                    for wa, counter in zip(worker_args, counters)
                ]
                try:
                    results = _monitor_workers(
                        async_results,
                        counters,
                        totals,
                        labels,
                        ready_counter=ready_counter,
                        timeout_seconds=worker_timeout_s,
                        phase_label="Evaluation",
                    )
                except TimeoutError as exc:
                    logger.error(str(exc))
                    pool.terminate()
                    raise
            rows = []
            for r in results:
                rows.extend(r)
        finally:
            manager.shutdown()

    logger.info(f"\n[Evaluation] Computed metrics for {len(rows)}/{len(items)} images")

    # --- Compute aggregate artifact score across all rows ---
    if rows:
        logger.info("[Evaluation] Computing aggregate artifact scores...")
        rows = add_artifact_score_to_rows(rows, include_components=False)

    return rows


# ===================================================================
# Aggregation & reporting
# ===================================================================


def aggregate_results(
    rows: List[Dict[str, Any]],
    annotation_file: Dict[str, Any],
) -> Dict[str, Dict[str, float]]:
    """Aggregate metric results: overall + per-category means."""
    summary: Dict[str, Dict[str, float]] = {}

    # Group by category
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows:
        cat = str(r.get("category", "unknown"))
        by_cat.setdefault(cat, []).append(r)

    for cat, cat_rows in sorted(by_cat.items()):
        summary[cat] = {}
        for m in ALL_METRICS:
            vals = [float(r[m]) for r in cat_rows if m in r and r[m] != "nan" and np.isfinite(float(r[m]))]
            summary[cat][m] = float(np.mean(vals)) if vals else float("nan")

    # Overall
    summary["overall"] = {}
    for m in ALL_METRICS:
        vals = [float(r[m]) for r in rows if m in r and r[m] != "nan" and np.isfinite(float(r[m]))]
        summary["overall"][m] = float(np.mean(vals)) if vals else float("nan")

    return summary


def save_results(
    rows: List[Dict[str, Any]],
    summary: Dict[str, Dict[str, float]],
    output_dir: Path,
) -> None:
    """Write metrics.csv and summary.json."""
    # Per-image CSV
    csv_path = output_dir / "metrics.csv"
    if rows:
        fieldnames = ["file_id", "category"] + ALL_METRICS
        # Round metric values to 4 decimal places
        rounded_rows = []
        for row in rows:
            rounded_row = {}
            for k, v in row.items():
                if k in ALL_METRICS and isinstance(v, (int, float)):
                    rounded_row[k] = round(v, 4)
                else:
                    rounded_row[k] = v
            rounded_rows.append(rounded_row)
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rounded_rows)
        logger.info(f"[Results] Per-image metrics saved to {csv_path}")

    # Summary JSON
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"[Results] Summary saved to {summary_path}")


def print_summary_table(summary: Dict[str, Dict[str, float]]) -> None:
    """Pretty-print two summary tables to stdout using rich."""
    console = Console()

    def _format(val: float) -> str:
        return f"{val:.4f}" if np.isfinite(val) else "nan"

    def _build_table(title: str, metrics: List[str]) -> Table:
        table = Table(title=title, show_lines=True)
        table.add_column("Category", style="cyan", no_wrap=True)
        for m in metrics:
            table.add_column(m, justify="right", style="green")

        for cat in sorted(k for k in summary if k != "overall"):
            table.add_row(
                f"Cat {cat}",
                *[_format(summary[cat].get(m, float("nan"))) for m in metrics],
            )

        table.add_row(
            "[bold]Overall[/bold]",
            *[f"[bold]{_format(summary['overall'].get(m, float('nan')))}[/bold]" for m in metrics],
            style="yellow",
        )
        return table

    console.print()
    console.print(_build_table("PIE-Bench Metrics (Mean)", PIE_BENCH_METRICS))
    console.print()
    console.print(_build_table("Blur & Artifact Metrics (Mean)", BLUR_METRICS + ARTIFACT_METRICS))


# ===================================================================
# Main
# ===================================================================


VALID_METHODS = {"aredit", "avsi_robust", "sfde", "csas", "dcre", "dcre_scope", "bitresedit", "isrr", "pmc_mpt"}


def _completed_evaluation_artifacts(output_dir: Path) -> Dict[str, Path]:
    """Return the artifact paths that indicate a completed evaluation run."""
    return {
        "summary_json": output_dir / "summary.json",
        "html_report": output_dir / "evaluation_report.html",
    }


def _should_skip_existing_evaluation(output_dir: Path) -> bool:
    """Check if a full evaluation already exists in *output_dir*."""
    if not output_dir.exists():
        return False

    artifacts = _completed_evaluation_artifacts(output_dir)
    has_all_artifacts = all(path.exists() for path in artifacts.values())
    if not has_all_artifacts:
        return False

    logger.info("\n[Skip] Existing evaluation artifacts detected. Skipping this run:")
    logger.info(f"  Output directory: {output_dir}")
    logger.info(f"  Summary metrics:  {artifacts['summary_json']}")
    logger.info(f"  HTML report:      {artifacts['html_report']}")
    logger.info("  Reminder: delete these files (or change --output-dir) to re-run evaluation.")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Comprehensive PIE-Bench evaluation script",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--method",
        type=str,
        default="aredit",
        help=(
            "Editing method(s), comma-separated for multiple "
            "(e.g. 'sfde, csas'). "
            f"Valid: {', '.join(sorted(VALID_METHODS))}. Default: aredit"
        ),
    )
    parser.add_argument(
        "--gpus",
        type=str,
        required=True,
        help="Comma-separated GPU IDs, e.g. '6,7'",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for results (edited images, metrics, comparisons)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/PIE-Bench_v1",
        help="Path to PIE-Bench data (default: data/PIE-Bench_v1)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of examples to sample (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for deterministic sampling (default: 42)",
    )
    parser.add_argument(
        "--runtime-seed",
        type=int,
        default=None,
        help=(
            "Override cfg.runtime.seed (the inference seed passed to the editor). "
            "When None, cfg.runtime.seed from the yaml is used (default: 42). "
            "Use this to quantify inference-seed variance across otherwise identical runs."
        ),
    )
    parser.add_argument(
        "--skip-inference",
        action="store_true",
        help="Skip editing, only evaluate existing results",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip metric evaluation",
    )
    parser.add_argument(
        "--skip-comparisons",
        action="store_true",
        help="Skip comparison figure generation",
    )
    parser.add_argument(
        "--eval-device",
        type=str,
        default=None,
        help="Device for evaluation (default: cuda on first listed GPU)",
    )
    parser.add_argument(
        "--edit-override",
        nargs="+",
        metavar="KEY=VALUE",
        default=None,
        help=(
            "Override edit config parameters as key=value pairs. Example: --edit-override gamma=6 threshold=0.3 cfg=4.0"
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help=(
            "Number of inference worker processes. Default: one per GPU. "
            "When num_workers > num_gpus, workers are evenly distributed "
            "across GPUs with higher-indexed GPUs getting extra workers."
        ),
    )
    parser.add_argument(
        "--worker-timeout-s",
        type=float,
        default=3600.0,
        help=(
            "Timeout in seconds for each multiprocessing stage (worker "
            "loading/progress/result collection). If exceeded, pending "
            "workers are reported and the run fails fast. Default: 3600."
        ),
    )
    parser.add_argument(
        "--example-key",
        type=str,
        default=None,
        help=(
            "Run on a single specific example by its annotation key "
            "(e.g. '000000000010'). Overrides --num-samples and sampling."
        ),
    )
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help=(
            "Comma-separated PIE-Bench editing_type_id values to keep "
            "(e.g. '1,4,5,6,7,8,9' for the seven change categories). "
            "Default: keep all categories."
        ),
    )
    parser.add_argument(
        "--edit-config",
        type=str,
        default="default",
        help=(
            "Name (without .yaml) of the edit-config preset under "
            "evaluation/conf/edit/ to load. Use 'ep_ctarcfg' to select "
            "the GeoCFG-A2 phrase-contrast Bernoulli AR-CFG preset; "
            "default 'default' loads default.yaml (the existing behaviour)."
        ),
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default="default",
        help=(
            "Name (without .yaml) of the model-config preset under "
            "evaluation/conf/model/ to load. Use 'infinity_8b' to select "
            "the 8B model (with the d56/f8/14 patchify VAE); default "
            "'default' loads default.yaml (the existing 2B model)."
        ),
    )
    return parser.parse_args()


def run_single_method(
    method: str,
    args: argparse.Namespace,
    gpu_ids: List[int],
    data_path: Path,
    output_dir: Path,
    annotation_file: Dict[str, Any],
    items: Dict[str, Any],
    num_workers: Optional[int] = None,
) -> None:
    """Run the full pipeline (inference → eval → comparisons) for one method."""
    output_images_dir = output_dir / "annotation_images"
    comparisons_dir = output_dir / "comparisons"

    logger.info("\n" + "=" * 70)
    logger.info(f"Running method: {method.upper()}")
    logger.info(f"  Output: {output_dir}")
    logger.info("=" * 70)

    if _should_skip_existing_evaluation(output_dir):
        return

    # ---- Phase 1: Inference ----
    if not args.skip_inference:
        os.environ["RUN_FULL_EVAL_SKIP_COMPARISONS"] = "1" if args.skip_comparisons else "0"
        output_images_dir.mkdir(parents=True, exist_ok=True)
        run_inference(
            method=method,
            gpu_ids=gpu_ids,
            items=items,
            data_path=data_path,
            output_images_dir=output_images_dir,
            edit_overrides=getattr(args, "_edit_overrides_dict", None),
            num_workers=num_workers,
            worker_timeout_s=args.worker_timeout_s,
            runtime_seed=getattr(args, "runtime_seed", None),
            edit_config=getattr(args, "edit_config", "default"),
            model_config=getattr(args, "model_config", "default"),
        )
    else:
        logger.info("\n[Inference] Skipped (--skip-inference)")

    # ---- Phase 2: Evaluation ----
    metrics_rows: List[Dict[str, Any]] = []
    if not args.skip_eval:
        # If --eval-device is set, use only that single device
        if args.eval_device is not None:
            # Normalize formats like "cuda:0" or "0" to an integer GPU id
            _eval_dev_str = args.eval_device
            if _eval_dev_str.startswith("cuda:"):
                _eval_dev_str = _eval_dev_str.split("cuda:", 1)[1]
            try:
                _eval_gpu_id = int(_eval_dev_str)
            except ValueError as exc:
                raise ValueError(f"Invalid --eval-device value: {args.eval_device!r}") from exc
            eval_gpu_ids = [_eval_gpu_id]
            # Also set CUDA_VISIBLE_DEVICES for consistency, though workers rely on gpu_ids
            os.environ["CUDA_VISIBLE_DEVICES"] = str(_eval_gpu_id)
        else:
            eval_gpu_ids = gpu_ids

        metrics_rows = evaluate_all(
            items=items,
            data_path=data_path,
            output_images_dir=output_images_dir,
            gpu_ids=eval_gpu_ids,
            num_workers=num_workers,
            worker_timeout_s=args.worker_timeout_s,
        )

        if metrics_rows:
            summary = aggregate_results(metrics_rows, annotation_file)
            save_results(metrics_rows, summary, output_dir)
            print_summary_table(summary)
            generate_html_report(
                rows=metrics_rows,
                summary=summary,
                items=items,
                data_path=data_path,
                output_images_dir=output_images_dir,
                output_dir=output_dir,
            )
        else:
            logger.info("[Evaluation] No metrics computed — no edited images found.")
    else:
        logger.info("\n[Evaluation] Skipped (--skip-eval)")

    # ---- Phase 3: Comparison figures ----
    if not args.skip_comparisons:
        save_comparison_figures(
            items=items,
            output_images_dir=output_images_dir,
            comparisons_dir=comparisons_dir,
            metrics_rows=metrics_rows,
        )
    else:
        logger.info("\n[Comparisons] Skipped (--skip-comparisons)")


def _cast_override_value(edit_cfg: Any, key: str, value_str: str) -> Any:
    """Cast a raw string override to match the existing config field type.

    If *key* already exists in *edit_cfg*, the value is cast to the same
    type (``str``, ``int``, ``float``, ``bool``, or ``NoneType``).  For
    unknown keys the value is auto-cast with the int → float → str
    heuristic.

    Bug fix 2026-05-20: the existing-type lookup runs BEFORE the
    null/None short-circuit so that str-typed enum keys (e.g.
    ``arcfg_eta_anneal_schedule="none"``) preserve the literal string
    instead of being coerced to Python ``None`` by the case-insensitive
    null check. The Phase A2 schedule probes hit this — "none" is a
    valid enum value, not a request to null the field.
    """
    from omegaconf import OmegaConf

    low = value_str.lower()

    # If the key exists in the config, cast to the same type FIRST so a
    # str-typed enum like ``arcfg_eta_anneal_schedule="none"`` is
    # preserved as a string instead of being clobbered to Python None by
    # the null/None short-circuit further down.
    if OmegaConf.is_dict(edit_cfg) and key in edit_cfg:
        existing = OmegaConf.select(edit_cfg, key)
        if isinstance(existing, bool):
            return low in ("1", "true", "yes")
        if isinstance(existing, int):
            try:
                return int(value_str)
            except ValueError:
                raise ValueError(
                    f"Cannot cast edit override {key}={value_str!r} to int (existing default is {existing!r})"
                ) from None
        if isinstance(existing, float):
            try:
                return float(value_str)
            except ValueError:
                raise ValueError(
                    f"Cannot cast edit override {key}={value_str!r} to float (existing default is {existing!r})"
                ) from None
        if isinstance(existing, str):
            # Keep as-is; never auto-cast strings (preserves "none"
            # / "null" literals for enum-style str-typed keys).
            return value_str
        # existing is None – fall through to auto-cast / null handling

    # Handle null / None for keys without a typed default (or with a
    # None default) — explicit "null"/"none" still resolves to Python None
    # so callers can intentionally clear a field.
    if low in ("null", "none"):
        return None

    # Auto-cast for unknown keys (or keys whose default is None)
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(value_str)
    except ValueError:
        pass
    try:
        return float(value_str)
    except ValueError:
        pass
    return value_str


def _parse_edit_overrides(
    raw_overrides: Optional[List[str]],
) -> Optional[Dict[str, str]]:
    """Parse ``key=value`` override strings into a dict of raw strings.

    Type casting is deferred to :func:`_cast_override_value` so that the
    existing config field type can be respected.
    """
    if not raw_overrides:
        return None

    overrides: Dict[str, str] = {}
    for item in raw_overrides:
        if "=" not in item:
            logger.warning(f"Ignoring invalid override (no '='): {item!r}")
            continue
        key, value_str = item.split("=", 1)
        key = key.strip()
        value_str = value_str.strip()

        if not key:
            logger.warning(f"Ignoring override with empty key: {item!r}")
            continue

        overrides[key] = value_str

    return overrides if overrides else None


def main() -> None:
    args = parse_args()

    if args.worker_timeout_s is not None and args.worker_timeout_s <= 0:
        logger.error("--worker-timeout-s must be > 0 when provided")
        sys.exit(1)

    # Parse edit overrides from CLI
    edit_overrides = _parse_edit_overrides(args.edit_override)
    args._edit_overrides_dict = edit_overrides  # noqa: SLF001

    # Parse methods (comma-separated)
    methods = [m.strip() for m in args.method.split(",")]
    invalid = [m for m in methods if m not in VALID_METHODS]
    if invalid:
        logger.error(f"Invalid method(s): {', '.join(invalid)}")
        logger.error(f"Valid methods: {', '.join(sorted(VALID_METHODS))}")
        sys.exit(1)

    # Parse GPU IDs
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",")]

    # Resolve paths
    data_path = Path(args.data_dir).resolve()
    base_output_dir = Path(args.output_dir).resolve()

    logger.info("=" * 70)
    logger.info("Comprehensive PIE-Bench Evaluation")
    logger.info(f"  Methods:    {', '.join(methods)}")
    logger.info(f"  GPUs:       {gpu_ids}")
    logger.info(f"  Data:       {data_path}")
    logger.info(f"  Output:     {base_output_dir}")
    logger.info(f"  Samples:    {args.num_samples or 'all'}")
    logger.info(f"  Seed:       {args.seed}")
    if getattr(args, "runtime_seed", None) is not None:
        logger.info(f"  Runtime seed override: {args.runtime_seed}")
    logger.info(f"  Skip infer: {args.skip_inference}")
    logger.info(f"  Worker timeout (s): {args.worker_timeout_s if args.worker_timeout_s is not None else 'disabled'}")
    if edit_overrides:
        logger.info(f"  Edit overrides: {edit_overrides}")
    logger.info("=" * 70)

    # Load annotations
    mapping_path = data_path / "mapping_file.json"
    if not mapping_path.exists():
        logger.error(f"Mapping file not found: {mapping_path}")
        sys.exit(1)

    with open(mapping_path) as f:
        annotation_file = json.load(f)
    logger.info(f"Loaded {len(annotation_file)} annotations")

    # Optional category filter keeps only the requested editing_type_id values
    # so downstream sampling, inference, and evaluation skip the rest.
    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        before = len(annotation_file)
        annotation_file = {
            k: v for k, v in annotation_file.items() if str(v.get("editing_type_id")) in wanted
        }
        logger.info(
            f"  Category filter: kept {len(annotation_file)}/{before} annotations "
            f"(categories={sorted(wanted)})"
        )

    # Select examples: single key or sampled set
    if args.example_key is not None:
        key = args.example_key
        if key not in annotation_file:
            logger.error(f"Example key {key!r} not found in {mapping_path}")
            logger.info(f"  Available keys start with: {', '.join(sorted(annotation_file.keys())[:5])} ...")
            sys.exit(1)
        items = {key: annotation_file[key]}
        logger.info(f"Running on single example: {key}")
    else:
        items = sample_examples(annotation_file, args.num_samples, args.seed, base_output_dir)
    logger.info(f"Working with {len(items)} examples")

    # Run each method sequentially
    for i, method in enumerate(methods, 1):
        if len(methods) > 1:
            logger.info("\n" + "#" * 70)
            logger.info(f"# Method {i}/{len(methods)}: {method}")
            logger.info("#" * 70)
            # Each method gets its own subdirectory
            output_dir = base_output_dir / method
        else:
            output_dir = base_output_dir

        output_dir.mkdir(parents=True, exist_ok=True)

        run_single_method(
            method=method,
            args=args,
            gpu_ids=gpu_ids,
            data_path=data_path,
            output_dir=output_dir,
            annotation_file=annotation_file,
            items=items,
            num_workers=args.num_workers,
        )

    logger.info("\n" + "=" * 70)
    logger.info("Done!")
    if len(methods) > 1:
        for method in methods:
            logger.info(f"  {method}: {base_output_dir / method}")
    else:
        logger.info(f"  Output directory: {base_output_dir}")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
