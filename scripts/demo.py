#!/usr/bin/env python3
"""Single-image editing demo for BitResEdit / AREdit.

Reuses the evaluation harness (model loading + editor dispatch) so the
demo runs the exact same code path as the PIE-Bench reproduction.

Examples
--------
AREdit (mask-free), edit one image:
    python scripts/demo.py --method aredit \
        --image path/to/source.jpg \
        --source-prompt "a cat sitting on a sofa" \
        --target-prompt "a [dog] sitting on a sofa" \
        --out edited.png

BitResEdit (mask-only — requires a binary edit mask, white = edit region):
    python scripts/demo.py --method bitresedit --edit-config bitresedit \
        --image path/to/source.jpg --mask path/to/mask.png \
        --source-prompt "a cat sitting on a sofa" \
        --target-prompt "a [dog] sitting on a sofa" \
        --out edited.png

Weights must be installed under ``weights/`` as described in the README.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Make the project root importable when run as `python scripts/demo.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from AREdit.utils import get_scale_schedule_from_resolution, load_image, save_image
from evaluation.run_full_eval import _build_hydra_cfg
from evaluation.utils import call_edit_image, create_editor, load_models


def _load_mask(path: Path, height: int, width: int, device: str) -> torch.Tensor:
    """Load a binary edit mask (white = edit) as a float tensor [H, W]."""
    mask_img = Image.open(path).convert("L").resize((width, height), Image.NEAREST)
    arr = (np.asarray(mask_img, dtype=np.float32) / 255.0 > 0.5).astype(np.float32)
    return torch.from_numpy(arr).to(device)


def main() -> None:
    """Parse args, build the editor via the harness, run one edit, save it."""
    ap = argparse.ArgumentParser(description="BitResEdit / AREdit single-image demo")
    ap.add_argument("--method", choices=["aredit", "bitresedit"], default="aredit")
    ap.add_argument("--edit-config", default=None,
                    help="edit-config stem under evaluation/conf/edit/ "
                         "(defaults: 'default' for aredit, 'bitresedit' for bitresedit)")
    ap.add_argument("--image", required=True, type=Path)
    ap.add_argument("--mask", type=Path, default=None,
                    help="binary edit mask PNG (white = edit); required for bitresedit")
    ap.add_argument("--source-prompt", required=True)
    ap.add_argument("--target-prompt", required=True,
                    help="target caption; wrap edited words in [brackets]")
    ap.add_argument("--out", type=Path, default=Path("edited.png"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    edit_config = args.edit_config or ("bitresedit" if args.method == "bitresedit" else "default")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Build the OmegaConf config exactly like the eval harness.
    cfg = _build_hydra_cfg(method=args.method, device=device,
                           runtime_seed=args.seed, edit_config=edit_config)

    infinity, vae, text_encoder, text_tokenizer = load_models(cfg)
    editor = create_editor(args.method, infinity, vae, text_encoder, text_tokenizer, cfg)

    image = load_image(str(args.image), size=cfg.runtime.size, device=cfg.runtime.device)
    _, _, img_h, img_w = image.shape
    scale_schedule = get_scale_schedule_from_resolution(img_h, img_w, pn=cfg.runtime.pn)
    scale_schedule = [(1, h, w) for _, h, w in scale_schedule]

    gt_mask = None
    if args.method == "bitresedit" and args.mask is None:
        raise SystemExit("--mask is required for --method bitresedit (it is mask-only).")
    if args.mask is not None:
        gt_mask = _load_mask(args.mask, img_h, img_w, cfg.runtime.device)

    # Bracket-preserving prompts feed the edit-phrase parser; the
    # bracket-stripped versions are used for text-encoder conditioning.
    src_clean = args.source_prompt.replace("[", "").replace("]", "")
    tgt_clean = args.target_prompt.replace("[", "").replace("]", "")

    result = call_edit_image(
        editor=editor,
        method=args.method,
        image=image,
        source_prompt=src_clean,
        target_prompt=tgt_clean,
        cfg=cfg,
        scale_schedule=scale_schedule,
        gt_mask=gt_mask,
        return_intermediates=False,
        original_prompt_raw=args.source_prompt,
        editing_prompt_raw=args.target_prompt,
    )
    edited = result[0] if isinstance(result, tuple) else result
    save_image(edited, str(args.out))
    print(f"saved edited image -> {args.out}")


if __name__ == "__main__":
    main()
