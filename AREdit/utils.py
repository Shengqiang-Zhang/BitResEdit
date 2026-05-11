"""
Utility functions for AREdit.
"""

from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def load_image(
    path: str,
    size: Union[int, Tuple[int, int]] = 512,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Load and preprocess an image to [-1, 1] tensor.

    Args:
        path: Path to the image file
        size: Target size (int for square, tuple for (H, W))
        device: Device to load the tensor on

    Returns:
        Tensor of shape [1, 3, H, W] in range [-1, 1]
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not load image: {path}")

    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize
    if isinstance(size, int):
        size = (size, size)
    img = cv2.resize(img, (size[1], size[0]))  # cv2 uses (W, H)

    # Convert to tensor and normalize
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0  # [0, 1]
    img = img * 2.0 - 1.0  # [-1, 1]
    img = img.unsqueeze(0).to(device)

    return img


def save_image(tensor: torch.Tensor, path: str) -> None:
    """
    Save a tensor image to file.

    Args:
        tensor: Image tensor of shape [H, W, 3] or [3, H, W] or [1, 3, H, W] in range [0, 1]
        path: Output file path
    """
    if tensor.dim() == 4:
        tensor = tensor[0]  # Remove batch dim
    if tensor.shape[0] == 3:
        tensor = tensor.permute(1, 2, 0)  # CHW -> HWC

    # Ensure in [0, 1] and convert to numpy (float() handles BFloat16)
    img = tensor.clamp(0, 1).float().cpu().numpy()
    img = (img * 255).astype(np.uint8)

    # Convert RGB to BGR for cv2
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img)


def compute_tv_distance(
    p: torch.Tensor,
    q: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    """
    Compute Total Variation distance between two probability distributions.

    TV(P, Q) = 0.5 * sum(|P - Q|)

    Args:
        p: First probability distribution
        q: Second probability distribution
        dim: Dimension along which to sum

    Returns:
        Total variation distance
    """
    return 0.5 * torch.sum(torch.abs(p - q), dim=dim)


def compute_kl_divergence(
    p: torch.Tensor,
    q: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute KL divergence from P to Q: KL(P || Q).

    Args:
        p: First probability distribution (reference)
        q: Second probability distribution
        dim: Dimension along which to sum
        eps: Small value for numerical stability

    Returns:
        KL divergence
    """
    return torch.sum(p * (torch.log(p + eps) - torch.log(q + eps)), dim=dim)


def sample_from_logits(
    logits: torch.Tensor,
    top_k: int = 0,
    top_p: float = 1.0,
    temperature: float = 1.0,
    rng: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Sample tokens from logits with top-k and top-p filtering.

    Args:
        logits: Logits tensor of shape [..., V] where V is vocabulary size
        top_k: Keep only top-k tokens (0 = disabled)
        top_p: Nucleus sampling threshold (1.0 = disabled)
        temperature: Sampling temperature
        rng: Random number generator

    Returns:
        Sampled indices of shape [...] (last dim removed)
    """
    # Apply temperature
    if temperature != 1.0:
        logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        top_k = min(top_k, logits.shape[-1])
        threshold = logits.topk(top_k, dim=-1)[0][..., -1:]
        logits = torch.where(logits < threshold, float("-inf"), logits)

    # Top-p (nucleus) filtering
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Keep at least one token
        sorted_indices_to_remove[..., 0] = False
        # Shift right to keep the first token above threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()

        # Scatter back to original ordering
        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=-1, index=sorted_indices, src=sorted_indices_to_remove
        )
        logits = torch.where(indices_to_remove, float("-inf"), logits)

    # Sample
    probs = F.softmax(logits, dim=-1)
    original_shape = probs.shape[:-1]
    probs_flat = probs.view(-1, probs.shape[-1])

    if rng is not None:
        samples = torch.multinomial(probs_flat, num_samples=1, generator=rng)
    else:
        samples = torch.multinomial(probs_flat, num_samples=1)

    return samples.view(original_shape)


def get_scale_schedule_from_resolution(
    height: int,
    width: int,
    pn: str = "1M",
) -> list:
    """
    Get the scale schedule based on image resolution and patch number setting.

    Args:
        height: Image height
        width: Image width
        pn: Patch number setting (e.g., "1M", "4M")

    Returns:
        List of (t, h, w) tuples representing the scale schedule
    """
    import numpy as np

    from infinity.utils.dynamic_resolution import (
        dynamic_resolution_h_w,
        h_div_w_templates,
    )

    h_div_w = height / width
    h_div_w_template = h_div_w_templates[
        np.argmin(np.abs(float(h_div_w) - h_div_w_templates))
    ]

    if (
        h_div_w_template in dynamic_resolution_h_w
        and pn in dynamic_resolution_h_w[h_div_w_template]
    ):
        return dynamic_resolution_h_w[h_div_w_template][pn]["scales"]
    else:
        # Fallback to 1.0 aspect ratio
        return dynamic_resolution_h_w[1.0][pn]["scales"]


def display_scale_comparison(
    original_images: list,
    edited_images: list,
    scale_schedule: Optional[list] = None,
    gate_masks: Optional[list] = None,
    save_path: Optional[str] = None,
    figsize_per_image: Tuple[int, int] = (4, 4),
) -> None:
    """Display original, edited, and optionally gate-overlaid images per scale.

    Args:
        original_images: List of original image tensors at each scale.
        edited_images: List of edited image tensors at each scale.
        scale_schedule: Optional list of (t, h, w) tuples for scale labels.
        gate_masks: Optional list of gate tensors [1, 1, H, W] per scale.
            When provided a third column shows the gate overlaid on the
            edited image (red tint where gate > 0).
        save_path: If provided, save the figure to this path.
        figsize_per_image: Size (width, height) for each image in inches.
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    if len(original_images) != len(edited_images):
        raise ValueError(
            f"Number of original images ({len(original_images)}) must match "
            f"number of edited images ({len(edited_images)})"
        )

    num_scales = len(original_images)
    if num_scales == 0:
        print("No images to display.")
        return

    num_cols = 3 if gate_masks else 2
    fig_width = figsize_per_image[0] * num_cols
    fig_height = figsize_per_image[1] * num_scales
    fig, axes = plt.subplots(num_scales, num_cols, figsize=(fig_width, fig_height))

    if num_scales == 1:
        axes = axes.reshape(1, -1)

    for scale_idx in range(num_scales):
        orig_img = original_images[scale_idx]
        edit_img = edited_images[scale_idx]
        orig_np = _tensor_to_numpy(orig_img)
        edit_np = _tensor_to_numpy(edit_img)

        if scale_schedule is not None and scale_idx < len(scale_schedule):
            t, h, w = scale_schedule[scale_idx]
            scale_label = f"Scale {scale_idx} ({h}x{w})"
        else:
            scale_label = f"Scale {scale_idx}"

        axes[scale_idx, 0].imshow(orig_np)
        axes[scale_idx, 0].set_title(f"{scale_label} - Original")
        axes[scale_idx, 0].axis("off")

        axes[scale_idx, 1].imshow(edit_np)
        axes[scale_idx, 1].set_title(f"{scale_label} - Edited")
        axes[scale_idx, 1].axis("off")

        if gate_masks and num_cols == 3:
            gate = gate_masks[scale_idx] if scale_idx < len(gate_masks) else None
            if gate is not None:
                import torch.nn.functional as _F

                g = gate.detach().float()
                if g.dim() == 2:
                    g = g.unsqueeze(0).unsqueeze(0)
                elif g.dim() == 3:
                    g = g.unsqueeze(0)
                # Collapse to single channel if needed.
                if g.shape[1] > 1:
                    g = g.mean(dim=1, keepdim=True)
                img_h, img_w = edit_np.shape[:2]
                g = _F.interpolate(g, size=(img_h, img_w), mode="nearest")
                gate_2d = g[0, 0].cpu().numpy()
                # Overlay: darken non-gated regions, tint gated red.
                overlay = edit_np.copy()
                overlay *= 0.4 + 0.6 * gate_2d[..., None]
                overlay[..., 0] = np.clip(overlay[..., 0] + 0.35 * gate_2d, 0, 1)
                gate_mean = float(gate_2d.mean())
            else:
                overlay = edit_np.copy() * 0.4
                gate_mean = 0.0
            axes[scale_idx, 2].imshow(overlay)
            axes[scale_idx, 2].set_title(f"{scale_label} - Gate (mean={gate_mean:.3f})")
            axes[scale_idx, 2].axis("off")

    plt.tight_layout()

    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved scale comparison to: {save_path}")
    else:
        plt.show()


def _tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    """
    Convert an image tensor to numpy array for matplotlib display.

    Args:
        tensor: Image tensor of shape [3, H, W] or [1, 3, H, W] in range [0, 1].

    Returns:
        Numpy array of shape [H, W, 3] in range [0, 1].
    """
    if tensor.dim() == 4:
        tensor = tensor[0]  # Remove batch dim
    if tensor.shape[0] == 3:
        tensor = tensor.permute(1, 2, 0)  # CHW -> HWC

    return tensor.clamp(0, 1).float().cpu().numpy()


def display_scale_comparison_from_editor(
    editor,
    intermediates: dict,
    save_path: Optional[str] = None,
    figsize_per_image: Tuple[int, int] = (4, 4),
) -> None:
    """
    Display original and edited images for each scale from the editor.

    This is a convenience function that extracts images from the editor's cache
    and intermediates, then displays them side by side.

    Args:
        editor: AREdit editor instance with a populated cache (after calling edit_image).
        intermediates: Dictionary returned by edit_image when return_intermediates=True.
            Must contain 'final_indices' key with token indices at each scale.
        save_path: If provided, save the figure to this path instead of displaying.
            Supported formats: png, jpg, pdf, etc.
        figsize_per_image: Size (width, height) for each image in inches.

    Example:
        edited_image, intermediates = editor.edit_image(
            image=source_image,
            source_prompt="a photo of a cat",
            target_prompt="a photo of a dog",
            return_intermediates=True,
        )
        display_scale_comparison_from_editor(editor, intermediates)
    """
    if editor.cache is None:
        raise ValueError("Editor cache is empty. Call edit_image first.")

    if "final_indices" not in intermediates:
        raise ValueError(
            "display_scale_comparison_from_editor requires 'final_indices' in "
            "intermediates, which is only produced by token-reassembly-based editors "
            "(not DCRE)."
        )

    # Get original images from source cache
    _, original_images = editor.reconstruct_from_source_cache(editor.cache)

    # Get edited images from intermediates
    edited_images = editor.check_edited_images(
        intermediates, editor.cache.scale_schedule
    )

    # Display comparison
    display_scale_comparison(
        original_images=original_images,
        edited_images=edited_images,
        scale_schedule=editor.cache.scale_schedule,
        save_path=save_path,
        figsize_per_image=figsize_per_image,
    )


def display_scale_comparison_from_dcre_editor(
    editor,
    intermediates: dict,
    save_path: Optional[str] = None,
    figsize_per_image: Tuple[int, int] = (4, 4),
) -> None:
    """
    Display per-scale source vs edited image comparison for a DCRE editor.

    Unlike token-reassembly methods, DCRE edits in continuous VAE code space and
    captures partial accumulated codes at each scale during editing. This function
    uses those stored images directly from intermediates.

    Args:
        editor: DCRE editor instance with a populated cache (after calling edit_image).
        intermediates: Dictionary returned by edit_image when return_intermediates=True.
            Must contain 'src_images_per_scale' and 'edit_images_per_scale' keys,
            which are only present when edit_image is called with return_intermediates=True.
        save_path: If provided, save the figure to this path instead of displaying.
        figsize_per_image: Size (width, height) for each image in inches.

    Example:
        edited_image, intermediates = dcre_editor.edit_image(
            image=source_image,
            source_prompt="a photo of a cat",
            target_prompt="a photo of a dog",
            return_intermediates=True,
        )
        display_scale_comparison_from_dcre_editor(dcre_editor, intermediates)
    """
    if "src_images_per_scale" not in intermediates:
        raise ValueError(
            "'src_images_per_scale' not found in intermediates. "
            "Call edit_image with return_intermediates=True."
        )
    if "edit_images_per_scale" not in intermediates:
        raise ValueError(
            "'edit_images_per_scale' not found in intermediates. "
            "Call edit_image with return_intermediates=True."
        )

    scale_schedule = getattr(editor, "scale_schedule", None) or (
        editor.cache.scale_schedule if editor.cache is not None else None
    )

    display_scale_comparison(
        original_images=intermediates["src_images_per_scale"],
        edited_images=intermediates["edit_images_per_scale"],
        scale_schedule=scale_schedule,
        gate_masks=intermediates.get("gates"),
        save_path=save_path,
        figsize_per_image=figsize_per_image,
    )


def visualize_pre_reassemble_image(
    editor,
    intermediates: dict,
    target_scale_idx: int,
    save_path: Optional[str] = None,
) -> torch.Tensor:
    """
    Visualize the image generated BEFORE token reassembling at a specific scale.

    This function decodes an image using:
    - Reassembled tokens (final_indices) for all scales BEFORE target_scale_idx
    - Generated tokens (generated_indices, BEFORE reassembling) at target_scale_idx

    This allows seeing what the model wants to generate given the target prompt,
    before token reassembling is applied.

    Args:
        editor: AREdit editor instance with a populated cache (after calling edit_image).
        intermediates: Dictionary returned by edit_image when return_intermediates=True.
            Must contain 'final_indices' and 'generated_indices' keys.
        target_scale_idx: The scale index at which to visualize the pre-reassemble image.
            For scales [0, target_scale_idx), reassembled tokens are used.
            For scale target_scale_idx, generated (pre-reassemble) tokens are used.
        save_path: If provided, save the image to this path.

    Returns:
        Image tensor [1, 3, H, W] in [0, 1] showing what the model generates
        before token reassembling at target_scale_idx.

    Example:
        edited_image, intermediates = editor.edit_image(
            image=source_image,
            source_prompt="a photo of a cat",
            target_prompt="a photo of a dog",
            return_intermediates=True,
        )
        # Visualize scale 5 before token reassembling
        pre_reassemble_img = visualize_pre_reassemble_image(
            editor, intermediates, target_scale_idx=5, save_path="debug/pre_reassemble_scale5.png"
        )
    """
    from pathlib import Path

    if editor.cache is None:
        raise ValueError("Editor cache is empty. Call edit_image first.")

    if "final_indices" not in intermediates or "generated_indices" not in intermediates:
        raise ValueError(
            "visualize_pre_reassemble_image requires 'final_indices' and "
            "'generated_indices' in intermediates, which are only produced by "
            "token-reassembly-based editors (not DCRE)."
        )

    scale_schedule = editor.cache.scale_schedule
    final_indices_list = intermediates["final_indices"]
    generated_indices_list = intermediates["generated_indices"]

    if target_scale_idx < 0 or target_scale_idx >= len(scale_schedule):
        raise ValueError(
            f"target_scale_idx {target_scale_idx} out of range [0,"
            f" {len(scale_schedule)})"
        )

    # Get VAE scale schedule
    if editor.model.apply_spatial_patchify:
        vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
    else:
        vae_scale_schedule = scale_schedule

    B = 1
    summed_codes = 0

    # Accumulate codes from all scales up to and including target_scale_idx
    for si in range(target_scale_idx + 1):
        pn = scale_schedule[si]

        # Use reassembled tokens for scales before target, generated tokens at target
        if si < target_scale_idx:
            indices = final_indices_list[si]
        else:
            indices = generated_indices_list[si]

        # Reshape indices for VAE: [B, L, D] -> [B, H, W, D]
        idx_reshaped = indices.reshape(B, pn[1], pn[2], -1)
        if editor.model.apply_spatial_patchify:
            idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
            idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
            idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
        idx_reshaped = idx_reshaped.unsqueeze(1)  # [B, 1, H, W, D]

        # Convert bit indices to codes
        codes = editor.vae.quantizer.lfq.indices_to_codes(
            idx_reshaped, label_type="bit_label"
        )

        # Accumulate codes with multi-scale upsampling (matching Infinity's pattern)
        if si == 0:
            summed_codes = F.interpolate(
                codes,
                size=vae_scale_schedule[-1],
                mode=editor.vae.quantizer.z_interplote_up,
            )
        else:
            summed_codes = summed_codes + F.interpolate(
                codes,
                size=vae_scale_schedule[-1],
                mode=editor.vae.quantizer.z_interplote_up,
            )

    # Decode image at target scale resolution
    current_codes = F.interpolate(
        summed_codes,
        size=vae_scale_schedule[target_scale_idx],
        mode=editor.vae.quantizer.z_interplote_up,
    )
    img = editor.vae.decode(current_codes.squeeze(-3))  # [B, 3, H, W]
    img = (img + 1) / 2  # [-1, 1] -> [0, 1]
    img = img.clamp(0, 1)

    # Save if path provided
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(img, str(output_path))
        print(f"Saved pre-reassemble image at scale {target_scale_idx} to: {save_path}")

    return img


def display_pre_reassemble_comparison(
    editor,
    intermediates: dict,
    save_path: Optional[str] = None,
    figsize_per_image: Tuple[int, int] = (4, 4),
) -> None:
    """
    Display pre-reassemble vs reassembled images for all scales side by side.

    For each scale, shows:
    - Left: Image generated with pre-reassemble tokens (what model wants to generate)
    - Right: Image after token reassembling (the actual edited output)

    This helps understand what the model is trying to generate vs what finally
    gets preserved from the original image.

    Args:
        editor: AREdit editor instance with a populated cache (after calling edit_image).
        intermediates: Dictionary returned by edit_image when return_intermediates=True.
            Must contain 'final_indices' and 'generated_indices' keys.
        save_path: If provided, save the figure to this path instead of displaying.
        figsize_per_image: Size (width, height) for each image in inches.

    Example:
        edited_image, intermediates = editor.edit_image(
            image=source_image,
            source_prompt="a photo of a cat",
            target_prompt="a photo of a dog",
            return_intermediates=True,
        )
        display_pre_reassemble_comparison(editor, intermediates, save_path="debug/comparison.png")
    """
    from pathlib import Path

    import matplotlib.pyplot as plt

    if editor.cache is None:
        raise ValueError("Editor cache is empty. Call edit_image first.")

    if "final_indices" not in intermediates or "generated_indices" not in intermediates:
        raise ValueError(
            "display_pre_reassemble_comparison requires 'final_indices' and "
            "'generated_indices' in intermediates, which are only produced by "
            "token-reassembly-based editors (not DCRE)."
        )

    scale_schedule = editor.cache.scale_schedule
    num_scales = len(scale_schedule)

    # Generate pre-reassemble images for all scales
    pre_reassemble_images = []
    for si in range(num_scales):
        img = visualize_pre_reassemble_image(
            editor, intermediates, target_scale_idx=si, save_path=None
        )
        pre_reassemble_images.append(img)

    # Get reassembled images
    reassembled_images = editor.check_edited_images(intermediates, scale_schedule)

    # Create figure with 2 columns (pre-reassemble, reassembled) and num_scales rows
    fig_width = figsize_per_image[0] * 2
    fig_height = figsize_per_image[1] * num_scales
    fig, axes = plt.subplots(num_scales, 2, figsize=(fig_width, fig_height))

    # Handle case of single scale
    if num_scales == 1:
        axes = axes.reshape(1, -1)

    for scale_idx in range(num_scales):
        pre_img = pre_reassemble_images[scale_idx]
        reass_img = reassembled_images[scale_idx]

        # Convert tensors to numpy
        pre_np = _tensor_to_numpy(pre_img)
        reass_np = _tensor_to_numpy(reass_img)

        # Get scale label
        t, h, w = scale_schedule[scale_idx]
        scale_label = f"Scale {scale_idx} ({h * 16}x{w * 16})"

        # Plot pre-reassemble
        axes[scale_idx, 0].imshow(pre_np)
        axes[scale_idx, 0].set_title(f"{scale_label} - Pre-Reassemble")
        axes[scale_idx, 0].axis("off")

        # Plot reassembled (with difference ratio from pre-reassemble)
        change_ratios = intermediates.get("change_ratios", [])
        if scale_idx < len(change_ratios):
            diff_ratio = 1 - change_ratios[scale_idx]
            reass_title = f"{scale_label} - Reassembled (diff: {diff_ratio:.2%})"
        else:
            reass_title = f"{scale_label} - Reassembled"
        axes[scale_idx, 1].imshow(reass_np)
        axes[scale_idx, 1].set_title(reass_title)
        axes[scale_idx, 1].axis("off")

    plt.tight_layout()

    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved pre-reassemble comparison to: {save_path}")
    else:
        plt.show()
