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
    save_path: Optional[str] = None,
    figsize_per_image: Tuple[int, int] = (4, 4),
) -> None:
    """
    Display original and edited images for each scale side by side.

    Args:
        original_images: List of original image tensors at each scale.
            Each tensor should be [3, H, W] or [1, 3, H, W] in range [0, 1].
        edited_images: List of edited image tensors at each scale.
            Each tensor should be [3, H, W] or [1, 3, H, W] in range [0, 1].
        scale_schedule: Optional list of (t, h, w) tuples for scale labels.
            If None, scales will be numbered 0, 1, 2, ...
        save_path: If provided, save the figure to this path instead of displaying.
            Supported formats: png, jpg, pdf, etc.
        figsize_per_image: Size (width, height) for each image in inches.

    Raises:
        ValueError: If the number of original and edited images don't match.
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

    # Create figure with 2 columns (original, edited) and num_scales rows
    fig_width = figsize_per_image[0] * 2
    fig_height = figsize_per_image[1] * num_scales
    fig, axes = plt.subplots(num_scales, 2, figsize=(fig_width, fig_height))

    # Handle case of single scale (axes won't be 2D)
    if num_scales == 1:
        axes = axes.reshape(1, -1)

    for scale_idx in range(num_scales):
        # Get images for this scale
        orig_img = original_images[scale_idx]
        edit_img = edited_images[scale_idx]

        # Convert tensors to numpy for plotting
        orig_np = _tensor_to_numpy(orig_img)
        edit_np = _tensor_to_numpy(edit_img)

        # Get scale label
        if scale_schedule is not None and scale_idx < len(scale_schedule):
            t, h, w = scale_schedule[scale_idx]
            scale_label = f"Scale {scale_idx} ({h}x{w})"
        else:
            scale_label = f"Scale {scale_idx}"

        # Plot original
        axes[scale_idx, 0].imshow(orig_np)
        axes[scale_idx, 0].set_title(f"{scale_label} - Original")
        axes[scale_idx, 0].axis("off")

        # Plot edited
        axes[scale_idx, 1].imshow(edit_np)
        axes[scale_idx, 1].set_title(f"{scale_label} - Edited")
        axes[scale_idx, 1].axis("off")

    plt.tight_layout()

    if save_path is not None:
        # Ensure parent directory exists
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
            "intermediates must contain 'final_indices'. "
            "Make sure to call edit_image with return_intermediates=True."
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
