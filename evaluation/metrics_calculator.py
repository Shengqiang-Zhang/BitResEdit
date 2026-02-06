"""
Metrics Calculator for PIE-Bench Evaluation.

Implements all 8 metrics used in the PIE-Bench benchmark:
- structure_distance: DINO-ViT based structure similarity
- psnr_unedit_part: PSNR on unedited regions
- lpips_unedit_part: LPIPS on unedited regions
- mse_unedit_part: MSE on unedited regions
- ssim_unedit_part: SSIM on unedited regions
- clip_similarity_source_image: CLIP similarity with source prompt
- clip_similarity_target_image: CLIP similarity with target prompt
- clip_similarity_target_image_edit_part: CLIP similarity on edited region

Reference: https://github.com/cure-lab/PnPInversion
"""

from typing import Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.transforms import Resize


class VitExtractor:
    """DINO-ViT feature extractor for structure distance computation."""

    BLOCK_KEY = "block"
    ATTN_KEY = "attn"
    PATCH_IMD_KEY = "patch_imd"
    QKV_KEY = "qkv"
    KEY_LIST = [BLOCK_KEY, ATTN_KEY, PATCH_IMD_KEY, QKV_KEY]

    def __init__(self, model_name: str, device: str):
        self.model = torch.hub.load("facebookresearch/dino:main", model_name).to(device)
        self.model.eval()
        self.model_name = model_name
        self.hook_handlers = []
        self.layers_dict = {}
        self.outputs_dict = {}
        for key in VitExtractor.KEY_LIST:
            self.layers_dict[key] = []
            self.outputs_dict[key] = []
        self._init_hooks_data()
        self.device = device

    def _init_hooks_data(self):
        self.layers_dict[VitExtractor.BLOCK_KEY] = list(range(12))
        self.layers_dict[VitExtractor.ATTN_KEY] = list(range(12))
        self.layers_dict[VitExtractor.QKV_KEY] = list(range(12))
        self.layers_dict[VitExtractor.PATCH_IMD_KEY] = list(range(12))
        for key in VitExtractor.KEY_LIST:
            self.outputs_dict[key] = []

    def _register_hooks(self):
        for block_idx, block in enumerate(self.model.blocks):
            if block_idx in self.layers_dict[VitExtractor.BLOCK_KEY]:
                self.hook_handlers.append(
                    block.register_forward_hook(self._get_block_hook())
                )
            if block_idx in self.layers_dict[VitExtractor.ATTN_KEY]:
                self.hook_handlers.append(
                    block.attn.attn_drop.register_forward_hook(self._get_attn_hook())
                )
            if block_idx in self.layers_dict[VitExtractor.QKV_KEY]:
                self.hook_handlers.append(
                    block.attn.qkv.register_forward_hook(self._get_qkv_hook())
                )
            if block_idx in self.layers_dict[VitExtractor.PATCH_IMD_KEY]:
                self.hook_handlers.append(
                    block.attn.register_forward_hook(self._get_patch_imd_hook())
                )

    def _clear_hooks(self):
        for handler in self.hook_handlers:
            handler.remove()
        self.hook_handlers = []

    def _get_block_hook(self):
        def _get_block_output(model, input, output):
            self.outputs_dict[VitExtractor.BLOCK_KEY].append(output)

        return _get_block_output

    def _get_attn_hook(self):
        def _get_attn_output(model, inp, output):
            self.outputs_dict[VitExtractor.ATTN_KEY].append(output)

        return _get_attn_output

    def _get_qkv_hook(self):
        def _get_qkv_output(model, inp, output):
            self.outputs_dict[VitExtractor.QKV_KEY].append(output)

        return _get_qkv_output

    def _get_patch_imd_hook(self):
        def _get_attn_output(model, inp, output):
            self.outputs_dict[VitExtractor.PATCH_IMD_KEY].append(output[0])

        return _get_attn_output

    def get_feature_from_input(self, input_img):
        self._register_hooks()
        self.model(input_img)
        feature = self.outputs_dict[VitExtractor.BLOCK_KEY]
        self._clear_hooks()
        self._init_hooks_data()
        return feature

    def get_qkv_feature_from_input(self, input_img):
        self._register_hooks()
        self.model(input_img)
        feature = self.outputs_dict[VitExtractor.QKV_KEY]
        self._clear_hooks()
        self._init_hooks_data()
        return feature

    def get_patch_size(self):
        return 8 if "8" in self.model_name else 16

    def get_patch_num(self, input_img_shape):
        b, c, h, w = input_img_shape
        patch_size = self.get_patch_size()
        return 1 + (h // patch_size) * (w // patch_size)

    def get_head_num(self):
        if "dino" in self.model_name:
            return 6 if "s" in self.model_name else 12
        return 6 if "small" in self.model_name else 12

    def get_embedding_dim(self):
        if "dino" in self.model_name:
            return 384 if "s" in self.model_name else 768
        return 384 if "small" in self.model_name else 768

    def get_keys_from_qkv(self, qkv, input_img_shape):
        patch_num = self.get_patch_num(input_img_shape)
        head_num = self.get_head_num()
        embedding_dim = self.get_embedding_dim()
        k = qkv.reshape(patch_num, 3, head_num, embedding_dim // head_num).permute(
            1, 2, 0, 3
        )[1]
        return k

    def get_keys_from_input(self, input_img, layer_num):
        qkv_features = self.get_qkv_feature_from_input(input_img)[layer_num]
        keys = self.get_keys_from_qkv(qkv_features, input_img.shape)
        return keys

    def get_keys_self_sim_from_input(self, input_img, layer_num):
        keys = self.get_keys_from_input(input_img, layer_num=layer_num)
        h, t, d = keys.shape
        concatenated_keys = keys.transpose(0, 1).reshape(t, h * d)
        ssim_map = self.attn_cosine_sim(concatenated_keys[None, None, ...])
        return ssim_map

    def attn_cosine_sim(self, x, eps=1e-08):
        x = x[0]
        norm1 = x.norm(dim=2, keepdim=True)
        factor = torch.clamp(norm1 @ norm1.permute(0, 2, 1), min=eps)
        sim_matrix = (x @ x.permute(0, 2, 1)) / factor
        return sim_matrix


class StructureDistanceCalculator(torch.nn.Module):
    """DINO-ViT based structure distance calculator."""

    def __init__(self, device: str):
        super().__init__()
        self.device = device
        self.extractor = VitExtractor(model_name="dino_vitb8", device=device)

        imagenet_norm = transforms.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        global_resize_transform = Resize(224, max_size=480)

        self.global_transform = transforms.Compose(
            [global_resize_transform, imagenet_norm]
        )

    def calculate_global_ssim_loss(self, img_pred, img_gt):
        """Calculate structure distance using DINO key self-similarity."""
        loss = 0.0
        for a, b in zip(img_gt, img_pred):
            a = self.global_transform(a)
            b = self.global_transform(b)
            with torch.no_grad():
                target_keys_self_sim = self.extractor.get_keys_self_sim_from_input(
                    a.unsqueeze(0), layer_num=11
                )
            keys_ssim = self.extractor.get_keys_self_sim_from_input(
                b.unsqueeze(0), layer_num=11
            )
            loss += F.mse_loss(keys_ssim, target_keys_self_sim)
        return loss


class MetricsCalculator:
    """
    Calculator for all PIE-Bench evaluation metrics.

    Metrics:
    - structure_distance: DINO-ViT based structure similarity (lower is better)
    - psnr: Peak Signal-to-Noise Ratio (higher is better)
    - lpips: Learned Perceptual Image Patch Similarity (lower is better)
    - mse: Mean Squared Error (lower is better)
    - ssim: Structural Similarity Index (higher is better)
    - clip_similarity: CLIP text-image similarity (higher is better)
    """

    def __init__(self, device: str = "cuda"):
        self.device = device

        # Lazy loading of metrics to avoid import errors if libs not installed
        self._clip_calculator = None
        self._psnr_calculator = None
        self._lpips_calculator = None
        self._mse_calculator = None
        self._ssim_calculator = None
        self._structure_calculator = None

    @property
    def clip_metric_calculator(self):
        if self._clip_calculator is None:
            from torchmetrics.multimodal import CLIPScore

            self._clip_calculator = CLIPScore(
                model_name_or_path="openai/clip-vit-large-patch14"
            ).to(self.device)
        return self._clip_calculator

    @property
    def psnr_metric_calculator(self):
        if self._psnr_calculator is None:
            from torchmetrics.image import PeakSignalNoiseRatio

            self._psnr_calculator = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        return self._psnr_calculator

    @property
    def lpips_metric_calculator(self):
        if self._lpips_calculator is None:
            from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

            self._lpips_calculator = LearnedPerceptualImagePatchSimilarity(
                net_type="squeeze"
            ).to(self.device)
        return self._lpips_calculator

    @property
    def mse_metric_calculator(self):
        if self._mse_calculator is None:
            from torchmetrics.regression import MeanSquaredError

            self._mse_calculator = MeanSquaredError().to(self.device)
        return self._mse_calculator

    @property
    def ssim_metric_calculator(self):
        if self._ssim_calculator is None:
            from torchmetrics.image import StructuralSimilarityIndexMeasure

            self._ssim_calculator = StructuralSimilarityIndexMeasure(data_range=1.0).to(
                self.device
            )
        return self._ssim_calculator

    @property
    def structure_distance_calculator(self):
        if self._structure_calculator is None:
            self._structure_calculator = StructureDistanceCalculator(device=self.device)
        return self._structure_calculator

    def calculate_clip_similarity(
        self,
        img: Union[np.ndarray, Image.Image],
        txt: str,
        mask: Optional[np.ndarray] = None,
    ) -> float:
        """Calculate CLIP similarity between image and text."""
        img = np.array(img)

        if mask is not None:
            mask = np.array(mask)
            img = np.uint8(img * mask)

        img_tensor = torch.tensor(img).permute(2, 0, 1).to(self.device)
        score = self.clip_metric_calculator(img_tensor, txt)
        return score.cpu().item()

    def calculate_psnr(
        self,
        img_pred: Union[np.ndarray, Image.Image],
        img_gt: Union[np.ndarray, Image.Image],
        mask_pred: Optional[np.ndarray] = None,
        mask_gt: Optional[np.ndarray] = None,
    ) -> float:
        """Calculate PSNR between predicted and ground truth images."""
        img_pred = np.array(img_pred).astype(np.float32) / 255
        img_gt = np.array(img_gt).astype(np.float32) / 255
        assert img_pred.shape == img_gt.shape, (
            f"Image shapes should be the same. img_pred: {img_pred.shape}, img_gt:"
            f" {img_gt.shape}"
        )

        if mask_pred is not None:
            mask_pred = np.array(mask_pred).astype(np.float32)
            img_pred = img_pred * mask_pred
        if mask_gt is not None:
            mask_gt = np.array(mask_gt).astype(np.float32)
            img_gt = img_gt * mask_gt

        img_pred_tensor = (
            torch.tensor(img_pred).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )
        img_gt_tensor = (
            torch.tensor(img_gt).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )

        score = self.psnr_metric_calculator(img_pred_tensor, img_gt_tensor)
        return score.cpu().item()

    def calculate_lpips(
        self,
        img_pred: Union[np.ndarray, Image.Image],
        img_gt: Union[np.ndarray, Image.Image],
        mask_pred: Optional[np.ndarray] = None,
        mask_gt: Optional[np.ndarray] = None,
    ) -> float:
        """Calculate LPIPS between predicted and ground truth images."""
        img_pred = np.array(img_pred).astype(np.float32) / 255
        img_gt = np.array(img_gt).astype(np.float32) / 255
        assert img_pred.shape == img_gt.shape, (
            f"Image shapes should be the same. img_pred: {img_pred.shape}, img_gt:"
            f" {img_gt.shape}"
        )

        if mask_pred is not None:
            mask_pred = np.array(mask_pred).astype(np.float32)
            img_pred = img_pred * mask_pred
        if mask_gt is not None:
            mask_gt = np.array(mask_gt).astype(np.float32)
            img_gt = img_gt * mask_gt

        img_pred_tensor = (
            torch.tensor(img_pred).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )
        img_gt_tensor = (
            torch.tensor(img_gt).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )

        # LPIPS expects input in [-1, 1]
        score = self.lpips_metric_calculator(
            img_pred_tensor * 2 - 1, img_gt_tensor * 2 - 1
        )
        return score.cpu().item()

    def calculate_mse(
        self,
        img_pred: Union[np.ndarray, Image.Image],
        img_gt: Union[np.ndarray, Image.Image],
        mask_pred: Optional[np.ndarray] = None,
        mask_gt: Optional[np.ndarray] = None,
    ) -> float:
        """Calculate MSE between predicted and ground truth images."""
        img_pred = np.array(img_pred).astype(np.float32) / 255
        img_gt = np.array(img_gt).astype(np.float32) / 255
        assert img_pred.shape == img_gt.shape, (
            f"Image shapes should be the same. img_pred: {img_pred.shape}, img_gt:"
            f" {img_gt.shape}"
        )

        if mask_pred is not None:
            mask_pred = np.array(mask_pred).astype(np.float32)
            img_pred = img_pred * mask_pred
        if mask_gt is not None:
            mask_gt = np.array(mask_gt).astype(np.float32)
            img_gt = img_gt * mask_gt

        img_pred_tensor = torch.tensor(img_pred).permute(2, 0, 1).to(self.device)
        img_gt_tensor = torch.tensor(img_gt).permute(2, 0, 1).to(self.device)

        score = self.mse_metric_calculator(
            img_pred_tensor.contiguous(), img_gt_tensor.contiguous()
        )
        return score.cpu().item()

    def calculate_ssim(
        self,
        img_pred: Union[np.ndarray, Image.Image],
        img_gt: Union[np.ndarray, Image.Image],
        mask_pred: Optional[np.ndarray] = None,
        mask_gt: Optional[np.ndarray] = None,
    ) -> float:
        """Calculate SSIM between predicted and ground truth images."""
        img_pred = np.array(img_pred).astype(np.float32) / 255
        img_gt = np.array(img_gt).astype(np.float32) / 255
        assert img_pred.shape == img_gt.shape, (
            f"Image shapes should be the same. img_pred: {img_pred.shape}, img_gt:"
            f" {img_gt.shape}"
        )

        if mask_pred is not None:
            mask_pred = np.array(mask_pred).astype(np.float32)
            img_pred = img_pred * mask_pred
        if mask_gt is not None:
            mask_gt = np.array(mask_gt).astype(np.float32)
            img_gt = img_gt * mask_gt

        img_pred_tensor = (
            torch.tensor(img_pred).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )
        img_gt_tensor = (
            torch.tensor(img_gt).permute(2, 0, 1).unsqueeze(0).to(self.device)
        )

        score = self.ssim_metric_calculator(img_pred_tensor, img_gt_tensor)
        return score.cpu().item()

    def calculate_structure_distance(
        self,
        img_pred: Union[np.ndarray, Image.Image],
        img_gt: Union[np.ndarray, Image.Image],
        mask_pred: Optional[np.ndarray] = None,
        mask_gt: Optional[np.ndarray] = None,
    ) -> float:
        """Calculate structure distance using DINO-ViT features."""
        img_pred = np.array(img_pred).astype(np.float32) / 255
        img_gt = np.array(img_gt).astype(np.float32) / 255
        assert img_pred.shape == img_gt.shape, (
            f"Image shapes should be the same. img_pred: {img_pred.shape}, img_gt:"
            f" {img_gt.shape}"
        )

        if mask_pred is not None:
            mask_pred = np.array(mask_pred).astype(np.float32)
            img_pred = img_pred * mask_pred
        if mask_gt is not None:
            mask_gt = np.array(mask_gt).astype(np.float32)
            img_gt = img_gt * mask_gt

        img_pred = torch.from_numpy(np.transpose(img_pred, axes=(2, 0, 1))).to(
            self.device
        )
        img_gt = torch.from_numpy(np.transpose(img_gt, axes=(2, 0, 1))).to(self.device)
        img_pred = torch.unsqueeze(img_pred, 0)
        img_gt = torch.unsqueeze(img_gt, 0)

        structure_distance = (
            self.structure_distance_calculator.calculate_global_ssim_loss(
                img_gt, img_pred
            )
        )
        return structure_distance.data.cpu().numpy()


def mask_decode(encoded_mask: list, image_shape: tuple = (512, 512)) -> np.ndarray:
    """
    Decode RLE-encoded mask to binary mask array.

    Args:
        encoded_mask: RLE encoded mask as list of (start, length) pairs
        image_shape: Shape of output mask (H, W)

    Returns:
        Binary mask array of shape (H, W)
    """
    length = image_shape[0] * image_shape[1]
    mask_array = np.zeros((length,))

    for i in range(0, len(encoded_mask), 2):
        splice_len = min(encoded_mask[i + 1], length - encoded_mask[i])
        for j in range(splice_len):
            mask_array[encoded_mask[i] + j] = 1

    mask_array = mask_array.reshape(image_shape[0], image_shape[1])

    # To avoid annotation errors in boundary
    mask_array[0, :] = 1
    mask_array[-1, :] = 1
    mask_array[:, 0] = 1
    mask_array[:, -1] = 1

    return mask_array


def calculate_metric(
    metrics_calculator: MetricsCalculator,
    metric: str,
    src_image: Image.Image,
    tgt_image: Image.Image,
    src_mask: np.ndarray,
    tgt_mask: np.ndarray,
    src_prompt: str,
    tgt_prompt: str,
) -> Union[float, str]:
    """
    Calculate a single metric.

    Args:
        metrics_calculator: MetricsCalculator instance
        metric: Name of metric to calculate
        src_image: Source image
        tgt_image: Target/edited image
        src_mask: Source mask (1 = edit region, 0 = preserve region)
        tgt_mask: Target mask
        src_prompt: Source/original prompt
        tgt_prompt: Target/editing prompt

    Returns:
        Metric value or "nan" if not applicable
    """
    if metric == "psnr":
        return metrics_calculator.calculate_psnr(src_image, tgt_image, None, None)
    if metric == "lpips":
        return metrics_calculator.calculate_lpips(src_image, tgt_image, None, None)
    if metric == "mse":
        return metrics_calculator.calculate_mse(src_image, tgt_image, None, None)
    if metric == "ssim":
        return metrics_calculator.calculate_ssim(src_image, tgt_image, None, None)
    if metric == "structure_distance":
        return metrics_calculator.calculate_structure_distance(
            src_image, tgt_image, None, None
        )

    if metric == "psnr_unedit_part":
        if (1 - src_mask).sum() == 0 or (1 - tgt_mask).sum() == 0:
            return "nan"
        return metrics_calculator.calculate_psnr(
            src_image, tgt_image, 1 - src_mask, 1 - tgt_mask
        )
    if metric == "lpips_unedit_part":
        if (1 - src_mask).sum() == 0 or (1 - tgt_mask).sum() == 0:
            return "nan"
        return metrics_calculator.calculate_lpips(
            src_image, tgt_image, 1 - src_mask, 1 - tgt_mask
        )
    if metric == "mse_unedit_part":
        if (1 - src_mask).sum() == 0 or (1 - tgt_mask).sum() == 0:
            return "nan"
        return metrics_calculator.calculate_mse(
            src_image, tgt_image, 1 - src_mask, 1 - tgt_mask
        )
    if metric == "ssim_unedit_part":
        if (1 - src_mask).sum() == 0 or (1 - tgt_mask).sum() == 0:
            return "nan"
        return metrics_calculator.calculate_ssim(
            src_image, tgt_image, 1 - src_mask, 1 - tgt_mask
        )

    if metric == "clip_similarity_source_image":
        return metrics_calculator.calculate_clip_similarity(src_image, src_prompt, None)
    if metric == "clip_similarity_target_image":
        return metrics_calculator.calculate_clip_similarity(tgt_image, tgt_prompt, None)
    if metric == "clip_similarity_target_image_edit_part":
        if tgt_mask.sum() == 0:
            return "nan"
        return metrics_calculator.calculate_clip_similarity(
            tgt_image, tgt_prompt, tgt_mask
        )

    raise ValueError(f"Unknown metric: {metric}")
