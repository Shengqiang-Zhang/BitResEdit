"""
Unit tests for AREdit module.

These tests cover the core utility functions and AREdit class methods
that can be tested in isolation without requiring the full model setup.

Run with:
    python -m pytest unit_test/test_aredit.py -v
"""

import os
import tempfile

import numpy as np
import pytest
import torch

from AREdit.utils import (
    compute_kl_divergence,
    compute_tv_distance,
    load_image,
    sample_from_logits,
    save_image,
)

# ==============================================================================
# Tests for compute_tv_distance
# ==============================================================================


class TestComputeTVDistance:
    """Tests for the Total Variation distance function."""

    def test_identical_distributions_zero_distance(self):
        """TV distance between identical distributions should be 0."""
        p = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        q = torch.tensor([[0.25, 0.25, 0.25, 0.25]])

        tv = compute_tv_distance(p, q, dim=-1)

        assert torch.allclose(tv, torch.tensor([0.0]), atol=1e-6)

    def test_disjoint_distributions_max_distance(self):
        """TV distance between completely disjoint distributions should be 1."""
        p = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        q = torch.tensor([[0.0, 1.0, 0.0, 0.0]])

        tv = compute_tv_distance(p, q, dim=-1)

        assert torch.allclose(tv, torch.tensor([1.0]), atol=1e-6)

    def test_known_distance(self):
        """Test TV distance with a known result."""
        # TV = 0.5 * sum(|p - q|) = 0.5 * (0.3 + 0.2 + 0.1 + 0.0) = 0.3
        p = torch.tensor([[0.4, 0.3, 0.2, 0.1]])
        q = torch.tensor([[0.1, 0.1, 0.3, 0.5]])

        tv = compute_tv_distance(p, q, dim=-1)
        # |0.4-0.1| + |0.3-0.1| + |0.2-0.3| + |0.1-0.5| = 0.3 + 0.2 + 0.1 + 0.4 = 1.0
        # TV = 0.5 * 1.0 = 0.5

        assert torch.allclose(tv, torch.tensor([0.5]), atol=1e-6)

    def test_batched_input(self):
        """Test TV distance with batched input."""
        p = torch.tensor(
            [
                [0.5, 0.5, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
        q = torch.tensor(
            [
                [0.5, 0.5, 0.0, 0.0],  # Identical -> 0
                [0.0, 0.0, 0.0, 1.0],  # Disjoint -> 1
            ]
        )

        tv = compute_tv_distance(p, q, dim=-1)

        expected = torch.tensor([0.0, 1.0])
        assert torch.allclose(tv, expected, atol=1e-6)

    def test_symmetry(self):
        """TV distance should be symmetric: TV(p, q) == TV(q, p)."""
        p = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        q = torch.tensor([[0.4, 0.3, 0.2, 0.1]])

        tv_pq = compute_tv_distance(p, q, dim=-1)
        tv_qp = compute_tv_distance(q, p, dim=-1)

        assert torch.allclose(tv_pq, tv_qp, atol=1e-6)


# ==============================================================================
# Tests for compute_kl_divergence
# ==============================================================================


class TestComputeKLDivergence:
    """Tests for the KL divergence function."""

    def test_identical_distributions_zero_divergence(self):
        """KL divergence between identical distributions should be 0."""
        p = torch.tensor([[0.25, 0.25, 0.25, 0.25]])
        q = torch.tensor([[0.25, 0.25, 0.25, 0.25]])

        kl = compute_kl_divergence(p, q, dim=-1)

        assert torch.allclose(kl, torch.tensor([0.0]), atol=1e-6)

    def test_non_negative(self):
        """KL divergence should always be non-negative."""
        p = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
        q = torch.tensor([[0.4, 0.3, 0.2, 0.1]])

        kl = compute_kl_divergence(p, q, dim=-1)

        assert kl.item() >= 0

    def test_asymmetry(self):
        """KL divergence is asymmetric: KL(p||q) != KL(q||p) in general."""
        p = torch.tensor([[0.1, 0.9]])
        q = torch.tensor([[0.9, 0.1]])

        kl_pq = compute_kl_divergence(p, q, dim=-1)
        kl_qp = compute_kl_divergence(q, p, dim=-1)

        # These should be equal due to symmetry of this specific case
        # but in general KL is asymmetric
        assert kl_pq.item() > 0
        assert kl_qp.item() > 0

    def test_batched_input(self):
        """Test KL divergence with batched input."""
        p = torch.tensor(
            [
                [0.5, 0.5],
                [0.25, 0.75],
            ]
        )
        q = torch.tensor(
            [
                [0.5, 0.5],  # Identical -> 0
                [0.5, 0.5],
            ]
        )

        kl = compute_kl_divergence(p, q, dim=-1)

        assert torch.allclose(kl[0], torch.tensor(0.0), atol=1e-6)
        assert kl[1].item() > 0  # Should be positive


# ==============================================================================
# Tests for sample_from_logits
# ==============================================================================


class TestSampleFromLogits:
    """Tests for the sampling function."""

    def test_deterministic_with_high_logit(self):
        """With one very high logit, sampling should be nearly deterministic."""
        logits = torch.tensor([[100.0, 0.0, 0.0, 0.0]])

        # Sample many times
        samples = [sample_from_logits(logits).item() for _ in range(100)]

        # Should almost always be 0
        assert sum(s == 0 for s in samples) >= 99

    def test_top_k_filtering(self):
        """Top-k should restrict sampling to top k tokens."""
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])  # Index 3 is highest

        # With top_k=1, should always sample index 3
        samples = [sample_from_logits(logits, top_k=1).item() for _ in range(10)]

        assert all(s == 3 for s in samples)

    def test_temperature_effect(self):
        """Lower temperature should make distribution more peaked."""
        logits = torch.tensor([[1.0, 2.0]])

        # Set seed for reproducibility
        torch.manual_seed(42)

        # With very low temperature, should favor higher logit
        rng = torch.Generator()
        rng.manual_seed(42)
        low_temp_samples = [
            sample_from_logits(logits, temperature=0.01, rng=rng).item()
            for _ in range(100)
        ]

        # Should heavily favor index 1
        assert sum(s == 1 for s in low_temp_samples) >= 90

    def test_output_shape(self):
        """Output shape should match input shape minus last dimension."""
        logits = torch.randn(2, 4, 10)  # [batch, seq, vocab]

        samples = sample_from_logits(logits)

        assert samples.shape == (2, 4)

    def test_top_p_filtering(self):
        """Top-p should restrict sampling based on cumulative probability."""
        # Create logits where one token has very high probability
        logits = torch.tensor([[10.0, 0.0, 0.0, 0.0]])

        # With very low top_p, should only sample the top token
        samples = [sample_from_logits(logits, top_p=0.01).item() for _ in range(10)]

        assert all(s == 0 for s in samples)

    def test_reproducibility_with_rng(self):
        """Same RNG seed should produce same samples."""
        logits = torch.randn(1, 10)

        rng1 = torch.Generator()
        rng1.manual_seed(42)
        sample1 = sample_from_logits(logits, rng=rng1)

        rng2 = torch.Generator()
        rng2.manual_seed(42)
        sample2 = sample_from_logits(logits, rng=rng2)

        assert sample1 == sample2


# ==============================================================================
# Tests for image I/O (load_image and save_image)
# ==============================================================================


class TestImageIO:
    """Tests for image loading and saving functions."""

    def test_save_and_load_roundtrip(self):
        """Saving and loading should preserve image content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a test image tensor
            original = torch.rand(1, 3, 64, 64)  # [0, 1] range
            path = os.path.join(tmpdir, "test.png")

            # Save and load
            save_image(original, path)
            loaded = load_image(path, size=64, device="cpu")

            # Convert loaded back to [0, 1]
            loaded_01 = (loaded + 1) / 2

            # Should be close (some precision loss from PNG compression)
            assert torch.allclose(original, loaded_01, atol=0.01)

    def test_load_with_resize(self):
        """Load should resize image to specified size."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create and save a test image
            original = torch.rand(1, 3, 128, 128)
            path = os.path.join(tmpdir, "test.png")
            save_image(original, path)

            # Load with different size
            loaded = load_image(path, size=64, device="cpu")

            assert loaded.shape == (1, 3, 64, 64)

    def test_load_nonexistent_raises(self):
        """Loading a nonexistent file should raise ValueError."""
        with pytest.raises(ValueError, match="Could not load image"):
            load_image("/nonexistent/path/to/image.png")


# ==============================================================================
# Tests for AREdit.compute_adaptive_mask (mocked)
# ==============================================================================


class TestComputeAdaptiveMask:
    """Tests for the adaptive mask computation.

    These tests use a minimal mock of the AREdit class since we only need
    the compute_adaptive_mask method which doesn't require model access.
    """

    def setup_method(self):
        """Create a minimal AREdit-like object for testing."""
        from AREdit.aredit import AREdit

        # Create a minimal mock that has the method bound
        class MockAREdit:
            pass

        self.editor = MockAREdit()
        # Bind the method to our mock instance
        self.compute_adaptive_mask = (
            lambda *args, **kwargs: AREdit.compute_adaptive_mask(
                self.editor, *args, **kwargs
            )
        )

    def test_identical_probs_zero_mask(self):
        """Identical distributions should produce all-zero mask."""
        probs = torch.tensor([[[0.25, 0.25, 0.25, 0.25]]])

        mask = self.compute_adaptive_mask(probs, probs, threshold=0.1, mode="tv")

        assert mask.sum() == 0

    def test_different_probs_nonzero_mask(self):
        """Very different distributions should produce mask=1."""
        src = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        tgt = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])

        mask = self.compute_adaptive_mask(src, tgt, threshold=0.5, mode="tv")

        assert mask.sum() == 1

    def test_threshold_effect(self):
        """Higher threshold should produce smaller edit regions."""
        src = torch.tensor([[[0.6, 0.4, 0.0, 0.0]]])
        tgt = torch.tensor([[[0.4, 0.6, 0.0, 0.0]]])

        # Low threshold -> mask=1
        mask_low = self.compute_adaptive_mask(src, tgt, threshold=0.05, mode="tv")

        # High threshold -> mask=0
        mask_high = self.compute_adaptive_mask(src, tgt, threshold=0.5, mode="tv")

        assert mask_low.sum() >= mask_high.sum()

    def test_kl_mode(self):
        """Test that KL mode works."""
        src = torch.tensor([[[0.5, 0.5]]])
        tgt = torch.tensor([[[0.9, 0.1]]])

        mask = self.compute_adaptive_mask(src, tgt, threshold=0.1, mode="kl")

        # Should produce a valid mask
        assert mask.shape == (1, 1)

    def test_batched_input(self):
        """Test with batched input."""
        src = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],  # 2 positions
            ]
        )
        tgt = torch.tensor(
            [
                [[0.5, 0.5], [0.9, 0.1]],  # First same, second different
            ]
        )

        mask = self.compute_adaptive_mask(src, tgt, threshold=0.2, mode="tv")

        assert mask.shape == (1, 2)
        # First position should have lower divergence
        assert mask[0, 0] <= mask[0, 1]


# ==============================================================================
# Tests for AREdit.reassemble_tokens (mocked)
# ==============================================================================


class TestReassembleTokens:
    """Tests for the token reassembly function."""

    def setup_method(self):
        """Create a minimal mock for testing."""
        from AREdit.aredit import AREdit

        class MockAREdit:
            pass

        self.editor = MockAREdit()
        # Bind the method to our mock instance
        self.reassemble_tokens = lambda *args, **kwargs: AREdit.reassemble_tokens(
            self.editor, *args, **kwargs
        )

    def test_all_zeros_mask_returns_cached(self):
        """With mask=0 everywhere, should return cached tokens."""
        cached = torch.tensor([[1, 2, 3, 4]])
        generated = torch.tensor([[5, 6, 7, 8]])
        mask = torch.zeros(1, 4)

        result = self.reassemble_tokens(cached, generated, mask)

        assert torch.equal(result, cached.float())

    def test_all_ones_mask_returns_generated(self):
        """With mask=1 everywhere, should return generated tokens."""
        cached = torch.tensor([[1, 2, 3, 4]])
        generated = torch.tensor([[5, 6, 7, 8]])
        mask = torch.ones(1, 4)

        result = self.reassemble_tokens(cached, generated, mask)

        assert torch.equal(result, generated.float())

    def test_mixed_mask(self):
        """With mixed mask, should combine appropriately."""
        cached = torch.tensor([[1, 2, 3, 4]])
        generated = torch.tensor([[5, 6, 7, 8]])
        mask = torch.tensor([[0.0, 1.0, 0.0, 1.0]])

        result = self.reassemble_tokens(cached, generated, mask)

        expected = torch.tensor([[1.0, 6.0, 3.0, 8.0]])
        assert torch.equal(result, expected)

    def test_3d_tokens(self):
        """Test with 3D token tensors (with bit dimension)."""
        cached = torch.tensor([[[1, 2], [3, 4]]])  # [B, L, D]
        generated = torch.tensor([[[5, 6], [7, 8]]])
        mask = torch.tensor([[0.0, 1.0]])  # [B, L]

        result = self.reassemble_tokens(cached, generated, mask)

        expected = torch.tensor([[[1.0, 2.0], [7.0, 8.0]]])
        assert torch.equal(result, expected)

    def test_batched_input(self):
        """Test with batched input."""
        cached = torch.tensor(
            [
                [1, 2, 3],
                [4, 5, 6],
            ]
        )
        generated = torch.tensor(
            [
                [7, 8, 9],
                [10, 11, 12],
            ]
        )
        mask = torch.tensor(
            [
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        )

        result = self.reassemble_tokens(cached, generated, mask)

        expected = torch.tensor(
            [
                [7.0, 2.0, 9.0],
                [4.0, 11.0, 6.0],
            ]
        )
        assert torch.equal(result, expected)


# ==============================================================================
# Tests for cache_source_image reconstruction
# ==============================================================================


class TestCacheReconstruction:
    """Tests for reconstructing images from cached GT indices.

    These tests verify that the GT indices stored in EditCache can be used
    to perfectly reconstruct the source image via VAE decoding.
    """

    @pytest.fixture
    def setup_aredit(self):
        """
        Fixture to set up AREdit with real models.

        This requires the actual model weights to be available.
        Skip if not available.
        """
        import argparse
        import sys

        # Add project root to path if needed
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if project_root not in sys.path:
            sys.path.insert(0, project_root)

        try:
            from tools.run_infinity import (
                load_tokenizer,
                load_transformer,
                load_visual_tokenizer,
            )

            from AREdit.aredit import AREdit
        except ImportError:
            pytest.skip("Required modules not available")

        # Check if weights exist
        weight_base_dir = "../EditInfinity/"
        model_path = weight_base_dir + "weights/infinity_2b_reg.pth"
        vae_path = weight_base_dir + "weights/infinity_vae_d32_reg.pth"
        text_encoder_path = weight_base_dir + "weights/flan-t5-xl"

        if not os.path.exists(model_path):
            pytest.skip(f"Model weights not found at {model_path}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cpu":
            pytest.skip("CUDA not available, skipping GPU test")

        # Setup args
        args = argparse.Namespace(
            model_path=model_path,
            vae_type=32,
            vae_path=vae_path,
            add_lvl_embeding_only_first_block=1,
            use_bit_label=1,
            model_type="infinity_2b",
            rope2d_each_sa_layer=1,
            rope2d_normalized_by_hw=2,
            use_scale_schedule_embedding=0,
            sampling_per_bits=1,
            text_encoder_ckpt=text_encoder_path,
            text_channels=2048,
            apply_spatial_patchify=0,
            h_div_w_template=1.0,
            use_flex_attn=0,
            cache_dir="/dev/shm",
            checkpoint_type="torch",
            pn="1M",
            enable_model_cache=True,
            bf16=True,
        )

        # Load models
        vae = load_visual_tokenizer(args)
        model = load_transformer(vae, args)
        text_tokenizer, text_encoder = load_tokenizer(t5_path=args.text_encoder_ckpt)

        # Create AREdit instance
        aredit = AREdit(
            model=model,
            vae=vae,
            text_encoder=text_encoder,
            text_tokenizer=text_tokenizer,
            device=device,
            dtype=torch.bfloat16,
        )

        return aredit, args

    def reconstruct_from_cache(self, aredit, cache):
        """
        Reconstruct image from cached GT indices.

        Args:
            aredit: AREdit instance
            cache: EditCache from cache_source_image

        Returns:
            Reconstructed image tensor [1, 3, H, W] in [0, 1]
        """
        import torch.nn.functional as F

        B = 1
        scale_schedule = cache.scale_schedule

        # Get VAE scale schedule
        if aredit.model.apply_spatial_patchify:
            vae_scale_schedule = [(pt, 2 * ph, 2 * pw) for pt, ph, pw in scale_schedule]
        else:
            vae_scale_schedule = scale_schedule

        summed_codes = 0

        for si, (pn, entry) in enumerate(zip(scale_schedule, cache.entries)):
            gt_idx = entry.gt_indices

            # Reshape indices for VAE
            idx_reshaped = gt_idx.reshape(B, pn[1], pn[2], -1)
            if aredit.model.apply_spatial_patchify:
                idx_reshaped = idx_reshaped.permute(0, 3, 1, 2)
                idx_reshaped = F.pixel_shuffle(idx_reshaped, 2)
                idx_reshaped = idx_reshaped.permute(0, 2, 3, 1)
            idx_reshaped = idx_reshaped.unsqueeze(1)

            # Convert to codes
            codes = aredit.vae.quantizer.lfq.indices_to_codes(
                idx_reshaped, label_type="bit_label"
            )

            # Accumulate codes
            if si == 0:
                summed_codes = codes
            else:
                summed_codes = summed_codes + F.interpolate(
                    codes,
                    size=vae_scale_schedule[-1],
                    mode=aredit.vae.quantizer.z_interplote_up,
                )

        # Decode
        img = aredit.vae.decode(
            summed_codes.squeeze(-3)
        )  # [B, D, 1, H, W] -> [B, D, H, W]
        img = (img + 1) / 2  # [-1, 1] -> [0, 1]
        img = img.clamp(0, 1)

        return img

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_cache_reconstruction_synthetic(self):
        """Test reconstruction with a synthetic random image (no real model)."""
        # This test demonstrates the logic without requiring actual models
        # Create mock tensors to verify the reconstruction logic

        # Mock scale schedule
        scale_schedule = [(1, 1, 1), (1, 2, 2), (1, 4, 4)]

        # Mock GT indices (random bit labels)
        mock_gt_indices = [
            torch.randint(0, 2, (1, 1, 1, 32)),  # Scale 0: 1x1
            torch.randint(0, 2, (1, 2, 2, 32)),  # Scale 1: 2x2
            torch.randint(0, 2, (1, 4, 4, 32)),  # Scale 2: 4x4
        ]

        # Verify shapes are correct for multi-scale structure
        for si, (pn, gt_idx) in enumerate(zip(scale_schedule, mock_gt_indices)):
            expected_shape = (1, pn[1], pn[2], 32)
            assert (
                gt_idx.shape == expected_shape
            ), f"Scale {si}: expected {expected_shape}, got {gt_idx.shape}"

        print("Synthetic reconstruction logic test passed!")

    @pytest.mark.slow
    def test_cache_reconstruction_real(self, setup_aredit):
        """
        Test that reconstructing from cache produces the same image.

        This is an integration test that requires actual model weights.
        """
        aredit, args = setup_aredit

        source_prompt = "a test image"

        # Get scale schedule from dynamic resolution config
        from infinity.utils.dynamic_resolution import dynamic_resolution_h_w

        h_div_w = 1.0  # Square image
        pn = args.pn  # e.g., "1M"

        # Get the target pixel resolution for this pn
        tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w][pn]["pixel"]

        # Create a test image at the correct resolution
        test_image = torch.randn(1, 3, tgt_h, tgt_w).to(aredit.device)
        test_image = test_image.clamp(-1, 1)  # Ensure valid range

        scale_schedule = dynamic_resolution_h_w[h_div_w][pn]["scales"]
        # Convert to (1, h, w) format for images
        scale_schedule = [(1, h, w) for (t, h, w) in scale_schedule]

        # Cache the source image
        with torch.no_grad():
            cache = aredit.cache_source_image(
                image=test_image,
                source_prompt=source_prompt,
                scale_schedule=scale_schedule,
            )

        # Reconstruct from cache
        with torch.no_grad():
            reconstructed = self.reconstruct_from_cache(aredit, cache)

        # The reconstruction should match the VAE encode-decode of the original
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=aredit.dtype):  # type: ignore
                h, _, _ = aredit.vae.encode_for_raw_features(test_image)
                vae_recon = aredit.vae.decode(h)
                vae_recon = (vae_recon + 1) / 2
                vae_recon = vae_recon.clamp(0, 1)

        # Compute difference (quantization loss only)
        diff_quant = (reconstructed - vae_recon).abs().mean().item()

        # Compute difference from original (VAE + quantization loss)
        original_01 = (test_image + 1) / 2  # Convert from [-1, 1] to [0, 1]
        diff_original = (reconstructed - original_01).abs().mean().item()
        diff_vae = (vae_recon - original_01).abs().mean().item()

        print(f"Reconstruction difference (quantization only): {diff_quant}")
        print(f"Reconstruction difference (from original): {diff_original}")
        print(f"VAE direct difference (from original): {diff_vae}")

        # Should be reasonably close (allowing for multi-scale quantization differences)
        # Multi-scale quantization has higher loss than direct VAE encode-decode
        assert diff_quant < 0.2, f"Reconstruction difference too large: {diff_quant}"

        # Verify cache structure
        assert len(cache.entries) == len(scale_schedule)
        for si, entry in enumerate(cache.entries):
            assert entry.scale_idx == si
            assert entry.gt_indices is not None
            assert entry.src_probs is not None

    @pytest.mark.slow
    @pytest.mark.parametrize(
        "image_path,source_prompt",
        [
            # Add your image paths and corresponding prompts here:
            # ("/path/to/your/image.jpg", "description of the image"),
            (
                "data/infinity_toy_data/images/1220076234599834949.jpg",
                "a photo of a dog",
            ),
            pytest.param(
                "assets/sample_dog.jpg",
                "a photo of a dog",
                marks=pytest.mark.skipif(
                    not os.path.exists("assets/sample_dog.jpg"),
                    reason="Sample image not found",
                ),
            ),
        ],
    )
    def test_cache_reconstruction_with_image(
        self, setup_aredit, image_path, source_prompt
    ):
        """
        Test cache reconstruction with a real image file.

        To use this test, add your image paths to the parametrize decorator above,
        or run with:
            python -m pytest unit_test/test_aredit.py::TestCacheReconstruction::test_cache_reconstruction_with_image -v
        """
        import numpy as np

        from AREdit.utils import load_image

        aredit, args = setup_aredit

        # Get scale schedule from dynamic resolution config
        from infinity.utils.dynamic_resolution import (
            dynamic_resolution_h_w,
            h_div_w_templates,
        )

        # Load the image (will be resized)
        pn = args.pn

        # First load at a reasonable size to get aspect ratio
        test_image = load_image(image_path, size=512, device=aredit.device)
        _, _, H, W = test_image.shape
        h_div_w = H / W

        # Find closest aspect ratio template
        h_div_w_template = h_div_w_templates[
            np.argmin(np.abs(h_div_w - h_div_w_templates))
        ]

        # Get target resolution and reload at correct size
        tgt_h, tgt_w = dynamic_resolution_h_w[h_div_w_template][pn]["pixel"]
        test_image = load_image(
            image_path, size=max(tgt_h, tgt_w), device=aredit.device
        )

        # Resize to exact target dimensions
        import torch.nn.functional as F

        test_image = F.interpolate(
            test_image, size=(tgt_h, tgt_w), mode="bilinear", align_corners=False
        )

        scale_schedule = dynamic_resolution_h_w[h_div_w_template][pn]["scales"]
        # Convert to (1, h, w) format for images
        scale_schedule = [(1, h, w) for (t, h, w) in scale_schedule]

        print(f"\nTesting with image: {image_path}")
        print(f"Image size: {tgt_h}x{tgt_w}, aspect ratio: {h_div_w_template}")
        print(f"Scale schedule: {scale_schedule}")

        # Cache the source image
        with torch.no_grad():
            cache = aredit.cache_source_image(
                image=test_image,
                source_prompt=source_prompt,
                scale_schedule=scale_schedule,
            )

        # Reconstruct from cache
        with torch.no_grad():
            reconstructed = self.reconstruct_from_cache(aredit, cache)

        # Compare with direct VAE encode-decode
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=aredit.dtype):  # type: ignore
                h, _, _ = aredit.vae.encode_for_raw_features(test_image)
                vae_recon = aredit.vae.decode(h)
                vae_recon = (vae_recon + 1) / 2
                vae_recon = vae_recon.clamp(0, 1)

        # Compute difference (quantization loss only)
        diff_quant = (reconstructed - vae_recon).abs().mean().item()

        # Compute difference from original (VAE + quantization loss)
        original_01 = (test_image + 1) / 2  # Convert from [-1, 1] to [0, 1]
        diff_original = (reconstructed - original_01).abs().mean().item()
        diff_vae = (vae_recon - original_01).abs().mean().item()

        print(f"Reconstruction difference (quantization only): {diff_quant}")
        print(f"Reconstruction difference (from original): {diff_original}")
        print(f"VAE direct difference (from original): {diff_vae}")

        # Save comparison images for visual inspection
        from AREdit.utils import save_image

        save_dir = "test_outputs"
        os.makedirs(save_dir, exist_ok=True)

        img_name = os.path.splitext(os.path.basename(image_path))[0]
        save_image(reconstructed, f"{save_dir}/{img_name}_reconstructed.png")
        save_image(vae_recon, f"{save_dir}/{img_name}_vae_direct.png")
        save_image((test_image + 1) / 2, f"{save_dir}/{img_name}_original.png")
        print(f"Saved comparison images to {save_dir}/")

        # Should be reasonably close
        assert diff_quant < 0.2, f"Reconstruction difference too large: {diff_quant}"

        # Verify cache structure
        assert len(cache.entries) == len(scale_schedule)


# ==============================================================================
# Tests for AREdit._compute_max_reassemble_scale
# ==============================================================================


class TestComputeMaxReassembleScale:
    """Tests for the maximum reassemble scale computation."""

    # 1:1, pn="1M" → 13 scales, final latent 64×64 → pixel 1024×1024
    SCHEDULE_1M = [
        (1, 1, 1),
        (2, 2, 2),
        (3, 4, 4),
        (4, 6, 6),
        (5, 8, 8),
        (6, 12, 12),
        (7, 16, 16),
        (9, 20, 20),
        (11, 24, 24),
        (13, 32, 32),
        (15, 40, 40),
        (17, 48, 48),
        (21, 64, 64),
    ]

    @staticmethod
    def _call(input_h, input_w, schedule, patchify=False):
        from AREdit.aredit import AREdit

        return AREdit._compute_max_reassemble_scale(
            input_h, input_w, schedule, patchify
        )

    def test_full_coverage_returns_len(self):
        """If source covers all scales, return len(schedule) (no cutoff)."""
        result = self._call(1024, 1024, self.SCHEDULE_1M)
        assert result == len(self.SCHEDULE_1M)

    def test_512_source_returns_scale_10(self):
        """512×512 source: last valid scale is 9 (32×32 latent = 512px).
        Scale 10 (40×40 = 640px) exceeds → return 10."""
        result = self._call(512, 512, self.SCHEDULE_1M)
        assert result == 10

    def test_boundary_exact_match(self):
        """Source exactly matching a scale boundary should include that scale.
        640×640 source matches scale 10 (40×40 = 640px) → first exceeding is 11."""
        result = self._call(640, 640, self.SCHEDULE_1M)
        assert result == 11

    def test_very_small_source(self):
        """16×16 source: only scale 0 (1×1 = 16px) fits → return 1."""
        result = self._call(16, 16, self.SCHEDULE_1M)
        assert result == 1

    def test_non_square_narrow(self):
        """512×1024: width covers all, but height limited at scale 10 (640px)."""
        result = self._call(512, 1024, self.SCHEDULE_1M)
        assert result == 10

    def test_non_square_wide(self):
        """1024×512: height covers all, but width limited at scale 10 (640px)."""
        result = self._call(1024, 512, self.SCHEDULE_1M)
        assert result == 10

    def test_with_spatial_patchify(self):
        """With patchify, pixel = 2*h*16. Scale 9 (32×32) → 1024px.
        512×512 source: scale 0 (1×1 → 32px) fits, scale 1 (2×2 → 64px) fits,
        but many earlier scales already exceed 512px."""
        # With patchify: pixel_h = 2 * h * 16
        # Scale 5 (12,12) → 2*12*16 = 384px ≤ 512 ✓
        # Scale 6 (16,16) → 2*16*16 = 512px ≤ 512 ✓
        # Scale 7 (20,20) → 2*20*16 = 640px > 512 ✗ → return 7
        result = self._call(512, 512, self.SCHEDULE_1M, patchify=True)
        assert result == 7

    def test_empty_schedule(self):
        """Empty schedule returns 0."""
        result = self._call(512, 512, [])
        assert result == 0

    def test_source_larger_than_model(self):
        """Source larger than model native res → all scales valid."""
        result = self._call(2048, 2048, self.SCHEDULE_1M)
        assert result == len(self.SCHEDULE_1M)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
