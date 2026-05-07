"""
tests/test_roundtrip.py

Tests for the hedeconv C/CUDA library via its Python wrapper.

Run with:
    pytest tests/  -v

Requires:
    - libhedeconv.so built and on path (or HEDECONV_LIB set)
    - numpy, pytest
"""

import pathlib
import sys

import numpy as np
import pytest

# Add python package to path if running from repo root
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "python"))

from hedeconv import HEDeconv

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synthetic_he_patch():
    """Synthetic 64x64 H&E-like patch: haematoxylin (blue) and eosin (pink)."""
    rng = np.random.default_rng(42)
    img = np.ones((64, 64, 3), dtype=np.uint8) * 230  # white background
    # Add some blue nuclei
    img[10:30, 10:30, 0] = 100  # R low
    img[10:30, 10:30, 1] = 100  # G low
    img[10:30, 10:30, 2] = 200  # B high  -> blueish
    # Add some pink cytoplasm
    img[35:55, 35:55, 0] = 210  # R high
    img[35:55, 35:55, 1] = 130  # G medium
    img[35:55, 35:55, 2] = 150  # B medium -> pinkish
    # Add slight noise
    img = np.clip(img.astype(np.int32) + rng.integers(-5, 5, img.shape), 0, 255).astype(np.uint8)
    return img


@pytest.fixture
def deconv() -> HEDeconv:
    return HEDeconv(use_gpu=False)  # always CPU for deterministic tests


# ---------------------------------------------------------------------------
# Basic smoke tests
# ---------------------------------------------------------------------------


class TestSmoke:
    def test_output_shapes(self, deconv, synthetic_he_patch):
        H, W = synthetic_he_patch.shape[:2]
        result = deconv(synthetic_he_patch)
        assert result.stainc.shape == (H, W, 3)
        assert result.stain_image.shape == (H, W, 3)
        assert result.haematoxylin.shape == (H, W)
        assert result.eosin_dab.shape == (H, W)

    def test_output_dtypes(self, deconv, synthetic_he_patch):
        result = deconv(synthetic_he_patch)
        assert result.stainc.dtype == np.float32
        assert result.stain_image.dtype == np.float32
        assert result.haematoxylin.dtype == np.uint8
        assert result.eosin_dab.dtype == np.uint8

    def test_stain_image_range(self, deconv, synthetic_he_patch):
        result = deconv(synthetic_he_patch)
        assert result.stain_image.min() >= 0
        assert result.stain_image.max() <= 255

    def test_inverted_haematoxylin(self, deconv, synthetic_he_patch):
        result = deconv(synthetic_he_patch)
        hem = result.haematoxylin
        hem_inv = result.invert(result.haematoxylin)
        np.testing.assert_array_equal(hem_inv, 255 - hem)


# ---------------------------------------------------------------------------
# White estimation
# ---------------------------------------------------------------------------


class TestWhiteEstimation:
    def test_white_near_255_for_bright_image(self, deconv):
        img = np.ones((64, 64, 3), dtype=np.uint8) * 240
        white = deconv.estimate_white(img)
        assert white.shape == (3,)
        assert white.dtype == np.float32
        assert np.all(white >= 230)

    def test_custom_white_accepted(self, deconv, synthetic_he_patch):
        white = np.array([240.0, 240.0, 240.0], dtype=np.float32)
        result = deconv(synthetic_he_patch, white=white)
        assert result.stainc.shape == (*synthetic_he_patch.shape[:2], 3)


# ---------------------------------------------------------------------------
# Numerical plausibility
# ---------------------------------------------------------------------------


class TestNumerical:
    def test_hematoxylin_higher_in_blue_region(self, deconv, synthetic_he_patch):
        """Pixels marked as blue should have higher haematoxylin concentration."""
        result = deconv(synthetic_he_patch)
        hem = result.stainc[..., 0]  # raw H concentration

        blue_region = hem[10:30, 10:30].mean()
        pink_region = hem[35:55, 35:55].mean()
        # The blue region should have more haematoxylin
        assert blue_region > pink_region, f"Expected blue region H={blue_region:.3f} > pink region H={pink_region:.3f}"

    def test_eosin_higher_in_pink_region(self, deconv, synthetic_he_patch):
        result = deconv(synthetic_he_patch)
        eos = result.stainc[..., 1]

        pink_region = eos[35:55, 35:55].mean()
        blue_region = eos[10:30, 10:30].mean()
        assert pink_region > blue_region, f"Expected pink region E={pink_region:.3f} > blue region E={blue_region:.3f}"

    def test_deterministic(self, deconv, synthetic_he_patch):
        r1 = deconv(synthetic_he_patch)
        r2 = deconv(synthetic_he_patch)
        np.testing.assert_array_equal(r1.haematoxylin, r2.haematoxylin)
        np.testing.assert_array_equal(r1.eosin_dab, r2.eosin_dab)


# ---------------------------------------------------------------------------
# Input format flexibility
# ---------------------------------------------------------------------------


class TestInputFormats:
    def test_float32_0_1_input(self, deconv, synthetic_he_patch):
        img_f = synthetic_he_patch.astype(np.float32) / 255.0
        result = deconv(img_f)
        assert result.haematoxylin.shape == synthetic_he_patch.shape[:2]

    def test_float32_0_255_input(self, deconv, synthetic_he_patch):
        img_f = synthetic_he_patch.astype(np.float32)
        result = deconv(img_f)
        assert result.haematoxylin.shape == synthetic_he_patch.shape[:2]

    def test_non_contiguous_input(self, deconv):
        """Non-contiguous arrays (e.g. sliced from a larger image) are handled."""
        big = np.random.randint(100, 230, (256, 256, 3), dtype=np.uint8)
        patch = big[::2, ::2, :]  # non-contiguous
        result = deconv(patch)
        assert result.haematoxylin.shape == patch.shape[:2]

    def test_bad_shape_raises(self, deconv):
        with pytest.raises((ValueError, Exception)):
            deconv(np.zeros((64, 64), dtype=np.uint8))  # 2D grayscale -> should fail


# ---------------------------------------------------------------------------
# CUDA availability guard
# ---------------------------------------------------------------------------


class TestCUDA:
    def test_gpu_flag_false_runs_cpu(self, synthetic_he_patch):
        d = HEDeconv(use_gpu=False)
        result = d(synthetic_he_patch)
        assert result.haematoxylin is not None

    @pytest.mark.skipif(not HEDeconv(use_gpu=False).cuda_available, reason="No CUDA device present")
    def test_gpu_matches_cpu(self, synthetic_he_patch):
        white = np.array([240.0, 240.0, 240.0], dtype=np.float32)
        cpu_result = HEDeconv(use_gpu=False)(synthetic_he_patch, white=white)
        gpu_result = HEDeconv(use_gpu=True)(synthetic_he_patch, white=white)

        # The stain matrix is estimated independently by each path via PCA.
        # Eigenvectors are unique only up to sign: two runs can return v or -v
        # for any column, producing stainc values that are negatives of each
        # other for that channel.
        np.testing.assert_allclose(
            np.abs(cpu_result.stainc),
            np.abs(gpu_result.stainc),
            rtol=1e-4,
            atol=1e-4,
        )


# ---------------------------------------------------------------------------
# Performance smoke test (optional, not part of CI)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_large_tile_cpu():
    """4096x4096 patch should complete in reasonable time on CPU."""
    import time

    img = np.random.randint(100, 230, (4096, 4096, 3), dtype=np.uint8)
    d = HEDeconv(use_gpu=False)
    t0 = time.perf_counter()
    result = d(img)
    dt = time.perf_counter() - t0
    print(f"\n4096x4096 CPU deconvolution: {dt:.2f}s")
    assert result.haematoxylin.shape == (4096, 4096)
