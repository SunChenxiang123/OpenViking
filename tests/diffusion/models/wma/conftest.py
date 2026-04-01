# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for WMA model tests."""

import pytest
import torch


# ---------------------------------------------------------------------------
# Hardware / skip guards
# ---------------------------------------------------------------------------

def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "gpu: mark test as requiring a CUDA GPU",
    )
    config.addinivalue_line(
        "markers",
        "gpu_mem_high: mark test as requiring high GPU memory (>=24GB)",
    )


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _gpu_mem_gb() -> float:
    if not _cuda_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)


# ---------------------------------------------------------------------------
# Tiny model dimensions (random weights, no real checkpoint needed)
# ---------------------------------------------------------------------------

# Scale everything down to make tests fast on CI / CPU
TINY = dict(
    num_experts=4,
    hidden_size=64,
    num_heads=4,
    num_layers=2,
    router_hidden_size=32,
    vae_latent_channels=4,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def device() -> str:
    return "cuda" if _cuda_available() else "cpu"


@pytest.fixture(scope="session")
def dtype() -> torch.dtype:
    return torch.float16 if _cuda_available() else torch.float32


@pytest.fixture(scope="module")
def tiny_cfg():
    """Return a minimal config dict consumed by WMA components."""
    return TINY.copy()


@pytest.fixture(scope="module")
def dummy_visual_frame(device, dtype):
    """Single 8×8 RGB frame as a stand-in observation."""
    # (B, C, H, W)
    return torch.randn(1, 3, 8, 8, dtype=dtype, device=device)


@pytest.fixture(scope="module")
def dummy_proprio(device, dtype):
    """Minimal proprioceptive state vector (7-DoF joint angles)."""
    return torch.randn(1, 7, dtype=dtype, device=device)


@pytest.fixture(scope="module")
def dummy_text_embed(device, dtype, tiny_cfg):
    """Fake text embedding (seq_len=8, hidden_size)."""
    return torch.randn(1, 8, tiny_cfg["hidden_size"], dtype=dtype, device=device)


@pytest.fixture(scope="module")
def dummy_noisy_latent(device, dtype, tiny_cfg):
    """
    Fake noisy latent for a single chunk.
    Shape: (B, T_chunk, C, H_lat, W_lat)
    """
    return torch.randn(1, 4, tiny_cfg["vae_latent_channels"], 4, 4,
                       dtype=dtype, device=device)
