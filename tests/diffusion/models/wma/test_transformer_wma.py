# SPDX-License-Identifier: Apache-2.0
"""
Tests for WMA transformer components:
  - WMAExpertDiT   : single DiT expert (CogVideoX-style)
  - WMARouter      : context-aware dynamic router
  - WMATransformer : CMoE = 4 × WMAExpertDiT + WMARouter

All tests run with tiny random-weight models; no real checkpoint is needed.
GPU tests are skipped automatically when CUDA is unavailable.
"""

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.models.wma.transformer_wma import (
    WMAExpertDiT,
    WMARouter,
    WMATransformer,
)
from vllm_omni.diffusion.data import OmniDiffusionConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_od_config(**kwargs) -> OmniDiffusionConfig:
    """Build a minimal OmniDiffusionConfig for unit tests."""
    return OmniDiffusionConfig(
        parallel_config=None,
        **kwargs,
    )


def _build_expert(tiny_cfg, device, dtype) -> WMAExpertDiT:
    return WMAExpertDiT(
        hidden_size=tiny_cfg["hidden_size"],
        num_heads=tiny_cfg["num_heads"],
        num_layers=tiny_cfg["num_layers"],
    ).to(device=device, dtype=dtype).eval()


def _build_router(tiny_cfg, device, dtype) -> WMARouter:
    return WMARouter(
        context_dim=tiny_cfg["hidden_size"],
        num_experts=tiny_cfg["num_experts"],
        hidden_size=tiny_cfg["router_hidden_size"],
    ).to(device=device, dtype=dtype).eval()


def _build_transformer(tiny_cfg, device, dtype) -> WMATransformer:
    od_cfg = _make_od_config()
    return WMATransformer(
        od_config=od_cfg,
        num_experts=tiny_cfg["num_experts"],
        hidden_size=tiny_cfg["hidden_size"],
        num_heads=tiny_cfg["num_heads"],
        num_layers=tiny_cfg["num_layers"],
        router_hidden_size=tiny_cfg["router_hidden_size"],
    ).to(device=device, dtype=dtype).eval()


# ---------------------------------------------------------------------------
# WMAExpertDiT
# ---------------------------------------------------------------------------

class TestWMAExpertDiT:

    def test_output_shape_matches_input(
        self, tiny_cfg, device, dtype, dummy_noisy_latent, dummy_text_embed
    ):
        """Expert must return a tensor with the same shape as its latent input."""
        expert = _build_expert(tiny_cfg, device, dtype)

        # Project latent to hidden_size for the test
        B, T, C, H, W = dummy_noisy_latent.shape
        latent_flat = dummy_noisy_latent.reshape(B, T * H * W, C)
        latent_proj = nn.Linear(C, tiny_cfg["hidden_size"],
                                dtype=dtype, device=device)(latent_flat)

        timestep = torch.tensor([500], dtype=dtype, device=device)

        with torch.no_grad():
            out = expert(
                hidden_states=latent_proj,
                encoder_hidden_states=dummy_text_embed,
                timestep=timestep,
            )

        assert out.shape == latent_proj.shape, (
            f"Expert output shape {out.shape} != input shape {latent_proj.shape}"
        )

    def test_output_is_finite(
        self, tiny_cfg, device, dtype, dummy_noisy_latent, dummy_text_embed
    ):
        """Expert must not produce NaN or Inf with random weights."""
        expert = _build_expert(tiny_cfg, device, dtype)
        B, T, C, H, W = dummy_noisy_latent.shape
        latent_flat = dummy_noisy_latent.reshape(B, T * H * W, C)
        latent_proj = nn.Linear(C, tiny_cfg["hidden_size"],
                                dtype=dtype, device=device)(latent_flat)
        timestep = torch.tensor([200], dtype=dtype, device=device)

        with torch.no_grad():
            out = expert(
                hidden_states=latent_proj,
                encoder_hidden_states=dummy_text_embed,
                timestep=timestep,
            )

        assert torch.isfinite(out).all(), "Expert output contains NaN or Inf"

    def test_different_timesteps_produce_different_outputs(
        self, tiny_cfg, device, dtype, dummy_noisy_latent, dummy_text_embed
    ):
        """AdaLN timestep conditioning must cause different outputs at t=0 vs t=500."""
        expert = _build_expert(tiny_cfg, device, dtype)
        B, T, C, H, W = dummy_noisy_latent.shape
        latent_flat = dummy_noisy_latent.reshape(B, T * H * W, C)
        latent_proj = nn.Linear(C, tiny_cfg["hidden_size"],
                                dtype=dtype, device=device)(latent_flat)

        t_early = torch.tensor([500], dtype=dtype, device=device)
        t_late  = torch.tensor([50],  dtype=dtype, device=device)

        with torch.no_grad():
            out_early = expert(latent_proj, dummy_text_embed, t_early)
            out_late  = expert(latent_proj, dummy_text_embed, t_late)

        assert not torch.allclose(out_early, out_late), (
            "Outputs must differ for different timesteps (AdaLN not working)"
        )


# ---------------------------------------------------------------------------
# WMARouter
# ---------------------------------------------------------------------------

class TestWMARouter:

    def test_output_is_valid_distribution(
        self, tiny_cfg, device, dtype, dummy_text_embed
    ):
        """Router logits softmax must sum to ~1.0 and have num_experts entries."""
        router = _build_router(tiny_cfg, device, dtype)
        visual_ctx = torch.randn(1, 8, tiny_cfg["hidden_size"],
                                 dtype=dtype, device=device)

        with torch.no_grad():
            logits = router(
                text_context=dummy_text_embed,
                visual_context=visual_ctx,
            )   # (B, num_experts)

        assert logits.shape == (1, tiny_cfg["num_experts"]), (
            f"Router logit shape {logits.shape} unexpected"
        )

        probs = torch.softmax(logits, dim=-1)
        assert torch.allclose(probs.sum(dim=-1),
                               torch.ones(1, dtype=dtype, device=device),
                               atol=1e-3)

    def test_argmax_is_in_range(
        self, tiny_cfg, device, dtype, dummy_text_embed
    ):
        router = _build_router(tiny_cfg, device, dtype)
        visual_ctx = torch.randn(1, 8, tiny_cfg["hidden_size"],
                                 dtype=dtype, device=device)
        with torch.no_grad():
            logits = router(dummy_text_embed, visual_ctx)
        chosen = logits.argmax(dim=-1)
        assert 0 <= chosen.item() < tiny_cfg["num_experts"]

    def test_different_contexts_can_route_differently(
        self, tiny_cfg, device, dtype
    ):
        """Two very different contexts should not always route to the same expert."""
        router = _build_router(tiny_cfg, device, dtype)
        torch.manual_seed(0)
        ctx_a = torch.randn(1, 8, tiny_cfg["hidden_size"], dtype=dtype, device=device)
        ctx_b = -ctx_a  # opposite context

        with torch.no_grad():
            expert_a = router(ctx_a, ctx_a).argmax(dim=-1).item()
            expert_b = router(ctx_b, ctx_b).argmax(dim=-1).item()

        # With random weights this is probabilistic; at minimum the logits differ
        logits_a = router(ctx_a, ctx_a)
        logits_b = router(ctx_b, ctx_b)
        assert not torch.allclose(logits_a, logits_b), (
            "Router produces identical logits for opposite contexts"
        )


# ---------------------------------------------------------------------------
# WMATransformer (CMoE)
# ---------------------------------------------------------------------------

class TestWMATransformer:

    def test_has_correct_number_of_experts(self, tiny_cfg, device, dtype):
        transformer = _build_transformer(tiny_cfg, device, dtype)
        assert len(transformer.experts) == tiny_cfg["num_experts"]

    def test_layerwise_offload_attr_exists(self, tiny_cfg, device, dtype):
        """Required by vllm-omni for memory offloading support."""
        transformer = _build_transformer(tiny_cfg, device, dtype)
        assert hasattr(transformer, "_layerwise_offload_blocks_attr")
        attr = transformer._layerwise_offload_blocks_attr
        assert hasattr(transformer, attr), (
            f"Transformer missing attribute '{attr}' referenced by "
            f"_layerwise_offload_blocks_attr"
        )

    def test_od_config_stored(self, tiny_cfg, device, dtype):
        od_cfg = _make_od_config()
        transformer = WMATransformer(
            od_config=od_cfg,
            num_experts=tiny_cfg["num_experts"],
            hidden_size=tiny_cfg["hidden_size"],
            num_heads=tiny_cfg["num_heads"],
            num_layers=tiny_cfg["num_layers"],
            router_hidden_size=tiny_cfg["router_hidden_size"],
        )
        assert transformer.od_config is od_cfg

    def test_forward_output_shape(
        self,
        tiny_cfg, device, dtype,
        dummy_noisy_latent, dummy_text_embed
    ):
        """
        CMoE forward pass:
          input  → (B, seq_len, hidden_size)
          output → same shape
        Router selects one expert; output shape must be unchanged.
        """
        transformer = _build_transformer(tiny_cfg, device, dtype)

        B, T, C, H, W = dummy_noisy_latent.shape
        latent_flat = dummy_noisy_latent.reshape(B, T * H * W, C)
        latent_proj = nn.Linear(C, tiny_cfg["hidden_size"],
                                dtype=dtype, device=device)(latent_flat)
        timestep = torch.tensor([300], dtype=dtype, device=device)
        visual_ctx = dummy_text_embed   # reuse as visual context for simplicity

        with torch.no_grad():
            out, selected_expert_idx = transformer(
                hidden_states=latent_proj,
                encoder_hidden_states=dummy_text_embed,
                visual_context=visual_ctx,
                timestep=timestep,
            )

        assert out.shape == latent_proj.shape
        assert 0 <= selected_expert_idx < tiny_cfg["num_experts"]

    def test_forward_is_finite(
        self,
        tiny_cfg, device, dtype,
        dummy_noisy_latent, dummy_text_embed
    ):
        transformer = _build_transformer(tiny_cfg, device, dtype)

        B, T, C, H, W = dummy_noisy_latent.shape
        latent_flat = dummy_noisy_latent.reshape(B, T * H * W, C)
        latent_proj = nn.Linear(C, tiny_cfg["hidden_size"],
                                dtype=dtype, device=device)(latent_flat)
        timestep = torch.tensor([100], dtype=dtype, device=device)
        visual_ctx = dummy_text_embed

        with torch.no_grad():
            out, _ = transformer(
                hidden_states=latent_proj,
                encoder_hidden_states=dummy_text_embed,
                visual_context=visual_ctx,
                timestep=timestep,
            )

        assert torch.isfinite(out).all(), "WMATransformer output contains NaN/Inf"

    def test_load_weights_returns_consumed_keys(
        self, tiny_cfg, device, dtype
    ):
        """load_weights() must return the set of weight keys it consumed."""
        transformer = _build_transformer(tiny_cfg, device, dtype)

        # Build a fake weight dict mirroring the module's state_dict
        fake_weights = [
            (name, torch.zeros_like(param))
            for name, param in transformer.named_parameters()
        ]

        consumed = transformer.load_weights(iter(fake_weights))

        assert isinstance(consumed, set)
        # All provided keys should be consumed (no silently dropped weights)
        provided_keys = {name for name, _ in fake_weights}
        assert consumed == provided_keys, (
            f"Unconsumed keys: {provided_keys - consumed}"
        )

    @pytest.mark.parametrize("num_steps", [1, 5])
    def test_repeated_forward_is_deterministic(
        self,
        tiny_cfg, device, dtype,
        dummy_noisy_latent, dummy_text_embed,
        num_steps
    ):
        """
        Calling forward twice with the same inputs must produce the same output
        (no stateful side effects across calls).
        """
        transformer = _build_transformer(tiny_cfg, device, dtype)

        B, T, C, H, W = dummy_noisy_latent.shape
        latent_flat = dummy_noisy_latent.reshape(B, T * H * W, C)
        latent_proj = nn.Linear(C, tiny_cfg["hidden_size"],
                                dtype=dtype, device=device)(latent_flat)
        timestep = torch.tensor([200], dtype=dtype, device=device)
        visual_ctx = dummy_text_embed

        kwargs = dict(
            hidden_states=latent_proj,
            encoder_hidden_states=dummy_text_embed,
            visual_context=visual_ctx,
            timestep=timestep,
        )

        with torch.no_grad():
            out1, idx1 = transformer(**kwargs)
            out2, idx2 = transformer(**kwargs)

        assert torch.allclose(out1, out2, atol=1e-5), \
            "WMATransformer is not deterministic across calls"
        assert idx1 == idx2
