# SPDX-License-Identifier: Apache-2.0
"""
Smoke tests for WMAPipeline — the top-level vllm-omni diffusion pipeline.

Tests use random (tiny) weights and dummy inputs so they can run without
a real model checkpoint.  No GPU is strictly required; CUDA tests are
marked @pytest.mark.gpu and skipped automatically when unavailable.

Coverage:
  1. Pipeline instantiation and interface compliance
  2. forward() input/output contract (OmniDiffusionRequest → DiffusionOutput)
  3. load_weights() weight remapping from CogVideoX-style keys
  4. Multi-modal input handling (language + visual frame + proprioception)
  5. Variable denoising steps (1 step fast-path, N-step full path)
  6. Output tensor validity (shape, dtype, value range)
"""

import pytest
import torch
import numpy as np
from unittest.mock import MagicMock, patch

from vllm_omni.diffusion.models.wma.pipeline_wma import WMAPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sampling_params(
    num_inference_steps: int = 2,
    height: int = 32,
    width: int = 32,
    num_frames: int = 4,
    guidance_scale: float = 7.5,
) -> OmniDiffusionSamplingParams:
    return OmniDiffusionSamplingParams(
        num_inference_steps=num_inference_steps,
        height=height,
        width=width,
        num_frames=num_frames,
        guidance_scale=guidance_scale,
    )


def _make_request(
    prompt: str = "pick up the red cube",
    *,
    obs_frame: torch.Tensor | None = None,
    proprio: torch.Tensor | None = None,
    actions: torch.Tensor | None = None,
    sampling_params: OmniDiffusionSamplingParams | None = None,
    request_id: str = "test-0",
) -> OmniDiffusionRequest:
    """Build a minimal OmniDiffusionRequest for WMA."""
    mm_data: dict = {}
    if obs_frame is not None:
        mm_data["image"] = obs_frame
    if proprio is not None:
        mm_data["proprio"] = proprio
    if actions is not None:
        mm_data["actions"] = actions

    return OmniDiffusionRequest(
        request_id=request_id,
        prompts=[prompt],
        sampling_params=sampling_params or _make_sampling_params(),
        multi_modal_data=mm_data or None,
    )


def _build_tiny_pipeline(device, dtype, tiny_cfg) -> WMAPipeline:
    od_cfg = OmniDiffusionConfig(parallel_config=None)
    pipeline = WMAPipeline(
        od_config=od_cfg,
        num_experts=tiny_cfg["num_experts"],
        hidden_size=tiny_cfg["hidden_size"],
        num_heads=tiny_cfg["num_heads"],
        num_layers=tiny_cfg["num_layers"],
        router_hidden_size=tiny_cfg["router_hidden_size"],
        vae_latent_channels=tiny_cfg["vae_latent_channels"],
        # Use a stub VAE and text-encoder so tests don't need real checkpoints
        use_stub_components=True,
    )
    return pipeline.to(device=device, dtype=dtype).eval()


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pipeline(device, dtype, tiny_cfg):
    return _build_tiny_pipeline(device, dtype, tiny_cfg)


@pytest.fixture
def base_request(device, dtype, tiny_cfg):
    obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
    proprio = torch.randn(1, 7, dtype=dtype, device=device)
    actions = torch.zeros(4, 8, dtype=dtype, device=device)   # 4 frames, 8-dim
    return _make_request(
        obs_frame=obs,
        proprio=proprio,
        actions=actions,
    )


# ---------------------------------------------------------------------------
# 1. Interface compliance
# ---------------------------------------------------------------------------

class TestPipelineInterface:

    def test_is_nn_module(self, pipeline):
        assert isinstance(pipeline, torch.nn.Module)

    def test_has_forward(self, pipeline):
        assert callable(getattr(pipeline, "forward", None))

    def test_has_load_weights(self, pipeline):
        assert callable(getattr(pipeline, "load_weights", None))

    def test_has_layerwise_offload_attr(self, pipeline):
        """Required by vllm-omni for large video model offloading."""
        attr = getattr(pipeline, "_layerwise_offload_blocks_attr", None)
        assert attr is not None, (
            "WMAPipeline must define _layerwise_offload_blocks_attr"
        )
        assert hasattr(pipeline, attr)

    def test_submodule_exists(self, pipeline):
        """Pipeline must expose transformer (CMoE) and VAE as submodules."""
        assert hasattr(pipeline, "transformer")
        assert hasattr(pipeline, "vae")


# ---------------------------------------------------------------------------
# 2. forward() contract
# ---------------------------------------------------------------------------

class TestForwardContract:

    def test_returns_diffusion_output(self, pipeline, base_request):
        with torch.no_grad():
            output = pipeline.forward(base_request)
        assert isinstance(output, DiffusionOutput)

    def test_output_contains_frames(self, pipeline, base_request):
        with torch.no_grad():
            output = pipeline.forward(base_request)
        # DiffusionOutput.output should be a Tensor or list of Tensors
        assert output.output is not None
        frames = output.output
        if isinstance(frames, torch.Tensor):
            assert frames.ndim >= 4, "Expected (B, T, H, W) or (B, C, T, H, W)"
        elif isinstance(frames, list):
            assert len(frames) > 0

    def test_output_frame_count_matches_request(self, pipeline, device, dtype, tiny_cfg):
        num_frames = 4
        sp = _make_sampling_params(num_frames=num_frames, num_inference_steps=1)
        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
        req = _make_request(obs_frame=obs, sampling_params=sp)

        with torch.no_grad():
            output = pipeline.forward(req)

        frames = output.output
        if isinstance(frames, torch.Tensor):
            # Expect T dimension = num_frames
            t_dim = frames.shape[1] if frames.ndim == 5 else frames.shape[0]
            assert t_dim == num_frames, (
                f"Expected {num_frames} frames, got {t_dim}"
            )

    def test_output_spatial_dims_match_request(self, pipeline, device, dtype, tiny_cfg):
        sp = _make_sampling_params(height=16, width=16, num_inference_steps=1)
        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
        req = _make_request(obs_frame=obs, sampling_params=sp)

        with torch.no_grad():
            output = pipeline.forward(req)

        frames = output.output
        if isinstance(frames, torch.Tensor) and frames.ndim >= 4:
            H, W = frames.shape[-2], frames.shape[-1]
            assert H == 16 and W == 16, f"Expected 16×16, got {H}×{W}"

    def test_pixel_values_in_valid_range(self, pipeline, device, dtype, tiny_cfg):
        """Decoded frames should be in [-1, 1] or [0, 1] after VAE decode."""
        sp = _make_sampling_params(num_inference_steps=1)
        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
        req = _make_request(obs_frame=obs, sampling_params=sp)

        with torch.no_grad():
            output = pipeline.forward(req)

        if isinstance(output.output, torch.Tensor):
            frames = output.output.float()
            assert frames.min() >= -1.01 and frames.max() <= 1.01, (
                f"Pixel range out of [-1,1]: [{frames.min():.3f}, {frames.max():.3f}]"
            )

    def test_output_is_finite(self, pipeline, base_request):
        with torch.no_grad():
            output = pipeline.forward(base_request)
        if isinstance(output.output, torch.Tensor):
            assert torch.isfinite(output.output).all(), \
                "Pipeline output contains NaN or Inf"

    @pytest.mark.parametrize("num_steps", [1, 3])
    def test_different_step_counts(self, pipeline, device, dtype, tiny_cfg, num_steps):
        """Pipeline must succeed for any positive number of denoising steps."""
        sp = _make_sampling_params(num_inference_steps=num_steps)
        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
        req = _make_request(obs_frame=obs, sampling_params=sp,
                            request_id=f"steps-{num_steps}")
        with torch.no_grad():
            output = pipeline.forward(req)
        assert isinstance(output, DiffusionOutput)


# ---------------------------------------------------------------------------
# 3. Multi-modal input handling
# ---------------------------------------------------------------------------

class TestMultiModalInputs:

    def test_text_only_does_not_crash(self, pipeline):
        """Pipeline must handle missing visual/proprio inputs gracefully."""
        req = _make_request(prompt="move forward")
        with torch.no_grad():
            output = pipeline.forward(req)
        assert isinstance(output, DiffusionOutput)

    def test_obs_and_proprio_consumed(self, pipeline, base_request):
        """
        When obs_frame and proprio are provided they must influence the output.
        We check by comparing outputs with/without these inputs.
        """
        req_no_mm = _make_request(prompt="pick up the cube",
                                  request_id="no-mm")
        with torch.no_grad():
            out_with = pipeline.forward(base_request)
            out_without = pipeline.forward(req_no_mm)

        if (isinstance(out_with.output, torch.Tensor)
                and isinstance(out_without.output, torch.Tensor)):
            assert not torch.allclose(out_with.output, out_without.output,
                                      atol=1e-4), (
                "Multi-modal inputs have no effect on pipeline output"
            )

    def test_empty_prompt_does_not_crash(self, pipeline, device, dtype):
        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
        req = _make_request(prompt="", obs_frame=obs, request_id="empty-prompt")
        with torch.no_grad():
            output = pipeline.forward(req)
        assert isinstance(output, DiffusionOutput)


# ---------------------------------------------------------------------------
# 4. load_weights()
# ---------------------------------------------------------------------------

class TestLoadWeights:

    def test_returns_set(self, pipeline):
        weights = list(pipeline.named_parameters())
        fake = [(name, torch.zeros_like(p)) for name, p in weights]
        result = pipeline.load_weights(iter(fake))
        assert isinstance(result, set)

    def test_consumes_all_provided_keys(self, pipeline):
        weights = list(pipeline.named_parameters())
        fake = [(name, torch.zeros_like(p)) for name, p in weights]
        consumed = pipeline.load_weights(iter(fake))
        provided = {name for name, _ in fake}
        unclaimed = provided - consumed
        assert not unclaimed, f"load_weights() silently dropped keys: {unclaimed}"

    def test_cogvideox_key_remapping(self, pipeline, tiny_cfg, device, dtype):
        """
        CogVideoX checkpoints use 'transformer_blocks.N.xxx' naming.
        WMA experts use 'experts.E.layers.N.xxx'.
        load_weights() must silently remap and not crash on CogVideoX-style keys.
        """
        # Simulate a CogVideoX-style flat checkpoint for expert 0
        fake_cogvx_weights = []
        for name, param in pipeline.transformer.experts[0].named_parameters():
            cogvx_name = f"transformer_blocks.{name}"
            fake_cogvx_weights.append(
                (cogvx_name, torch.zeros_like(param))
            )

        # Should not raise; unmappable keys returned as unconsumed (not an error)
        try:
            pipeline.load_weights(iter(fake_cogvx_weights))
        except Exception as e:
            pytest.fail(f"load_weights() raised on CogVideoX-style keys: {e}")


# ---------------------------------------------------------------------------
# 5. Chunked generation integrity
# ---------------------------------------------------------------------------

class TestChunkedGeneration:

    def test_multi_chunk_sequence_completes(self, pipeline, device, dtype):
        """
        A longer action sequence (>1 chunk) must complete without error
        and return the correct total number of frames.
        """
        num_frames = 8
        actions = torch.zeros(num_frames, 8, dtype=dtype, device=device)
        # Inject a gripper flip at frame 4 to force chunk boundary
        actions[4, 6] = 1.0
        # High motion at frame 6 to force a FINE chunk
        actions[6, :6] = 1.0

        sp = _make_sampling_params(
            num_frames=num_frames,
            num_inference_steps=1,
        )
        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)
        req = _make_request(
            obs_frame=obs,
            actions=actions,
            sampling_params=sp,
            request_id="multi-chunk",
        )

        with torch.no_grad():
            output = pipeline.forward(req)

        assert isinstance(output, DiffusionOutput)
        if isinstance(output.output, torch.Tensor) and output.output.ndim >= 4:
            t_dim = (output.output.shape[1]
                     if output.output.ndim == 5
                     else output.output.shape[0])
            assert t_dim == num_frames

    def test_single_chunk_and_multi_chunk_same_shape(
        self, pipeline, device, dtype
    ):
        """
        Whether the sequence fits in one chunk or several, output shape must
        depend only on the requested num_frames, not the chunking strategy.
        """
        num_frames = 4
        sp = _make_sampling_params(num_frames=num_frames, num_inference_steps=1)

        # No-op actions → single coarse chunk
        actions_single = torch.zeros(num_frames, 8, dtype=dtype, device=device)
        # Alternating high motion → many fine chunks
        actions_multi  = torch.ones(num_frames, 8, dtype=dtype, device=device)

        obs = torch.randn(1, 3, 8, 8, dtype=dtype, device=device)

        req_s = _make_request(obs_frame=obs, actions=actions_single,
                              sampling_params=sp, request_id="single")
        req_m = _make_request(obs_frame=obs, actions=actions_multi,
                              sampling_params=sp, request_id="multi")

        with torch.no_grad():
            out_s = pipeline.forward(req_s)
            out_m = pipeline.forward(req_m)

        if (isinstance(out_s.output, torch.Tensor)
                and isinstance(out_m.output, torch.Tensor)):
            assert out_s.output.shape == out_m.output.shape, (
                f"Shape mismatch: single={out_s.output.shape}, "
                f"multi={out_m.output.shape}"
            )
