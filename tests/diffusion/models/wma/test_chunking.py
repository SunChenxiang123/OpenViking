# SPDX-License-Identifier: Apache-2.0
"""
Tests for WMA action-guided variable-length chunking.

Verifies:
- Correct granularity (0-3) is assigned based on gripper state and
  end-effector motion magnitude.
- Chunk boundaries are non-overlapping and cover the full sequence.
- All four granularity levels are reachable.
- Edge cases: single frame, all-stationary, all-maximum-motion sequences.
"""

import pytest
import torch

from vllm_omni.diffusion.models.wma.chunking import (
    ActionGuidedChunker,
    ChunkGranularity,
    ChunkBoundary,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_actions(T: int, gripper_open: bool = True, motion: float = 0.0):
    """
    Build a fake action tensor of shape (T, 8):
      cols 0-5 : end-effector delta (xyz + rpy)
      col  6   : gripper binary state (0=closed, 1=open)
      col  7   : padding
    """
    actions = torch.zeros(T, 8)
    actions[:, :6] = motion                   # uniform motion magnitude
    actions[:, 6] = 1.0 if gripper_open else 0.0
    return actions


def _flip_gripper_at(actions: torch.Tensor, frame: int):
    """Toggle gripper state at a given frame to trigger a state-change event."""
    actions[frame, 6] = 1.0 - actions[frame - 1, 6]
    return actions


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def chunker():
    return ActionGuidedChunker(
        motion_thresholds=(0.02, 0.10, 0.30),   # maps to granularities 0-3
        min_chunk_len=1,
        max_chunk_len=16,
    )


# ---------------------------------------------------------------------------
# Tests: granularity assignment
# ---------------------------------------------------------------------------

class TestGranularityAssignment:

    def test_stationary_is_coarsest(self, chunker):
        """Zero motion + stable gripper → coarsest granularity (3 = long chunk)."""
        actions = _make_actions(T=8, motion=0.0)
        chunks = chunker.chunk(actions)
        for c in chunks:
            assert c.granularity == ChunkGranularity.COARSE, (
                f"Expected COARSE for stationary actions, got {c.granularity}"
            )

    def test_high_motion_is_finest(self, chunker):
        """Large motion magnitude → finest granularity (0 = short chunk)."""
        actions = _make_actions(T=8, motion=1.0)
        chunks = chunker.chunk(actions)
        for c in chunks:
            assert c.granularity == ChunkGranularity.FINE, (
                f"Expected FINE for high-motion actions, got {c.granularity}"
            )

    @pytest.mark.parametrize("motion,expected", [
        (0.005, ChunkGranularity.COARSE),
        (0.05,  ChunkGranularity.MEDIUM_COARSE),
        (0.15,  ChunkGranularity.MEDIUM_FINE),
        (0.50,  ChunkGranularity.FINE),
    ])
    def test_four_granularity_levels(self, chunker, motion, expected):
        """All four granularity levels are reachable via motion magnitude."""
        actions = _make_actions(T=4, motion=motion)
        chunks = chunker.chunk(actions)
        assert all(c.granularity == expected for c in chunks)

    def test_gripper_flip_triggers_fine_chunk(self, chunker):
        """A gripper state change mid-sequence forces a FINE chunk at that frame."""
        actions = _make_actions(T=10, motion=0.0)   # stationary otherwise
        actions = _flip_gripper_at(actions, frame=5)
        chunks = chunker.chunk(actions)

        # Find the chunk that contains frame 5
        fine_chunks = [c for c in chunks
                       if c.start <= 5 < c.end
                       and c.granularity == ChunkGranularity.FINE]
        assert len(fine_chunks) >= 1, (
            "Gripper flip should produce at least one FINE chunk around frame 5"
        )


# ---------------------------------------------------------------------------
# Tests: boundary coverage
# ---------------------------------------------------------------------------

class TestBoundaryProperties:

    def test_chunks_cover_full_sequence(self, chunker):
        """All frames 0..T-1 must be covered exactly once."""
        T = 20
        actions = _make_actions(T=T, motion=0.08)
        chunks = chunker.chunk(actions)

        covered = set()
        for c in chunks:
            for f in range(c.start, c.end):
                assert f not in covered, f"Frame {f} covered twice"
                covered.add(f)

        assert covered == set(range(T)), (
            f"Missing frames: {set(range(T)) - covered}"
        )

    def test_no_empty_chunks(self, chunker):
        T = 12
        actions = _make_actions(T=T, motion=0.05)
        chunks = chunker.chunk(actions)
        for c in chunks:
            assert c.end > c.start, f"Empty chunk: {c}"

    def test_single_frame_sequence(self, chunker):
        """T=1 must not crash and must return exactly one chunk."""
        actions = _make_actions(T=1, motion=0.0)
        chunks = chunker.chunk(actions)
        assert len(chunks) == 1
        assert chunks[0].start == 0 and chunks[0].end == 1

    def test_chunk_len_respects_max(self, chunker):
        T = 64
        actions = _make_actions(T=T, motion=0.0)   # coarsest → longest chunks
        chunks = chunker.chunk(actions)
        for c in chunks:
            assert (c.end - c.start) <= chunker.max_chunk_len


# ---------------------------------------------------------------------------
# Tests: ChunkBoundary dataclass
# ---------------------------------------------------------------------------

class TestChunkBoundary:

    def test_len(self):
        c = ChunkBoundary(start=0, end=4, granularity=ChunkGranularity.FINE)
        assert len(c) == 4

    def test_repr_contains_granularity(self):
        c = ChunkBoundary(start=2, end=6, granularity=ChunkGranularity.COARSE)
        assert "COARSE" in repr(c)
