"""Exercise desktop controls after inference has populated mutable preview state."""

from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def preview(monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from go2_platform import configure_environment, install_compatibility

    configure_environment()
    install_compatibility()
    from go2_supermimic.supermimic.train import Actor
    from mjlab.tasks.registry import load_env_cfg
    from native_preview import NativePreview

    # Use the committed actor so this regression needs no local training output.
    state = torch.load(root / "go2-lab/weights/terrain.pt", map_location="cpu", weights_only=True)
    actor = Actor(state["actor"]["norm.mean"].numel(), tuple(state["cfg"]["actor_hidden"]), 12)
    actor.load_state_dict(state["actor"])
    cfg = load_env_cfg("Go2-Traverse-Sandbox", play=True)
    cfg.scene.num_envs = 1
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            yield NativePreview(cfg, actor.eval())
    finally:
        torch.set_num_threads(threads)


def assert_finite(preview):
    assert np.isfinite(preview.data.qpos).all()
    assert np.isfinite(preview.data.qvel).all()
    assert torch.isfinite(preview.obs).all()
    assert torch.isfinite(preview.action).all()


def test_direction_controls_after_stepping_and_resets(preview):
    from go2_supermimic.env.sandbox import TILE, ENTRY

    # GUI callbacks run outside inference mode, including when paused.
    assert not torch.is_inference_mode_enabled()
    for _ in range(2):
        for direction in ((0, 1), (-1, 0), (0, -1), (1, 0)):
            preview.step()
            assert torch.is_inference(preview.gen.holder_vel)
            xy = torch.tensor(preview.data.qpos[:2].copy(), dtype=torch.float32)
            expected_direction = torch.tensor([direction], dtype=torch.float32)
            preview.set_sandbox_direction(direction)
            torch.testing.assert_close(preview.gen.holder_vel, expected_direction)
            torch.testing.assert_close(
                preview.gen.holder_pos, xy + expected_direction * (TILE + ENTRY)
            )
            assert not torch.is_inference_mode_enabled()
            preview.step()
            assert_finite(preview)
        preview.reset()


def test_reset_and_next_tile_after_stepping(preview):
    from go2_supermimic.env.sandbox import spawn_pose

    assert not torch.is_inference_mode_enabled()
    for _ in range(2):
        preview.step()  # Populates inference tensors in generator and delay buffers.
        episodes = preview.episodes
        preview.reset()
        assert preview.episodes == episodes + 1
        assert preview.episode_steps == 0
        preview.step()
        assert_finite(preview)

        cell = preview.sandbox_cell
        episodes = preview.episodes
        preview.inspect_next_tile()
        assert preview.episodes == episodes + 1
        assert preview.sandbox_cell == (cell[0] + 1, cell[1])
        xy, _ = spawn_pose(*preview.sandbox_cell, preview.field.seed)
        np.testing.assert_allclose(preview.data.qpos[:2], xy)
        preview.step()
        assert_finite(preview)

    # An automatic episode reset happens inside step's inference context; the
    # next manual controls must still work from outside that context.
    preview.cfg.episode_length_s = preview.dt
    episodes = preview.episodes
    preview.step()
    assert preview.episodes == episodes + 1
    assert preview.episode_steps == 0
    preview.set_sandbox_direction((1, 0))
    preview.reset()
    preview.inspect_next_tile()
    preview.step()
    assert_finite(preview)
    assert not torch.is_inference_mode_enabled()
