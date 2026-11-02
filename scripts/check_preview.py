"""Check the CPU preview against the actual mjlab observation/action managers.

This checks the adapter at identical states, not equality of CPU/Warp trajectories.
Run with the native training Python (or a Linux CUDA Python).
"""

from copy import deepcopy
import json

from go2_platform import ROOT, configure_environment, install_compatibility, select_preview_terrain


def main():
    configure_environment()
    install_compatibility()
    import numpy as np
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from go2_supermimic.supermimic import state as st
    from go2_supermimic.supermimic.train import Actor
    from mjlab.tasks.registry import load_env_cfg
    from native_preview import NativePreview, tensor

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(4)
    cfg = load_env_cfg("Go2-Chase-Terrain", play=True)
    cfg.scene.num_envs = 1
    cfg.events = {}  # Compare nominal state; no training randomization.
    select_preview_terrain(cfg, "stairs")
    checkpoint = torch.load(ROOT / "go2-lab/weights/terrain.pt", map_location="cpu", weights_only=True)
    actor = Actor(735, tuple(checkpoint["cfg"]["actor_hidden"]), 12).eval()
    actor.load_state_dict(checkpoint["actor"])
    preview = NativePreview(deepcopy(cfg), actor)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    errors = {}
    try:
        env.reset()
        env.observation_manager.reset()
        term = env.command_manager.get_term("target")
        consts = st.robot_consts(env)
        np.testing.assert_allclose(preview.default_q.numpy(), consts.default_q.cpu().numpy(), atol=1e-7)
        np.testing.assert_allclose(preview.scale.numpy(), consts.action_scale.cpu().numpy(), atol=1e-7)
        action_term = env.action_manager.get_term("joint_pos")
        assert action_term._target_names == [preview.model.joint(int(i)).name.split("/")[-1]
                                             for i in preview.jids]
        reference_actor = deepcopy(actor).cuda()
        with torch.inference_mode():
            for index in range(10):
                if index:
                    preview.step()
                env.sim.data.qpos.copy_(tensor(preview.data.qpos).cuda())
                env.sim.data.qvel.copy_(tensor(preview.data.qvel).cuda())
                env.sim.forward()
                env.sim.sense()
                env.action_manager.action.copy_(preview.action.cuda())
                for name, value in preview.gen.state().items():
                    setattr(term.gen, name, value.cuda())
                term._update_command(None)
                frame = preview.frame()
                for name, _ in preview.terms:
                    obs_cfg = env.observation_manager.get_term_cfg("actor", name)
                    actual = obs_cfg.func(env, **obs_cfg.params).cpu()
                    error = float((frame[name] - actual).abs().max())
                    errors[name] = max(error, errors.get(name, 0))
                    torch.testing.assert_close(frame[name], actual, atol=2e-5, rtol=2e-5)
                actual = env.observation_manager.compute(update_history=True)["actor"]
                errors["history"] = max(float((preview.obs-actual.cpu()).abs().max()), errors.get("history", 0))
                torch.testing.assert_close(preview.obs, actual.cpu(), atol=2e-5, rtol=2e-5)
                a_native = actor(preview.obs)
                a_reference = reference_actor(actual).cpu()
                errors["actor"] = max(float((a_native-a_reference).abs().max()), errors.get("actor", 0))
                torch.testing.assert_close(a_native, a_reference, atol=5e-5, rtol=5e-5)
        report = {"samples": 10, "observation_and_action_mapping": "passed",
                  "max_absolute_errors": errors, "trajectory_equivalence_claimed": False}
        (ROOT / "outputs/preview-parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
