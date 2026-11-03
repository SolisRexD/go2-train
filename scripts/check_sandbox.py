"""Verify physical tile recycling against the deterministic terrain function."""

import argparse
import json
import sys
import numpy as np
import mujoco
import torch

from go2_platform import ROOT, configure_environment, install_compatibility


def check_gpu(actor):
    """Check streaming and partial resets in actual Warp worlds, not a mock."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from go2_supermimic.env.sandbox import configure_pool, sync_training_tiles, spawn_ground

    cfg = load_env_cfg("Go2-Traverse-Sandbox", play=True)
    cfg.scene.num_envs = 2
    configure_pool(cfg, 2)
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    try:
        actor = actor.to("cuda:0")
        with torch.inference_mode():
            obs, _ = env.reset()
            cache = env.sandbox_cache
            before = cache.generated
            env.reset(env_ids=torch.tensor([0], device=env.device))
            assert cache.generated == before  # No tile upload to mask a reset bug.
            mids = list(cache.poses)
            positions, quats = zip(*cache.poses.values())
            for world in range(2):
                torch.testing.assert_close(cache.gpu_mocap[world, mids],
                    torch.tensor(positions, device=env.device))
                torch.testing.assert_close(cache.gpu_quat[world, mids],
                    torch.tensor(quats, device=env.device))
            for _ in range(10):
                sync_training_tiles(env)
                obs, _, _, _, _ = env.step(actor(obs["actor"]))
                assert torch.isfinite(obs["actor"]).all()
                assert torch.isfinite(env.sim.data.qpos).all()
            # Disjoint neighborhoods exercise the shared pool across worlds.
            robot = env.scene["robot"]
            ids = torch.tensor([1], device=env.device)
            root = robot.data.default_root_state[ids].clone()
            root[:, :2] = root.new_tensor([80.,64.])
            root[:, 2] += spawn_ground(root[:,:2], cache.field)+.02
            robot.write_root_state_to_sim(root, env_ids=ids)
            sync_training_tiles(env)
            env.sim.forward()
            assert (10,8) in cache.mapping
            torch.testing.assert_close(cache.gpu_heights.cpu(),
                torch.tensor(env.sim.mj_model.hfield_data))
            env.reset(env_ids=ids)
            sync_training_tiles(env)
            assert cache.recycles > 0
            assert torch.isfinite(env.sim.data.qpos).all()
            return {"partial_reset_restores_mocap": True, "finite_steps": 10,
                    "height_upload_matches_cpu": True, **cache.stats()}
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Also test native CUDA/Warp streaming and partial resets")
    args = parser.parse_args()
    configure_environment()
    install_compatibility()
    from mjlab.tasks.registry import load_env_cfg
    from go2_supermimic.supermimic.train import Actor
    from go2_supermimic.env.sandbox import TILE, PREFABS
    from native_preview import NativePreview
    torch.set_num_threads(2)
    state = torch.load(ROOT / "go2-lab/weights/terrain.pt", map_location="cpu", weights_only=True)
    actor = Actor(735, tuple(state["cfg"]["actor_hidden"]), 12)
    actor.load_state_dict(state["actor"])
    actor.eval()
    cfg = load_env_cfg("Go2-Traverse-Sandbox", play=True)
    cfg.scene.num_envs = 1
    preview = NativePreview(cfg, actor)
    model, data = preview.model, preview.data
    preview.tile_cache.sync(np.zeros(2))
    original = preview.field.tile(0, 0).copy()
    saved_group = model.geom_group.copy()
    model.geom_group[:] = 5
    model.geom_group[preview.tile_cache.collision_gids] = 0
    mask = np.array([1,0,0,0,0,0], dtype=np.uint8)
    errors = []
    building_checks = 0
    prefab_kinds = set()
    original_buildings = preview.tile_cache.stats()["buildings"]
    top = 6.
    def ray_height(x, y):
        distance = mujoco.mj_ray(model, data, np.array([x,y,top]), np.array([0.,0.,-1.]),
                                 mask, 1, -1, np.zeros(1, dtype=np.int32))
        assert distance >= 0, (x,y)
        return top-distance
    # Forced cache movement is an infrastructure test, not policy performance.
    for gx, gy in ((0,0), (4,-3), (-4,3), (3,3), (-3,-3), (0,0)):
        preview.tile_cache.sync(np.array([gx*TILE, gy*TILE]))
        mujoco.mj_forward(model, data)
        for dx, dy in ((0.,0.), (.48,.48), (-.48,.48), (2.48,0.)):
            x,y = gx*TILE+dx, gy*TILE+dy
            expected = float(preview.field.sample(torch.tensor([[x,y]]))[0])
            errors.append(abs(ray_height(x,y)-expected))
        for placement in preview.tile_cache.buildings.values():
            px, py = placement["plot"]
            info = preview.field.placement(px, py)
            kind, turn = info["kind"], info["turn"]
            prefab_kinds.add(kind)
            angle = turn*np.pi/2
            rotation = np.array([[np.cos(angle),-np.sin(angle)], [np.sin(angle),np.cos(angle)]])
            for box in PREFABS[kind]:
                xy = np.array(info["center"])+rotation@np.array(box.center[:2])
                expected = float(preview.field.vertex_height(torch.tensor(xy, dtype=torch.float32)[None])[0])
                errors.append(abs(ray_height(*xy)-expected))
                building_checks += 1
    model.geom_group[:] = saved_group
    assert max(errors) < 1e-4, max(errors)
    np.testing.assert_array_equal(original, preview.field.tile(0,0))
    assert original_buildings == preview.tile_cache.stats()["buildings"]
    assert prefab_kinds == {0,1,2}, prefab_kinds
    assert model.nhfield == 9
    report = {"platform": sys.platform, "purpose": "forced cache relocation; not autonomous navigation",
              "ray_checks": len(errors), "max_height_error_m": max(errors),
              "building_ray_checks": building_checks, "prefab_kinds_checked": sorted(prefab_kinds),
              "revisit_identical": True, **preview.tile_cache.stats()}
    if args.gpu:
        report["gpu"] = check_gpu(actor)
    path = ROOT / "outputs/sandbox-streaming-check.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
