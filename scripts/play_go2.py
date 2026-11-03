"""Live policy viewer: native CPU preview or the full Warp batch environment."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

from go2_platform import ROOT, configure_environment, install_compatibility, select_preview_terrain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", choices=("flat", "stairs", "stairs_inv", "threshold", "sandbox"), default="sandbox")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sandbox-seed", type=int, help="Override the sandbox world seed for observation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics", choices=("native", "warp"), default="native",
                        help="native: fast CPU desktop preview; warp: exact batch environment")
    parser.add_argument("--seconds", type=float, default=0, help="0 keeps the window open")
    parser.add_argument("--headless", action="store_true", help="Verify stepping without a window")
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("seconds must be >= 0")
    configure_environment()
    install_compatibility()
    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.viewer.native import NativeMujocoViewer
    from go2_supermimic.supermimic.train import Actor

    torch.set_num_threads(4)
    checkpoint = args.checkpoint
    preview_baseline = False
    if checkpoint is None and args.terrain == "sandbox":
        candidates = list((ROOT / "outputs/training").glob("*_sandbox/model_*.pt"))
        if candidates:
            checkpoint = max(candidates, key=lambda p: p.stat().st_mtime)
        else:
            preview_baseline = True
            print("Sandbox map preview uses the community terrain actor; no sandbox training checkpoint found.", flush=True)
    checkpoint = checkpoint or ROOT / "go2-lab/weights/terrain.pt"
    inference_device = "cpu" if args.physics == "native" else args.device
    state = torch.load(checkpoint, map_location=inference_device, weights_only=True)
    obs_dim = state["actor"]["norm.mean"].numel()
    tasks = {350: "Go2-Chase-Flat", 735: "Go2-Chase-Terrain"}
    if obs_dim not in tasks:
        raise ValueError(f"Unsupported observation size {obs_dim}; use flat or terrain weights")
    if obs_dim == 350 and args.terrain != "flat":
        raise ValueError("Flat policy has no terrain scan; select --terrain flat")
    task = state.get("cfg", {}).get("task", tasks[obs_dim])
    if preview_baseline:
        task = "Go2-Traverse-Sandbox"
    if task == "Go2-Traverse-Sandbox":
        args.terrain = "sandbox"
    elif task == "Go2-Traverse-Threshold-Pilot":
        args.terrain = "threshold"
    elif args.terrain in ("threshold", "sandbox"):
        raise ValueError("Traverse preview requires a matching task checkpoint")
    args.task, args.checkpoint = task, checkpoint.resolve()
    cfg = load_env_cfg(task, play=True)
    if task == "Go2-Traverse-Sandbox":
        from go2_supermimic.env.sandbox import WORLD_VERSION
        seed = state["cfg"].get("sandbox_seed", 42) if args.sandbox_seed is None else args.sandbox_seed
        cfg.commands["target"].target.sandbox_seed = seed
        print(f"Sandbox world: {WORLD_VERSION}, seed={seed}; noise terrain + rule-placed buildings.", flush=True)
        if state["cfg"].get("sandbox_world_version") != WORLD_VERSION or seed != state["cfg"].get("sandbox_seed", 42):
            print("Actor preview on a different world; this checkpoint has not been trained/validated on this map.", flush=True)
    cfg.scene.num_envs = 1
    cfg.commands["target"].mode_probs = (1.0, 0.0, 0.0)
    select_preview_terrain(cfg, args.terrain)
    cfg.viewer.distance, cfg.viewer.elevation = 3.2, -22.0
    for sensor in cfg.scene.sensors:
        if hasattr(sensor, "debug_vis"):
            sensor.debug_vis = False

    actor = Actor(obs_dim, tuple(state["cfg"]["actor_hidden"]), 12).to(inference_device)
    actor.load_state_dict(state["actor"])
    actor.eval()
    if args.physics == "native":
        from native_preview import run_preview
        run_preview(cfg, actor, args)
        return

    # OS-PORTABILITY: identical CUDA environment on native Windows and Linux.
    # No wsl.exe, bash, subprocess training, or video encoder is needed here.
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    env.common_step_counter = 15000
    obs, _ = env.reset()
    assert obs["actor"].shape[-1] == obs_dim
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    print(f"Native live Go2: {args.terrain}, {checkpoint}", flush=True)
    print("Community chase baseline; simulator terrain observations.", flush=True)
    started = time.perf_counter()
    try:
        if args.headless:
            steps = max(1, round((args.seconds or 5) / env.step_dt))
            falls = 0
            with torch.inference_mode():
                for _ in range(steps):
                    actions = actor(obs["actor"])
                    assert torch.isfinite(actions).all()
                    obs, _, terminated, _, _ = env.step(actions)
                    falls += int(terminated.sum())
                    assert torch.isfinite(env.sim.data.qpos).all()
            report = {"steps": steps, "sim_seconds": steps * env.step_dt,
                      "elapsed_seconds": time.perf_counter() - started, "falls": falls,
                      "finite": True, "terrain": args.terrain, "platform": __import__("sys").platform}
            (output / "native-play-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps(report, indent=2), flush=True)
        else:
            class ObservedViewer(NativeMujocoViewer):
                def _update_stats(self):
                    super()._update_stats()
                    now = time.perf_counter()
                    if now - getattr(self, "_last_report", 0) > 2:
                        self._last_report = now
                        report = asdict(self.get_status())
                        report.update(platform=__import__("sys").platform, checkpoint=str(checkpoint),
                                      terrain=args.terrain, timestamp=time.time())
                        (output / "native-viewer-status.json").write_text(
                            json.dumps(report, indent=2), encoding="utf-8")

            viewer = ObservedViewer(env, lambda x: actor(x["actor"]), frame_rate=60)
            viewer.run(num_steps=round(args.seconds / env.step_dt) if args.seconds else None)
            if viewer.get_status().last_error:
                raise RuntimeError(viewer.get_status().last_error)
    finally:
        env.close()


if __name__ == "__main__":
    main()
