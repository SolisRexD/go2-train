"""Evaluate a residual checkpoint in the exact training MuJoCo Warp task.

This is the missing prerequisite between a native smoke test and sim2real.  It
loads a checkpoint, disables deliberate training corruption, runs a fixed
command schedule without updating any network, and reports results by the
terrain columns used by the training task.  It never connects to DDS or motors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from go2_platform import ROOT, configure_environment, install_compatibility


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=61011)
    args = parser.parse_args()

    configure_environment()
    install_compatibility()
    import torch

    from go2_supermimic.supermimic import state as st
    from go2_supermimic.supermimic.train import TrainCfg, Trainer
    from go2_supermimic.env.velocity_terrain import KINDS

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("architecture") != "velocity-blind-moe-residual-v1":
        raise ValueError(f"expected residual checkpoint, got {checkpoint.get('architecture')}")
    cfg_data = dict(checkpoint["cfg"])
    cfg_data.update(
        device=args.device,
        num_envs=args.num_envs,
        iterations=0,
        run_name="ideal-trainenv-gate",
        log_root=str(ROOT / "outputs" / "trainenv-gate"),
        residual_prior=str(args.prior.resolve()),
        resume=str(args.checkpoint.resolve()),
        evaluation_mode="ideal",
        study_motor_lag_steps=0,
        study_sensor_lag_frames=0,
        action_noise=0.0,
        explore_noise=0.0,
    )
    cfg = TrainCfg(**cfg_data)
    trainer = Trainer(cfg)
    env, term = trainer.env, trainer.term
    try:
        trainer.actor.eval()
        obs, _ = env.reset(seed=args.seed)
        trainer.obs = obs["actor"]
        trainer.a_prev.zero_()

        # Fixed commands are written into the replayable command packet. A large
        # remaining time prevents the scheduler from replacing them mid-trial.
        n = env.num_envs
        requested = torch.zeros(n, 3, device=trainer.dev)
        terrain_types = env.scene.terrain.terrain_types.clone()
        obstacle = terrain_types != KINDS.index("flat")
        requested[obstacle, 0] = 0.6
        flat = ~obstacle
        flat_ids = torch.where(flat)[0]
        requested[flat_ids[::3], 0] = 0.6
        requested[flat_ids[1::3], 1] = 0.25
        # The remaining flat trials stay stopped and provide a stop-speed check.
        term.packed[:, :3] = requested
        term.packed[:, 3:6] = requested
        term.packed[:, 6] = 1e6
        term.packed[:, 24:] = 0.0

        start = env.scene["robot"].data.root_link_pos_w[:, :2].clone()
        alive = torch.ones(n, dtype=torch.bool, device=trainer.dev)
        terminated = torch.zeros_like(alive)
        tracking = torch.zeros(n, device=trainer.dev)
        count = torch.zeros(n, device=trainer.dev)
        stop_speed = torch.zeros(n, device=trainer.dev)
        stop_count = torch.zeros(n, device=trainer.dev)
        steps = round(args.seconds / env.step_dt)
        with torch.inference_mode():
            for _ in range(steps):
                action = trainer.actor(trainer.obs)
                obs, _, done, truncated, _ = env.step(action)
                state = st.robot_state(env, term.height_field)
                valid = alive
                tracking += (state[:, 4:6] - term.command[:, :2]).square().sum(-1) * valid
                count += valid
                stopped = term.command[:, :2].square().sum(-1) < 1e-6
                stop_speed += state[:, 4:6].norm(dim=-1) * (valid & stopped)
                stop_count += (valid & stopped)
                terminated |= alive & done
                alive &= ~(done | truncated)
                trainer.obs = obs["actor"]

        dx = env.scene["robot"].data.root_link_pos_w[:, 0] - start[:, 0]
        rows = []
        for kind_index, kind in enumerate(KINDS):
            ids = terrain_types == kind_index
            if not bool(ids.any()):
                continue
            ids_obstacle = ids & obstacle
            rows.append({
                "kind": kind,
                "trials": int(ids.sum()),
                "falls": int(terminated[ids].sum()),
                "clear": int((alive[ids_obstacle] & (dx[ids_obstacle] >= 2.0)).sum()),
                "obstacle_trials": int(ids_obstacle.sum()),
                "tracking_rmse": float((tracking[ids].sum() / count[ids].sum().clamp(min=1)).sqrt()),
            })

        stop_ids = flat_ids[2::3]
        stop_mean = float((stop_speed[stop_ids].sum() / stop_count[stop_ids].sum().clamp(min=1))) if len(stop_ids) else None
        falls = int(terminated.sum())
        obstacle_trials = sum(row["obstacle_trials"] for row in rows)
        cleared = sum(row["clear"] for row in rows)
        obstacle_rows = [row for row in rows if row["obstacle_trials"]]
        checks = {
            "zero_falls": falls == 0,
            "all_obstacle_kinds_clear": all(
                row["falls"] == 0 and row["clear"] == row["obstacle_trials"]
                for row in obstacle_rows
            ),
            "tracking_rmse_le_0_15": float((tracking.sum() / count.sum().clamp(min=1)).sqrt()) <= 0.15,
            "stop_speed_le_0_10": stop_mean is not None and stop_mean <= 0.10,
        }
        deployment_allowed = all(checks.values())
        report = {
            "protocol": "sim2real-readiness-gates-v1",
            "domain": "training_closed_loop_ideal",
            "checkpoint": str(args.checkpoint),
            "terrain_identity": term.height_field.identity,
            "trials": n,
            "seconds": args.seconds,
            "falls": falls,
            "obstacle_trials": obstacle_trials,
            "cleared": cleared,
            "clear_rate": cleared / max(1, obstacle_trials),
            "tracking_rmse": float((tracking.sum() / count.sum().clamp(min=1)).sqrt()),
            "stop_speed_mean": stop_mean,
            "per_kind": rows,
            "gate": {"status": "pass" if deployment_allowed else "blocked", "checks": checks},
            "hardware_tested": False,
            "deployment_allowed": deployment_allowed,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        trainer.writer.close()
        env.close()


if __name__ == "__main__":
    main()
