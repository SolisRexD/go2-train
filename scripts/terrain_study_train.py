"""One controlled SuperMimic experiment. Outputs stay outside the source tree."""
import argparse
import dataclasses
import json
from pathlib import Path
from go2_platform import ROOT, configure_environment, install_compatibility


def settings(prior, out, stage, horizon, seed, iterations=None):
    from go2_supermimic.supermimic.train import TrainCfg
    big = stage == "large"
    n = iterations or (768 if big else 320)
    return TrainCfg(task="Go2-Velocity-Terrain-v2", num_envs=256 if big else 64,
        iterations=n, buffer_len=192, archive_size=1024, wm_hidden=(384,384,384),
        wm_window=4, wm_batch=192 if big else 96, wm_updates=2, imag_batch=48 if big else 32, horizon=horizon,
        collect_steps=4 if big else 2, warmup_iterations=96,
        actor_lr_scale=.18, actor_ramp_iterations=128, lr_decay_iterations=n,
        critic_epochs=2, critic_minibatches=2, action_noise=.025, explore_noise=.07,
        velocity_terrain_seed=107 if big else 53, velocity_difficulty=.65 if big else .35,
        velocity_vx_min=-.35, velocity_vx_max=1.25, velocity_vy=.35, velocity_wz=.85,
        velocity_episode_length_s=14., residual_prior=str(prior), residual_limit_rad=.07,
        seed=seed, compile=False, log_interval=32, save_interval=512 if big else n,
        log_root=str(out), run_name=f"{stage}-h{horizon}-s{seed}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["small","large"],required=True)
    p.add_argument("--horizon",type=int,required=True)
    p.add_argument("--seed",type=int,default=734)
    p.add_argument("--iterations",type=int)
    p.add_argument("--transfer",type=Path)
    p.add_argument("--terrain-seed",type=int);p.add_argument("--difficulty",type=float)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prior",type=Path,default=ROOT/"outputs/external-policies/moe-cts/policy.pt")
    a=p.parse_args()
    configure_environment();install_compatibility()
    import torch, hashlib
    from go2_supermimic.supermimic.train import Trainer
    from download_velocity_driver import SHA256
    if hashlib.sha256(a.prior.read_bytes()).hexdigest()!=SHA256: raise ValueError("prior hash")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cfg=settings(a.prior.resolve(),a.out,a.stage,a.horizon,a.seed,a.iterations)
    if a.terrain_seed is not None:cfg.velocity_terrain_seed=a.terrain_seed
    if a.difficulty is not None:cfg.velocity_difficulty=a.difficulty
    if a.stage=="large":
        cfg.study_motor_lag_steps = 4 if cfg.velocity_difficulty<.7 else 8
        cfg.study_sensor_lag_frames = int(cfg.velocity_difficulty>=.7)
    t=Trainer(cfg)
    try:
        if a.transfer:
            ck=torch.load(a.transfer,map_location=t.dev,weights_only=False)
            if ck["architecture"]!=t.architecture: raise ValueError("unrelated actor")
            # Physics is conditioned on the local geometry. Keep its fit but discard old
            # replay/optimizer moments and prefit on the new geometry before moving the actor.
            t.actor.load_state_dict(ck["actor"])
            t.wm.load_state_dict(ck["world_model"])
        (t.log_dir/"launch.json").write_text(json.dumps(dataclasses.asdict(cfg),indent=2))
        (t.log_dir/"terrain.json").write_text(json.dumps(t.field.manifest()))
        t.save(0)
        t.run()
        if t.nonfinite_steps: raise FloatingPointError(f"{t.nonfinite_steps} nonfinite updates")
        if not (t.log_dir/f"model_{cfg.iterations}.pt").is_file(): raise RuntimeError("missing final checkpoint")
        (t.log_dir/"completed.json").write_text(json.dumps(dict(physical_transitions=t.env_steps,
            nonfinite=t.nonfinite_steps,iterations=cfg.iterations,terrain_seed=cfg.velocity_terrain_seed,
            transfer=str(a.transfer) if a.transfer else None)))
    finally:
        t.writer.close();t.env.close()

if __name__=="__main__": main()
