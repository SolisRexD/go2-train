"""Fixed, paired commands in the actual Go2-Velocity-Terrain-v2 simulation."""
import argparse
import json
from pathlib import Path

from go2_platform import ROOT, configure_environment, install_compatibility


def exit_x(profile):
    # Profile coordinates start at the tile edge; the nominal launch is x=1.
    return max((float(b) for a, b, z, w in profile if z != 0 or w != 0), default=1.) - 1.


def evaluate(trainer, seed, seconds):
    import torch
    from go2_supermimic.env.velocity_terrain import KINDS, ROWS
    from go2_supermimic.supermimic import state as st
    env, term, dev = trainer.env, trainer.term, trainer.dev
    terrain, robot = env.scene.terrain, env.scene['robot']
    n = env.num_envs
    if n < ROWS * len(KINDS) * 2 or seconds < 10 or seconds >= trainer.cfg.velocity_episode_length_s:
        raise ValueError('need at least two complete atlas sweeps and 10s <= seconds < episode duration')
    ids = torch.arange(n, device=dev)
    cols, levels = ids % len(KINDS), ids // len(KINDS) % ROWS
    terrain.terrain_levels[:] = levels
    terrain.terrain_types[:] = cols
    origins = terrain.terrain_origins[levels, cols]
    terrain.env_origins[:] = origins
    rng = torch.Generator(device=dev).manual_seed(seed)
    offsets = torch.rand(n, generator=rng, device=dev) - .5
    terrain.env_origins[:, 0] += offsets * .45
    terrain.env_origins[:, 1] += offsets * .32
    reverse_ids = (cols == KINDS.index('flat')) & ((ids // len(KINDS)) % 5 == 1)
    terrain.env_origins[reverse_ids, 0] += 1.2
    obs, _ = env.reset(seed=seed)
    term.packed[:, 8:10] = origins[:, :2]
    term.packed[:, 6] = 1e6
    if torch.count_nonzero(term.command) or torch.count_nonzero(robot.data.encoder_bias):
        raise ValueError('expected zero initial command and unbiased sensors')
    profiles = term.height_field.profiles
    ends = torch.tensor([[exit_x(p) for p in row] for row in profiles], device=dev)[levels, cols]
    finish = origins[:, 0] + ends
    flat = cols == KINDS.index('flat')
    mode = (ids // len(KINDS)) % 5
    run, reverse, side, turn, restart = [flat & (mode == i) for i in range(5)]
    # For flat trials arrest motion before tile edges. Evaluate stop after deceleration.
    target = torch.zeros(n, 3, device=dev)
    target[~flat, 0] = .60 + .08 * offsets[~flat]
    target[run, 0] = 1.2
    target[reverse, 0] = -.28
    target[side, 1] = .26
    target[turn, 2] = .65
    target[restart, 0] = .64
    target[flat] *= (1. + .12 * offsets[flat, None])
    stop_at = torch.full((n,), 1e6, device=dev)
    stop_at[run] = 4.9
    stop_at[reverse] = 3.5
    stop_at[side] = 4.
    stop_at[turn] = 5.
    start = robot.data.root_link_pos_w[:, :2].clone()
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    falls, cleared, outside = [torch.zeros_like(alive) for _ in range(3)]
    hold, err, count, stop, samples, dx, contacts, tilt, yaw_err, speed = torch.zeros(10, n, device=dev)
    with torch.no_grad():
        for tick in range(round(seconds/env.step_dt)):
            t = tick*env.step_dt
            halt = (t >= stop_at) | (restart & (2.5 <= t < 4.5))
            term.packed[:, 3:6] = torch.where(halt[:, None], 0., target)
            issued = term.command.clone()
            action = trainer.actor(obs['actor'])
            obs, _, done, truncated, _ = env.step(action)
            s = st.robot_state(env, term.height_field)
            pos = robot.data.root_link_pos_w
            feet = st.limb_positions_w(robot)['feet']
            invalid = (~torch.isfinite(s).all(-1)) | (-s[:, 3] < .5735764)
            falls |= alive & (done | invalid)
            off_lane = (feet[:, :, 1] - origins[:, None, 1]).abs().amax(-1) >= 2.
            outside |= alive & (truncated | off_lane)
            alive &= ~(done | truncated | invalid | off_lane)
            beyond = (feet[:, :, 0].amin(-1) > finish+.05) & (pos[:, 0] > finish+.25)
            hold = torch.where(alive & beyond, hold+1, 0.)
            cleared |= hold*env.step_dt >= .39999
            dx = torch.where(alive, pos[:, 0] - start[:, 0], dx)
            err += torch.where(alive, (s[:, 4:6]-issued[:, :2]).square().sum(-1), 0.)
            yaw_err += torch.where(alive, (s[:, 9]-issued[:, 2]).square(), 0.)
            count += alive
            contacts += alive * term.last_contact[:, 16]
            tilt = torch.maximum(tilt, torch.where(alive, (-s[:, 3]).clamp(-1, 1).acos().rad2deg(), 0.))
            stationary = alive & restart & (3.85 <= t < 4.5)
            stop += torch.where(stationary, s[:, 4:6].norm(dim=-1), 0.)
            samples += stationary
            if 6.0 <= t < 7.:
                speed += torch.where(alive & restart, s[:, 4]*env.step_dt, 0.)
    passed = alive & cleared & ~flat
    rmse = float((err.sum()/count.sum().clamp(min=1)).sqrt())
    stopped = float(stop.sum()/samples.sum().clamp(min=1))
    rows = []
    for c, name in enumerate(KINDS):
        for r in range(ROWS):
            mask = (cols == c) & (levels == r)
            total = count[mask].sum().clamp(min=1)
            rows.append(dict(kind=name, level=r, trials=int(mask.sum()), falls=int(falls[mask].sum()),
                clear=int(passed[mask].sum()), truncated_or_outside=int(outside[mask].sum()),
                exit_dx_m=exit_x(profiles[r][c]), min_dx=float(dx[mask].min()),
                tracking_rmse=float((err[mask].sum()/total).sqrt()), max_tilt=float(tilt[mask].max()),
                nonfoot_fraction=float(contacts[mask].sum()/total)))
    checks = dict(zero_falls=not bool(falls.any()), stayed_in_lane=not bool(outside.any()),
                  all_obstacle_kinds_clear=bool(passed[~flat].all()), tracking_rmse_le_0_15=rmse <= .15,
                  stop_speed_le_0_10=bool((samples[restart] > 0).all()) and stopped <= .10,
                  restart=bool((speed[restart] >= .40).all()))
    return dict(protocol='warp-atlas-v2', domain='training_closed_loop_ideal', seed=seed,
        terrain_identity=term.height_field.identity, terrain=term.height_field.manifest(),
        trials=n, seconds=seconds, falls=int(falls.sum()), truncated_or_outside=int(outside.sum()),
        obstacle_trials=int((~flat).sum()), cleared=int(passed.sum()), tracking_rmse=rmse,
        yaw_rmse=float((yaw_err.sum()/count.sum().clamp(min=1)).sqrt()), stop_speed_mean=stopped,
        restart_min_speed=float(speed[restart].min()), per_tile=rows,
        gate=dict(status='pass' if all(checks.values()) else 'blocked', checks=checks),
        hardware_tested=False, deployment_allowed=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--prior', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--num-envs', type=int, default=192)
    p.add_argument('--seconds', type=float, default=11.)
    p.add_argument('--seed', type=int, default=61011)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--base', action='store_true', help='Disable the learned residual on the same atlas')
    group.add_argument('--stairs', type=Path, help='Stair residual JSON on the same atlas')
    args = p.parse_args()
    configure_environment()
    install_compatibility()
    import torch
    from go2_supermimic.supermimic.train import TrainCfg, Trainer
    ck = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if ck['architecture'] != 'velocity-blind-moe-residual-v1':
        raise ValueError(ck['architecture'])
    data = dict(ck['cfg'], device=args.device, num_envs=args.num_envs, iterations=0,
                run_name='ideal-trainenv-gate', log_root=str(ROOT/'outputs/trainenv-gate'),
                residual_prior=str(args.prior.resolve()), resume=str(args.checkpoint.resolve()),
                evaluation_mode='ideal', study_motor_lag_steps=0, study_sensor_lag_frames=0,
                action_noise=0., explore_noise=0.)
    trainer = Trainer(TrainCfg(**data))
    try:
        if args.stairs:
            from go2_supermimic.supermimic.stair import StairPolicy
            record = json.loads(args.stairs.read_text())
            correction = record['weights']
            trainer.actor = StairPolicy(args.prior, trainer.env.scene['robot'].joint_names, trainer.consts, mixed=record.get('mixed', False)).to(trainer.dev)
            trainer.actor.weights.copy_(torch.tensor(correction, device=trainer.dev))
        trainer.actor.eval()
        if args.base:
            trainer.actor.limit = 0.
        report = evaluate(trainer, args.seed, args.seconds)
        report.update(checkpoint=str(args.checkpoint), base=args.base, stairs=str(args.stairs) if args.stairs else None)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        print({k: v for k, v in report.items() if k not in ('terrain','per_tile')})
    finally:
        trainer.writer.close()
        trainer.env.close()


if __name__ == '__main__':
    main()
