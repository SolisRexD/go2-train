"""Short local SuperMimic trial with paired physics diagnostics and actor export.

This is a plumbing/learning diagnostic, not a locomotion certification. Evaluation
uses fixed commands on the training atlas and excludes auto-reset trajectories.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import time

from go2_platform import ROOT, configure_environment, install_compatibility


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def wm_multistep(trainer, steps=32, seed=7):
    """Autoregressive world-model state error per predicted step.

    Collects one trajectory of the current actor, then predicts forward from
    every intermediate state with the real actions and poses, comparing the
    imagined state against the recorded one. Errors are in the world model's
    normalized output units. A horizon beyond the first large-error step buys
    BPTT cost without reliable gradients.
    """
    import torch
    from go2_supermimic.supermimic import state as st
    env, term = trainer.env, trainer.term
    obs, _ = env.reset(seed=seed)
    traj = []
    with torch.no_grad():
        for _ in range(steps):
            s = st.robot_state(env, term.height_field)
            pose = st.planar_pose(env)
            relief = trainer._relief(pose)
            a = trainer.actor(obs["actor"])
            traj.append((s, a, relief))
            obs, _, done, trunc, _ = env.step(a)
    scale = trainer.wm.out_norm.var.sqrt()[: st.STATE_DIM] + 1e-6
    err_sum = torch.zeros(steps, device=trainer.dev)
    counts = torch.zeros(steps, device=trainer.dev)
    with torch.no_grad():
        for t in range(steps - 1):
            s = traj[t][0].clone()
            for j in range(t, steps - 1):
                a_prev = traj[j - 1][1] if j > 0 else torch.zeros_like(traj[j][1])
                s_pred, _ = trainer.wm(s, traj[j][1], a_prev, trainer.xi, traj[j][2])
                err = ((s_pred - traj[j + 1][0]) / scale).abs().amax(-1)
                depth = j - t + 1
                err_sum[depth] += err.sum()
                counts[depth] += err.shape[0]
                s = s_pred
    mean = err_sum / counts.clamp(min=1)
    marks = [k for k in (1, 2, 4, 8, 16, 31) if k < steps]
    return {str(k): float(mean[k]) for k in marks}


def evaluate(trainer, seconds=6., seed=2026):
    import torch
    from go2_supermimic.supermimic import state as st
    from go2_supermimic.env.velocity_terrain import KINDS
    from go2_supermimic.env.velocity import reward_density,advance_command
    env,term = trainer.env,trainer.term
    noise_cfgs = env.observation_manager._group_obs_term_cfgs["actor"]
    old_noise = [t.noise for t in noise_cfgs]
    for t in noise_cfgs:
        t.noise = None
    reset_cfg = env.event_manager.get_term_cfg("reset_base")
    old_pose = deepcopy(reset_cfg.params["pose_range"])
    reset_cfg.params["pose_range"] = {"x":(0.,0.),"y":(0.,0.),"z":(.02,.02),"yaw":(0.,0.)}
    term.packed[:,7] = torch.arange(env.num_envs,device=trainer.dev)+seed
    try:
        obs,_ = env.reset(seed=seed)
        targets = torch.tensor([[.5,0.,0.],[-.3,0.,0.],[0.,.25,0.],[0.,0.,.5],[0.,0.,0.]],device=trainer.dev)
        # Every terrain type gets a forward test; remaining envs cover reverse,
        # sideways, yaw and stop. Fixed ordering is recorded per environment.
        mode = torch.arange(env.num_envs,device=trainer.dev)%5
        mode[::2] = 0
        requested = targets[mode]
        term.packed[:,3:6],term.packed[:,6] = requested,1e6
        start = env.scene["robot"].data.root_link_pos_w.clone()
        last = start.clone()
        alive = torch.ones(env.num_envs,dtype=torch.bool,device=trainer.dev)
        falls = torch.zeros_like(alive)
        bounded = torch.zeros_like(alive)
        counts = torch.zeros(env.num_envs,device=trainer.dev)
        error_xy, error_yaw, rate_sq = (counts.clone() for _ in range(3))
        scan_parity = 0.
        reward_parity = 0.
        command_parity = 0.
        trace = []
        with torch.no_grad():
            for step in range(round(seconds/env.step_dt)):
                command = term.command.clone()
                packed = term.packed.clone()
                s0 = st.robot_state(env,term.height_field)
                pose0 = st.planar_pose(env)
                previous_action = env.action_manager.action.clone()
                # Confirm world-model observation reconstruction equals physics
                # for the newest frame of every term, with noise disabled.
                if step == 0:
                    frame = st.obs_frame(s0,env.action_manager.action,command,trainer.enc_bias,False,height_scan=term.scan())
                    frame["velocity"] = frame.pop("target")
                    offset = 0
                    for name,dim in trainer.terms:
                        actual = obs["actor"][:,offset+dim*(trainer.history-1):offset+dim*trainer.history]
                        scan_parity = max(scan_parity,float((actual-frame[name]).abs().max()))
                        offset += dim*trainer.history
                a = trainer.actor(obs["actor"])
                obs,physics_r,done,truncated,_ = env.step(a)
                valid = alive & ~done & ~truncated
                s = st.robot_state(env,term.height_field)
                if step < 5 and valid.any():
                    density,_ = reward_density(s,st.planar_pose(env),command,a,previous_action,
                                               term.height_field,vars(trainer.consts),s0,pose0)
                    reward_parity = max(reward_parity,float((physics_r[valid]-density[valid]*env.step_dt).abs().max()))
                    expected = advance_command(packed,env.step_dt,term.cfg)
                    command_parity = max(command_parity,float((expected[valid]-term.packed[valid]).abs().max()))
                error_xy += (s[:,4:6]-command[:,:2]).square().sum(-1)*valid
                error_yaw += (s[:,9]-command[:,2]).square()*valid
                rate_sq += s[:,7:9].square().sum(-1)*valid
                counts += valid
                last[valid] = env.scene["robot"].data.root_link_pos_w[valid]
                falls |= alive & done
                bounded |= alive & truncated
                alive &= ~done & ~truncated
                if step % 10 == 0:
                    trace.append({"t":step*env.step_dt,"cmd":command.cpu().tolist(),
                                  "velocity":s[:,4:6].cpu().tolist(),"alive":alive.cpu().tolist()})
        rows = []
        terrain = env.scene.terrain
        for i in range(env.num_envs):
            n = max(float(counts[i]),1.)
            col = int(terrain.terrain_types[i])
            rows.append({"env":i,"kind":KINDS[col],"level":int(terrain.terrain_levels[i]),
                         "request":requested[i].tolist(),"seconds":float(counts[i])*env.step_dt,
                         "xy_rmse_m_s":float((error_xy[i]/n).sqrt()),
                         "yaw_rmse_rad_s":float((error_yaw[i]/n).sqrt()),
                         "roll_pitch_rate_rms":float((rate_sq[i]/n).sqrt()),
                         "dx_m":float(last[i,0]-start[i,0]),"dy_m":float(last[i,1]-start[i,1]),
                         "fell":bool(falls[i]),"truncated":bool(bounded[i])})
        return {"seed":seed,"duration_s":seconds,"oracle_sensing":True,"training_atlas":True,
                "observation_parity_max_abs":scan_parity,"falls":int(falls.sum()),
                "reward_parity_max_abs":reward_parity,"command_parity_max_abs":command_parity,
                "xy_rmse_m_s":float((error_xy.sum()/counts.sum().clamp(min=1)).sqrt()),
                "roll_pitch_rate_rms":float((rate_sq.sum()/counts.sum().clamp(min=1)).sqrt()),
                "trials":rows,"trace":trace}
    finally:
        for t,noise in zip(noise_cfgs,old_noise):
            t.noise = noise
        reset_cfg.params["pose_range"] = old_pose
        trainer.obs = env.reset(seed=trainer.cfg.seed)[0]["actor"]
        trainer.a_prev.zero_()
        trainer.ou.zero_()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=ROOT/"configs/train-velocity-local.json")
    ap.add_argument("--seconds",type=float,default=6.)
    ap.add_argument("--iterations",type=int)
    ap.add_argument("--driver-policy",type=Path,help="Optional velocity teacher for world-model data ONLY")
    args = ap.parse_args()
    configure_environment()
    install_compatibility()
    import torch
    from go2_supermimic.supermimic.train import TrainCfg,Trainer
    from go2_supermimic.supermimic.velocity import build_velocity_actor
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    if args.iterations is not None:
        settings["iterations"] = args.iterations
    if args.driver_policy:
        settings["driver_policy"] = str(args.driver_policy.resolve())
    settings["log_root"] = str(ROOT/"outputs/training")
    trainer = Trainer(TrainCfg(**settings))
    try:
        assert trainer.velocity_task
        dump(trainer.log_dir/"launch.json",asdict(trainer.cfg))
        dump(trainer.log_dir/"terrain.json",trainer.field.manifest())
        report = {"purpose":"short local diagnostic, not a trained controller", "networks":{
            name:sum(p.numel() for p in model.parameters()) for name,model in (
                ("actor",trainer.actor),("world_model",trainer.wm),("critic",trainer.critic))}}
        trainer.save(0)
        print("Running paired BEFORE physics diagnostic",flush=True)
        report["before"] = evaluate(trainer,args.seconds)
        dump(trainer.log_dir/"trial.json",report)
        print("BEFORE: "+json.dumps({k:v for k,v in report["before"].items() if k not in ("trials","trace")}),flush=True)
        for key in ("observation_parity_max_abs","reward_parity_max_abs","command_parity_max_abs"):
            assert report["before"][key] < 1e-5, (key,report["before"][key])
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        trainer.run()
        report["training_seconds"] = time.perf_counter()-started
        report["transitions"] = trainer.env_steps
        report["peak_torch_cuda_bytes"] = torch.cuda.max_memory_allocated()
        report["nonfinite_steps"] = trainer.nonfinite_steps
        print("Running paired AFTER physics diagnostic",flush=True)
        report["after"] = evaluate(trainer,args.seconds)
        report["wm_multistep"] = wm_multistep(trainer, steps=max(32, 2 * trainer.cfg.horizon))
        report["checkpoint"] = str(trainer.last_ckpt)
        # Reload independently and export just the deployable actor, with the
        # observation contract adjacent. Does not create a hardware controller.
        ck = torch.load(trainer.last_ckpt,map_location="cpu",weights_only=False)
        restored = build_velocity_actor(trainer.history, tuple(trainer.cfg.actor_hidden),
                                      trainer.cfg.actor_gru_hidden, trainer.terms).eval()
        restored.load_state_dict(ck["actor"])
        x = trainer.obs[:1].cpu()
        with torch.no_grad():
            ref = trainer.actor(x.to(trainer.dev)).cpu()
            reload_error = float((ref-restored(x)).abs().max())
            scripted = torch.jit.trace(restored,x)
            scripted.save(str(trainer.log_dir/"actor.ts"))
            export_error = float((scripted(x)-restored(x)).abs().max())
        report["reload_error"] = reload_error
        report["export_error"] = export_error
        dump(trainer.log_dir/"trial.json",report)
        assert reload_error < 1e-5 and export_error < 1e-6
        assert report["before"]["observation_parity_max_abs"] < 1e-5
        assert report["after"]["observation_parity_max_abs"] < 1e-5
        assert report["before"]["reward_parity_max_abs"] < 1e-5
        assert report["after"]["reward_parity_max_abs"] < 1e-5
        assert report["before"]["command_parity_max_abs"] < 1e-5
        assert report["after"]["command_parity_max_abs"] < 1e-5
        report["optimizer_steps"] = {name:max(float(v["step"]) for v in ck[name]["state"].values())
                                      for name in ("opt_actor","opt_critic","opt_wm")}
        dump(trainer.log_dir/"actor-contract.json",{
            "architecture":ck["architecture"],"history":trainer.history,"frequency_hz":50,
            "temporal_module":("gru hidden %d"%trainer.cfg.actor_gru_hidden
                               if trainer.cfg.actor_gru_hidden else "flat-mlp"),
            "observation_terms":trainer.terms,"observation_dim":trainer.obs.shape[-1],
            "history_layout":"term-major, oldest to newest",
            "terrain":"21x15 cells, 6cm pitch, 2cm sub-samples, lower then upper surfaces; base_z minus surface_z",
            "joint_order":list(trainer.env.scene["robot"].joint_names),
            "default_q":trainer.consts.default_q[0].tolist(),
            "action_scale":trainer.consts.action_scale[0].tolist(),
            "output":"bounded normalized joint position offset, q_target=default_q+scale*action",
            "hardware_ready":False})
        dump(trainer.log_dir/"trial.json",report)
        print("AFTER: "+json.dumps({k:v for k,v in report["after"].items() if k not in ("trials","trace")}),flush=True)
        print(f"Report: {trainer.log_dir/'trial.json'}",flush=True)
    finally:
        trainer.writer.close()
        trainer.env.close()


if __name__ == "__main__":
    main()
