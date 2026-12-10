"""Physical/temporal contracts for the v2 controller, not performance claims."""
from pathlib import Path
import math

import mujoco
import numpy as np
import torch

from go2_supermimic.supermimic import state as st
from go2_supermimic.supermimic.kinematics import Go2FK, body_to_yaw
from go2_supermimic.supermimic.temporal import (TemporalActor, TemporalCritic, CausalBlock,
    pack_observation, split_observation, push_observation, terrain_channels)
from go2_supermimic.env.velocity_v2 import DynamicRewardCfg, TemporalCommandCfg, dynamic_reward, advance_memory
from go2_supermimic.env.velocity_terrain import AtlasField


def robot_setup():
    model = mujoco.MjModel.from_xml_path(str(Path(__file__).parents[1]/"go2_supermimic/robot/go2.xml"))
    names = [model.joint(i).name for i in range(1, model.njnt)]
    default = torch.tensor([(.1 if n[1] == "L" else -.1) if "hip" in n else (.9 if "thigh" in n else -1.8) for n in names])
    return model, names, default


def test_fk_matches_mujoco_across_joint_pose_and_attitude():
    model, names, default = robot_setup()
    fk = Go2FK(names, default)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(12)
    for _ in range(30):
        roll,pitch,yaw = rng.uniform([-.6,-.6,-3.], [.6,.6,3.])
        g = torch.tensor([[math.sin(pitch),-math.sin(roll)*math.cos(pitch),-math.cos(roll)*math.cos(pitch)]],dtype=torch.float32)
        core = torch.zeros(1,34)
        core[:,0],core[:,1:4] = .5,g
        core[:,st.Q] = torch.tensor(rng.uniform(-.15,.15,(1,12)),dtype=torch.float32)
        pred = fk(core)
        rz = np.array([[math.cos(yaw),-math.sin(yaw),0],[math.sin(yaw),math.cos(yaw),0],[0,0,1]])
        rot = rz@body_to_yaw(g)[0].numpy()
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat,rot.reshape(-1))
        data.qpos[:3],data.qpos[3:7] = [1.2,-.8,.5],quat
        data.qpos[7:] = (core[:,st.Q]+default).numpy()[0]
        mujoco.mj_forward(model,data)
        world = st.limb_points_world(pred,torch.tensor([[1.2,-.8,yaw]],dtype=torch.float32))
        for key,parts in (("hips",[f"{x}_thigh" for x in st.LEGS]),("knees",[f"{x}_calf" for x in st.LEGS]),("feet",st.LEGS)):
            actual = np.array([data.site(x).xpos if key == "feet" else data.body(x).xpos for x in parts])
            assert np.max(np.abs(world[key].numpy()[0]-actual)) < 3e-6
    core.requires_grad_(True)
    fk(core)[:,st.FEET].square().sum().backward()
    assert torch.isfinite(core.grad).all() and core.grad[:,st.Q].abs().sum() > 0


def test_temporal_input_order_mask_and_real_long_history_gradient():
    torch.set_num_threads(4)
    torch.manual_seed(2)
    frames = torch.randn(2,51,45)
    mask = torch.ones(2,51)
    terrain = terrain_channels(torch.randn(2,630))
    obs = pack_observation(frames,mask,terrain).requires_grad_(True)
    got,valid,m = split_observation(obs)
    assert torch.equal(frames,got) and torch.equal(mask,valid) and torch.equal(m,terrain)
    actor = TemporalActor()
    actor(obs).square().sum().backward()
    grad,_,_ = split_observation(obs.grad)
    assert grad[:,0].abs().sum() > 0 and grad[:,-1].abs().sum() > 0
    mask[:,:40] = 0
    original = actor(pack_observation(frames,mask,terrain))
    frames[:,:40] += 1e4
    assert torch.equal(original,actor(pack_observation(frames,mask,terrain)))
    newer = torch.randn(2,45)
    pushed = push_observation(pack_observation(frames,mask,terrain),newer,terrain)
    next_frames,next_mask,_ = split_observation(pushed)
    assert torch.equal(next_frames[:,-1],newer)
    assert torch.equal(next_frames[:,:-1],frames[:,1:])
    assert (next_mask[:,-1] == 1).all()


def test_causal_block_cannot_see_future_samples():
    block = CausalBlock(4)
    x = torch.randn(2,64,51)
    baseline = block(x)
    x[:,:,26:] += 100
    assert torch.equal(baseline[:,:,:26],block(x)[:,:,:26])


def test_temporal_export_batch_and_critic_history_gradients():
    torch.manual_seed(4)
    actor = TemporalActor().eval()
    x = pack_observation(torch.randn(3,51,45),torch.ones(3,51),terrain_channels(torch.randn(3,630)))
    traced = torch.jit.trace(actor,x[:1])
    assert torch.allclose(traced(x),actor(x),atol=1e-6)
    critic = TemporalCritic(111)
    z = torch.cat([torch.randn(3,111),x],-1).requires_grad_(True)
    critic(z).sum().backward()
    assert z.grad[:,111:].abs().sum() > 0 and torch.isfinite(z.grad).all()
    assert not ({id(p) for p in critic.parameters()} & {id(p) for p in actor.parameters()})


def reward_setup():
    _,names,default = robot_setup()
    fk = Go2FK(names,default)
    core = torch.zeros(1,34)
    core[:,3] = -1
    core[:,0] = -fk(core)[:,st.FEET].reshape(1,4,3)[...,2].min()+st.FOOT_RADIUS+.005
    s = fk(core)
    pose = torch.tensor([[-12.5,-14.,0.]])
    a = torch.zeros(1,12)
    consts = dict(default_q=default,action_scale=torch.ones(1,12)*.3,kp=torch.ones(12)*20,
                  kd=torch.ones(12),effort=torch.ones(12)*24,soft_limits=torch.tensor([-3.,3.]).repeat(1,12,1))
    memory = torch.zeros(1,28)
    contact = torch.zeros(1,17)
    contact[:,:4] = 1
    return s,pose,a,consts,memory,contact


def test_dynamic_reward_tracks_fast_command_and_allows_lift_and_moderate_pitch():
    s,pose,a,k,memory,contact = reward_setup()
    cfg,field = DynamicRewardCfg(),AtlasField()
    cmd = torch.tensor([[1.2,0.,0.]])
    s.requires_grad_(True)
    value,terms = dynamic_reward(s,pose,cmd,a,a,field,k,s.detach(),pose,memory,contact,cfg)
    value.sum().backward()
    assert s.grad[0,4] > 4 and torch.isfinite(s.grad).all()
    lifted = s.detach().clone()
    lifted[:,6] = .4
    _,new_terms = dynamic_reward(lifted,pose,cmd,a,a,field,k,s.detach(),pose,memory,contact,cfg)
    assert all(torch.equal(terms[key],new_terms[key]) for key in terms)
    tilted = s.detach().clone()
    tilted[:,1:4] = torch.tensor([math.sin(.15),0.,-math.cos(.15)])
    _,moderate = dynamic_reward(tilted,pose,cmd,a,a,field,k,s.detach(),pose,memory,contact,cfg)
    assert moderate["tilt"].item() == 0
    assert terms["foot_collision"].item() == 0
    fallen = s.detach().clone()
    fallen[:,1:4] = torch.tensor([math.sin(.8),0.,-math.cos(.8)])
    _,bad = dynamic_reward(fallen,pose,cmd,a,a,field,k,s.detach(),pose,memory,contact,cfg)
    assert bad["tilt"].item() < 0


def test_reward_memory_handles_partial_auto_resets_without_leaking_history():
    cfg = TemporalCommandCfg(resampling_time_range=(2.,5.))
    p = torch.randn(3,28)
    p[:,6],p[:,7] = 2.,100.
    state = torch.randn(3,70)
    actions,contact = torch.randn(3,12),torch.rand(3,17)
    new = advance_memory(p,state,actions,contact,torch.tensor([.02,0.,.02]),cfg)
    assert torch.equal(new[1,:10],p[1,:10])
    assert torch.equal(new[1,10:12],state[1,7:9])
    assert (new[1,12:] == 0).all()
    assert torch.equal(new[0,12:24],actions[0])


def test_world_model_cannot_predict_independent_feet_and_has_finite_bptt():
    from go2_supermimic.supermimic.dynamics_v2 import KinematicWorldModel
    from go2_supermimic.supermimic.velocity_v2 import TemporalImagination
    from go2_supermimic.supermimic.imagine import ImagineCfg
    _,names,default = robot_setup()
    s,pose,a,k,memory,contact = reward_setup()
    wm = KinematicWorldModel(names,default,hidden=(64,64))
    wm.out_norm.var.fill_(1e-4)
    actor = TemporalActor()
    critic = TemporalCritic(111)
    obs = pack_observation(torch.zeros(1,51,45),torch.ones(1,51),terrain_channels(torch.zeros(1,630)))
    cfg = TemporalCommandCfg(resampling_time_range=(2.,5.))
    consts = st.RobotConsts(k["default_q"].unsqueeze(0),k["action_scale"],k["kp"],k["kd"],k["effort"],k["soft_limits"])
    imag = TemporalImagination(ImagineCfg(horizon=2),consts,cfg,51,"cpu",(),AtlasField())
    memory[:,:3],memory[:,3:6],memory[:,6],memory[:,8:10] = torch.tensor([.5,0.,0.]),torch.tensor([.5,0.,0.]),3.,pose[:,:2]
    seed = dict(s=s,pose=pose,obs=obs,gen=memory,a_prev=a,xi=torch.zeros(1,4),enc_bias=a,env=torch.zeros(1,dtype=torch.long))
    objective,_ = imag.rollout(wm,actor,critic,seed)
    objective.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())
    assert sum(float(p.grad.abs().sum()) for p in actor.parameters() if p.grad is not None) > 0
    pred,_ = wm(s,a,a,torch.zeros(1,4),torch.zeros(1,630))
    assert torch.equal(pred,wm.fk(pred[:,:34]))


def test_sparse_profile_query_preserves_dense_heights_and_gradients_at_edges():
    from go2_supermimic.env.velocity_terrain import KINDS, ROWS, SIZE
    field = AtlasField(42,1.)
    queries = []
    for r,row in enumerate(field.profiles):
        for c,profile in enumerate(row):
            for x0,x1,_,_ in profile:
                for x in (float(x0)-.001,float(x0)+.0005,(float(x0)+float(x1))/2,float(x1)-.0005):
                    queries.append([x+r*SIZE[0]-ROWS*SIZE[0]/2,c*SIZE[1]-len(KINDS)*SIZE[1]/2+2.])
    xy = torch.tensor(queries,requires_grad=True)
    u,v = xy[:,0]+ROWS*SIZE[0]/2,xy[:,1]+len(KINDS)*SIZE[1]/2
    row = (u/SIZE[0]).floor().long().clamp(0,ROWS-1)
    col = (v/SIZE[1]).floor().long().clamp(0,len(KINDS)-1)
    x = (u-row*SIZE[0]).clamp(0,SIZE[0]-1e-5).unsqueeze(-1)
    p = field.table[row,col]
    left,right,z0,z1 = p.unbind(-1)
    weights = ((x-left)/.003+.5).clamp(0,1)-((x-right)/.003+.5).clamp(0,1)
    dense = (weights*(z0+((x-left)/(right-left).clamp(min=1e-6)).clamp(0,1)*(z1-z0))).sum(-1)
    sparse = field.sample(xy)
    assert torch.allclose(sparse,dense,atol=1e-6)
    a = torch.autograd.grad(sparse.sum(),xy,retain_graph=True)[0]
    b = torch.autograd.grad(dense.sum(),xy)[0]
    assert torch.allclose(a,b,atol=2e-5), (a-b).abs().max()


def test_resume_rejects_old_architecture_and_changed_reward(tmp_path):
    from types import SimpleNamespace
    import pytest
    from go2_supermimic.supermimic.train import Trainer
    from go2_supermimic.supermimic.temporal import ARCHITECTURE
    from go2_supermimic.env.velocity_v2 import REWARD_VERSION
    trainer = Trainer.__new__(Trainer)
    trainer.dev,trainer.velocity_task,trainer.temporal_task = "cpu",True,True
    trainer.architecture,trainer.reward_version = ARCHITECTURE,REWARD_VERSION
    trainer.field = SimpleNamespace(identity="map-a")
    trainer.cfg = SimpleNamespace(velocity_reward={})
    path = tmp_path/"bad.pt"
    torch.save(dict(architecture="velocity-terrain-encoder-v1",terrain_identity="map-a"),path)
    with pytest.raises(ValueError,match="identity"):
        trainer.load(str(path))
    torch.save(dict(architecture=ARCHITECTURE,terrain_identity="map-a",reward_version=REWARD_VERSION,
                    cfg={"velocity_reward":{"tilt":123.}}),path)
    with pytest.raises(ValueError,match="Reward version/config"):
        trainer.load(str(path))
    from dataclasses import asdict
    trainer.env,trainer.history = SimpleNamespace(step_dt=.02),51
    trainer.term = SimpleNamespace(cfg=SimpleNamespace(reward=DynamicRewardCfg()))
    for dt,history in ((.01,51),(.02,5)):
        torch.save(dict(architecture=ARCHITECTURE,terrain_identity="map-a",reward_version=REWARD_VERSION,
                        cfg={"velocity_reward":{}},reward_config=asdict(trainer.term.cfg.reward),
                        control_dt=dt,actor_history=history),path)
        with pytest.raises(ValueError,match="Control period/history"):
            trainer.load(str(path))


def test_sampling_driver_remembers_executed_action_in_its_own_joint_contract():
    from types import SimpleNamespace
    from go2_supermimic.supermimic.driver import MoeCtsDriver, ACTION_SCALE
    driver = MoeCtsDriver.__new__(MoeCtsDriver)
    driver.idx = torch.tensor([3,4,5,0,1,2,9,10,11,6,7,8])
    driver.default = torch.linspace(-.2,.3,12)
    driver.our_scale = torch.linspace(.2,.4,12)
    our_default = torch.linspace(-.1,.4,12).repeat(2,1)
    driver.robot = SimpleNamespace(data=SimpleNamespace(default_joint_pos=our_default))
    executed = torch.randn(2,12)
    driver.observe_executed_action(executed)
    reconstructed = driver.default+ACTION_SCALE*driver.last
    assert torch.allclose(reconstructed,(our_default+driver.our_scale*executed)[:,driver.idx],atol=1e-7)


def test_actor_uses_full_joint_target_range_and_keeps_neutral_pose():
    default = torch.linspace(-.3,.3,12)
    scale = torch.ones(12)*.25
    limits = torch.stack([default-1.,default+2.],-1)
    actor = TemporalActor(default_q=default,action_scale=scale,soft_limits=limits)
    obs = pack_observation(torch.zeros(2,51,45),torch.ones(2,51),terrain_channels(torch.zeros(2,630)))
    with torch.no_grad():
        actor.net[-1].weight.zero_();actor.net[-1].bias.zero_()
        assert actor(obs).abs().max() < 1e-6
        actor.net[-1].bias.fill_(5.)
        action = actor(obs)
        target = default+scale*action
        assert (target <= limits[:,1]+1e-6).all() and (target >= limits[:,0]-1e-6).all()
        assert action.min() > 1.  # A learned leg lift is not clipped to a 0.25 rad offset.
        actor.net[-1].bias.fill_(-5.)
        target = default+scale*actor(obs)
        assert (target <= limits[:,1]+1e-6).all() and (target >= limits[:,0]-1e-6).all()
