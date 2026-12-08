"""Contracts for velocity semantics, sensing and the differentiable task."""
import numpy as np
import torch
import mujoco

from go2_supermimic.env.velocity import VelocityCommandCfg, advance_command, reward_density
from go2_supermimic.env.velocity_terrain import AtlasField, KINDS, ROWS, SIZE, SCAN_POINTS, ProfileTerrainCfg
from go2_supermimic.supermimic.velocity import VelocityActor
from go2_supermimic.supermimic import state as st


def test_command_replay_determinism_and_acceleration():
    cfg = VelocityCommandCfg(resampling_time_range=(2,5))
    x = torch.zeros(32,10)
    x[:,7] = torch.arange(32)+101
    seq = []
    for _ in range(270):
        y = advance_command(x,.02,cfg)
        assert ((y[:,:3]-x[:,:3]).abs() <= torch.tensor(cfg.acceleration)*.02+1e-6).all()
        x = y
        seq.append(x.clone())
    replay = seq[150].clone()
    torch.manual_seed(987)
    for i in range(151,270):
        replay = advance_command(replay,.02,cfg)
        assert torch.equal(replay,seq[i])
    unchanged = advance_command(replay,0.,cfg)
    assert torch.equal(unchanged,replay)


def test_collision_matches_all_profile_families():
    field = AtlasField(seed=19,difficulty=1.)
    for row in range(ROWS):
        for col,kind in enumerate(KINDS):
            spec = mujoco.MjSpec()
            spec.worldbody.add_body(name="terrain")
            ProfileTerrainCfg(kind=kind,seed=19,size=SIZE).function(row/(ROWS-1),spec,np.random.default_rng(0))
            model = spec.compile()
            data = mujoco.MjData(model)
            mujoco.mj_forward(model,data)
            for x0,x1,z0,z1 in field.profiles[row][col]:
                x = (float(x0)+float(x1))/2
                expected = (float(z0)+float(z1))/2
                gid = np.zeros(1,np.int32)
                dist = mujoco.mj_ray(model,data,np.array([x,2.,3.]),np.array([0.,0.,-1.]),None,1,-1,gid)
                assert abs((3-dist)-expected) < 3e-5, (kind,x,dist,expected)
                world = torch.tensor([[x+row*SIZE[0]-ROWS*SIZE[0]/2,col*SIZE[1]-len(KINDS)*SIZE[1]/2+2.]])
                assert abs(field.sample(world).item()-expected) < 3e-5


def test_gap_extrema_survive_scan_and_map_is_immutable():
    field = AtlasField(seed=42,difficulty=1.)
    row,col = 0,KINDS.index("gap")
    gap = next(p for p in field.profiles[row][col] if p[2]<0)
    xy = torch.tensor([[(gap[0]+gap[1])/2-ROWS*SIZE[0]/2,col*SIZE[1]-len(KINDS)*SIZE[1]/2+2.]])
    relief = field.relief(xy,torch.zeros(1))
    assert relief.shape == (1,SCAN_POINTS)
    assert relief.max() > .02  # negative features were not filled with a plane
    assert torch.equal(relief,AtlasField(42,1.).relief(xy,torch.zeros(1)))
    assert field.identity != AtlasField(43,1.).identity


def test_new_actor_has_command_and_terrain_gradients():
    torch.manual_seed(2)
    actor = VelocityActor()
    x = torch.randn(2,(45+SCAN_POINTS)*5,requires_grad=True)
    a = actor(x)
    a.square().sum().backward()
    assert a.shape == (2,12) and (a.abs() <= 1).all()
    assert x.grad[:,210:225].abs().sum() > 0
    assert x.grad[:,225:].abs().sum() > 0
    restored = VelocityActor()
    restored.load_state_dict(actor.state_dict())
    assert torch.equal(a,restored(x))


def test_velocity_reward_signed_command_and_gradients():
    field = AtlasField()
    s = torch.zeros(3,70)
    s[:,0],s[:,3] = .32,-1.
    s[:,4] = torch.tensor([.5,0.,-.5])
    s[:,st.FEET] = torch.tensor([0.,0.,-.298]*4)
    s[:,st.KNEES] = torch.tensor([0.,0.,-.15]*4)
    s.requires_grad_(True)
    pose = torch.tensor([[-12.5,-14.,0.]]).repeat(3,1)
    a = torch.zeros(3,12)
    consts = dict(default_q=a,action_scale=torch.ones_like(a),kp=torch.ones(12),
                  kd=torch.ones(12),effort=torch.ones(12)*20,soft_limits=torch.tensor([-3.,3.]).repeat(3,12,1))
    cmd = torch.tensor([[.5,0.,0.]]).repeat(3,1)
    reward,terms = reward_density(s,pose,cmd,a,a,field,consts)
    assert reward[0] > reward[1] > reward[2]
    reward.sum().backward()
    assert torch.isfinite(s.grad).all()
    assert s.grad[1,4] > 0  # a stationary robot receives a gradient toward requested motion


def test_state_height_uses_fixed_datum_and_history_order():
    field = AtlasField()
    assert (field.reference(torch.randn(4,2)) == 0).all()
    terms = st.OBS_TERMS[:-1]+(("velocity",3),("height_scan",SCAN_POINTS))
    frame = {name:torch.randn(2,dim) for name,dim in terms}
    hist = torch.zeros(2,5*sum(dim for _,dim in terms))
    for _ in range(5):
        hist = st.push_history(hist,frame,5,terms)
    expected = torch.cat([frame[name].repeat(1,5) for name,_ in terms],-1)
    assert torch.equal(hist,expected)


def test_imagined_reward_backpropagates_through_dynamics_and_stops_at_boundary():
    from go2_supermimic.supermimic.imagine import ImagineCfg
    from go2_supermimic.supermimic.velocity import VelocityImagination
    from go2_supermimic.env.velocity import outside_tile
    field = AtlasField()
    cfg = VelocityCommandCfg(resampling_time_range=(2,5))
    terms = st.OBS_TERMS[:-1]+(("velocity",3),("height_scan",SCAN_POINTS))
    consts = st.RobotConsts(torch.zeros(1,12),torch.ones(1,12),torch.ones(12),
                           torch.ones(12),torch.ones(12)*20,torch.tensor([-3.,3.]).repeat(1,12,1))
    imag = VelocityImagination(ImagineCfg(),consts,cfg,5,"cpu",terms,field)
    s = torch.zeros(1,70)
    s[:,0],s[:,3] = .32,-1.
    s[:,st.FEET] = torch.tensor([0.,0.,-.298]*4)
    s[:,st.KNEES] = torch.tensor([0.,0.,-.15]*4)
    pose = torch.tensor([[-12.5,-14.,0.]])
    packed = torch.zeros(1,10)
    packed[:,0],packed[:,3],packed[:,6],packed[:,8:10] = .5,.5,3.,pose[:,:2]
    a = torch.zeros(1,12,requires_grad=True)

    def actor(hist):
        return a

    def wm(state,action,previous,context,scan):
        result = state.clone()
        result[:,4:6] = action[:,:2]*.1
        return result,torch.cat([action[:,:2]*.002,torch.zeros(1,1)],-1)

    result = imag._step(s,pose,torch.zeros(1,12),torch.zeros(1,3375),packed,
                        torch.zeros(1,4),torch.zeros(1,12),vars(consts),
                        torch.full((1,),.02),actor,wm)
    result[5].sum().backward()
    assert torch.isfinite(a.grad).all() and a.grad[0,0] > 0
    assert not outside_tile(pose[:,:2],packed[:,8:10]).any()
    assert outside_tile(pose[:,:2]+torch.tensor([[0.,2.]]),packed[:,8:10]).all()


def test_gru_actor_memory_gradients_and_export():
    from go2_supermimic.supermimic.velocity import (
        VelocityActorGRU, build_velocity_actor, architecture)
    torch.manual_seed(3)
    terms = st.OBS_TERMS[:-1] + (("velocity", 3), ("height_scan", SCAN_POINTS))
    history = 6
    actor = VelocityActorGRU(history, terms, gru_hidden=32)
    x = torch.randn(2, (45 + SCAN_POINTS) * history, requires_grad=True)
    a = actor(x)
    assert a.shape == (2, 12) and (a.abs() <= 1).all()
    a.square().sum().backward()
    frame = 45 + SCAN_POINTS
    # The newest frame (proprio block and terrain block) drives the output.
    assert x.grad[:, -frame:].abs().sum() > 0
    assert x.grad[:, :3].abs().sum() > 0
    # An older frame changes the output: the window really is memory, not padding.
    # The near-zero head init attenuates single-dim changes, so perturb a whole frame.
    y = x.clone()
    y[:, :frame] += 0.5
    assert (actor(y) - a).abs().max() > 1e-4
    restored = VelocityActorGRU(history, terms, gru_hidden=32)
    restored.load_state_dict(actor.state_dict())
    assert torch.equal(a, restored(x))
    scripted = torch.jit.trace(actor, x[:1])
    assert torch.allclose(scripted(x[:1]), a[:1], atol=1e-5)
    assert isinstance(build_velocity_actor(history, (64,), 32, terms), VelocityActorGRU)
    assert isinstance(build_velocity_actor(history, (64,), 0, terms), VelocityActor)
    assert architecture(32) == "velocity-terrain-gru-v2"
    assert architecture(0) == "velocity-terrain-encoder-v1"
