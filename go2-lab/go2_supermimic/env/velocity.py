"""Remote-command locomotion: no goal position, ball, or navigation reward."""
from dataclasses import dataclass

import torch
from mjlab.envs import mdp
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.tasks.velocity import mdp as vel_mdp

from go2_supermimic.env.env_cfg import go2_chase_env_cfg
from go2_supermimic.env.terrains import clean_look
from go2_supermimic.env.velocity_terrain import AtlasField, FlatField, KINDS, ProfileTerrainCfg, ROWS, SIZE
from go2_supermimic.supermimic import state as st

TASK = "Go2-Velocity-Terrain-v1"
GEN_DIM = 10  # current cmd3, requested cmd3, timer, RNG state, spawn center2


def advance_command(packed, dt, cfg):
    """Pure scheduler shared by simulation and imagination, including RNG state.

    A 20-bit integer LCG is exactly representable in the FP32 replay state.
    Uses no global random draws, so a replay seed reconstructs future commands.
    """
    dt = torch.as_tensor(dt, device=packed.device).expand(len(packed))
    current, requested = packed[:, :3], packed[:, 3:6]
    remaining = packed[:, 6] - dt
    rng = packed[:, 7].long()
    draws = []
    for _ in range(5):
        rng = (1664525 * rng + 1013904223) % (2**20)
        draws.append(rng.float() / (2**20))
    vx = cfg.vx[0] + draws[0]*(cfg.vx[1]-cfg.vx[0])
    vy = (2*draws[1]-1)*cfg.vy
    wz = (2*draws[2]-1)*cfg.wz
    mode = draws[3]
    # Explicit stop, turn-in-place, side-step; remainder general signed commands.
    vx = torch.where(mode < .40, 0., vx)
    vy = torch.where(mode < .28, 0., vy)
    wz = torch.where((mode < .15) | ((mode >= .28) & (mode < .40)), 0., wz)
    fresh = torch.stack([vx,vy,wz], -1)
    due = (remaining <= 0) & (dt > 0)
    requested = torch.where(due[:,None], fresh, requested)
    remaining = torch.where(due, cfg.hold[0]+draws[4]*(cfg.hold[1]-cfg.hold[0]), remaining)
    rng_state = torch.where(due, rng.float(), packed[:,7])
    max_delta = dt[:,None] * torch.tensor(cfg.acceleration, device=packed.device)
    current = current + torch.maximum(torch.minimum(requested-current, max_delta), -max_delta)
    return torch.cat([current, requested, remaining[:,None], rng_state[:,None], packed[:,8:10]], -1)


class VelocityCommand(CommandTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.height_field = (FlatField() if cfg.terrain_mode == "flat" else
                             AtlasField(cfg.terrain_seed, cfg.difficulty, self.device))
        self.packed = torch.zeros(self.num_envs, GEN_DIM, device=self.device)
        self.packed[:,7] = torch.randint(0, 2**20, (self.num_envs,), device=self.device).float()
        self.obstacle_layout = None
        for name in ("velocity_error", "yaw_error", "roll_pitch_rate"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def command(self):
        return self.packed[:, :3]

    def pack(self):
        return self.packed.clone()

    def reset(self, env_ids):
        extras = super().reset(env_ids)
        self.packed[env_ids,:7] = 0
        self.packed[env_ids,8:10] = self._env.scene.env_origins[env_ids,:2]
        self.packed[env_ids] = advance_command(self.packed[env_ids], .02, self.cfg)
        self.packed[env_ids,:3] = 0  # start smoothly from rest
        return extras

    def compute(self, dt, env_ids=None):
        self._update_metrics()
        if env_ids is None:
            self.packed = advance_command(self.packed, dt, self.cfg)
        else:
            self.packed[env_ids] = advance_command(self.packed[env_ids], dt, self.cfg)
        # Called after the completed physics transition and during reset: these
        # become the previous physical state for the next transition's reward.
        self.previous_state = st.robot_state(self._env,self.height_field).clone()
        self.previous_pose = st.planar_pose(self._env).clone()

    def _update_command(self, env_ids):
        pass

    def _resample_command(self, env_ids):
        pass  # all schedule state is in packed, not CommandTerm.time_left

    def _update_metrics(self):
        d = self.robot.data
        v = st.yaw_rotate_inverse(d.root_link_lin_vel_w, d.heading_w)
        n = max(1, self._env.max_episode_length)
        self.metrics["velocity_error"] += (v[:,:2]-self.command[:,:2]).norm(dim=-1)/n
        self.metrics["yaw_error"] += (d.root_link_ang_vel_b[:,2]-self.command[:,2]).abs()/n
        self.metrics["roll_pitch_rate"] += d.root_link_ang_vel_b[:,:2].norm(dim=-1)/n

    def scan(self):
        d = self.robot.data
        return d.root_link_pos_w[:,2:3] + self.height_field.relief(d.root_link_pos_w[:,:2], d.heading_w)


@dataclass(kw_only=True)
class VelocityCommandCfg(CommandTermCfg):
    terrain_mode: str = "atlas"
    terrain_seed: int = 42
    difficulty: float = .25
    vx: tuple[float,float] = (-.6, 1.2)
    vy: float = .4
    wz: float = 1.
    hold: tuple[float,float] = (2., 5.)
    acceleration: tuple[float,float,float] = (.6, .5, 1.5)

    def build(self, env):
        return VelocityCommand(self, env)


def reward_density(s, pose, cmd, action, previous_action, field, consts, previous_state=None, previous_pose=None):
    """Shared analytic reward. Contact quantities are geometric/PD proxies.

    Actual force, slip and motor calibration remain separate evaluation metrics;
    no gait clock or fixed leg sequence is imposed here.
    """
    limbs = st.limb_points_world(s, pose)  # world datum for this task
    feet, knees = limbs["feet"], limbs["knees"]
    offsets = feet.new_tensor([[0,0],[.022,0],[-.022,0],[0,.022],[0,-.022]])
    foot_ground = field.sample(feet[...,:2].unsqueeze(-2)+offsets)
    support = foot_ground.amax(-1)
    clearance = feet[...,2] - support - st.FOOT_RADIUS
    knee_clearance = knees[...,2] - field.sample(knees[...,:2]) - .025
    body_ground = field.sample(pose[:,:2])
    g = s[:,st.GRAV]
    q = s[:,st.Q] + consts["default_q"]
    target = consts["default_q"] + action*consts["action_scale"]
    tau = (consts["kp"]*(target-q)-consts["kd"]*s[:,st.QD]).clamp(-consts["effort"],consts["effort"])
    limits = consts["soft_limits"]
    v_error = (s[:,4:6]-cmd[:,:2]).square().sum(-1)
    w_error = (s[:,9]-cmd[:,2]).square()
    terms = {
        "track_xy": 2.*(torch.exp(-v_error/.4**2)-torch.exp(-cmd[:,:2].square().sum(-1)/.4**2)),
        "track_yaw": torch.exp(-w_error/.5**2)-torch.exp(-cmd[:,2].square()/.5**2),
        "tilt": -.5*g[:,:2].square().sum(-1),
        "tilt_rate": -.03*s[:,7:9].square().sum(-1),
        "vertical_speed": -.1*s[:,6].square(),
        "foot_penetration": -20.*(-clearance).clamp(min=0).mean(-1),
        "knee_penetration": -30.*(-knee_clearance).clamp(min=0).mean(-1),
        "low_body": -15.*(.16-(s[:,0]-body_ground)).clamp(min=0),
        "action_rate": -.02*(action-previous_action).square().sum(-1),
        "joint_speed": -.0002*s[:,st.QD].square().sum(-1),
        "joint_limits": -2.*((limits[...,0]-q).clamp(min=0)+(q-limits[...,1]).clamp(min=0)).sum(-1),
        "effort": -2e-5*tau.square().sum(-1),
        "stand_pose": -.1*s[:,st.Q].square().sum(-1)*(cmd.square().sum(-1)<.01),
    }
    if previous_state is not None:
        previous_feet = st.limb_points_world(previous_state,previous_pose)["feet"]
        foot_speed_xy = (feet[...,:2]-previous_feet[...,:2])/.02
        # Near-ground slip proxy, not a force-based contact measurement.
        support_weight = torch.exp(-(clearance/.015).square())
        terms["foot_slip"] = -.04*(support_weight*foot_speed_xy.square().sum(-1)).mean(-1)
    return sum(terms.values()), terms


def physics_reward(env):
    term = env.command_manager.get_term("velocity")
    if not hasattr(term,"consts"):
        c = st.robot_consts(env)
        term.consts = vars(c)
    return reward_density(st.robot_state(env,term.height_field),st.planar_pose(env),term.command,
                          env.action_manager.action,env.action_manager.prev_action,term.height_field,term.consts,
                          term.previous_state,term.previous_pose)[0]


def scan_obs(env):
    return env.command_manager.get_term("velocity").scan()


def outside_tile(xy,center):
    delta = xy-center
    return (delta[:,0] < -.6) | (delta[:,0] > SIZE[0]-1.4) | (delta[:,1].abs() > SIZE[1]/2-.4)


def out_of_tile(env):
    term = env.command_manager.get_term("velocity")
    return outside_tile(env.scene["robot"].data.root_link_pos_w[:,:2],term.packed[:,8:10])


def refreshed_fall_check(env,limit_angle):
    # mjlab 1.6 otherwise checks reward/termination using kinematics from before
    # the final integration substep. SuperMimic state targets are post-forward.
    # Refresh once, in this task's first state-dependent termination term, so
    # fall/boundary checks and shared rewards use the same state as imagination.
    env.sim.forward()
    return vel_mdp.bad_orientation(env,limit_angle=limit_angle)


def velocity_env_cfg(play=False):
    cfg = go2_chase_env_cfg(play=play, terrain=True)
    cfg.commands = {"velocity": VelocityCommandCfg(resampling_time_range=(2.,5.))}
    cfg.scene.terrain = clean_look(TerrainEntityCfg(terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(seed=42,size=SIZE,num_rows=ROWS,num_cols=len(KINDS),
            curriculum=True,difficulty_range=(0.,.25),border_width=0.,color_scheme="none",
            sub_terrains={kind: ProfileTerrainCfg(kind=kind) for kind in KINDS})))
    terms = cfg.observations["actor"].terms
    terms.pop("target")
    scan = terms.pop("height_scan")
    terms["velocity"] = ObservationTermCfg(func=vel_mdp.generated_commands,params={"command_name":"velocity"})
    scan.func, scan.params = scan_obs, {}
    terms["height_scan"] = scan
    cfg.curriculum = {}
    cfg.episode_length_s = 12.
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-.1,.1),"y":(-.3,.3),"z":(.01,.03),"yaw":(-3.14159,3.14159)}
    cfg.events["reset_base"].params["velocity_range"] = {}
    cfg.terminations["tile_boundary"] = TerminationTermCfg(func=out_of_tile,time_out=True)
    cfg.terminations["fell_over"].func = refreshed_fall_check
    cfg.rewards = {"locomotion": RewardTermCfg(func=physics_reward,weight=1.),
                   "terminated":RewardTermCfg(func=mdp.is_terminated,weight=-200.)}
    return cfg
