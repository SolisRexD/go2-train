"""Temporal locomotion task with replayable reward memory and contact labels."""
from dataclasses import dataclass, field as dataclass_field
import math

import torch
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from go2_supermimic.env.velocity import VelocityCommand, VelocityCommandCfg, advance_command, velocity_env_cfg
from go2_supermimic.supermimic import state as st
from go2_supermimic.supermimic.kinematics import body_to_yaw
from go2_supermimic.supermimic.temporal import HISTORY, terrain_channels

TASK = "Go2-Velocity-Terrain-v2"
GEN_DIM = 28  # command10, low-pass angular velocity2, older action12, support4
CONTACT_DIM = 17  # support4, touchdown4, normal force4/40N, tangent force4/40N, body contact1
REWARD_VERSION = "velocity-dynamic-contact-v2"


@dataclass
class DynamicRewardCfg:
    xy: float = 2.0
    yaw: float = 1.0
    tilt: float = 1.0
    vibration: float = .02
    angular_limit: float = .02
    foot_collision: float = 15.0
    leg_collision: float = 20.0
    body_collision: float = 25.0
    slip: float = .08
    impact: float = .02
    contact_side: float = .03
    nonfoot_contact: float = .5
    action_rate: float = .005
    action_acceleration: float = .001
    joint_limit: float = 2.0
    effort: float = .01
    motor_limit: float = .1
    stand_pose: float = .05
    roll_margin: float = math.radians(8)
    pitch_margin: float = math.radians(12)
    roll_max: float = math.radians(20)
    pitch_max: float = math.radians(30)
    contact_tolerance: float = .004
    xy_scale: float = .4
    yaw_scale: float = .5
    vibration_margin: float = .5
    angular_speed_margin: float = 3.
    slip_speed_scale: float = .25
    impact_force_margin: float = 3.  # normalized by 40 N
    tangent_force_margin: float = .5  # normalized by 40 N
    action_rate_margin: float = .1  # change per 20 ms
    action_acceleration_margin: float = .2  # second difference per (20 ms)^2
    angular_filter_tau: float = .10
    fall_cost: float = 8.0  # cost per event, not reward density


def advance_memory(packed, state, previous_action, contact, dt, cfg):
    command = advance_command(packed[:, :10], dt, cfg)
    dt = torch.as_tensor(dt, device=state.device).expand(len(state)).unsqueeze(-1)
    alpha = torch.exp(-dt/cfg.reward.angular_filter_tau)
    low = alpha*packed[:, 10:12] + (1-alpha)*state[:, 7:9]
    low = torch.where(dt > 0, low, state[:, 7:9])
    old_action = torch.where(dt > 0, previous_action, torch.zeros_like(previous_action))
    support = torch.where(dt > 0, contact[:, :4], torch.zeros_like(contact[:, :4]))
    return torch.cat([command, low, old_action, support], -1)


def surface_normal(field, xy):
    dx, dy = xy.new_tensor([.02, 0.]), xy.new_tensor([0., .02])
    # Bounded secants at edges are a support-plane proxy, not riser normals.
    sx = ((field.sample(xy+dx)-field.sample(xy-dx))/.04).clamp(-.7, .7)
    sy = ((field.sample(xy+dy)-field.sample(xy-dy))/.04).clamp(-.7, .7)
    n = torch.stack([-sx, -sy, torch.ones_like(sx)], -1)
    return n / n.norm(dim=-1, keepdim=True)


def read_contacts(env, previous_support, field):
    sensor = env.scene["feet_ground_contact"]
    if not hasattr(sensor, "_velocity_order"):
        names = sensor.primary_names
        sensor._velocity_order = [next(i for i, n in enumerate(names) if f"{leg}_foot_collision" in n)
                                  for leg in st.LEGS]
    order = sensor._velocity_order
    data = sensor.data
    forces = data.force[:, order]
    if data.force_history is not None:
        forces = data.force_history[:, order].mean(2)
    feet = st.limb_positions_w(env.scene["robot"])["feet"]
    normal = surface_normal(field, feet[..., :2])
    fn = (forces*normal).sum(-1).abs()
    ft = (forces.square().sum(-1)-fn.square()).clamp(min=0).sqrt()
    support = (fn > 2.).float()
    touchdown = support*(1-previous_support)
    body = env.scene["nonfoot_ground_contact"].data
    body_force = body.force_history if body.force_history is not None else body.force.unsqueeze(2)
    collision = (body_force.norm(dim=-1).amax((1, 2)) > 2.).float().unsqueeze(-1)
    return torch.cat([support, touchdown, fn/40., ft/40., collision], -1)


def dynamic_reward(s, pose, cmd, action, previous_action, field, consts,
                   previous_state, previous_pose, memory, contact, cfg, dt=.02):
    """Shared geometry/contact reward density; contact labels vs predictions are explicit."""
    limbs = st.limb_points_world(s, pose)
    feet, knees, hips = limbs["feet"], limbs["knees"], limbs["hips"]
    old_feet = st.limb_points_world(previous_state, previous_pose)["feet"]
    foot_velocity = (feet-old_feet)/dt
    offsets = feet.new_tensor([[0, 0], [.022, 0], [-.022, 0], [0, .022], [0, -.022]])
    ground = field.sample(feet[..., :2].unsqueeze(-2)+offsets).amax(-1)
    clearance = feet[..., 2]-ground-st.FOOT_RADIUS
    # Sweep the actual transition; this penalizes clipping an edge, not low stance feet.
    blend = feet.new_tensor([.25, .5, .75]).view(1, 1, 3, 1)
    sweep = old_feet.unsqueeze(2)*(1-blend)+feet.unsqueeze(2)*blend
    sweep_ground = field.sample(sweep[..., :2].unsqueeze(-2)+offsets).amax(-1)
    sweep_bad = (sweep_ground+st.FOOT_RADIUS-sweep[..., 2]-cfg.contact_tolerance).clamp(min=0).amax(-1)
    foot_bad = torch.maximum((-clearance-cfg.contact_tolerance).clamp(min=0), sweep_bad)
    # Sample both leg segments; leave the lower calf's legitimate foot support out.
    t = feet.new_tensor([0., .25, .5, .75]).view(1, 1, 4, 1)
    leg = torch.cat([hips.unsqueeze(2)*(1-t)+knees.unsqueeze(2)*t,
                     knees.unsqueeze(2)*(1-t)+feet.unsqueeze(2)*t], 2)
    leg_bad = (field.sample(leg[..., :2])+.015-leg[..., 2]-cfg.contact_tolerance).clamp(min=0)
    # Underside corners, midpoints and front/head region (geometric proxy).
    body_points = s.new_tensor([[x, y, -.057] for x in (-.1881, 0., .1881) for y in (-.04675, 0., .04675)]
                               + [[.293, 0., -.107]])
    rel = torch.einsum("bij,kj->bki", body_to_yaw(s[:, st.GRAV]), body_points)
    c, sn = pose[:, 2:3].cos(), pose[:, 2:3].sin()
    bx = pose[:, :1]+c*rel[..., 0]-sn*rel[..., 1]
    by = pose[:, 1:2]+sn*rel[..., 0]+c*rel[..., 1]
    body_bad = (field.sample(torch.stack([bx, by], -1))+.015-(s[:, :1]+rel[..., 2])).clamp(min=0)
    # Wider bounded margins over uneven support; no instantaneous riser-normal target.
    local_ground = field.sample(feet[..., :2])
    relief = (local_ground.amax(-1)-local_ground.amin(-1)).clamp(0, .2)/.2
    roll = torch.atan2(-s[:, 2], -s[:, 3]).abs()
    pitch = torch.atan2(s[:, 1], (s[:, 2:4].square().sum(-1)+1e-8).sqrt()).abs()
    tilt = (roll-(cfg.roll_margin+relief*(cfg.roll_max-cfg.roll_margin))).clamp(min=0).square()
    tilt += (pitch-(cfg.pitch_margin+relief*(cfg.pitch_max-cfg.pitch_margin))).clamp(min=0).square()
    ph = lambda x: (1+x.square()).sqrt()-1
    q = s[:, st.Q]+consts["default_q"]
    target = consts["default_q"]+action*consts["action_scale"]
    raw_tau = consts["kp"]*(target-q)-consts["kd"]*s[:, st.QD]
    tau = raw_tau.clamp(-consts["effort"], consts["effort"])
    limits = consts["soft_limits"]
    normal = surface_normal(field, feet[..., :2])
    normal_velocity = (foot_velocity*normal).sum(-1)
    tangent_velocity = foot_velocity-normal_velocity.unsqueeze(-1)*normal
    stopped = torch.exp(-cmd.square().sum(-1)/.04 - s[:, 4:6].square().sum(-1)/.04)
    terms = {
        "track_xy": cfg.xy*(ph(cmd[:, :2]/cfg.xy_scale)-ph((s[:, 4:6]-cmd[:, :2])/cfg.xy_scale)).sum(-1),
        "track_yaw": cfg.yaw*(ph(cmd[:, 2]/cfg.yaw_scale)-ph((s[:, 9]-cmd[:, 2])/cfg.yaw_scale)),
        "tilt": -cfg.tilt*tilt,
        "vibration": -cfg.vibration*((s[:, 7:9]-memory[:, 10:12]).abs()-cfg.vibration_margin).clamp(min=0).square().sum(-1),
        "angular_limit": -cfg.angular_limit*(s[:, 7:9].abs()-cfg.angular_speed_margin).clamp(min=0).square().sum(-1),
        "foot_collision": -cfg.foot_collision*foot_bad.mean(-1),
        "leg_collision": -cfg.leg_collision*leg_bad.mean((1, 2)),
        "body_collision": -cfg.body_collision*body_bad.amax(-1),
        "slip": -cfg.slip*(contact[:, :4]*ph(tangent_velocity/cfg.slip_speed_scale).sum(-1)).mean(-1),
        "impact": -cfg.impact*(contact[:, 4:8]*(contact[:, 8:12]-cfg.impact_force_margin).clamp(min=0).square()).mean(-1),
        "contact_side": -cfg.contact_side*(contact[:, 12:16]-cfg.tangent_force_margin).clamp(min=0).mean(-1),
        "nonfoot_contact": -cfg.nonfoot_contact*contact[:, 16],
        "action_rate": -cfg.action_rate*((action-previous_action).abs()*(.02/dt)-cfg.action_rate_margin).clamp(min=0).square().sum(-1),
        "action_acceleration": -cfg.action_acceleration*((action-2*previous_action+memory[:, 12:24]).abs()*(.02/dt)**2-cfg.action_acceleration_margin).clamp(min=0).square().sum(-1),
        "joint_limit": -cfg.joint_limit*((limits[..., 0]-q).clamp(min=0)+(q-limits[..., 1]).clamp(min=0)).sum(-1),
        "effort": -cfg.effort*(tau/consts["effort"]).square().mean(-1),
        "motor_limit": -cfg.motor_limit*((raw_tau.abs()/consts["effort"]-1).clamp(min=0).square().mean(-1)
                         +(s[:, st.QD].abs()/s.new_tensor([30.1, 30.1, 20.07]*4)-1).clamp(min=0).square().mean(-1)),
        "stand_pose": -cfg.stand_pose*s[:, st.Q].square().mean(-1)*stopped,
    }
    return sum(terms.values()), terms


class TemporalCommand(VelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.packed = torch.cat([self.packed, torch.zeros(self.num_envs, GEN_DIM-10, device=self.device)], -1)
        self.last_contact = torch.zeros(self.num_envs, CONTACT_DIM, device=self.device)
        self.last_reward_terms = {}

    def reset(self, env_ids):
        # Base reset assumes the 10-dimensional v1 command packet.
        from mjlab.managers.command_manager import CommandTerm
        extras = CommandTerm.reset(self, env_ids)
        self.packed[env_ids, :7] = 0
        self.packed[env_ids, 8:10] = self._env.scene.env_origins[env_ids, :2]
        self.packed[env_ids, :10] = advance_command(self.packed[env_ids, :10], .02, self.cfg)
        self.packed[env_ids, :3] = 0
        self.packed[env_ids, 10:] = 0
        return extras

    def compute(self, dt, env_ids=None):
        self._update_metrics()
        ids = slice(None) if env_ids is None else env_ids
        state = st.robot_state(self._env, self.height_field)
        self.packed[ids] = advance_memory(self.packed[ids], state[ids],
            self._env.action_manager.prev_action[ids], self.last_contact[ids], dt, self.cfg)
        if not hasattr(self, "previous_state"):
            self.previous_state = state.clone()
            self.previous_pose = st.planar_pose(self._env).clone()
        self.previous_state[ids] = state[ids]
        self.previous_pose[ids] = st.planar_pose(self._env)[ids]


@dataclass(kw_only=True)
class TemporalCommandCfg(VelocityCommandCfg):
    reward: DynamicRewardCfg = dataclass_field(default_factory=DynamicRewardCfg)

    def build(self, env):
        return TemporalCommand(self, env)


def history_mask(env):
    return (torch.arange(HISTORY, device=env.device)[None, :] >=
            (HISTORY-1-env.episode_length_buf[:, None])).float()


def terrain_observation(env):
    return terrain_channels(env.command_manager.get_term("velocity").scan()).flatten(1)


def physics_reward(env):
    term = env.command_manager.get_term("velocity")
    if not hasattr(term, "consts"):
        term.consts = vars(st.robot_consts(env))
    term.last_contact = read_contacts(env, term.packed[:, 24:28], term.height_field)
    value, term.last_reward_terms = dynamic_reward(st.robot_state(env, term.height_field), st.planar_pose(env),
        term.command, env.action_manager.action, env.action_manager.prev_action, term.height_field,
        term.consts, term.previous_state, term.previous_pose, term.packed, term.last_contact,
        term.cfg.reward, env.step_dt)
    return value


def temporal_env_cfg(play=False):
    cfg = velocity_env_cfg(play)
    cfg.commands = {"velocity": TemporalCommandCfg(resampling_time_range=(2., 5.))}
    group = cfg.observations["actor"]
    group.history_length = None
    group.terms.pop("height_scan")
    for term in group.terms.values():
        term.history_length = HISTORY
    group.terms["history_mask"] = ObservationTermCfg(func=history_mask)
    group.terms["terrain"] = ObservationTermCfg(func=terrain_observation)
    # Initial transect curriculum: approach obstacles, while commands still include stops/turns.
    cfg.events["reset_base"].params["pose_range"]["yaw"] = (-.25, .25)
    for sensor in cfg.scene.sensors:
        if sensor.name == "feet_ground_contact":
            sensor.history_length = cfg.decimation
    cfg.scene.sensors += (ContactSensorCfg(name="nonfoot_ground_contact",
        primary=ContactMatch(mode="geom", pattern=r".*_collision\d*", entity="robot",
                             exclude=(r".*_foot_collision",)),
        secondary=ContactMatch(mode="body", pattern="terrain"), fields=("found", "force"),
        reduce="netforce", history_length=cfg.decimation),)
    cfg.rewards["locomotion"] = RewardTermCfg(func=physics_reward, weight=1.)
    # Reward manager scales by dt: convert the event cost explicitly.
    cfg.rewards["terminated"].weight = -cfg.commands["velocity"].reward.fall_cost/(cfg.sim.mujoco.timestep*cfg.decimation)
    return cfg
