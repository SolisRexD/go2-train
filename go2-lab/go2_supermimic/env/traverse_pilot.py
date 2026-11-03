"""T01 integration pilot, not the complete traverse-v1 task or hardware policy.

Keep the pretrained terrain actor's 735D layout; its target slot holds a fixed
goal. Simulator terrain/goal observations still require a real sensor adapter.
Reward density below is shared by physics logging and SuperMimic imagination.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from mjlab.envs import mdp
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.terrain_generator import (
    SubTerrainCfg, TerrainGeneratorCfg, TerrainGeometry, TerrainOutput,
)
from mjlab.terrains.utils import make_plane

from go2_supermimic.env.env_cfg import go2_chase_env_cfg
from go2_supermimic.env.terrains import clean_look
from go2_supermimic.supermimic import state as st
from go2_supermimic.target import terrain as tr

TASK = "Go2-Traverse-Threshold-Pilot"
SPAWN_X = 0.5
THRESHOLD_X = 1.8
DEPTH = 0.08
HEIGHT = 0.04
WIDTH = 1.5
GOAL_OFFSET = 3.4
SPEED = 0.2


@dataclass(kw_only=True)
class ThresholdTerrainCfg(SubTerrainCfg):
    def function(self, difficulty, spec, rng):
        del difficulty, rng
        body = spec.body("terrain")
        floor = make_plane(body, self.size, 0.0, center_zero=False)[0]
        threshold = body.add_geom(
            name="pilot_threshold", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=(THRESHOLD_X + DEPTH / 2, self.size[1] / 2, HEIGHT / 2),
            size=(DEPTH / 2, WIDTH / 2, HEIGHT / 2),
        )
        return TerrainOutput(
            origin=np.array([SPAWN_X, self.size[1] / 2, 0.0]),
            geometries=[TerrainGeometry(geom=floor, color=(.62, .62, .61, 1)),
                        TerrainGeometry(geom=threshold, color=(.9, .5, .1, 1))],
        )


def foot_side_risk(feet, center):
    """Smooth geometric proxy, NOT measured contact count; feet are world XYZ.

    Penalize a foot sphere near either vertical face, below the top clearance.
    Top support remains allowed. The same function runs in imagined trajectories.
    """
    x = feet[..., 0] - center[:, None, 0] - (THRESHOLD_X - SPAWN_X + DEPTH / 2)
    side = torch.exp(-((x.abs() - DEPTH / 2) / .045).square())
    low = torch.sigmoid((HEIGHT + st.FOOT_RADIUS - feet[..., 2]) / .008)
    inside_lane = torch.sigmoid((WIDTH / 2 - (feet[..., 1] - center[:, None, 1]).abs()) / .02)
    return (side * low * inside_lane).mean(-1)


def reward_density(s, pose, center, action, previous_action, field=None):
    yaw = pose[:, 2]
    vx = yaw.cos() * s[:, 4] - yaw.sin() * s[:, 5]
    vy = yaw.sin() * s[:, 4] + yaw.cos() * s[:, 5]
    # A stationary robot gets zero velocity-tracking reward, not a survival bonus.
    velocity = torch.exp(-((vx - SPEED).square() + vy.square()) / .2**2)
    velocity = velocity - np.exp(-(SPEED / .2)**2)
    feet = st.limb_points_world(s, pose)["feet"]
    ground_z = tr.ground(pose[:, :2], field)
    feet = feet + torch.stack([torch.zeros_like(ground_z), torch.zeros_like(ground_z), ground_z], -1)[:, None]
    terms = {
        "velocity": 2.0 * velocity,
        "heading": -.4 * (1 - yaw.cos()),
        "foot_side_risk": -3.0 * foot_side_risk(feet, center),
        "lane": -2.0 * (pose[:, 1] - center[:, 1]).square(),
        "tilt": -.3 * s[:, st.GRAV][:, :2].square().sum(-1),
        "tilt_rate": -.1 * s[:, st.W_B][:, :2].square().sum(-1),
        "action_rate": -.05 * (action - previous_action).square().mean(-1),
        "low_body": -10.0 * (.18 - s[:, 0]).clamp(min=0),
    }
    return sum(terms.values()), terms


def physics_reward(env):
    term = env.command_manager.get_term("target")
    return reward_density(st.robot_state(env, term.height_field), st.planar_pose(env),
                          term.gen.center, env.action_manager.action,
                          env.action_manager.prev_action, term.height_field)[0]


def threshold_pilot_cfg(play=False):
    cfg = go2_chase_env_cfg(play=play, terrain=True)
    cfg.scene.terrain = clean_look(TerrainEntityCfg(
        terrain_type="generator", terrain_generator=TerrainGeneratorCfg(
            seed=7, size=(4.5, WIDTH), num_rows=1, num_cols=1,
            border_width=3.0, curriculum=False, color_scheme="none", add_lights=False,
            sub_terrains={"threshold": ThresholdTerrainCfg()},
        ),
    ))
    target = cfg.commands["target"]
    target.target.traverse_pilot = True
    target.mode_probs = (1.0, 0.0, 0.0)
    target.kind_curriculum = False
    target.target.arena_radius = 4.5
    cfg.curriculum = {}
    cfg.episode_length_s = 20.0
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-.05, .05), "y": (-.03, .03), "z": (.01, .03), "yaw": (-.05, .05),
    }
    cfg.rewards = {
        "pilot": RewardTermCfg(func=physics_reward, weight=1.0),
        # Same dt-scaled fall penalty as the terrain baseline/imagination.
        "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-600.0),
    }
    return cfg
