"""Seeded 2D sandbox with a bounded, streaming collision-tile pool.

One shared actor, world model and replay buffer learn all terrain families.
Coordinates identify terrain forever; recycling collision tiles never changes
the terrain function used by old replay samples or imagined trajectories.
"""

import math
import numpy as np
import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.envs import mdp

from go2_supermimic.env.env_cfg import go2_chase_env_cfg
from go2_supermimic.env.terrain_rewards import terrain_risk
from go2_supermimic.supermimic import state as st
from go2_supermimic.env.sandbox_world import (
    ProceduralField, TILE, RES, GRID, PLOT, HF_MIN, HF_SPAN, ENTRY,
    FAMILIES, PREFABS, WORLD_VERSION, coordinate_hash, spawn_pose, spawn_ground, initial_spawn_cell,
    BUILDING_SLOTS_PER_ENV, PREFAB_HALF, SITE_JITTER,
)

TASK = "Go2-Traverse-Sandbox"


def pool_entity(slots, building_slots):
    def spec_fn():
        spec = mujoco.MjSpec()
        initial = np.zeros((GRID, GRID), dtype=np.float32)
        initial[0, 0] = 1.  # Asset normalization is overwritten before physics starts.
        values = initial.ravel().tolist()
        for i in range(slots):
            hf = spec.add_hfield(name=f"hf{i}", nrow=GRID, ncol=GRID,
                                size=(TILE/2, TILE/2, HF_SPAN, .1), userdata=values)
            body = spec.worldbody.add_body(name=f"tile{i}", mocap=True, pos=(0,0,-20))
            body.add_geom(name=f"tile{i}", type=mujoco.mjtGeom.mjGEOM_HFIELD,
                          hfieldname=hf.name, rgba=(.39,.49,.29,1), contype=0, conaffinity=1)
        # Fixed templates: only mocap poses change during streaming. Buildings
        # have their own capacity, derived from density/spacing, not chunk count.
        for i in range(building_slots):
            for kind, prefab in enumerate(PREFABS):
                building = spec.worldbody.add_body(name=f"prefab{i}_{kind}", mocap=True, pos=(0,0,-20))
                for box in prefab:
                    building.add_geom(name=f"prefab{i}_{kind}_{box.name}",
                        type=mujoco.mjtGeom.mjGEOM_BOX, size=box.half, pos=box.center,
                        rgba=box.color, contype=0, conaffinity=1)
        return spec
    return EntityCfg(spec_fn=spec_fn)


def configure_pool(cfg, num_envs):
    # Fixed topology: enough slots for disjoint 3x3 neighborhoods of every robot.
    # OS-PORTABILITY: same model on Windows/Linux; only the tensor adapter differs.
    cfg.scene.entities["sandbox"] = pool_entity(9*num_envs, BUILDING_SLOTS_PER_ENV*num_envs)


def split_base_collision(spec_fn):
    """Partition robot collision boxes without changing their exterior or inertia.

    MuJoCo/Warp cap contacts for one hfield/geom pair at 50. Small adjoining
    boxes reduce the contact count, including long thighs in unusual poses.
    """
    def build():
        spec = spec_fn()
        for body in list(spec.bodies):
            for geom in list(body.geoms):
                if geom.type != mujoco.mjtGeom.mjGEOM_BOX or "collision" not in geom.name:
                    continue
                size, pos = np.array(geom.size), np.array(geom.pos)
                count = np.ceil(2*size/.06).astype(int).clip(min=1)
                segment = size/count
                rotation = np.zeros(9)
                mujoco.mju_quat2Mat(rotation, geom.quat)
                centers = [pos+rotation.reshape(3,3)@(-size+segment+2*segment*np.array(index))
                           for index in np.ndindex(*count)]
                geom.size, geom.pos = segment, centers[0]
                for i in range(1,len(centers)):
                    body.add_geom(name=f"{geom.name}{i}", type=geom.type,
                        size=segment, pos=centers[i], quat=geom.quat, group=geom.group,
                        contype=geom.contype, conaffinity=geom.conaffinity, condim=geom.condim,
                        friction=geom.friction, solref=geom.solref, solimp=geom.solimp, rgba=geom.rgba)
        return spec
    return build


class TileCache:
    def __init__(self, model, field, data=None, sim=None):
        self.model, self.field, self.data, self.sim = model, field, data, sim
        self.hids, self.mids, self.gids = [], [], []
        i = 0
        while mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_HFIELD, f"sandbox/hf{i}") >= 0:
            self.hids.append(model.hfield(f"sandbox/hf{i}").id)
            self.mids.append(model.body_mocapid[model.body(f"sandbox/tile{i}").id])
            self.gids.append(model.geom(f"sandbox/tile{i}").id)
            i += 1
        assert i, "Sandbox tile pool missing"
        self.building_mids = []
        slot = 0
        while mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"sandbox/prefab{slot}_0") >= 0:
            self.building_mids.append([model.body_mocapid[model.body(f"sandbox/prefab{slot}_{kind}").id]
                                       for kind in range(len(PREFABS))])
            slot += 1
        assert self.building_mids, "Sandbox building pool missing"
        self.collision_gids = self.gids + [g for g in range(model.ngeom)
            if (model.geom(g).name or "").startswith("sandbox/prefab")]
        self.mapping = {}
        self.building_mapping = {}
        self.buildings = {}
        self.poses = {}
        self.buildings_generated = self.buildings_recycled = 0
        self.generated = self.recycles = 0
        self.dirty = set()
        if sim is not None:
            import warp as wp
            from mujoco_warp._src.types import OverflowType
            self.gpu_heights = wp.to_torch(sim.wp_model.hfield_data)
            self.gpu_mocap = wp.to_torch(sim.wp_data.mocap_pos)
            self.gpu_quat = wp.to_torch(sim.wp_data.mocap_quat)
            self.gpu_overflow = wp.to_torch(sim.wp_data.overflow)
            self.hfield_overflow_flag = int(OverflowType.HFIELD)

    def clear(self):
        """A simulator reset parks all mocap bodies; reload terrain and buildings."""
        self.mapping.clear()
        self.building_mapping.clear()
        self.buildings.clear()
        self.poses.clear()

    def _place(self, mid, position, turn=0):
        angle = turn*math.pi/2
        quat = [math.cos(angle/2), 0, 0, math.sin(angle/2)]
        self.poses[mid] = (position, quat)
        if self.sim is None:
            self.data.mocap_pos[mid] = position
            self.data.mocap_quat[mid] = quat
        else:
            self.gpu_mocap[:, mid] = torch.tensor(position, device=self.gpu_mocap.device)
            self.gpu_quat[:, mid] = torch.tensor(quat, device=self.gpu_quat.device)

    def restore_worlds(self, env_ids):
        """mjlab resets mocap state per world, while this cache is shared globally."""
        if self.sim is None or not self.poses:
            return
        mids = torch.tensor(list(self.poses), device=self.gpu_mocap.device)
        positions, quats = zip(*self.poses.values())
        self.gpu_mocap[env_ids[:,None], mids[None,:]] = torch.tensor(positions, device=self.gpu_mocap.device)
        self.gpu_quat[env_ids[:,None], mids[None,:]] = torch.tensor(quats, device=self.gpu_quat.device)

    def _sync_buildings(self, tiles):
        candidates = set()
        for gx, gy in tiles:
            lo = np.ceil((np.array([gx,gy])*TILE-TILE/2-PREFAB_HALF-SITE_JITTER)/PLOT).astype(int)
            hi = np.floor((np.array([gx,gy])*TILE+TILE/2+PREFAB_HALF+SITE_JITTER)/PLOT).astype(int)
            candidates.update((x,y) for x in range(lo[0],hi[0]+1) for y in range(lo[1],hi[1]+1))
        keys = sorted(candidates)
        layouts = self.field.layout(torch.tensor(keys)).numpy()
        centers = np.array(sorted(tiles))*TILE
        needed = {}
        for key, row in zip(keys, layouts):
            # Load a whole template when it intersects any live chunk, including
            # buildings straddling a chunk boundary.
            intersects = np.any(np.all(np.abs(centers-row[:2]) <= TILE/2+PREFAB_HALF, axis=1))
            if row[5] and intersects:
                needed[key] = row
        assert len(needed) <= len(self.building_mids), "Building cache exhausted"
        for key in sorted(self.building_mapping.keys()-needed.keys()):
            slot = self.building_mapping.pop(key)
            self.buildings.pop(key)
            for mid in self.building_mids[slot]:
                self._place(mid, [0,0,-20])
            self.buildings_recycled += 1
        used = set(self.building_mapping.values())
        free = iter(i for i in range(len(self.building_mids)) if i not in used)
        for key in sorted(needed.keys()-self.building_mapping.keys()):
            slot, row = next(free), needed[key]
            self.building_mapping[key] = slot
            for mid in self.building_mids[slot]:
                self._place(mid, [0,0,-20])
            kind, turn = int(row[3]), int(row[4])
            self._place(self.building_mids[slot][kind], row[:3].tolist(), turn)
            self.buildings[key] = {"plot": list(key), "prefab": FAMILIES[kind],
                                   "position": row[:3].tolist(), "quarter_turns": turn}
            self.buildings_generated += 1

    def sync(self, positions):
        positions = np.asarray(positions).reshape(-1, 2)
        centers = np.floor((positions+TILE/2)/TILE).astype(int)
        required = {(int(x+dx), int(y+dy)) for x,y in centers for dx in (-1,0,1) for dy in (-1,0,1)}
        missing = required-self.mapping.keys()
        obsolete = sorted(self.mapping.keys()-required)
        if not missing and not obsolete:
            return
        assert len(required) <= len(self.hids), "Collision cache exhausted"
        for key in obsolete:
            self.mapping.pop(key)
            self.recycles += 1
        used = set(self.mapping.values())
        free = iter(i for i in range(len(self.hids)) if i not in used)
        for gx, gy in sorted(missing):
            slot = next(free)
            self.mapping[gx, gy] = slot
            hid, mid = self.hids[slot], self.mids[slot]
            heights = (self.field.tile(gx, gy).ravel()-HF_MIN)/HF_SPAN
            assert np.all((heights >= 0) & (heights <= 1)), "Noise exceeds fixed hfield vertical range"
            adr = self.model.hfield_adr[hid]
            self.model.hfield_data[adr:adr+len(heights)] = heights
            self._place(mid, [gx*TILE, gy*TILE, HF_MIN])
            if self.sim is not None:
                self.gpu_heights[adr:adr+len(heights)].copy_(torch.as_tensor(heights, device=self.gpu_heights.device))
            self.generated += 1
            self.dirty.add(hid)
        # Park slots that are no longer part of any robot's required neighborhood.
        active = set(self.mapping.values())
        for slot, mid in enumerate(self.mids):
            if slot not in active:
                self._place(mid, [0,0,-20])
        self._sync_buildings(required)
        if self.sim is not None:
            # The graph retains these arrays; update contents in place, then finish
            # uploads before the next captured simulation step reads the new tiles.
            torch.cuda.synchronize(self.gpu_heights.device)

    def stats(self):
        return {"seed": self.field.seed, "world_version": WORLD_VERSION, "active_tiles": len(self.mapping),
                "tile_pool_capacity": len(self.hids), "tiles_generated": self.generated,
                "tiles_recycled": self.recycles,
                "tile_coordinates": [list(k) for k in sorted(self.mapping)],
                "active_buildings": len(self.building_mapping),
                "building_pool_capacity": len(self.building_mids),
                "building_spacing_m": PLOT,
                "buildings_generated": self.buildings_generated,
                "buildings_recycled": self.buildings_recycled,
                "buildings": [self.buildings[k] for k in sorted(self.buildings)]}


def initial_goal(robot_xy, yaw, field):
    center = torch.floor((robot_xy+TILE/2)/TILE)*TILE
    layout = field.layout(torch.floor((robot_xy+PLOT/2)/PLOT))
    center = torch.where((layout[:,5] > 0)[:,None], layout[:,:2], center)
    direction = torch.stack([yaw.cos(), yaw.sin()], -1)
    return center + ENTRY*direction, direction


def advance_navigation(state, dt, robot_xy, field):
    goal, direction = state["holder_pos"], state["holder_vel"]
    cell = torch.floor((goal+TILE/2)/TILE)
    code = coordinate_hash(cell[:, 0], cell[:, 1], field.seed)
    turn = (code//17).remainder(3)-1
    left = torch.stack([-direction[:, 1], direction[:, 0]], -1)
    next_direction = torch.where((turn == 0)[:, None], direction, left*turn[:, None])
    next_goal = cell*TILE + next_direction*(TILE+ENTRY)
    reached = (goal-robot_xy).norm(dim=-1) < .4
    update = reached & (dt > 0)
    goal = torch.where(update[:, None], next_goal, goal)
    direction = torch.where(update[:, None], next_direction, direction)
    delta = goal-robot_xy
    marker = robot_xy + delta / delta.norm(dim=-1, keepdim=True).clamp(min=1e-6) * delta.norm(dim=-1, keepdim=True).clamp(max=1.2)
    z = .15 + field.sample(marker)-field.sample(robot_xy)
    position = torch.cat([marker, z[:, None]], -1)
    position = torch.where((dt > 0)[:, None], position, state["chase_pos"])
    return {**state, "holder_pos": goal, "holder_vel": direction, "chase_pos": position}


def reward_density(s, pose, gst, action, previous_action, field):
    yaw = pose[:, 2]
    direction = gst["holder_pos"]-pose[:, :2]
    direction = direction/direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    velocity = torch.stack([yaw.cos()*s[:,4]-yaw.sin()*s[:,5], yaw.sin()*s[:,4]+yaw.cos()*s[:,5]], -1)
    tracking = torch.exp(-(velocity-.2*direction).square().sum(-1)/.2**2)-math.exp(-1)
    z = field.sample(pose[:, :2])
    lift = torch.stack([0*z,0*z,z], -1)[:, None]
    limbs = {k: v+lift for k,v in st.limb_points_world(s, pose).items()}
    body = torch.cat([pose[:, :2], (s[:,0]+z)[:,None]], -1)[:,None]
    terms = {
        "velocity": 2*tracking,
        "heading": -.4*(1-(torch.stack([yaw.cos(), yaw.sin()], -1)*direction).sum(-1)),
        "foot_risk": -3*terrain_risk(limbs["feet"], field, st.FOOT_RADIUS),
        "knee_risk": -5*terrain_risk(limbs["knees"], field, .025),
        "body_risk": -5*terrain_risk(body, field, .1),
        "tilt": -.3*s[:,st.GRAV][:,:2].square().sum(-1),
        "tilt_rate": -.1*s[:,st.W_B][:,:2].square().sum(-1),
        "action_rate": -.05*(action-previous_action).square().mean(-1),
        "low_body": -10*(.18-s[:,0]).clamp(min=0),
    }
    return sum(terms.values()), terms


def sync_training_tiles(env):
    if not hasattr(env, "sandbox_cache"):
        field = ProceduralField(env.cfg.commands["target"].target.sandbox_seed)
        env.sandbox_cache = TileCache(env.sim.mj_model, field, sim=env.sim)
    cache = env.sandbox_cache
    if bool(((cache.gpu_overflow & cache.hfield_overflow_flag) != 0).any()):
        raise RuntimeError("Sandbox heightfield contact capacity exceeded; stop instead of training on truncated contacts.")
    adr = env.scene["robot"].indexing.free_joint_q_adr
    xy = env.sim.data.qpos[:, adr[:2]].detach().cpu().numpy()
    cache.sync(xy)


def reset_sandbox(env, env_ids, play=False):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if not hasattr(env, "sandbox_round"):
        env.sandbox_round = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env.sandbox_spawns = torch.zeros(len(FAMILIES), dtype=torch.long, device=env.device)
        env.sandbox_samples = torch.zeros_like(env.sandbox_spawns)
    index = (env_ids+env.sandbox_round[env_ids]).cpu().numpy()
    robot = env.scene["robot"]
    root = robot.data.default_root_state[env_ids].clone()
    seed = env.cfg.commands["target"].target.sandbox_seed
    field = ProceduralField(seed)
    poses = []
    for i in index:
        gx, gy = initial_spawn_cell(field) if play else (int(i%5-2), int((i//5)%5-2))
        xy, yaw = spawn_pose(gx, gy, seed, reverse=bool(i%2) and not play)
        poses.append([*xy, yaw])
    poses = torch.tensor(poses, device=env.device, dtype=torch.float32)
    root[:, :2], root[:,2] = poses[:,:2], root[:,2]+spawn_ground(poses[:,:2], field)+.02
    root[:,3:7] = 0
    root[:,3], root[:,6] = (poses[:,2]/2).cos(), (poses[:,2]/2).sin()
    root[:,7:13] = 0
    robot.write_root_state_to_sim(root, env_ids=env_ids)
    env.sandbox_round[env_ids] += 1
    kinds = field.category(poses[:,:2])
    env.sandbox_spawns.scatter_add_(0, kinds, torch.ones_like(kinds))
    if hasattr(env, "sandbox_cache"):
        env.sandbox_cache.restore_worlds(env_ids)
    sync_training_tiles(env)


def physics_reward(env):
    term = env.command_manager.get_term("target")
    pose = st.planar_pose(env)
    kinds = term.height_field.category(pose[:,:2])
    env.sandbox_samples.scatter_add_(0, kinds, torch.ones_like(kinds))
    return reward_density(st.robot_state(env, term.height_field), pose, term.gen.state(),
                          env.action_manager.action, env.action_manager.prev_action, term.height_field)[0]


def coverage_report(env):
    return {"streaming": env.sandbox_cache.stats(), "families": {
        name: {"resets": int(env.sandbox_spawns[i]), "control_samples": int(env.sandbox_samples[i])}
        for i,name in enumerate(FAMILIES)}}


def sandbox_cfg(play=False):
    cfg = go2_chase_env_cfg(play=play, terrain=True)
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = split_base_collision(robot.spec_fn)
    # Continuous noise terrain is the ground, including below z=0. An extra
    # plane would fill valleys and produce duplicate support contacts.
    cfg.scene.terrain = None
    cfg.commands["target"].target.sandbox_seed = 42
    cfg.commands["target"].mode_probs = (1.,0.,0.)
    cfg.commands["target"].kind_curriculum = False
    cfg.curriculum = {}
    cfg.episode_length_s = 120.
    cfg.events["reset_base"] = EventTermCfg(mode="reset", func=reset_sandbox, params={"play":play})
    cfg.rewards = {"sandbox": RewardTermCfg(func=physics_reward, weight=1.),
                   "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-600.)}
    # The upstream sensor filters one terrain body; this pool has many mocap
    # bodies. The sandbox reward uses its shared geometry proxy instead.
    # Actor IMU is declared in the robot XML. The original task's additional
    # contact/raycast sensors are unused here; raycast BVHs would become stale
    # after a tile upload. Observations use ProceduralField instead.
    cfg.scene.sensors = ()
    configure_pool(cfg, 1)
    return cfg
