"""Single-robot CPU MuJoCo preview of the upstream actor (not a training env).

Uses mjlab's scene builder and DC motor law, upstream target/terrain functions,
and the original Actor. No CUDA synchronization in the display loop. Nominal
physical parameters, without training domain randomization or observation noise.
"""

from collections import deque
import json
import math
import re
import time
from types import SimpleNamespace

import mujoco
import mujoco.viewer
import numpy as np
import torch

from go2_platform import ROOT
from go2_supermimic.supermimic import state as st
from go2_supermimic.target import interface as ti, terrain as tr
from go2_supermimic.target.generator import BallTarget
from mjlab.actuator.dc_actuator import dc_motor_clip
from mjlab.scene import Scene
from mjlab.utils.buffers import DelayBuffer


def tensor(value):
    return torch.as_tensor(np.asarray(value).copy(), dtype=torch.float32).unsqueeze(0)


class NativePreview:
    def __init__(self, cfg, actor):
        self.cfg, self.actor = cfg, actor
        self.dt = cfg.sim.mujoco.timestep * cfg.decimation
        self.terms = st.obs_terms(cfg)
        self.history_length = cfg.observations["actor"].history_length
        # OS-PORTABILITY: C MuJoCo + CPU PyTorch run on Windows and Linux alike.
        # GPU batch training continues to use ManagerBasedRlEnv, unchanged.
        cfg.scene.sensors = ()  # No GPU contact/raycast sensors needed for display.
        self.scene = Scene(cfg.scene, device="cpu")
        self.model = self.scene.compile()
        cfg.sim.mujoco.apply(self.model)
        self.data = mujoco.MjData(self.model)
        self.base = self.model.body("robot/base").id
        self.origin = (np.zeros(3) if cfg.commands["target"].target.sandbox_seed is not None
                       else self.scene.env_origins[0].numpy().copy())
        self.jids = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
        assert len(self.jids) == 12 and self.model.nu == 12
        self.qadr = self.model.jnt_qposadr[self.jids]
        self.vadr = self.model.jnt_dofadr[self.jids]
        self.default_q = tensor(self.model.key_qpos[0, self.qadr])
        names = [self.model.joint(int(j)).name.split("/")[-1] for j in self.jids]
        self.scale = torch.zeros(1, 12)
        self.motors = []
        for motor in cfg.scene.entities["robot"].articulation.actuators:
            ids = [i for i, name in enumerate(names)
                   if any(re.fullmatch(expr, name) for expr in motor.target_names_expr)]
            ctrl_ids = [int(np.flatnonzero(self.model.actuator_trnid[:, 0] == self.jids[i])[0])
                        for i in ids]
            self.scale[:, ids] = 0.25 * motor.effort_limit / motor.stiffness
            delay = DelayBuffer(min_lag=motor.delay_min_lag, max_lag=motor.delay_max_lag,
                                batch_size=1, device="cpu", hold_prob=motor.delay_hold_prob,
                                update_period=motor.delay_update_period,
                                per_env_phase=motor.delay_per_env_phase)
            params = [torch.full((1, len(ids)), value) for value in
                      (motor.saturation_effort, motor.velocity_limit, motor.effort_limit)]
            self.motors.append((motor, ids, ctrl_ids, delay, params))
        self.field = None
        self.sandbox = cfg.commands["target"].target.sandbox_seed is not None
        self.tile_cache = None
        if self.sandbox:
            from go2_supermimic.env.sandbox import ProceduralField, TileCache
            self.field = ProceduralField(cfg.commands["target"].target.sandbox_seed)
            self.tile_cache = TileCache(self.model, self.field, data=self.data)
        elif cfg.commands["target"].terrain:
            adapter = SimpleNamespace(scene=self.scene, sim=SimpleNamespace(mj_model=self.model), device="cpu")
            excluded = {i for i in range(self.model.ngeom)
                        if (self.model.geom(i).name or "").startswith("robot/")}
            target = cfg.commands["target"]
            self.field = tr.env_height_field(adapter, excluded, target.target.arena_radius + 1.5,
                                             target.field_res, target.cache_dir, target.field_bounds)
        self.gen = BallTarget(cfg.commands["target"].target, 1, "cpu")
        self.gen.field = self.field
        self.gen.set_progress(15000)
        self.falls = self.steps = 0
        self.crossings = self.episodes = self.foot_side_contacts = self.other_threshold_contacts = 0
        self.max_forward_m = 0.0
        self.sandbox_cell = (0, 0)
        if self.sandbox:
            from go2_supermimic.env.sandbox import initial_spawn_cell
            self.sandbox_cell = initial_spawn_cell(self.field)
        self.sandbox_visited = set()
        self.threshold_geoms = {i for i in range(self.model.ngeom)
                                if "pilot_threshold" in (self.model.geom(i).name or "")}
        if self.gen.cfg.traverse_pilot:
            # mjlab renames generated geoms to terrain_N; identify the unique box
            # by its dimensions after compilation, excluding robot geoms.
            from go2_supermimic.env.traverse_pilot import DEPTH, WIDTH, HEIGHT
            self.threshold_geoms = {
                i for i in range(self.model.ngeom)
                if not (self.model.geom(i).name or "").startswith("robot/")
                and self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
                and np.allclose(self.model.geom_size[i], [DEPTH / 2, WIDTH / 2, HEIGHT / 2])
            }
            assert len(self.threshold_geoms) == 1, "Pilot threshold geometry missing/ambiguous"
        self.reset()

    def pose(self):
        rotation = self.data.xmat[self.base].reshape(3, 3)
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
        return tensor(self.data.xpos[self.base]), torch.tensor([yaw]), rotation

    def frame(self):
        base, yaw, rotation = self.pose()
        ground = tr.ground(base[:, :2], self.field)
        base_local = base.clone()
        base_local[:, 2] -= ground
        frame = {
            "base_ang_vel": tensor(self.data.sensor("robot/imu_ang_vel").data),
            "projected_gravity": tensor(rotation.T @ np.array([0., 0., -1.])),
            "joint_pos": tensor(self.data.qpos[self.qadr]) - self.default_q,
            "joint_vel": tensor(self.data.qvel[self.vadr]),
            "actions": self.action,
            "target": ti.oracle_observation(self.gen.state(), base_local, yaw),
        }
        if "height_scan" in dict(self.terms):
            frame["height_scan"] = base_local[:, 2:3] + tr.relief(base[:, :2], yaw, self.field)
        return frame

    # step() creates inference tensors in the target generator and delay buffers.
    # UI callbacks run outside that context, so each state-mutating entry point
    # must enter inference mode too (no platform-specific behavior here).
    @torch.inference_mode()
    def reset(self):
        self.episode_steps = 0
        self.crossed = False
        self.active_contacts = set()
        self.episodes += 1
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.data.qpos[:3] += self.origin
        if self.sandbox:
            from go2_supermimic.env.sandbox import spawn_pose, spawn_ground
            xy, yaw = spawn_pose(*self.sandbox_cell, self.field.seed)
            self.data.qpos[:2] = xy
            self.data.qpos[2] += float(spawn_ground(tensor(xy), self.field)[0]) + .02
            self.data.qpos[3:7] = [math.cos(yaw/2), 0, 0, math.sin(yaw/2)]
            # mj_resetDataKeyframe resets mocap positions; reload all active slots.
            self.tile_cache.clear()
            self.tile_cache.sync(xy)
        mujoco.mj_forward(self.model, self.data)
        self.action = torch.zeros(1, 12)
        for _, _, _, delay, _ in self.motors:
            delay.reset()
        base, yaw, _ = self.pose()
        self.gen.spawn(torch.tensor([0]), base[:, :2], yaw, tensor(self.origin[:2]),
                       torch.tensor([True]), torch.tensor([False]))
        self.resample_in = 3.0
        frame = self.frame()
        self.obs = torch.cat([frame[name].repeat(1, self.history_length) for name, _ in self.terms], -1)

    @torch.inference_mode()
    def set_sandbox_direction(self, direction):
        from go2_supermimic.env.sandbox import TILE, ENTRY
        direction = self.gen.holder_vel.new_tensor(direction)
        self.gen.holder_vel[:] = direction
        self.gen.holder_pos[:] = tensor(self.data.qpos[:2]) + direction * (TILE + ENTRY)

    def inspect_next_tile(self):
        self.sandbox_cell = (self.sandbox_cell[0] + 1, self.sandbox_cell[1])
        self.reset()

    @torch.inference_mode()
    def step(self):
        if self.sandbox:
            from go2_supermimic.env.sandbox import TILE
            xy = self.data.qpos[:2].copy()
            self.tile_cache.sync(xy)
            self.sandbox_cell = tuple(map(int, np.floor((xy+TILE/2)/TILE)))
            self.sandbox_visited.add(self.sandbox_cell)
        self.action = self.actor(self.obs)
        if not torch.isfinite(self.action).all():
            raise FloatingPointError("Nonfinite actor output")
        target_q = self.default_q + self.scale * self.action
        for _ in range(self.cfg.decimation):
            q, qd = tensor(self.data.qpos[self.qadr]), tensor(self.data.qvel[self.vadr])
            for motor, ids, ctrl_ids, delay, params in self.motors:
                delay.append(target_q[:, ids])
                target = delay.compute()
                effort = motor.stiffness * (target - q[:, ids]) - motor.damping * qd[:, ids]
                effort = dc_motor_clip(effort, *params, qd[:, ids])
                self.data.ctrl[ctrl_ids] = effort.numpy()[0]
            mujoco.mj_step(self.model, self.data)
            if self.gen.cfg.traverse_pilot or self.sandbox:
                self.count_threshold_contacts()
        mujoco.mj_forward(self.model, self.data)
        if not np.isfinite(self.data.qpos).all():
            raise FloatingPointError("Nonfinite MuJoCo state")
        self.steps += 1
        self.episode_steps += 1
        base, yaw, rotation = self.pose()
        if self.gen.cfg.traverse_pilot:
            from go2_supermimic.env.traverse_pilot import THRESHOLD_X, SPAWN_X, DEPTH, WIDTH
            self.max_forward_m = max(self.max_forward_m, float(base[0, 0]) - self.origin[0])
            feet = np.array([self.data.site("robot/" + leg).xpos for leg in st.LEGS])
            past = feet[:, 0].min() > self.origin[0] + THRESHOLD_X - SPAWN_X + DEPTH + st.FOOT_RADIUS
            in_lane = np.abs(feet[:, 1] - self.origin[1]).max() < WIDTH / 2
            if past and in_lane and not self.crossed:
                self.crossings += 1
                self.crossed = True
        self.gen.step(torch.tensor([self.dt]), base[:, :2], tensor(self.data.qvel[:2]), yaw)
        self.resample_in -= self.dt
        if self.resample_in <= 0:
            self.gen.resample(torch.tensor([0]))
            self.resample_in = float(torch.empty(1).uniform_(*self.cfg.commands["target"].resampling_time_range))
        if rotation[2, 2] < math.cos(math.radians(70)):
            self.falls += 1
            self.reset()
        elif (self.gen.cfg.traverse_pilot or self.sandbox) and self.episode_steps * self.dt >= self.cfg.episode_length_s:
            self.reset()
        else:
            self.obs = st.push_history(self.obs, self.frame(), self.history_length, self.terms)

    def count_threshold_contacts(self):
        """Count contact onsets per robot geom at physics rate, not solver points.

        These are nominal CPU evaluation measurements, separate from the smooth
        training proxy. A geometric crossing does not imply a clean passage.
        """
        current = set()
        force = np.zeros(6)
        terrain_ids = set(self.tile_cache.collision_gids) if self.sandbox else self.threshold_geoms
        for i in range(self.data.ncon):
            contact = self.data.contact[i]
            pair = (int(contact.geom1), int(contact.geom2))
            if not terrain_ids.intersection(pair):
                continue
            robot_id = next((g for g in pair if (self.model.geom(g).name or "").startswith("robot/")), None)
            if robot_id is None:
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force)
            if np.linalg.norm(force[:3]) < 1.0:
                continue
            foot = "foot" in self.model.geom(robot_id).name
            side = abs(contact.frame[2]) < .5
            if foot and not side:
                continue
            key = (robot_id, "foot_side" if foot else "other")
            if key not in self.active_contacts and key not in current:
                if foot:
                    self.foot_side_contacts += 1
                else:
                    self.other_threshold_contacts += 1
            current.add(key)
        self.active_contacts = current

    def pilot_metrics(self):
        if self.sandbox:
            return {**self.tile_cache.stats(), "visited_tiles": [list(k) for k in sorted(self.sandbox_visited)],
                    "foot_side_contact_onsets": self.foot_side_contacts,
                    "other_terrain_contact_onsets": self.other_threshold_contacts,
                    "robot_xy": self.data.qpos[:2].tolist()}
        if not self.gen.cfg.traverse_pilot:
            return {}
        return {"episodes_started": self.episodes, "geometric_crossings": self.crossings,
                "foot_side_contact_onsets": self.foot_side_contacts,
                "other_threshold_contact_onsets": self.other_threshold_contacts,
                "max_forward_m": float(self.max_forward_m)}

    def draw_target(self, viewer):
        base, _, _ = self.pose()
        pos = self.gen.chase_pos[0].numpy().copy()
        pos[2] += float(tr.ground(base[:, :2], self.field)[0])
        viewer.user_scn.ngeom = 1
        mujoco.mjv_initGeom(viewer.user_scn.geoms[0], mujoco.mjtGeom.mjGEOM_SPHERE,
                          np.array([0.05] * 3), pos, np.eye(3).ravel(), np.array([0.1, 0.8, 0.2, 1.]))


def run_preview(cfg, actor, args):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    preview = NativePreview(cfg, actor.cpu())
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    if args.headless:
        started = time.perf_counter()
        for _ in range(max(1, round((args.seconds or 5) / preview.dt))):
            preview.step()
        report = {"physics": "native-mujoco-cpu", "platform": __import__("sys").platform,
                  "steps": preview.steps, "sim_seconds": preview.steps * preview.dt,
                  "elapsed_seconds": time.perf_counter() - started, "falls": preview.falls,
                  "finite": True, "terrain": args.terrain, "task": args.task,
                  "checkpoint": str(args.checkpoint), **preview.pilot_metrics()}
        (output / f"native-cpu-{args.terrain}-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return

    actions = deque()
    paused, speed = False, 1.0
    overview = preview.sandbox
    count_at_report, report_time = 0, time.perf_counter()
    last_error = None
    print("Live controls: Space pause; Enter reset; Right single step; +/- speed; mouse camera.", flush=True)
    if preview.sandbox:
        print("Sandbox: F overview/follow; WASD change travel direction; N inspect next tile (teleport).", flush=True)
    # OS-PORTABILITY: launch_passive opens a native GLFW desktop window on Windows
    # and Linux; a display is required. Headless training does not enter this path.
    with mujoco.viewer.launch_passive(preview.model, preview.data, key_callback=actions.append,
                                     show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.2, -22., 135.
        if overview:
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 26., -55., 90.
        while viewer.is_running() and (not args.seconds or preview.steps * preview.dt < args.seconds):
            begin = time.perf_counter()
            single = False
            try:
                while actions:
                    key = actions.popleft()
                    if key == 32:
                        paused = not paused
                    elif key == 257:
                        preview.reset()
                    elif key == 262:
                        single = True
                    elif key == 45:
                        speed = max(0.125, speed / 2)
                    elif key == 61:
                        speed = min(4., speed * 2)
                    elif preview.sandbox and key == 70:
                        overview = not overview
                        viewer.cam.distance, viewer.cam.elevation = (26., -55.) if overview else (3.2, -25.)
                    elif preview.sandbox and key in (87, 65, 83, 68):
                        direction = {87:(0,1), 65:(-1,0), 83:(0,-1), 68:(1,0)}[key]
                        preview.set_sandbox_direction(direction)
                    elif preview.sandbox and key == 78:
                        preview.inspect_next_tile()
                if not paused or single:
                    preview.step()
                with viewer.lock():
                    preview.draw_target(viewer)
                    viewer.cam.lookat[:] = preview.data.xpos[preview.base]
                if preview.sandbox:
                    for hid in list(preview.tile_cache.dirty):
                        viewer.update_hfield(hid)
                    preview.tile_cache.dirty.clear()
                viewer.sync()
            except Exception as error:
                last_error = repr(error)
                raise
            finally:
                now = time.perf_counter()
                if now - report_time > 2 or last_error:
                    report = {"platform": __import__("sys").platform, "physics": "native-mujoco-cpu",
                              "step_count": preview.steps, "paused": paused, "falls": preview.falls,
                              "actual_realtime": (preview.steps-count_at_report)*preview.dt/(now-report_time),
                              "speed_multiplier": speed, "last_error": last_error, "timestamp": time.time(),
                              "task": args.task, "checkpoint": str(args.checkpoint),
                              "terrain": args.terrain, **preview.pilot_metrics()}
                    (output / "native-viewer-status.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                    count_at_report, report_time = preview.steps, now
            time.sleep(max(0., preview.dt / speed - (time.perf_counter() - begin)))
