"""History-aware SuperMimic imagination with the shared dynamic reward."""
import torch

from go2_supermimic.env.velocity import outside_tile
from go2_supermimic.env.velocity_v2 import dynamic_reward, advance_memory
from go2_supermimic.supermimic import state as st
from go2_supermimic.supermimic.imagine import Imagination
from go2_supermimic.supermimic.temporal import PROPRIO_TERMS, push_observation, terrain_channels


class TemporalImagination(Imagination):
    privileged_dim = 70+7+4+18+12

    def __init__(self, cfg, consts, command_cfg, history, device, terms, field):
        self.cfg, self.c, self.command_cfg = cfg, consts, command_cfg
        self.h, self.device, self.terms, self.field = history, device, terms, field
        self.critic_dim = self.privileged_dim+46*history+1260
        self._step_fn = torch.compile(self._step, dynamic=False) if cfg.compile else self._step

    def critic_input(self, s, pose, gst, xi, hist, a_prev):
        # Clamp timer representation (fixed diagnostic commands use a very long hold).
        command = torch.cat([gst[:, :6], gst[:, 6:7].clamp(max=5.)/5.], -1)
        return torch.cat([s, command, xi, gst[:, 10:], a_prev, hist], -1)

    def _step(self, s, pose, a_prev, hist, gst, xi, enc_bias, k, dt, actor, wm):
        crit_in = self.critic_input(s, pose, gst, xi, hist, a_prev)
        a = actor(hist)
        relief = self.field.relief(pose[:, :2], pose[:, 2], grad=self.cfg.sensor_grad)
        sn, dp, contact = wm.predict(s, a, a_prev, xi, relief)
        pn = st.apply_pose_delta(pose, dp)
        density, _ = dynamic_reward(sn, pn, gst[:, :3], a, a_prev, self.field, k,
                                    s, pose, gst, contact, self.command_cfg.reward, self.cfg.dt)
        fall = self.fall_prob(sn)
        reward = density*self.cfg.dt-self.command_cfg.reward.fall_cost*fall
        boundary = (outside_tile(pn[:, :2], gst[:, 8:10]) if self.command_cfg.terrain_mode == "atlas"
                    else torch.zeros_like(fall, dtype=torch.bool))
        done = torch.where(boundary, torch.ones_like(fall), fall)
        gst = advance_memory(gst, sn, a_prev, contact, self.cfg.dt, self.command_cfg)
        scan = sn[:, st.Z]+self.field.relief(pn[:, :2], pn[:, 2], grad=self.cfg.sensor_grad)
        frame = st.obs_frame(sn, a, gst[:, :3], enc_bias, noise=True)
        frame["velocity"] = frame.pop("target")
        frame = torch.cat([frame[name] for name in PROPRIO_TERMS], -1)
        hist = push_observation(hist, frame, terrain_channels(scan), self.h)
        return sn, pn, a, hist, gst, reward, done, crit_in

    def rollout(self, wm, actor, critic, seed, hint_weight=0.):
        cfg = self.cfg
        s, pose, hist, gst = seed["s"], seed["pose"], seed["obs"], seed["gen"].clone()
        a_prev, xi, bias = seed["a_prev"], seed["xi"], seed["enc_bias"]
        ids = seed["env"]
        k = {"default_q": self.c.default_q[ids], "action_scale": self.c.action_scale[ids],
             "soft_limits": self.c.soft_limits[ids], "kp": self.c.kp, "kd": self.c.kd, "effort": self.c.effort}
        dt = s.new_full((len(s),), cfg.dt)
        survival, objective, discount = s.new_ones(len(s)), s.new_zeros(len(s)), 1.
        rewards, survs, inputs = [], [], []
        for _ in range(cfg.horizon):
            survs.append(survival)
            s, pose, a_prev, hist, gst, r, d, x = self._step_fn(s, pose, a_prev, hist, gst, xi, bias, k, dt, actor, wm)
            inputs.append(x)
            rewards.append(r)
            objective = objective+discount*survival*r
            survival = survival*(1-d)
            discount *= cfg.gamma
        x = self.critic_input(s, pose, gst, xi, hist, a_prev)
        objective = objective+discount*survival*critic(x).squeeze(-1)
        return objective, {"rewards": torch.stack(rewards, 1),
                           "surv": torch.stack(survs+[survival], 1),
                           "critic_in": torch.stack(inputs+[x], 1)}
