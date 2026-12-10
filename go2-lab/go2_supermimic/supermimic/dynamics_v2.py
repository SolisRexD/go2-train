"""Core-state dynamics with analytical limb FK and supervised contact heads."""
import torch
from torch import nn
from torch.nn import functional as F

from go2_supermimic.supermimic import state as st
from go2_supermimic.supermimic.kinematics import Go2FK
from go2_supermimic.supermimic.world_model import RunningNorm, mlp


class KinematicWorldModel(nn.Module):
    def __init__(self, joint_names, default_q, hidden=(1024, 1024, 1024), scan_points=630):
        super().__init__()
        self.in_norm = RunningNorm(34+24+st.CONTEXT_DIM+scan_points)
        self.out_norm = RunningNorm(37)
        self.net = mlp(34+24+st.CONTEXT_DIM+scan_points, hidden, 37+17)
        self.fk = Go2FK(joint_names, default_q)
        self.last_losses = {}

    def _inputs(self, s, a, a_prev, xi, relief):
        return torch.cat([s[:, :34], a, a_prev, xi, s[:, st.Z]+relief], -1)

    def update_stats(self, s, a, a_prev, xi, relief, s_next, pose_delta):
        self.in_norm.update(self._inputs(s, a, a_prev, xi, relief))
        self.out_norm.update(torch.cat([s_next[:, :34]-s[:, :34], pose_delta], -1))

    def predict(self, s, a, a_prev, xi, relief):
        raw = self.net(self.in_norm(self._inputs(s, a, a_prev, xi, relief)))
        delta = self.out_norm.unnormalize(raw[:, :37])
        core = s[:, :34]+delta[:, :34]
        g = F.normalize(core[:, st.GRAV], dim=-1, eps=1e-6)
        core = torch.cat([core[:, :1], g, core[:, 4:]], -1)
        contact = torch.cat([raw[:, 37:45].sigmoid(), F.softplus(raw[:, 45:53]), raw[:, 53:54].sigmoid()], -1)
        return self.fk(core), delta[:, 34:37], contact

    def forward(self, s, a, a_prev, xi, relief):
        s_next, pose_delta, _ = self.predict(s, a, a_prev, xi, relief)
        return s_next, pose_delta

    def loss(self, s0, actions, actions_prev, xi, reliefs, s_targets, pose_targets, valid,
             contacts, poses, field):
        scale = (self.out_norm.var.sqrt()+1e-6).clamp(min=.001)
        s, pose = s0, poses[:, 0]
        totals = {key: s0.new_zeros(()) for key in ("state", "fk", "contact", "consistency")}
        for j in range(actions.shape[1]):
            # Use predicted pose for sensing even during autoregressive fitting.
            relief = field.relief(pose[:, :2], pose[:, 2], grad=True)
            pred, dp, contact = self.predict(s, actions[:, j], actions_prev[:, j], xi, relief)
            error = torch.cat([pred[:, :34]-s_targets[:, j, :34], dp-pose_targets[:, j]], -1)
            state_loss = (error/scale).square().mean(-1)
            fk_loss = ((pred[:, 34:]-s_targets[:, j, 34:])/.03).square().mean(-1)
            target = contacts[:, j]
            binary = torch.cat([contact[:, :8], contact[:, 16:]], -1).clamp(1e-5, 1-1e-5)
            labels = torch.cat([target[:, :8], target[:, 16:]], -1)
            contact_loss = F.binary_cross_entropy(binary, labels, reduction="none").mean(-1)
            contact_loss += F.smooth_l1_loss(contact[:, 8:16], target[:, 8:16], reduction="none").mean(-1)
            # Trapezoidal integration is a soft constraint, never a replacement for dynamics.
            c, sn = dp[:, 2].cos(), dp[:, 2].sin()
            vx1 = c*pred[:, 4]-sn*pred[:, 5]
            vy1 = sn*pred[:, 4]+c*pred[:, 5]
            integrated_xy = .01*(s[:, 4:6]+torch.stack([vx1, vy1], -1))
            integrated_q = .01*(s[:, st.QD]+pred[:, st.QD])
            consistency = ((dp[:, :2]-integrated_xy)/.02).square().mean(-1)
            consistency += ((pred[:, st.Q]-s[:, st.Q]-integrated_q)/.05).square().mean(-1)
            consistency += ((pred[:, 0]-s[:, 0]-.01*(s[:, 6]+pred[:, 6]))/.02).square()
            for name, value in (("state", state_loss), ("fk", fk_loss), ("contact", contact_loss), ("consistency", consistency)):
                totals[name] = totals[name]+(value*valid[:, j]).sum()
            s, pose = pred, st.apply_pose_delta(pose, dp)
        denom = valid.sum().clamp(min=1.)
        totals = {k: v/denom for k, v in totals.items()}
        values = torch.stack(list(totals.values())).detach().cpu().tolist()
        self.last_losses = dict(zip(totals, values))
        return totals["state"]+.2*totals["fk"]+.2*totals["contact"]+.05*totals["consistency"]
