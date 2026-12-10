"""Differentiable Go2 FK, with fixed transforms read from the robot MJCF."""
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
from torch import nn
from torch.nn import functional as F

from go2_supermimic.supermimic import state as st


def body_to_yaw(gravity):
    """R_y(pitch) R_x(roll); valid away from the pitch +/-90 degree singularity."""
    g = F.normalize(gravity, dim=-1, eps=1e-6)
    cp = (g[..., 1:].square().sum(-1) + 1e-8).sqrt()
    sp, sr, cr = g[..., 0], -g[..., 1] / cp, -g[..., 2] / cp
    z = torch.zeros_like(sp)
    return torch.stack([cp, sp*sr, sp*cr, z, cr, -sr, -sp, cp*sr, cp*cr], -1).reshape(-1, 3, 3)


def rot_x(v, angle):
    c, s = angle.cos(), angle.sin()
    x, y, z = v.unbind(-1)
    return torch.stack([x + torch.zeros_like(c), c*y-s*z, s*y+c*z], -1)


def rot_y(v, angle):
    c, s = angle.cos(), angle.sin()
    x, y, z = v.unbind(-1)
    return torch.stack([c*x+s*z, y + torch.zeros_like(c), -s*x+c*z], -1)


class Go2FK(nn.Module):
    def __init__(self, joint_names, default_q):
        super().__init__()
        root = ET.parse(Path(__file__).parents[1] / "robot/go2.xml").getroot()
        names = list(joint_names)
        indices, offsets, thighs, calves, feet = [], [], [], [], []
        for leg in st.LEGS:
            bodies = [root.find(f".//body[@name='{leg}_{part}']") for part in ("hip", "thigh", "calf")]
            for b in bodies:
                if b.get("quat") or b.find("joint").get("pos"):
                    raise ValueError("FK needs updating for changed fixed body/joint transforms")
            indices.append([names.index(f"{leg}_{part}_joint") for part in ("hip", "thigh", "calf")])
            offsets.append([float(x) for x in bodies[0].get("pos").split()])
            thighs.append([float(x) for x in bodies[1].get("pos").split()])
            calves.append([float(x) for x in bodies[2].get("pos").split()])
            feet.append([float(x) for x in bodies[2].find(f"site[@name='{leg}']").get("pos").split()])
        self.register_buffer("indices", torch.tensor(indices))
        for name, value in (("offsets", offsets), ("thighs", thighs), ("calves", calves), ("feet", feet)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        self.register_buffer("default_q", default_q.reshape(-1, 12)[0].detach().clone())

    def forward(self, core):
        q = (core[:, st.Q] + self.default_q)[:, self.indices]
        hip = self.offsets + rot_x(self.thighs, q[..., 0])
        knee = hip + rot_x(rot_y(self.calves, q[..., 1]), q[..., 0])
        foot = knee + rot_x(rot_y(self.feet, q[..., 1]+q[..., 2]), q[..., 0])
        rotation = body_to_yaw(core[:, st.GRAV])
        limbs = [torch.einsum("bij,bkj->bki", rotation, x).flatten(1) for x in (hip, knee, foot)]
        return torch.cat([core[:, :34], *limbs], -1)
