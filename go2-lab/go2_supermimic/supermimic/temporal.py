"""Finite-history actor/critic. Raw histories are replayable; no hidden RNN state."""
import torch
from torch import nn
from torch.nn import functional as F

from go2_supermimic.supermimic.world_model import RunningNorm, mlp

ARCHITECTURE = "velocity-tcn-fk-v2-joint-range"
HISTORY = 51
PROPRIO_DIMS = (3, 3, 12, 12, 12, 3)
PROPRIO_TERMS = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions", "velocity")
MAP_DIM = 1260


def split_observation(obs, history=HISTORY):
    parts, offset = [], 0
    for dim in PROPRIO_DIMS:
        parts.append(obs[..., offset:offset+dim*history].reshape(-1, history, dim))
        offset += dim*history
    frames = torch.cat(parts, -1)
    mask = obs[..., offset:offset+history].reshape(-1, history)
    terrain = obs[..., offset+history:].reshape(-1, 4, 21, 15)
    return frames, mask, terrain


def pack_observation(frames, mask, terrain):
    parts, offset = [], 0
    for dim in PROPRIO_DIMS:
        parts.append(frames[..., offset:offset+dim].flatten(-2))
        offset += dim
    return torch.cat([*parts, mask, terrain.flatten(-3)], -1)


def push_observation(obs, frame, terrain, history=HISTORY):
    frames, mask, _ = split_observation(obs, history)
    frames = torch.cat([frames[:, 1:], frame.unsqueeze(1)], 1)
    mask = torch.cat([mask[:, 1:], torch.ones_like(mask[:, :1])], 1)
    return pack_observation(frames, mask, terrain)


def terrain_channels(scan):
    """Oracle heights plus explicit validity and age; no fabricated real sensing."""
    heights = scan.reshape(-1, 2, 21, 15)
    return torch.cat([heights, torch.ones_like(heights[:, :1]), torch.zeros_like(heights[:, :1])], 1)


class TemporalNorm(nn.Module):
    def __init__(self, history=HISTORY):
        super().__init__()
        self.history = history
        self.proprio = RunningNorm(45)
        self.height = RunningNorm(2)

    @torch.no_grad()
    def update(self, obs):
        frames, mask, terrain = split_observation(obs, self.history)
        # Each physical frame enters stats once, not 51 times per transition.
        self.proprio.update(frames[:, -1])
        self.height.update(terrain[:, :2].permute(0, 2, 3, 1).reshape(-1, 2))

    def forward(self, obs):
        frames, mask, terrain = split_observation(obs, self.history)
        frames = self.proprio(frames) * mask.unsqueeze(-1)
        height = self.height(terrain[:, :2].permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        height = height * terrain[:, 2:3]
        return frames, mask, torch.cat([height, terrain[:, 2:]], 1)


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.pad = 2*dilation
        self.conv = nn.Conv1d(64, 64, 3, dilation=dilation)
        self.mix = nn.Conv1d(64, 64, 1)

    def forward(self, x):
        return F.elu(x + self.mix(F.elu(self.conv(F.pad(x, (self.pad, 0))))))


class HistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(46, 64, 1)
        self.blocks = nn.Sequential(*(CausalBlock(d) for d in (1, 2, 4, 8, 16)))

    def forward(self, frames, mask):
        x = torch.cat([frames, mask.unsqueeze(-1)], -1).transpose(1, 2)
        return self.blocks(F.elu(self.input(x)))[:, :, -1]


class TerrainEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(4, 16, 3, padding=1), nn.ELU(),
                         nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ELU(),
                         nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ELU(),
                         nn.Flatten(), nn.Linear(768, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())


class TemporalActor(nn.Module):
    def __init__(self, history=HISTORY, default_q=None, action_scale=None, soft_limits=None):
        super().__init__()
        self.history = history
        self.norm = TemporalNorm(history)
        self.temporal = HistoryEncoder()
        self.terrain = TerrainEncoder()
        self.net = mlp(173, (256, 128), 12, act=nn.ELU)
        default_q = torch.zeros(12) if default_q is None else default_q.detach().reshape(-1,12)[0].clone()
        action_scale = torch.ones_like(default_q) if action_scale is None else action_scale.detach().reshape(-1,12)[0].clone()
        if soft_limits is None:
            low,high = -torch.ones_like(default_q),torch.ones_like(default_q)
        else:
            low,high = soft_limits.detach().reshape(-1,12,2)[0].unbind(-1)
        midpoint,radius = (low+high)/2,(high-low)/2
        if (radius <= 0).any() or (action_scale <= 0).any() or not ((default_q > low)&(default_q < high)).all():
            raise ValueError("Neutral joint pose must be strictly inside positive action/soft-limit ranges")
        self.register_buffer("action_default",default_q)
        self.register_buffer("action_scale",action_scale)
        self.register_buffer("action_midpoint",midpoint)
        self.register_buffer("action_radius",radius)
        self.register_buffer("action_offset",torch.atanh((default_q-midpoint)/radius))
        nn.init.normal_(self.net[-1].weight, std=.001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        frames, mask, terrain = self.norm(obs)
        x = torch.cat([frames[:, -1], self.temporal(frames, mask), self.terrain(terrain)], -1)
        target = self.action_midpoint+self.action_radius*torch.tanh(self.net(x)+self.action_offset)
        return (target-self.action_default)/self.action_scale


class CriticNorm(nn.Module):
    def __init__(self, privileged_dim, history):
        super().__init__()
        self.privileged_dim = privileged_dim
        self.state = RunningNorm(privileged_dim)
        self.obs = TemporalNorm(history)

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        self.state.update(x[:, :self.privileged_dim])
        self.obs.update(x[:, self.privileged_dim:])


class TemporalCritic(nn.Module):
    def __init__(self, privileged_dim, history=HISTORY):
        super().__init__()
        self.privileged_dim = privileged_dim
        self.norm = CriticNorm(privileged_dim, history)
        self.temporal = HistoryEncoder()
        self.terrain = TerrainEncoder()
        self.net = mlp(privileged_dim+128, (256, 128), 1, act=nn.ELU)

    def forward(self, x):
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        frames, mask, terrain = self.norm.obs(x[:, self.privileged_dim:])
        features = torch.cat([self.norm.state(x[:, :self.privileged_dim]),
                              self.temporal(frames, mask), self.terrain(terrain)], -1)
        return self.net(features).reshape(*shape, 1)
