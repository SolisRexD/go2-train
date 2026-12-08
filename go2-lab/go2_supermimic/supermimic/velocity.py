"""Perceptive velocity actor and SuperMimic imagination for the new task."""
import torch
from torch import nn

from go2_supermimic.env.velocity import advance_command, reward_density, outside_tile
from go2_supermimic.env.velocity_terrain import SCAN_POINTS
from go2_supermimic.supermimic import state as st
from go2_supermimic.supermimic.imagine import Imagination
from go2_supermimic.supermimic.world_model import RunningNorm, mlp

ARCHITECTURE = "velocity-terrain-encoder-v1"


class VelocityActor(nn.Module):
    """5x45 proprio/command history + shared 630->128->64 terrain encoder.

    Term-major observations match mjlab. Each terrain frame is encoded with
    shared weights, then its five embeddings join the proprio history. No
    recurrent hidden state and no privileged base velocity enter this actor.
    """
    def __init__(self, history=5, hidden=(512,256,128)):
        super().__init__()
        self.history = history
        self.proprio_dim = 45*history
        self.norm = RunningNorm((45+SCAN_POINTS)*history)
        self.terrain_encoder = mlp(SCAN_POINTS,(128,),64,act=nn.ELU)
        self.net = mlp(self.proprio_dim+64*history,hidden,12,act=nn.ELU)
        # Near-neutral initial stance rather than a large random joint target.
        nn.init.normal_(self.net[-1].weight,std=.001)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        x = self.norm(obs)
        terrain = x[...,self.proprio_dim:].reshape(*x.shape[:-1],self.history,SCAN_POINTS)
        encoded = self.terrain_encoder(terrain).flatten(-2)
        return torch.tanh(self.net(torch.cat([x[...,:self.proprio_dim],encoded],-1)))


class VelocityImagination(Imagination):
    def __init__(self,cfg,consts,command_cfg,history,device,terms,field):
        self.cfg, self.c, self.command_cfg = cfg,consts,command_cfg
        self.h,self.device,self.terms,self.field = history,device,terms,field
        self.critic_dim = st.STATE_DIM + 3 + st.CONTEXT_DIM + SCAN_POINTS
        self._step_fn = torch.compile(self._step,dynamic=False) if cfg.compile else self._step

    def generator_state(self,packed):
        return packed.clone()

    def critic_input(self,s,pose,gst,xi):
        scan = s[:,st.Z] + self.field.relief(pose[:,:2],pose[:,2],grad=False)
        return torch.cat([s,gst[:,:3],xi,scan],-1)

    def _step(self,s,pose,a_prev,hist,gst,xi,enc_bias,k,dt,actor,wm):
        crit_in = self.critic_input(s,pose,gst,xi)
        a = actor(hist)
        relief = self.field.relief(pose[:,:2],pose[:,2],grad=self.cfg.sensor_grad)
        s_next,dpose = wm(s,a,a_prev,xi,relief)
        pose_next = st.apply_pose_delta(pose,dpose)
        # mjlab computes rewards BEFORE advancing its command manager.
        density,_ = reward_density(s_next,pose_next,gst[:,:3],a,a_prev,self.field,k,s,pose)
        fall = self.fall_prob(s_next)
        r = (density+self.cfg.weights.terminated*fall)*self.cfg.dt
        # Stop imagination at the collection field's edge, without a fall cost.
        boundary = outside_tile(pose_next[:,:2],gst[:,8:10])
        d = torch.where(boundary,torch.ones_like(fall),fall)
        gst = advance_command(gst,dt,self.command_cfg)
        scan = s_next[:,st.Z] + self.field.relief(pose_next[:,:2],pose_next[:,2],grad=self.cfg.sensor_grad)
        frame = st.obs_frame(s_next,a,gst[:,:3],enc_bias,noise=True,height_scan=scan)
        frame["velocity"] = frame.pop("target")
        hist = st.push_history(hist,frame,self.h,self.terms)
        return s_next,pose_next,a,hist,gst,r,d,crit_in


ARCHITECTURE_GRU = "velocity-terrain-gru-v2"


class VelocityActorGRU(nn.Module):
    """Per-frame encoder + GRU: ~1 s of proprioceptive and action memory.

    Crossing a threshold or a stair is a continuous process (lift, weight
    shift, brief tilt, touchdown, recovery) far longer than the 5-frame /
    100 ms flat history. Each frame (45 proprio + terrain scan) is encoded by
    shared weights, then a GRU carries the temporal context. The flat
    term-major history is reshaped to a frame sequence inside the actor, so
    env collection, imagination and deployment share one observation
    contract. The GRU is re-run over the whole window on every call: BPTT
    through imagination then flows into the recent history for free.
    """

    def __init__(self, history: int, terms, hidden=(128,), gru_hidden: int = 128,
                 frame_dim: int = 128):
        super().__init__()
        self.history = history
        self.terms = tuple(terms)
        self.proprio_terms = tuple((n, d) for n, d in self.terms if n != "height_scan")
        assert self.terms[-1][0] == "height_scan", "GRU frames need height_scan last"
        self.scan_dim = dict(self.terms)["height_scan"]
        self.proprio_dim = sum(d for _, d in self.proprio_terms)
        self.norm = RunningNorm((self.proprio_dim + self.scan_dim) * history)
        self.terrain_encoder = mlp(self.scan_dim, (128,), 64, act=nn.ELU)
        self.proprio_encoder = nn.Linear(self.proprio_dim, 64)
        self.frame = mlp(128, (frame_dim,), frame_dim, act=nn.ELU)
        self.gru = nn.GRU(frame_dim, gru_hidden, batch_first=True)
        self.head = mlp(gru_hidden, hidden, 12, act=nn.ELU)
        # Near-neutral initial stance rather than a large random joint target.
        nn.init.normal_(self.head[-1].weight, std=.001)
        nn.init.zeros_(self.head[-1].bias)

    def _frames(self, x: torch.Tensor) -> torch.Tensor:
        """Term-major flat history -> (B, H, per-frame dim), in term order."""
        parts, off = [], 0
        for _, dim in self.terms:
            block = x[..., off:off + dim * self.history]
            parts.append(block.reshape(*x.shape[:-1], self.history, dim))
            off += dim * self.history
        return torch.cat(parts, dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.norm(obs)
        frames = self._frames(x)
        proprio, terrain = frames[..., : self.proprio_dim], frames[..., self.proprio_dim :]
        emb = self.frame(torch.cat([self.proprio_encoder(proprio),
                                    self.terrain_encoder(terrain)], dim=-1))
        _, hidden = self.gru(emb)
        return torch.tanh(self.head(hidden[-1]))


def build_velocity_actor(history: int, hidden, gru_hidden: int = 0, terms=None):
    """The velocity actor selected by config: gru_hidden > 0 selects the GRU."""
    if gru_hidden:
        return VelocityActorGRU(history, terms, tuple(hidden), gru_hidden)
    return VelocityActor(history, tuple(hidden))


def architecture(gru_hidden: int = 0) -> str:
    return ARCHITECTURE_GRU if gru_hidden else ARCHITECTURE
