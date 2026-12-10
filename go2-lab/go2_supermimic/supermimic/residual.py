"""A bounded, blind residual on a frozen gait. The prior is stateless here:
the history is explicit so simulation, BPTT, and LowState replay agree."""
import torch
from torch import nn

from .driver import JOINTS, _default
from .temporal import split_observation


class FixedScale(nn.Module):
    def update(self, obs):
        pass  # feature scales are part of the frozen prior's input contract


class BlindResidual(nn.Module):
    def __init__(self, path, names, consts, limit):
        super().__init__()
        if not 0 <= limit <= .2:
            raise ValueError("residual limit must be in [0,.2] radians")
        prior = torch.jit.load(str(path), map_location="cpu").eval()
        if list(prior.feature_dims) != [3,3,3,12,12,12] or prior.history_len != 10:
            raise ValueError("unexpected gait prior layout")
        self.hist_norm = prior.actor_obs_normalizer
        self.single_norm = prior.single_obs_normalizer
        self.encoder = prior.student_moe_encoder
        self.gait = prior.actor
        self.requires_grad_(False)
        self.norm = FixedScale()
        idx = torch.tensor([list(names).index(n) for n in JOINTS])
        self.register_buffer("idx", idx)
        self.register_buffer("inv", idx.argsort())
        self.register_buffer("q0", consts.default_q[0].detach().cpu()[idx])
        self.register_buffer("scale", consts.action_scale[0].detach().cpu()[idx])
        self.register_buffer("neutral", torch.tensor([_default(n) for n in JOINTS]))
        self.register_buffer("cmd_scale", torch.tensor([.5,1.,1.]))
        limits = consts.soft_limits[0].detach().cpu()[idx]
        self.register_buffer("lo", limits[:,0])
        self.register_buffer("hi", limits[:,1])
        self.head = nn.Sequential(nn.Linear(45*3,96),nn.ELU(),nn.Linear(96,64),nn.ELU(),nn.Linear(64,12))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.limit = float(limit)
        self.sim_sensor_lag = 0

    def targets(self, f, mask):
        # f: last 11 physical frames, terms in simulator joint order.
        # Return joint targets in teacher order (FL, FR, RL, RR); no terrain input.
        valid = mask[:,-10:,None]
        previous_valid = mask[:,-11:-1,None]
        f = f[:,-10:]
        parts = (f[:,:,:3]*.25, f[:,:,3:6], f[:,:,42:45]*self.cmd_scale,
                 f[:,:,6:18].index_select(2,self.idx)+self.q0-self.neutral,
                 f[:,:,18:30].index_select(2,self.idx)*.05,
                 (f[:,:,30:42].index_select(2,self.idx)*self.scale+self.q0-self.neutral)*4*previous_valid)
        single = torch.cat(parts,-1)*valid
        hist = torch.cat([(p*valid).flatten(1) for p in parts],-1)
        latent,_ = self.encoder(self.hist_norm(hist))
        gait = self.gait(torch.cat([latent,self.single_norm(single[:,-1])],-1))
        residual = self.limit*torch.tanh(self.head(single[:,[0,5,9]].flatten(1)))
        return (self.neutral + .25*gait + residual).clamp(self.lo,self.hi)

    def forward(self, obs):
        f, m, _ = split_observation(obs)
        if self.sim_sensor_lag:
            # Delay measured sensors only; operator command and issued-action history
            # are local. At episode start there is no valid earlier measurement.
            old = torch.cat([f[:,:1,:30], f[:,:-1,:30]],1)
            valid = torch.cat([m[:,:1]*0,m[:,:-1]],1).bool().unsqueeze(-1)
            f = torch.cat([torch.where(valid,old,f[:,:,:30]),f[:,:,30:]],-1)
        return ((self.targets(f,m)-self.q0)/self.scale).index_select(1,self.inv)
