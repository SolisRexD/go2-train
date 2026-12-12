"""A symmetric, history-dependent gait correction learned from complete stair flights."""
import torch

from .residual import BlindResidual


class StairPolicy(BlindResidual):
    # Two leg pairs x (bias, swing, flexion, uphill, uphill*swing, tracking lag)
    # x (leg retraction, fore-aft). Shared between left and right.
    size = 24

    def __init__(self, prior, names, consts, *, mixed=False):
        self.mixed = mixed
        super().__init__(prior, names, consts, 0.)
        self.register_buffer('weights', torch.zeros(1, self.size))

    def targets(self, f, mask):
        q = super().targets(f, mask).reshape(-1, 2, 2, 3)
        # Estimate gait phase from the frozen policy's flexion and motion, not a
        # clock. Lag is target minus measured thigh angle over the last 60 ms.
        measured = f[:, -3:, 6:18].index_select(2, self.idx) + self.q0
        prev = f[:, -3:, 30:42].index_select(2, self.idx)*self.scale + self.q0
        lag = ((prev-measured)*mask[:, -4:-1, None]).mean(1).reshape_as(q)
        swing = ((measured[:, -1].reshape_as(q)[..., 2]-q[..., 2])*2.5).clamp(-1, 1)
        flex = ((-q[..., 2]-1.65)*1.8).clamp(-1, 1)
        uphill = (-(f[:, -4:, 3]*mask[:, -4:]).sum(1)).clamp(0, 1)[:, None, None].expand_as(flex)
        features = torch.stack([torch.ones_like(swing), swing, flex, uphill, uphill*swing,
                                (lag[..., 1]*4).clamp(-1, 1)], -1)
        w = self.weights.reshape(-1, 2, 1, 6, 2)
        delta = (features.unsqueeze(-1)*w).sum(-2).tanh()
        # Ramp in only for forward travel. The stance, reverse, yaw and purely
        # lateral commands retain the prior's targets exactly.
        forward = (f[:, -1, 42]/.45).clamp(0, 1)[:, None, None]
        if self.mixed:
            # Never persist a high-step pattern at running speed. Smoothly
            # reduce the lift when gravity indicates a steep descent.
            taper = ((1.-f[:, -1, 42])/.24).clamp(0, 1)
            down = ((f[:, -4:, 3]*mask[:, -4:]).mean(1)-.04).clamp(0, .18)
            forward = forward*(taper*(1.-4*down))[:, None, None]
        lift = delta[..., 0]*.24*forward
        reach = delta[..., 1]*.12*forward
        dq = torch.stack([torch.zeros_like(lift), .5*lift-reach, -lift], -1)
        return (q+dq).flatten(1).clamp(self.lo, self.hi)
