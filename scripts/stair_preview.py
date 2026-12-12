"""Ideal local riser perception and a constrained, per-leg swing correction.

Geometry is supplied by the simulator, not by a physical range sensor. Joints
and feet must share a leg order: both forelegs followed by both hindlegs.
"""
import torch

SIZE = 2 * 8 * 2
RADIUS = .022


def correction(target, measured, vx, feet, edges, tops, rises, weights, lo, hi):
    # Reduce the local profile to one nearby positive discontinuity per foot.
    # The previous lip stays visible through toe-off; fade before switching lips.
    dx = edges[:, None, :] - feet[:, :, 0:1]
    valid = (rises[:, None, :] > .015) & (dx >= -.045) & (dx < .30)
    dist, idx = dx.masked_fill(~valid, 1.).min(2)
    rise = rises.gather(1, idx)
    deficit = tops.gather(1, idx) + RADIUS - feet[:, :, 2]
    gain = ((.30-dist)/.12).clamp(0, 1) * ((dist+.045)/.055).clamp(0, 1)
    gain *= (rise/.14).clamp(0, 1) * (vx[:, None]/.45).clamp(0, 1)
    gain *= ((1.-vx[:, None])/.24).clamp(0, 1)
    q = target.reshape(-1, 4, 3)
    lag = measured.reshape_as(q) - q
    swing = (lag[..., 2]*2.5).clamp(-1, 1)
    flex = ((-q[..., 2]-1.65)*1.8).clamp(-1, 1)
    ahead = (lag[..., 1]*3).clamp(-1, 1)
    near = ((.10-dist)/.10).clamp(-1, 1)
    low = (deficit/.12).clamp(-1, 1)
    features = torch.stack([torch.ones_like(swing), swing, flex, ahead, near,
                            low, near*swing, low*ahead], -1)
    w = weights.reshape(-1, 2, 1, 8, 2)
    delta = (features.reshape(-1, 2, 2, 8, 1)*w).sum(-2).reshape(-1, 4, 2).tanh()
    lift = .58*gain*delta[..., 0]
    reach = .28*gain*delta[..., 1]
    dq = torch.stack([torch.zeros_like(lift), .5*lift-reach, -lift], -1)
    return (target + dq.flatten(1)).clamp(lo, hi)


def hold_course(gyro, gravity, command, visible, error, active, gain):
    """Keep the operator's approach heading while walking straight over a rise.

    Integrate Euler yaw rate from the body gyro and gravity, without true pose.
    Turning, stopping or leaving forward mode relinquishes the heading lock.
    """
    straight = (command[:, 0] > .2) & (command[:, 0] < 1.) & (command[:, 1:].abs().amax(1) < .01)
    enabled = (active | visible) & straight
    denom = gravity[:, 1:].square().sum(1).clamp(min=.25)
    rate = -(gravity[:, 1:] * gyro[:, 1:]).sum(1)/denom
    error = torch.where(enabled, (error + .02*rate).clamp(-.65, .65), 0.)
    yaw = command[:, 2] - (gain*error).clamp(-.65, .65)
    return yaw, error, enabled


def rise_visible(feet, edges, rises):
    dx = edges[:, None, :] - feet[:, :, 0:1]
    return ((rises[:, None, :] > .015) & (dx > 0) & (dx < .30)).any((1, 2))
