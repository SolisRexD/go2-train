"""Timestamped 50 Hz action stream and a learned lookahead for delayed execution."""
import json

import torch
from torch import nn

MAX_LAG = 3
LONG_GAIN = 1.10  # post-training calibration, applied only at the 60 ms horizon
STATE = 69
HISTORY = 12
LEARNED = -2


def features(gyro, gravity, q, dq, previous, cmd, target, feet, edges, tops, rises):
    """Input at capture time. Legs in FL FR RL RR order, absolute radians."""
    dx = edges[:, None] - feet[:, :, 0:1]
    valid = (rises[:, None] > .015) & (dx >= -.045) & (dx < .30)
    distance, idx = dx.masked_fill(~valid, 1.).min(2)
    valid = (distance < .30).float()
    level = (tops.gather(1, idx) - feet[:, :, 2]) * valid
    return torch.cat([gyro*.3, gravity*2, q, dq*.08, (previous-q)*3, cmd,
                      (target-q)*3, distance.clamp(max=.30)*4, level*6,
                      rises.gather(1, idx)*valid*6], 1)


def pack(x, last, target, queue, horizon):
    # Queue in chronological order, zero padded to the right. Missing future
    # actions are masked; actions after the prediction horizon must never enter.
    offsets = torch.arange(MAX_LAG, device=x.device)
    present = (offsets < horizon[:, None]).float()
    pending = (queue-target[:, None])*present[:, :, None]
    return torch.cat([x, (x-last).clamp(-3, 3), pending.flatten(1)*3, present], 1)


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(STATE*2+MAX_LAG*13, 256), nn.ELU(),
                                 nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 128),
                                 nn.ELU(), nn.Linear(128, 12))

    def forward(self, data):
        return self.net(data)


class Timing(nn.Module):
    """Classify the next send from 12 completed control ticks, newest first."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HISTORY*5, 64), nn.ELU(), nn.Linear(64, 32),
                                 nn.ELU(), nn.Linear(32, MAX_LAG+1))

    def forward(self, history):
        return self.net(history.flatten(1))


def load_timing(path, device='cpu'):
    model = Timing().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.eval()


def load_strength(path, device='cpu'):
    weights = torch.tensor(json.loads(path.read_text())['weights'], device=device, dtype=torch.float32)
    if weights.shape != (3, 3) or not weights.isfinite().all():
        raise ValueError('invalid strength weights')
    return weights[None]


def strength(weights, h, logits, x):
    # Three independent heads (20/40/60 ms). Regress the amplitude from
    # body pitch and timing uncertainty. At h=0 predict() bypasses the residual.
    confidence = logits.softmax(1).amax(1)
    inputs = torch.stack([torch.ones_like(confidence), (x[:, 3]*1.5).clamp(-1, 1),
                          2*(1-confidence)], 1)
    heads = (weights*inputs[:, None]).sum(2)
    z = heads.gather(1, (h-1).clamp(min=0)[:, None]).squeeze(1)
    return 1.+.35*z.tanh()


class Stream:
    """Latest available packet wins. Only completed transmissions update the estimate."""
    def __init__(self, neutral, mode, model=None, long_gain=None, timing=None, strength_weights=None):
        self.strength_weights = strength_weights
        self.long_gain = torch.where(mode == LEARNED, 1., LONG_GAIN) if long_gain is None else long_gain
        self.model = model
        self.mode = mode  # -2 learned, -1 EWMA, 0 passthrough, 1..3 fixed
        self.timing = timing
        if timing is None and (strength_weights is not None or (mode == LEARNED).any()):
            raise ValueError('learned mode requires timing weights')
        self.horizon = torch.zeros_like(mode)
        if timing is not None:
            self.history = neutral.new_zeros((len(mode), HISTORY, 5))
            self.codes = torch.eye(5, device=mode.device)
        self.rows = torch.arange(len(neutral), device=neutral.device)
        self.ages = torch.arange(MAX_LAG+1, device=neutral.device)
        self.buffer = neutral[:, None].repeat(1, MAX_LAG+1, 1)
        self.delay = torch.zeros_like(self.buffer[:, :, 0], dtype=torch.long)
        self.mean = torch.zeros_like(neutral[:, 0])
        self.last_id = torch.full_like(self.rows, -1)
        self.last_x = None

    def predict(self, x, target, lo, hi):
        if self.model is None:
            return target
        h = torch.where(self.mode < 0, self.mean.round().long(), self.mode)
        if self.timing is not None:
            logits = self.timing(self.history)
            h = torch.where(self.mode == LEARNED, logits.argmax(1), h)
        self.horizon = h
        # Stable d: packets t-d ... t-1 will run before this one. Approximate
        # that sequence with the estimated delay when delivery jitters.
        idx = (h[:, None]-1-self.ages[:MAX_LAG]).clamp(min=0)
        queue = self.buffer[self.rows[:, None], idx]
        data = pack(x, self.last_x if self.last_x is not None else x, target, queue, h)
        self.last_x = x
        gain = torch.where(h == MAX_LAG, self.long_gain, 1.)
        if self.strength_weights is not None:
            gain = torch.where(self.mode == LEARNED, strength(self.strength_weights, h, logits, x), gain)
        delta = (self.model(data)*gain[:, None]).clamp(-1.25, 1.25)
        return torch.where(h[:, None] > 0, (target+delta).clamp(lo, hi), target)

    def deliver(self, issued, latency, tick):
        self.buffer = torch.cat([issued[:, None], self.buffer[:, :-1]], 1)
        self.delay = torch.cat([latency[:, None], self.delay[:, :-1]], 1)
        age = (self.delay <= self.ages).long().argmax(1)
        packet = tick - age
        new = packet > self.last_id
        # No synthetic acknowledgement for the neutral padding at startup.
        alpha = torch.where(self.last_id < 0, 1., .28)
        self.mean = torch.where(new, self.mean+alpha*(age-self.mean), self.mean)
        self.last_id = torch.maximum(self.last_id, packet)
        if self.timing is not None:
            # Age of the most recently executed sequence number, including holds.
            # Code 4 means no real receipt yet. Zero vectors are left padding.
            code = torch.where(self.last_id >= 0, tick-self.last_id, MAX_LAG+1)
            self.history = torch.cat([self.codes[code, None], self.history[:, :-1]], 1)
        return self.buffer[self.rows, age]
