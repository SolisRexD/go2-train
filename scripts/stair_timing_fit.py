"""Fit a causal next-latency classifier on simulated, timestamped receipts (CPU)."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from stair_delay import HISTORY, MAX_LAG, Timing


def samples(n, length, seed, holdout=False):
    gen = torch.Generator().manual_seed(seed)
    def rand(*shape):
        return torch.rand(*shape, generator=gen)
    tick = torch.arange(length)[None, :]
    # Constant, piecewise-constant, bursts, and independently jittered streams.
    change = torch.tensor([0., .018, .055, .11, .22, .45])[torch.arange(n) % 6, None]
    if holdout:
        change = torch.tensor([0., .031, .075, .17])[torch.arange(n) % 4, None]
    latest = (tick*(rand(n, length) < change)).cummax(1).values
    lag = (rand(n, length)*4).long().gather(1, latest)
    if not holdout:
        # Include no-transport local controllers in the prior at cold start.
        lag[::17] = 0
    jitter = (rand(n, length) < .09) & (change > .1)
    lag = (lag + jitter.long()).clamp(max=MAX_LAG)
    # At the end of tick t the latest delivered packet has the smallest age
    # a with lag[t-a] <= a. Padding is not a receipt. Exclude tick t itself.
    codes = torch.full_like(lag, MAX_LAG+1)
    for age in reversed(range(MAX_LAG+1)):
        arrived = lag[:, :length-age] <= age
        codes[:, age:].masked_fill_(arrived, age)
    hist = F.pad(codes[:, :-1], (HISTORY, 0), value=5).unfold(1, HISTORY, 1).flip(2)
    return hist.flatten(0, 1), lag.flatten()


def encode(h):
    return torch.eye(6)[h][:, :, :5]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=81723)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    model = Timing()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    x, y = samples(12288, 96, a.seed)
    xv, yv = samples(1536, 128, a.seed+1, True)
    report = dict(seed=a.seed, samples=len(y), validation=len(yv), epochs=[], hardware_ready=False,
                  deployment_allowed=False)
    for epoch in range(5):
        for ids in torch.randperm(len(y)).split(2048):
            logits = model(encode(x[ids]))
            loss = F.cross_entropy(logits, y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            h = torch.cat([model(encode(v)).argmax(1) for v in xv.split(8192)])
            err = (h-yv).abs().float()
            result = dict(accuracy=float((err==0).float().mean()), mae_ms=float(20*err.mean()),
                          startup=int(h[0]), stable_ms=float(20*err.view(-1,128)[::4,6:].mean()))
            report['epochs'].append(result)
            print(epoch, result, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out)
    a.out.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
