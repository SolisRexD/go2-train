"""Optimize delay-compensation strength with paired whole-flight returns in Warp."""
import argparse
import json
from pathlib import Path

from stair_delay_fit import (ATTACKS, Channel, Forecaster, LEARNED, Preview, atlas,
                             frozen_policy, load_timing, make_env, simulate, torch)


@torch.no_grad()
def train(a):
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(a.seed)
    dev = 'cuda:0'
    timing = load_timing(a.timing, dev)
    model = Forecaster().to(dev)
    model.load_state_dict(torch.load(a.weights, map_location=dev, weights_only=True))
    model.eval()
    lanes = atlas(a.atlas)
    pop = 2*a.pairs + 1
    # Every candidate sees the same geometry, push, lag, sensor noise and speed.
    pool = ['mixed20', 'mixed40', 'mixed60', 'switch', 'jitter', 'changes', 'bursts', 'rapid']
    size = (len(pool)+2)*len(lanes)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    center = torch.zeros(1, 3, 3, device=dev)
    report = dict(seed=a.seed, atlas=a.atlas, lanes=lanes, pairs=a.pairs, records=[],
                  hardware_ready=False, deployment_allowed=False)
    env = make_env(lanes, size*pop, a.seed)
    try:
        actor, preview, gains = frozen_policy(env, dev, pop)
        for i in range(a.rounds):
            domains = pool+[ATTACKS[(i*2+j)%len(ATTACKS)] for j in (0, 1)]
            sigma = .21 * .3**(i/a.rounds)
            delta = sigma*torch.randn(a.pairs, 3, 3, generator=gen, device=dev)
            heads = torch.cat([center, center+delta, center-delta])
            channel = Channel(domains, [LEARNED]*pop, model, timing=timing, wide=True,
                              strength_weights=heads.repeat_interleave(size, 0))
            stats = simulate(env, actor, lanes, preview, len(domains), a.seed+100*i,
                             preview=Preview(gains=gains), channel=channel)
            means = {k: v.mean((1, 2)) for k, v in stats.items()}
            score = (means['clear']-2*means['falls']-means['outside']-.6*means['rmse']
                     -.003*means['peak_deg']-.5*means['nonfoot'])
            if not score.isfinite().all():
                raise FloatingPointError('invalid policy return')
            elite = score.topk(max(2, a.pairs//2)).indices
            center = center.lerp(heads[elite].mean(0, keepdim=True), .7)
            report['records'].append(dict(round=i, domains=domains, candidates=heads.tolist(),
                score=score.tolist(), clear=means['clear'].tolist(), falls=means['falls'].tolist()))
            report.update(weights=center[0].tolist(), transitions=(i+1)*size*pop*400)
            print(i, 'center clear/falls', float(means['clear'][0]), float(means['falls'][0]),
                  'return', float(score[0]), 'best', float(score.max()), flush=True)
            a.out.write_text(json.dumps(report, allow_nan=False, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--timing', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=92311)
    p.add_argument('--atlas', type=int, default=64127)
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--pairs', type=int, default=6)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    train(args)
