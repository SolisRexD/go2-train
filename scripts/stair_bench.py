"""Fixed-height, four-riser blind stair tests in native MuJoCo, independent of Warp."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from terrain_study_native import Trial

HEIGHTS = (8, 12, 15, 17)


def cases(seed, repeats):
    for rep in range(repeats):
        rng = np.random.default_rng(seed + rep)
        tread = (.28, .32, .36)[rep % 3]
        approach = rng.uniform(.85, 1.35)
        speed = (.55, .70)[(rep // 3) % 2]
        for h in HEIGHTS:
            for direction in ('up', 'down'):
                yield Trial('stairs_' + direction, seed + rep, False,
                            staircase=(h/100, tread, approach, speed))


@torch.inference_mode()
def rollout(policy, group, seconds=8, capture=None, *, preview=None, substep=None):
    for step in range(round(seconds / .02)):
        active = [g for g in group if not g.fell]
        if not active:
            break
        for g in active:
            g.observation(step*.02)
        x = torch.from_numpy(np.stack([g.hist for g in active]))
        if preview is not None:
            preview.prepare(active, x)
        actions = policy(x, torch.from_numpy(np.stack([g.mask for g in active])))
        if preview is not None:
            actions = preview(policy, active, x, actions, step)
        actions = actions.numpy()
        if not np.isfinite(actions).all():
            raise FloatingPointError('policy output')
        for g, a in zip(active, actions):
            g.step(a, step*.02, substep=substep)
            if capture is not None:
                capture(g, step)
    return [g.result() for g in group]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actors', nargs='+', type=Path)
    p.add_argument('--seed', type=int, default=61300)
    p.add_argument('--repeats', type=int, default=12)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    results = {}
    for model in args.actors:
        policy = torch.jit.load(str(model), map_location='cpu').eval()
        group = list(cases(args.seed, args.repeats))
        rows = results[model.stem] = rollout(policy, group)
        for h in HEIGHTS:
            for direction in ('up', 'down'):
                r = [t for t in rows if t['case'] == 'stairs_'+direction and t['domain']['height_m'] == h/100]
                print(model.stem, h, direction, sum(t['clear_and_survive'] for t in r), '/', len(r),
                      'falls', sum(t['falls'] for t in r), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, allow_nan=False))


if __name__ == '__main__':
    main()
