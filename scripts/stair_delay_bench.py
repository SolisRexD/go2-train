"""Run the delayed stream against CPU MuJoCo with unseen dynamics and disturbances."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from stair_delay import Forecaster, Stream, features, load_timing, load_strength, LEARNED, LONG_GAIN
from stair_preview_bench import DEFAULT, ProfilePolicy
from terrain_study_native import ROOT, Trial, Q0

WEIGHTS = ROOT/'go2-lab/weights/stair-delay.pt'
TIMING = ROOT/'go2-lab/weights/stair-timing.pt'
VARIABLE = ('changes', 'bursts', 'rapid')
DOMAINS = ('clean', '20ms', '40ms', '60ms', 'stress20', 'stress40', 'stress60', 'jitter', 'switch') + VARIABLE


def load(path):
    model = Forecaster()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return model.eval()


def cases(domains, repeats, seed, mixed=False):
    for domain in domains:
        for rep in range(repeats):
            rng = np.random.default_rng(seed+rep)
            tread = (.28, .32, .36)[rep % 3]
            first = rng.uniform(.85, 1.35)
            speed = (.55, .70)[rep % 2]
            stress = domain.startswith('stress') or domain in ('switch', 'jitter') + VARIABLE
            if mixed:
                # Separate physical samples by obstacle; pair each sample across modes.
                kinds = ('stairs_up', 'stairs_down')*2 + ('threshold', 'gap', 'ledge_up', 'ledge_down', 'depression')
                for j, kind in enumerate(kinds):
                    key = seed + rep*len(kinds) + j
                    terrain = None
                    if kind.startswith('stairs'):
                        terrain = (rng.uniform(.06, .18), rng.uniform(.25, .39), first, rng.uniform(.53, .75))
                    yield domain, Trial(kind, key, stress, lag_override='neither', staircase=terrain)
                continue
            for h in (.08, .12, .15, .17):
                for direction in ('up', 'down'):
                    g = Trial('stairs_'+direction, seed+rep, stress, lag_override='neither',
                              staircase=(h, tread, first, speed))
                    yield domain, g


def scenario(domain, trial):
    # Different from the training distribution, including burst intervals,
    # transition times, friction, mass, COM, motor gain and torque limits.
    rng = np.random.default_rng(4913+trial.info['seed'])
    profile = ProfilePolicy.profile(trial)
    push = np.zeros((400, 3))
    if trial.stress:
        profile[:, 0] += rng.uniform(-.02, .02, len(profile))
        profile[:, 1] += rng.uniform(-.015, .015, len(profile))
        start = int(rng.integers(90, 210))
        push[start:start+4, :2] = rng.uniform([-20., -40.], [20., 40.])
    if domain in VARIABLE:
        lag = np.empty(400, dtype=np.int64)
        interval = {'changes': (21, 88), 'bursts': (3, 12), 'rapid': (2, 15)}[domain]
        start = 0
        while start < len(lag):
            end = start+int(rng.integers(*interval))
            lag[start:end] = rng.choice([1, 3], p=[.72, .28]) if domain == 'bursts' else rng.integers(4)
            start = end
    elif domain == 'switch':
        lag = np.repeat([1, 3, 2], [112, 144, 144])
    elif domain == 'jitter':
        lag = rng.choice([1, 2], size=100, p=[.65, .35]).repeat(4)
    else:
        lag = np.full(400, 0 if domain == 'clean' else int(domain.removeprefix('stress').removesuffix('ms'))//20)
    return profile, push, lag


@torch.inference_mode()
def run(actor, model, cases, mode, capture=None, timing=None, long_gain=LONG_GAIN, strength_weights=None):
    group = [g for _, g in cases]
    n = len(group)
    preview = ProfilePolicy(DEFAULT)
    profiles, forces, delays = zip(*(scenario(name, g) for name, g in cases))
    preview.profiles.update(zip(group, profiles))
    delays = torch.tensor(np.stack(delays), dtype=torch.long)
    # The FL/FR and RL/RR exchange is its own inverse.
    idx = actor.sdk_from_teacher
    swap = torch.tensor([1, 0, 3, 2])
    neutral = torch.tensor(Q0, dtype=torch.float32)[idx].expand(n, -1)
    stream = Stream(neutral, torch.full((n,), mode), model if mode else None, long_gain, timing, strength_weights)
    estimates = []
    for k in range(400):
        for g in group:
            if not g.fell:
                g.observation(.02*k)
        x = torch.from_numpy(np.stack([g.hist for g in group]))
        preview.prepare(group, x)
        action = actor(x, torch.from_numpy(np.stack([g.mask for g in group])))
        teacher = preview(actor, group, x, action, k)[:, idx]
        feet, edges, tops, rises = preview.geometry
        f = x[:, -1]
        state = features(f[:, :3], f[:, 3:6], f[:, 6:18][:, idx], f[:, 18:30][:, idx],
                         f[:, 30:42][:, idx], f[:, 42:], teacher, feet[:, swap], edges, tops, rises)
        issued = stream.predict(state, teacher, actor.actor.lo, actor.actor.hi)
        estimates.append(stream.horizon)
        applied = stream.deliver(issued, delays[:, k], k)[:, idx].numpy()
        if not np.isfinite(applied).all():
            raise FloatingPointError('nonfinite predicted action')
        for j, g in enumerate(group):
            if not g.fell:
                g.d.xfrc_applied[1, :3] = forces[j][k]
                g.step(applied[j], k*.02)
                if capture:
                    capture(g, k, int(delays[j, k]), int(estimates[-1][j]))
    estimates = torch.stack(estimates, 1)
    rows = []
    for j, (name, g) in enumerate(cases):
        row = g.result()
        row.update(profile=name, lag_ticks=delays[j].tolist(), estimate_ticks=estimates[j].int().tolist())
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', type=Path)
    p.add_argument('--strength', type=Path)
    p.add_argument('--timing', type=Path, default=TIMING)
    p.add_argument('--modes', nargs='+', type=int, choices=[LEARNED, -1, 0, 1, 2, 3], default=[0, -1])
    p.add_argument('--long-gain', type=float)
    p.add_argument('--mixed', action='store_true', help='Random stairs, thresholds, gaps, ledges and depressions')
    p.add_argument('--repeats', type=int, default=6)
    p.add_argument('--seed', type=int, default=647991)
    p.add_argument('--domains', nargs='+', choices=DOMAINS, default=DOMAINS)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    actor = torch.jit.load(str(ROOT/'go2-lab/weights/stairs.ts'), map_location='cpu').eval()
    if a.strength and LEARNED not in a.modes:
        p.error('--strength requires --modes -2')
    result = {}
    for mode in a.modes:
        model = load(a.weights or (WEIGHTS.with_name('stair-delay-wide.pt') if mode == LEARNED else WEIGHTS))
        gain = a.long_gain if a.long_gain is not None else (1. if mode == LEARNED else LONG_GAIN)
        rows = run(actor, model, list(cases(a.domains, a.repeats, a.seed, a.mixed)), mode,
                   timing=load_timing(a.timing) if mode == LEARNED else None, long_gain=gain,
                   strength_weights=load_strength(a.strength) if mode == LEARNED and a.strength else None)
        result[str(mode)] = rows
        for name in a.domains:
            subset = [r for r in rows if r['profile'] == name]
            print(mode, name, sum(r['clear_and_survive'] for r in subset), '/', len(subset),
                  'falls', sum(r['falls'] for r in subset), flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
