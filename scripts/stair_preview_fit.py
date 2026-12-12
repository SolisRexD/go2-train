"""Train or compare terrain-preview residuals in the original stair Warp loop."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from stair_fit import (ROOT, SHA256, StairPolicy, TEST, TRAIN, make_env, simulate,
                       st, summary, torch)
from stair_preview import RADIUS, SIZE, correction, hold_course, rise_visible


class Preview:
    def __init__(self, stabilize=False, gains=None):
        self.gains = gains
        self.stabilize = stabilize

    def reset(self, robot, origins, lane, lanes, weights):
        self.weights = weights
        if self.gains is not None:
            self.gain = self.gains.repeat_interleave(len(lane)//len(self.gains))
            self.error = torch.zeros_like(self.gain)
            self.active = torch.zeros_like(self.gain, dtype=torch.bool)
        self.robot = robot
        self.last_rate = robot.data.root_link_ang_vel_b[:, :2].clone()
        self.accel = torch.zeros_like(lane, dtype=origins.dtype)
        dev = origins.device
        hw = torch.tensor(lanes, device=dev)[lane] * .01
        ticks = torch.arange(4, device=dev)[None, :]
        self.edges = origins[:, 0:1] + 1.1 + hw[:, 1:] * ticks
        self.rises = hw[:, :1].expand(-1, 4)
        self.tops = self.rises * (1 + ticks)
        if any(w < 20 for _, w in lanes):
            # Match both faces of each narrow feature in Flight.function.
            narrow = hw[:, 1:] < .20
            start = origins[:, 0:1] + 1.1
            w = hw[:, 1:]
            pair = torch.cat([w*0, w, .70+w, .70+2*w], 1)
            levels = (ticks % 2 == 0).float()
            self.edges = torch.where(narrow, start+pair, self.edges)
            self.rises = torch.where(narrow, hw[:, :1]*(2*levels-1), self.rises)
            self.tops = torch.where(narrow, hw[:, :1]*levels, self.tops)
        self.feet = st.limb_positions_w(robot)['feet']
        self.seen = torch.zeros(len(lane), 4, 4, device=dev, dtype=torch.bool)
        self.margin = torch.zeros_like(self.seen, dtype=torch.float32) - .12
        self.swap = torch.tensor([1, 0, 3, 2], device=dev)

    def steer(self, frames, cmd):
        if self.gains is not None:
            visible = rise_visible(self.feet, self.edges, self.rises)
            yaw, self.error, self.active = hold_course(frames[:, -1, :3], frames[:, -1, 3:6],
                                                       cmd, visible, self.error, self.active, self.gain)
            frames[:, -1, 44] = yaw

    def act(self, actor, target, measured, vx):
        # Teacher joint targets FL FR RL RR; site positions FR FL RR RL.
        return correction(target, measured.index_select(1, actor.idx), vx,
                          self.feet.index_select(1, self.swap), self.edges, self.tops,
                          self.rises, self.weights, actor.lo, actor.hi)

    def observe(self, feet, alive):
        # First approach of the sphere's leading point to each riser. Interpolate
        # before contact, so scraping up the face cannot earn a clean step.
        x = self.edges[:, None, :] - RADIUS - .004
        prev = self.feet[:, :, 0:1]
        now = feet[:, :, 0:1]
        mask = (prev < x) & (now >= x) & ~self.seen & alive[:, None, None]
        alpha = ((x-prev)/(now-prev).clamp(min=1e-6)).clamp(0, 1)
        z = torch.lerp(self.feet[:, :, 2:3], feet[:, :, 2:3], alpha)
        self.margin = torch.where(mask, z - RADIUS - self.tops[:, None, :], self.margin)
        self.seen |= mask
        self.feet = feet
        rate = self.robot.data.root_link_ang_vel_b[:, :2]
        self.accel += alive * (rate-self.last_rate).norm(dim=-1) / .02
        self.last_rate = rate.clone()

    def score(self, s, count):
        clean = (self.margin >= 0).float()
        s.update(accel=self.accel/count, clean=clean.mean((1, 2)), front=clean[:, :2].mean((1, 2)),
                 hind=clean[:, 2:].mean((1, 2)), first=clean[:, :2, 0].mean(1),
                 margin=self.margin.clamp(-.18, .05).mean((1, 2)))
        s['score'] += (2.8*s['clean'] + .75*s['first'] + 7*s['margin']
                       - 16*s['edge'] - 4*s['nonfoot'] - .8*s['course'])

        if self.stabilize:
            extra = (self.margin-.065).clamp(min=0).mean((1, 2))
            s['score'] += (2*s['clear'] - 5*s['rmse'] - .085*(s['peak_deg']-21).relu()
                           - 1.2*s['course'] - 9*extra - .035*s['accel'] - 3*s['slow'])


def run(args, env, lanes):
    dev = env.device
    prior = ROOT/'outputs/external-policies/moe-cts/policy.pt'
    if hashlib.sha256(prior.read_bytes()).hexdigest() != SHA256:
        raise ValueError('prior checksum mismatch')
    actor = StairPolicy(prior, env.scene['robot'].joint_names, st.robot_consts(env), mixed=True).to(dev).eval()
    combo = json.loads((ROOT/'docs/experiments/stairs-20261213/combo.json').read_text())
    actor.weights.copy_(torch.tensor(combo['weights'], device=dev))
    base = torch.zeros(1, SIZE, device=dev)
    report = dict(seed=args.seed, repeats=args.repeats, lanes=lanes, hardware_ready=False,
                  deployment_allowed=False, prior_sha256=SHA256)
    if args.evaluate:
        records = [json.loads(path.read_text()) for path in args.evaluate]
        models = [r['weights'] for r in records]
        gains = [0.] + [r.get('heading_gain', 0.) for r in records]
        variants = torch.cat([base, torch.tensor(models, device=dev)])
        names = ['blind']+[path.stem for path in args.evaluate]
        if args.ablate:
            split = variants[-1:].repeat(2, 1)
            split[0, SIZE//2:] = 0
            split[1, :SIZE//2] = 0
            variants = torch.cat([variants, split])
            names.extend(['front_only', 'hind_only'])
            gains.extend([gains[-1]]*2)
        if args.heading_gains:
            variants = torch.cat([variants, variants[-1:].repeat(len(args.heading_gains), 1)])
            gains.extend(args.heading_gains)
            names.extend([f'hold_{g:g}' for g in args.heading_gains])
        preview = Preview(gains=torch.tensor(gains, device=dev) if any(gains) else None)
        stats = simulate(env, actor, lanes, variants, args.repeats, args.seed, preview=preview)
        report['heading_gains'] = gains
        report.update(names=names, weights=variants.tolist(),
                      raw={k: v.tolist() for k, v in stats.items()})
        for i, name in enumerate(report['names']):
            print(name, summary({k: v[:, :, :12] for k, v in stats.items()}, i))
        args.out.write_text(json.dumps(report, allow_nan=False))
        return
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    center = base.clone()
    if args.stabilize:
        center.copy_(torch.tensor(json.loads(args.stabilize.read_text())['weights'], device=dev))
        report['initial_weights'] = center[0].tolist()
    records = []
    for i in range(args.generations):
        start = time.monotonic()
        eps = torch.randn(args.pairs, SIZE, generator=gen, device=dev)
        sigma = (.12 if args.stabilize else .21) * .32**(i/args.generations)
        variants = center + sigma*torch.cat([eps, -eps])
        candidates = torch.cat([base, center, variants])
        stats = simulate(env, actor, lanes, candidates, args.repeats, args.seed+100+i, preview=Preview(bool(args.stabilize)))
        scores = stats['score'].mean((1, 2))
        if not scores.isfinite().all():
            raise FloatingPointError('nonfinite rollout')
        elites = variants[scores[2:].topk(max(2, args.pairs//3)).indices]
        records.append(dict(generation=i, seconds=round(time.monotonic()-start, 2),
                            base=summary(stats, 0), center=summary(stats, 1),
                            weights=center[0].tolist(), best=float(scores[2:].max())))
        center = (.25*center + .75*elites.mean(0, keepdim=True)).clamp(-1.2, 1.2)
        print(i, records[-1]['seconds'], records[-1]['base'], records[-1]['center'], flush=True)
        report.update(pairs=args.pairs, transitions=(i+1)*env.num_envs*400,
                      records=records, weights=center[0].tolist())
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pairs', type=int, default=24)
    p.add_argument('--generations', type=int, default=36)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--seed', type=int, default=48401)
    p.add_argument('--out', type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--evaluate', type=Path, nargs='+')
    mode.add_argument('--stabilize', type=Path, help='Continue with tilt, speed and excessive lift penalties')
    p.add_argument('--ablate', action='store_true', help='Also evaluate the last model with one leg pair disabled')
    p.add_argument('--heading-gains', type=float, nargs='+', default=[])
    args = p.parse_args()
    if args.heading_gains and (args.ablate or not args.evaluate):
        p.error('--heading-gains requires --evaluate without --ablate')
    if args.ablate and not args.evaluate:
        p.error('--ablate requires --evaluate')
    inputs = args.evaluate or ([args.stabilize] if args.stabilize else [])
    if args.out.resolve() in {path.resolve() for path in inputs}:
        p.error('use a separate output file to preserve the weights')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    lanes = TEST if args.evaluate else [(h, t) for h, t in TRAIN if h > 0]
    pop = 1+len(args.evaluate)+2*args.ablate+len(args.heading_gains) if args.evaluate else 2+2*args.pairs
    env = make_env(lanes, len(lanes)*pop*args.repeats, args.seed)
    try:
        run(args, env, lanes)
    finally:
        env.close()


if __name__ == '__main__':
    main()
