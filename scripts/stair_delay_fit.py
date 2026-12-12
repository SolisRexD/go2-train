"""Closed-loop delayed Go2 imitation, hard-domain mining and paired Warp evaluation."""
import argparse
import json
import hashlib
import random
from pathlib import Path
import time

from stair_fit import (ROOT, SHA256, TRAIN, TEST, StairPolicy, make_env, simulate,
                       st, torch)
from stair_preview_fit import Preview
from stair_delay import Forecaster, Stream, features, pack, MAX_LAG, LONG_GAIN, LEARNED, load_timing, load_strength

# end-to-end latency in 20 ms ticks, perturbation severity. Jitter: one extra
# tick in short bursts. Switch: three long intervals with different latencies.
DOMAINS = {'clean': (0, 0.), '20ms': (1, 0.), '40ms': (2, 0.), '60ms': (3, 0.),
           'noise': (0, 1.), 'mixed20': (1, 1.), 'mixed40': (2, 1.),
           'mixed60': (3, 1.), 'jitter': (4, 1.), 'switch': (5, 1.)}


STANDARD = tuple(DOMAINS)
VARIABLE = ['changes', 'bursts', 'rapid']
DOMAINS.update({name: (i+6, 1.) for i, name in enumerate(VARIABLE)})
ATTACKS = [f'push-{period}-{side}' for period in (92, 122, 152, 182) for side in ('L', 'R')]
DOMAINS.update({name: (3, 1.) for name in ATTACKS})
POOL = ['20ms','40ms','60ms','mixed20','mixed40','mixed60','jitter','switch']


def atlas(seed):
    """Known terrain families, new continuous dimensions for each atlas seed (cm)."""
    rng = random.Random(seed)
    stairs = [(sign*rng.uniform(5, 18), rng.uniform(25, 39)) for sign in (1, -1) for _ in range(11)]
    thresholds = [(rng.uniform(3, 15), rng.uniform(4, 16)) for _ in range(5)]
    gaps = [(-rng.uniform(6, 22), rng.uniform(3, 12)) for _ in range(4)]
    return stairs + thresholds + gaps + [(0, 30)]


class Channel:
    def __init__(self, domains, modes, model, collect=False, gains=None, timing=None, wide=False, strength_weights=None):
        self.strength_weights = strength_weights
        self.wide = wide
        self.timing_model = timing
        self.gains = gains
        self.domains, self.modes, self.model, self.collect = domains, modes, model, collect

    def reset(self, robot, actor, preview, m, seed, steps):
        self.robot, self.actor, self.p = robot, actor, preview
        self.steps = steps
        dev = robot.data.joint_pos.device
        self.dev = dev
        pop = len(self.modes)
        n = m*pop
        mode = torch.tensor(self.modes, device=dev).repeat_interleave(m)
        neutral = actor.q0.expand(n, -1)
        long_gain = torch.tensor(self.gains, device=dev).repeat_interleave(m) if self.gains else 1.
        self.stream = Stream(neutral, mode, self.model, long_gain, self.timing_model, self.strength_weights)
        self.gen = torch.Generator(device=dev).manual_seed(seed+20409)
        self.m = m
        d = torch.tensor([DOMAINS[name] for name in self.domains], device=dev)
        domain = d.repeat_interleave(m//len(d), 0).repeat(pop, 1)
        self.level = domain[:, 1:]
        self.lag = domain[:, 0].long()
        self.bias = self.draw(12)*.012*self.level
        self.std = torch.tensor([.035]*3+[.010]*3+[.003]*12+[.15]*12, device=dev)
        self.edges = preview.edges
        self.tops = preview.tops
        self.edge_error = self.draw(4)*.018*self.level
        self.top_error = self.draw(4)*.012*self.level
        self.push = self.draw(2)*torch.tensor([18., 38.], device=dev)*self.level
        self.start = (130 + self.draw(1)*43).long()
        self.duration = torch.full_like(self.start, 4)
        if self.wide:
            self.duration = (4.5+2.49*self.draw(1)).long()
            self.start = (153+81*self.draw(1)).long()
            self.push *= 1.25
            self.edge_error *= 1.40
            self.top_error *= 1.35
            self.bias *= 1.3
            self.level = self.level * (1.+.4*self.draw(1))
        if any(name in ATTACKS for name in self.domains):
            # Discrete adversary: choose start time and side of a bounded 80 ms
            # pulse. The next round oversamples the worst two interventions.
            profiles = [name.split('-') if name in ATTACKS else ('', '0', '') for name in self.domains]
            attack = torch.tensor([[int(k), 45 if side == 'L' else -45] for _, k, side in profiles], device=dev)
            attack = attack.repeat_interleave(m//len(profiles), 0).repeat(pop, 1)
            chosen = attack[:, 0] > 0
            self.duration[chosen, 0] = 4
            self.start[chosen, 0] = attack[chosen, 0]
            self.push[chosen, 0] = -20.
            self.push[chosen, 1] = attack[chosen, 1].float()
        self.variable = any(name in VARIABLE for name in self.domains)
        if self.variable:
            # Piecewise constant latencies or short 60ms bursts. Use an independent
            # generator so changing the schedule does not change injected noise.
            gen = torch.Generator(device=dev).manual_seed(seed+80413)
            ticks = torch.arange(steps, device=dev)[None, :]
            prob = torch.where(self.lag[:m,None] == 6, .022, .14)
            change = torch.rand(m, steps, device=dev, generator=gen) < prob
            last = (ticks*change).cummax(1).values
            lags = torch.randint(4, (m, steps), device=dev, generator=gen).gather(1, last)
            burst = torch.where(torch.rand(m, steps, device=dev, generator=gen) < .24, 3, 1)
            self.schedule = torch.where(self.lag[:m,None] == 7, burst.gather(1, last), lags).repeat(pop, 1)
        self.zero = torch.zeros(n, 1, 3, device=dev)
        self.timing = torch.zeros(n, 3, device=dev)
        if self.collect:
            self.samples = []

    def draw(self, columns, normal=False):
        shape = (self.m, columns)
        if normal:
            x = torch.randn(shape, device=self.dev, generator=self.gen)
        else:
            x = torch.rand(shape, device=self.dev, generator=self.gen)*2-1
        return x.repeat(len(self.modes), 1)

    def sense(self, frame, k):
        noise = self.draw(30, True)*self.std*self.level
        noise[:, 6:18] += self.bias
        frame[:, :30] += noise
        self.p.edges = self.edges + self.edge_error
        self.p.tops = self.tops + self.top_error
        pulse = (k >= self.start) & (k < self.start+self.duration)
        force = self.zero.clone()
        force[:, 0, :2] = self.push * pulse
        self.robot.write_external_wrench_to_sim(force, self.zero, body_ids=[0])
        return frame, self.robot.data.joint_pos + noise[:, 6:18]

    def dispatch(self, frames, teacher, alive, k):
        p, actor = self.p, self.actor
        f = frames[:, -1]
        x = features(f[:, :3], f[:, 3:6], f[:, 6:18].index_select(1, actor.idx)+actor.q0,
                     f[:, 18:30].index_select(1, actor.idx),
                     f[:, 30:42].index_select(1, actor.idx)*actor.scale+actor.q0,
                     f[:, 42:], teacher, p.feet.index_select(1, p.swap), p.edges, p.tops, p.rises)
        p.edges, p.tops = self.edges, self.tops  # scoring uses physical geometry
        issued = self.stream.predict(x, teacher, actor.lo, actor.hi)
        if k % 5 == 0:
            self.jitter = (self.draw(1)[:, 0] > .4).long()
        delay = torch.where(self.lag == 4, 1+self.jitter, self.lag)
        delay = torch.where(self.lag == 5, (1 if k < 100 else 3 if k < 245 else 2), delay)
        if self.variable:
            delay = torch.where(self.lag >= 6, self.schedule[:, k], delay)
        self.timing[:, 0] += (self.stream.horizon - delay).abs()
        self.timing[:, 1] += delay
        applied = self.stream.deliver(issued, delay, k)
        self.timing[:, 2] += (teacher-applied).abs().mean(1)
        if self.collect:
            if self.wide:
                self.samples.append((x, teacher, issued, alive.clone(), self.stream.horizon))
            else:
                self.samples.append((x, teacher, applied, alive.clone()))
        return applied

    def metrics(self):
        err, age, diff = (self.timing/self.steps).unbind(1)
        return dict(estimate_mae_ms=20*err, requested_ms=20*age, command_mae=diff)

    def dataset(self):
        return tuple(torch.stack(col) for col in zip(*self.samples))


def update(model, opt, data, batches, dev, adversarial):
    x, y, u, alive, *causal = data
    length, n = x.shape[:2]
    offsets = torch.arange(MAX_LAG, device=dev)
    loss_sum = torch.zeros((), device=dev)
    for _ in range(batches):
        t = torch.randint(1, length-MAX_LAG, (2048,), device=dev)
        i = torch.randint(n, t.shape, device=dev)
        if causal:
            # Use only packets issued before capture. The teacher at t+h is
            # exclusively a label, even if jitter changes what actually arrives.
            t = t.clamp(min=MAX_LAG)
            h = causal[0][t, i]
            idx = t[:, None] - (h[:, None]-offsets).clamp(min=1)
            q = u[idx, i[:, None]]
        else:
            # Reproduce the original fixed-horizon pretraining experiment.
            h = torch.randint(1, MAX_LAG+1, t.shape, device=dev)
            if adversarial:
                h[:len(h)//3] = MAX_LAG
            q = u[t[:, None]+offsets, i[:, None]]
        inp = pack(x[t, i], x[t-1, i], y[t, i], q, h)
        target = y[t+h, i] - y[t, i]
        weight = (alive[t+h, i] & (h > 0)).float()
        err = model(inp)-target
        loss = (err.square().mean(1)*weight).sum()/weight.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        loss_sum += loss.detach()
    return float((loss_sum/batches).sqrt())


def summarize(stats, domains, modes):
    summaries = {}
    for j, mode in enumerate(modes):
        out = summaries[str(mode)] = {}
        for name in dict.fromkeys(domains):
            rows = [i for i, d in enumerate(domains) if d == name]
            out[name] = {k: round(float(v[j, rows].mean()), 6) for k, v in stats.items()}
    return summaries


def frozen_policy(env, dev, pop):
    preview = json.loads((ROOT/'go2-lab/weights/stair-preview.json').read_text())
    combo = json.loads((ROOT/'docs/experiments/stairs-20261213/combo.json').read_text())
    prior = ROOT/'outputs/external-policies/moe-cts/policy.pt'
    if hashlib.sha256(prior.read_bytes()).hexdigest() != SHA256:
        raise ValueError('prior checksum mismatch')
    weights = torch.tensor(preview['weights'], device=dev)[None].repeat(pop, 1)
    gains = torch.full((pop,), preview['heading_gain'], device=dev)
    actor = StairPolicy(prior, env.scene['robot'].joint_names, st.robot_consts(env), mixed=True).to(dev).eval()
    actor.weights.copy_(torch.tensor(combo['weights'], device=dev))
    return actor, weights, gains


def run(a):
    dev = 'cuda:0'
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    timing = load_timing(a.timing, dev) if a.timing else None
    head = load_strength(a.strength, dev) if a.strength else None
    model = Forecaster().to(dev)
    if a.weights:
        model.load_state_dict(torch.load(a.weights, weights_only=True, map_location=dev))
    wide = a.atlas is not None
    pool = (POOL + VARIABLE*2 + ATTACKS + ['mixed40', 'mixed60']) if wide else (POOL+ATTACKS if a.adversarial else POOL)
    if a.evaluate:
        modes = [-1]*len(a.sweep) if a.sweep else a.modes
        domains = a.domains*a.repeats
        lanes = atlas(a.atlas) if wide else TEST
    else:
        modes = [LEARNED if timing else -1]
        lanes = atlas(a.atlas) if wide else TRAIN
        domains = ['clean','noise'] * (a.worlds//(2*len(TRAIN)))
        if wide:
            domains = [pool[k%len(pool)] for k in range(a.worlds//len(lanes))]
        elif a.adversarial:
            domains = (POOL+ATTACKS) * (len(domains)//16)
        opt = torch.optim.AdamW(model.parameters(), lr=.0015, fused=True)
    names = [f'gain_{v:g}' for v in a.sweep] if a.sweep else modes
    calibration = a.sweep or [a.long_gain if a.long_gain is not None else
                              (LONG_GAIN if a.evaluate and mode != LEARNED else 1.) for mode in modes]
    if a.compare:
        # One rollout batch, matching lanes, random streams and physical parameters.
        # Two frozen predictors; route the first two groups to the old one.
        old = Forecaster().to(dev).eval()
        old.load_state_dict(torch.load(a.compare, weights_only=True, map_location=dev))
        current = model.eval()
        modes = [0, -1, LEARNED, LEARNED]
        names = ['none', 'ewma', 'learned', 'strength']
        calibration = [1., LONG_GAIN, 1., 1.]
        m = len(lanes)*len(domains)
        head = torch.cat([torch.zeros(3, 3, 3, device=dev), head]).repeat_interleave(m, 0)

        def paired(data):
            return torch.cat([old(data[:2*m]), current(data[2*m:])])

    env = make_env(lanes, len(lanes)*len(modes)*len(domains), a.seed)
    report = dict(seed=a.seed, atlas=a.atlas, lanes=lanes, modes=names, long_gain=calibration, records=[], hardware_ready=False,
                  deployment_allowed=False, transitions=0)
    try:
        actor, weights, gains = frozen_policy(env, dev, len(modes))
        for i in range(1 if a.evaluate else a.rounds):
            start = time.monotonic()
            active = paired if a.compare else (model.eval() if i or a.weights else None)
            ch = Channel(domains, modes, active, collect=not a.evaluate, gains=calibration, timing=timing, wide=wide, strength_weights=head)
            stats = simulate(env, actor, lanes, weights, len(domains), a.seed+100*i,
                             preview=Preview(gains=gains), channel=ch)
            metrics = summarize(stats, domains, names)
            record = dict(round=i, domains=domains, summary=metrics)
            report['records'].append(record)
            report['transitions'] += env.num_envs*400
            for key, group in metrics.items():
                print(i, key, 'clear/falls', ' '.join(f"{k}:{v['clear']:.3f}/{v['falls']:.3f}" for k,v in group.items()), flush=True)
            if a.evaluate:
                report['raw'] = {k: v.tolist() for k, v in stats.items()}
            else:
                data = ch.dataset()
                model.train()
                if a.adversarial:
                    opt.param_groups[0]['lr'] = (.00017 if wide else .00035) * .22**(i/a.rounds)
                elif i == 1:
                    opt.param_groups[0]['lr'] = .0006
                record['train_rmse'] = update(model, opt, data, a.initial if not i else a.updates, dev, a.adversarial)
                torch.save(model.state_dict(), a.out.with_name(f'round-{i:02}.pt'))
                del data, ch
                # Robust imitation: balance fixed latencies, then use the last third
                # of the batch for the two worst observed disturbance profiles.
                current = metrics[str(modes[0])]
                profiles = (ATTACKS+VARIABLE if wide else ATTACKS) if a.adversarial else pool
                def rank(n):
                    s = current[n]
                    return s['clear']-2*s['falls']-s['outside'] if wide else s['score']
                hard = sorted((n for n in profiles if n in current), key=rank)[:2] or ['noise']
                num = len(domains)
                domains = [pool[j%len(pool)] if j < 2*num//3 else hard[j%len(hard)] for j in range(num)]
            record['seconds'] = round(time.monotonic()-start, 2)
            print('time', record['seconds'], 'loss', record.get('train_rmse'), flush=True)
            a.out.write_text(json.dumps(report, allow_nan=False, indent=None if a.evaluate else 2))
    finally:
        env.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=75101)
    p.add_argument('--atlas', type=int, help='Seed for mixed terrain and wider perturbations')
    p.add_argument('--compare', type=Path, help='Original predictor for paired four-way testing')
    p.add_argument('--strength', type=Path, help='Learned amplitude head, mode -2 only')
    p.add_argument('--timing', type=Path)
    p.add_argument('--weights', type=Path)
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--adversarial', action='store_true')
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--worlds', type=int, default=960)
    p.add_argument('--initial', type=int, default=3500)
    p.add_argument('--updates', type=int, default=900)
    p.add_argument('--modes', nargs='+', type=int, default=[0, -1], choices=[LEARNED,-1,0,1,2,3])
    p.add_argument('--domains', nargs='+', choices=DOMAINS, default=list(STANDARD))
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--long-gain', type=float, help='Override 60 ms prediction gain')
    p.add_argument('--sweep', type=float, nargs='+', help='Compare 60 ms forecast gains')
    args = p.parse_args()
    if args.compare:
        if not (args.weights and args.strength):
            p.error('--compare needs --weights and --strength')
        args.modes = [0, -1, LEARNED]
    if args.strength and not (args.timing and args.evaluate and LEARNED in args.modes and not args.sweep):
        p.error('--strength requires evaluation with mode -2 and --timing')
    if LEARNED in args.modes and not args.timing:
        p.error('mode -2 requires --timing')
    if args.sweep and not (args.evaluate and args.weights):
        p.error('--sweep requires evaluation and weights')
    if args.evaluate and not args.weights and args.modes != [0]:
        p.error('forecast requires --weights')
    if args.atlas is not None and not args.evaluate:
        if not (args.adversarial and args.weights and args.timing and args.worlds >= 1152 and args.worlds % 32 == 0):
            p.error('mixed training needs --adversarial --weights --timing and >=1152 worlds divisible by 32')
    elif args.adversarial and (not args.weights or args.evaluate or args.worlds % (16*len(TRAIN)) or args.worlds < 384):
        p.error('adversarial fine-tuning requires a checkpoint and a multiple of 192 worlds (>=384)')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    run(args)
