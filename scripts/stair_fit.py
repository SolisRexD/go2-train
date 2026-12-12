"""Paired population training of a small proprioceptive residual in MuJoCo Warp."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from go2_platform import ROOT, configure_environment, install_compatibility
from download_velocity_driver import SHA256

configure_environment()
install_compatibility()
import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from go2_supermimic.supermimic import state as st
from go2_supermimic.supermimic.stair import StairPolicy
from go2_supermimic.supermimic.train import nominalize_env_cfg

# Signed rise (cm), tread (cm). A negative rise is a separate descending flight.
TRAIN = [(8, 33), (12, 29), (14, 34), (15, 27), (16, 31), (17, 35),
         (17, 29), (18, 32), (-12, 30), (-15, 34), (-17, 29), (0, 30)]
# In mixed training, narrow (<20 cm) features are pairs of thresholds or gaps.
MIXED = TRAIN + [(-20, 6), (-20, 8), (-18, 10), (-12, 9), (6, 5), (9, 8), (12, 11), (15, 14)]
TEST = [(h, t) for h in (8, 12, 15, 17, -8, -12, -15, -17) for t in (28, 32, 36)]


@dataclass(kw_only=True)
class Flight(SubTerrainCfg):
    rise: float
    tread: float

    def function(self, difficulty, spec, rng):
        body = spec.body('terrain')
        boxes = []
        if self.tread < .20:
            edges = [0., 2.1, 2.1+self.tread, 2.8+self.tread, 2.8+2*self.tread, self.size[0]]
            levels = (0, 1, 0, 1, 0)
        else:
            edges = [0., *(2.1+j*self.tread for j in range(4)), self.size[0]]
            levels = range(5)
        for a, b, j in zip(edges, edges[1:], levels):
            z = j*self.rise
            box = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=((a+b)*.5, self.size[1]*.5, (z-1)*.5),
                size=((b-a)*.5, self.size[1]*.5, (z+1)*.5))
            boxes.append(TerrainGeometry(geom=box))
        return TerrainOutput(origin=np.array([1., self.size[1]*.5, 0.]), geometries=boxes)


def make_env(lanes, n, seed):
    cfg = load_env_cfg('Go2-Velocity-Terrain-v2')
    nominalize_env_cfg(cfg)
    cfg.scene.num_envs = n
    cfg.seed = seed
    gen = cfg.scene.terrain.terrain_generator
    gen.num_rows, gen.num_cols = 1, len(lanes)
    gen.sub_terrains = {str(i): Flight(rise=h/100, tread=w/100) for i, (h,w) in enumerate(lanes)}
    # Drive the same Go2 articulation and physical contacts, but collect the
    # 11 frames explicitly. No terrain scan, command generator or learned value.
    cfg.commands = {}
    cfg.metrics = {}
    cfg.rewards = {}
    cfg.terminations = {'time_out': cfg.terminations['time_out']}
    group = cfg.observations['actor']
    group.terms = {'joint_pos': group.terms['joint_pos']}
    group.terms['joint_pos'].history_length = 0
    cfg.scene.sensors = tuple(x for x in cfg.scene.sensors if x.name in
                              ('feet_ground_contact', 'nonfoot_ground_contact'))
    return ManagerBasedRlEnv(cfg=cfg, device='cuda:0')

@torch.no_grad()
def simulate(env, actor, lanes, candidates, repeats, seed, steps=400, preview=None, channel=None):
    dev, n, m = env.device, env.num_envs, len(lanes)*repeats
    pop = len(candidates)
    assert n == pop*m and abs(env.step_dt-.02) < 1e-7
    if preview is None:
        actor.weights = candidates.repeat_interleave(m, dim=0)
    gen = torch.Generator(device=dev).manual_seed(seed)
    lane = torch.arange(n, device=dev) % len(lanes)
    terrain = env.scene.terrain
    origins = terrain.terrain_origins[0, lane]
    terrain.terrain_types[:] = lane
    terrain.env_origins[:] = origins
    # Common initial positions and speed draws for all candidates, renewed each generation.
    terrain.env_origins[:, 0] += (torch.rand(m, generator=gen, device=dev).repeat(pop)-.5)*.54
    speed = .53 + .22*torch.rand(m, generator=gen, device=dev).repeat(pop)
    finish = origins[:, 0]+1.1+torch.tensor([.04*w if w >= 20 else .70+.02*w for _, w in lanes], device=dev)[lane]
    env.reset()
    robot = env.scene['robot']
    d = robot.data
    if preview is not None:
        preview.reset(robot, origins, lane, lanes, candidates.repeat_interleave(m, dim=0))
    if channel is not None:
        channel.reset(robot, actor, preview, m, seed, steps)
    f = torch.zeros(n, 11, 45, device=dev)
    mask = torch.zeros(n, 11, device=dev)
    a = torch.zeros(n, 12, device=dev)
    cmd = torch.zeros(n, 3, device=dev)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    done = torch.zeros_like(alive)
    fallen = torch.zeros_like(alive)
    hold, tracking, wobble, hits, jam, count, progress, tilt = torch.zeros(8, n, device=dev)
    edge, course = torch.zeros(2, n, device=dev)
    for k in range(steps):
        cmd[:, 0] = speed.clamp(max=.012*k)
        frame = torch.cat((d.root_link_ang_vel_b, d.projected_gravity_b,
                           d.joint_pos-d.default_joint_pos, d.joint_vel, a, cmd), -1)
        measured = d.joint_pos
        if channel is not None:
            frame, measured = channel.sense(frame, k)
        f = torch.cat((f[:, 1:], frame[:, None]), 1)
        mask[:, max(0, 10-k)] = 1
        if preview is not None:
            preview.steer(f, cmd)
        targets = actor.targets(f, mask)
        if preview is not None:
            targets = preview.act(actor, targets, measured, cmd[:, 0])
        if channel is not None:
            targets = channel.dispatch(f, targets, alive, k)
        a = ((targets-actor.q0)/actor.scale).index_select(1, actor.inv)
        env.step(a)
        pos = d.root_link_pos_w
        feet = st.limb_positions_w(robot)['feet']
        cos = -d.projected_gravity_b[:, 2]
        fallen |= alive & (cos < .5735764)
        in_lane = (feet[:, :, 1]-origins[:, None, 1]).abs().amax(1) < 1.95
        alive &= ~fallen & in_lane & (pos[:, 0]-origins[:, 0] > -.6) & (pos[:, 0]-origins[:, 0] < 7.6)
        if preview is not None:
            preview.observe(feet, alive)
        back = feet[:, :, 0].amin(1) - finish
        beyond = (back > .05) & (pos[:, 0] > finish+.25)
        hold = torch.where(alive & beyond, hold+1, 0.)
        done |= hold >= 20
        progress = torch.where(alive, back.clamp(-2., .35), progress)
        err = (d.root_link_lin_vel_w[:, :2]-cmd[:, :2]).square().sum(-1)
        tracking += alive*err
        wobble += alive*d.root_link_ang_vel_b[:, :2].square().sum(-1)
        tilt = torch.maximum(tilt, alive*cos.clamp(-1, 1).acos().rad2deg())
        contacts = env.scene['nonfoot_ground_contact'].data.force_history
        hits += alive*(contacts.norm(dim=-1).amax((1, 2)) > 2.)
        jam += alive*(d.root_link_lin_vel_w[:, 0] < .15)*(cmd[:, 0] > .45)
        if actor.mixed:
            force = env.scene['feet_ground_contact'].data.force_history
            edge += alive*((force[..., 0].abs() > force[..., 2].abs()) &
                           (force[..., 0].abs() > 10.)).any((1, 2))
            course += alive*((pos[:, 1]-origins[:, 1]).abs() + 1-d.heading_w.cos())
        count += alive
    count.clamp_(min=1)
    clear = done & alive
    score = (2*clear.float() + progress - 5*(~alive).float() - 3*jam/count - 6*hits/count
             - 2*(tracking/count).sqrt() - .1*wobble/count - .01*tilt)
    if actor.mixed:
        score -= 5*edge/count + .6*course/count + (tracking/count).sqrt()
    stats = dict(clear=clear, falls=fallen, outside=~alive & ~fallen, rmse=(tracking/count).sqrt(),
                 nonfoot=hits/count, slow=jam/count, peak_deg=tilt, score=score)
    if preview is not None:
        stats.update(edge=edge/count, course=course/count)
        preview.score(stats, count)
    if channel is not None:
        stats.update(channel.metrics())
    return {k: v.float().reshape(pop, repeats, len(lanes)) for k, v in stats.items()}


def summary(stats, index):
    return {k: round(float(v[index].mean()), 6) for k, v in stats.items()}

@torch.no_grad()
def train(args, env, actor):
    dev = env.device
    center = torch.zeros(1, actor.size, device=dev)
    lanes = MIXED if args.transfer else TRAIN
    if args.transfer:
        center.copy_(torch.tensor(json.loads(args.transfer.read_text())['weights'], device=dev))
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    records = []
    for i in range(args.generations):
        start = time.monotonic()
        eps = torch.randn(args.pairs, actor.size, generator=gen, device=dev)
        sigma = (.115 if args.transfer else .20) * .4**(i/args.generations)
        variants = center + sigma*torch.cat([eps, -eps])
        candidates = torch.cat([torch.zeros_like(center), center, variants])
        stats = simulate(env, actor, lanes, candidates, args.repeats, args.seed+100+i)
        scores = stats['score'].mean((1, 2))
        if not scores.isfinite().all():
            raise FloatingPointError('nonfinite rollout')
        elites = variants[scores[2:].topk(max(2, args.pairs//3)).indices]
        records.append(dict(generation=i, seconds=round(time.monotonic()-start, 2),
                            base=summary(stats, 0), center=summary(stats, 1),
                            weights=center[0].tolist(), best=float(scores[2:].max())))
        center = (.25*center + .75*elites.mean(0, keepdim=True)).clamp(-1.2, 1.2)
        print(i, records[-1]['seconds'], records[-1]['base'], records[-1]['center'], flush=True)
        report = dict(seed=args.seed, pairs=args.pairs, repeats=args.repeats, lanes=lanes, mixed=bool(args.transfer),
                      transitions=(i+1)*env.num_envs*400, records=records, weights=center[0].tolist(),
                      prior_sha256=SHA256, hardware_ready=False)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior', type=Path, default=ROOT/'outputs/external-policies/moe-cts/policy.pt')
    p.add_argument('--pairs', type=int, default=24)
    p.add_argument('--generations', type=int, default=32)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--seed', type=int, default=7312)
    p.add_argument('--out', type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--evaluate', type=Path)
    group.add_argument('--transfer', type=Path, help='Continue on the mixed curriculum from a stair JSON')
    args = p.parse_args()
    if hashlib.sha256(args.prior.read_bytes()).hexdigest() != SHA256:
        raise ValueError('prior checksum mismatch')
    if (args.evaluate or args.transfer) and args.out.resolve() == (args.evaluate or args.transfer).resolve():
        p.error('use a separate output file to preserve the source weights')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    lanes, pop = (TEST, 2) if args.evaluate else (MIXED if args.transfer else TRAIN, 2+2*args.pairs)
    env = make_env(lanes, len(lanes)*pop*args.repeats, args.seed)
    try:
        mixed = bool(args.transfer) if not args.evaluate else json.loads(args.evaluate.read_text()).get('mixed', False)
        actor = StairPolicy(args.prior, env.scene['robot'].joint_names, st.robot_consts(env), mixed=mixed).to(env.device).eval()
        if not args.evaluate:
            train(args, env, actor)
            return
        weights = json.loads(args.evaluate.read_text())['weights']
        candidates = torch.tensor([[0.]*actor.size, weights], device=env.device)
        stats = simulate(env, actor, lanes, candidates, args.repeats, args.seed)
        result = dict(seed=args.seed, repeats=args.repeats, lanes=lanes, weights=weights, mixed=mixed,
                      base=summary(stats, 0), trained=summary(stats, 1), deployment_allowed=False,
                      raw={k:v.tolist() for k, v in stats.items()})
        args.out.write_text(json.dumps(result, allow_nan=False))
        print(result['base'], result['trained'])
    finally:
        env.close()


if __name__ == '__main__':
    main()
