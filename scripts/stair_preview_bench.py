"""Paired native MuJoCo validation of blind and ideal profile-based stepping."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from stair_bench import cases, rollout
from stair_preview import correction, RADIUS, SIZE, hold_course, rise_visible
from terrain_study_native import CASES, LEGS, ROOT, Trial

DEFAULT = ROOT/'go2-lab/weights/stair-preview.json'


class ProfilePolicy:
    def __init__(self, path):
        record = json.loads(path.read_text())
        self.weights = torch.tensor(record['weights'], dtype=torch.float32)
        if self.weights.shape != (SIZE,) or not self.weights.isfinite().all():
            raise ValueError('invalid preview weights')
        self.gain = float(record.get('heading_gain', 0.))
        self.heading = {}
        self.profiles = {}
        self.onset = {}

    @staticmethod
    def profile(g):
        steps = [(a, z, z-prev[2]) for prev, (a, b, z) in zip(g.segments, g.segments[1:])
                 if z > prev[2]+.015]
        return np.array(steps or [(0., 0., 0.)], dtype=np.float32)

    def prepare(self, group, x):
        for g in group:
            if g not in self.profiles:
                self.profiles[g] = self.profile(g)
        size = max(len(self.profiles[g]) for g in group)
        geometry = np.zeros((len(group), size, 3), dtype=np.float32)
        for i, g in enumerate(group):
            profile = self.profiles[g]
            geometry[i, :len(profile)] = profile
        feet = torch.tensor(np.stack([g.d.site_xpos[g.footids] for g in group]), dtype=torch.float32)
        edges, tops, rises = torch.from_numpy(geometry).unbind(-1)
        self.geometry = feet, edges, tops, rises
        if self.gain:
            visible = rise_visible(feet, edges, rises)
            error, active = zip(*(self.heading.get(g, (0., False)) for g in group))
            yaw, error, active = hold_course(x[:, -1, :3], x[:, -1, 3:6], x[:, -1, 42:],
                                             visible, torch.tensor(error), torch.tensor(active), self.gain)
            x[:, -1, 44] = yaw
            # Keep the command history seen by the gait consistent with Warp.
            # Trial.cmd remains the operator request used for scoring.
            for g, w, e, a in zip(group, yaw.tolist(), error.tolist(), active.tolist()):
                g.hist[-1, 44] = w
                self.heading[g] = e, a

    def __call__(self, policy, group, x, target, tick):
        feet, edges, tops, rises = self.geometry
        idx = policy.sdk_from_teacher
        action = correction(target, x[:, -1, 6:18], x[:, -1, 42], feet, edges, tops, rises,
                            self.weights, policy.actor.lo[idx], policy.actor.hi[idx])
        changed = (action-target).abs().amax(1).numpy() > .001
        for i, g in enumerate(group):
            if changed[i] and g not in self.onset:
                self.onset[g] = dict(time_s=tick*.02, distance_m=float(g.info['first_m']-feet[i, :, 0].max()))
        return action


class ToeProbe:
    """Read actual collision spheres and contact normals at 200 Hz."""
    def __init__(self, g):
        self.ids = np.array([g.m.geom(leg+'_foot_collision').id for leg in LEGS])
        self.leg = np.full(g.m.ngeom, -1)
        self.leg[self.ids] = np.arange(4)
        self.edge_ticks = np.zeros(3, dtype=int)
        self.steps = 0
        self.first_contact = None
        self.first_strike = None
        self.margin = np.full((4, 4), np.nan)
        self.time = np.full((4, 4), np.nan)
        self.prev = g.d.site_xpos[g.footids].copy()
        self.risers = np.array([a for a, b, h in g.segments[1:5]]) - RADIUS - .004
        self.tops = np.array([h for a, b, h in g.segments[1:5]])

    def observe(self, g, t):
        self.steps += 1
        d = g.d
        if d.ncon:
            a, b = d.contact.geom1, d.contact.geom2
            leg = np.where(g.ground[a], self.leg[b], np.where(g.ground[b], self.leg[a], -1))
            if self.first_contact is None and ((g.ground[a] | g.ground[b]) &
                                               (d.contact.pos[:, 0] > g.info['first_m']-.002)).any():
                self.first_contact = t
            side = (leg >= 0) & (np.abs(d.contact.frame[:, 2]) < .7)
            if side.any():
                if self.first_strike is None:
                    self.first_strike = t
                self.edge_ticks += [1, (leg[side] < 2).any(), (leg[side] >= 2).any()]
        if g.kind != 'stairs_up':
            return
        pts = d.site_xpos[g.footids]
        ix, jx = np.where((pts[:, 0:1] >= self.risers) & (self.prev[:, 0:1] < self.risers)
                          & np.isnan(self.margin))
        if len(ix):
            alpha = (self.risers[jx]-self.prev[ix, 0])/(pts[ix, 0]-self.prev[ix, 0])
            z = self.prev[ix, 2]+alpha*(pts[ix, 2]-self.prev[ix, 2])
            self.margin[ix, jx] = z - RADIUS - self.tops[jx]
            self.time[ix, jx] = t - .005*(1-alpha)
        self.prev = pts

    def report(self, g):
        out = dict(edge_200hz=(self.edge_ticks/self.steps).tolist(), first_contact_s=self.first_contact,
                   first_strike_s=self.first_strike)
        if g.kind == 'stairs_up':
            finite = np.isfinite(self.margin)
            out.update(clean=float((self.margin >= 0).mean()), first=float((self.margin[:2, 0] >= 0).mean()),
                       margin_m=np.where(finite, self.margin, None).tolist(),
                       approach_s=np.where(finite, self.time, None).tolist())
        return out


def evaluate(actor, group, preview, seconds=8):
    probes = {g: ToeProbe(g) for g in group}
    rows = rollout(actor, group, seconds=seconds, preview=preview,
                   substep=lambda g, t: probes[g].observe(g, t))
    for g, row in zip(group, rows):
        row.update(probes[g].report(g), onset=preview.onset.get(g) if preview else None)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, nargs='+', default=[DEFAULT])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=236901)
    parser.add_argument('--repeats', type=int, default=24)
    parser.add_argument('--ordinary', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    actor = torch.jit.load(str(ROOT/'go2-lab/weights/stairs.ts'), map_location='cpu').eval()
    results = {}
    for path in [None, *args.weights]:
        name = path.stem if path else 'blind'
        preview = ProfilePolicy(path) if path else None
        if args.ordinary:
            group = [Trial(kind, args.seed+rep*100+i, False) for rep in range(args.repeats)
                     for i, kind in enumerate(CASES)]
        else:
            group = list(cases(args.seed, args.repeats))
        rows = evaluate(actor, group, preview, 7.5 if args.ordinary else 8)
        if not args.ordinary:
            demo = Trial('stairs_up', 77001, False, staircase=(.17, .32, 1.1, .62))
            demo_row = evaluate(actor, [demo], preview)[0]
            print(name, 'demo', demo_row['onset'], demo_row['first_contact_s'], demo_row['margin_m'], flush=True)
        else:
            demo_row = None
        results[name] = dict(trials=rows, demo=demo_row)
        ups = [r for r in rows if r['case']=='stairs_up']
        print(name, 'cleared', sum(r['clear_and_survive'] for r in rows), '/', sum(r['obstacle'] for r in rows),
              'falls', sum(r['falls'] for r in rows), 'up edge fractions', np.mean([r['edge_200hz'] for r in ups], 0),
              'up', {k: round(float(np.mean([r[k] for r in ups])), 5) for k in
                     ('clean', 'first', 'max_tilt', 'tracking_rmse', 'angular_accel_xy')}, flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, allow_nan=False))


if __name__ == '__main__':
    main()
