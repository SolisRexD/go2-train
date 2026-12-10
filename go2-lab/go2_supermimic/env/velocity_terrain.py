"""Immutable, seeded terrain atlas: the same profiles build collision and perception.

Dimensions are an experimental envelope, not a certified Go2 capability. Terrain
is never changed under replay. Sharp risers and negative features use closed
prisms, not a coarse heightfield laid over a plane that fills the holes.
"""
from dataclasses import dataclass
import hashlib
import json

import mujoco
import numpy as np
import torch
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput

VERSION = "velocity-atlas-v1"
KINDS = ("flat", "slope", "stairs", "ledge", "threshold", "gap", "depression", "mixed")
SIZE = (9.0, 4.0)
ROWS = 3
BOTTOM = -0.65
SCAN_X = tuple(-.6 + .06 * i for i in range(21))
SCAN_Y = tuple(-.42 + .06 * i for i in range(15))
SCAN_POINTS = 2 * len(SCAN_X) * len(SCAN_Y)  # per-cell lower/upper surface


class FlatField:
    """Infinite z=0 plane shared by physics, sensing, and imagined rollouts."""
    scan_points = SCAN_POINTS
    identity = hashlib.sha256(b"velocity-infinite-plane-v1:z=0").hexdigest()

    def reference(self, xy):
        return xy[..., 0] * 0.

    def sample(self, xy, smooth=True):
        return self.reference(xy)

    def relief(self, xy, yaw, grad=False):
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            zero = (xy[:, :1] + yaw[:, None]) * 0.
            return zero.expand(-1, self.scan_points)

    def manifest(self):
        return {"version": "velocity-infinite-plane-v1", "sha256": self.identity,
                "geometry": "infinite plane", "height_m": 0., "tile_boundary": False}


def profile(kind, difficulty, seed):
    """Return [x0,x1,z0,z1] nonoverlapping segments covering the entire tile.

    1--28 cm stair risers, 22--45 cm treads, 0.5--18 cm thresholds,
    2--24 cm gaps (up to 32 cm deep), 2--28 cm depressions and slopes
    up to 25 degrees are *candidate* ranges, gradually opened by difficulty.
    Stair flight total rise is capped at 0.72 m and treads >= 1.2*rise.
    """
    rng = np.random.default_rng(seed + KINDS.index(kind) * 1009 + round(difficulty * 10000))
    d = float(difficulty)
    start = rng.uniform(1.8, 2.4)
    segments = []
    x = 0.0

    def add(length, z0, z1=None):
        nonlocal x
        segments.append((x, x + length, z0, z0 if z1 is None else z1))
        x += length

    add(start, 0.)
    if kind == "flat":
        pass
    elif kind == "slope":
        length = rng.uniform(.8, 1.3)
        rise = length * np.tan(np.deg2rad(rng.uniform(2, 4 + 21*d)))
        add(length, 0., rise)
        add(.6, rise)
        add(length, rise, 0.)
    elif kind == "stairs":
        rise = rng.uniform(.01, .025 + .255*d)
        tread = rng.uniform(max(.22, 1.2*rise), .45)
        count = min(int(rng.integers(3, 6)), max(2, int(.72 / rise)))
        for j in range(1, count + 1):
            add(tread, j*rise)
        add(.65, count*rise)
        for j in reversed(range(1, count)):
            add(tread, j*rise)
    elif kind == "ledge":
        add(rng.uniform(.5, 1.4), rng.uniform(.01, .03 + .27*d))
    elif kind == "threshold":
        for _ in range(3):
            add(rng.uniform(.025, .16), rng.uniform(.005, .015 + .165*d))
            add(rng.uniform(.5, .9), 0.)
    elif kind == "gap":
        for _ in range(3):
            add(rng.uniform(.02, .04 + .20*d), -rng.uniform(.025, .05 + .27*d))
            add(rng.uniform(.6, .9), 0.)
    elif kind == "depression":
        add(rng.uniform(.35, 1.2), -rng.uniform(.02, .04 + .24*d))
    elif kind == "mixed":
        z = 0.
        for i in range(7):
            next_z = rng.uniform(-.025-.15*d, .025+.15*d)
            length = rng.uniform(.25, .55)
            # Alternate a sharp ledge with a bounded continuous grade.
            if i % 2:
                next_z = float(np.clip(next_z, z-length*.3, z+length*.3))
                add(length, z, next_z)
            else:
                add(length, next_z)
            z = next_z
        add(.5, z, 0.)
    else:
        raise ValueError(kind)
    assert x < SIZE[0] - .4, (kind, x)
    add(SIZE[0]-x, 0.)
    return np.asarray(segments, dtype=np.float32)


@dataclass(kw_only=True)
class ProfileTerrainCfg(SubTerrainCfg):
    kind: str = "flat"
    seed: int = 42

    def function(self, difficulty, spec, rng):
        del rng
        segments = profile(self.kind, difficulty, self.seed)
        body = spec.body("terrain")
        geoms = []
        # Unique asset names within the generated scene, including rows.
        tag = f"velocity_{self.kind}_{round(difficulty*10000)}"
        for i, (x0, x1, z0, z1) in enumerate(segments):
            if abs(z1-z0) < 1e-7:
                geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=((x0+x1)/2, self.size[1]/2, (z0+BOTTOM)/2),
                    size=((x1-x0)/2, self.size[1]/2, (z0-BOTTOM)/2))
            else:
                # Convex wedge: flat bottom and genuinely planar sloped top.
                vertices = np.asarray([
                    [x0,0,BOTTOM], [x1,0,BOTTOM], [x1,self.size[1],BOTTOM], [x0,self.size[1],BOTTOM],
                    [x0,0,z0], [x1,0,z1], [x1,self.size[1],z1], [x0,self.size[1],z0],
                ], dtype=np.float32)
                mesh = spec.add_mesh(name=f"{tag}_{i}", uservert=vertices.flatten())
                geom = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name)
            geoms.append(TerrainGeometry(geom=geom))
        return TerrainOutput(origin=np.array([1., self.size[1]/2, 0.]), geometries=geoms)


class AtlasField:
    """World-coordinate atlas. Heights are exact piecewise planes away from edges.

    Perception/imagination uses a 3 mm linear transition at risers. This is a
    declared differentiable approximation; simulator collisions stay sharp.
    State z uses the fixed world datum, avoiding spurious z jumps over a gap.
    """
    scan_points = SCAN_POINTS

    def __init__(self, seed=42, difficulty=.25, device="cpu"):
        self.seed, self.difficulty = seed, difficulty
        self.profiles = [[profile(kind, difficulty * row / (ROWS-1), seed)
                          for kind in KINDS] for row in range(ROWS)]
        max_segments = max(len(p) for row in self.profiles for p in row)
        table = np.zeros((ROWS, len(KINDS), max_segments, 4), dtype=np.float32)
        for r, row in enumerate(self.profiles):
            for c, p in enumerate(row):
                table[r,c,:len(p)] = p
                table[r,c,len(p):, :2] = SIZE[0] + 100
        self.table = torch.tensor(table, device=device)
        # Search one sorted list instead of expanding every profile segment for
        # every scan point. This matters for differentiating long dense scans.
        flat, owners = [], []
        for r, row in enumerate(self.profiles):
            for c, segments in enumerate(row):
                flat.extend(segments.tolist())
                owners.extend([r*len(KINDS)+c]*len(segments))
        self.segments = torch.tensor(flat, device=device)
        self.owners = torch.tensor(owners, device=device)
        # Double keys avoid rounding local boundaries when adding tile offsets.
        self.segment_keys = self.segments[:, 0].double()+self.owners.double()*SIZE[0]
        xx, yy = torch.meshgrid(torch.tensor(SCAN_X), torch.tensor(SCAN_Y), indexing="ij")
        self.offsets = torch.stack([xx.flatten(), yy.flatten()], -1).to(device)
        # 2 cm subsamples inside each 6 cm cell. Min/max retains narrow features
        # that disappear with one sample per cell. This is oracle sensing for now.
        sx, sy = torch.meshgrid(torch.linspace(-.03,.03,4), torch.linspace(-.03,.03,4), indexing="ij")
        self.sub = torch.stack([sx.flatten(), sy.flatten()], -1).to(device)
        payload = {"version": VERSION, "seed": seed, "difficulty": difficulty, "table": table.tolist()}
        self.identity = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def reference(self, xy):
        return torch.zeros_like(xy[..., 0])

    def sample(self, xy, smooth=True):
        # Tile identities derive from absolute positions, so replay seeds retain
        # their geometry without dependence on the currently reset environment.
        u = xy[..., 0] + ROWS*SIZE[0]/2
        v = xy[..., 1] + len(KINDS)*SIZE[1]/2
        row = (u / SIZE[0]).floor().long().clamp(0, ROWS-1)
        col = (v / SIZE[1]).floor().long().clamp(0, len(KINDS)-1)
        x = (u - row*SIZE[0]).clamp(0, SIZE[0]-1e-5)
        owner = row*len(KINDS)+col
        keys = x.double()+owner.double()*SIZE[0]
        index = (torch.searchsorted(self.segment_keys, keys.contiguous(), right=True)-1).clamp(0,len(self.segments)-1)
        p = self.segments[index]
        def height(segment):
            left,right,z0,z1 = segment.unbind(-1)
            alpha = ((x-left)/(right-left).clamp(min=1e-6)).clamp(0,1)
            return z0+alpha*(z1-z0)
        if not smooth:
            return height(p)
        edge = .003
        left_weight = 1-((x-p[...,0])/edge+.5).clamp(0,1)
        right_weight = ((x-p[...,1])/edge+.5).clamp(0,1)
        before,after = (index-1).clamp(min=0),(index+1).clamp(max=len(self.segments)-1)
        return (height(p)*(1-left_weight-right_weight)
                +height(self.segments[before])*left_weight*(self.owners[before] == owner)
                +height(self.segments[after])*right_weight*(self.owners[after] == owner))

    def relief(self, xy, yaw, grad=False):
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            off = self.offsets[:, None] + self.sub[None]
            c, s = yaw.cos()[:, None, None], yaw.sin()[:, None, None]
            x = xy[:, None, None, 0] + c*off[...,0] - s*off[...,1]
            y = xy[:, None, None, 1] + s*off[...,0] + c*off[...,1]
            h = self.sample(torch.stack([x,y],-1))
            # Ordering is all lower surfaces, then all upper surfaces.
            return -torch.cat([h.amin(-1), h.amax(-1)], -1)

    def manifest(self):
        return {"version": VERSION, "seed": self.seed, "max_difficulty": self.difficulty,
                "sha256": self.identity, "size": SIZE, "rows": ROWS,
                "profiles": {f"{r}/{kind}": self.profiles[r][c].tolist()
                             for r in range(ROWS) for c, kind in enumerate(KINDS)}}
