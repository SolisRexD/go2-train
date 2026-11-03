"""World generation: continuous noise, build-site rules, then reusable prefabs.

All coordinates are global metres. Collision chunks and building plots are
independent grids, so structures can straddle chunks. No traversal-order RNG.
Search WORLDGEN for parameters shared by Windows preview and Linux training.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch

WORLD_VERSION = "noise-prefabs-v2"
# WORLDGEN: collision resolution is independent of building-site spacing.
TILE, RES, PLOT = 8.0, .04, 7.2
GRID = round(TILE / RES) + 1
HF_MIN, HF_SPAN = -2.0, 4.0
PAD_HALF, PAD_BLEND, ENTRY = 2.05, 1.05, 2.65
SITE_JITTER = .35
MAX_RELIEF, MAX_GRADE, DENSITY, ROCK_DENSITY = .75, .24, .95, .85
# Foundations remain wholly inside their plot; neighboring blends do not overlap.
assert PAD_HALF + PAD_BLEND + SITE_JITTER < PLOT/2
FAMILIES = ("gate_courtyard", "stair_terrace", "raised_pavilion", "meadow", "hills", "rocky")


@dataclass(frozen=True)
class Box:
    name: str
    center: tuple[float, float, float]
    half: tuple[float, float, float]
    color: tuple[float, float, float, float]


STONE = (.57, .53, .44, 1.)
FLOOR = (.73, .66, .53, 1.)
WALL = (.80, .72, .55, 1.)
WOOD = (.39, .27, .16, 1.)


def block(name, x, y, hx, hy, top, color=STONE, bottom=-.03):
    return Box(name, (x, y, (top + bottom) / 2), (hx, hy, (top - bottom) / 2), color)


def _prefabs():
    # WORLDGEN: open-top architecture keeps the current single-surface height
    # observation meaningful. Walls, floors and risers are real box colliders;
    # no decorative collision-free roof or heightfield-smoothed stair faces.
    courtyard = [block("floor", 0, 0, 1.60, 1.35, .04, FLOOR)]
    for side in (-1, 1):
        courtyard.append(block(f"side{side}", 0, side*1.45, 1.75, .10, 1.15, WALL))
        courtyard.append(block(f"threshold{side}", side*1.65, 0, .08, .60, .08, WOOD))
        for wing in (-1, 1):
            courtyard.append(block(f"gate{side}_{wing}", side*1.65, wing*1.025, .10, .425, 1.15, WALL))
    terrace = [block("landing", 0, 0, .50, 1., .48, FLOOR)]
    for side in (-1, 1):
        for step in range(4):
            terrace.append(block(f"stair{side}_{step}", side*(1.55-step*.30), 0,
                                 .15, 1., .12*(step+1), FLOOR))
        terrace.append(block(f"parapet{side}", 0, side*1.12, .50, .10, .95, WALL))
    pavilion = [block("deck", 0, 0, 1.55, 1.20, .14, FLOOR)]
    for x in (-1, 1):
        for y in (-1, 1):
            pavilion.append(block(f"pillar{x}_{y}", x*1.35, y*1.25, .12, .12, 1.40, WOOD))
    return tuple(tuple(items) for items in (courtyard, terrace, pavilion))


PREFABS = _prefabs()
PREFAB_HALF = max(abs(box.center[axis])+box.half[axis]
                  for prefab in PREFABS for box in prefab for axis in (0,1))
# A building touching a 3x3 chunk window can have its centre outside the window.
# Bound plot-centre count per axis, including jitter, without assuming 1:1 pools.
BUILDING_SLOTS_PER_ENV = (math.floor((3*TILE+2*(PREFAB_HALF+SITE_JITTER))/PLOT)+1)**2


def coordinate_hash(x, y, seed):
    code = (x.long()*73856093 ^ y.long()*19349663 ^ (seed*83492791)).remainder(2147483647)
    code = ((code ^ (code >> 13))*1274126177).remainder(2147483647)
    return code ^ (code >> 16)


def smoothstep(t):
    t = t.clamp(0, 1)
    return t*t*t*(t*(t*6 - 15) + 10)


def value_noise(xy, seed):
    cell = xy.floor()
    f = smoothstep(xy - cell)
    corners = xy.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    lattice = cell[..., None, :] + corners
    h = coordinate_hash(lattice[..., 0], lattice[..., 1], seed).to(xy.dtype)/1073741823.5 - 1
    x, y = f.unbind(-1)
    return (h[..., 0]*(1-x) + h[..., 1]*x)*(1-y) + (h[..., 2]*(1-x) + h[..., 3]*x)*y


def rotate_local(xy, layout):
    delta = xy - layout[..., :2]
    turn = layout[..., 4].long()
    x, y = delta.unbind(-1)
    u = torch.where(turn == 0, x, torch.where(turn == 1, y, torch.where(turn == 2, -x, -y)))
    v = torch.where(turn == 0, y, torch.where(turn == 1, -x, torch.where(turn == 2, -y, x)))
    return torch.stack((u, v), -1)


class ProceduralField:
    """Noise terrain plus deterministic building surfaces, available off-cache.

    sample() interpolates the global 4 cm scan grid for model gradients. Physical
    terrain uses that grid; prefabs use exact boxes (scan edges are approximate).
    """

    def __init__(self, seed=42):
        self.seed = int(seed)
        boxes, kinds = [], []
        for kind, prefab in enumerate(PREFABS):
            for box in prefab:
                x, y, z = box.center
                hx, hy, hz = box.half
                boxes.append((x, y, hx, hy, z+hz))
                kinds.append(kind)
        self.boxes = torch.tensor(boxes)
        self.box_kinds = torch.tensor(kinds)

    def natural_height(self, xy):
        # WORLDGEN: fBm-style smooth value noise, from hills down to foot-scale
        # roughness. Shared world coordinates keep both height and slope seamless.
        h = torch.zeros_like(xy[..., 0])
        for octave, (scale, amplitude) in enumerate(((32., 1.10), (9., .38), (2.5, .10), (.6, .02))):
            h = h + amplitude*value_noise(xy/scale, self.seed + 101*octave)
        return h

    def biome(self, xy):
        climate = value_noise(xy/24., self.seed+701)
        return torch.where(climate < -.25, 0, torch.where(climate > .35, 2, 1))

    def layout(self, cells):
        """[..., 8]: centre xy, grade z, prefab kind, turn, accepted, relief, grade.

        One jittered candidate per plot guarantees separation; all selection
        tests use untouched natural terrain, before foundations are applied.
        """
        shape = cells.shape[:-1]
        # Many scan points share a plot. Evaluate its terrain probes just once.
        with torch.no_grad():
            unique, inverse = torch.unique(cells.reshape(-1, 2).long(), dim=0, return_inverse=True)
            x, y = unique.unbind(-1)
            code = coordinate_hash(x, y, self.seed+31)
            jitter = torch.stack([coordinate_hash(x, y, self.seed+41),
                                  coordinate_hash(x, y, self.seed+43)], -1).float()
            jitter = (jitter.remainder(1001)/1000 - .5)*(2*SITE_JITTER)
            center = unique.to(jitter.dtype)*PLOT + jitter
            offsets = center.new_tensor([[0,0], [-2.4,-2.4], [-2.4,0], [-2.4,2.4],
                                          [0,-2.4], [0,2.4], [2.4,-2.4], [2.4,0], [2.4,2.4]])
            probes = self.natural_height(center[:, None, :] + offsets)
            relief = probes.amax(-1)-probes.amin(-1)
            grade = torch.stack([(probes[:, 7]-probes[:, 2])/4.8,
                                 (probes[:, 5]-probes[:, 4])/4.8], -1).norm(dim=-1)
            # Rocky regions have fewer sites, but no longer exclude every building
            # across a whole region. All sites still pass the same terrain checks.
            density = torch.where(self.biome(center) == 2, ROCK_DENSITY, DENSITY)
            accepted = (code.remainder(1000) < 1000*density) & (relief <= MAX_RELIEF) & (grade <= MAX_GRADE)
            info = torch.cat([center, probes[:, :1], (code//1000 % 3)[:, None],
                              (code//3000 % 4)[:, None], accepted[:, None],
                              relief[:, None], grade[:, None]], -1)
            return info[inverse].reshape(*shape, 8)

    def ground_vertices(self, xy, layout=None):
        if layout is None:
            layout = self.layout(torch.floor((xy+PLOT/2)/PLOT))
        natural = self.natural_height(xy)
        distance = (xy-layout[..., :2]).abs().amax(-1)
        blend = smoothstep(1-(distance-PAD_HALF)/PAD_BLEND)*layout[..., 5]
        return natural*(1-blend) + layout[..., 2]*blend

    def vertex_height(self, xy):
        layout = self.layout(torch.floor((xy+PLOT/2)/PLOT))
        height = self.ground_vertices(xy, layout)
        uv = rotate_local(xy, layout)
        boxes, kinds = self.boxes.to(xy), self.box_kinds.to(xy.device)
        inside = ((uv[..., None, :]-boxes[:, :2]).abs() <= boxes[:, 2:4]+1e-6).all(-1)
        inside &= (layout[..., 3, None] == kinds) & (layout[..., 5, None] > 0)
        tops = layout[..., 2, None] + boxes[:, 4]
        return torch.maximum(height, torch.where(inside, tops, -torch.inf).amax(-1))

    def sample(self, xy):
        grid = xy/RES
        base = grid.floor()
        fraction = grid-base
        corners = xy.new_tensor([[0,0], [1,0], [0,1], [1,1]])
        h = self.vertex_height((base[..., None, :]+corners)*RES)
        fx, fy = fraction.unbind(-1)
        return (h[..., 0]*(1-fx)+h[..., 1]*fx)*(1-fy) + (h[..., 2]*(1-fx)+h[..., 3]*fx)*fy

    def tile(self, gx, gy):
        # Integer global grid indices give bit-identical edges at negative coords.
        axis = torch.arange(GRID, dtype=torch.float32)-round(TILE/RES)/2
        y, x = torch.meshgrid((axis+gy*round(TILE/RES))*RES,
                              (axis+gx*round(TILE/RES))*RES, indexing="ij")
        return self.ground_vertices(torch.stack([x, y], -1)).numpy()

    def category(self, xy):
        layout = self.layout(torch.floor((xy+PLOT/2)/PLOT))
        near = (xy-layout[..., :2]).abs().amax(-1) <= PAD_HALF
        return torch.where(near & (layout[..., 5] > 0), layout[..., 3].long(), self.biome(xy)+3)

    def placement(self, px, py):
        row = self.layout(torch.tensor([px, py])).tolist()
        return {"plot": [px, py], "center": row[:2], "z": row[2], "kind": int(row[3]),
                "turn": int(row[4]), "accepted": bool(row[5]), "relief": row[6], "grade": row[7]}


def spawn_pose(gx, gy, seed, reverse=False):
    """Start at a nearby building entrance or on natural ground in this chunk."""
    field = ProceduralField(seed)
    xy = np.array([gx*TILE, gy*TILE])
    px, py = np.floor((xy+PLOT/2)/PLOT).astype(int)
    placement = field.placement(int(px), int(py))
    angle = placement["turn"]*math.pi/2 + (math.pi if reverse else 0)
    direction = np.array([math.cos(angle), math.sin(angle)])
    owner = np.floor((np.array(placement["center"])+TILE/2)/TILE).astype(int)
    if placement["accepted"] and tuple(owner) == (gx, gy):
        xy = np.array(placement["center"])-ENTRY*direction
        # At a chunk seam one entrance can lie in the previous chunk. Use the
        # opposite entrance so repeated N inspection actually advances chunks.
        if tuple(np.floor((xy+TILE/2)/TILE).astype(int)) != (gx, gy):
            xy = np.array(placement["center"])+ENTRY*direction
            angle += math.pi
    else:
        # Pick a natural-ground start clear of any wall; an adjacent chunk may
        # contain part of a building owned by another chunk.
        candidates = np.array([xy-ENTRY*direction, xy+ENTRY*direction,
                               xy+ENTRY*np.array([-direction[1],direction[0]]), xy])
        layouts = field.layout(torch.floor((torch.tensor(candidates)+PLOT/2)/PLOT)).numpy()
        clear = (layouts[:,5] == 0) | (np.max(np.abs(candidates-layouts[:,:2]), axis=1) > 2.25)
        xy = candidates[np.flatnonzero(clear)[0]]
    return xy, angle


def spawn_ground(xy, field):
    """Highest support under the nominal standing footprint (avoids buried feet)."""
    offsets = xy.new_tensor([[0,0], [-.35,-.20], [-.35,.20], [.35,-.20], [.35,.20]])
    return field.sample(xy[..., None, :]+offsets).amax(-1)


def initial_spawn_cell(field):
    """Preview starts near the closest rule-approved building, if one is nearby."""
    cells = torch.tensor([(x,y) for x in range(-2,3) for y in range(-2,3)])
    layout = field.layout(cells)
    candidates = layout[layout[:,5] > 0]
    if not len(candidates):
        return (0,0)
    center = candidates[candidates[:,:2].square().sum(-1).argmin(), :2]
    return tuple(torch.floor((center+TILE/2)/TILE).long().tolist())
