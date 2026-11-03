"""Differentiable terrain-clearance proxies shared by physics and imagination."""

from go2_supermimic.target import terrain as tr


def terrain_risk(points, field, radius, tolerance=.005):
    """Penetration proxy around a point; top support at radius above ground is free.

    This is not an exact mesh collision or measured contact force.
    """
    offsets = points.new_tensor([[0.,0.], [radius,0.], [-radius,0.], [0.,radius], [0.,-radius]])
    nearby = tr.ground(points[...,None,:2]+offsets, field).amax(-1)
    violation = (nearby+radius-points[...,2]-tolerance).clamp(min=0)
    return (violation/.04).clamp(max=2).square().mean(-1)
