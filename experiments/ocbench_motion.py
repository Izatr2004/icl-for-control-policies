"""Batched motion primitives adapted from OCBench's MIT-licensed oracles.

Source: seohongpark/ocbench@ab6a2c2602b9ac2196e786aea7b7fab2fe779d98
ocbench/oracles/primitives/primitive.py and bowling.py.
See OCBENCH_LICENSE.txt.
"""
import torch


def curved_waypoint(start, finish, offsets, progress):
    """Evaluate a cubic Bézier at a minimum-jerk time parameter."""
    t = progress.clamp(0, 1)[..., None]
    u = t.pow(3) * (10 - 15 * t + 6 * t.square())
    v = 1 - u
    displacement = finish - start
    first = start + displacement / 3 + offsets[:, 0]
    second = start + 2 * displacement / 3 + offsets[:, 1]
    return v.pow(3) * start + 3 * v.square() * u * first + 3 * v * u.square() * second + u.pow(3) * finish


def approach_offsets(start, finish, sign, trim, lift, scale):
    """Sampled per-episode curves apply only to long, precontact moves."""
    difference = finish - start
    xy = difference[:, :2]
    distance = xy.norm(dim=-1)
    normal = torch.stack((-xy[:, 1], xy[:, 0]), dim=-1) / distance.clamp_min(1e-6)[:, None]
    bend = torch.minimum(.033 * torch.ones_like(distance), .22 * distance) * sign * scale
    offsets_xy = normal[:, None] * (bend[:, None] * trim)[..., None]
    offsets = torch.cat((offsets_xy, (lift * scale)[..., None]), dim=-1)
    return offsets * (distance > .05)[:, None, None]


def push_limit(age, speed, preload, ramp):
    """Preload gently then ramp to the sampled push speed."""
    fraction = ((age - preload + 1) / ramp).clamp(0, 1)
    return speed * (.30 + .70 * fraction)


def hermite_tangents(points, times, stops):
    """Time-aware Catmull–Rom tangents, with OCBench's speed cap and stop knots."""
    duration = times[:, 1:] - times[:, :-1]
    speed = (points[:, 1:] - points[:, :-1]).norm(dim=-1) / duration
    tangent = (points[:, 2:] - points[:, :-2]) / (times[:, 2:] - times[:, :-2])[..., None]
    cap = 1.25 * torch.maximum(speed[:, :-1], speed[:, 1:])
    tangent = tangent * (cap / tangent.norm(dim=-1).clamp_min(1e-6)).clamp_max(1)[..., None]
    zeros = torch.zeros_like(points[:, :1])
    return torch.cat((zeros, tangent, zeros), dim=1).masked_fill(stops[..., None], 0)


def hermite_waypoint(points, times, tangents, elapsed):
    """Evaluate the current position along a batched C1 trajectory."""
    segment = (elapsed[:, None] >= times).sum(dim=1).sub(1).clamp(0, times.shape[1] - 2)
    row = torch.arange(len(segment), device=points.device)
    duration = times[row, segment + 1] - times[row, segment]
    u = ((elapsed - times[row, segment]) / duration).clamp(0, 1)[:, None]
    dt = duration[:, None]
    p0, p1 = points[row, segment], points[row, segment + 1]
    m0, m1 = tangents[row, segment], tangents[row, segment + 1]
    return ((2*u**3 - 3*u**2 + 1)*p0 + (u**3 - 2*u**2 + u)*dt*m0
            + (-2*u**3 + 3*u**2)*p1 + (u**3 - u**2)*dt*m1)
