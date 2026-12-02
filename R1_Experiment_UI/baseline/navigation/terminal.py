"""Read-only terminal observability candidate. No scene pose or drive interface."""

from dataclasses import dataclass

from math import atan2, cos, hypot, isfinite, sin

from pathlib import Path

import sys

import numpy as np

from .parking_odometry import wrap

from .visual_parking import terminal_clearance

@dataclass(frozen=True)
class Line:
    rho_m: float
    normal_rad: float
    center_row_px: float
    width_m: float
    fit_residual_px: float
    row_limits: tuple[int, int]
    row_sensitivity_m: float
    angle_sensitivity_rad: float

def center_points(columns, rows):
    x = columns - columns.mean()
    slope = float(x @ (rows - rows.mean()) / (x @ x))
    fitted = rows.mean() + slope * x
    pixel_endpoints = np.column_stack((columns[[0, -1]], fitted[[0, -1]]))
    return pixel_endpoints, float(np.max(np.abs(rows - fitted)))

def unproject_line(camera, tape_z, endpoints):
    p, q = camera.ground(endpoints, tape_z)
    tangent = q - p
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    if normal[0] < 0:
        normal *= -1
    return float(normal @ ((p + q) / 2)), atan2(normal[1], normal[0])

def measure_band(rgb, camera, tape_z, tape_width):
    """Reuse the archived probe's central 64 columns and 24-level chroma floor."""
    r, g, b = rgb[:, 128:192].astype(np.int16).transpose(2, 0, 1)
    color = r - 2 * g + b
    red = color >= 24
    starts = red.copy()
    starts[1:] &= ~red[:-1]
    count = starts.sum(axis=0)
    if np.any(count > 1):
        return None, "COMPETING_RED_RUNS"
    if not np.any(count):
        return None, "NO_RED_BAND"
    if not np.all(count):
        return None, "INCOMPLETE_SUPPORT"
    if np.any(red[[0, -1]]):
        return None, "BAND_TOUCHES_IMAGE_EDGE"

    cols = np.arange(64)
    first = np.argmax(red, axis=0)
    last = len(color) - 1 - np.argmax(red[::-1], axis=0)
    bg = np.maximum(0., (color[first - 1, cols] + color[last + 1, cols]) / 2)
    weight = np.where(red, np.maximum(color - bg, 0.), 0.)
    total = weight.sum(axis=0)
    if np.any(total == 0):
        return None, "INCOMPLETE_SUPPORT"
    pixels = cols + 128.5
    rows = (np.arange(len(color)) + .5) @ weight / total
    ends, residual = center_points(pixels, rows)
    # Frozen full-fit residual scale is used as an offline rejection screen.
    if residual > 1.5:
        return None, "NONLINEAR_BAND"
    rho, heading = unproject_line(camera, tape_z, ends)
    normal = np.array([cos(heading), sin(heading)])
    mid_u = pixels.mean()
    # Quantify both edge positions at half-contrast, not merely nonzero red pixels.
    level = bg + (color.max(axis=0) - bg) / 2
    high = color >= level
    far = np.argmax(high, axis=0)
    near = len(color) - 1 - np.argmax(high[::-1], axis=0)
    if not np.all((far > 0) & (near < len(color)-1)):
        return None, "BAND_EDGE_NOT_BRACKETED"
    bf, af = color[far - 1, cols], color[far, cols]
    bn, an = color[near, cols], color[near + 1, cols]
    far_v = float(np.median(far - .5 + (level - bf) / (af - bf)))
    near_v = float(np.median(near + .5 + (level - bn) / (an - bn)))
    outside, inside = camera.ground([[mid_u, far_v], [mid_u, near_v]], tape_z)
    width = float((outside - inside) @ normal)
    # One row per edge is a reproducible sensitivity fixture, not a calibrated error bound.
    width_cases = []
    for sign in (-1., 1.):
        outside, inside = camera.ground([[mid_u, far_v - sign], [mid_u, near_v + sign]], tape_z)
        width_cases.append(float((outside - inside) @ normal))
    if not min(width_cases) <= tape_width <= max(width_cases):
        return None, "TAPE_WIDTH_INCONSISTENT"
    shifts = [unproject_line(camera, tape_z, ends + [[0, a], [0, b]])
              for a in (-1, 1) for b in (-1, 1)]
    return Line(rho, heading, float(rows.mean()), width, residual, (int(first.min()), int(last.max())),
                max(abs(d - rho) for d, _ in shifts), max(abs(wrap(a - heading)) for _, a in shifts)), None

def expected_line(box, half_length, tape_width):
    angle = box.yaw
    return cos(angle) * box.x + sin(angle) * box.y + half_length + tape_width / 2, angle

def compatibility(line, expected, anchor):
    """Nominal replay-only continuity screen. Output never certifies physical identity."""
    if abs(line.rho_m - expected[0]) > line.row_sensitivity_m + anchor.row_sensitivity_m:
        return "NORMAL_DISTANCE_CONFLICT"
    if abs(wrap(line.normal_rad - expected[1])) > line.angle_sensitivity_rad + anchor.angle_sensitivity_rad:
        return "NORMAL_DIRECTION_CONFLICT"
    return None

@dataclass(frozen=True)
class Interval:
    low: float
    high: float

    def __post_init__(self):
        if not isfinite(self.low) or not isfinite(self.high) or self.low > self.high:
            raise ValueError("invalid interval")

    def intersect(self, other):
        lo, hi = max(self.low, other.low), min(self.high, other.high)
        return None if lo > hi else Interval(lo, hi)

def intersect_partial(pose, line, length, tape, distance_error, heading_error):
    """State axes are in the box frame. Caller must separately establish line identity."""
    if pose is None or any(e is None or not isfinite(e) or e < 0 for e in (distance_error, heading_error)):
        return None
    forward = length / 2 + tape / 2 - line.rho_m
    yaw = -line.normal_rad  # Branch near zero is already fixed by the full anchor.
    px = pose[0].intersect(Interval(forward - distance_error, forward + distance_error))
    psi = pose[2].intersect(Interval(yaw - heading_error, yaw + heading_error))
    # The observation's nullspace is the line tangent. Preserve the full lateral interval.
    return None if px is None or psi is None else (px, pose[1], psi)


