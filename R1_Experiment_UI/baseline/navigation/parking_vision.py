"""Pixel-only parking target and ground-plane pose for the nominal research camera."""

from dataclasses import dataclass

from math import atan2, cos, sin, tan

from pathlib import Path

import sys

import numpy as np

from PIL import Image, ImageDraw

from .detect import components

from .recognize import transform

@dataclass(frozen=True)
class CameraPlane:
    # B coordinates are x forward and y left. Pixel coordinates have a corner origin.
    size: tuple[int, int]
    focal: tuple[float, float]
    principal: tuple[float, float]
    origin: tuple[float, float, float]
    pitch: float

    @classmethod
    def from_configuration(cls, camera, mounting):
        size = camera.width_px, camera.height_px
        spec = camera.projection
        if spec.mode == 'fov':
            f = size[1] / (2 * tan(spec.fov_y_rad / 2))
            focal, principal = (f, f), (size[0] / 2, size[1] / 2)
        else:
            focal, principal = (spec.fx_px, spec.fy_px), (spec.cx_px, spec.cy_px)
        return cls(size, focal, principal, (*mounting, camera.height_m), camera.pitch_down_rad)

    def ground(self, pixels, z):
        pixels = np.asarray(pixels, dtype=float)
        right, down = ((pixels - self.principal) / self.focal).T
        c, s = cos(self.pitch), sin(self.pitch)
        fall = s + c * down
        if np.any(fall <= 0):
            raise ValueError('no forward intersection with the ground')
        rays = np.column_stack((c - s * down, -right))
        return self.origin[:2] + ((self.origin[2] - z) / fall)[:, None] * rays

    def projection(self, points, z):
        x, left = (np.asarray(points, dtype=float) - self.origin[:2]).T
        h = self.origin[2] - z
        c, s = cos(self.pitch), sin(self.pitch)
        depth = c * x + s * h
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.column_stack((-left / depth, (c * h - s * x) / depth)) * self.focal + self.principal, depth

    def inside(self, pixels):
        return np.all((0 < pixels) & (pixels < self.size), axis=1)

@dataclass(frozen=True)
class BoxSpec:
    length_m: float
    width_m: float
    tape_m: float
    label_long_m: float
    label_cross_m: float
    tape_z_m: float
    paper_z_m: float

@dataclass(frozen=True)
class BoxEstimate:
    corners_uv: tuple
    sides_uv: tuple
    center_body: tuple[float, float]
    heading_body_rad: float
    measured_width_m: float
    far_edge_half_row_sensitivity_m: float

@dataclass(frozen=True)
class Label:
    corners_uv: tuple
    name: str | None
    scores: dict[str, float]
    reason: str | None

@dataclass(frozen=True)
class Observation:
    requested: str
    observed: str | None
    box: BoxEstimate | None
    labels: tuple[Label, ...]
    reason: str | None

    @property
    def usable(self):
        return self.reason is None

def runs(row):
    edges = np.flatnonzero(np.diff(np.asarray(row, dtype=np.int8), prepend=0, append=0))
    return edges.reshape(-1, 2)

def linear_fit(x, y):
    fit = np.polyfit(x, y, 1)
    if np.max(np.abs(np.polyval(fit, x) - y)) > 1.5:
        raise ValueError('INCONSISTENT_BOUNDARY')
    return fit

def intersect(side, crossbar):
    # side is u(v), crossbar is v(u).
    a, b = side
    m, n = crossbar
    if abs(1 - a * m) < 1e-6:
        raise ValueError('DEGENERATE_CORNER')
    u = (a * n + b) / (1 - a * m)
    return [u, m * u + n]

def fit_box(rgb, camera, spec):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    red = (r >= 80) & (r >= 2 * g) & (r >= 2 * b)
    rows = []
    for y, row in enumerate(red):
        bands = runs(row)
        if len(bands) == 2 and bands[1, 0] - bands[0, 1] >= 12:
            rows.append((y + .5, bands[0, 1], bands[1, 0]))
    if not rows:
        raise ValueError('TWO_SIDES_NOT_VISIBLE')
    rows = np.asarray(rows)
    groups = np.split(rows, np.flatnonzero(np.diff(rows[:, 0]) != 1) + 1)
    side_rows = max(groups, key=len)
    if len(side_rows) < 12:
        raise ValueError('TWO_SIDES_NOT_VISIBLE')
    v, left, right = side_rows.T
    sides = linear_fit(v, left), linear_fit(v, right)
    x0, x1 = (np.polyval(line, v[0]) for line in sides)

    # Seek a connected far transverse mark inside the side lines. The truncated
    # near end is left unobserved. Inner tape edges define the effective rectangle.
    ys, xs = np.nonzero(red[:int(v[0]) + 1])
    u, w = xs + .5, ys + .5
    low, high = (np.polyval(line, w) for line in sides)
    inset = np.maximum(2., .10 * (high - low))
    interior = (low + inset < u) & (u < high - inset) & (w > v[0] - (v[-1] - v[0]))
    if not np.any(interior):
        raise ValueError('NO_FAR_CROSSBAR')
    row_bottom = np.full(camera.size[0], -1, dtype=int)
    np.maximum.at(row_bottom, xs[interior], ys[interior])
    segments = runs(row_bottom >= 0)
    a, b = max(segments, key=lambda pair: int(pair[1] - pair[0]))
    if b - a < .50 * (x1 - x0):
        raise ValueError('NO_FAR_CROSSBAR')
    bar = linear_fit(np.arange(a, b) + .5, row_bottom[a:b] + 1)
    corners = np.array([intersect(line, bar) for line in sides])
    if not camera.inside(corners).all():
        raise ValueError('FAR_CORNER_CROPPED')
    far = camera.ground(corners, spec.tape_z_m)
    leftward = far[0] - far[1]
    width = float(np.linalg.norm(leftward))
    if abs(width - spec.width_m) > 2 * spec.tape_m:
        raise ValueError('INCONSISTENT_PARKING_WIDTH')
    forward = np.array([leftward[1], -leftward[0]]) / width
    side_segments = np.array([np.column_stack((np.polyval(line, v[[0,-1]]), v[[0,-1]])) for line in sides])
    for segment in side_segments:
        farther, nearer = camera.ground(segment, spec.tape_z_m)
        direction = farther - nearer
        if forward @ direction < np.linalg.norm(direction) * cos(np.deg2rad(8)):
            raise ValueError('SIDES_AND_CROSSBAR_DISAGREE')
    center = far.mean(axis=0) - spec.length_m / 2 * forward
    sensitivity = max(np.linalg.norm(camera.ground(corners + [0., dv], spec.tape_z_m).mean(axis=0) - far.mean(axis=0))
                      for dv in (-.5, .5))
    return BoxEstimate(tuple(map(tuple, corners)), tuple(tuple(map(tuple, line)) for line in side_segments),
                       tuple(center), atan2(forward[1], forward[0]), width, float(sensitivity))

def ink(image):
    mask = np.uint8(np.asarray(image.convert('L')) < 128) * 255
    patch = Image.fromarray(mask)
    box = patch.getbbox()
    if box is None or min(box[2] - box[0], box[3] - box[1]) < 3:
        return None
    return np.asarray(patch.crop(box).resize((48,24), Image.Resampling.BILINEAR), dtype=float).ravel() / 255

class ParkingVision:
    def __init__(self, camera, spec, templates, *, min_score, min_margin):
        self.camera, self.spec = camera, spec
        self.templates = {name: ink(im) for name, im in templates.items()}
        if len(self.templates)<2 or any(t is None for t in self.templates.values()):
            raise ValueError('two or more actual parking-word templates required')
        self.min_score, self.min_margin = min_score, min_margin

    def labels(self, image, rgb, box):
        camera, spec = self.camera, self.spec
        yaw = box.heading_body_rad
        forward, left = (cos(yaw), sin(yaw)), (-sin(yaw), cos(yaw))
        basis = np.column_stack((forward, left))
        white = (rgb.min(axis=2)>=175) & (np.ptp(rgb, axis=2)<=25)
        center = np.asarray(box.center_body) @ basis
        inside_box = np.array([spec.length_m, spec.width_m])/2
        labels = []
        for ys, xs in components(white):
            if len(xs)<40 or np.ptp(ys)<12 or xs.min()==0 or xs.max()==camera.size[0]-1 or ys.max()==camera.size[1]-1:
                continue
            try:
                ground = camera.ground(np.column_stack((xs,ys)) + .5, spec.paper_z_m) @ basis
            except ValueError:
                continue
            lo, hi = np.quantile(ground, [.01, .99], axis=0)
            size = np.array([spec.label_long_m, spec.label_cross_m])
            if np.any(np.abs(hi-lo-size) > .25*size):
                continue
            if np.any(np.maximum(np.abs(lo-center),np.abs(hi-center)) > inside_box):
                continue
            # Project the observed ground-aligned patch. Its orientation may be reversed.
            quad, depth = camera.projection(np.array([[hi[0],hi[1]], [hi[0],lo[1]], [lo[0],lo[1]], [lo[0],hi[1]]])
                                            @ basis.T, spec.paper_z_m)
            if np.any(depth<=0) or not camera.inside(quad).all():
                continue
            canonical = (96,72)
            mapping = transform(quad - .5, canonical)
            patch = image.convert('L').transform(canonical, Image.Transform.PERSPECTIVE,
                                                 tuple(mapping.ravel()[:8]), Image.Resampling.BILINEAR,
                                                 fillcolor=255).crop((5,6,91,66))
            observed = [ink(patch),ink(patch.transpose(Image.Transpose.ROTATE_180))]
            if any(sample is None for sample in observed):
                labels.append(Label(tuple(map(tuple,quad)),None,{},'NO_WORD_PIXELS'))
                continue
            scores = {key: float(max(vec @ val / (np.linalg.norm(vec)*np.linalg.norm(val)) for vec in observed))
                      for key, val in self.templates.items()}
            first, second, *_ = sorted(scores, key=scores.get, reverse=True)
            reason = None
            if scores[first] < self.min_score:
                reason = 'LOW_WORD_SCORE'
            elif scores[first] - scores[second] < self.min_margin:
                reason = 'AMBIGUOUS_WORD'
            labels.append(Label(tuple(map(tuple,quad)),first if not reason else None,scores,reason))
        return tuple(labels)

    def inspect(self, image, target):
        if target not in self.templates:
            return Observation(target,None,None,(),'UNSUPPORTED_TARGET')
        if image.size != self.camera.size or image.mode != 'RGB':
            return Observation(target,None,None,(),'WRONG_RGB_FORMAT')
        rgb = np.asarray(image)
        try:
            box = fit_box(rgb,self.camera,self.spec)
        except ValueError as error:
            return Observation(target,None,None,(),str(error))
        labels = self.labels(image,rgb,box)
        names = {row.name for row in labels if row.name is not None}
        if len(names) > 1:
            return Observation(target,None,box,labels,'CONFLICTING_LABELS')
        name = next(iter(names),None)
        reason = None if name == target else ('WRONG_TARGET' if name else 'NO_READABLE_LABEL_IN_BOX')
        return Observation(target,name,box,labels,reason)

def overlay(image, observation):
    result = image.copy()
    pen = ImageDraw.Draw(result)
    box = observation.box
    if box is not None:
        for line in box.sides_uv:
            pen.line(line,fill='#00e4fa',width=1)
        pen.line(box.corners_uv,fill='#00e4fa',width=2)
        for u,v in box.corners_uv:
            pen.ellipse((u-2,v-2,u+2,v+2),fill='#00e4fa')
    for label in observation.labels:
        pen.polygon(label.corners_uv,outline='#f8f439' if label.name else '#bbb8c8',width=2)
    msg = f'{observation.requested}: {observation.observed or "UNKNOWN"}  {observation.reason or "MATCH"}'
    pen.text((6,6),msg,fill='white',stroke_width=1,stroke_fill='black')
    return result


