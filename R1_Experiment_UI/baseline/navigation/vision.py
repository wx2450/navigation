"""Independent traditional HM/GS evidence candidates. Inputs are RGB and calibration."""

from dataclasses import dataclass

from math import cos, sin

from types import FunctionType

import numpy as np

from PIL import Image

from shapely.geometry import MultiPoint

from . import subpixel

from .parking_vision import components, fit_box, ink, linear_fit, transform

from .shadow_stream import support_rows

def bounds_on_row(mask):
    y, x = np.nonzero(mask)
    if not len(y):
        return np.empty((0, 2))
    first = np.full(mask.shape[0], mask.shape[1])
    last = np.full(mask.shape[0], -1)
    np.minimum.at(first, y, x)
    np.maximum.at(last, y, x)
    rows = np.flatnonzero(last >= 0)
    return np.concatenate((np.column_stack((first[rows], rows)), np.column_stack((last[rows], rows)))) + .5

def red_mask(rgb):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    return (r >= 80) & (r >= 2*g) & (r >= 2*b)

def expanded_crossbar(color, seed, camera, spec):
    try:
        return subpixel.red_crossbar(color, seed, camera, spec)
    except ValueError as exc:
        if str(exc) != 'SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT':
            raise

    corners = np.asarray(seed.corners_uv)
    ground = camera.ground(corners, spec.tape_z_m)
    direction = ground[0] - ground[1]
    direction /= np.linalg.norm(direction)
    outer, _ = camera.projection(ground + spec.tape_m*np.array([direction[1], -direction[0]]), spec.tape_z_m)
    span = np.ptp(corners[:, 0])
    cols = np.arange(max(0, int(np.ceil(corners[0, 0]+.1*span))),
                     min(color.shape[1], int(np.floor(corners[1, 0]-.1*span))))
    if not len(cols):
        raise ValueError('SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT')
    top, bottom = np.sort([np.polyval(np.polyfit(q[:, 0], q[:, 1], 1), cols+.5)
                           for q in (corners, outer)], axis=0)
    start, stop = np.floor(top-1.5).astype(int), np.ceil(bottom+1.5).astype(int)
    inside = (start >= 2) & (stop < color.shape[0]-1)
    cols, start, stop, width = cols[inside], start[inside], stop[inside], (bottom-top)[inside]
    if not len(cols):
        raise ValueError('SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT')
    original_bg = np.maximum(0., .5*(color[start-1, cols]+color[stop, cols]))
    upper_touched = color[start, cols]-original_bg >= subpixel.CHROMA_FLOOR
    lower_touched = color[stop-1, cols]-original_bg >= subpixel.CHROMA_FLOOR
    if np.count_nonzero(upper_touched & ~lower_touched) < .5*span or np.any(lower_touched):
        raise ValueError('SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT')
    start -= 1
    ys = start[:, None]+np.arange(max(stop-start))
    bg = np.maximum(0., .5*(color[start-1, cols]+color[stop, cols]))
    weights = color[np.minimum(ys, color.shape[0]-1), cols[:, None]]-bg[:, None]
    positive = (ys < stop[:, None]) & (weights >= subpixel.CHROMA_FLOOR)
    peaks = np.sum(positive & ~np.pad(positive[:, :-1], ((0, 0), (1, 0))), axis=1)
    if np.any(peaks > 1):
        raise ValueError('SUBPIXEL_MULTIPLE_CROSSBAR_PROFILES')
    weights[~positive] = 0.
    # At most two partly covered boundary rows in addition to the projected tape width.
    usable = ((peaks == 1) & ~positive[:, 0] & ~positive[np.arange(len(cols)), stop-start-1]
              & (weights.max(axis=1) >= subpixel.MIN_SIDE_CONTRAST)
              & (positive.sum(axis=1) <= np.ceil(width)+2))
    x = cols[usable]+.5
    if len(x) < .5*span or np.ptp(x) < .5*span:
        raise ValueError('SUBPIXEL_CROSSBAR_SUPPORT_INSUFFICIENT')
    selected = weights[usable]
    rows = np.sum((ys[usable]+.5)*selected, axis=1)/np.sum(selected, axis=1)
    return linear_fit(x, rows), len(x), float(np.median(rows))

refine_a = FunctionType(subpixel.refine.__code__, {**subpixel.refine.__globals__, 'red_crossbar': expanded_crossbar})

@dataclass(frozen=True)
class Marker:
    name: str | None
    reason: str | None
    center_body: tuple
    corners_uv: tuple
    long_axis_body: tuple
    measured_size_m: tuple
    scores: dict

def discover_markers(image, rgb, vision):
    """Discover both names from an unseeded full-frame white mask and calibrated plane."""
    white = (rgb.min(axis=2) >= 175) & (np.ptp(rgb, axis=2) <= 25)
    h, w = white.shape
    camera, spec = vision.camera, vision.spec
    expected = np.array([spec.label_long_m, spec.label_cross_m])
    gray = image.convert('L')
    markers, clipped = [], 0
    for y, x in components(white):
        if len(x) < 40 or np.ptp(y) < 12:
            continue
        if x.min() == 0 or x.max() == w-1 or y.min() == 0 or y.max() == h-1:
            clipped += 1
            continue
        # Use the independent left/right white extrema on each occupied image row.
        mask = np.zeros((int(np.ptp(y))+1, int(np.ptp(x))+1), bool)
        mask[y-y.min(), x-x.min()] = True
        contour = bounds_on_row(mask)+[x.min(), y.min()]
        try:
            points = camera.ground(contour, spec.paper_z_m)
        except ValueError:
            continue
        rect = MultiPoint(points).minimum_rotated_rectangle
        if rect.geom_type != 'Polygon':
            continue
        q = np.asarray(rect.exterior.coords)[:-1]
        edges = np.roll(q, -1, axis=0)-q
        lengths = np.linalg.norm(edges, axis=1)
        i = int(np.argmin(lengths))
        axis = edges[i]/lengths[i]
        if axis[0] < 0:
            axis = -axis
        left = np.array([-axis[1], axis[0]])
        size = np.array([lengths[i], lengths[(i+1)%4]])
        if np.any(abs(size-expected) > .25*expected):
            continue
        center = q.mean(axis=0)
        df, dl = axis*size[0]/2, left*size[1]/2
        quad, depth = camera.projection(np.array([center+df+dl, center+df-dl, center-df-dl, center-df+dl]), spec.paper_z_m)
        if np.any(depth <= 0) or not camera.inside(quad).all():
            continue
        canonical = (96, 72)
        try:
            coef = transform(quad-.5, canonical)
        except np.linalg.LinAlgError:
            continue
        patch = gray.transform(canonical, Image.Transform.PERSPECTIVE, tuple(coef.ravel()[:8]),
                               Image.Resampling.BILINEAR, fillcolor=255).crop((5, 6, 91, 66))
        vectors = [ink(patch), ink(patch.transpose(Image.Transpose.ROTATE_180))]
        reason, scores, name = 'NO_WORD_PIXELS', {}, None
        if all(vector is not None for vector in vectors):
            scores = {key: float(max(a@b/(np.linalg.norm(a)*np.linalg.norm(b)) for a in vectors))
                      for key, b in vision.templates.items()}
            first, second = sorted(scores, key=scores.get, reverse=True)[:2]
            reason = ('LOW_WORD_SCORE' if scores[first] < vision.min_score else
                      'AMBIGUOUS_WORD' if scores[first]-scores[second] < vision.min_margin else None)
            name = first if reason is None else None
        markers.append(Marker(name, reason, tuple(center), tuple(map(tuple, quad)), tuple(axis), tuple(size), scores))
    return tuple(markers), clipped

def visible_context(mask, box, camera, spec):
    """Conservative uniqueness witness for a single visibly consistent red outline."""
    y, x = np.nonzero(mask)
    if not len(y):
        return 'NO_RED_CONTEXT'
    # Count independent horizontal tape runs before the single-box detector can select a winner.
    edges = np.diff(mask.astype(np.int8), axis=1, prepend=0, append=0)
    if np.any(np.count_nonzero(edges, axis=1)>4):
        return 'COMPETING_RED_RUNS'
    uv = np.column_stack((x, y))+.5
    try:
        points = camera.ground(uv, spec.tape_z_m)
        # Same 1.5 px visual residual scale as the frozen line fit, converted locally.
        px = camera.ground(uv+[1.5, 0], spec.tape_z_m)
        py = camera.ground(uv+[0, 1.5], spec.tape_z_m)
        pm = camera.ground(uv-[0, 1.5], spec.tape_z_m)
    except ValueError:
        return 'UNBOUNDED_RED_CONTEXT'
    tol = np.linalg.norm(px-points, axis=1)+np.maximum(np.linalg.norm(py-points, axis=1), np.linalg.norm(pm-points, axis=1))
    basis = box_basis(box)
    forward, left = np.abs((points-box.center_body)@basis).T
    length, width = spec.length_m/2, spec.width_m/2
    allowed = ((forward <= length+spec.tape_m+tol) & (left <= width+spec.tape_m+tol)
               & ((forward >= length-tol) | (left >= width-tol)))
    return None if np.all(allowed) else 'UNEXPLAINED_RED_CONTEXT'

def box_basis(box):
    c, s = cos(box.heading_body_rad), sin(box.heading_body_rad)
    return np.array([[c, -s], [s, c]])

def fuse_markers(markers, box, vision, offset, tube):
    """Names carry identity. Calibrated paper geometry only checks spatial membership."""
    names = [x for x in markers if x.name is not None]
    if box is None:
        return None, 'NO_COMPLETE_BOX'
    basis = box_basis(box)
    matches = []
    for marker in names:
        local = (np.asarray(marker.center_body)-box.center_body)@basis
        angular = abs(np.asarray(marker.long_axis_body)@basis[:, 0])
        tol = tube+box.far_edge_half_row_sensitivity_m
        corners = (vision.camera.ground(np.asarray(marker.corners_uv), vision.spec.paper_z_m)-box.center_body)@basis
        inside = np.all(np.abs(corners) <= np.array([vision.spec.length_m, vision.spec.width_m])/2)
        if (inside and abs(abs(local[0])-offset) <= tol and abs(local[1]) <= tol
                and angular >= cos(np.deg2rad(8))):
            matches.append((marker.name, 1 if local[0] > 0 else -1))
        else:
            return None, 'UNASSIGNED_NAMED_PAPER'
    if len({name for name, side in matches})>1 or len({side for name, side in matches}) != len(matches):
        return None, 'AMBIGUOUS_PAPER_ASSOCIATION'
    return (matches[0][0], None) if matches else (None, 'NO_READABLE_LABEL_IN_BOX')

def fit_seed(rgb, vision):
    try:
        return fit_box(rgb, vision.camera, vision.spec), None
    except ValueError as exc:
        return None, str(exc)

def partial_rows(rgb):
    return len(support_rows(rgb))


