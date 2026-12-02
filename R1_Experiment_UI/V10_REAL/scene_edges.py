"""Pixel evidence for transverse dark tape and partially visible red parking frames."""

from math import hypot, pi

import cv2
import numpy as np


def transverse_band(rgb, *, first_row=None, allow_partial=False, thin_from_row=None):
    height = rgb.shape[0]
    start = int(height * .44) if first_row is None else first_row
    stop = int(height * .83)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    luma = gray[start:stop]
    shoulders = gray[start - 6:stop - 6] + gray[start + 6:stop + 6]
    color = rgb[start:stop].astype(np.int16)
    neutral = (color[:, :, 0] - color[:, :, 1] <= 23) & (color[:, :, 0] - color[:, :, 2] <= 21)
    contrast = shoulders - 2 * luma
    dark = neutral & (luma <= 100) & (contrast >= 64)
    # A broad stripe should appear across the image, not just beside one edge.
    columns = np.array_split(dark, 4, axis=1)
    fraction = dark.mean(axis=1)
    supported = (fraction >= .72) & np.logical_and.reduce([part.mean(axis=1) >= .63 for part in columns])
    changes = np.flatnonzero(np.diff(np.pad(supported.astype(np.int8), 1)))
    bands = [(lo, hi) for lo, hi in zip(changes[::2], changes[1::2]) if 2 <= hi - lo <= 10]
    if bands:
        lo, hi = max(bands, key=lambda span: fraction[span[0]:span[1]].mean())
        return {'row_px': start + (lo + hi - 1) // 2, 'thickness_px': int(hi - lo),
                'dark_fraction': float(fraction[lo:hi].mean()), 'kind': 'transverse_tape_candidate'}
    if thin_from_row is not None:
        # The far edge of the T can span the view in only one or two slightly sloping rows.
        near_gray = (color[:, :, 0] - color[:, :, 1] <= 30) & (color[:, :, 0] - color[:, :, 2] <= 32)
        thin = near_gray & (luma <= 135) & (contrast >= 27)
        spread = cv2.dilate(thin.astype(np.uint8), np.ones((5, 1), dtype=np.uint8))
        coverage = spread.mean(axis=1)
        complete = (coverage >= .66) & np.logical_and.reduce(
            [part.mean(axis=1) >= .50 for part in np.array_split(spread, 4, axis=1)])
        complete[:max(0, thin_from_row - start)] = False
        possible = np.flatnonzero(complete)
        if possible.size:
            row = max(possible, key=lambda idx: (coverage[idx], thin[idx].mean()))
            return {'row_px': start + int(row), 'dark_fraction': float(coverage[row]),
                    'kind': 'transverse_tape_candidate', 'detector':'thin_contrasting_band'}
    if allow_partial:
        # The T inlet tapes end at opposite edges before the far crossbar comes into view.
        sides = np.minimum(dark[:, :32].mean(axis=1), dark[:, -32:].mean(axis=1))
        middle = dark[:, 85:235].mean(axis=1)
        possible = np.flatnonzero((sides >= .55) & (middle < .30))
        if possible.size:
            row = possible[np.argmax(sides[possible])]
            return {'row_px': start + int(row), 'side_support': float(sides[row]), 'kind': 'paired_tape_ends'}
    return None


def far_opposite_band(rgb, gray):
    """The opposite tape can have low contrast while the inlet tapes leave the view."""
    start, stop, shoulder = 90, 110, 4
    columns = slice(16, gray.shape[1]-16)
    luma = gray[start:stop, columns].astype(np.int16)
    # Sample both shoulders locally so a neighboring dark edge does not hide the tape.
    above = np.maximum.reduce([gray[start-d:stop-d, columns] for d in range(2, shoulder+1)]) - luma
    below = np.maximum.reduce([gray[start+d:stop+d, columns] for d in range(2, shoulder+1)]) - luma
    color = rgb[start:stop, columns].astype(np.int16)
    red_green = color[:, :, 0] - color[:, :, 1]
    red_blue = color[:, :, 0] - color[:, :, 2]
    bilateral = (above >= 3) & (below >= 3) & (above+below >= 10)
    contrasted = bilateral & (red_green <= 32) & (red_blue <= 38)
    dark = contrasted & (luma < 142)
    narrow_kernel = np.ones((3, 1), dtype=np.uint8)
    spread = cv2.dilate(dark.astype(np.uint8), narrow_kernel)
    coverage = spread.mean(axis=1)
    quarters = np.array([part.mean(axis=1) for part in np.array_split(spread, 4, axis=1)])
    least_quarter = quarters.min(axis=0)
    strong = (coverage >= .69) & (least_quarter >= .50)
    wider_trace = ()
    if not strong.any():
        # A shallow slope can put the same band just outside the narrower vertical window.
        wider = cv2.dilate(dark.astype(np.uint8), np.ones((5, 1), dtype=np.uint8))
        wider_coverage = wider.mean(axis=1)
        wider_quarters = np.array([part.mean(axis=1) for part in np.array_split(wider, 4, axis=1)])
        wider_least = wider_quarters.min(axis=0)
        supported = np.flatnonzero((wider_coverage >= .69) & (wider_least >= .50))
        if supported.size:
            row = max(supported, key=lambda idx: (wider_coverage[idx], dark[idx].mean()))
            return {'row_px':start+int(row), 'dark_fraction':float(wider_coverage[row]),
                    'least_quarter_support':float(wider_least[row]), 'kind':'far_opposite_tape'}
        wider_trace = np.flatnonzero((wider_coverage >= .64) & (wider_least >= .50))
    weak = (coverage >= .64) & (least_quarter >= .30)
    # A single faint quarter can only keep an already observed far edge in view.
    weak |= (coverage >= .70) & (least_quarter >= .25) & ((quarters >= .60).sum(axis=0) >= 3)
    # One faint quarter can be inside the image, provided the other three still support the tape.
    weak |= (coverage >= .70) & (least_quarter >= .08) & ((quarters >= .68).sum(axis=0) >= 3)
    for kind, supported in (('far_opposite_tape', strong), ('far_opposite_trace', weak)):
        possible = np.flatnonzero(supported)
        if possible.size:
            row = max(possible, key=lambda idx: (coverage[idx], dark[idx].mean()))
            return {'row_px':start+int(row), 'dark_fraction':float(coverage[row]),
                    'least_quarter_support':float(least_quarter[row]), 'kind':kind}
    if len(wider_trace):
        row = max(wider_trace, key=lambda idx: (wider_coverage[idx], dark[idx].mean()))
        return {'row_px':start+int(row), 'dark_fraction':float(wider_coverage[row]),
                'least_quarter_support':float(wider_least[row]), 'kind':'far_opposite_trace'}
    # With less color evidence, require stronger support from the continuous dark stripe.
    for contrast_mask, required_coverage, required_quarter in (
            (contrasted, .69, .50), (bilateral & (red_green <= 32) & (red_blue <= 50), .85, .50),
            (bilateral, .90, .80)):
        lighter = contrast_mask & (luma < 145)
        spread = cv2.dilate(lighter.astype(np.uint8), narrow_kernel)
        coverage = spread.mean(axis=1)
        least_quarter = np.minimum.reduce([part.mean(axis=1) for part in np.array_split(spread, 4, axis=1)])
        possible = np.flatnonzero((coverage >= required_coverage) & (least_quarter >= required_quarter))
        if possible.size:
            row = max(possible, key=lambda idx: (coverage[idx], lighter[idx].mean()))
            return {'row_px':start+int(row), 'dark_fraction':float(coverage[row]),
                    'least_quarter_support':float(least_quarter[row]), 'kind':'far_opposite_trace'}
    return None


def _connected_tape_arm(dark, inlet, arm):
    xs, ys = zip(inlet, *arm)
    x0, y0 = max(0, min(xs) - 3), max(0, min(ys) - 3)
    x1, y1 = max(xs) + 4, max(ys) + 4
    _, labels = cv2.connectedComponents(dark[y0:y1, x0:x1], connectivity=8)
    inlet_label = labels[inlet[1]-y0, inlet[0]-x0]
    return inlet_label != 0 and all(labels[y-y0, x-x0] == inlet_label for x, y in arm)


def inlet_tape_arms(gray, lane):
    """Find outward black arms adjoining the two measured inlet boundaries."""
    if not lane:
        return {}
    dark = (gray < 100).astype(np.uint8)*255
    arm_mask = dark.copy()
    arm_mask[:98] = 0
    # Include the near ground when testing whether the connected inner corners
    # have approached the vehicle. This changes corner visibility, not the
    # historical far-band detector or its row thresholds.
    arm_mask[int(.82*gray.shape[0]):] = 0
    measured = cv2.HoughLinesP(arm_mask, 1, pi/180, 10, minLineLength=18, maxLineGap=4)
    if measured is None:
        return {}
    arms = []
    for x0, y0, x1, y1 in measured.reshape(-1, 4).tolist():
        if x0 > x1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if x1-x0 >= 18 and abs(y1-y0) <= .10*(x1-x0)+1:
            arms.append(((x0, y0), (x1, y1)))
    result = {}
    for side, inner in (('left', 1), ('right', 0)):
        inlet = lane[side][0]
        x, y = inlet
        nearby = [arm for arm in arms if abs(arm[inner][0]-x) <= 14 and abs(arm[inner][1]-y) <= 5]
        for arm in sorted(nearby, key=lambda item: abs(item[inner][0]-x)+abs(item[inner][1]-y)):
            if _connected_tape_arm(dark, inlet, arm):
                result[side] = {'corner':arm[inner], 'arm':arm, 'inlet_end':inlet}
                break
    return result


def x_on(line, row):
    (x0, y0), (x1, y1) = line
    return x0 + (x1 - x0) * (row - y0) / (y1 - y0)


def visible_crossbar(lines, side_left, side_right, boundary, width):
    matches = []
    for line in lines:
        (x0, y0), (x1, y1) = line
        row = (y0 + y1) / 2
        if abs(row - boundary) > 10:
            continue
        lo, hi = x_on(side_left, row), x_on(side_right, row)
        if hi - lo < width * .16:
            continue
        overlap = max(0, min(max(x0, x1), hi) - max(min(x0, x1), lo))
        if overlap >= .60 * (hi - lo):
            matches.append((overlap, line))
    return max(matches)[1] if matches else None


def red_parking_edges(rgb):
    height, width = rgb.shape[:2]
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    red = ((r >= 80) & (r-g >= 25) & (r-b >= 22) & (4*r >= 5*g)).astype(np.uint8) * 255
    red[:int(height * .40)] = 0
    lines = cv2.HoughLinesP(red, 1, pi / 180, 14, minLineLength=22, maxLineGap=7)
    if lines is None:
        return None
    left, right, bars = [], [], []
    for x0, y0, x1, y1 in lines.reshape(-1, 4).tolist():
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        dx, dy = x1-x0, y1-y0
        line = ((x0,y0),(x1,y1))
        if abs(dx) >= width * .12 and dy <= max(2, .085 * abs(dx)):
            bars.append(line)
        elif dy >= 12:
            slope = dx / dy
            if not .25 <= abs(slope) <= 5:
                continue
            midpoint = (x0+x1)/2
            if slope < 0 and midpoint < .48*width:
                left.append(line)
            elif slope > 0 and midpoint > .52*width:
                right.append(line)
    pairs = []
    for side_left in left:
        for side_right in right:
            top = max(side_left[0][1], side_right[0][1])
            bottom = min(side_left[1][1], side_right[1][1])
            mid = (top+bottom)/2
            if bottom-top >= 10 and .24*width <= x_on(side_right, mid)-x_on(side_left, mid) <= .96*width:
                strength = sum(hypot(b[0]-a[0], b[1]-a[1]) for a,b in (side_left,side_right))
                pairs.append((bottom-top, strength, side_left, side_right))
    if not pairs:
        return None
    _, _, side_left, side_right = max(pairs)
    top = min(side_left[0][1], side_right[0][1])
    bottom = max(side_left[1][1], side_right[1][1])
    far = visible_crossbar(bars, side_left, side_right, top, width)
    near = visible_crossbar(bars, side_left, side_right, bottom, width)
    if near == far:
        near = None
    return {'left': side_left, 'right': side_right, 'far_crossbar': far, 'near_crossbar': near,
            'kind': 'pixel_red_frame_evidence'}
