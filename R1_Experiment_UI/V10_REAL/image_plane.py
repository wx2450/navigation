"""Pixel-only diagnostic for the real low-viewpoint camera.

Reused from the E05 retreat replay. Its coordinates never feed the planner.
"""

from math import hypot, pi

import cv2
import numpy as np


def search(bgr):
    return search_gray(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))


def search_gray(gray, measurements=None):
    height, width = gray.shape
    probe = height // 2
    dark = (gray < 95).astype(np.uint8) * 255
    dark[:int(height * .39)] = 0
    dark[int(height * .82):] = 0
    found = cv2.HoughLinesP(dark, 1, pi / 180, 12, minLineLength=21, maxLineGap=5)
    if measurements is not None:
        measurements['segments'] = found.reshape(-1, 4).tolist() if found is not None else []
    if found is None:
        return None

    left, right = [], []
    for segment in found.reshape(-1, 4).tolist():
        x0, y0, x1, y1 = segment
        if y0 > y1:
            x0, y0, x1, y1 = x1, y1, x0, y0
        if y1-y0 < 5:
            continue
        slope = (x1-x0)/(y1-y0)
        line = ((x0, y0), (x1, y1))
        if max(x0, x1) < .46*width and -4.5 <= slope <= -.6:
            left.append(line)
        elif min(x0, x1) > .54*width and .6 <= slope <= 4.5:
            right.append(line)

    def x_at(segment, row):
        (x0,y0),(x1,y1) = segment
        return x0+(x1-x0)*(row-y0)/(y1-y0)

    pairs = []
    for l in left:
        for r in right:
            top, bottom = max(l[0][1], r[0][1]), min(l[1][1], r[1][1])
            if bottom-top+1 < 7:
                continue
            # Keep the fixed probe when supported. Only sample nearby rows where both segments exist.
            pair_row = max(top, min(probe, bottom))
            if abs(pair_row-probe) > 12:
                continue
            lx, rx = x_at(l, pair_row), x_at(r, pair_row)
            if not .35*width <= rx-lx <= .98*width:
                continue
            rank = (pair_row == probe, bottom-top, sum(hypot(b[0]-a[0], b[1]-a[1]) for a,b in (l,r)))
            pairs.append((rank, l, r, top, bottom, lx, rx, pair_row))
    if not pairs:
        return None
    _, l, r, top, bottom, lx, rx, row = max(pairs)
    return {'row': row, 'left': l, 'right': r, 'shared_rows': bottom-top+1,
            'center_x_px': (lx+rx)/2, 'width_px': rx-lx,
            'supported_center_segment': [(round((x_at(l,y)+x_at(r,y))/2), y) for y in (top,bottom)]}


def _edge_components(mask, *, left):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    candidates = []
    for label, (x, y, width, height, area) in enumerate(stats[1:].tolist(), start=1):
        touches = x <= 1 if left else x+width >= mask.shape[1]-1
        if touches and 8 <= width <= mask.shape[1]-2 and 3 <= height <= 34 and area >= 25:
            candidates.append((area, y, y+height, label))
    return labels, sorted(candidates, reverse=True)


def search_short_border_pair(gray, probe):
    """Find both cropped tapes using their visible pixels, even near a horizontal corner."""
    height, width = gray.shape
    offset = int(.45*height)
    border = int(.20*width)
    dark = gray[offset:int(.74*height)] < 95
    left_labels, left = _edge_components(dark[:, :border], left=True)
    right_labels, right = _edge_components(dark[:, -border:], left=False)
    for _, l_top, l_bottom, l_label in left:
        for _, r_top, r_bottom, r_label in right:
            top, bottom = max(l_top, r_top), min(l_bottom, r_bottom)
            if bottom-top < 2 or dark[top:bottom, int(.30*width):int(.70*width)].mean() >= .25:
                continue
            rows = []
            for row in range(top, bottom):
                lx = np.flatnonzero(left_labels[row] == l_label)
                rx = np.flatnonzero(right_labels[row] == r_label)
                if lx.size and rx.size:
                    rows.append((row+offset, int(lx[-1]), int(rx[0])+width-border))
            if len(rows) >= 2:
                row, lx, rx = min(rows, key=lambda item: abs(item[0]-probe))
                first, last = rows[0], rows[-1]
                return {'source':'short_border_pair', 'row':row, 'left':((first[1], first[0]), (last[1], last[0])),
                        'right':((first[2], first[0]), (last[2], last[0])), 'shared_rows':len(rows),
                        'center_x_px':(lx+rx)/2, 'width_px':rx-lx,
                        'supported_center_segment':[(round((a+b)/2), y) for y, a, b in (first,last)]}
    return None
