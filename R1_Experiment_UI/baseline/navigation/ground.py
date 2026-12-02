"""RGB-only road measurements in the camera's public ground plane."""

from dataclasses import asdict, dataclass

from math import atan, hypot

import numpy as np

from .sensors import road_features, runs

@dataclass(frozen=True)
class Corridor:
    source: str
    lateral_m: float
    heading_rad: float
    width_m: float
    rows: int
    span_m: float
    rms_m: float

@dataclass(frozen=True)
class Mark:
    name: str
    x_m: float
    y_m: float
    support_px: int

PALETTE = {"PIVOT": (35, 200, 90), "LEFT": (25, 130, 230), "RIGHT": (205, 45, 215)}

AMBER = (183, 120, 61)

class GroundVision:
    def __init__(self, camera):
        self.camera = camera
        rows = np.arange(camera.size[1]) + .5
        ray_ok = rows > camera.principal[1]-camera.focal[1]*np.tan(camera.pitch)
        # Projection at the middle column determines the row's metric distance.
        self.valid_rows = np.flatnonzero(ray_ok)
        ground = camera.ground(np.column_stack((np.full(sum(ray_ok), camera.principal[0]), rows[ray_ok])), 0.)
        self.lane_rows = self.valid_rows[(ground[:, 0] >= .14) & (ground[:, 0] <= .76)]

    @staticmethod
    def masks(pixels):
        r, g, b = pixels.astype(np.int16).transpose(2, 0, 1)
        amber = (r > 100) & (g > 60) & (r-g > 25) & (g-b > 20)
        return amber

    def corridor(self, amber, dark=None):
        samples = []
        for row in self.lane_rows:
            if dark is not None:
                # Anti-aliased edges can leave one non-amber pixel adjacent to
                # the black core. Require amber on both sides of a bounded stroke.
                stripes = [(lo+hi)/2 for lo,hi in runs(dark[row])
                           if 3 <= lo < hi <= amber.shape[1]-3 and hi-lo <= 30
                           and amber[row,lo-3:lo].any() and amber[row,hi:hi+3].any()]
                if len(stripes) != 2:
                    continue
                a, b = stripes
            else:
                columns = np.flatnonzero(amber[row])
                if len(columns) < 8:
                    continue
                lo, hi = columns[[0, -1]]
                if lo <= 1 or hi >= amber.shape[1]-2 or len(columns)/(hi-lo+1) < .65:
                    continue
                a, b = lo+.5, hi+.5
            left, right = self.camera.ground([(a, row+.5), (b, row+.5)], 0.)
            width = left[1]-right[1]
            # A broad selection of credible nominal spacings is a diagnostic
            # condition, not an error interval or permission to cross geometry.
            if .20 <= width <= .34:
                samples.append((int(row), left[0], left[1], right[1]))
        segments = []
        for sample in samples:
            if not segments or sample[0] != segments[-1][-1][0]+1:
                segments.append([])
            segments[-1].append(sample)
        if not segments:
            return None
        run = max(segments, key=len)
        if len(run) < 8:
            return None
        _, x, left, right = np.asarray(run).T
        span = float(np.ptp(x))
        if span < .075:
            return None
        left_slope, left_intercept = np.polyfit(x, left, 1)
        right_slope, right_intercept = np.polyfit(x, right, 1)
        errors = np.r_[left-(left_slope*x+left_intercept), right-(right_slope*x+right_intercept)]
        rms = float(np.sqrt(np.mean(errors**2)))
        if rms > .012 or abs(left_slope-right_slope) > .12:
            return None
        slope = (left_slope+right_slope)/2
        return Corridor("BLACK_TAPE" if dark is not None else "AMBER_SILHOUETTE",
                        float((left_intercept+right_intercept)/2), atan(slope),
                        float(np.median(left-right)), len(run), span, rms)

    def marks(self, pixels):
        from .detect import components

        result = []
        for name, rgb in PALETTE.items():
            plausible = []
            for rows, cols in components(np.all(pixels == rgb, axis=2)):
                if len(rows) < 8 or any(np.isin(rows, self.valid_rows, invert=True)):
                    continue
                xy = self.camera.ground(np.column_stack((cols+.5, rows+.5)), 0.)
                extent_x, extent_y = np.ptp(xy, axis=0)
                if not (.13 < float(np.median(xy[:, 0])) < .68 and extent_x < .045 and
                        ((name == "PIVOT" and extent_y < .06) or
                         (name != "PIVOT" and .08 < extent_y < .27))):
                    continue
                center = (xy.min(axis=0)+xy.max(axis=0))/2
                if hypot(*center) < .70:
                    plausible.append(Mark(name, *map(float, center), len(rows)))
            if len(plausible) > 1:
                raise ValueError(f"AMBIGUOUS_FIXTURE_MARK:{name}")
            result.extend(plausible)
        return result

    def observe(self, pixels, *, fixture=False, transverse=True):
        pixels = np.asarray(pixels)
        if pixels.dtype != np.uint8 or pixels.shape != (*self.camera.size[::-1], 3):
            raise ValueError("RGB_SIZE_OR_TYPE")
        amber = self.masks(pixels)
        silhouette, stripe = self.corridor(amber), self.corridor(amber, pixels.max(axis=2) < 60)
        conflict = bool(silhouette and stripe and (abs(silhouette.lateral_m-stripe.lateral_m) > .035 or
                                                 abs(silhouette.heading_rad-stripe.heading_rad) > .15))
        corridor = None if conflict else (stripe or silhouette)
        cross = road_features(pixels) if transverse else None
        return {"corridor": asdict(corridor) if corridor else None,
                "road_fraction": float(np.mean(amber)),
                "transverse": {"row_px": cross["transverse_row_px"],
                               "support": cross["transverse_support_fraction"]} if cross else None,
                "marks": self.marks(pixels) if fixture else [], "corridor_conflict": conflict,
                "position_error_bound_m": None}


