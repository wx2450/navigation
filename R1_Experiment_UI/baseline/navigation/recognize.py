"""Pixel-only recognition for a set of independently identified paper regions."""

from dataclasses import dataclass

import numpy as np

from PIL import Image, ImageDraw

UNKNOWN = "UNKNOWN"

@dataclass
class Paper:
    id: str
    visible: list
    quad: list | None
    edges: list
    geometry: str

def clip_polygon(poly, size):
    """Clip convex vertices against the pixel-center bounds of the image."""
    for axis, bound, sense in ((0, 0, 1), (0, size[0]-1, -1),
                               (1, 0, 1), (1, size[1]-1, -1)):
        clipped = []
        for a, b in zip(poly[-1:] + poly[:-1], poly):
            a_in = (a[axis] - bound) * sense >= 0
            b_in = (b[axis] - bound) * sense >= 0
            if a_in != b_in:
                t = (bound - a[axis]) / (b[axis] - a[axis])
                clipped.append([a[0] + t*(b[0]-a[0]), a[1] + t*(b[1]-a[1])])
            if b_in:
                clipped.append(list(b))
        poly = clipped
    return poly

def quad_from_rows(rows):
    (far_left, far_right, top), (near_left, near_right, bottom) = rows
    return [[far_left, top], [far_right, top], [near_right, bottom], [near_left, bottom]]

def transform(quad, shape):
    """Solve the eight linear constraints for canonical-to-source coordinates."""
    w, h = shape
    rows, targets = [], []
    for (u, v), (x, y) in zip(((0, 0), (w-1, 0), (w-1, h-1), (0, h-1)), quad):
        rows.extend(([u, v, 1, 0, 0, 0, -u*x, -v*x],
                     [0, 0, 0, u, v, 1, -u*y, -v*y]))
        targets.extend((x, y))
    return np.append(np.linalg.solve(rows, targets), 1.0).reshape(3, 3)

def project(matrix, points):
    points = np.atleast_2d(points)
    projected = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    return projected[:, :2] / projected[:, 2, None]

def corners(box):
    x0, y0, x1, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

def pixels(box, size):
    return tuple(round(v*(n-1)) for v, n in zip(box, size*2))

def foreground(patch):
    return np.clip((225.0 - np.asarray(patch, dtype=np.float32)) / 200.0, 0, 1)

def paper_mask(polygon, size):
    image = Image.new("1", size)
    if polygon:
        ImageDraw.Draw(image).polygon([tuple(p) for p in polygon], fill=1)
    return np.asarray(image)

class Recognizer:
    def __init__(self, config, names, arrows):
        self.config = config
        self.size = (config["width"], config["height"])
        self.vocab = frozenset(names)
        self.templates = {}
        for part, images in (("name", names), ("arrow", arrows)):
            box = pixels(config[part]["roi"], self.size)
            self.templates[part] = {key: self.variants(im, box) for key, im in images.items()}

    def variants(self, source, box):
        raster = foreground(source.convert("L").resize(self.size, Image.Resampling.BILINEAR))
        x0, y0, x1, y1 = box
        d = self.config["registration_px"]
        shifts_x = self.config.get("registration_x_px", (-d, 0, d))
        shifts_y = self.config.get("registration_y_px", (-d, 0, d))
        return np.stack([raster[y0+dy:y1+dy, x0+dx:x1+dx]
                         for dx in shifts_x for dy in shifts_y])

    def identify(self, part, matrix, warped, frame_size, support):
        cfg = self.config[part]
        x0, y0, x1, y1 = pixels(cfg["roi"], self.size)
        px, py = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        xy = project(matrix, np.column_stack((px.ravel(), py.ravel())))
        w, h = frame_size
        valid = ((xy[:, 0] >= 0) & (xy[:, 0] <= w-1) &
                 (xy[:, 1] >= 0) & (xy[:, 1] <= h-1))
        if support is not None:
            xys = np.rint(xy[valid]).astype(int)
            valid[valid] &= support[xys[:, 1], xys[:, 0]]
        observed = foreground(warped.crop((x0, y0, x1, y1))).ravel()[valid]
        evidence = project(matrix, corners(pixels(cfg["critical"], self.size)))
        lateral = evidence[1] - evidence[0]
        longitudinal = (evidence[2] + evidence[3] - evidence[0] - evidence[1]) / 2
        normal = np.array([-lateral[1], lateral[0]])
        height = abs(longitudinal @ normal) / np.linalg.norm(lateral)
        inside = ((evidence[:, 0] >= 0) & (evidence[:, 0] <= w-1) &
                  (evidence[:, 1] >= 0) & (evidence[:, 1] <= h-1)).all()
        coverage = None
        if support is not None:
            footprint = paper_mask(evidence.tolist(), frame_size)
            coverage = np.count_nonzero(footprint & support) / max(1, np.count_nonzero(footprint))
        scores = {}
        for name, reference in self.templates[part].items():
            variants = reference.reshape(len(reference), -1)[:, valid]
            norm = np.linalg.norm(variants, axis=1) * np.linalg.norm(observed)
            sim = np.divide(variants @ observed, norm, out=np.zeros_like(norm), where=norm>1e-8)
            scores[name] = float(sim.max())
        rank = sorted(scores, key=scores.get, reverse=True)
        margin = scores[rank[0]] - scores[rank[1]]
        reason = None
        if not inside:
            reason = "CONTENT_CLIPPED"
        elif coverage is not None and coverage < self.config["min_paper_coverage"]:
            reason = "OUTSIDE_PAPER_SUPPORT"
        elif height < cfg["min_height_px"]:
            reason = "INSUFFICIENT_SOURCE_PIXELS"
        elif scores[rank[0]] < cfg["min_score"]:
            reason = "LOW_TEMPLATE_SCORE"
        elif margin < cfg["min_margin"]:
            reason = "AMBIGUOUS_TEMPLATE"
        return {"value": rank[0] if reason is None else UNKNOWN, "reason": reason,
                "scores": scores, "margin": margin, "source_height_px": float(height),
                "roi_valid_fraction": float(valid.mean()), "critical_visible": bool(inside),
                "critical_paper_coverage": coverage,
                "evidence_polygon": evidence.tolist(),
                "score_region": clip_polygon(project(matrix, corners((x0,y0,x1,y1))).tolist(), frame_size)}

    def read(self, image, paper):
        pair = {"paper_id": paper.id, "visible_polygon": paper.visible, "quad": paper.quad,
                "clipped_edges": paper.edges, "geometry": paper.geometry, "paired": False}
        if paper.quad is None:
            for part in ("name", "arrow"):
                pair[part] = {"value": UNKNOWN, "reason": "UNRELIABLE_PAPER_GEOMETRY",
                              "paper_id": paper.id,
                              "scores": {}, "evidence_polygon": None, "score_region": None}
            pair["reason"] = "ASSOCIATION_UNCERTAIN"
            return pair
        matrix = transform(paper.quad, self.size)
        warped = image.convert("L").transform(self.size, Image.Transform.PERSPECTIVE,
                                              tuple(matrix.ravel()[:8]),
                                              Image.Resampling.BILINEAR, fillcolor=255)
        support = paper_mask(paper.visible, image.size) if "min_paper_coverage" in self.config else None
        for part in ("name", "arrow"):
            pair[part] = self.identify(part, matrix, warped, image.size, support)
            pair[part]["paper_id"] = paper.id
        pair["paired"] = all(pair[part]["value"] != UNKNOWN for part in ("name", "arrow"))
        pair["reason"] = None if pair["paired"] else "NAME_OR_ARROW_UNCERTAIN"
        return pair

    def query(self, papers, target):
        normalized = target.strip().upper() if target.isascii() else ""
        result = {"target": target, "normalized_target": normalized,
                  "direction": UNKNOWN, "paper_id": None}
        matches = [p for p in papers if p["name"]["value"] == normalized]
        if normalized not in self.vocab:
            reason = "UNSUPPORTED_TARGET"
        elif len(matches) > 1:
            reason = "DUPLICATE_TARGET"
        elif matches:
            paper = matches[0]
            result["paper_id"] = paper["paper_id"]
            if paper["paired"]:
                result["direction"] = paper["arrow"]["value"]
                reason = None
            else:
                reason = f"ARROW_UNCERTAIN:{paper['arrow']['reason']}"
        elif not papers:
            reason = "NO_PAPER_OBSERVED"
        elif any(p["name"]["value"] == UNKNOWN for p in papers):
            reason = "NO_CONFIRMED_MATCH:UNREADABLE_CANDIDATES"
        else:
            reason = "NO_CONFIRMED_MATCH"
        result["reason"] = reason
        return result


