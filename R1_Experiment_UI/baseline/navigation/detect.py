"""Small brightness/shape baseline for the historical nominal approach views."""

import numpy as np

from PIL import Image, ImageFilter

from .recognize import Paper, quad_from_rows

def components(mask):
    """Four-connected components with an explicit worklist."""
    work = np.pad(mask, 1)
    for y0, x0 in np.argwhere(work):
        if not work[y0, x0]:
            continue
        pending = [(int(y0), int(x0))]
        work[y0, x0] = False
        ys, xs = [], []
        while pending:
            y, x = pending.pop()
            ys.append(y-1)
            xs.append(x-1)
            for ny, nx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                if work[ny, nx]:
                    work[ny, nx] = False
                    pending.append((ny, nx))
        yield np.asarray(ys), np.asarray(xs)

def outline(rows, left, right):
    # Row envelopes preserve actual side clipping and require no contour library.
    return np.concatenate((np.column_stack((left,rows)),
                           np.column_stack((right[::-1],rows[::-1])))).tolist()

def side_fit(rows, edge, valid, min_rows, tolerance, trim_fraction):
    support = valid & (rows > rows[0]) & (rows < rows[-1])
    if np.count_nonzero(support) < max(4, min_rows):
        return None
    interior = np.flatnonzero(support)
    trim = int(len(interior)*trim_fraction)
    if trim:
        interior = interior[trim:-trim]
    line = np.polyfit(rows[interior], edge[interior], 1)
    residual = np.abs(np.polyval(line, rows) - edge)
    support &= residual < tolerance*2
    if np.count_nonzero(support) < max(4, min_rows):
        return None
    line = np.polyfit(rows[support], edge[support], 1)
    if np.mean(np.abs(np.polyval(line, rows[support]) - edge[support])) <= tolerance:
        return line
    return None

def describe(ys, xs, frame_size, cfg):
    w,h = frame_size
    scale = w/320
    lo, hi = int(ys.min()), int(ys.max())
    rows = np.arange(lo, hi+1)
    left, right = np.full(len(rows), w), np.full(len(rows), -1)
    np.minimum.at(left, ys-lo, xs)
    np.maximum.at(right, ys-lo, xs)
    info = {"pixel_area": len(xs), "bbox": [int(xs.min()), lo, int(xs.max()), hi]}
    if len(xs) < cfg["min_area_native"]*scale**2 or len(rows) < cfg["min_height_native"]*scale:
        return None, {**info, "status": "too_small"}
    clipped = [edge for edge, yes in (
        ("left", np.any(left==0)), ("right", np.any(right==w-1)),
        ("top", lo==0), ("bottom", hi==h-1)) if yes]
    eps = cfg["side_clip_tolerance_px"]
    trim = cfg.get("fit_trim_fraction", 0.0)
    visible = outline(rows, left, right)
    sides = (side_fit(rows,left,left>eps if "left" in clipped else left>=0,
                      cfg["min_side_fit_rows_native"]*scale,cfg["fit_error_native"]*scale,trim),
             side_fit(rows,right,right<w-1-eps if "right" in clipped else right<w,
                      cfg["min_side_fit_rows_native"]*scale,cfg["fit_error_native"]*scale,trim))
    plausible_crop = bool(clipped) and len(rows) >= cfg["min_clip_height_native"]*scale
    info["clipped_edges"] = clipped
    if all(side is not None for side in sides) and not ({"top","bottom"} & set(clipped)):
        x0 = np.polyval(sides[0], (lo,hi))
        x1 = np.polyval(sides[1], (lo,hi))
        widths = x1-x0
        ratio = float(widths[1]/widths[0]) if widths[0] > 1 else 0.0
        info["perspective_width_ratio"] = ratio
        if cfg["min_width_ratio"] <= ratio <= cfg["max_width_ratio"]:
            quad = quad_from_rows([[float(x0[0]),float(x1[0]),lo],
                                  [float(x0[1]),float(x1[1]),hi]])
            geometry = "estimated_side_cut" if clipped else "estimated_full"
            return (visible,quad,clipped,geometry), {**info,"status":geometry}
    if plausible_crop:
        return (visible,None,clipped,"visible_only"), {**info,"status":"visible_only"}
    return None, {**info,"status":"no_direction_paper_geometry"}

def detect(image, config):
    rgb = np.asarray(image)
    white = (rgb.min(axis=2)>=config["white_min"]) & (np.ptp(rgb,axis=2)<=config["white_range"])
    # A three-pixel closing joins thin interruptions in a border. Touching groups
    # stay one proposal until the geometry and subsequent paper score can vet it.
    closed = Image.fromarray(white.astype(np.uint8)*255).filter(
        ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    received = [describe(ys,xs,image.size,config) for ys,xs in components(np.asarray(closed)>0)]
    papers, diagnostics = [], []
    for data, info in received:
        if data is not None:
            ident = f"paper-{len(papers)+1}"
            papers.append(Paper(ident,*data))
            info["paper_id"] = ident
        diagnostics.append(info)
    return papers, diagnostics


