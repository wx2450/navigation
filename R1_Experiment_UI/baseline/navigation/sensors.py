from dataclasses import asdict, dataclass

import numpy as np

def runs(mask):
    cuts = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return list(zip(cuts[::2], cuts[1::2], strict=True))

def road_features(rgb):
    """Extract local marking geometry for the archived amber/black road palette."""
    pixels = np.asarray(rgb, dtype=np.int16)
    if pixels.shape != (240, 320, 3):
        raise ValueError("native RGB required")
    r, g, b = pixels.transpose(2, 0, 1)
    ground = (r > 100) & (g > 60) & (r-g > 25) & (g-b > 20)
    dark = pixels.max(axis=2) < 45
    # Ground both above and below excludes the silhouette against the sky.
    bracket = dark[4:-4] & ground[:-8] & ground[8:]
    fractions = bracket[:, 60:260].mean(axis=1)
    candidate_row = int(np.argmax(fractions))
    support = float(fractions[candidate_row])
    row = candidate_row+4 if support >= .5 else None

    pairs = {}
    for v in range(4, 236):
        if not ground[v, 160]:
            continue
        strokes = [(int(lo), int(hi)) for lo,hi in runs(dark[v])
                   if 0 < lo < hi < 320 and hi-lo <= 20 and ground[v, lo-1] and ground[v, hi]]
        left = [x for x in strokes if x[1] <= 160]
        right = [x for x in strokes if x[0] > 160]
        if left and right:
            pairs[v] = [(sum(left[-1])-1)/2, (sum(right[0])-1)/2]
    segments = runs(np.array([i in pairs for i in range(240)], dtype=bool))
    longest = max(segments, key=lambda x: x[1]-x[0], default=None)
    corridor = None
    if longest and longest[1]-longest[0] >= 8:
        vs = np.arange(*longest)
        us = np.asarray([pairs[v] for v in vs])
        lines = [np.polyfit(vs, values, 1) for values in us.T]
        # Both boundaries must open towards the camera in this image cue.
        errors = [float(np.sqrt(np.mean((np.polyval(line, vs)-values)**2)))
                  for line,values in zip(lines, us.T, strict=True)]
        if lines[0][0] < 0 < lines[1][0] and max(errors) <= 2:
            corridor = {"rows": [int(vs[0]), int(vs[-1])], "support": len(vs),
                        "u_per_v": [line.tolist() for line in lines], "rms_px": errors}
    return {"transverse_row_px": row, "transverse_support_fraction": support,
            "corridor_side_pair": corridor, "paired_rows": len(pairs)}


