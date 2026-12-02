"""Offline static review using the frozen R1 vision and registration functions."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from math import cos, tan
from pathlib import Path
import sys
from time import perf_counter_ns, process_time

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_metrics import distribution, memory_counters
from calibration.camera import CalibratedPlane
from experiments.replay import frozen
from navigation.resources import inputs, read
from navigation.robust_navigation import fit_registration_tapes, road_relative_pose


FRAME_SIZE = (320, 240)


def view(rgb, ground, conventional, diagnostic, papers, queries, projection):
    frame = Image.fromarray(rgb)
    draw = ImageDraw.Draw(frame)
    for corridor, color, limits, perpendicular in (
        (conventional, "#41EE53", (.14, .76), False), (diagnostic, "#FFD340", (.19, .29), True),
    ):
        if not corridor:
            continue
        heading = corridor["heading_rad"]
        half_width = corridor["width_m"] / 2
        if perpendicular:
            half_width /= cos(heading)
        for offset in (-half_width, 0, half_width):
            xy = [(x, corridor["lateral_m"] + x * tan(heading) + offset) for x in limits]
            points, depth = ground.camera.projection(xy, 0.0)
            if min(depth) > 0 and np.isfinite(points).all():
                draw.line([tuple(p) for p in points], color, width=2 if not offset else 1)
    for paper in papers:
        poly = paper.get("visible_polygon")
        if poly and len(poly) >= 3:
            points = [tuple(point) for point in poly]
            draw.line(points + points[:1], "#39CCFF", width=2)
            name = paper.get("name", {}).get("value", "?")
            arrow = paper.get("arrow", {}).get("value", "?")
            draw.text(points[0], f"{name} {arrow}", fill="#FFFFFF", stroke_fill="black", stroke_width=1)
    road = f"Road {'YES' if conventional else 'NO'}  Two tape {'YES' if diagnostic else 'NO'}"
    signs = f"HM {queries['HM']['direction']} | GS {queries['GS']['direction']}"
    for y, line in enumerate((road, signs, projection), start=1):
        draw.text((3, 12 * y - 10), line, fill="white", stroke_fill="black", stroke_width=1)
    return frame


def load_image(path):
    data = path.read_bytes()
    with Image.open(BytesIO(data), formats=("PNG", "BMP", "JPEG")) as image:
        if image.size != FRAME_SIZE:
            raise ValueError(f"V10 needs native 320x240, got {image.size}")
        rgb = np.asarray(image.convert("RGB"))
        info = {"width": image.width, "height": image.height, "file_format": image.format,
                "file_mode": image.mode, "exif_orientation": image.getexif().get(274),
                "sha256": sha256(data).hexdigest()}
    return rgb, info


def geometry(corridor):
    if corridor is None:
        return None
    lateral, yaw = road_relative_pose(corridor)
    return {"diagnostic_vehicle_lateral_m": lateral, "diagnostic_vehicle_yaw_rad": yaw, **corridor}


def inspect(rgb, ground, vision, calibrated):
    began = perf_counter_ns()
    work = calibrated.rectify(rgb) if calibrated else rgb
    regular = ground.observe(work, transverse=False)
    black_pair = ground.corridor(ground.masks(work), work.max(axis=2) < 60)
    diagnostic = fit_registration_tapes(work, ground, .29)
    hm, papers = vision.inspect(Image.fromarray(work), "HM")
    gs = vision.reader.query(papers, "GS")
    return work, regular, black_pair, diagnostic, papers, {"HM": hm, "GS": gs}, (perf_counter_ns() - began) / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--origin", required=True, choices=("synthetic_fixture", "car_capture"))
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.source.iterdir() if p.is_file() and p.suffix.lower() in (".bmp", ".jpg", ".jpeg", ".png"))
    if not paths:
        parser.error("No images in the supplied directory")

    _, snapshot, _ = frozen()
    calibrated = None
    if args.calibration:
        calibrated = CalibratedPlane.load(read(args.calibration))
        snapshot.camera_plane = calibrated
    mode = "calibrated_projection" if calibrated else "nominal_projection_diagnostic_only"
    vision, _, ground, _ = inputs(snapshot)
    args.output.mkdir(parents=True)
    (args.output / "overlays").mkdir()
    rows = []
    started, cpu = perf_counter_ns(), process_time()
    for index, path in enumerate(paths, start=1):
        row = {"input": path.name, "origin": args.origin, "projection": mode,
               "capture_device_ns": None, "independent_geometry_label": None}
        try:
            before_decode = perf_counter_ns()
            rgb, info = load_image(path)
            row.update(info, decode_ms=(perf_counter_ns() - before_decode) / 1e6)
            work, regular, dark, diagnostic, papers, queries, elapsed_ms = inspect(rgb, ground, vision, calibrated)
            name = f"{index:04}_{path.stem}.png"
            view(work, ground, regular["corridor"], diagnostic, papers, queries, mode).save(args.output / "overlays" / name)
            row.update(status="reviewed", overlay=f"overlays/{name}", v10_static_processing_ms=elapsed_ms,
                       regular=geometry(regular["corridor"]), regular_black_pair=geometry(asdict(dark)) if dark else None,
                       corridor_conflict=regular["corridor_conflict"], two_black_tapes=geometry(diagnostic),
                       sign_queries=queries, papers=papers)
        except (OSError, ValueError) as error:
            row.update(status="review_failed", failure=str(error))
        rows.append(row)
    elapsed_s = (perf_counter_ns() - started) / 1e9
    measured = [row for row in rows if row["status"] == "reviewed"]
    result = {"source_origin": args.origin, "projection": mode, "sensor_fps": None,
              "calibration_sha256": sha256(args.calibration.read_bytes()).hexdigest() if calibrated else None,
              "input_count": len(rows), "reviewed": len(measured), "failed": len(rows) - len(measured),
              "regular_corridors": sum(row["regular"] is not None for row in measured),
              "two_black_tape_corridors": sum(row["two_black_tapes"] is not None for row in measured),
              "v10_static_processing_ms": distribution([row["v10_static_processing_ms"] for row in measured]),
              "file_decode_ms": distribution([row["decode_ms"] for row in measured]),
              "elapsed_host_wall_s": elapsed_s,
              "cpu_pct_of_one_logical_processor": 100 * (process_time() - cpu) / elapsed_s,
              "memory": memory_counters(), "frames": rows}
    (args.output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "frames"}, ensure_ascii=False))
    raise SystemExit(not measured)


if __name__ == "__main__":
    main()
