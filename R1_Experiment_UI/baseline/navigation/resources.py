"""V10 识别资产和显式标定注入。"""
import json
from pathlib import Path

from PIL import Image

from . import detect, recognize
from .ground import GroundVision
from .parking_vision import BoxSpec, CameraPlane, ParkingVision
from .state_machine import Settings

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)

def image(relative):
    with Image.open(ROOT / relative, formats=["PNG"]) as source:
        return source.convert("RGB")

class FrozenVision:
    def __init__(self, config):
        paths = {name: image(f"assets/signs/direction/{name}.png")
                 for name in ("left_hm", "right_gs", "right_pk", "straight_pk")}
        text = dict(zip(("HM", "GS", "PK"), (paths[n] for n in ("left_hm", "right_gs", "right_pk"))))
        arrows = dict(zip(("LEFT", "RIGHT", "STRAIGHT"), (paths[n] for n in ("left_hm", "right_gs", "straight_pk"))))
        self.detect = detect.detect
        self.reader = recognize.Recognizer(config, text, arrows)
        self.config = config["detector"]
        self.min_paper_coverage = config["min_paper_coverage"]

    def inspect(self, rgb, target):
        proposals, _ = self.detect(rgb, self.config)
        papers = tuple(self.reader.read(rgb, p) for p in proposals)
        return self.reader.query(papers, target), papers

def inputs(snapshot):
    bundle = read(ROOT / "configs/frozen.json")
    scene = snapshot.parameters.scene
    if getattr(snapshot, "camera_plane", None) is None:
        derived = snapshot.derived
        camera = CameraPlane.from_configuration(snapshot.parameters.camera,
                                                (derived.camera_x_b_m, derived.camera_y_b_m))
    else:
        camera = snapshot.camera_plane
    tape, paper = getattr(snapshot, "plane_heights", (scene.visual_layer_offset_m, scene.visual_layer_offset_m * 2))
    spec = BoxSpec(scene.parking_inner_length_m, scene.parking_inner_width_m,
                   scene.red_line_width_m, scene.parking_label_width_m, scene.parking_label_length_m,
                   tape, paper)
    templates = {name: image(f"assets/signs/names/ground_{name.lower()}.png") for name in ("HM","GS","PK")}
    return FrozenVision(bundle["sign"]), Settings(**bundle["settings"]), GroundVision(camera), ParkingVision(
        camera, spec, templates, min_score=.80, min_margin=.12)

