"""以已有归档的 RGB 和编码器重新执行 V10，保持原始双钟。"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image

from hardware.devices import Frame, MockMotor
from navigation.control import MecanumKinematics
from navigation.fusion import Wheel
from navigation.navigation_v10 import RobustRoute
from navigation.plant import ZERO
from navigation.resources import ROOT, read
from navigation.scenario import Gate, Node, Station

FROZEN = ROOT/"configs/frozen.json"

def structured(value):
    if isinstance(value,dict):
        return SimpleNamespace(**{key:structured(v) for key,v in value.items()})
    return value

def frozen():
    bundle = read(FROZEN)
    snapshot = structured({"parameters":bundle["parameters"],"derived":bundle["derived"]})
    car = snapshot.parameters.robot
    kin = MecanumKinematics(wheel_radius_m=snapshot.derived.wheel_radius_m,
                            wheelbase_m=car.wheelbase_m,track_width_m=car.track_width_m,
                            layout="canonical_x",roller_angle_rad=car.roller_angle_rad)
    return bundle,snapshot,kin

def timestamps(row, rgb):
    return Frame(rgb,row["capture_ns"],row["render_done_ns"],None,row["rgb"],"frozen_archive")

def decode(archive, row):
    png = archive.read(row["rgb"])
    if sha256(png).hexdigest()!=row["png_sha256"]:
        raise ValueError("归档图像哈希不符")
    with Image.open(BytesIO(png),formats=["PNG"]) as image:
        rgb = np.asarray(image)
    if rgb.shape!=(240,320,3) or sha256(rgb.tobytes()).hexdigest()!=row["pixel_sha256"]:
        raise ValueError("归档 RGB 内容不符")
    return rgb,png

def playback(run, path:Path, stop_after_turn=False):
    bundle,snapshot,kin = frozen()
    with ZipFile(path) as archive:
        config = json.loads(archive.read("route.json"))
        nodes = tuple(Node(n["name"],n["kind"],Station(tuple(n["position_m"]),n["yaw_rad"]),
                           tuple(Gate(**g) for g in n["gates"])) for n in config["nodes"])
        start = config["nominal"]
        signed = Station(tuple(start["position_m"]),start["yaw_rad"])
        nav = RobustRoute(config["target"],config["run_id"],nodes,signed,snapshot,
                          SimpleNamespace(bounds=tuple(config["footprint_bounds_m"])),kin,
                          bundle["table"],bundle["envelope"])
        wheels = iter(json.loads(archive.read("wheels.json")))
        pending = next(wheels,None)
        motor = MockMotor(kin)
        previous_state = None
        changed = []
        completed_t_turn = False
        n = 0
        terminal_mismatches = []
        try:
            with archive.open("frames.jsonl") as lines:
                for line in lines:
                    row = json.loads(line)
                    while pending is not None and pending["ms"]<=row["consume_ms"]:
                        nav.encoder(Wheel(pending["ms"],tuple(pending["angles"]),tuple(pending["speed"])))
                        pending = next(wheels,None)
                    rgb,png = decode(archive,row)
                    proposed,evidence = nav.frame(rgb,row["consume_ms"],row["capture_ns"],
                                                   clock_ns=lambda:row["consume_ns"])
                    actual = proposed
                    if row["dispatch_ns"]-row["capture_ns"]>100_000_000:
                        actual = nav.stop("V9_WALL_FRAME_AGE")
                    # V10 was driven by historical encoder samples. Receipt does not feed back into V10.
                    age = row["dispatch_ns"]-row["capture_ns"]
                    if age<=100_000_000:
                        req,ack,_ = motor.tick(actual,row["capture_ns"],row["dispatch_ns"])
                    else:
                        req=ack=None
                    nav.dispatched(actual)
                    expected = row["command"]
                    difference = max(abs(getattr(actual,key)-expected[key]) for key in ("v_x","v_y","yaw_rate"))
                    if difference>1e-8 or nav.state!=row["state"]:
                        terminal_mismatches.append({"frame":n,"command_max_delta":difference,
                                                    "observed_state":nav.state,"expected_state":row["state"]})
                    if nav.state!=previous_state:
                        changed.append([row["consume_ms"],nav.state])
                        previous_state=nav.state
                    run.row(frame=timestamps(row,rgb),png=png,encoder=nav.wheel,
                            command_proposed=proposed,command_virtual=actual,request=req,receipt=ack,
                            v10_estimate=evidence,independent_geometry_label=row["reference_truth"],
                            source_archive_state=row["state"],physical_motor_writes=0)
                    n += 1
                    if terminal_mismatches or nav.state in ("PARKING_HOLD","SAFE_STOP"):
                        break
                    if (stop_after_turn and nav.state=="EXIT" and nav.node.kind=="t_junction"
                            and nav.active_gate.direction in ("LEFT","RIGHT")):
                        completed_t_turn = True
                        break
        finally:
            motor.emergency_stop("REPLAY_FINISHED")
        expected_end = "EXIT" if stop_after_turn else config["expected_state"]
        held_ms = 0
        if nav.state=="PARKING_HOLD" and not stop_after_turn:
            for sample in ([] if pending is None else [pending])+list(wheels):
                nav.encoder(Wheel(sample["ms"],tuple(sample["angles"]),tuple(sample["speed"])))
                held_ms = max(held_ms,nav.rest_ms)
                run.row(encoder=nav.wheel,command_proposed=ZERO,command_virtual=ZERO,
                        phase="ARCHIVED_STOP_TAIL",independent_geometry_label=sample["reference_truth"],
                        physical_motor_writes=0)
        matched = n>0 and not terminal_mismatches and nav.state==expected_end
        matched = matched and (completed_t_turn or not stop_after_turn)
        matched = matched and (nav.state!="PARKING_HOLD" or held_ms>=500)
        return {"matched":matched,"frames":n,"final_state":nav.state,
                "failure_reason":nav.first_fault,"state_transitions":changed,"decisions":nav.decisions,
                "parking_stop":nav.parking_stop,"archived_rest_ms":held_ms,
                "differences":terminal_mismatches,"completed_t_turn":completed_t_turn,
                "historical_classification":config["historical_classification"],
                "physical_motor_writes":0}

