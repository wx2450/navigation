"""T01–T12 默认 dry-run。现场只支持显式静态相机输入。"""
import argparse
from dataclasses import asdict
from itertools import islice
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns
import traceback

import cv2
import numpy as np
from PIL import Image

from calibration.camera import CalibratedPlane, intrinsics, mounting
from calibration.wheels import bench_plan, calibrate
from experiments.records import Run, ground_label, save
from experiments.replay import FROZEN, frozen, playback
from hardware.devices import Blocked, MockMotor, camera_frames, images_in, real_motor
from navigation.navigator import Navigator, transverse_bands
from navigation.plant import ZERO
from navigation.resources import ROOT, inputs, read
from navigation.robust_navigation import fit_registration_tapes, road_relative_pose

TESTS = [f"T{n:02}" for n in range(1,13)]
ASSETS = ROOT/"assets/fixtures"
DEFAULT_INPUT = {
    "T02":ASSETS/"chessboard", "T03":ASSETS/"map_views", "T04":ASSETS/"map_views",
    "T05":ASSETS/"map_views", "T06":ASSETS/"map_views",
}
PARTITIONS = ("engineering", "static_train", "static_dev", "static_eval_quarantine")

def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("test",choices=TESTS)
    p.add_argument("--source",choices=("dry-run","replay","camera","real-motor"),default="dry-run")
    p.add_argument("--input",type=Path)
    p.add_argument("--output",type=Path,default=ROOT/"outputs")
    p.add_argument("--calibration",type=Path)
    p.add_argument("--plane-heights",type=Path)
    p.add_argument("--labels",type=Path)
    p.add_argument("--wheel-data",type=Path)
    p.add_argument("--mount-points",type=Path)
    p.add_argument("--glass-trigger",type=Path)
    p.add_argument("--camera-index",type=int)
    p.add_argument("--camera-backend",choices=("msmf","dshow"),default="msmf")
    p.add_argument("--frames",type=int)
    p.add_argument("--target",choices=("HM","GS"),default="HM")
    p.add_argument("--inner-corners",type=int,nargs=2)
    p.add_argument("--square-mm",type=float)
    p.add_argument("--partition",choices=PARTITIONS,default="engineering")
    p.add_argument("--group")
    return p.parse_args()

def require(condition, message):
    if not condition:
        raise Blocked(message)

def frame_source(a):
    if a.source=="camera":
        require(a.camera_index is not None and a.camera_index>=0,"CAMERA_INDEX_REQUIRED")
        require(a.frames is not None and a.frames>0,"FRAME_COUNT_REQUIRED")
        return camera_frames(a.camera_index,a.frames,a.camera_backend)
    folder = a.input or DEFAULT_INPUT[a.test]
    return images_in(folder)

def configured_inputs(a,snapshot):
    if a.calibration:
        snapshot.camera_plane = CalibratedPlane.load(read(a.calibration))
    elif a.source=="camera" and a.test in ("T04","T05","T06"):
        raise Blocked("MEASURED_CAMERA_CALIBRATION_REQUIRED")
    if a.plane_heights:
        heights = read(a.plane_heights)
        v = [heights["red_tape_z_m"],heights["paper_z_m"]]
        camera = getattr(snapshot,"camera_plane",None)
        if camera is None or not all(type(z) in (float,int) and math.isfinite(z) and 0<=z<camera.origin[2] for z in v):
            raise ValueError("标牌和红胶带高度必须低于光心")
        snapshot.plane_heights = tuple(v)
    return inputs(snapshot)

def timing(frames,a):
    stamps = np.array([f.received_ns for f in frames],dtype=np.int64)
    gaps = np.diff(stamps)/1e6
    result = {"frames":len(frames),"arrival_fps":(1000/float(gaps.mean()) if len(gaps) and gaps.mean()>0 else None),
              "arrival_gap_ms_p95":float(np.quantile(gaps,.95)) if len(gaps) else None,
              "read_ms_p95":float(np.quantile([(f.received_ns-f.capture_ns)/1e6 for f in frames],.95)),
              "time_reference":frames[0].timestamp_kind,"glass_to_host_ms":None}
    trigger = a.glass_trigger or (ASSETS/"glass_trigger_ns.json" if a.source=="dry-run" else None)
    if trigger:
        review = read(trigger)
        begin,end = (np.asarray(review[key],dtype=np.int64) for key in ("trigger_ns","visible_ns"))
        if begin.shape!=end.shape or not len(begin) or np.any(end<begin) or np.any(np.diff(begin)<=0):
            raise ValueError("光学触发时间表无效")
        delay=(end-begin)/1e6
        result.update(glass_to_host_ms={"p50":float(np.median(delay)),"max":float(max(delay))},
                      external_timing_reference=review)
    return result

def stationary(a,run,snapshot):
    if a.test=="T02":
        frames = []
        for f in frame_source(a):
            run.row(frame=f)
            frames.append(f.image)
        fixture = a.source=="dry-run"
        dimensions = a.inner_corners or ((7,6) if fixture else None)
        square = a.square_mm if a.square_mm is not None else (20 if fixture else None)
        require(dimensions is not None and square is not None,"BOARD_MEASUREMENTS_REQUIRED")
        result = intrinsics(frames,*dimensions,square)
        point_path = a.mount_points or (ASSETS/"mount_points.json" if fixture else None)
        if point_path:
            result["mount"] = mounting(result,read(point_path))
            CalibratedPlane.load(result)
        result["source"] = "synthetic" if fixture else "operator_supplied_review_required"
        save(run.path/"camera_calibration.json",result)
        return {"views":len(result["accepted_indices"]),"rms_px":result["rms_px"],
                "mount_rms_px":result.get("mount",{}).get("rms_px")}
    if a.test=="T03":
        frames = []
        for f in frame_source(a):
            run.row(frame=f,host_read_ms=(f.received_ns-f.capture_ns)/1e6)
            frames.append(f)
        return timing(frames,a)
    raw_only = a.test=="T06" and a.source!="dry-run" and not a.calibration
    frozen_vision,_,ground,parking = configured_inputs(a,snapshot) if not raw_only else (None,)*4
    label_path = a.labels or (ASSETS/"labels.json" if a.source=="dry-run" else None)
    labels = read(label_path) if label_path else {}
    results = []
    for f in frame_source(a):
        if a.test=="T06" and a.source=="dry-run" and f.original_name not in labels:
            continue
        phase = getattr(snapshot,"camera_plane",None)
        rgb = phase.rectify(f.image) if phase else f.image
        estimate = None
        if a.test=="T05":
            query,papers = frozen_vision.inspect(Image.fromarray(rgb),a.target)
            estimate = {"query":query,"papers":papers}
        if a.test in ("T04","T06") and not raw_only:
            estimate = ground.observe(rgb,transverse=False)
            estimate.update(transverse_bands=transverse_bands(rgb,ground))
            if f.original_name.startswith(("HM_parking", "GS_parking")):
                estimate["parking"] = asdict(parking.inspect(Image.fromarray(rgb),f.original_name[:2]))
        reference = ground_label(labels.get(f.original_name))
        run.row(frame=f,v10_estimate=estimate,independent_geometry_label=reference,
                control_command=None,encoder=None,receipt=None)
        results.append((f.original_name,estimate,reference))
    if not results:
        raise ValueError("没有可记录的图像")
    recognized = sum(e is not None and e.get("query",{}).get("direction","UNKNOWN")!="UNKNOWN" for _,e,_ in results)
    corridors = sum(bool(e and e.get("corridor")) for _,e,_ in results)
    if a.source=="dry-run":
        if a.test=="T05" and a.input is None:
            expected = {"HM":"LEFT","GS":"RIGHT"}[a.target]
            if not any(name=="sign_station.png" and e["query"]["direction"]==expected for name,e,_ in results):
                raise ValueError("单 T 地图标牌方向识别失败")
        if a.test in ("T04","T06") and not corridors:
            raise ValueError("基础地图夹具无车道")
    return {"frames":len(results),"direction_hits":recognized,"corridors":corridors,
            "labeled_frames":sum(label is not None for _,_,label in results),
            "raw_only":raw_only}

def mock_motion(a,run,snapshot,kin):
    mock = MockMotor(kin)
    tracking = a.test in ("T09","T10")
    if tracking:
        _,_,ground,_ = inputs(snapshot)
        names = ("nominal",) if a.test=="T09" else ("left_offset","right_offset","left_yaw","right_yaw")
        footage = {Path(f.original_name).stem:f for f in images_in(ASSETS/"map_views")}
        phases = [footage[name] for name in names]
        corrections = {}
    else:
        plan = bench_plan()
        phases = [None]*len(plan)
    t0 = perf_counter_ns()
    try:
        for index,f in enumerate(phases):
            road = ground.observe(f.image,transverse=False) if tracking else None
            if tracking:
                corridor = road["corridor"] or fit_registration_tapes(f.image,ground,.29)
                if not corridor or road["corridor_conflict"]:
                    raise ValueError(f"R1 lane fixture missing support: {f.original_name}")
                road["diagnostic_selected_corridor"] = corridor
                proposed = Navigator.local_command(None,.035,corridor,0.,0.,.008)
                corrections[Path(f.original_name).stem] = {"vy":proposed.v_y,"yaw_rate":proposed.yaw_rate,
                                                          "estimated_body_road_relative":road_relative_pose(corridor)}
            else:
                proposed = plan[index]
            tick=t0+index*20_000_000
            req,ack,encoder = mock.tick(proposed,tick,tick)
            run.row(frame=f,v10_estimate=road,encoder=encoder,command_proposed=proposed,request=req,receipt=ack)
        if tracking:
            tick=t0+len(phases)*20_000_000
            req,ack,encoder=mock.tick(ZERO,tick,tick)
            run.row(encoder=encoder,command_proposed=ZERO,request=req,receipt=ack)
        else:
            corrections = None
        if any(mock.wheel.speed):
            raise ValueError("模拟制停未归零")
        if a.test=="T10":
            if not (corrections["left_offset"]["vy"]<0<corrections["right_offset"]["vy"]
                    and corrections["left_yaw"]["yaw_rate"]<0<corrections["right_yaw"]["yaw_rate"]):
                raise ValueError(f"纠偏符号不一致 {corrections}")
        return {"mock_ticks":mock.sequence,"rest_ms":20*sum(c==ZERO for c in plan) if a.test=="T08" else None,
                "corrections":corrections,"result_scope":"static_fixture_and_virtual_receipts"}
    finally:
        mock.emergency_stop("TEST_FINISHED")

def run_test(a,run):
    if a.source=="real-motor":
        real_motor()
    if a.source=="camera":
        require(a.test in TESTS[:6],"PHYSICAL_MOTION_NOT_AUTHORIZED")
    if a.source=="replay":
        require(a.test in TESTS[1:6]+TESTS[10:] and a.input is not None,"REPLAY_INPUT_REQUIRED")
    if a.partition!="engineering":
        require(a.test=="T06" and a.source!="dry-run" and a.group and a.labels,"SPLIT_REQUIRES_GROUP_AND_INDEPENDENT_LABELS")
        require(not any(p.resolve().is_relative_to(ASSETS) for p in (a.input,a.labels) if p),
                "BUNDLED_FIXTURE_ENGINEERING_ONLY")
        labels = read(a.labels)
        require(bool(labels) and all(row.get("source")=="physical_independent_measurement" for row in labels.values()),
                "PHYSICAL_INDEPENDENT_LABEL_PROVENANCE_REQUIRED")
    if a.test=="T01":
        camera = None
        if a.source=="camera":
            frames=frame_source(a)
            try:
                f=next(frames)
                camera=list(f.image.shape)
                run.row(frame=f)
            finally:
                frames.close()
        return {"python":platform.python_version(),"platform":platform.platform(),
                "opencv":cv2.__version__,"camera_shape":camera,"real_motor":"BLOCKED"}
    _,snapshot,kin=frozen()
    if a.test in DEFAULT_INPUT:
        return stationary(a,run,snapshot)
    if a.test=="T07":
        data = read(a.wheel_data or ASSETS/"wheels_fit.json")
        fit = calibrate(data)
        save(run.path/"wheel_calibration.json",fit)
        run.row(calibration=fit)
        return {"fit":fit}
    if a.test in ("T08","T09","T10"):
        return mock_motion(a,run,snapshot,kin)
    path=a.input or ASSETS/("t_cross_hm_plus_mask.zip" if a.target=="HM" else "cross_t_gs.zip")
    return playback(run,path,stop_after_turn=a.test=="T11")

def main():
    a=options()
    cfg={"frozen":read(FROZEN)}
    for name in ("calibration","plane_heights","labels","mount_points","wheel_data","glass_trigger"):
        path = getattr(a,name)
        if path:
            cfg[name]=read(path)
    run=Run(a.output,a.test,a.source,target=a.target,group=a.group,partition=a.partition,
            calibration_inputs=cfg,rig={"camera_index":a.camera_index,"camera_backend":a.camera_backend},
            data_origin={"dry-run":"bundled_fixture","camera":"capture","replay":"operator_supplied",
                         "real-motor":"blocked"}[a.source])
    exit_code=0
    try:
        details = run_test(a,run)
        if not details.get("matched",True):
            status,exit_code="FAIL",1
        elif a.test=="T12" and details.get("final_state")=="SAFE_STOP":
            status="ARCHIVED_SAFE_STOP_MATCHED"
        else:
            status={"dry-run":"SOFTWARE_PASS","replay":"REPLAY_COMPLETE","camera":"CAPTURE_COMPLETE"}[a.source]
        run.finish(status,**details)
    except Blocked as error:
        status,exit_code="BLOCKED",2
        run.finish(status,failure_reason=str(error))
    except KeyboardInterrupt:
        status,exit_code="INTERRUPTED",130
        run.finish(status,failure_reason="KEYBOARD_INTERRUPT")
    except Exception as error:
        status,exit_code="FAIL",1
        run.finish(status,failure_reason=f"{type(error).__name__}: {error}",traceback=traceback.format_exc())
    print(json.dumps({"status":status,"run":str(run.path.resolve())},ensure_ascii=True))
    return exit_code

if __name__=="__main__":
    raise SystemExit(main())

