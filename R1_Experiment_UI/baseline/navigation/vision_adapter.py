"""Translate source-stamped native RGB into the unchanged T direction events."""

from dataclasses import dataclass

from hashlib import sha256

from importlib.util import module_from_spec, spec_from_file_location

from io import BytesIO

import json

from math import isfinite

from pathlib import Path

import sys

import numpy as np

from PIL import Image

from shapely import Polygon

from .state_machine import DirectionEvent, Phase, Settings

SIZE = (320,240)

TARGETS = ('HM','GS')

DIRECTIONS = ('LEFT','RIGHT')

TRACK_IOU = .50

def checked_bytes(path, expected):
    content = path.read_bytes()
    if sha256(content).hexdigest()!=expected:
        raise ValueError(f'frozen SHA mismatch: {path}')
    return content

def read_png(content):
    with Image.open(BytesIO(content),formats=['PNG']) as image:
        if image.mode!='RGB':
            raise ValueError('RGB PNG required')
        return image.copy()

@dataclass(frozen=True)
class CaptureStamp:
    """Assigned by one capture producer, retained unchanged when a frame is redelivered."""
    stream_id: str
    capture_id: str
    sequence: int
    captured_ms: int

@dataclass(frozen=True)
class Frame:
    stamp: CaptureStamp
    rgb: Image.Image | np.ndarray

@dataclass(frozen=True)
class AdaptedObservation:
    stamp: CaptureStamp
    event: DirectionEvent | None
    reason: str | None
    query: dict | None = None
    papers: tuple = ()
    rgb_sha256: str | None = None
    link_iou: float | None = None

def native_rgb(rgb):
    if isinstance(rgb,np.ndarray) and rgb.dtype==np.uint8 and rgb.shape==(240,320,3):
        return Image.fromarray(rgb)
    if isinstance(rgb,Image.Image) and rgb.mode=='RGB' and rgb.size==SIZE:
        return rgb.copy()
    raise ValueError('expected native 320x240 RGB uint8')

def visible_shape(points):
    if (not isinstance(points,(list,tuple)) or len(points)<3 or any(
            len(pair)!=2 or any(not isfinite(x) for x in pair) for pair in points)):
        return None
    shape = Polygon(points)
    return shape if shape.is_valid and shape.area>0 else None

def iou(a,b):
    overlap = a.intersection(b).area
    return overlap/(a.area+b.area-overlap)

def same_paper(query,papers,target,min_coverage):
    ident = query.get('paper_id')
    matching = [p for p in papers if p.get('paper_id')==ident]
    if (not isinstance(ident,str) or not ident or len(matching)!=1 or query.get('target')!=target
            or query.get('normalized_target')!=target or query.get('reason') is not None):
        return False
    paper = matching[0]
    return (paper.get('paired') is True and paper.get('reason') is None and all(
        (part := paper.get(key,{})).get('paper_id')==ident and part.get('value')==value
        and part.get('reason') is None and part.get('critical_visible') is True
        and isinstance(part.get('critical_paper_coverage'),(int,float))
        and min_coverage<=part['critical_paper_coverage']<=1
        and visible_shape(part.get('evidence_polygon')) is not None
        for key,value in (('name',target),('arrow',query['direction']))))

class VisionDirections:
    """One immutable query target and acquisition stream for one approach."""
    def __init__(self, perception, target, stream_id, settings: Settings):
        if target not in TARGETS or not isinstance(stream_id,str) or not stream_id.strip():
            raise ValueError('one target HM/GS and one acquisition stream are required')
        self.perception, self.target, self.stream_id, self.settings = perception,target,stream_id,settings
        self._seen = set()
        self._last_stamp = None
        self._prior_papers = {}
        self._prior_paper_id = self._prior_track = None
        self._track_count = 0

    def _track(self, ident, shapes, consecutive):
        if consecutive and self._prior_track is not None:
            current = shapes[ident]
            overlaps = {k:iou(p,current) for k,p in self._prior_papers.items()}
            matches = [k for k,value in overlaps.items() if value>=TRACK_IOU]
            if len(matches)>1:
                return None,None
            if matches:
                previous, = matches
                reverse = [k for k,p in shapes.items() if iou(self._prior_papers[previous],p)>=TRACK_IOU]
                if reverse!=[ident]:
                    return None,None
                if previous==self._prior_paper_id:
                    return self._prior_track,overlaps[previous]
        self._track_count+=1
        return f'paper-track-{self._track_count}',None

    def observe(self, frame: Frame, now_ms, opened_ms):
        stamp = frame.stamp
        skip = lambda reason: AdaptedObservation(stamp,None,reason)
        if type(now_ms) is not int or type(opened_ms) is not int or not 0<=opened_ms<=now_ms:
            return skip('OBSERVATION_WINDOW_CLOSED')
        if stamp.stream_id!=self.stream_id or not isinstance(stamp.capture_id,str) or not stamp.capture_id.strip():
            return skip('WRONG_CAPTURE_STREAM_OR_ID')
        if stamp.capture_id in self._seen:
            return skip('DUPLICATE_CAPTURE')
        self._seen.add(stamp.capture_id)
        if (type(stamp.sequence) is not int or stamp.sequence<0 or type(stamp.captured_ms) is not int
                or not 0<=stamp.captured_ms<=now_ms):
            return skip('INVALID_CAPTURE_CLOCK')
        if stamp.captured_ms<opened_ms or now_ms-stamp.captured_ms>self.settings.max_age_ms:
            return skip('STALE_CAPTURE')
        prev = self._last_stamp
        if prev and (stamp.sequence<=prev.sequence or stamp.captured_ms<=prev.captured_ms):
            return skip('OUT_OF_ORDER_CAPTURE')
        self._last_stamp = stamp
        consecutive = bool(prev and stamp.sequence==prev.sequence+1
                           and 0<stamp.captured_ms-prev.captured_ms<=self.settings.max_gap_ms)
        query, papers, fingerprint, link, shapes = None,(),None,None,{}
        ident, track, direction = None,None,'UNKNOWN'
        try:
            try:
                image = native_rgb(frame.rgb)
            except ValueError:
                reason = 'INVALID_NATIVE_RGB'
            else:
                fingerprint = sha256(image.tobytes()).hexdigest()
                query,papers = self.perception.inspect(image,self.target)
                observed = query['direction']
                if observed=='UNKNOWN':
                    reason = query['reason'] or 'INSUFFICIENT_PAPER_EVIDENCE'
                elif observed not in DIRECTIONS:
                    reason = f'UNSUPPORTED_T_DIRECTION:{observed}'
                elif not same_paper(query,papers,self.target,self.perception.min_paper_coverage):
                    reason = 'INSUFFICIENT_PAPER_EVIDENCE'
                else:
                    ident = query['paper_id']
                    for paper in papers:
                        shape = visible_shape(paper.get('visible_polygon'))
                        if shape is not None:
                            shapes[paper['paper_id']] = shape
                    if ident not in shapes:
                        reason = 'INVALID_PAPER_GEOMETRY'
                    else:
                        track,link = self._track(ident,shapes,consecutive)
                        reason = None if track else 'AMBIGUOUS_PAPER_TRACK'
                        if track:
                            direction = observed
        except Exception as exc:
            # A failed vision call consumes this exposure and breaks the confirmation streak.
            reason = f'PERCEPTION_ERROR:{type(exc).__name__}'
        self._prior_papers,self._prior_paper_id,self._prior_track = shapes,ident,track
        event = DirectionEvent(stamp.sequence,stamp.captured_ms,self.target,direction,track)
        return AdaptedObservation(stamp,event,reason,query,papers,fingerprint,link)

def step_with_vision(controller, vision, feedback, frames=()):
    """Feed already delivered frames to one existing, non-driving controller step."""
    nav = controller.nav
    if nav.target!=vision.target or nav.settings!=vision.settings:
        raise ValueError('visual target and timing must match the controller')
    observed = ()
    if nav.phase==Phase.OBSERVE:
        observed = tuple(vision.observe(frame,feedback.time_ms,nav.entered_ms) for frame in frames)
    return controller.step(feedback,tuple(o.event for o in observed if o.event is not None)),observed

from .resources import FrozenVision
