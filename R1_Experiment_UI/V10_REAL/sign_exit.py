"""Observe a known T's two ground papers leaving the bottom of the same stream.

No arrow recognition, transport, metric localization or motion permission lives here.
The paper mask is reused from low_angle_signs; missing detection alone is not arrival.
"""
from math import isfinite

import cv2
import numpy as np

from V10_REAL.low_angle_signs import bright_paper


def observe_papers(rgb):
    height, width = rgb.shape[:2]
    top = int(.44 * height)
    mask = cv2.morphologyEx(bright_paper(rgb[top:]), cv2.MORPH_CLOSE,
                            np.ones((3, 3), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    boxes = []
    for x, y, w, h, area in stats[1:].tolist():
        if area >= 40 and 16 <= w <= .65*width and 3 <= h <= .55*height and y > 0:
            boxes.append([x, top+y, x+w-1, top+y+h-1])
    pairs = []
    for left in boxes:
        for right in boxes:
            lw, rw = left[2]-left[0]+1, right[2]-right[0]+1
            if (left[2] < width/2 < right[0] and .45 <= lw/rw <= 2.2
                    and abs(left[3]-right[3]) <= 12 and abs(left[1]-right[1]) <= 16):
                pairs.append((min(lw, rw), [left, right]))
    pair = max(pairs, default=(0, None), key=lambda item: item[0])[1]
    return {'boxes': pair, 'remaining_candidates': boxes,
            'image_height_px': height, 'image_width_px': width,
            'bottom_clipped': bool(pair and all(box[3] == height-1 for box in pair))}


class SignExitHistory:
    def __init__(self, config):
        self.config = config
        self.stream = self.stamp = self.frame_id = None
        self._reset('NOT_OBSERVED')

    def _reset(self, reason):
        self.first = self.last = None
        self.observed = self.progress_frames = self.missing = 0
        self.near_exit = False
        self.reason = reason

    def update(self, meta, observation, junction_history, crossing, action):
        stamp, frame = meta['received_ns'], meta.get('frame_id')
        stream = (meta.get('source'), meta.get('stream'))
        if self.stream is not None and stream != self.stream:
            self._reset('STREAM_CHANGED')
            self.stamp = self.frame_id = None
        self.stream = stream
        if (self.stamp is not None and stamp <= self.stamp or
                frame is not None and self.frame_id is not None and frame == self.frame_id):
            return self._result(False, False, False, 'REPEATED_FRAME')
        if self.stamp is not None and stamp-self.stamp > self.config.frame_max_ns:
            self._reset('FRAME_GAP')
        self.stamp, self.frame_id = stamp, frame
        known = bool(junction_history.get('history_confirmed') and
                     action in junction_history.get('confirmed_exits', ()) and
                     not junction_history.get('diagnostic_only'))
        if not known:
            self._reset('T_STRUCTURE_HISTORY_REQUIRED')
            return self._result(False, False, False, self.reason)
        threshold = self.config.junction_min_open_fraction
        target_open = crossing.get(action+'_open_fraction', 0.) >= threshold
        open_now = bool(target_open and crossing.get('open_fraction', 0.) >= threshold
                        and not crossing.get('inlet_visible', True)
                        and not crossing.get('pair_visible', True))
        pair = observation.get('boxes')
        if pair:
            if (len(pair) != 2 or any(len(b) != 4 or any(type(v) not in (int, float) or
                    not isfinite(v) for v in b) for b in pair)):
                self._reset('INVALID_PAPER_MEASUREMENT')
                return self._result(False, False, False, self.reason)
            if self.last:
                deltas = [b[1]-a[1] for a, b in zip(self.last, pair)]
                shifts = [abs((b[0]+b[2]-a[0]-a[2])/2) for a, b in zip(self.last, pair)]
                if (any(d < -3 or d > self.config.sign_exit_max_step_px for d in deltas)
                        or max(shifts) > self.config.sign_exit_max_step_px):
                    self._reset('PAPER_ASSOCIATION_LOST')
                elif min(deltas) > 0:
                    self.progress_frames += 1
            if self.first is None:
                self.first = [list(b) for b in pair]
            self.last = [list(b) for b in pair]
            self.observed += 1
            self.missing = 0
            moved = min(b[1]-a[1] for a, b in zip(self.first, pair))
            progress = (self.observed >= 3 and self.progress_frames >= 2 and
                        moved >= self.config.sign_exit_min_progress_px)
            near = min(b[1] for b in pair) >= self.config.sign_exit_top_fraction*observation['image_height_px']
            self.near_exit = bool(progress and near and observation.get('bottom_clipped'))
            return self._result(True, False, target_open, 'PAPERS_NEAR_BOTTOM' if self.near_exit else 'TRACKING_PAPERS')
        if not self.near_exit:
            self._reset('PAPERS_LOST_BEFORE_OBSERVED_BOTTOM_EXIT')
            return self._result(False, False, False, self.reason)
        if observation.get('remaining_candidates'):
            # Losing the pair is not the same as both signs leaving. A last
            # fragment or an ambiguous bright component cannot count as absence.
            self.missing = 0
            return self._result(True, False, target_open, 'PAPER_STILL_VISIBLE_OR_AMBIGUOUS')
        if not open_now:
            self._reset('CURRENT_TARGET_OPENING_REQUIRED')
            return self._result(False, False, False, self.reason)
        self.missing += 1
        ready = self.missing >= self.config.sign_exit_confirm_frames
        return self._result(True, ready, target_open,
                            'OBSERVED_PAPER_EXIT_CONFIRMED' if ready else 'PAPER_EXIT_PENDING')

    def _result(self, supported, ready, target_open, reason):
        self.reason = reason
        return {'approach_supported': supported, 'ready_to_turn': ready,
                'selected_exit_supported': bool(supported and target_open),
                'confirmation_frames': self.missing, 'observed_frames': self.observed,
                'progress_frames': self.progress_frames, 'near_exit_seen': self.near_exit,
                'last_boxes': self.last, 'reason': reason,
                'position_source': 'observed_ground_paper_exit'}
