"""Shared image-plane tracking and bounded traversal of the configured junction."""

from collections import deque
from dataclasses import dataclass, replace
from math import isfinite
from statistics import median

from lab_common import ROOT, read_json
from V10_REAL.image_feedback import ROWS, non_straight
from V10_REAL.junction_visual import inlet_scene_match, visual_motion
from V10_REAL.junction_history import JunctionHistory
from V10_REAL.sign_exit import SignExitHistory
from V10_REAL.turn_edge import TurnEdgeGuide
from V10_REAL.approach_handoff import ApproachHandoff


APPROACH_PROGRESS_WINDOW_NS = 4_000_000_000
APPROACH_PROGRESS_ROWS = 2
OPPOSITE_ROW_MATCH_PX = 4
APPROACH_PAPER_PROGRESS_PX = 6
TURN_REFERENCE_MIN_FRAMES = 2


@dataclass(frozen=True)
class JunctionRoute:
    layout: str
    entry: str
    action: str

    def __post_init__(self):
        if self.layout not in ('REAL_MAP_V1', 'CROSS_FIXTURE') or self.entry not in self.exits:
            raise ValueError('路口布局或进入方向无效')
        if self.action not in ('left', 'right', 'straight') or self.outlet not in self.exits:
            raise ValueError('本路口从该方向进入时没有所选出口')

    @property
    def exits(self):
        return ('north', 'south', 'west') if self.layout == 'REAL_MAP_V1' else ('north', 'east', 'south', 'west')

    @property
    def outlet(self):
        points = ('north', 'east', 'south', 'west')
        relative = {'left': -1, 'right': 1, 'straight': 0}
        return points[(points.index(self.entry) + 2 + relative[self.action]) % 4]

    @property
    def is_west_t(self):
        return self.layout == 'REAL_MAP_V1' and self.entry == 'west'


@dataclass(frozen=True)
class RoadConfig:
    target_row_px: int
    reference_x_px: float
    deadband_px: float
    forward_m_s: float
    max_yaw_rad_s: float
    gain_rad_s_per_px: float
    frame_max_ms: int
    first_frame_ms: int
    dispatch_ms: int
    lease_ms: int
    junction_detect_from_row_px: int
    junction_approach_row_px: int
    junction_enter_row_px: int
    junction_enter_frames: int
    approach_m_s: float
    approach_timeout_s: float
    turn_forward_m_s: float
    turn_yaw_rad_s: float
    turn_search_after_s: float
    turn_timeout_s: float
    straight_search_after_s: float
    straight_timeout_s: float
    reacquire_center_max_px: float
    reacquire_frames: int
    reacquire_timeout_s: float
    red_stop_row_px: int
    route: JunctionRoute | None = None
    exit_follow_s: float | None = None
    stop_at_turn_position: bool = False
    approach_cruise_m_s: float | None = None
    junction_min_open_fraction: float = .80
    junction_min_arm_span_px: int = 18
    junction_min_boundary_gap_px: int = 12
    junction_min_pair_rows: int = 12
    junction_min_tape_support: float = .70
    junction_min_tape_contrast: int = 12
    junction_corner_near_fraction: float = .70
    junction_motion_min_matches: int = 6
    junction_motion_min_dx_px: float = 1.5
    junction_motion_coherence: float = .70
    turn_visual_motion_frames: int = 2
    turn_visual_min_shift_px: float = 12.
    reacquire_max_center_step_px: float = 24.
    reacquire_max_width_ratio: float = 1.35
    junction_exit_memory_s: float = 1.
    junction_open_gray_threshold: int = 80
    reacquire_inlet_match_fraction: float = .45
    reacquire_inlet_max_shift_px: float = 18.
    junction_history_max_step_px: float = 24.
    junction_history_reverse_tolerance_px: float = 3.
    junction_boundary_exit_fraction: float = .82
    junction_history_confirm_frames: int = 2
    junction_history_progress_frames: int = 2
    junction_boundary_min_span_fraction: float = .75
    junction_boundary_min_contrast: float = 8.
    junction_boundary_shoulder_px: int = 20
    junction_boundary_max_shoulder_difference: float = 30.
    junction_visible_checkpoint: dict | None = None
    turn_position_mode: str = 'boundary_history'
    sign_exit_top_fraction: float = .85
    sign_exit_min_progress_px: float = 12.
    sign_exit_max_step_px: float = 35.
    sign_exit_confirm_frames: int = 2
    pause_scene_min_matches: int = 12
    pause_scene_min_fraction: float = .30
    pause_scene_max_shift_px: float = 8.
    approach_max_yaw_rad_s: float = .025
    turn_edge_guidance: bool = False
    normal_yaw_cap_rad_s: float = .13
    turn_gain_rad_s_per_px: float | None = None

    def __post_init__(self):
        if self.turn_gain_rad_s_per_px is not None and (
                type(self.turn_gain_rad_s_per_px) not in (int, float) or not isfinite(self.turn_gain_rad_s_per_px) or
                not 0 < self.turn_gain_rad_s_per_px <= .15):
            raise ValueError('TURN单边比例增益超出有效范围')
        if type(self.turn_edge_guidance) is not bool:
            raise ValueError('TURN单边引导开关须为布尔值')
        if self.turn_edge_guidance and not (self.route and self.route.is_west_t):
            raise ValueError('TURN单边引导仅用于真实T口西入口')
        if self.turn_position_mode not in ('boundary_history', 'sign_exit'):
            raise ValueError('未知转向位置判据')
        if self.turn_position_mode == 'sign_exit' and not (self.route and self.route.is_west_t):
            raise ValueError('指示牌退出判据仅用于真实T口西入口')
        for name, low, high in (('sign_exit_top_fraction', .7, .98),
                                ('sign_exit_min_progress_px', 4., 80.),
                                ('sign_exit_max_step_px', 4., 60.)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or not low <= value <= high:
                raise ValueError(f'指示牌退出配置 {name} 无效')
        if type(self.sign_exit_confirm_frames) is not int or not 2 <= self.sign_exit_confirm_frames <= 5:
            raise ValueError('指示牌退出需连续2至5张新图确认')
        for value, upper, name in (
            (self.reference_x_px, 319, 'reference_x_px'),
            (self.deadband_px, 40, 'deadband_px'),
            (self.forward_m_s, .03, 'forward_m_s'),
            (self.max_yaw_rad_s, .15, 'max_yaw_rad_s'),
            (self.normal_yaw_cap_rad_s, .15, 'normal_yaw_cap_rad_s'),
            (self.gain_rad_s_per_px, .15, 'gain_rad_s_per_px'),
            (self.approach_m_s, .03, 'approach_m_s'),
            (self.approach_timeout_s, 30, 'approach_timeout_s'),
            (self.turn_forward_m_s, .06, 'turn_forward_m_s'),
            (self.turn_yaw_rad_s, .26, 'turn_yaw_rad_s'),
            (self.turn_search_after_s, 25, 'turn_search_after_s'),
            (self.turn_timeout_s, 25, 'turn_timeout_s'),
            (self.straight_search_after_s, 8, 'straight_search_after_s'),
            (self.straight_timeout_s, 8, 'straight_timeout_s'),
            (self.reacquire_center_max_px, 80, 'reacquire_center_max_px'),
            (self.reacquire_timeout_s, 6, 'reacquire_timeout_s'),
            (self.junction_min_open_fraction, 1, 'junction_min_open_fraction'),
            (self.junction_min_tape_support, 1, 'junction_min_tape_support'),
            (self.junction_corner_near_fraction, 1, 'junction_corner_near_fraction'),
            (self.junction_motion_min_dx_px, 80, 'junction_motion_min_dx_px'),
            (self.junction_motion_coherence, 1, 'junction_motion_coherence'),
            (self.turn_visual_min_shift_px, 160, 'turn_visual_min_shift_px'),
            (self.reacquire_max_center_step_px, 80, 'reacquire_max_center_step_px'),
            (self.reacquire_max_width_ratio, 2, 'reacquire_max_width_ratio'),
            (self.junction_exit_memory_s, 2, 'junction_exit_memory_s'),
            (self.pause_scene_min_fraction, 1, 'pause_scene_min_fraction'),
            (self.pause_scene_max_shift_px, 18, 'pause_scene_max_shift_px'),
            (self.approach_max_yaw_rad_s, .15, 'approach_max_yaw_rad_s'),
            (self.reacquire_inlet_match_fraction, 1, 'reacquire_inlet_match_fraction'),
            (self.reacquire_inlet_max_shift_px, 80, 'reacquire_inlet_max_shift_px'),
            (self.junction_history_max_step_px, 60, 'junction_history_max_step_px'),
            (self.junction_history_reverse_tolerance_px, 10, 'junction_history_reverse_tolerance_px'),
            (self.junction_boundary_exit_fraction, 1, 'junction_boundary_exit_fraction'),
            (self.junction_boundary_min_span_fraction, 1, 'junction_boundary_min_span_fraction'),
            (self.junction_boundary_min_contrast, 100, 'junction_boundary_min_contrast'),
            (self.junction_boundary_max_shoulder_difference, 100, 'junction_boundary_max_shoulder_difference'),
        ):
            if type(value) not in (int, float) or not isfinite(value) or not 0 < value <= upper:
                raise ValueError(f'道路跟随配置 {name} 超出有效范围')
        for value, low, high, name in (
            (self.frame_max_ms, 1, 300, 'frame_max_ms'),
            (self.first_frame_ms, 1, 1000, 'first_frame_ms'),
            (self.dispatch_ms, 1, 100, 'dispatch_ms'),
            (self.lease_ms, 40, 240, 'lease_ms'),
            (self.junction_detect_from_row_px, 60, 195, 'junction_detect_from_row_px'),
            (self.junction_approach_row_px, 60, 195, 'junction_approach_row_px'),
            (self.junction_enter_row_px, 60, 195, 'junction_enter_row_px'),
            (self.junction_enter_frames, 2, 10, 'junction_enter_frames'),
            (self.reacquire_frames, 2, 10, 'reacquire_frames'),
            (self.red_stop_row_px, 96, 239, 'red_stop_row_px'),
            (self.junction_min_arm_span_px, 8, 100, 'junction_min_arm_span_px'),
            (self.junction_min_boundary_gap_px, 4, 100, 'junction_min_boundary_gap_px'),
            (self.junction_min_pair_rows, 7, 100, 'junction_min_pair_rows'),
            (self.junction_min_tape_contrast, 1, 100, 'junction_min_tape_contrast'),
            (self.junction_motion_min_matches, 4, 100, 'junction_motion_min_matches'),
            (self.pause_scene_min_matches, 12, 100, 'pause_scene_min_matches'),
            (self.turn_visual_motion_frames, 2, 10, 'turn_visual_motion_frames'),
            (self.junction_open_gray_threshold, 40, 160, 'junction_open_gray_threshold'),
            (self.junction_history_confirm_frames, 2, 5, 'junction_history_confirm_frames'),
            (self.junction_history_progress_frames, 2, 5, 'junction_history_progress_frames'),
            (self.junction_boundary_shoulder_px, 5, 35, 'junction_boundary_shoulder_px'),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'道路跟随配置 {name} 超出有效范围')
        if type(self.target_row_px) is not int or self.target_row_px not in ROWS:
            raise ValueError('道路跟随采样行必须为 120、124 或 128')
        if self.reacquire_max_width_ratio < 1:
            raise ValueError('重获相邻帧宽度比例不能小于 1')
        checkpoint = self.junction_visible_checkpoint
        if checkpoint is not None:
            if not isinstance(checkpoint, dict) or not checkpoint.get('reference_id'):
                raise ValueError('可见远边现场候选点需要来源标识')
            hashes = checkpoint.get('source_hashes') or ()
            hashes = hashes.values() if isinstance(hashes, dict) else hashes
            if not hashes or any(not isinstance(value, str) or len(value) != 64 or
                                 any(char not in '0123456789abcdefABCDEF' for char in value) for value in hashes):
                raise ValueError('可见远边现场候选点需要原始证据SHA-256')
            for name in ('row_min_px', 'row_max_px', 'min_span_px', 'slope_min', 'slope_max'):
                if type(checkpoint.get(name)) not in (int, float) or not isfinite(checkpoint[name]):
                    raise ValueError('可见远边现场候选点几何参数无效')
            if not (0 <= checkpoint['row_min_px'] <= checkpoint['row_max_px'] < 240 and
                    0 < checkpoint['min_span_px'] <= 320 and checkpoint['slope_min'] <= checkpoint['slope_max']):
                raise ValueError('可见远边现场候选点几何范围无效')
            if any(type(checkpoint.get('verified_'+side)) is not bool for side in ('left', 'right')):
                raise ValueError('可见远边现场候选点需要逐方向现场核验标志')
        if not self.junction_detect_from_row_px <= self.junction_approach_row_px < self.junction_enter_row_px:
            raise ValueError('上方横带检测、接近及进入路口的行阈值应依次增加')
        if not (self.turn_search_after_s < self.turn_timeout_s and self.straight_search_after_s < self.straight_timeout_s):
            raise ValueError('重获开始时间必须早于衔接上限')
        if self.exit_follow_s is not None and (
                not self.route or type(self.exit_follow_s) not in (int, float) or
                not isfinite(self.exit_follow_s) or not 0 < self.exit_follow_s <= 30):
            raise ValueError('出口跟随时限需要有效路口配置及 0 至 30 秒之间的正数')
        if type(self.stop_at_turn_position) is not bool or (
                self.stop_at_turn_position and not (self.route and self.route.is_west_t)):
            raise ValueError('候选转向位置停车仅用于 REAL MAP V1 西口')
        if self.approach_cruise_m_s is not None and (
                not (self.route and self.route.is_west_t) or type(self.approach_cruise_m_s) not in (int, float) or
                not self.approach_m_s <= self.approach_cruise_m_s <= self.forward_m_s):
            raise ValueError('西口接近巡航速度应在接近速度与直道速度之间')

    @property
    def frame_max_ns(self):
        return self.frame_max_ms * 1_000_000


DEFAULT_ROAD_CONFIG = RoadConfig(**read_json(ROOT/'configs'/'road_follow.json'))


def load_road_config(path=None):
    if path is None:
        return DEFAULT_ROAD_CONFIG
    overrides = read_json(path)
    if not isinstance(overrides, dict):
        raise ValueError('道路跟随配置必须为 JSON 对象')
    if overrides.get('route') is not None:
        overrides['route'] = JunctionRoute(**overrides['route'])
    return replace(DEFAULT_ROAD_CONFIG, **overrides)


def propose(meta, vision, now_ns, config=DEFAULT_ROAD_CONFIG):
    """Use one fresh image for ordinary tracking. The transport owns authorization."""
    result = {'state': 'DECODE_FAILED', 'target_row': config.target_row_px,
              'reference_x_px': config.reference_x_px, 'frame_id': meta.get('frame_id'),
              'source': meta.get('source'), 'target_x_px': None, 'error_px': None,
              'proposal_si': (0., 0., 0.), 'command_source': None, 'state_deadline_ns': None}
    if not 0 <= now_ns-meta['received_ns'] <= config.frame_max_ns:
        return {**result, 'state': 'STALE_FRAME'}
    if vision.get('error'):
        return result
    if config.route is None and non_straight(vision):
        return {**result, 'state': 'NON_STRAIGHT_SCENE'}
    features = vision.get('ibvs_features') or {}
    sample = min(features.get('samples', ()), key=lambda row: abs(row['row']-config.target_row_px), default=None)
    center, row = (sample['center'], sample['row']) if sample else (None, None)
    if center is None:
        # The fixed sample may fall just outside the two segments' shared rows.
        pair = vision.get('image_plane') or {}
        center, row = pair.get('center_x_px'), pair.get('row')
    if center is None or features.get('reason') == 'INCONSISTENT_TAPE':
        return {**result, 'state': 'ROAD_SUPPORT_MISSING'}

    error = config.reference_x_px-center
    yaw = max(-config.max_yaw_rad_s, min(config.max_yaw_rad_s, config.gain_rad_s_per_px*error))
    if abs(error) <= config.deadband_px:
        yaw = 0.
    return {**result, 'state': 'TRACK', 'target_x_px': center, 'error_px': error, 'sample_row_px': row,
            'proposal_si': (config.forward_m_s, 0., yaw), 'command_source': 'vision'}


class RoadFollower:
    """One trial. Only fresh decoded frames update either feedback or the bounded link."""

    def __init__(self, config):
        self.config = config
        self.state = 'TRACK'
        self.started_ns = self.deadline_ns = None
        self.near_frames = self.reacquired_frames = 0
        self.last_confirmation_frame_ns = None
        self.far_rows = deque(maxlen=3)
        self.arm_frames = deque(maxlen=5)
        self.confirmed_arms = set()
        self.last_far_frame_ns = None
        self.opposite_row = self.opposite_observed_ns = None
        self.approach_started_with_far_tape = False
        self.approach_total_deadline_ns = None
        self.approach_progress_row = self.approach_progress_candidate_row = None
        self.approach_paper_bottoms = self.approach_paper_candidate = None
        self.approach_marker_top = self.approach_marker_candidate = None
        self.tracked_inlet = False
        self.junction_complete = False
        self.stop_reason = None
        self.last_visual_capture_ns = self.last_visual_frame_id = None
        self.previous_junction_visual = None
        self.turn_motion_frames = 0
        self.turn_motion_shift_px = 0.
        self.turn_inlet_lost = False
        self.last_reacquire_pair = None
        self.exit_observations = {}
        self.near_corner_frames = 0
        self.near_corners_confirmed = False
        self.inlet_visual_anchors = deque(maxlen=3)
        self.first_inlet_visual_anchor = None
        self.junction_history = JunctionHistory(config)
        self.junction_history_result = {}
        self.sign_exit_history = SignExitHistory(config)
        self.sign_exit_result = {}
        self.sign_context_confirmed = False
        self.sign_exit_support = {side: deque(maxlen=2) for side in ('left', 'right')}
        self.sign_exit_connections = {side: deque(maxlen=2) for side in ('left', 'right')}
        self.sign_exit_stream = None
        self.turn_observation_stream = None
        self.turn_horizon_rows = deque(maxlen=15)
        self.turn_edge_clearances = deque(maxlen=15)
        self.last_turn_visual_yaw = None
        self.last_turn_command_stamp = None
        self.turn_edge_guide = TurnEdgeGuide(config)
        self.approach_handoff = ApproachHandoff(config)
        self.approach_handoff_result = {}
        self.approach_progress_family = None
        self.approach_progress_references = {}

    def resume_after_pause(self, paused_ns, stamp):
        """Explicit operator resume: keep scene history, reset temporal votes.

        Only state timers exclude the stopped interval. Original image/evidence
        timestamps are never rewritten and paused images cannot count as motion.
        """
        if self.stop_reason or self.deadline_ns is not None and self.deadline_ns <= paused_ns:
            raise ValueError('暂停前状态已超时，不能继续旧动作')
        delta = max(0, stamp-paused_ns)
        for name in ('started_ns', 'deadline_ns', 'approach_total_deadline_ns'):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value+delta)
        self.last_visual_capture_ns = self.last_visual_frame_id = None
        self.previous_junction_visual = None
        self.last_confirmation_frame_ns = stamp
        self.near_frames = self.reacquired_frames = self.turn_motion_frames = 0
        self.near_corner_frames = 0
        self.approach_progress_candidate_row = None
        self.approach_paper_candidate = self.approach_marker_candidate = None
        self.turn_motion_shift_px = 0.
        self.last_reacquire_pair = None
        self.sign_exit_history.stamp = self.sign_exit_history.frame_id = None
        self.sign_exit_history.missing = 0
        self.turn_edge_guide = TurnEdgeGuide(self.config)
        self.last_turn_visual_yaw = None
        self.last_turn_command_stamp = None
        self.junction_history.last_received_ns = self.junction_history.last_frame_id = None
        self.approach_handoff.resume_after_pause()
        self.approach_handoff_result = {}

    def _enter(self, state, stamp, seconds):
        self.state = state
        self.started_ns = stamp
        self.deadline_ns = stamp + round(seconds * 1_000_000_000)

    def _stop(self, result, reason):
        self.stop_reason = reason
        return {**result, 'state': reason, 'proposal_si': (0., 0., 0.),
                'command_source': None, 'state_deadline_ns': None}

    def _command(self, result, speeds, source):
        if self.last_visual_capture_ns != self.last_turn_command_stamp:
            self.last_turn_visual_yaw = speeds[2] if self.state == 'TURN' and source == 'turn_visual' else None
            self.last_turn_command_stamp = self.last_visual_capture_ns
        if self.state == 'APPROACH' and self.approach_total_deadline_ns is not None:
            result.update(approach_total_deadline_ns=self.approach_total_deadline_ns,
                          approach_progress_row_px=self.approach_progress_row)
        return {**result, 'state': self.state, 'proposal_si': speeds,
                'command_source': source, 'state_deadline_ns': self.deadline_ns,
                'junction_complete': self.junction_complete, 'entry_confirm_frames': self.near_frames,
                'reacquired_frames': self.reacquired_frames,
                'turn_motion_frames': self.turn_motion_frames,
                'turn_motion_shift_px': self.turn_motion_shift_px,
                'turn_inlet_lost': self.turn_inlet_lost}

    def _approach_command(self, result, far, row, tracking, yaw):
        config = self.config
        if config.route and config.route.is_west_t and config.turn_position_mode == 'sign_exit':
            requested_yaw = yaw
            if not result.get('approach_steering_valid'):
                yaw = 0.
                reason = 'UNSUPPORTED_INLET_ROWS_HOLD_HEADING'
            else:
                yaw = max(-config.approach_max_yaw_rad_s, min(config.approach_max_yaw_rad_s, yaw))
                reason = 'VALID_INLET_GENTLE_CORRECTION'
            result.update(approach_requested_yaw_rad_s=requested_yaw,
                          approach_applied_yaw_rad_s=yaw, approach_steering_reason=reason)
        speed = config.approach_m_s
        if (config.approach_cruise_m_s is not None and far and row < config.junction_approach_row_px and
                tracking and abs(result['error_px']) <= config.deadband_px and
                {'left', 'right'} <= self.confirmed_arms):
            speed = config.approach_cruise_m_s
        return self._command(result, (speed, 0., yaw), 'vision' if tracking else 'junction_marker')

    def _confirm_approach_progress(self, strong_row, stamp):
        if strong_row is None:
            self.approach_progress_candidate_row = None
            return
        if self.approach_progress_row is None:
            self.approach_progress_row = strong_row
            return
        if strong_row < self.approach_progress_row + APPROACH_PROGRESS_ROWS:
            self.approach_progress_candidate_row = None
            return
        candidate_row = self.approach_progress_candidate_row
        if candidate_row is None:
            self.approach_progress_candidate_row = strong_row
            return
        self.approach_progress_row = min(candidate_row, strong_row)
        self.approach_progress_candidate_row = None
        self.deadline_ns = min(self.approach_total_deadline_ns, stamp + APPROACH_PROGRESS_WINDOW_NS)

    def _confirm_marker_progress(self, top, stamp):
        # A clipped paper no longer has a measurable bottom. Its observed top
        # can still prove forward progress within the 4s window and configured total budget.
        if self.approach_marker_top is None:
            self.approach_marker_top = top
            return False
        if top-self.approach_marker_top < APPROACH_PAPER_PROGRESS_PX:
            self.approach_marker_candidate = None
            return False
        if self.approach_marker_candidate is None:
            self.approach_marker_candidate = top
            return False
        self.approach_marker_top = min(self.approach_marker_candidate, top)
        self.approach_marker_candidate = None
        self.deadline_ns = min(self.approach_total_deadline_ns, stamp+APPROACH_PROGRESS_WINDOW_NS)
        return True

    def _confirm_paper_progress(self, bottoms, stamp):
        if bottoms and self.approach_paper_bottoms is None:
            self.approach_paper_bottoms = bottoms
        if not bottoms or any(
                row - previous < APPROACH_PAPER_PROGRESS_PX
                for row, previous in zip(bottoms, self.approach_paper_bottoms)):
            self.approach_paper_candidate = None
            return False
        candidate = self.approach_paper_candidate
        if candidate is None or any(abs(a-b) > OPPOSITE_ROW_MATCH_PX for a, b in zip(bottoms, candidate)):
            self.approach_paper_candidate = bottoms
            return False
        self.approach_paper_bottoms = tuple(min(a, b) for a, b in zip(bottoms, candidate))
        self.approach_paper_candidate = None
        self.deadline_ns = min(self.approach_total_deadline_ns, stamp + APPROACH_PROGRESS_WINDOW_NS)
        return True

    def _sign_exit_evidence_modes(self):
        modes = {}
        for side, rows in self.sign_exit_support.items():
            if len(rows) >= 2:
                modes[side] = 'repeated_complete_exit'
                continue
            connections = self.sign_exit_connections[side]
            if not rows or len(connections) < 2:
                continue
            full = rows[-1]['outlet']
            corner = full.get('corner')
            if (not full.get('candidate') or
                    full.get('open_fraction', 0.) < self.config.junction_min_open_fraction or
                    not corner or len(corner) != 2):
                continue
            # Repeated connections must belong to the same measured inner corner.
            if all(row['outlet'].get('corner') and len(row['outlet']['corner']) == 2 and
                   max(abs(a-b) for a, b in zip(corner, row['outlet']['corner'])) <= self.config.junction_history_max_step_px
                   for row in connections):
                modes[side] = 'complete_exit_and_repeated_connection'
        return modes

    def update(self, meta, vision, stamp):
        config = self.config
        route = config.route
        result = propose(meta, vision, stamp, config)
        if route is None:
            return result
        result.update(junction_action=route.action, junction_outlet=route.outlet,
                      junction_complete=self.junction_complete)
        if self.stop_reason or result['state'] in ('STALE_FRAME', 'DECODE_FAILED'):
            return self._stop(result, self.stop_reason or result['state'])
        red_bar = (vision.get('pixel_parking') or {}).get('near_crossbar')
        if red_bar and max(point[1] for point in red_bar) >= config.red_stop_row_px:
            return self._stop(result, 'RED_BOUNDARY')
        if self.deadline_ns is not None and stamp >= self.deadline_ns:
            if (self.state == 'APPROACH' and self.approach_total_deadline_ns is not None and
                    self.deadline_ns < self.approach_total_deadline_ns):
                return self._stop(result, 'APPROACH_VISUAL_PROGRESS_TIMEOUT')
            return self._stop(result, 'EXIT_TRACK_LIMIT' if self.junction_complete else f'{self.state}_TIMEOUT')

        capture_ns = meta['received_ns']
        frame_id = meta.get('frame_id')
        frame_gap_ns = capture_ns-self.last_visual_capture_ns if self.last_visual_capture_ns is not None else 0
        new_frame = ((self.last_visual_capture_ns is None or capture_ns > self.last_visual_capture_ns) and
                     (frame_id is None or self.last_visual_frame_id is None or frame_id != self.last_visual_frame_id))
        junction_visual = vision.get('junction_visual') or {}
        position = junction_visual.get('position') or {}
        selected_exit = (junction_visual.get('exits') or {}).get(route.action) or {}
        reacquire_visual = junction_visual.get('reacquire') or {}
        previous_junction_visual = self.previous_junction_visual
        sign_mode = route.is_west_t and config.turn_position_mode == 'sign_exit'
        if new_frame:
            sign_stream = (meta.get('source'), meta.get('stream'))
            if config.turn_edge_guidance and self.turn_observation_stream != sign_stream:
                self.turn_horizon_rows.clear()
                self.turn_edge_clearances.clear()
                self.last_turn_visual_yaw = None
                self.turn_edge_guide = TurnEdgeGuide(config)
                self.turn_observation_stream = sign_stream
            if sign_mode and self.sign_exit_stream is not None and sign_stream != self.sign_exit_stream:
                self.sign_context_confirmed = False
                self.sign_exit_support = {side: deque(maxlen=2) for side in ('left', 'right')}
                self.sign_exit_connections = {side: deque(maxlen=2) for side in ('left', 'right')}
                self.confirmed_arms.clear()
                self.arm_frames.clear()
                self.far_rows.clear()
                self.turn_horizon_rows.clear()
                self.turn_edge_clearances.clear()
                self.last_turn_visual_yaw = None
                self.turn_edge_guide = TurnEdgeGuide(config)
            if sign_mode:
                self.sign_exit_stream = sign_stream
            if config.turn_edge_guidance and self.state == 'TRACK' and not self.junction_complete:
                horizon = (vision.get('turn_edges') or {}).get('horizon_row_px')
                if type(horizon) in (int, float) and isfinite(horizon):
                    self.turn_horizon_rows.append(horizon)
                    clearance = (vision.get('turn_edges') or {}).get('reference_clearance_px') or {}
                    if (all(type(clearance.get(side)) in (int, float) and isfinite(clearance[side])
                            for side in ('left', 'right')) and 0 < clearance['left'] < 320 and
                            -320 < clearance['right'] < 0):
                        self.turn_edge_clearances.append(dict(clearance))
            if frame_gap_ns > config.frame_max_ns:
                self.last_turn_visual_yaw = None
                self.near_frames = self.near_corner_frames = 0
                self.reacquired_frames = 0
                self.last_reacquire_pair = None
                self.sign_context_confirmed = False
                self.sign_exit_support = {side: deque(maxlen=2) for side in ('left', 'right')}
                self.sign_exit_connections = {side: deque(maxlen=2) for side in ('left', 'right')}
                if sign_mode:
                    self.confirmed_arms.clear()
                    self.arm_frames.clear()
                    self.far_rows.clear()
                if self.state == 'REACQUIRE':
                    return self._stop(result, 'REACQUIRE_FRAME_GAP')
            self.last_visual_capture_ns, self.last_visual_frame_id = capture_ns, frame_id
            self.previous_junction_visual = junction_visual
            if route.is_west_t and self.state in ('TRACK', 'APPROACH') and not self.junction_complete:
                self.junction_history_result = self.junction_history.update(meta, junction_visual, route.action)
                if sign_mode:
                    # Collect measurements before the global T context is ready:
                    # the near corner may leave view before the far edge confirms.
                    # Evidence is consumed only after both inlet arms and repeated
                    # opposite tape have been confirmed in this same stream.
                    if ({'left', 'right'} <= self.confirmed_arms and
                            sum(row is not None for row in self.far_rows) >= 2):
                        self.sign_context_confirmed = True
                    for side, outlet in (junction_visual.get('exits') or {}).items():
                        if side not in self.sign_exit_support or not outlet.get('connected'):
                            continue
                        observation = {'frame_id':frame_id, 'received_ns':capture_ns, 'outlet':outlet}
                        if outlet.get('near_boundary'):
                            self.sign_exit_connections[side].append(observation)
                        if outlet.get('dual_boundary'):
                            self.sign_exit_support[side].append(observation)
                    evidence_modes = self._sign_exit_evidence_modes()
                    sign_context = dict(self.junction_history_result)
                    sequential_context = self.sign_context_confirmed and (
                        not sign_context.get('history_confirmed') or
                        any(side not in sign_context.get('confirmed_exits', ()) for side in evidence_modes))
                    if sequential_context:
                        sign_context.update(history_confirmed=True, diagnostic_only=False,
                                            confirmed_exits=sorted(set(sign_context.get('confirmed_exits', ())) |
                                                                   set(evidence_modes)))
                    self.sign_exit_result = self.sign_exit_history.update(
                        meta, vision.get('turn_papers') or {}, sign_context,
                        junction_visual.get('crossing') or {}, route.action)
                    self.sign_exit_result['context_source'] = ('observed_inlet_arms_and_target_exit'
                                                              if sequential_context else 'paired_T_structure')
                    self.sign_exit_result['exit_sources'] = {side:list(rows) for side, rows in self.sign_exit_support.items()}
                    self.sign_exit_result['exit_connection_sources'] = {side:list(rows) for side, rows in self.sign_exit_connections.items()}
                    self.sign_exit_result['exit_evidence_modes'] = evidence_modes
            if self.state in ('TRACK', 'APPROACH'):
                self.near_corner_frames = self.near_corner_frames + 1 if position.get('near_corners') else 0
                if self.near_corner_frames >= config.junction_enter_frames:
                    self.near_corners_confirmed = True
                for side, candidate in (junction_visual.get('exits') or {}).items():
                    if candidate.get('candidate') and candidate.get('connected') and candidate.get('dual_boundary'):
                        self.exit_observations[side] = (capture_ns, candidate)
        recent_exit = self.exit_observations.get(route.action)
        selected_exit_confirmed = bool(recent_exit and
                                      0 <= capture_ns-recent_exit[0] <= config.junction_exit_memory_s * 1e9)
        if route.is_west_t:
            selected_exit_confirmed = bool(self.junction_history_result.get('selected_exit_supported'))
            result.update(turn_position=position, selected_exit=selected_exit,
                          exit_candidates=junction_visual.get('exits') or {}, reacquire_visual=reacquire_visual,
                          selected_exit_confirmed=selected_exit_confirmed,
                          selected_exit_observed_ns=recent_exit[0] if recent_exit else None,
                          near_corners_confirmed=self.near_corners_confirmed,
                          junction_history=self.junction_history_result)
        history_current = route.is_west_t and self.junction_history_result.get('current_structure_valid', False)
        if sign_mode:
            result['sign_exit'] = self.sign_exit_result
            selected_exit_confirmed = self.sign_exit_result.get('selected_exit_supported', False)
            result['selected_exit_confirmed'] = selected_exit_confirmed
            # The observed paper track can support approach after the inlet
            # corners vanish. It does not depend on the far band's row/type.
            history_current = history_current or (
                self.state == 'APPROACH' and self.sign_exit_result.get('approach_supported', False))

        transverse = vision.get('pixel_transverse') or {}
        row = transverse.get('row_px')
        kind = transverse.get('kind')
        if route.is_west_t and kind == 'transverse_tape_candidate' and row is not None:
            opposite = vision.get('pixel_opposite_tape') or {}
            opposite_row = opposite.get('row_px')
            anchor = opposite_row if self.state == 'TRACK' and not self.junction_complete else None
            if self.state == 'APPROACH' and self.approach_started_with_far_tape:
                anchor = self.opposite_row
            if anchor is not None and abs(row-anchor) > OPPOSITE_ROW_MATCH_PX:
                result['rejected_opposite_row_px'] = row
                # A different horizontal feature cannot advance the tracked opposite tape.
                transverse = opposite if opposite_row is not None and abs(opposite_row-anchor) <= OPPOSITE_ROW_MATCH_PX else {}
                row, kind = transverse.get('row_px'), transverse.get('kind')
        marker = row is not None and row >= config.junction_approach_row_px
        crossbar = marker and kind not in ('paired_tape_ends', 'far_opposite_tape', 'far_opposite_trace')
        far = row is not None and kind == 'far_opposite_tape'
        tracking = result['state'] == 'TRACK'
        outlet_tapes = tracking and (vision.get('image_plane') or {}).get('source') != 'short_border_pair'
        yaw = result['proposal_si'][2]
        if sign_mode:
            features = vision.get('ibvs_features') or {}
            result['approach_steering_valid'] = bool(tracking and features.get('reason') is None and
                any(sample.get('row') == config.target_row_px for sample in features.get('samples', ())) and
                (vision.get('image_plane') or {}).get('source') != 'short_border_pair')
        before_turn = self.state in ('TRACK', 'APPROACH') and not self.junction_complete
        if before_turn and new_frame and tracking and len((junction_visual.get('motion_features') or {}).get('points') or ()) >= config.junction_motion_min_matches:
            if self.first_inlet_visual_anchor is None and outlet_tapes:
                self.first_inlet_visual_anchor = junction_visual
            self.inlet_visual_anchors.append(junction_visual)
        arms = vision.get('inlet_arms') or {}
        if route.is_west_t and before_turn and new_frame:
            self.approach_handoff_result = self.approach_handoff.update(meta, vision, tracking)
        if route.is_west_t:
            result['approach_handoff'] = self.approach_handoff_result
        handoff_candidate = bool(route.is_west_t and self.approach_handoff_result.get('ready_to_approach'))
        handoff_current = bool(route.is_west_t and self.approach_handoff_result.get('maintain_approach'))
        if before_turn and new_frame:
            self.far_rows.append(row if far else None)
            if route.is_west_t:
                self.arm_frames.append(frozenset(arms))
                for side in ('left', 'right'):
                    if sum(side in sample for sample in self.arm_frames) >= 2:
                        self.confirmed_arms.add(side)
            self.last_far_frame_ns = capture_ns
        confirmed_far = before_turn and far and not outlet_tapes and sum(
            observed is not None and abs(observed-row) <= 2 for observed in self.far_rows) >= 2
        structure_confirmed = not route.is_west_t or bool(self.confirmed_arms)
        selected_arm_confirmed = not route.is_west_t or route.action in self.confirmed_arms
        result.update(crossbar_row_px=row if crossbar or confirmed_far else None, dual_tape_supported=tracking,
                      outlet_dual_tape_supported=outlet_tapes)
        if route.is_west_t:
            result.update(opposite_tape=transverse if crossbar or far or kind == 'far_opposite_trace' else None,
                          inlet_support=(vision.get('image_plane') or {}).get('source', 'paired' if tracking else None),
                          inlet_arm_candidates=sorted(arms), confirmed_inlet_arms=sorted(self.confirmed_arms),
                          selected_arm_confirmed=selected_arm_confirmed)
        if self.junction_complete:
            if not outlet_tapes or (route.is_west_t and not (
                    reacquire_visual.get('dual_boundary') and reacquire_visual.get('continuity_ok') and
                    not reacquire_visual.get('inlet_like'))):
                return self._stop(result, 'OUTLET_NOT_VISIBLE' if tracking else result['state'])
            return self._command(result, result['proposal_si'], 'vision')

        if self.state == 'TRACK':
            if not self.tracked_inlet:
                if crossbar or (route.is_west_t and tracking and not outlet_tapes):
                    return self._stop(result, 'START_BEFORE_JUNCTION_REQUIRED')
                if not tracking:
                    return self._stop(result, result['state'])
                self.tracked_inlet = True
                return result
            if not crossbar and not confirmed_far and not history_current and not handoff_candidate:
                return result if tracking else self._stop(result, result['state'])
            if not structure_confirmed:
                if tracking and not (crossbar and row >= config.junction_enter_row_px):
                    return result
                return self._stop(result, 'JUNCTION_STRUCTURE_UNCONFIRMED')
            self._enter('APPROACH', stamp, config.approach_timeout_s)
            if handoff_candidate:
                self.approach_handoff.admit()
                result['approach_entry_source'] = 'observed_inlet_connection_handoff'
            self.approach_started_with_far_tape = far
            self.approach_paper_bottoms = vision.get('approach_paper_bottoms_px')
            if route.is_west_t and self.deadline_ns - stamp > APPROACH_PROGRESS_WINDOW_NS:
                self.approach_total_deadline_ns = self.deadline_ns
                self.approach_progress_row = ((self.junction_history_result.get('boundary_history') or {}).get('last_row_px')
                                              if history_current else row)
                progress = self.approach_handoff_result.get('progress') if handoff_candidate else None
                if progress:
                    self.approach_progress_row = progress['row_px']
                    self.approach_progress_family = progress['kind']
                    self.approach_progress_references[progress['kind']] = progress['row_px']
                self.deadline_ns = stamp + APPROACH_PROGRESS_WINDOW_NS
            self.opposite_row, self.opposite_observed_ns = ((None, None) if handoff_candidate and not (far or crossbar)
                                                          else (row, capture_ns))
            self.last_confirmation_frame_ns = capture_ns
            return self._approach_command(result, far, row, tracking, yaw)

        if self.state == 'APPROACH':
            trace = False
            if handoff_current:
                result['approach_structure'] = 'observed_inlet_connection_handoff'
            if route.is_west_t and not (crossbar or far or history_current or handoff_current):
                trace = (kind == 'far_opposite_trace' and row is not None and self.opposite_row is not None and
                         abs(row-self.opposite_row) <= 2 and
                         0 <= capture_ns-self.opposite_observed_ns <= config.frame_max_ns)
                if not trace:
                    # Current connected corners can support approach after the opposite tape identified the junction.
                    if (not self.approach_started_with_far_tape or
                            not {'left', 'right'} <= self.confirmed_arms or not {'left', 'right'} <= arms.keys()):
                        return self._stop(result, 'APPROACH_JUNCTION_EVIDENCE_LOST')
                    result['approach_structure'] = 'connected_inlet_arms'
            elif not route.is_west_t and not tracking and not marker and not far:
                return self._stop(result, result['state'])
            if new_frame and capture_ns > self.last_confirmation_frame_ns:
                self.last_confirmation_frame_ns = capture_ns
                if crossbar or far:
                    self.opposite_row = row
                # A matching weak trace is a current observation of the same edge.
                # Only a strong observation can move the row anchor.
                if crossbar or far or trace:
                    self.opposite_observed_ns = capture_ns
                if self.approach_total_deadline_ns is not None:
                    history_boundary = self.junction_history_result.get('boundary_history') or {}
                    progress_row = (history_boundary.get('last_row_px') if history_current and
                                    history_boundary.get('absent_frames') == 0 else row if crossbar or far else None)
                    if self.approach_handoff.admitted:
                        progress = self.approach_handoff_result.get('progress')
                        family = None
                        if progress:
                            family, progress_row = progress['kind'], progress['row_px']
                        elif crossbar or far:
                            family = 'observed_opposite_boundary'
                        if progress_row is not None and family != self.approach_progress_family:
                            # Switching measured features establishes a reference,
                            # never forward progress or a fresh four-second lease.
                            self.approach_progress_references[self.approach_progress_family] = self.approach_progress_row
                            self.approach_progress_family = family
                            self.approach_progress_row = self.approach_progress_references.get(family, progress_row)
                            self.approach_progress_candidate_row = None
                        self._confirm_approach_progress(progress_row, stamp)
                    else:
                        self._confirm_approach_progress(progress_row, stamp)
                    if self.approach_started_with_far_tape and self._confirm_paper_progress(
                            vision.get('approach_paper_bottoms_px'), stamp):
                        result['approach_progress_paper_bottoms_px'] = self.approach_paper_bottoms
                    boxes = self.sign_exit_result.get('last_boxes') if sign_mode else None
                    if boxes and self.sign_exit_result.get('approach_supported'):
                        top = min(box[1] for box in boxes)
                        if self._confirm_marker_progress(top, stamp):
                            result['approach_progress_marker_top_px'] = top
                if route.is_west_t:
                    position_evidence = self.sign_exit_result if sign_mode else self.junction_history_result
                    self.near_frames = (position_evidence.get('confirmation_frames', 0)
                                        if (position_evidence.get('ready_to_turn') if sign_mode else
                                            position_evidence.get('candidate')) else 0)
                else:
                    self.near_frames = self.near_frames + 1 if crossbar and row >= config.junction_enter_row_px else 0
            if (self.near_frames < config.junction_enter_frames or (route.is_west_t and not (
                    (self.sign_exit_result if sign_mode else self.junction_history_result).get('ready_to_turn')
                    and {'left', 'right'} <= self.confirmed_arms))):
                return self._approach_command(result, far, row, tracking, yaw)
            result['entry_confirm_frames'] = self.near_frames
            if config.stop_at_turn_position:
                return self._stop(result, 'TURN_POSITION_REACHED')
            if not selected_arm_confirmed or (route.is_west_t and not selected_exit_confirmed):
                return self._stop(result, 'OUTLET_STRUCTURE_UNCONFIRMED')
            if route.action == 'straight':
                self._enter('CROSS', stamp, config.straight_timeout_s)
            else:
                self._enter('TURN', stamp, config.turn_timeout_s)

        clear_road = outlet_tapes and not crossbar and abs(result['error_px']) <= config.reacquire_center_max_px
        if route.is_west_t and self.state in ('TURN', 'REACQUIRE'):
            motion = visual_motion(previous_junction_visual, junction_visual, config) if new_frame and previous_junction_visual else {}
            if new_frame:
                if not reacquire_visual.get('dual_boundary'):
                    self.turn_inlet_lost = True
                direction = motion.get('direction_hint')
                if direction == route.action.upper():
                    self.turn_motion_frames += 1
                    self.turn_motion_shift_px += abs(motion.get('dx_px') or 0.)
                elif direction in ('LEFT', 'RIGHT'):
                    route_sign = 1 if route.action == 'left' else -1
                    corrective = (config.turn_edge_guidance and self.last_turn_visual_yaw is not None and
                                  route_sign*self.last_turn_visual_yaw < 0)
                    if corrective:
                        self.turn_motion_shift_px = max(0., self.turn_motion_shift_px-abs(motion.get('dx_px') or 0.))
                        if self.turn_motion_shift_px == 0:
                            self.turn_motion_frames = 0
                    else:
                        self.turn_motion_frames = 0
                        self.turn_motion_shift_px = 0.
                    self.reacquired_frames = 0
                    self.last_reacquire_pair = None
            direction_confirmed = (self.turn_motion_frames >= config.turn_visual_motion_frames and
                                   self.turn_motion_shift_px >= config.turn_visual_min_shift_px)
            inlet_anchors = list(self.inlet_visual_anchors)
            if self.first_inlet_visual_anchor is not None and not any(anchor is self.first_inlet_visual_anchor for anchor in inlet_anchors):
                inlet_anchors.insert(0, self.first_inlet_visual_anchor)
            check_inlet = (reacquire_visual.get('dual_boundary') or
                           config.turn_edge_guidance and (vision.get('turn_edges') or {}).get('candidates'))
            inlet_matches = ([inlet_scene_match(anchor, junction_visual, config) for anchor in inlet_anchors]
                             if direction_confirmed and check_inlet else [])
            inlet_scene_revisited = any(match.get('matched') for match in inlet_matches)
            clear_road = bool(clear_road and reacquire_visual.get('dual_boundary') and
                              reacquire_visual.get('continuity_ok') and not reacquire_visual.get('inlet_like') and
                              self.turn_inlet_lost and direction_confirmed and not inlet_scene_revisited)
            pair = (reacquire_visual.get('center_x_px'), reacquire_visual.get('width_px'))
            pair_continuous = all(type(value) in (float, int) and isfinite(value) for value in pair)
            if pair_continuous and self.last_reacquire_pair:
                old_center, old_width = self.last_reacquire_pair
                pair_continuous = (abs(pair[0]-old_center) <= config.reacquire_max_center_step_px and
                                   1/config.reacquire_max_width_ratio <= pair[1]/old_width <= config.reacquire_max_width_ratio)
            clear_road = bool(clear_road and pair_continuous and pair[1] > 0)
            if new_frame:
                if not clear_road:
                    self.reacquired_frames = 0
                    self.last_reacquire_pair = None
                else:
                    self.last_reacquire_pair = pair
            result.update(turn_motion=motion, turn_direction_confirmed=direction_confirmed,
                          reacquire_pair_continuous=pair_continuous,
                          reacquire_ready=clear_road, inlet_scene_revisited=inlet_scene_revisited,
                          inlet_identity_check={'available': bool(inlet_anchors), 'matches': inlet_matches})
            if config.turn_edge_guidance and self.state == 'TURN':
                horizon = median(self.turn_horizon_rows) if len(self.turn_horizon_rows) >= TURN_REFERENCE_MIN_FRAMES else None
                reference_span = max(self.turn_horizon_rows)-min(self.turn_horizon_rows) if self.turn_horizon_rows else None
                if horizon is not None and (median(abs(y-horizon) for y in self.turn_horizon_rows) > 8 or
                        len(self.turn_horizon_rows) == 2 and reference_span > 8):
                    horizon = None
                clearances = None
                if len(self.turn_edge_clearances) >= TURN_REFERENCE_MIN_FRAMES:
                    candidate_clearances = {side:median(row[side] for row in self.turn_edge_clearances)
                                            for side in ('left', 'right')}
                    if all(median(abs(row[side]-candidate_clearances[side]) for row in self.turn_edge_clearances) <= 8 and
                           (len(self.turn_edge_clearances) != 2 or
                            max(row[side] for row in self.turn_edge_clearances)-
                            min(row[side] for row in self.turn_edge_clearances) <= 8)
                           for side in ('left','right')):
                        clearances = candidate_clearances
                result['turn_reference'] = {'observed_frames':len(self.turn_horizon_rows),
                                            'minimum_frames':TURN_REFERENCE_MIN_FRAMES,
                                            'horizon_row_px':horizon, 'stable':horizon is not None,
                                            'horizon_span_px':reference_span,
                                            'clearance_frames':len(self.turn_edge_clearances),
                                            'reference_clearance_px':clearances}
                result['turn_edge_guidance'] = self.turn_edge_guide.update(
                    meta, vision.get('turn_edges') or {}, horizon, route.action,
                    bool(self.turn_inlet_lost and direction_confirmed and not inlet_scene_revisited),
                    reference_clearance_px=clearances)
        if self.state in ('TURN', 'CROSS'):
            turning = self.state == 'TURN'
            earliest = config.turn_search_after_s if turning else config.straight_search_after_s
            # REAL_MAP_V1 completion is visual. Search delays remain only for the generic offline crossing fixture.
            if not clear_road or (not route.is_west_t and stamp - self.started_ns < earliest * 1_000_000_000):
                guidance = result.get('turn_edge_guidance') or {}
                if turning and guidance.get('valid'):
                    return self._command(result, (guidance['forward_m_s'], 0., guidance['yaw_rad_s']), 'turn_visual')
                turn_yaw = config.turn_yaw_rad_s * (1 if route.action == 'left' else -1) if turning else 0.
                forward = config.turn_forward_m_s if turning else config.approach_m_s
                if turning and config.turn_edge_guidance:
                    forward = min(config.turn_forward_m_s,config.forward_m_s)
                    result['turn_speed_reason'] = 'SEARCH_TARGET_EDGE_WITH_FORWARD_PROGRESS'
                return self._command(result, (forward, 0., turn_yaw), 'bounded_link')
            self._enter('REACQUIRE', stamp, config.reacquire_timeout_s)

        if not clear_road:
            return self._stop(result, 'OUTLET_NOT_VISIBLE')
        if new_frame and capture_ns > self.last_confirmation_frame_ns:
            self.last_confirmation_frame_ns = capture_ns
            self.reacquired_frames += 1
        if self.reacquired_frames < config.reacquire_frames:
            return self._command(result, (config.approach_m_s, 0., yaw), 'vision')
        if config.exit_follow_s is not None:
            self._enter('TRACK', stamp, config.exit_follow_s)
        else:
            self.state, self.deadline_ns = 'TRACK', None
        self.junction_complete = True
        return self._command(result, result['proposal_si'], 'vision')
