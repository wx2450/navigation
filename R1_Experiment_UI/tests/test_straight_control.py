"""Straight-road sign conventions and fail-closed visual safety contract."""

import unittest
from time import monotonic

import numpy as np

from test_lab import Authority, Scope
from V10_REAL.straight_control import ZERO, diagnose
from V10_REAL.straight_ground import fit_homography, planar_project, validate_mapping


class StraightControlTest(unittest.TestCase):
    def setUp(self):
        self.frame = {'received_ns': 1_050_000_000, 'frame_id': 2, 'stream': 'camera-a',
                      'source': 'car_wifi', 'decoded': True}
        self.road = {'lateral_m': .012, 'yaw_rad': -.036, 'inside_measured_image_hull': True,
                     'side_heading_disagreement_rad': .01}
        self.context = {'now_ns': 1_080_000_000, 'stream': 'camera-a', 'last_frame_id': 1,
                        'stopped_ns': 1_010_000_000, 'usb_ok': True, 'video_connected': True,
                        'geometry_validated': True, 'physical_stop_bound': True, 'phase': 'visual_straight',
                        'scope_deadline_ns': 1_200_000_000, 'recording': True, 'stationary_verified': True}

    def test_finite_correction_is_a_diagnostic_and_preserves_measured_signs(self):
        result = diagnose(self.frame, self.road, self.context)
        self.assertEqual(result['state'], 'DRY_RUN_ONLY')
        self.assertFalse(result['executable'])
        self.assertEqual(result['axis_signs'], (1, -1, -1))
        self.assertEqual(result['eligible_si'][0], 0)
        self.assertLess(result['eligible_si'][1], 0)
        self.assertGreater(result['eligible_si'][2], 0)

    def test_injected_faults_zero_requests_and_revoke_existing_motion_in_loopback(self):
        cases = (
            ('STALE_FRAME', {}, {}, {'now_ns': 1_151_000_000}),
            ('VIDEO_DISCONNECTED', {}, {}, {'video_connected': False}),
            ('DECODE_FAILED', {'decoded': False}, {}, {}),
            ('ROAD_LOST', {}, {'reason': 'NO_DUAL_TAPE'}, {}),
            ('USB_FAULT', {}, {}, {'usb_ok': False}),
            ('OPERATOR_STOP', {}, {}, {'operator_stop': True}),
            ('VISUAL_AUTHORIZATION_EXPIRED', {}, {}, {'scope_deadline_ns': 1_079_000_000}),
            ('VISUAL_AUTHORIZATION_EXPIRED', {}, {}, {'phase': 'ground_check'}),
            ('FRAME_NOT_NEW', {}, {}, {'last_frame_id': 2}),
            ('FRAME_NOT_NEW', {'stream': 'camera-b'}, {}, {}),
            ('FRAME_NOT_NEW', {}, {}, {'stopped_ns': 1_050_000_000}),
            ('NON_STRAIGHT_SCENE', {}, {}, {'hazard': True}),
            ('GEOMETRY_UNVALIDATED', {}, {'inside_measured_image_hull': False}, {}),
            ('STOP_BOUND_UNVALIDATED', {}, {}, {'physical_stop_bound': False}),
            ('VISUAL_SEQUENCE_NOT_READY', {'source': 'offline_replay'}, {}, {}),
        )
        for expected, frame, road, context in cases:
            with self.subTest(expected=expected, frame=frame, context=context):
                result = diagnose(self.frame | frame, self.road | road, self.context | context)
                self.assertEqual(result['eligible_si'], ZERO)
                self.assertEqual(result['state'], expected)
                events = []
                authority = Authority(lambda _, event: events.append(event), simulation=True)
                authority.grant(Scope('in-memory test only', 'visual_straight', monotonic()+1,
                                      (.01, .012, .1), (1, -1, -1), .25, 'loopback', ('navigation',)))
                token = authority.claim('navigation')
                request = authority.command(token, (0, -.004, 0), .2)
                stopped = authority.snapshot(fault=result['state'])
                self.assertIsNone(stopped['pending'])
                self.assertIsNone(stopped['scope'])
                self.assertEqual(events[-1]['request_id'], request)
                self.assertEqual(events[-1]['reason'], expected)

    def test_holdout_pixels_remain_in_independent_ground_units(self):
        matrix = np.array([[.002, 0, -.1], [0, -.002, .25], [0, .001, 1]])
        fit = [[u,v] for u in (70,160,250) for v in (109,135,160)]
        holdout = [[100,119],[215,149]]
        ground = fit_homography(fit, planar_project(matrix, fit))
        self.assertLess(validate_mapping(ground.project, holdout, planar_project(matrix, holdout))['max_mm'], .01)
