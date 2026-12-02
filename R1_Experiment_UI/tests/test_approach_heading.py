"""Steering before the signs exit is a limited correction, not the T turn."""
from dataclasses import replace
import unittest

from V10_REAL.road_follow import RoadFollower, load_road_config, propose
from test_road_follow import vision_at


class ApproachHeadingTest(unittest.TestCase):
    def evaluate(self, reason=None, source='paired'):
        cfg = load_road_config('configs/north_left_sign_exit.json')
        f = RoadFollower(cfg)
        f.state = 'APPROACH'
        f.tracked_inlet = True
        f.deadline_ns = 1_000_000_000
        f.last_confirmation_frame_ns = 0
        v = vision_at(135.6)
        v['ibvs_features']['reason'] = reason
        v['image_plane'] = {'center_x_px':135.6, 'row':124, 'source':source}
        v['pixel_transverse'] = {'row_px':96, 'kind':'far_opposite_tape'}
        meta = {'received_ns':60_000_000, 'frame_id':1, 'source':'offline_fixture'}
        straight = propose(meta, v, meta['received_ns'], cfg)
        result = f.update(meta, v, meta['received_ns'])
        return straight, result

    def test_unsupported_rows_and_short_border_cannot_turn_in_approach(self):
        for reason, source in (('ROWS_UNSUPPORTED','paired'), (None,'short_border_pair')):
            straight, result = self.evaluate(reason, source)
            self.assertEqual(straight['proposal_si'][2], .1)  # Ordinary TRACK parameters restored.
            self.assertEqual(result['state'], 'APPROACH')
            self.assertEqual(result['proposal_si'], (.012, 0., 0.))
            self.assertEqual(result['approach_steering_reason'], 'UNSUPPORTED_INLET_ROWS_HOLD_HEADING')

    def test_supported_inlet_has_only_gentle_correction(self):
        straight, result = self.evaluate()
        self.assertEqual(straight['proposal_si'][2], .1)
        self.assertEqual(result['proposal_si'][2], .025)
        self.assertNotEqual(result['state'], 'TURN')
