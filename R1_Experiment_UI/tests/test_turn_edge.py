"""Synthetic tape and temporal feature fixtures, not field turning evidence."""
from io import BytesIO
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image

from V10_REAL.image_plane import search_gray
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, JunctionRoute
from V10_REAL.turn_edge import TurnEdgeGuide, observe_turn_edges
from V10_REAL.vision import Reader


def config(**changes):
    values = {**vars(DEFAULT_ROAD_CONFIG), 'frame_max_ms':300, 'frame_max_ns':300_000_000,
              'turn_yaw_rad_s':.26, 'turn_edge_guidance':True,
              'route':JunctionRoute('REAL_MAP_V1', 'west', 'left')}
    return SimpleNamespace(**{**values, **changes})


def tape_image(line=((100,100),(140,190)), thickness=7):
    gray = np.full((240,320), 160, np.uint8)
    cv2.line(gray, line[0], line[1], 30, thickness)
    return gray


def observation(heading, *, probe=150., side='left', extra=None):
    # Projected heading at y=50, measured x at y=124; no road centre is supplied.
    slope = (probe-heading)/74.
    line = [[heading+slope*50,100.], [heading+slope*140,190.]]
    candidates = [{'line':line, 'side':side, 'quality':1.}]
    if extra:
        candidates.extend(extra['candidates'])
    return {'candidates':candidates, 'image_width_px':320, 'image_height_px':240}


class TurnEdgeTest(unittest.TestCase):
    def meta(self, identity, *, stream='one', stamp=None):
        return {'frame_id':identity, 'received_ns':identity*60_000_000 if stamp is None else stamp,
                'source':'offline_fixture', 'stream':stream}

    def test_real_tape_passes_but_thin_seam_and_background_edge_do_not(self):
        cfg = config()
        segment = [100,100,140,190]
        measured = observe_turn_edges(tape_image(), [segment], None, {}, cfg)
        self.assertEqual(len(measured['candidates']), 1)
        self.assertGreaterEqual(measured['candidates'][0]['thickness_px'], 4)
        self.assertNotIn('center_x_px', measured)
        thin = observe_turn_edges(tape_image(thickness=1), [segment], None, {}, cfg)
        self.assertEqual(thin['candidates'], [])
        background = np.full((240,320),160,np.uint8)
        background[:,:140] = 30
        self.assertEqual(observe_turn_edges(background, [[139,100,139,190]], None, {}, cfg)['candidates'], [])
        crossbar = tape_image(((40,140),(280,140)))
        horizontal = observe_turn_edges(crossbar, [[40,140,280,140]], None, {}, cfg)
        self.assertTrue(horizontal['candidates'])  # Physical tape may be near-horizontal while turning.
        self.assertTrue(all(not row['role_reliable'] for row in horizontal['candidates']))
        # A residual arm no longer disables unrelated TURN tape measurements.
        self.assertTrue(observe_turn_edges(tape_image(), [segment], None,
                                          {'left':{'corner':[40,110]}}, cfg)['candidates'])

    def test_shared_hough_keeps_pair_result_and_supplies_reliable_pair_horizon(self):
        gray = np.full((240,320),160,np.uint8)
        for line in (((110,100),(40,190)), ((210,100),(280,190))):
            cv2.line(gray, *line, 30, 7)
        original = search_gray(gray)
        measurements = {}
        shared = search_gray(gray, measurements=measurements)
        self.assertEqual(shared, original)
        self.assertIsNotNone(shared)
        self.assertTrue(measurements['segments'])
        result = observe_turn_edges(gray, measurements['segments'], shared, {}, config())
        self.assertIsNotNone(result['horizon_row_px'])
        self.assertTrue(-60 <= result['horizon_row_px'] <= 120)
        self.assertIsNone(observe_turn_edges(gray, measurements['segments'],
                          {**shared,'source':'short_border_pair'}, {}, config())['horizon_row_px'])

    def test_reader_adds_turn_measurements_before_control_callback_only_when_enabled(self):
        gray = tape_image()
        raw = BytesIO()
        Image.fromarray(np.repeat(gray[:,:,None],3,axis=2)).save(raw, format='PNG')
        for enabled in (False, True):
            reader = Reader(road_config=config(turn_edge_guidance=enabled))
            seen = []
            _, result, _ = reader.analyze(raw.getvalue(), 'HM', road_follow=True,
                                          control_callback=lambda value:seen.append('turn_edges' in value))
            self.assertEqual(seen, [enabled])
            self.assertEqual('turn_edges' in result, enabled)

    def test_two_new_frames_required_and_repeated_gap_or_new_stream_cannot_confirm(self):
        guide = TurnEdgeGuide(config())
        first = guide.update(self.meta(0), observation(120.), 50., 'left', True)
        self.assertFalse(first['valid'])
        self.assertFalse(guide.update(self.meta(0), observation(120.), 50., 'left', True)['valid'])
        second = guide.update(self.meta(1), observation(124.), 50., 'left', True)
        self.assertTrue(second['valid'])
        gap = guide.update(self.meta(2, stamp=500_000_000), observation(128.), 50., 'left', True)
        self.assertFalse(gap['valid'])
        self.assertEqual(gap['reason'], 'FRAME_GAP')
        changed = guide.update(self.meta(3, stream='two', stamp=560_000_000), observation(128.), 50., 'left', True)
        self.assertFalse(changed['valid'])
        self.assertEqual(changed['reason'], 'STREAM_OR_TARGET_CHANGED')

    def test_mirrored_direction_uses_mirrored_reference_and_normal_distance(self):
        reference = config().reference_x_px
        for action, heading, probe, side, sign in (('left',140.,150.,'left',1),
                                                 ('right',2*reference-140.,2*reference-150.,'right',-1)):
            guide = TurnEdgeGuide(config())
            for identity in range(2):
                result = guide.update(self.meta(identity), observation(heading, probe=probe, side=side),
                                      50., action, True)
            self.assertTrue(result['valid'])
            normal_distance = (reference-140.)/np.hypot(1.,10./74.)
            self.assertAlmostEqual(result['heading_error_px'], normal_distance)
            self.assertAlmostEqual(result['yaw_rad_s'], sign*min(.26,normal_distance*config().gain_rad_s_per_px))
        wrong = TurnEdgeGuide(config()).update(self.meta(0), observation(200.), 50., 'left', True)
        self.assertFalse(wrong['valid'])

    def test_single_edge_heading_feedback_decreases_to_zero_near_alignment(self):
        guide = TurnEdgeGuide(config())
        rates = []
        for identity, heading in enumerate((100.,112.,124.,136.,148.,160.)):
            result = guide.update(self.meta(identity), observation(heading), 50., 'left', True)
            if result['valid']:
                rates.append(result['yaw_rad_s'])
        self.assertGreater(rates[0], rates[-1])
        self.assertEqual(rates, sorted(rates, reverse=True))
        self.assertEqual(rates[-1], 0.)
        self.assertTrue(all(0 <= rate <= .26 for rate in rates))

    def test_ambiguous_jump_missing_horizon_or_unconfirmed_turn_context_is_unknown(self):
        ambiguous = observation(120., extra=observation(130., probe=130.))
        guide = TurnEdgeGuide(config())
        self.assertFalse(guide.update(self.meta(0), ambiguous, 50., 'left', True)['valid'])
        guide = TurnEdgeGuide(config())
        guide.update(self.meta(0), observation(120.), 50., 'left', True)
        jumped = guide.update(self.meta(1), observation(170.), 50., 'left', True)
        self.assertFalse(jumped['valid'])
        for horizon, context in ((None, True), (50., False)):
            guide = TurnEdgeGuide(config())
            for identity in range(3):
                result = guide.update(self.meta(identity), observation(120.), horizon, 'left', context)
                self.assertFalse(result['valid'])
                self.assertEqual(result['yaw_rad_s'], 0.)

    def turn_config(self):
        return config(forward_m_s=.02, approach_m_s=.012, turn_forward_m_s=.04,
                      turn_yaw_rad_s=.17333333333333334,
                      turn_gain_rad_s_per_px=.004666666666666667)

    def test_current_heading_softly_changes_forward_without_clearance_reference(self):
        cfg = self.turn_config()
        speeds = []
        for heading in (100., 124., 148., 160.):
            guide = TurnEdgeGuide(cfg)
            for identity in range(2):
                result = guide.update(self.meta(identity),observation(heading),50.,'left',True)
            self.assertTrue(result['valid'])
            self.assertFalse(result['lateral_valid'])
            self.assertGreater(result['forward_m_s'],cfg.forward_m_s)
            self.assertLessEqual(result['forward_m_s'],cfg.turn_forward_m_s)
            speeds.append(result['forward_m_s'])
        self.assertEqual(speeds,sorted(speeds))
        self.assertGreater(speeds[-1],speeds[0])
        self.assertAlmostEqual(speeds[-1],cfg.turn_forward_m_s)
        guide = TurnEdgeGuide(cfg)
        weak = observation(124.)
        weak['candidates'][0]['quality'] = .71
        for identity in range(2):
            result = guide.update(self.meta(identity),weak,50.,'left',True)
        self.assertTrue(result['valid'])
        self.assertGreater(result['forward_m_s'],cfg.forward_m_s)
        self.assertLess(result['forward_m_s'],speeds[1])
        repeated = guide.update(self.meta(1),weak,50.,'left',True)
        self.assertFalse(repeated['valid'])
        self.assertEqual(repeated['forward_m_s'],cfg.forward_m_s)

    def test_significant_heading_does_not_use_opposite_side_clearance_to_cancel_turn(self):
        cfg = self.turn_config()
        reference = {'left':47.,'right':-41.}
        for action in ('left','right'):
            frame = observation(130.,probe=185.,side='right')
            if action == 'right':
                for candidate in frame['candidates']:
                    candidate['line'] = [[319-x,y] for x,y in candidate['line']]
                    candidate['side'] = 'left'
            guide = TurnEdgeGuide(cfg)
            for identity in range(3):
                result = guide.update(self.meta(identity),frame,50.,action,True,
                                      reference_clearance_px=reference)
            sign = 1 if action == 'left' else -1
            self.assertTrue(result['valid'])
            self.assertTrue(result['heading_priority'])
            self.assertEqual(result['control_phase'],'TURN_IN_HEADING')
            self.assertFalse(result['lateral_valid'])
            self.assertEqual(result['role_confirmation_frames'],0)
            self.assertEqual(result['offset_weight'],0.)
            self.assertEqual(result['offset_yaw_rad_s'],0.)
            self.assertAlmostEqual(result['yaw_rad_s'],result['heading_yaw_rad_s'])
            self.assertGreater(sign*result['yaw_rad_s'],.05)
            self.assertGreater(result['forward_m_s'],cfg.forward_m_s)
            self.assertEqual(result['raw_reference_side'],'right' if action == 'left' else 'left')

    def test_current_side_conflict_revokes_clearance_until_two_aligned_frames_confirm(self):
        cfg = self.turn_config()
        guide = TurnEdgeGuide(cfg)
        reference = {'left':47.,'right':-41.}
        for identity in range(2):
            result = guide.update(self.meta(identity),observation(160.,probe=150.),50.,'left',True,
                                  reference_clearance_px=reference)
        self.assertTrue(result['lateral_valid'])
        self.assertEqual(result['reference_side'],'left')
        crossed = observation(160.,probe=172.,side='right')
        changed = guide.update(self.meta(2),crossed,50.,'left',True,reference_clearance_px=reference)
        self.assertTrue(changed['valid'])
        self.assertFalse(changed['lateral_valid'])
        self.assertEqual(changed['offset_reference_source'],'current_edge_side_changed')
        self.assertEqual(changed['offset_yaw_rad_s'],0.)
        self.assertNotIn('reference_side',changed)
        self.assertEqual(changed['role_confirmation_frames'],1)
        confirmed = guide.update(self.meta(3),crossed,50.,'left',True,reference_clearance_px=reference)
        self.assertTrue(confirmed['lateral_valid'])
        self.assertEqual(confirmed['reference_side'],'right')
        self.assertLess(confirmed['target_distance_px'],0)
        self.assertEqual(confirmed['role_confirmation_frames'],2)


if __name__ == '__main__':
    unittest.main()
