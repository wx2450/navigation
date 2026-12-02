"""Fresh single-edge geometry controls both TURN speeds; no camera or transport."""
from math import asin, atan2, cos, hypot, sin
import unittest

from V10_REAL.road_follow import load_road_config
from V10_REAL.turn_edge import TurnEdgeGuide


class TurnSpeedFeedbackTest(unittest.TestCase):
    def config(self):
        return load_road_config('configs/north_left_sign_exit.json')

    def meta(self, identity, *, stamp=None):
        return {'frame_id':identity,'received_ns':identity*60_000_000 if stamp is None else stamp,
                'source':'offline_fixture','stream':'turn_speed_fixture'}

    def observed(self, error, *, distance=40., action='left', quality=1.):
        # Solve an observed line through the chosen horizon point while keeping
        # its true perpendicular distance to the image anchor equal to distance.
        cfg = self.config()
        dy = cfg.target_row_px-50.
        angle = asin(distance/hypot(error,dy))-atan2(error,dy)
        nx, ny = cos(angle), sin(angle)
        heading = cfg.reference_x_px-error
        points = [[heading-ny/nx*(row-50.),row] for row in (100.,160.)]
        if action == 'right':
            points = [[2*cfg.reference_x_px-x,y] for x,y in points]
        return {'image_width_px':320,'image_height_px':240,
                'candidates':[{'line':points,'side':action,'quality':quality,'thickness_px':7.}]}

    def update(self, guide, identity, error, *, action='left', quality=1., distance=40.,
               horizon=50., reference=None, stamp=None):
        reference = {'left':40.,'right':-40.} if reference is None else reference
        return guide.update(self.meta(identity,stamp=stamp),
                            self.observed(error,distance=distance,action=action,quality=quality),
                            horizon,action,True,reference_clearance_px=reference)

    def primed(self, error=36., *, action='left', quality=1., distance=40., reference=None):
        guide = TurnEdgeGuide(self.config())
        for identity in range(3):
            result = self.update(guide,identity,error,action=action,quality=quality,distance=distance,
                                 reference=reference)
        self.assertTrue(result['valid'])
        return guide, result

    def test_current_heading_changes_forward_and_yaw_together_and_alignment_restores_speed(self):
        cfg = self.config()
        guide, _ = self.primed()
        results = [self.update(guide,index,error) for index,error in enumerate((36.,30.,24.,18.,12.,6.,0.,0.,0.),3)]
        self.assertTrue(all(row['valid'] for row in results))
        forwards = [row['forward_m_s'] for row in results]
        yaws = [abs(row['yaw_rad_s']) for row in results]
        self.assertEqual(forwards, sorted(forwards))
        self.assertEqual(yaws, sorted(yaws,reverse=True))
        self.assertTrue(any(b['forward_m_s'] > a['forward_m_s'] and abs(b['yaw_rad_s']) < abs(a['yaw_rad_s'])
                            for a,b in zip(results,results[1:])), 'new geometry did not change both outputs')
        self.assertTrue(all(min(cfg.forward_m_s,cfg.turn_forward_m_s) <= v <= cfg.turn_forward_m_s for v in forwards))
        self.assertAlmostEqual(forwards[-1],cfg.turn_forward_m_s)
        self.assertEqual(results[-1]['yaw_rad_s'],0.)
        self.assertTrue(all(row['speed_reason'] and 0 <= row['forward_scale'] <= 1 for row in results))

    def test_clearance_error_slows_forward_and_weaker_quality_does_not_accelerate(self):
        _, centered = self.primed(error=0.,distance=40.)
        _, offset = self.primed(error=0.,distance=60.)
        self.assertTrue(centered['lateral_valid'] and offset['lateral_valid'])
        self.assertGreater(abs(offset['offset_error_px']),abs(centered['offset_error_px']))
        self.assertLess(offset['forward_m_s'],centered['forward_m_s'])
        guide, good = self.primed(error=6.)
        weak = self.update(guide,3,6.,quality=self.config().junction_min_tape_support+.01)
        self.assertTrue(weak['valid'])
        self.assertLessEqual(weak['forward_m_s'],good['forward_m_s'])
        recovered = self.update(guide,4,6.)
        self.assertGreaterEqual(recovered['forward_m_s'],weak['forward_m_s'])

    def test_left_right_mirrors_have_same_forward_and_opposite_yaw(self):
        sequences = {}
        for action in ('left','right'):
            guide,_ = self.primed(error=24.,action=action)
            sequences[action] = [self.update(guide,index,error,action=action)
                                 for index,error in enumerate((24.,18.,12.,6.,0.),3)]
        for left,right in zip(sequences['left'],sequences['right']):
            self.assertTrue(left['valid'] and right['valid'])
            self.assertAlmostEqual(left['forward_m_s'],right['forward_m_s'])
            self.assertAlmostEqual(left['yaw_rad_s'],-right['yaw_rad_s'])

    def test_old_frame_gap_or_wrong_reference_cannot_raise_forward_speed(self):
        for case in ('repeated','gap','missing_horizon','wrong_clearance','missing_edge'):
            with self.subTest(case=case):
                guide,previous = self.primed(error=12.)
                kwargs, identity = {}, 3
                if case == 'repeated': identity = 2
                if case == 'gap': kwargs['stamp'] = 120_000_000+self.config().frame_max_ns+1
                if case == 'missing_horizon': kwargs['horizon'] = None
                if case == 'wrong_clearance': kwargs['reference'] = {'left':-40.,'right':40.}
                if case == 'missing_edge':
                    current = guide.update(self.meta(identity),{'image_width_px':320,'image_height_px':240,
                                                                 'candidates':[]},50.,'left',True,
                                           reference_clearance_px={'left':40.,'right':-40.})
                else:
                    current = self.update(guide,identity,12.,**kwargs)
                self.assertLessEqual(current['forward_m_s'],previous['forward_m_s'])
                if case != 'wrong_clearance':
                    self.assertFalse(current['valid'])
                else:
                    self.assertFalse(current['lateral_valid'])

    def test_large_heading_keeps_forward_motion_and_responds_above_the_floor(self):
        cfg = self.config()
        guide,_ = self.primed(error=140.)
        results = [self.update(guide,index,error) for index,error in enumerate((140.,128.,116.,104.,92.,80.),3)]
        self.assertTrue(all(row['valid'] and row['heading_priority'] for row in results))
        self.assertTrue(all(row['forward_m_s'] > cfg.forward_m_s and row['forward_m_s'] <= cfg.turn_forward_m_s
                            for row in results))
        self.assertGreater(results[-1]['forward_m_s'],results[0]['forward_m_s'])
        self.assertTrue(all(row['offset_yaw_rad_s'] == 0. and row['yaw_rad_s'] > 0. for row in results))

    def test_recorded_large_error_and_stale_left_role_cannot_cancel_current_right_heading(self):
        # Source: d2d7 trial, original measured F3254/F3300/F3338 lines.
        # Repeated observations here are software confirmation fixtures, not
        # a claim that these three frames form a successful physical turn.
        horizon = 75.9800080685479
        reference = {'left':47.00774078179384,'right':-42.06736948268077}
        measured = (([[.8304387184114361,166.22303856519886],[45.09527601744514,199.87467515238603]],
                     'left',.9166666666666666),
                    ([[162.02235128292705,105.97273125006696],[318.0833039387053,233.8983762628988]],
                     'right',1.))
        outcomes = []
        for points,side,quality in measured:
            guide = TurnEdgeGuide(self.config())
            observed = {'candidates':[{'line':points,'side':side,'quality':quality,'thickness_px':7.}],
                        'image_width_px':320,'image_height_px':240}
            for identity in range(3):
                result = guide.update(self.meta(identity),observed,horizon,'left',True,
                                      reference_clearance_px=reference)
            self.assertTrue(result['valid'] and result['heading_priority'])
            self.assertGreater(result['forward_m_s'],.02)
            self.assertLessEqual(result['forward_m_s'],.04)
            self.assertEqual(result['offset_yaw_rad_s'],0.)
            self.assertAlmostEqual(result['yaw_rad_s'],result['heading_yaw_rad_s'])
            outcomes.append(result)
        self.assertAlmostEqual(outcomes[0]['heading_error_px'],169.62210730727256)
        self.assertGreater(outcomes[1]['forward_m_s'],outcomes[0]['forward_m_s'])
        # Model the obsolete left-role state actually present in the old log.
        guide.role = guide.pending_role = 'left'
        guide.role_frames = 10
        right_line = [[169.14030086876176,112.84491885367262],[303.027415914963,233.96969284318394]]
        observed = {'candidates':[{'line':right_line,'side':'right','quality':1.,'thickness_px':16.}],
                    'image_width_px':320,'image_height_px':240}
        corrected = guide.update(self.meta(3),observed,horizon,'left',True,reference_clearance_px=reference)
        self.assertTrue(corrected['valid'] and corrected['heading_priority'])
        self.assertGreater(corrected['yaw_rad_s'],.1)
        self.assertEqual(corrected['offset_yaw_rad_s'],0.)
        self.assertFalse(corrected['lateral_valid'])
        self.assertEqual(corrected['raw_reference_side'],'right')
        self.assertAlmostEqual(corrected['raw_target_distance_px'],reference['right'])
