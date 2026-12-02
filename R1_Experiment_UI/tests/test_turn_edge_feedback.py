"""Current-pixel tape and heading/clearance feedback; never field completion data."""
import unittest

import cv2
import numpy as np

from test_turn_edge import config
from V10_REAL.junction_visual import _line_support
from V10_REAL.turn_edge import TurnEdgeGuide, observe_turn_edges


def cfg():
    return config(turn_yaw_rad_s=.17333333333333334,turn_gain_rad_s_per_px=.004666666666666667)


def canvas(lines, width=9):
    image = np.full((240,320),160,np.uint8)
    for line in lines:
        cv2.line(image,tuple(line[0]),tuple(line[1]),30,width)
    return image


def meta(identity):
    return {'frame_id':identity,'received_ns':identity*60_000_000,'source':'pixel_fixture','stream':'one'}


class TurnEdgeFeedbackTest(unittest.TestCase):
    def observe(self, image, **kwargs):
        return observe_turn_edges(image,[],None,{},cfg(),**kwargs)

    def confirm(self, observation, action='left', reference=None):
        guide = TurnEdgeGuide(cfg())
        for identity in range(2):
            result = guide.update(meta(identity),observation,50.,action,True,
                                  reference_clearance_px=reference)
        return guide,result

    def test_lower_roi_horizontal_tape_has_finite_heading_without_false_clearance(self):
        observation = self.observe(canvas([((30,225),(290,225))]))
        self.assertTrue(observation['candidates'])
        self.assertTrue(any(np.mean(np.asarray(row['line'])[:,1]) > 210 for row in observation['candidates']))
        _,result = self.confirm(observation,reference={'left':55.,'right':-55.})
        self.assertTrue(result['valid'])
        self.assertTrue(np.isfinite(result['heading_error_px']))
        self.assertLess(abs(result['heading_error_px']),240)
        self.assertIsNone(result['heading_x_px'])
        self.assertFalse(result['lateral_valid'])
        self.assertEqual(result['offset_reference_source'],'near_horizontal_role_unknown')
        self.assertGreater(result['yaw_rad_s'],0)

    def test_remaining_inlet_arm_does_not_disable_unrelated_current_tape(self):
        old = ((80,100),(100,210))
        target = ((170,205),(290,215))
        image = canvas([old,target])
        observed = observe_turn_edges(image,[list(old[0]+old[1])],{'left':old},
                                     {'left':{'corner':[80,100]}},cfg())
        self.assertGreater(observed['inlet_segments_rejected'],0)
        self.assertTrue(any(min(point[0] for point in row['line']) > 150 for row in observed['candidates']))

    def test_black_paper_arrow_is_not_promoted_to_road_edge(self):
        image = np.full((240,320),160,np.uint8)
        image[130:221,70:141] = 245
        cv2.arrowedLine(image,(105,205),(105,150),30,9,tipLength=.4)
        observed = self.observe(image,paper_boxes=[[70,130,140,220]])
        self.assertEqual(observed['candidates'],[])
        self.assertGreater(observed['paper_segments_rejected'],0)

    def test_entry_pair_clearance_is_signed_and_not_a_single_line_centre(self):
        left,right = ((110,100),(40,190)),((210,100),(280,190))
        lane = {'left':left,'right':right,'shared_rows':91}
        observed = observe_turn_edges(canvas([left,right],7),[],lane,{},cfg())
        reference = observed['reference_clearance_px']
        self.assertGreater(reference['left'],0)
        self.assertLess(reference['right'],0)
        self.assertNotIn('center_x_px',observed)
        short = observe_turn_edges(canvas([left,right],7),[],{**lane,'source':'short_border_pair'},{},cfg())
        self.assertIsNone(short['reference_clearance_px'])

    def test_real_single_tape_uses_clearance_and_can_countersteer_after_alignment(self):
        for action,expected_sign in (('left',-1),('right',1)):
            line = ((121,105),(38,215))
            if action == 'right':
                line = tuple((round(2*cfg().reference_x_px-x),y) for x,y in line)
            observed = self.observe(canvas([line]))
            _,result = self.confirm(observed,action,{'left':55.,'right':-55.})
            self.assertTrue(result['valid'])
            self.assertTrue(result['lateral_valid'])
            self.assertLess(abs(result['heading_error_px']),cfg().deadband_px)
            self.assertLess(result['offset_error_px'],0)
            self.assertGreater(expected_sign*result['yaw_rad_s'],0)
            self.assertLessEqual(abs(result['yaw_rad_s']),cfg().turn_yaw_rad_s)
            self.assertEqual(result['reference_side'],'left' if action == 'left' else 'right')
            self.assertEqual(result['line'],result['candidate_scores'][0]['line'])
            _,without = self.confirm(observed,action)
            self.assertTrue(without['valid'])
            self.assertFalse(without['lateral_valid'])
            self.assertEqual(without['offset_yaw_rad_s'],0.)

    def test_scoring_selects_unique_supported_tape_among_multiple_candidates(self):
        observed = self.observe(canvas([((121,105),(38,215)),((210,200),(245,200))]))
        self.assertGreaterEqual(len(observed['candidates']),2)
        _,result = self.confirm(observed)
        self.assertTrue(result['valid'])
        self.assertLess(result['line'][0][0],150)
        self.assertGreater(len(result['candidate_scores']),0)

    def test_equivalent_current_fits_keep_established_identity_but_not_initial_ambiguity(self):
        image = canvas([((40,180),(280,180))],5)
        def measured(lines):
            candidates = []
            for line in lines:
                support = _line_support(image,line)
                self.assertGreaterEqual(support['support'],.7)
                candidates.append({'line':line,'side':'unknown','quality':support['support'],'thickness_px':7.})
            return {'candidates':candidates,'image_width_px':320,'image_height_px':240}
        first = measured([[[40.,180.],[280.,180.]]])
        alternatives = measured([[[80.,180.],[280.,180.]],[[40.,179.],[260.,181.]]])
        initial = TurnEdgeGuide(cfg()).update(meta(0),alternatives,50.,'left',True)
        self.assertFalse(initial['valid'])
        guide,_ = self.confirm(first)
        result = guide.update(meta(2),alternatives,50.,'left',True)
        self.assertTrue(result['valid'])
        self.assertEqual(result['associated_equivalent_fits'],2)
        missing = guide.update(meta(3),{'candidates':[],'image_width_px':320,'image_height_px':240},50.,'left',True)
        self.assertFalse(missing['valid'])
        self.assertIsNone(missing['line'])

    def test_distinct_current_tapes_with_equal_association_remain_ambiguous(self):
        previous = self.observe(canvas([((40,180),(280,180))],5))
        guide,_ = self.confirm(previous)
        current = self.observe(canvas([((40,173),(280,173)),((40,187),(280,187))],5))
        result = guide.update(meta(2),current,50.,'left',True)
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'],'AMBIGUOUS_TURN_EDGE')


if __name__ == '__main__':
    unittest.main()
