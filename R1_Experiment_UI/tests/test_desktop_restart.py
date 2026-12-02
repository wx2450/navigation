"""Entry restart versus resuming an old T stage; feature fixtures, no hardware."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, monotonic_ns
import unittest
from unittest.mock import patch

from lab_service import Lab, RoadStartNotReady
from motion import Scope
from V10_REAL.road_follow import RoadFollower, load_road_config


def entry_6742():
    # Actual saved F6742 measurements; this is not the distinct F5384 inlet-arm frame.
    return {'ibvs_features':{'reason':'ROWS_UNSUPPORTED','samples':[]},
            'image_plane':{'left':[[97,95],[0,130]], 'right':[[254,95],[319,118]],
                           'center_x_px':176.12857142857143, 'row':118, 'shared_rows':24,
                           'width_px':285.74285714285713},
            'junction_visual':{'reacquire':{'dual_boundary':True,'continuity_ok':True,
                                          'inlet_like':False,'center_x_px':176.12857142857143,
                                          'width_px':285.74285714285713},
                                'position':{'candidate':False,'near_corners':False,'open_view_unlocalized':False},
                                'exits':{},'crossing':{'pair_visible':True,'inlet_visible':False,
                                    'open_fraction':.9984546703296703,
                                    'left_open_fraction':.9938186813186813,'right_open_fraction':1.}}}


def entry_5384():
    vision = entry_6742()
    vision['ibvs_features'] = {'reason':'ROWS_UNSUPPORTED','samples':[
        {'row':120,'left':47.17910447761194,'right':300.2267441860465,
         'center':173.70292433182922,'width':253.0476397084346},
        {'row':124,'left':37.52127659574468,'right':310.4982332155477,
         'center':174.0097549056462,'width':272.97695661980305}]}
    vision['image_plane'] = {'row':120,'left':[[90,103],[0,138]],'right':[[250,103],[319,128]],
        'shared_rows':26,'center_x_px':171.60285714285715,'width_px':250.63428571428574}
    vision['inlet_arms'] = {'right':{'corner':[251,101],'arm':[[251,101],[319,101]],'inlet_end':[250,103]}}
    vision['junction_visual']['reacquire'].update(inlet_like=True, center_x_px=171.60285714285715)
    vision['junction_visual']['position']['near_corner_reference_row_px'] = 165.1
    vision['junction_visual']['crossing'].update(inlet_visible=True)
    vision['junction_visual']['exits']['right'] = {'connected':True,'dual_boundary':False,'candidate':False}
    return vision


class DesktopRestartTest(unittest.TestCase):
    @contextmanager
    def rig(self):
        with TemporaryDirectory() as root:
            lab = Lab(Path(root), road_follow_mode=True, usb_motion=True,
                      road_config=load_road_config('configs/north_left_sign_exit.json'))
            lab.connected, lab.stream_tag = True, 'restart_fixture'
            lab.source = {'kind':'car_usb','stationary':False}
            lab.usb_state = {'phase':'connected','xyz':True,'motion_mux':True}
            try:
                yield lab
            finally:
                lab.close()

    def checkpoint(self, lab, *, expired=False):
        paused = monotonic_ns()-100_000_000
        follower = RoadFollower(lab.road_config)
        follower.state, follower.tracked_inlet = 'APPROACH', True
        follower.deadline_ns = paused-1 if expired else paused+2_000_000_000
        follower.approach_total_deadline_ns = paused+8_000_000_000
        follower.previous_junction_visual = {}
        lab.desktop_pause = {'follower':follower,'stream':lab.stream_tag,'route':lab.road_config.route,
                             'paused_ns':paused,'reason':'DESKTOP_PAUSE'}
        return lab.desktop_pause

    def frame(self, lab, vision=None, *, matched=False, stream=None):
        stamp = monotonic_ns()
        meta = {'frame_id':6742,'received_ns':stamp,'capture_requested_ns':stamp,
                'source':'car_usb','stream':stream or lab.stream_tag}
        vision = entry_6742() if vision is None else vision
        with patch('V10_REAL.junction_visual.paused_scene_match', return_value={'matched':matched}):
            decision = lab._road_decision(meta, vision, stamp)
        frame = {'meta':meta,'vision':vision,'road_follow':decision,'navigation':None}
        lab.frames.clear()
        lab.frames.append(frame)
        lab.wheels = {'request_ns':stamp,'host_monotonic_ns':stamp,'wheel_cm_s_vendor':[0.,0.,0.,0.]}
        return frame

    def scope(self, lab):
        scope = Scope('software fixture','road_follow',monotonic()+55,(.02,0.,.13),
                      (1,-1,-1),55.,'fixture',('navigation',))
        lab.motion.grant(scope)
        return scope

    def test_row118_full_pair_can_start_without_changing_the_tracking_proposal(self):
        with self.rig() as lab:
            frame = self.frame(lab)
            self.assertEqual(frame['road_follow']['state'], 'TRACK')
            self.assertEqual(frame['road_follow']['sample_row_px'], 118)
            self.assertEqual(frame['road_follow']['target_x_px'], 176.12857142857143)
            self.assertTrue(frame['road_follow']['start_road_valid'])
            self.assertTrue(lab._start_road_supported({'vision':{'ibvs_features':{
                'reason':None,'samples':[{'row':124,'center':162.4}]}}}))
            self.scope(lab)
            with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                self.assertTrue(lab.begin_road_follow()['armed'])
            self.assertIsNone(lab.motion.snapshot()['pending'])  # Still waits for the next real new frame.

    def test_fallback_rejects_partial_bad_or_current_junction_evidence(self):
        with self.rig() as lab:
            for case in ('short','single','few_rows','far_row','bad_pair','inlet','corner','open','exit','inconsistent'):
                vision = entry_6742()
                if case == 'short': vision['image_plane']['source'] = 'short_border_pair'
                if case == 'single': vision['image_plane'].pop('right')
                if case == 'few_rows': vision['image_plane']['shared_rows'] = 11
                if case == 'far_row': vision['image_plane']['row'] = 100
                if case == 'bad_pair': vision['junction_visual']['reacquire']['continuity_ok'] = False
                if case == 'inlet': vision['junction_visual']['reacquire']['inlet_like'] = True
                if case == 'corner': vision['junction_visual']['position']['candidate'] = True
                if case == 'open': vision['junction_visual']['position']['open_view_unlocalized'] = True
                if case == 'exit': vision['junction_visual']['exits']['left'] = {'candidate':True}
                if case == 'inconsistent': vision['ibvs_features']['reason'] = 'INCONSISTENT_TAPE'
                with self.subTest(case=case):
                    self.assertFalse(lab._start_road_supported({'vision':vision}))

    def test_mismatched_pause_requires_explicit_entry_new_trial_not_resume(self):
        with self.rig() as lab:
            pause = self.checkpoint(lab)
            old_deadline = pause['follower'].deadline_ns
            frame = self.frame(lab)
            self.assertTrue(frame['road_follow']['new_trial_available'])
            self.assertFalse(frame['road_follow']['resume_available'])
            self.assertIs(lab.desktop_pause, pause)
            self.assertIsNone(lab.motion.snapshot()['owner'])
            self.scope(lab)
            with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                with self.assertRaises(RoadStartNotReady):
                    lab.begin_road_follow(resume=pause)
                result = lab.begin_road_follow(new_trial=True)
            self.assertTrue(result['new_trial_from_entry'])
            self.assertIsNot(lab.road_follow_arm['follower'], pause['follower'])
            self.assertEqual(lab.road_follow_arm['follower'].state, 'TRACK')
            self.assertIsNone(lab.desktop_pause)
            self.assertEqual(pause['follower'].deadline_ns, old_deadline)
            self.assertIsNone(lab.motion.snapshot()['pending'])

    def test_healthy_pause_at_row118_keeps_original_resume_path(self):
        with self.rig() as lab:
            pause = self.checkpoint(lab)
            frame = self.frame(lab, matched=True)
            self.assertEqual(frame['road_follow']['state'], 'PAUSED')
            self.assertTrue(frame['road_follow']['resume_available'])
            self.assertFalse(frame['road_follow']['new_trial_available'])
            self.scope(lab)
            with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                result = lab.begin_road_follow(resume=pause)
            self.assertFalse(result['new_trial_from_entry'])
            self.assertEqual(lab.road_follow_arm['follower'].state, 'APPROACH')

    def test_expired_pause_does_not_regain_old_budget_but_can_start_new_at_entry(self):
        with self.rig() as lab:
            pause = self.checkpoint(lab, expired=True)
            deadline = pause['follower'].deadline_ns
            frame = self.frame(lab, matched=True)
            self.assertEqual(frame['road_follow']['resume_reject_reason'], 'PAUSED_STAGE_EXPIRED')
            self.assertTrue(frame['road_follow']['new_trial_available'])
            self.scope(lab)
            with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                with self.assertRaises(RoadStartNotReady):
                    lab.begin_road_follow(resume=pause)
                result = lab.begin_road_follow(new_trial=True)
            self.assertTrue(result['new_trial_from_entry'])
            self.assertEqual(pause['follower'].deadline_ns, deadline)

    def test_missing_frame_junction_or_wrong_stream_cannot_restart_old_pause(self):
        for case in ('missing','junction','wrong_stream'):
            with self.subTest(case=case), self.rig() as lab:
                pause = self.checkpoint(lab)
                vision = entry_6742()
                if case == 'junction': vision['junction_visual']['position']['candidate'] = True
                frame = self.frame(lab, vision, stream='other' if case == 'wrong_stream' else None)
                if case == 'missing': lab.frames.clear()
                else: frame['road_follow']['new_trial_available'] = True  # Backend must not trust a stale flag alone.
                self.scope(lab)
                with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                    with self.assertRaises(RoadStartNotReady):
                        lab.begin_road_follow(new_trial=True)
                self.assertIs(lab.desktop_pause, pause)
                self.assertIsNone(lab.motion.snapshot()['owner'])
                self.assertIsNone(lab.motion.snapshot()['pending'])

    def test_idle_preview_does_not_overwrite_actual_stop_and_new_trial_clears_it(self):
        with self.rig() as lab:
            scope = self.scope(lab)
            token = lab.motion.claim('navigation', expected_scope=scope)
            follower = RoadFollower(lab.road_config)
            follower.state = 'APPROACH'
            lab.road_follow_arm = {'scope':scope,'token':token,'stream':lab.stream_tag,
                                   'follower':follower,'id':'old_trial','started_ns':monotonic_ns()}
            lab.motion.stop('ROAD_STATE_DEADLINE', revoke=True)
            stopped = deepcopy(lab.desktop_last_stop)
            self.assertEqual(stopped['state'], 'APPROACH')
            self.assertEqual(stopped['reason'], 'ROAD_STATE_DEADLINE')
            self.frame(lab, {})
            self.assertEqual(lab.desktop_last_stop, stopped)
            self.frame(lab)
            self.scope(lab)
            with patch.object(lab.record, 'status', return_value={'state':'recording'}):
                lab.begin_road_follow()
            self.assertIsNone(lab.desktop_last_stop)

    def test_actual_5384_measured_target_and_far_single_corner_allow_only_normal_start(self):
        vision = entry_5384()
        with self.rig() as lab:
            self.assertTrue(lab._start_road_supported({'vision':vision}))
            self.assertFalse(lab._start_road_supported({'vision':vision}, strong=True))
            frame = self.frame(lab, vision)
            self.assertEqual(frame['road_follow']['sample_row_px'], 124)
            self.assertAlmostEqual(frame['road_follow']['target_x_px'], 174.0097549056462)
            self.assertTrue(frame['road_follow']['start_road_valid'])

    def test_partial_target_start_still_rejects_near_or_double_corners_and_missing_samples(self):
        with self.rig() as lab:
            for case in ('near_corner','both_corners','missing_target','one_sample','duplicate_sample'):
                vision = entry_5384()
                samples = vision['ibvs_features']['samples']
                if case == 'near_corner': vision['inlet_arms']['right']['corner'] = [251,170]
                if case == 'both_corners':
                    vision['inlet_arms']['left'] = {'corner':[40,101]}
                    vision['junction_visual']['exits']['left'] = {'connected':True}
                if case == 'missing_target':
                    vision['ibvs_features']['samples'] = [samples[0], {**samples[0], 'row':128}]
                if case == 'one_sample': vision['ibvs_features']['samples'] = [samples[1]]
                if case == 'duplicate_sample': vision['ibvs_features']['samples'] = [samples[1], samples[1]]
                with self.subTest(case=case):
                    self.assertFalse(lab._start_road_supported({'vision':vision}))


if __name__ == '__main__':
    unittest.main()
