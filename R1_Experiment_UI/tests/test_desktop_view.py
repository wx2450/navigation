"""No hardware; exercise the native window using a fake motion authority."""
from io import BytesIO
from copy import deepcopy
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from PIL import Image
from desktop_view import display_state, render, run_desktop, stopped_trial_notice
from desktop_overlay import annotate, diagnostic_lines, ROAD, SELECTED


class DesktopViewTest(unittest.TestCase):
    def test_unarmed_and_replay_are_not_presented_as_actual_motion(self):
        self.assertIn('未授权', display_state({'connected': True, 'road_follow': {'state': 'TURN'}}))
        self.assertIn('无实车运动', display_state({'source': {'kind': 'offline_replay'},
                                                 'road_follow': {'state': 'TURN'}}))

    def test_raw_video_rotation_and_no_device_frame(self):
        image = Image.new('RGB', (320, 240), 'red')
        image.putpixel((0, 0), (0, 255, 0))
        raw = BytesIO()
        image.save(raw, format='PNG')
        entry = {'raw': raw.getvalue(), 'meta': {'pre_rotation_deg': 180}}
        display = render(entry, {'connected': True, 'host_receive_fps': 12.5})
        self.assertEqual(display.getpixel((951, 799)), (0, 255, 0))
        self.assertEqual(render(None, {}).size, (960, 800))

    def overlay_entry(self):
        return {'meta':{'frame_id':7, 'stream':'current', 'pre_rotation_deg':180},
                'overlay':None, 'vision':{},
                'road_follow':{'frame_id':7, 'state':'TURN', 'junction_action':'left', 'command_source':'turn_visual',
                               'turn_edge_guidance':{'valid':True, 'frame_id':7, 'stream':'current',
                                   'target_action':'left', 'line':[[80,100],[80,190]], 'side':'left',
                                   'heading_error_px':20., 'yaw_rad_s':.14}}}

    def test_early_same_frame_measurements_display_without_waiting_for_png(self):
        entry = self.overlay_entry()
        entry['vision'] = {'image_plane':{'left':[[40,100],[40,190]]}}
        before = deepcopy(entry)
        image = Image.new('RGB', (320,240))
        annotate(image, entry, {})
        self.assertEqual(image.getpixel((40,150)), Image.new('RGB',(1,1),ROAD).getpixel((0,0)))
        self.assertEqual(image.getpixel((80,150)), Image.new('RGB',(1,1),SELECTED).getpixel((0,0)))
        self.assertIn('单边引导已采用', diagnostic_lines(entry, {})[1])
        self.assertIn('旋转建议', diagnostic_lines(entry, {})[1])
        self.assertEqual(entry, before)

    def test_previous_frame_stream_or_action_never_highlights_selected_edge(self):
        for mismatch in ('frame','stream','action','decision','source','invalid','decode'):
            with self.subTest(mismatch=mismatch):
                entry = self.overlay_entry()
                entry['vision'] = {'turn_edges':{'candidates':[]}}
                proof = entry['road_follow']['turn_edge_guidance']
                if mismatch == 'frame': proof['frame_id'] = 6
                if mismatch == 'stream': proof['stream'] = 'previous'
                if mismatch == 'action': proof['target_action'] = 'right'
                if mismatch == 'decision': entry['road_follow']['frame_id'] = 6
                if mismatch == 'source': entry['road_follow']['command_source'] = 'bounded_link'
                if mismatch == 'invalid': proof['valid'] = False
                if mismatch == 'decode': entry['vision']['error'] = 'JPEG'
                image = Image.new('RGB', (320,240))
                annotate(image, entry, {})
                self.assertEqual(image.getpixel((80,150)), (0,0,0))
                self.assertFalse(any('单边引导已采用' in line for line in diagnostic_lines(entry, {})))

    def test_command_state_and_speeds_come_from_same_pending_request(self):
        label = display_state({'connected':True, 'frame_fresh':True, 'road_follow':{'state':'REACQUIRE'},
                               'motion':{'scope':{'phase':'road_follow'}, 'owner':'navigation',
                                         'pending':{'road_state':'TURN', 'speeds':(.06,0,.26)}}})
        self.assertIn('运动指令：TURN', label)
        self.assertNotIn('REACQUIRE', label)

    def test_stopped_trial_reason_survives_current_preview_state(self):
        status = {'road_follow':{'state':'ROAD_SUPPORT_MISSING'},
                  'road_follow_config':{'approach_timeout_s':14.},
                  'road_follow_last_stop':{'state':'APPROACH', 'reason':'ROAD_STATE_DEADLINE',
                                           'detail':'APPROACH_TIMEOUT'}}
        label = stopped_trial_notice(status)
        self.assertIn('上次APPROACH停止', label)
        self.assertIn('14秒', label)
        self.assertNotIn('ROAD_SUPPORT_MISSING', label)

    def test_preview_and_running_stage_budget_are_distinct(self):
        entry = self.overlay_entry()
        entry['vision'] = {'turn_edges':{'candidates':[]}}
        self.assertIn('静止预览', diagnostic_lines(entry,{})[0])
        entry['road_follow'].update(trial_id='running_fixture', state_deadline_ns=5_000_000_000)
        label = diagnostic_lines(entry,{}, {'host_monotonic_ns':3_000_000_000})[0]
        self.assertIn('运行', label)
        self.assertIn('剩余2.0s', label)

    def test_display_ignores_late_overlay_and_keeps_latest_raw_orientation(self):
        current = Image.new('RGB', (320,240), 'red')
        current.putpixel((0,0), (0,255,0))
        raw, old = BytesIO(), BytesIO()
        current.save(raw, format='PNG')
        Image.new('RGB', (320,240), 'blue').save(old, format='PNG')
        entry = self.overlay_entry()
        entry.update(raw=raw.getvalue(), overlay=old.getvalue(), vision={'turn_edges':{'candidates':[]}})
        display = render(entry, {'connected':True})
        self.assertEqual(display.getpixel((951,799)), (0,255,0))

    @unittest.skipUnless(os.name == 'nt', 'Win32 native window')
    def test_hidden_native_window_refreshes_and_closes_without_commands(self):
        lab = SimpleNamespace(get_frame=Mock(return_value=None), status=Mock(return_value={}),
                              motion=SimpleNamespace(stop=Mock()))
        run_desktop(lab, visible=False, close_after_ms=250)
        self.assertGreater(lab.status.call_count, 0)
        lab.motion.stop.assert_called_with('OPERATOR_STOP', revoke=True)


if __name__ == '__main__':
    unittest.main()
