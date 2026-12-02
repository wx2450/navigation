"""Control publication precedes diagnostic rendering; no hardware or motion."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic_ns
import unittest
from unittest.mock import patch

from lab_common import BASELINE
from lab_service import Lab
from V10_REAL.road_follow import load_road_config


class ControlPublicationTest(unittest.TestCase):
    def test_slow_presentation_does_not_hold_back_new_control_frame(self):
        raw = (BASELINE/'assets/fixtures/map_views/left_offset.png').read_bytes()
        config = load_road_config('configs/north_left_sign_exit.json')
        with TemporaryDirectory() as root:
            lab = Lab(Path(root), road_follow_mode=True, road_config=config)
            entered, release = Event(), Event()
            original = lab.reader.parking.inspect
            def diagnostic(*args, **kwargs):
                entered.set()
                release.wait(2)
                return original(*args, **kwargs)
            try:
                lab.source = {'kind':'offline_replay', 'pre_rotation_deg':0}
                lab.stream_tag = 'software_control_publication'
                with patch.object(lab.reader.parking, 'inspect', side_effect=diagnostic):
                    lab._frame(lab.stream_tag, raw, 'png', monotonic_ns(), 1, None)
                    self.assertTrue(entered.wait(1))
                    early = lab.get_frame()
                    self.assertIsNotNone(early)
                    self.assertEqual(early['raw'], raw)
                    self.assertIn('road_follow', early)
                    self.assertIn('pixel_parking', early['vision'])  # red-edge stop already checked
                    self.assertIsNone(early['overlay'])
                    self.assertIsNone(early['navigation'])
                    early_decision = early['road_follow']
                    release.set()
                    lab.work.join()
                    final = lab.get_frame()
                    self.assertIs(final, early)
                    self.assertIs(final['road_follow'], early_decision)  # FSM advances once
                    self.assertIsNotNone(final['overlay'])
                    self.assertEqual(len(lab.frames), 1)  # no duplicate confirmation frames
                    self.assertEqual(lab.counts['analyzed'], 1)
            finally:
                release.set()
                lab.close()
