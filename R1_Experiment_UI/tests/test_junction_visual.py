"""Pixel fixtures exercise the production Reader; they are not field evidence."""
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab_common
import cv2
import numpy as np
from PIL import Image, ImageDraw

from V10_REAL.junction_visual import _motion_features, inlet_scene_match, visual_motion
from V10_REAL.road_follow import DEFAULT_ROAD_CONFIG, JunctionRoute, RoadFollower
from V10_REAL.vision import Reader


class JunctionPixelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = replace(DEFAULT_ROAD_CONFIG, route=JunctionRoute('REAL_MAP_V1', 'west', 'left'))
        cls.reader = Reader(road_config=cls.config)

    def pixels(self, corner_row=170, sides=('left', 'right'), far_row=132):
        image = Image.new('RGB', (320, 240), (160, 145, 125))
        draw = ImageDraw.Draw(image)
        if far_row is not None:
            far_luma = 120 if far_row < 102 else 25
            draw.line([(0, far_row), (319, far_row)], fill=(far_luma,)*3, width=5)
        for side in sides:
            points = [(0, corner_row), (25, corner_row), (0, corner_row+12)]
            if side == 'right':
                points = [(319-x, y) for x, y in points]
            draw.line(points, fill=(20, 20, 20), width=5)
        output = BytesIO()
        image.save(output, format='PNG')
        return output.getvalue()

    def frame(self, **kwargs):
        return self.reader.analyze(self.pixels(**kwargs), 'HM', road_follow=True)[1]

    def test_near_corner_pixels_alone_do_not_complete_the_history_gate(self):
        initial = Image.new('RGB', (320, 240), (160, 145, 125))
        draw = ImageDraw.Draw(initial)
        draw.line([(100, 100), (0, 160)], fill=(20, 20, 20), width=5)
        draw.line([(220, 100), (319, 160)], fill=(20, 20, 20), width=5)
        first = BytesIO()
        initial.save(first, format='PNG')
        # These are generated pixels, without injecting visual decisions.
        sequence = [first.getvalue(), self.pixels(corner_row=120, far_row=92),
                    self.pixels(corner_row=120, far_row=92), self.pixels(), self.pixels(), self.pixels()]
        for direction in ('left', 'right'):
            config = replace(self.config, route=JunctionRoute('REAL_MAP_V1', 'west', direction))
            reader, follower = Reader(road_config=config), RoadFollower(config)
            states = []
            for index, raw in enumerate(sequence):
                stamp = index*60_000_000
                vision = reader.analyze(raw, 'HM', road_follow=True)[1]
                states.append(follower.update({'received_ns': stamp, 'frame_id': index}, vision, stamp)['state'])
            self.assertNotIn('TURN', states, (direction, states))
            self.assertFalse(follower.junction_complete)

    def test_near_connected_corners_detectable_with_strong_far_boundary(self):
        # The ordinary TRACK pair does not reach these rows. The shared short
        # border measurement must still feed corner detection in this case.
        vision = self.frame()
        self.assertIsNone(vision['image_plane'])
        self.assertEqual(vision['junction_corner_lane']['source'], 'short_border_pair')
        evidence = vision['junction_visual']
        self.assertTrue(evidence['position']['candidate'])
        self.assertTrue(evidence['position']['near_corners'])
        self.assertTrue(all(evidence['exits'][side]['candidate'] for side in ('left', 'right')))
        self.assertFalse(evidence['reacquire']['dual_boundary'])

    def test_early_corners_and_both_exits_do_not_authorize_position(self):
        evidence = self.frame(corner_row=120, far_row=92)['junction_visual']
        self.assertTrue(all(evidence['exits'][side]['candidate'] for side in ('left', 'right')))
        self.assertFalse(evidence['position']['candidate'])

    def test_one_corner_or_one_crossbar_cannot_authorize_position_or_exit(self):
        for sides in (('left',), ('right',), ()):
            with self.subTest(sides=sides):
                evidence = self.frame(sides=sides)['junction_visual']
                self.assertFalse(evidence['position']['candidate'])
                self.assertFalse(any(evidence['exits'][side]['candidate'] for side in ('left', 'right')))

    def test_missing_opposite_boundary_cannot_authorize_position(self):
        evidence = self.frame(far_row=None)['junction_visual']
        self.assertFalse(evidence['position']['candidate'])
        self.assertFalse(any(evidence['exits'][side]['candidate'] for side in ('left', 'right')))

    def test_ground_motion_direction_and_inlet_revisit(self):
        # Deterministic image-only fixture: left yaw shifts scene features right.
        rng = np.random.default_rng(31)
        gray = np.full((240, 320), 150, np.uint8)
        for x, y in rng.integers((15, 100), (300, 185), size=(80, 2)):
            cv2.rectangle(gray, (int(x), int(y)), (int(x+3), int(y+3)), 30, -1)
        anchor = {'motion_features': _motion_features(gray)}
        for dx, wanted in ((8, 'LEFT'), (-8, 'RIGHT')):
            shifted = cv2.warpAffine(gray, np.float32([[1, 0, dx], [0, 1, 0]]), (320, 240), borderValue=150)
            evidence = {'motion_features': _motion_features(shifted)}
            self.assertEqual(visual_motion(anchor, evidence, self.config)['direction_hint'], wanted)
        self.assertTrue(inlet_scene_match(anchor, anchor, self.config)['matched'])
        self.assertIsNone(visual_motion(anchor, anchor, self.config)['direction_hint'])
        self.assertFalse(inlet_scene_match(anchor, {}, self.config)['matched'])


if __name__ == '__main__':
    unittest.main()
