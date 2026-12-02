"""R1.8 clock and latest-frame behavior, using only in-memory evidence."""

from queue import Full, Queue
from threading import Lock
import unittest

from test_lab import Lab
from V10_REAL.image_feedback import ROWS, diagnose, validate_model


class ImageFeedbackTest(unittest.TestCase):
    def test_guard_is_bounded_by_original_host_stamp_and_correct_scene(self):
        reference = [{'row':row,'width':200.,'center':153.} for row in ROWS]
        model = validate_model({'reference':reference,'response':[[.03,.015],[.02,.035],[.01,.04]],'deadband':.002})
        packet = {'frame_id':7,'received_ns':10,'stream':'session','source':'car_wifi'}
        observed = {'ibvs_features':{'samples':[dict(row, center=158.) for row in reference]}}
        allowed = diagnose(packet, observed, model, 100_000_010)
        self.assertEqual(allowed['state'],'DRY_RUN')
        self.assertFalse(allowed['executable'])
        self.assertEqual(allowed['request_si'],(0.,0.,0.))
        self.assertEqual(diagnose(packet, observed, model, 100_000_011)['state'],'STALE_FRAME')
        self.assertEqual(diagnose(packet, observed, model, 9)['state'],'STALE_FRAME')
        self.assertEqual(diagnose(packet, {**observed,'pixel_transverse':{'row_px':145}}, model, 11)['state'],'NON_STRAIGHT_SCENE')
        self.assertEqual(diagnose(packet, {'error':'torn JPEG'}, model, 11)['state'],'DECODE_FAILED')

    def test_latest_input_replaces_one_pending_frame_and_preserves_drain(self):
        lab = Lab.__new__(Lab)
        lab.ibvs_model = {'diagnostic':True}
        lab.work = Queue(maxsize=1)
        lab.lock = Lock()
        lab.counts = {'vision_replaced':0}
        trace = []
        lab.emit = lambda _, value: trace.append(value)
        older, newer = ({'meta':{'frame_id':n}} for n in (1,2))
        lab._queue_frame(older)
        lab._queue_frame(newer)
        self.assertEqual(lab.counts['vision_replaced'],1)
        self.assertEqual(trace[0]['frame_id'],1)
        self.assertEqual(lab.work.get_nowait(),newer)
        lab.work.task_done()
        boundary = {'barrier':object()}
        lab.work.put_nowait(boundary)
        with self.assertRaises(Full):
            lab._queue_frame(newer)
        self.assertEqual(lab.work.get_nowait(),boundary)
        lab.work.task_done()
        lab.work.join()
        with self.assertRaisesRegex(ValueError,'运动权限未启用'):
            lab.grant({})
