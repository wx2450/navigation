"""USB discovery uses structured metadata only; no serial connection is opened."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from usb_inventory import car_ports


def port(device='COM5', description='OpenMV Virtual Comm Port', vid=0x1209, pid=0xABD1):
    return SimpleNamespace(device=device, description=description, vid=vid, pid=pid)


class CarPortsTest(unittest.TestCase):
    def discover(self, entries):
        with patch('serial.tools.list_ports.comports', return_value=entries), \
                patch('serial.Serial') as open_port:
            result = car_ports()
        open_port.assert_not_called()
        return result

    def test_localized_description_does_not_change_detection(self):
        for description in ('OpenMV Virtual Comm Port', 'USB 串行设备（COM5）'):
            result = self.discover([port(description=description)])
            self.assertEqual(result, [{'com':'COM5', 'vid_pid':'1209:ABD1',
                                       'device_description':description,
                                       'instance_family':r'USB\VID_1209&PID_ABD1'}])

    def test_bluetooth_wrong_usb_identity_and_non_com_paths_are_excluded(self):
        candidates = [port('COM8', 'Bluetooth serial', None, None),
                      port('COM7', vid=0x1208), port('COM6', pid=0xABD0),
                      port('/dev/ttyACM0'), port('COM5 extra'), port(None)]
        self.assertEqual(self.discover(candidates), [])

    def test_two_car_ports_remain_distinct(self):
        result = self.discover([port('COM10'), port('COM5')])
        self.assertEqual([item['com'] for item in result], ['COM5', 'COM10'])

    def test_duplicate_com_metadata_is_deduplicated(self):
        result = self.discover([port('COM5'), port('com5', '重复条目')])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['com'], 'COM5')
