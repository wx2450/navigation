"""Run offline mocks in a separate native hardware-owner namespace; never open a car."""
import ctypes
from pathlib import Path
import sys
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

APP=Path(__file__).resolve().parents[1]/'R1_Experiment_UI'
os.chdir(APP)
sys.path[:0]=[str(APP),str(APP/'tests')]
import lab_common
import hardware_owner

kernel=ctypes.WinDLL('kernel32',use_last_error=True)
namespace='Local\\R1_OfflineRegression_'+uuid4().hex
class IsolatedCreate:
    def __call__(self,security,manual,initial,_production_name):
        kernel.CreateEventW.argtypes=self.argtypes
        kernel.CreateEventW.restype=self.restype
        return kernel.CreateEventW(security,manual,initial,namespace)
with patch.object(hardware_owner,'WinDLL',return_value=SimpleNamespace(
        CreateEventW=IsolatedCreate(),CloseHandle=kernel.CloseHandle)):
    suite=unittest.defaultTestLoader.discover(str(APP/'tests'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(not result.wasSuccessful())
