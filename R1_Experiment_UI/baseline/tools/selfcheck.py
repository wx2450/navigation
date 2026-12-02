"""独立包检查与故障注入，禁止实例化真实电机。"""
from importlib import import_module, util
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experiments.replay import frozen
from experiments.run import mock_motion
from hardware.devices import Blocked, MockMotor, real_motor
from navigation.plant import ZERO
from navigation.resources import ROOT, inputs

def failure_paths():
    _,snap,kin=frozen()
    mock=MockMotor(kin)
    now=perf_counter_ns()
    try:
        mock.tick(ZERO,now-101_000_000,now)
    except Blocked:
        assert mock.stopped and mock.sequence==0 and not any(mock.wheel.speed)
    else:
        raise AssertionError("stale frame accepted")
    try:
        mock.tick(ZERO,now,now)
    except Blocked:
        assert mock.stopped and mock.sequence==0
    else:
        raise AssertionError("e-stop latch reopened")
    try:
        real_motor()
    except Blocked:
        assert mock.sequence==0
    else:
        raise AssertionError("physical path became reachable")
    for problem in (KeyboardInterrupt(),OSError("injected writer failure")):
        virtual=MockMotor(kin)
        def fail(**_):
            raise problem
        with patch("experiments.run.MockMotor",return_value=virtual):
            try:
                mock_motion(SimpleNamespace(test="T08"),SimpleNamespace(row=fail),snap,kin)
            except (KeyboardInterrupt,OSError) as observed:
                assert observed is problem
                assert virtual.sequence==1 and virtual.stopped and not any(virtual.wheel.speed)
            else:
                raise AssertionError("injected fault was not propagated")
    return "stale frame, latch, real motor block, interrupt and writer failure verified"

def main():
    modules = sorted(p.relative_to(ROOT).with_suffix("").as_posix().replace("/",".")
                     for d in ("navigation","hardware","calibration","experiments","tools")
                     for p in (ROOT/d).glob("*.py"))
    for module in modules:
        import_module(module)
    assert all(util.find_spec(name) is None for name in ("mujoco","torch","gymnasium"))
    _,s,k=frozen()
    _,_,g,_=inputs(s)
    assert g.camera.size==(320,240)
    assert np.allclose(k.forward_matrix@k.inverse_matrix,np.eye(3))
    print(f"{len(modules)} modules imported; {failure_paths()}")

if __name__=="__main__":
    main()

