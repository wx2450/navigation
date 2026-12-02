import numpy as np
from .fusion import WheelModel
from .parking_navigator import ParkingNavigator
from .stable_optics import StableOptics

class MeasuredWheelModel(WheelModel):
    """Keep the raw encoder nullspace and lag, while using the same odometry map."""

    def delta(self, old, new):
        if new.ms-old.ms != 10 or not self.valid(old) or not self.valid(new):
            raise ValueError("DYNAMIC_WHEEL_CADENCE_OR_VALUE")
        delta = np.subtract(new.angles, old.angles)
        if max(abs(delta)) > .100001:
            raise ValueError("DYNAMIC_WHEEL_INCREMENT_LIMIT")
        return delta

class DynamicPolicy(ParkingNavigator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        kin = args[-1]
        self.model = MeasuredWheelModel(kin, 10.)
        self.optics = StableOptics(self.parking)
        self.tracker.optics = self.optics

    def encoder(self, wheel):
        previous, rest = self.wheel, self.rest_ms
        super().encoder(wheel)
        if previous:
            quiet = max(map(abs,wheel.speed)) <= WHEEL_REST and max(abs(np.subtract(wheel.angles,previous.angles))) <= .000020
            self.rest_ms = rest+10 if quiet else 0

WHEEL_REST = .002
