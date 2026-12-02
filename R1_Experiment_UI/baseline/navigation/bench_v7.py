from .parking_track import SPEED

CONTROL_MS = 20

def taper_schedule(count, end_speed):
    # The first tick already decelerates; the last tick uses end_speed.
    return tuple(SPEED-(SPEED-end_speed)*(i+1)/count for i in range(count))


