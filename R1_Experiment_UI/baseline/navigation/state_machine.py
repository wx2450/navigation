"""Pure command-state prototype. Its outputs are intents, never wheel commands."""

from dataclasses import asdict, dataclass, fields

from enum import Enum

class Phase(str, Enum):
    APPROACH = "APPROACH"
    OBSERVE = "OBSERVE"
    COMMIT = "COMMIT"
    TURN = "TURN"
    EXIT = "EXIT"
    SAFE_STOP = "SAFE_STOP"
    ABORT = "ABORT"
    DONE = "DONE"

class Signal(str, Enum):
    NONE = "NONE"
    WINDOW_OPEN = "WINDOW_OPEN"
    TURN_READY = "TURN_READY"
    TURN_COMPLETED = "TURN_COMPLETED"
    EXIT_COMPLETE = "EXIT_COMPLETE"
    STOP_CONFIRMED = "STOP_CONFIRMED"

class Intent(str, Enum):
    APPROACH_LANE = "APPROACH_LANE"
    FOLLOW_EXIT = "FOLLOW_EXIT"
    TURN_LEFT = "TURN_LEFT"
    TURN_RIGHT = "TURN_RIGHT"
    STOP = "STOP"

@dataclass(frozen=True)
class Settings:
    confirmations: int
    max_age_ms: int
    max_gap_ms: int
    approach_timeout_ms: int
    observe_timeout_ms: int
    commit_timeout_ms: int
    turn_timeout_ms: int
    exit_timeout_ms: int
    safe_stop_timeout_ms: int

    def __post_init__(self):
        if any(type(getattr(self, f.name)) is not int or getattr(self, f.name) <= 0 for f in fields(self)):
            raise ValueError("positive integer configuration required")
        if self.confirmations < 2:
            raise ValueError("confirmation requires multiple observations")

@dataclass(frozen=True)
class DirectionEvent:
    sequence: int
    captured_ms: int
    target: str
    direction: str
    paper_track: str | None = None

@dataclass(frozen=True)
class Tick:
    now_ms: int
    signal: Signal = Signal.NONE
    observations: tuple[DirectionEvent, ...] = ()
    stop_before_fork_due: bool = False
    unsafe: bool = False

@dataclass(frozen=True)
class Record:
    now_ms: int
    target: str
    prior_phase: Phase
    phase: Phase
    intent: Intent
    locked_direction: str | None
    confirmation_count: int
    reason: str
    observation_decisions: tuple[str, ...]

EXPECTED_SIGNAL = {
    Phase.APPROACH: Signal.WINDOW_OPEN,
    Phase.COMMIT: Signal.TURN_READY,
    Phase.TURN: Signal.TURN_COMPLETED,
    Phase.EXIT: Signal.EXIT_COMPLETE,
    Phase.SAFE_STOP: Signal.STOP_CONFIRMED,
}

PRE_FORK = {Phase.APPROACH, Phase.OBSERVE, Phase.COMMIT}

TERMINAL = {Phase.ABORT, Phase.DONE}

VALID_DIRECTIONS = {"LEFT", "RIGHT", "UNKNOWN"}

class Navigation:
    def __init__(self, target: str, settings: Settings, start_ms: int):
        if target not in ("HM", "GS"):
            raise ValueError("target must be HM or GS")
        if type(start_ms) is not int or start_ms < 0:
            raise ValueError("nonnegative monotonic time required")
        self.target = target
        self.settings = settings
        self.now_ms = self.entered_ms = start_ms
        self.phase = Phase.APPROACH
        self.locked_direction = None
        self.confirmation_count = 0
        self.seen_direction = None
        self.track = None
        self.last_sequence = None
        self.last_capture_ms = None
        self.stop_for_success = False
        self.stop_cause = None

    def _move(self, phase):
        self.phase = phase
        self.entered_ms = self.now_ms

    def _stop(self, reason, success=False):
        if self.phase != Phase.SAFE_STOP:
            self._move(Phase.SAFE_STOP)
        self.stop_for_success = success
        self.stop_cause = reason
        self.confirmation_count = 0
        return reason

    def _intent(self):
        if self.phase == Phase.TURN:
            return Intent.TURN_LEFT if self.locked_direction == "LEFT" else Intent.TURN_RIGHT
        return {Phase.APPROACH: Intent.APPROACH_LANE, Phase.EXIT: Intent.FOLLOW_EXIT}.get(self.phase, Intent.STOP)

    def _observe(self, event):
        if event.target != self.target:
            return "ignore_other_target"
        time = event.captured_ms
        seq = event.sequence
        if type(time) is not int or type(seq) is not int or seq < 0 or time < 0 or time > self.now_ms:
            return "ignore_invalid_event_clock"
        if time < self.entered_ms or self.now_ms - time > self.settings.max_age_ms:
            return "ignore_stale_observation"
        prior_seq, prior_time = self.last_sequence, self.last_capture_ms
        if prior_seq is not None and (seq <= prior_seq or time <= prior_time):
            return "ignore_duplicate_or_out_of_order"
        self.last_sequence, self.last_capture_ms = seq, time
        direction = event.direction
        if not isinstance(direction, str) or direction not in VALID_DIRECTIONS:
            return self._stop("illegal_direction")
        if direction == "UNKNOWN" or not isinstance(event.paper_track, str) or not event.paper_track.strip():
            self.confirmation_count = 0
            self.track = None
            return "insufficient_evidence"
        if self.seen_direction is not None and self.seen_direction != direction:
            return self._stop("direction_conflict")
        self.seen_direction = direction
        contiguous = (prior_seq is not None and seq == prior_seq + 1
                      and time - prior_time <= self.settings.max_gap_ms and self.track == event.paper_track)
        self.confirmation_count = self.confirmation_count + 1 if contiguous else 1
        self.track = event.paper_track
        return "counted"

    def _advance(self, tick, decisions):
        if self.phase in TERMINAL:
            return "terminal"
        if type(tick.now_ms) is not int or tick.now_ms < self.now_ms:
            return self._stop("nonmonotonic_tick")
        self.now_ms = tick.now_ms
        timeout = getattr(self.settings, f"{self.phase.value.lower()}_timeout_ms")
        if self.now_ms - self.entered_ms >= timeout:
            if self.phase == Phase.SAFE_STOP:
                self._move(Phase.ABORT)
                return "stop_unconfirmed_at_timeout"
            return self._stop(f"{self.phase.value.lower()}_timeout")
        if tick.unsafe:
            if self.phase != Phase.SAFE_STOP or tick.signal != Signal.STOP_CONFIRMED:
                return self._stop("unsafe_input")
            self._stop("unsafe_input")
        if tick.stop_before_fork_due and self.phase in PRE_FORK:
            return self._stop("before_fork_deadline")
        if tick.signal != Signal.NONE and tick.signal != EXPECTED_SIGNAL.get(self.phase):
            return self._stop("illegal_transition")
        if tick.signal == Signal.STOP_CONFIRMED:
            self._move(Phase.DONE if self.stop_for_success else Phase.ABORT)
            return f"stopped:{self.stop_cause}"
        if tick.signal == Signal.TURN_READY:
            self._move(Phase.TURN)
            return "turn_started_with_lock"
        if tick.signal == Signal.TURN_COMPLETED:
            self._move(Phase.EXIT)
            return "exit_lane_acquired"
        if tick.signal == Signal.EXIT_COMPLETE:
            return self._stop("exit_complete", success=True)
        if tick.signal == Signal.WINDOW_OPEN:
            self._move(Phase.OBSERVE)
        if self.phase != Phase.OBSERVE:
            return "maintain_phase"
        if self.last_capture_ms is not None and self.now_ms - self.last_capture_ms > self.settings.max_age_ms:
            self.confirmation_count = 0
            self.track = None
        for event in tick.observations:
            decisions.append(self._observe(event))
            if self.phase == Phase.SAFE_STOP:
                return self.stop_cause
        if self.confirmation_count >= self.settings.confirmations:
            self.locked_direction = self.seen_direction
            self._move(Phase.COMMIT)
            return "direction_confirmed"
        return "observation_hold"

    def step(self, tick: Tick) -> Record:
        previous = self.phase
        decisions = []
        reason = self._advance(tick, decisions)
        decisions.extend(["ignored_outside_observation"] * (len(tick.observations) - len(decisions)))
        return Record(self.now_ms, self.target, previous, self.phase, self._intent(), self.locked_direction,
                      self.confirmation_count, reason, tuple(decisions))

def replay(document):
    """Replay a saved input sequence without a clock, controller or simulator."""
    instance = Navigation(document["target"], Settings(**document["settings"]), document["start_ms"])
    records = []
    for entry in document["ticks"]:
        tick = Tick(**{**entry, "observations": tuple(DirectionEvent(**event) for event in entry["observations"])})
        records.append(asdict(instance.step(tick)))
    return records


