"""고장 주입기: 시간에 따라 진행하는 열화를 물리 모델의 파라미터 변화로 바꾼다.

고장은 시나리오(config/faults.yaml)로 예약하거나, 실행 중에 start/clear로 켜고 끈다.
"""

from dataclasses import dataclass

SEVERITY_STEP = 0.01  # 진행률이 이만큼 오를 때마다 이벤트를 남긴다


@dataclass(frozen=True)
class Wear:
    """물리 모델에 작용하는 열화량. 모두 0이면 정상이다. 뜻은 config/faults.yaml 참고."""

    intake_loss: float = 0.0
    cooler_loss: float = 0.0
    oil_flow_loss: float = 0.0
    oil_dp_bar: float = 0.0
    vibration_mm_s: float = 0.0
    friction: float = 0.0


@dataclass(frozen=True)
class FaultEvent:
    sim_s: float
    event: str  # fault_start | progress | fault_clear
    fault: str
    severity: float


@dataclass
class Fault:
    start_s: float
    duration_s: float  # 0이면 시작하자마자 100%
    exponent: float = 1.0
    started: bool = False
    worn_s: float = 0.0  # 고장이 시작된 뒤 모터가 돈 시간
    reported: float = 0.0  # 마지막으로 이벤트에 남긴 진행률

    @property
    def severity(self) -> float:
        """진행률 0~1."""
        if not self.started:
            return 0.0
        if self.duration_s == 0:
            return 1.0
        return min(self.worn_s / self.duration_s, 1.0) ** self.exponent


class FaultInjector:
    def __init__(self, cfg: dict, scenario: str):
        if scenario not in cfg["scenarios"]:
            raise ValueError(f"고장 시나리오 {scenario!r} 없음. 가능: {', '.join(cfg['scenarios'])}")
        self.scenario = scenario
        self.effects: dict[str, dict[str, float]] = cfg["effects"]
        for effect in self.effects.values():
            Wear(**effect)  # 잘못된 항목 이름을 실행 초기에 걸러낸다
        self.faults: dict[str, Fault] = {}
        for spec in cfg["scenarios"][scenario]:
            name = spec["fault"]
            if name not in self.effects:
                raise ValueError(f"정의되지 않은 고장: {name}")
            if name in self.faults:
                raise ValueError(f"시나리오 {scenario!r}에 {name}이(가) 두 번 있음")
            if spec["duration_h"] <= 0:
                raise ValueError(f"{name}: duration_h는 0보다 커야 함")
            self.faults[name] = Fault(
                spec["start_h"] * 3600, spec["duration_h"] * 3600, spec.get("exponent", 1.0)
            )
        self._t = 0.0
        self._events: list[FaultEvent] = []

    def active(self, name: str) -> bool:
        return name in self.faults and self.faults[name].started

    def severity(self, name: str) -> float:
        return self.faults[name].severity if name in self.faults else 0.0

    def start(self, name: str, duration_s: float) -> None:
        """고장을 지금 시작한다. 이미 진행 중이면 그대로 두고, 예약만 된 고장은 대신한다."""
        if name not in self.effects:
            raise ValueError(f"정의되지 않은 고장: {name}")
        if not self.active(name):
            self.faults[name] = Fault(self._t, duration_s)
            self._begin(name)

    def clear(self, name: str) -> None:
        """정비를 마친 것으로 보고 고장을 없앤다. 예약된 고장도 취소한다."""
        if self.active(name):
            self._emit("fault_clear", name)
        self.faults.pop(name, None)

    def pop_events(self) -> list[FaultEvent]:
        """지난번 호출 이후 쌓인 이벤트."""
        events, self._events = self._events, []
        return events

    def _begin(self, name: str) -> None:
        self.faults[name].started = True
        self._emit("fault_start", name)

    def _emit(self, event: str, name: str) -> None:
        fault = self.faults[name]
        fault.reported = fault.severity
        self._events.append(FaultEvent(self._t, event, name, fault.severity))

    def step(self, t: float, running: bool, dt: float) -> Wear:
        """시각 t의 열화량. 모터가 돌 때만 진행한다."""
        self._t = t
        total: dict[str, float] = {}
        for name, f in self.faults.items():
            if not f.started and t >= f.start_s:
                self._begin(name)
            if f.started and running:
                f.worn_s += dt
            severity = f.severity
            if severity - f.reported >= SEVERITY_STEP or severity == 1.0 > f.reported:
                self._emit("progress", name)
            for key, full in self.effects[name].items():
                total[key] = total.get(key, 0.0) + full * severity
        return Wear(**total)
