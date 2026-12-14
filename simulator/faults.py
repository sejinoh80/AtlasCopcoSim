"""고장 주입기: 시간에 따라 진행하는 열화를 물리 모델의 파라미터 변화로 바꾼다.

고장은 시나리오(config/faults.yaml)로 예약하거나, 실행 중에 start/clear로 켜고 끈다.
시나리오의 시작 시각·진행 기간·진행 곡선·영향 크기는 [최소, 최대] 범위로 줄 수 있고,
그러면 실행할 때마다 그 안에서 뽑는다. 뽑은 값은 plan에 남아 정답 기록에 쓰인다.
"""

from dataclasses import asdict, dataclass

import numpy as np

SEVERITY_STEP = 0.01  # 진행률이 이만큼 오를 때마다 이벤트를 남긴다
# 시나리오에서 범위로 줄 수 있는 항목과 생략했을 때의 값. 이 순서로 뽑는다.
SPEC_DEFAULTS = {"start_h": None, "duration_h": None, "exponent": 1.0, "scale": 1.0}
MAX_LOSS = 0.95  # *_loss 항목(줄어드는 비율)의 상한. 1이면 쿨러·흡입이 완전히 막혀 계산이 깨진다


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


@dataclass(frozen=True)
class FaultPlan:
    """시나리오에서 뽑은 고장 하나의 진행 계획. 정답 기록용."""

    start_h: float
    duration_h: float
    exponent: float
    scale: float


@dataclass
class Fault:
    start_s: float
    duration_s: float  # 0이면 시작하자마자 100%
    exponent: float = 1.0
    scale: float = 1.0  # 영향 크기 배율. 진행률 100%에서 effects × scale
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


def _pick(rng: np.random.Generator, value, name: str, key: str) -> float:
    """고정값이면 그대로, [최소, 최대]면 그 안에서 고르게 뽑는다. 난수는 항상 하나 쓴다."""
    u = rng.random()  # 고정값이어도 써서, 한 항목을 범위로 바꿔도 다른 항목의 값이 그대로이게 한다
    if isinstance(value, list):
        if len(value) != 2 or value[0] > value[1]:
            raise ValueError(f"{name}: {key}의 범위는 [최소, 최대]")
        return value[0] + (value[1] - value[0]) * u
    return float(value)


class FaultInjector:
    def __init__(self, cfg: dict, scenario: str, rng: np.random.Generator | None = None):
        """rng: 범위로 준 값을 뽑는 난수. 생략하면 실행마다 달라진다."""
        if scenario not in cfg["scenarios"]:
            raise ValueError(f"고장 시나리오 {scenario!r} 없음. 가능: {', '.join(cfg['scenarios'])}")
        self.scenario = scenario
        self.effects: dict[str, dict[str, float]] = cfg["effects"]
        for effect in self.effects.values():
            Wear(**effect)  # 잘못된 항목 이름을 실행 초기에 걸러낸다
        rng = rng or np.random.default_rng()
        self.faults: dict[str, Fault] = {}
        self.plan: dict[str, FaultPlan] = {}
        for spec in cfg["scenarios"][scenario]:
            name = spec["fault"]
            if name not in self.effects:
                raise ValueError(f"정의되지 않은 고장: {name}")
            if name in self.faults:
                raise ValueError(f"시나리오 {scenario!r}에 {name}이(가) 두 번 있음")
            unknown = set(spec) - {"fault", *SPEC_DEFAULTS}
            if unknown:
                raise ValueError(f"{name}: 알 수 없는 항목 {', '.join(sorted(unknown))}")
            plan = FaultPlan(**{
                key: _pick(rng, spec[key] if default is None else spec.get(key, default), name, key)
                for key, default in SPEC_DEFAULTS.items()
            })
            if plan.start_h < 0 or plan.duration_h <= 0 or plan.exponent <= 0 or plan.scale < 0:
                raise ValueError(f"{name}: start_h ≥ 0, duration_h > 0, exponent > 0, scale ≥ 0 이어야 함")
            self.plan[name] = plan
            self.faults[name] = Fault(
                plan.start_h * 3600, plan.duration_h * 3600, plan.exponent, plan.scale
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

    def plan_dict(self) -> dict[str, dict[str, float]]:
        """시나리오에서 뽑은 진행 계획. 정답 기록용."""
        return {name: asdict(plan) for name, plan in self.plan.items()}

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
                total[key] = total.get(key, 0.0) + full * f.scale * severity
        for key in total:
            if key.endswith("_loss"):
                total[key] = min(total[key], MAX_LOSS)
        return Wear(**total)
