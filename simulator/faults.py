"""고장 주입기: 시간에 따라 진행하는 열화를 물리 모델의 파라미터 변화로 바꾼다.

고장은 시나리오(config/faults.yaml)로 예약하거나, 실행 중에 start/clear로 켜고 끈다.
시나리오의 시작 시각·진행 기간·진행 곡선·영향 크기는 [최소, 최대] 범위로 줄 수 있고,
그러면 실행할 때마다 그 안에서 뽑는다. 뽑은 값은 plan에 남아 정답 기록에 쓰인다.

한계: 고장마다 effects(영향 크기 1배의 진행률 100%)가 그 고장의 한계다. 실제 열화량(영향 크기 × 진행률)이
한계에 닿으면 limit 이벤트를 남긴다. 실물의 필터 차압 경고처럼 기계와 무관한 고정 한계다 (docs/rul.md 6-5).
after_full이 continue면 진행률 100% 뒤에도 같은 곡선으로 열화가 계속되어, 영향 크기가 1보다 작은 기계도 결국 한계에 닿는다.
"""

import math
from dataclasses import asdict, dataclass

import numpy as np

SEVERITY_STEP = 0.01  # 진행률이 이만큼 오를 때마다 이벤트를 남긴다
# 시나리오에서 범위로 줄 수 있는 항목과 생략했을 때의 값. 이 순서로 뽑는다.
SPEC_DEFAULTS = {"start_h": None, "duration_h": None, "exponent": 1.0, "scale": 1.0}
# 진행 곡선별로 더 쓰는 항목. power 외의 곡선은 RUL 모델의 강건성 시험용이다 (docs/rul.md).
# 위 네 항목 뒤에 이 순서로 뽑는다. power에는 더 뽑는 값이 없어 곡선 옵션 전의 데이터와 같은 값이 나온다.
CURVES = {"power": (), "s_curve": ("knee",), "two_rate": ("knee", "ratio")}
CURVE_DEFAULTS = {"knee": 0.5, "ratio": 4.0}
S_CURVE_STEEPNESS = 10.0  # S자 곡선의 가파름. 클수록 knee 근처에서 몰아서 진행한다
MAX_LOSS = 0.95  # *_loss 항목(줄어드는 비율)의 상한. 1이면 쿨러·흡입이 완전히 막혀 계산이 깨진다
# 진행률 100% 뒤의 열화 (faults.yaml의 after_full). 생략하면 hold (v0, v0_curves를 만든 방식)
AFTER_FULL = ("hold", "continue")
MAX_SEVERITY = 2.0  # continue에서 진행률의 상한. 오래 돌려도 값이 터무니없어지지 않게 한다
# continue에서 한계에 끝내 닿지 않는 고장(예: 끝에서 멈추는 S자 곡선, 영향 크기 < 1)을 "끝났다"고 보는 운전 시간 비율
GIVE_UP_RATIO = 1.5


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
    curve: str = "power"
    knee: float | None = None
    ratio: float | None = None


def progress(
    x: float, curve: str = "power", exponent: float = 1.0, knee: float = 0.5, ratio: float = 4.0,
    extend: bool = False,
) -> float:
    """진행 곡선: 운전 시간 비율 x(0~1) → 진행률(0~1). 모두 0에서 0, 1에서 1이다.

    power     x^exponent. 1은 일정하게, 클수록 처음엔 느리다가 나중에 빨라진다
    s_curve   S자. 처음과 끝은 느리고 knee 근처에서 빠르다 (로지스틱 곡선을 0~1로 맞춘 것)
    two_rate  knee까지 일정하게 느리다가 그 뒤로 ratio배 빨라진다 (예: 베어링 박리가 시작된 뒤)

    extend면 x > 1에서도 같은 식으로 이어 간다 (MAX_SEVERITY까지). power와 two_rate는 계속 오르고,
    s_curve는 1 근처에서 거의 멈춘다. 아니면 x ≥ 1에서 1이다.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:  # 100% 뒤 (반올림 오차로 1 아래로 내려가지 않게 한다)
        return min(max(_curve(x, curve, exponent, knee, ratio), 1.0), MAX_SEVERITY) if extend else 1.0
    return _curve(x, curve, exponent, knee, ratio)


def _curve(x: float, curve: str, exponent: float, knee: float, ratio: float) -> float:
    if curve == "power":
        return x**exponent
    if curve == "s_curve":
        def logistic(z: float) -> float:
            return 1.0 / (1.0 + math.exp(-S_CURVE_STEEPNESS * z))
        lo, hi = logistic(-knee), logistic(1.0 - knee)
        return (logistic(x - knee) - lo) / (hi - lo)
    if curve == "two_rate":
        slow = 1.0 / (knee + ratio * (1.0 - knee))  # 앞 구간의 기울기. 전체가 1이 되게 정한다
        return slow * x if x < knee else slow * knee + ratio * slow * (x - knee)
    raise ValueError(f"알 수 없는 진행 곡선: {curve}")


@dataclass
class Fault:
    start_s: float
    duration_s: float  # 0이면 시작하자마자 100%
    exponent: float = 1.0
    scale: float = 1.0  # 영향 크기 배율. 진행률 100%에서 effects × scale
    curve: str = "power"
    knee: float = CURVE_DEFAULTS["knee"]
    ratio: float = CURVE_DEFAULTS["ratio"]
    extend: bool = False  # 진행률 100% 뒤에도 열화가 계속된다 (after_full: continue)
    started: bool = False
    worn_s: float = 0.0  # 고장이 시작된 뒤 모터가 돈 시간
    reported: float = 0.0  # 마지막으로 이벤트에 남긴 진행률
    at_limit: bool = False  # 실제 열화량이 한계에 닿았다 (limit 이벤트를 남겼다)

    @property
    def worn_ratio(self) -> float:
        """운전 시간 비율 (진행 기간 대비)."""
        if not self.started:
            return 0.0
        return math.inf if self.duration_s == 0 else self.worn_s / self.duration_s

    @property
    def severity(self) -> float:
        """진행률. 0~1 (extend면 MAX_SEVERITY까지)."""
        if not self.started:
            return 0.0
        if self.duration_s == 0:
            return 1.0
        return progress(self.worn_ratio, self.curve, self.exponent, self.knee, self.ratio, self.extend)

    @property
    def finished(self) -> bool:
        """더 지켜볼 것이 없다: 진행률 100%에 닿았고, extend면 한계에도 닿았다 (끝내 못 닿는 곡선은 GIVE_UP_RATIO에서 포기)."""
        if self.worn_ratio < 1.0:
            return False
        return not self.extend or self.at_limit or self.worn_ratio >= GIVE_UP_RATIO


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
        self.after_full = cfg.get("after_full", "hold")
        if self.after_full not in AFTER_FULL:
            raise ValueError(f"after_full은 {', '.join(AFTER_FULL)} 중 하나: {self.after_full!r}")
        rng = rng or np.random.default_rng()
        self.faults: dict[str, Fault] = {}
        self.plan: dict[str, FaultPlan] = {}
        for spec in cfg["scenarios"][scenario]:
            name = spec["fault"]
            if name not in self.effects:
                raise ValueError(f"정의되지 않은 고장: {name}")
            if name in self.faults:
                raise ValueError(f"시나리오 {scenario!r}에 {name}이(가) 두 번 있음")
            curve = spec.get("curve", "power")
            if curve not in CURVES:
                raise ValueError(f"{name}: 진행 곡선 {curve!r} 없음. 가능: {', '.join(CURVES)}")
            unknown = set(spec) - {"fault", "curve", *SPEC_DEFAULTS, *CURVES[curve]}
            if curve != "power" and "exponent" in spec:
                unknown.add("exponent")  # power 곡선에만 쓴다
            if unknown:
                raise ValueError(f"{name}: {curve} 곡선에 쓸 수 없는 항목 {', '.join(sorted(unknown))}")
            values = {
                key: _pick(rng, spec[key] if default is None else spec.get(key, default), name, key)
                for key, default in SPEC_DEFAULTS.items()
            }
            values |= {key: _pick(rng, spec.get(key, CURVE_DEFAULTS[key]), name, key) for key in CURVES[curve]}
            plan = FaultPlan(**values, curve=curve)
            if plan.start_h < 0 or plan.duration_h <= 0 or plan.exponent <= 0 or plan.scale < 0:
                raise ValueError(f"{name}: start_h ≥ 0, duration_h > 0, exponent > 0, scale ≥ 0 이어야 함")
            if plan.knee is not None and not 0 < plan.knee < 1:
                raise ValueError(f"{name}: knee는 0과 1 사이여야 함")
            if plan.ratio is not None and plan.ratio < 1:
                raise ValueError(f"{name}: ratio는 1 이상이어야 함")
            self.plan[name] = plan
            self.faults[name] = Fault(
                plan.start_h * 3600, plan.duration_h * 3600, plan.exponent, plan.scale, curve,
                **{key: values[key] for key in CURVES[curve]}, extend=self.extend,
            )
        self._t = 0.0
        self._events: list[FaultEvent] = []

    @property
    def extend(self) -> bool:
        return self.after_full == "continue"

    def finished(self, name: str) -> bool:
        """일괄 생성의 끝내기 판단용. 예약만 되고 시작하지 않은 고장은 False."""
        return name in self.faults and self.faults[name].finished

    def active(self, name: str) -> bool:
        return name in self.faults and self.faults[name].started

    def severity(self, name: str) -> float:
        return self.faults[name].severity if name in self.faults else 0.0

    def start(self, name: str, duration_s: float) -> None:
        """고장을 지금 시작한다. 이미 진행 중이면 그대로 두고, 예약만 된 고장은 대신한다."""
        if name not in self.effects:
            raise ValueError(f"정의되지 않은 고장: {name}")
        if not self.active(name):
            self.faults[name] = Fault(self._t, duration_s, extend=self.extend)
            self._begin(name)

    def clear(self, name: str) -> None:
        """정비를 마친 것으로 보고 고장을 없앤다. 예약된 고장도 취소한다."""
        if self.active(name):
            self._emit("fault_clear", name)
        self.faults.pop(name, None)

    def plan_dict(self) -> dict[str, dict[str, float]]:
        """시나리오에서 뽑은 진행 계획. 정답 기록용."""
        return {
            name: {k: v for k, v in asdict(plan).items() if v is not None}  # 곡선에 안 쓰는 항목은 뺀다
            for name, plan in self.plan.items()
        }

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
            if f.started and not f.at_limit and f.scale * severity >= 1.0:
                f.at_limit = True
                self._emit("limit", name)
            for key, full in self.effects[name].items():
                total[key] = total.get(key, 0.0) + full * f.scale * severity
        for key in total:
            if key.endswith("_loss"):
                total[key] = min(total[key], MAX_LOSS)
        return Wear(**total)
